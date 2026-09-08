// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "common_includes.h"

#if defined(DISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS) && defined(DISKANN_BUILD)
#include "gperftools/malloc_extension.h"
#endif

#include "logger.h"
#include "disk_utils.h"
#include "cached_io.h"
#include "index.h"
#include "mkl.h"
#include "omp.h"
#include "percentile_stats.h"
#include "partition.h"
#include "storage_backend.h"
#include "pq_flash_index.h"
#include "timer.h"
#include "tsl/robin_set.h"
#include "fbin_file.h"
#include "faiss_mcq.h"
#include "assign_centers.h"
#include "starters_utils.h"
#include "faiss_graph_builders.h"
#include "mmaped_graph_store.h"
#include "layout_vector_reader.h"
#include "disk_vector_codec.h"

#include <future>
#ifndef _WINDOWS
#include <unistd.h>
#endif

namespace diskann
{

template <typename T>
uint32_t calc_nodes_per_block(uint32_t RDegree, size_t dim){
    auto max_node_len = ((uint64_t)RDegree * sizeof(uint32_t)) + (dim * sizeof(T));
    return defaults::SECTOR_LEN / max_node_len; // 0 if max_node_len > SECTOR_LEN
}

// Writes the disk-index metadata sector to `writer`.
//
// The on-disk disk index begins with a single SECTOR_LEN-byte metadata sector
// stored in bin format: [nr=u32][nc=u32][nr uint64 values], zero-padded to
// defaults::SECTOR_LEN. Sectors with the actual graph/data nodes follow
// immediately after. 
static void write_disk_index_meta_sector(std::ostream &writer, const std::vector<uint64_t> &meta)
{
    std::vector<char> sector(defaults::SECTOR_LEN, 0);
    uint32_t nr = (uint32_t)meta.size();
    uint32_t nc = 1;
    char *p = sector.data();
    memcpy(p, &nr, sizeof(uint32_t));
    p += sizeof(uint32_t);
    memcpy(p, &nc, sizeof(uint32_t));
    p += sizeof(uint32_t);
    memcpy(p, meta.data(), meta.size() * sizeof(uint64_t));
    writer.write(sector.data(), defaults::SECTOR_LEN);
}

void add_new_file_to_single_index(std::string index_file, std::string new_file)
{
    std::unique_ptr<uint64_t[]> metadata;
    uint64_t nr, nc;
    diskann::load_bin<uint64_t>(index_file, metadata, nr, nc);
    if (nc != 1)
    {
        std::stringstream stream;
        stream << "Error, index file specified does not have correct metadata. " << std::endl;
        throw diskann::ANNException(stream.str(), -1);
    }
    size_t index_ending_offset = metadata[nr - 1];
    size_t read_blk_size = 64 * 1024 * 1024;
    cached_ofstream writer(index_file, read_blk_size);
    size_t check_file_size = get_file_size(index_file);
    if (check_file_size != index_ending_offset)
    {
        std::stringstream stream;
        stream << "Error, index file specified does not have correct metadata "
                  "(last entry must match the filesize). "
               << std::endl;
        throw diskann::ANNException(stream.str(), -1);
    }

    cached_ifstream reader(diskann::ensure_local_path(new_file), read_blk_size);
    size_t fsize = reader.get_file_size();
    if (fsize == 0)
    {
        std::stringstream stream;
        stream << "Error, new file specified is empty. Not appending. " << std::endl;
        throw diskann::ANNException(stream.str(), -1);
    }

    size_t num_blocks = DIV_ROUND_UP(fsize, read_blk_size);
    char *dump = new char[read_blk_size];
    for (uint64_t i = 0; i < num_blocks; i++)
    {
        size_t cur_block_size =
            read_blk_size > fsize - (i * read_blk_size) ? fsize - (i * read_blk_size) : read_blk_size;
        reader.read(dump, cur_block_size);
        writer.write(dump, cur_block_size);
    }
    //    reader.close();
    //    writer.close();

    delete[] dump;
    std::vector<uint64_t> new_meta;
    for (uint64_t i = 0; i < nr; i++)
        new_meta.push_back(metadata[i]);
    new_meta.push_back(metadata[nr - 1] + fsize);

    diskann::save_bin<uint64_t>(index_file, new_meta.data(), new_meta.size(), 1);
}

double get_memory_budget(double search_ram_budget)
{
    double final_index_ram_limit = search_ram_budget;
    if (search_ram_budget - SPACE_FOR_CACHED_NODES_IN_GB > THRESHOLD_FOR_CACHING_IN_GB)
    { // slack for space used by cached
      // nodes
        final_index_ram_limit = search_ram_budget - SPACE_FOR_CACHED_NODES_IN_GB;
    }
    return final_index_ram_limit * 1024 * 1024 * 1024;
}

double get_memory_budget(const std::string &mem_budget_str)
{
    double search_ram_budget = atof(mem_budget_str.c_str());
    return get_memory_budget(search_ram_budget);
}

size_t calculate_num_pq_chunks(double final_index_ram_limit, size_t points_num, uint32_t dim,
                               const std::vector<std::string> &param_list)
{
    size_t num_pq_chunks = (size_t)(std::floor)(uint64_t(final_index_ram_limit / (double)points_num));
    diskann::cout << "Calculated num_pq_chunks :" << num_pq_chunks << std::endl;
    if (param_list.size() >= 6)
    {
        float compress_ratio = (float)atof(param_list[5].c_str());
        if (compress_ratio > 0 && compress_ratio <= 1)
        {
            size_t chunks_by_cr = (size_t)(std::floor)(compress_ratio * dim);

            if (chunks_by_cr > 0 && chunks_by_cr < num_pq_chunks)
            {
                diskann::cout << "Compress ratio:" << compress_ratio << " new #pq_chunks:" << chunks_by_cr << std::endl;
                num_pq_chunks = chunks_by_cr;
            }
            else
            {
                diskann::cout << "Compress ratio: " << compress_ratio << " #new pq_chunks: " << chunks_by_cr
                              << " is either zero or greater than num_pq_chunks: " << num_pq_chunks
                              << ". num_pq_chunks is unchanged. " << std::endl;
            }
        }
        else
        {
            diskann::cerr << "Compression ratio: " << compress_ratio << " should be in (0,1]" << std::endl;
        }
    }

    num_pq_chunks = num_pq_chunks <= 0 ? 1 : num_pq_chunks;
    num_pq_chunks = num_pq_chunks > dim ? dim : num_pq_chunks;
    num_pq_chunks = num_pq_chunks > MAX_PQ_CHUNKS ? MAX_PQ_CHUNKS : num_pq_chunks;

    diskann::cout << "Compressing " << dim << "-dimensional data into " << num_pq_chunks << " bytes per vector."
                  << std::endl;
    return num_pq_chunks;
}

template <typename T> T *generateRandomWarmup(uint64_t warmup_num, uint64_t warmup_dim, uint64_t warmup_aligned_dim)
{
    T *warmup = nullptr;
    warmup_num = 100000;
    diskann::cout << "Generating random warmup file with dim " << warmup_dim << " and aligned dim "
                  << warmup_aligned_dim << std::flush;
    diskann::alloc_aligned(((void **)&warmup), warmup_num * warmup_aligned_dim * sizeof(T), 8 * sizeof(T));
    std::memset(warmup, 0, warmup_num * warmup_aligned_dim * sizeof(T));
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(-128, 127);
    for (uint32_t i = 0; i < warmup_num; i++)
    {
        for (uint32_t d = 0; d < warmup_dim; d++)
        {
            warmup[i * warmup_aligned_dim + d] = (T)dis(gen);
        }
    }
    diskann::cout << "..done" << std::endl;
    return warmup;
}

#ifdef EXEC_ENV_OLS
template <typename T>
T *load_warmup(MemoryMappedFiles &files, const std::string &cache_warmup_file, uint64_t &warmup_num,
               uint64_t warmup_dim, uint64_t warmup_aligned_dim)
{
    T *warmup = nullptr;
    uint64_t file_dim, file_aligned_dim;

    if (files.fileExists(cache_warmup_file))
    {
        diskann::load_aligned_bin<T>(files, cache_warmup_file, warmup, warmup_num, file_dim, file_aligned_dim);
        diskann::cout << "In the warmup file: " << cache_warmup_file << " File dim: " << file_dim
                      << " File aligned dim: " << file_aligned_dim << " Expected dim: " << warmup_dim
                      << " Expected aligned dim: " << warmup_aligned_dim << std::endl;

        if (file_dim != warmup_dim || file_aligned_dim != warmup_aligned_dim)
        {
            std::stringstream stream;
            stream << "Mismatched dimensions in sample file. file_dim = " << file_dim
                   << " file_aligned_dim: " << file_aligned_dim << " index_dim: " << warmup_dim
                   << " index_aligned_dim: " << warmup_aligned_dim << std::endl;
            diskann::cerr << stream.str();
            throw diskann::ANNException(stream.str(), -1);
        }
    }
    else
    {
        warmup = generateRandomWarmup<T>(warmup_num, warmup_dim, warmup_aligned_dim);
    }
    return warmup;
}
#endif

template <typename T>
T *load_warmup(const std::string &cache_warmup_file, uint64_t &warmup_num, uint64_t warmup_dim,
               uint64_t warmup_aligned_dim)
{
    T *warmup = nullptr;
    uint64_t file_dim, file_aligned_dim;

    if (file_exists(cache_warmup_file))
    {
        diskann::load_aligned_bin<T>(cache_warmup_file, warmup, warmup_num, file_dim, file_aligned_dim);
        if (file_dim != warmup_dim || file_aligned_dim != warmup_aligned_dim)
        {
            std::stringstream stream;
            stream << "Mismatched dimensions in sample file. file_dim = " << file_dim
                   << " file_aligned_dim: " << file_aligned_dim << " index_dim: " << warmup_dim
                   << " index_aligned_dim: " << warmup_aligned_dim << std::endl;
            throw diskann::ANNException(stream.str(), -1);
        }
    }
    else
    {
        warmup = generateRandomWarmup<T>(warmup_num, warmup_dim, warmup_aligned_dim);
    }
    return warmup;
}

/***************************************************
    Support for Merging Many Vamana Indices
 ***************************************************/

void read_idmap(const std::string &fname, std::vector<uint32_t> &ivecs)
{
    // The idmap file is a standard 1-D bin file (npts, dim=1, then npts
    // uint32_t ids). load_bin reads it through the storage backend, so this
    // works for both local and S3 paths. The previous hand-rolled reader
    // duplicated load_bin's header parsing plus a redundant file-size sanity
    // check (the size is already enforced by the backend), which we drop.
    std::unique_ptr<uint32_t[]> ids;
    size_t npts, dim;
    diskann::load_bin<uint32_t>(fname, ids, npts, dim);
    if (dim != 1)
    {
        std::stringstream stream;
        stream << "Error reading idmap file " << fname << ": expected 1-dimensional data, got dim=" << dim;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    ivecs.assign(ids.get(), ids.get() + npts);
}

int merge_shards(const std::vector<std::string> &vamana_names, const std::string &idmaps_prefix,
                 const std::string &idmaps_suffix, const uint64_t nshards, uint32_t max_degree,
                 const std::string &output_vamana, const std::string &medoids_file, bool use_filters,
                 const std::string &labels_to_medoids_file)
{
    if (vamana_names.size() != nshards)
        throw std::invalid_argument("number of shard index files does not match nshards");

    // Read ID maps
    std::vector<std::vector<uint32_t>> idmaps(nshards);
    for (uint64_t shard = 0; shard < nshards; shard++)
        read_idmap(idmaps_prefix + std::to_string(shard) + idmaps_suffix, idmaps[shard]);

    // find max node id
    size_t nnodes = 0;
    size_t nelems = 0;
    for (auto &idmap : idmaps)
    {
        for (auto &id : idmap)
        {
            nnodes = std::max(nnodes, (size_t)id);
        }
        nelems += idmap.size();
    }
    nnodes++;
    diskann::cout << "# nodes: " << nnodes << ", max. degree: " << max_degree << std::endl;

    // compute inverse map: node -> shards
    std::vector<std::pair<uint32_t, uint32_t>> node_shard;
    node_shard.reserve(nelems);
    for (size_t shard = 0; shard < nshards; shard++)
    {
        diskann::cout << "Creating inverse map -- shard #" << shard << std::endl;
        for (size_t idx = 0; idx < idmaps[shard].size(); idx++)
        {
            size_t node_id = idmaps[shard][idx];
            node_shard.push_back(std::make_pair((uint32_t)node_id, (uint32_t)shard));
        }
    }
    std::sort(node_shard.begin(), node_shard.end(), [](const auto &left, const auto &right) {
        return left.first < right.first || (left.first == right.first && left.second < right.second);
    });
    diskann::cout << "Finished computing node -> shards map" << std::endl;

    // will merge all the labels to medoids files of each shard into one
    // combined file
    if (use_filters)
    {
        std::unordered_map<uint32_t, std::vector<uint32_t>> global_label_to_medoids;

        for (size_t i = 0; i < nshards; i++)
        {
            std::string map_file = vamana_names[i] + "_labels_to_medoids.txt";
            auto mapping_reader = diskann::open_reader(map_file);

            std::string line, token;
            uint32_t line_cnt = 0;

            while (std::getline(*mapping_reader, line))
            {
                std::istringstream iss(line);
                uint32_t cnt = 0;
                uint32_t medoid = 0;
                uint32_t label = 0;
                while (std::getline(iss, token, ','))
                {
                    token.erase(std::remove(token.begin(), token.end(), '\n'), token.end());
                    token.erase(std::remove(token.begin(), token.end(), '\r'), token.end());

                    uint32_t token_as_num = std::stoul(token);

                    if (cnt == 0)
                        label = token_as_num;
                    else
                        medoid = token_as_num;
                    cnt++;
                }
                global_label_to_medoids[label].push_back(idmaps[i][medoid]);
                line_cnt++;
            }
        }

        // open_writer throws on failure, so no is_open() assert is needed.
        auto mapping_writer = diskann::open_writer(labels_to_medoids_file);
        for (auto iter : global_label_to_medoids)
        {
            *mapping_writer << iter.first << ", ";
            auto &vec = iter.second;
            for (uint32_t idx = 0; idx < vec.size() - 1; idx++)
            {
                *mapping_writer << vec[idx] << ", ";
            }
            *mapping_writer << vec[vec.size() - 1] << std::endl;
        }
        diskann::finalize_writer(labels_to_medoids_file, mapping_writer);
    }

    // create vamana readers via the storage backend (local + S3). The first
    // header field (expected_file_size) is now always written as 0 and must
    // not be relied upon; read and discard it to advance past the header.
    std::vector<std::unique_ptr<std::istream>> vamana_readers(nshards);
    auto read_exact = [&vamana_names](std::istream &reader, void *dst, size_t bytes, size_t shard,
                                      const char *what) {
        reader.read(static_cast<char *>(dst), static_cast<std::streamsize>(bytes));
        if (!reader)
        {
            std::stringstream message;
            message << "Failed to read " << what << " from shard #" << shard << " (" << vamana_names[shard]
                    << "): expected " << bytes << " bytes, got " << reader.gcount();
            throw diskann::ANNException(message.str(), -1);
        }
    };
    for (size_t i = 0; i < nshards; i++)
    {
        vamana_readers[i] = diskann::open_reader(vamana_names[i]);
        uint64_t expected_file_size;
        read_exact(*vamana_readers[i], &expected_file_size, sizeof(uint64_t), i, "index size header");
    }

    size_t vamana_metadata_size =
        sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint32_t) + sizeof(uint64_t); // expected file size + max degree +
                                                                                   // medoid_id + frozen_point info

    // Create the writer with an upper bound for the output size. S3 uses this
    // to select a part size that cannot exceed its 10,000-part limit.
    const size_t max_node_bytes = sizeof(uint32_t) + static_cast<size_t>(max_degree) * sizeof(uint32_t);
    const size_t expected_max_size = vamana_metadata_size + nnodes * max_node_bytes;
    auto output_storage = diskann::resolve_storage(output_vamana);
    auto merged_vamana_writer = output_storage.backend.open_write(output_storage.path, expected_max_size);

    size_t merged_index_size = vamana_metadata_size;
    size_t merged_index_frozen = 0;
    const uint64_t zero_size_header = 0;
    merged_vamana_writer->write((char *)&zero_size_header, sizeof(uint64_t));

    uint32_t output_width = max_degree;
    uint32_t max_input_width = 0;
    // read width from each vamana to advance buffer by sizeof(uint32_t) bytes
    for (size_t shard = 0; shard < nshards; ++shard)
    {
        uint32_t input_width;
        read_exact(*vamana_readers[shard], &input_width, sizeof(uint32_t), shard, "index width");
        max_input_width = input_width > max_input_width ? input_width : max_input_width;
    }

    diskann::cout << "Max input width: " << max_input_width << ", output width: " << output_width << std::endl;

    merged_vamana_writer->write((char *)&output_width, sizeof(uint32_t));

    // medoids file: standard 1-D bin (npts=nshards, ndims=1, then nshards
    // uint32_t medoid ids). Collect and flush via save_bin through the storage
    // backend instead of a raw ofstream.
    std::vector<uint32_t> medoids;
    medoids.reserve(nshards);

    uint64_t vamana_index_frozen = 0; // as of now the functionality to merge many overlapping vamana
                                      // indices is supported only for bulk indices without frozen point.
                                      // Hence the final index will also not have any frozen points.
    for (uint64_t shard = 0; shard < nshards; shard++)
    {
        uint32_t medoid;
        // read medoid
        read_exact(*vamana_readers[shard], &medoid, sizeof(uint32_t), shard, "medoid");
        read_exact(*vamana_readers[shard], &vamana_index_frozen, sizeof(uint64_t), shard, "frozen-point count");
        if (vamana_index_frozen != 0)
            throw diskann::ANNException("Merging shard indices with frozen points is not supported", -1);
        if (medoid >= idmaps[shard].size())
            throw diskann::ANNException("Invalid medoid in shard #" + std::to_string(shard), -1);
        // rename medoid
        medoid = idmaps[shard][medoid];

        medoids.push_back(medoid);
        // write renamed medoid as the merged index start (last shard wins)
        if (shard == (nshards - 1)) //--> uncomment if running hierarchical
            merged_vamana_writer->write((char *)&medoid, sizeof(uint32_t));
    }
    merged_vamana_writer->write((char *)&merged_index_frozen, sizeof(uint64_t));
    diskann::save_bin<uint32_t>(medoids_file, medoids.data(), nshards, 1);

    diskann::cout << "Starting merge" << std::endl;

    // Gopal. random_shuffle() is deprecated.
    std::random_device rng;
    std::mt19937 urng(rng());

    std::vector<bool> nhood_set(nnodes, 0);
    std::vector<uint32_t> final_nhood;

    uint32_t nnbrs = 0, shard_nnbrs = 0;
    uint32_t cur_id = 0;
    for (const auto &id_shard : node_shard)
    {
        uint32_t node_id = id_shard.first;
        uint32_t shard_id = id_shard.second;
        if (cur_id < node_id)
        {
            // Gopal. random_shuffle() is deprecated.
            std::shuffle(final_nhood.begin(), final_nhood.end(), urng);
            nnbrs = (uint32_t)(std::min)(final_nhood.size(), (uint64_t)max_degree);
            // write into merged stream
            merged_vamana_writer->write((char *)&nnbrs, sizeof(uint32_t));
            merged_vamana_writer->write((char *)final_nhood.data(), nnbrs * sizeof(uint32_t));
            merged_index_size += (sizeof(uint32_t) + nnbrs * sizeof(uint32_t));
            if (cur_id % 499999 == 1)
            {
                diskann::cout << "." << std::flush;
            }
            cur_id = node_id;
            nnbrs = 0;
            for (auto &p : final_nhood)
                nhood_set[p] = 0;
            final_nhood.clear();
        }
        read_exact(*vamana_readers[shard_id], &shard_nnbrs, sizeof(uint32_t), shard_id, "node degree");
        if (shard_nnbrs > max_input_width)
            throw diskann::ANNException("Invalid degree " + std::to_string(shard_nnbrs) + " in shard #" +
                                            std::to_string(shard_id) + " for node " + std::to_string(node_id),
                                        -1);

        std::vector<uint32_t> shard_nhood(shard_nnbrs);
        if (shard_nnbrs > 0)
            read_exact(*vamana_readers[shard_id], shard_nhood.data(), shard_nnbrs * sizeof(uint32_t), shard_id,
                       "node neighborhood");
        // rename nodes
        for (uint64_t j = 0; j < shard_nnbrs; j++)
        {
            if (shard_nhood[j] >= idmaps[shard_id].size())
                throw diskann::ANNException("Invalid neighbor id in shard #" + std::to_string(shard_id) +
                                                " for node " + std::to_string(node_id),
                                            -1);
            if (nhood_set[idmaps[shard_id][shard_nhood[j]]] == 0)
            {
                nhood_set[idmaps[shard_id][shard_nhood[j]]] = 1;
                final_nhood.emplace_back(idmaps[shard_id][shard_nhood[j]]);
            }
        }
    }

    // Gopal. random_shuffle() is deprecated.
    std::shuffle(final_nhood.begin(), final_nhood.end(), urng);
    nnbrs = (uint32_t)(std::min)(final_nhood.size(), (uint64_t)max_degree);
    // write into merged stream
    merged_vamana_writer->write((char *)&nnbrs, sizeof(uint32_t));
    if (nnbrs > 0)
    {
        merged_vamana_writer->write((char *)final_nhood.data(), nnbrs * sizeof(uint32_t));
    }
    merged_index_size += (sizeof(uint32_t) + nnbrs * sizeof(uint32_t));
    for (auto &p : final_nhood)
        nhood_set[p] = 0;
    final_nhood.clear();

    diskann::cout << "Expected size: " << merged_index_size << std::endl;

    // Explicitly finalize before returning. In particular, S3 multipart
    // completion happens here and any failure must propagate to the caller;
    // relying on the stream destructor would only log the error.
    output_storage.backend.finalize_write(*merged_vamana_writer);
    merged_vamana_writer.reset();

    // Do not report merge success unless the completed object is visible and
    // has exactly the number of bytes produced above. The caller uses success
    // as permission to delete the expensive shard indices.
    const auto output_info = output_storage.backend.head_object(output_storage.path);
    if (output_info.size != merged_index_size)
        throw diskann::ANNException("Merged index size mismatch for " + output_vamana + ": expected " +
                                        std::to_string(merged_index_size) + ", got " +
                                        std::to_string(output_info.size),
                                    -1);

    diskann::cout << "Finished merge" << std::endl;
    return 0;
}

int merge_shards(const std::string &vamana_prefix, const std::string &vamana_suffix, const std::string &idmaps_prefix,
                 const std::string &idmaps_suffix, const uint64_t nshards, uint32_t max_degree,
                 const std::string &output_vamana, const std::string &medoids_file, bool use_filters,
                 const std::string &labels_to_medoids_file)
{
    std::vector<std::string> vamana_names;
    vamana_names.reserve(nshards);
    for (uint64_t shard = 0; shard < nshards; ++shard)
        vamana_names.push_back(vamana_prefix + std::to_string(shard) + vamana_suffix);
    return merge_shards(vamana_names, idmaps_prefix, idmaps_suffix, nshards, max_degree, output_vamana, medoids_file,
                        use_filters, labels_to_medoids_file);
}

// Re-derive the number of shards produced by a WM_PARTITION_INIT step by
// probing for the sequential id-map files (<prefix>_subshard-<i>_ids_uint32.bin).
// Backend-aware via file_exists(), so it works over the local FS and S3.
size_t count_partitions(const std::string &merged_index_prefix)
{
    size_t num_parts = 0;
    while (file_exists(merged_index_prefix + "_subshard-" + std::to_string(num_parts) + "_ids_uint32.bin"))
        num_parts++;
    return num_parts;
}

// TODO: Make this a streaming implementation to avoid exceeding the memory
// budget
/* If the number of filters per point N exceeds the graph degree R,
  then it is difficult to have edges to all labels from this point.
  This function break up such dense points to have only a threshold of maximum
  T labels per point  It divides one graph nodes to multiple nodes and append
  the new nodes at the end. The dummy map contains the real graph id of the
  new nodes added to the graph */
template <typename T>
void breakup_dense_points(const std::string data_file, const std::string labels_file, uint32_t density,
                          const std::string out_data_file, const std::string out_labels_file,
                          const std::string out_metadata_file)
{
    std::string token, line;
    std::ifstream labels_stream(labels_file);
    T *data;
    uint64_t npts, ndims;
    diskann::load_bin<T>(data_file, data, npts, ndims);

    std::unordered_map<uint32_t, uint32_t> dummy_pt_ids;
    uint32_t next_dummy_id = (uint32_t)npts;

    uint32_t point_cnt = 0;

    std::vector<std::vector<uint32_t>> labels_per_point;
    labels_per_point.resize(npts);

    uint32_t dense_pts = 0;
    if (labels_stream.is_open())
    {
        while (getline(labels_stream, line))
        {
            std::stringstream iss(line);
            uint32_t lbl_cnt = 0;
            uint32_t label_host = point_cnt;
            while (getline(iss, token, ','))
            {
                if (lbl_cnt == density)
                {
                    if (label_host == point_cnt)
                        dense_pts++;
                    label_host = next_dummy_id;
                    labels_per_point.resize(next_dummy_id + 1);
                    dummy_pt_ids[next_dummy_id] = (uint32_t)point_cnt;
                    next_dummy_id++;
                    lbl_cnt = 0;
                }
                token.erase(std::remove(token.begin(), token.end(), '\n'), token.end());
                token.erase(std::remove(token.begin(), token.end(), '\r'), token.end());
                uint32_t token_as_num = std::stoul(token);
                labels_per_point[label_host].push_back(token_as_num);
                lbl_cnt++;
            }
            point_cnt++;
        }
    }
    diskann::cout << "fraction of dense points with >= " << density << " labels = " << (float)dense_pts / (float)npts
                  << std::endl;

    if (labels_per_point.size() != 0)
    {
        diskann::cout << labels_per_point.size() << " is the new number of points" << std::endl;
        std::ofstream label_writer(out_labels_file);
        assert(label_writer.is_open());
        for (uint32_t i = 0; i < labels_per_point.size(); i++)
        {
            for (uint32_t j = 0; j < (labels_per_point[i].size() - 1); j++)
            {
                label_writer << labels_per_point[i][j] << ",";
            }
            if (labels_per_point[i].size() != 0)
                label_writer << labels_per_point[i][labels_per_point[i].size() - 1];
            label_writer << std::endl;
        }
        label_writer.close();
    }

    if (dummy_pt_ids.size() != 0)
    {
        diskann::cout << dummy_pt_ids.size() << " is the number of dummy points created" << std::endl;

        T *ptr = (T *)std::realloc((void *)data, labels_per_point.size() * ndims * sizeof(T));
        if (ptr == nullptr)
        {
            diskann::cerr << "Realloc failed while creating dummy points" << std::endl;
            free(data);
            data = nullptr;
            throw new diskann::ANNException("Realloc failed while expanding data.", -1, __FUNCTION__, __FILE__,
                                            __LINE__);
        }
        else
        {
            data = ptr;
        }

        std::ofstream dummy_writer(out_metadata_file);
        assert(dummy_writer.is_open());
        for (auto i = dummy_pt_ids.begin(); i != dummy_pt_ids.end(); i++)
        {
            dummy_writer << i->first << "," << i->second << std::endl;
            std::memcpy(data + i->first * ndims, data + i->second * ndims, ndims * sizeof(T));
        }
        dummy_writer.close();
    }

    diskann::save_bin<T>(out_data_file, data, labels_per_point.size(), ndims);
}

void extract_shard_labels(const std::string &in_label_file, const std::string &shard_ids_bin,
                          const std::string &shard_label_file)
{ // assumes ith row is for ith
  // point in labels file
    diskann::cout << "Extracting labels for shard" << std::endl;

    uint32_t *ids = nullptr;
    uint64_t num_ids, tmp_dim;
    diskann::load_bin(shard_ids_bin, ids, num_ids, tmp_dim);

    uint32_t counter = 0, shard_counter = 0;
    std::string cur_line;

    std::ifstream label_reader(in_label_file);
    std::ofstream label_writer(shard_label_file);
    assert(label_reader.is_open());
    assert(label_reader.is_open());
    if (label_reader && label_writer)
    {
        while (std::getline(label_reader, cur_line))
        {
            if (shard_counter >= num_ids)
            {
                break;
            }
            if (counter == ids[shard_counter])
            {
                label_writer << cur_line << "\n";
                shard_counter++;
            }
            counter++;
        }
    }
    if (ids != nullptr)
        delete[] ids;
}

template <typename T, typename LabelT>
int build_merged_vamana_index(const disk_builder_extra_opts_t& extra_opts,
                              const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R,
                              double sampling_rate, double ram_budget, const index_artifacts_t &artifacts,
                              size_t build_pq_bytes, bool use_opq,
                              uint32_t num_threads, bool use_filters, const std::string &label_file,
                              const std::string &labels_to_medoids_file, const std::string &universal_label,
                              const uint32_t Lf)
{
    size_t base_num = data_file.num_points;
    size_t base_dim = data_file.dim;

    const auto full_index_memory =
        estimate_index_memory_usage(extra_opts, base_num, static_cast<uint32_t>(base_dim), sizeof(T), R);
    const double full_index_ram = full_index_memory.host_ram_bytes;

    using wm_t = diskann::DiskannBuildWorkMode;
    const bool has_partition_mode = work_mode_is_partitioned(extra_opts.work_mode);
    const bool use_native_vamana = extra_opts.graph.empty() || extra_opts.graph == "vamana";

    // Filtered construction is implemented only by the native Vamana builder.
    // dispatch_index_building does not consume labels, so accepting another
    // graph implementation here would silently build an unfiltered index.
    if (use_filters && !use_native_vamana)
        throw std::runtime_error("Filtered builds are supported only for the native Vamana graph");

    // Derive all artifact paths from the routing table.
    // The mem index is produced by partition_merge (partitioned) or build_graph (non-partitioned).
    std::string mem_index_path = artifacts.resolve_mem_index();
    std::string medoids_file = artifacts.resolve(Artifact::partition_merge) + "_medoids.bin";
    std::string centroids_file = artifacts.resolve(Artifact::partition_init) + "_centroids.bin";

    // Partition stage prefixes, resolved from artifacts.
    // For partitioned builds, each stage writes to its own prefix.
    // For non-partitioned builds, has_partition_mode is false and these are unused.
    // Note: mem_index_path already resolves to the partition_merge prefix (via
    // resolve_mem_index()), so no separate part_merge_prefix is needed here.
    std::string part_init_prefix = artifacts.resolve(Artifact::partition_init);

    // For partitioned builds, the shared temp location for INIT outputs.
    // All partition stages agree on where shard data lives: part_init_prefix.
    std::string merged_index_prefix;
    if (has_partition_mode)
    {
        // INIT writes shard data + centroids to part_init_prefix
        merged_index_prefix = part_init_prefix.empty() ? (mem_index_path + "_tempFiles") : part_init_prefix;
    }
    else
    {
        merged_index_prefix = mem_index_path + "_tempFiles";
    }

    // TODO: Make this honest when there is filter support
    // Skip one-shot path when any partition mode is active.
    if (!has_partition_mode && full_index_ram < ram_budget * 1024 * 1024 * 1024 &&
        full_index_memory.fits_in_device_memory())
    {
        diskann::cout << "Full index fits in RAM budget, should consume at most "
                      << full_index_ram / (1024 * 1024 * 1024) << "GiBs, so building in one shot" << std::endl;

        diskann::IndexWriteParameters paras = diskann::IndexWriteParametersBuilder(L, R)
                                                  .with_filter_list_size(Lf)
                                                  .with_saturate_graph(!extra_opts.graph_vamana_unsaturate)
                                                  .with_alpha(extra_opts.graph_vamana_alpha)
                                                  .with_max_occlusion_size(extra_opts.graph_max_candidates_size)
                                                  .with_num_threads(num_threads)
                                                  .build();
        if (use_native_vamana)
        {
            using TagT = uint32_t;
            diskann::Index<T, TagT, LabelT> _index(compareMetric, base_dim, base_num,
                                                   std::make_shared<diskann::IndexWriteParameters>(paras), nullptr,
                                                   defaults::NUM_FROZEN_POINTS_STATIC, false, false, false,
                                                   build_pq_bytes > 0, build_pq_bytes, use_opq, use_filters);
            if (!use_filters)
            {
                // Build from the in-memory mmaped buffer so that we respect
                // data_file.num_points (which may be < num_points_total_ when only
                // a prefix of the base file is being used). No temp compact file is
                // needed. NOTE: assumes build_pq_bytes == 0 (in-memory build overload
                // does not support PQ distance build).
                diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
                _index.build(mmaped_data_file.buf_as<T>(), base_num, std::vector<TagT>{});
            }
            else
            {
                // TODO
                // NOTE: the filtered path still relies on a path-based build which
                // reads num_points_total_ from the file header. When
                // data_file.num_points < num_points_total_ this is not yet supported
                // here (filtered build is out of scope for this refactor).
                if (universal_label != "")
                { //  indicates no universal label
                    LabelT unv_label_as_num = 0;
                    _index.set_universal_label(unv_label_as_num);
                }
                _index.build_filtered_index(data_file.path.c_str(), label_file, base_num);
            }
            _index.save(mem_index_path.c_str(), false, true);

            if (use_filters)
            {
                // need to copy the labels_to_medoids file to the specified input
                // file
                delete_file(labels_to_medoids_file);
                std::string mem_labels_to_medoid_file = mem_index_path + "_labels_to_medoids.txt";
                copy_file(mem_labels_to_medoid_file, labels_to_medoids_file);
                delete_file(mem_labels_to_medoid_file);
            }
        }
        else
        {
            dispatch_index_building<T>(extra_opts, data_file, compareMetric, paras, mem_index_path);
        }

        delete_file(medoids_file);
        delete_file(centroids_file);
        return 0;
    }

    // Partitioned build path
    // where the universal label is to be saved in the final graph
    std::string final_index_universal_label_file = mem_index_path + "_universal_label.txt";

    Timer timer;
    int num_parts = 0;
    bool did_partition = false;
    const auto validate_partitions_count = [&]() {
        if (static_cast<uint64_t>(num_parts) > extra_opts.max_partitions_count)
            throw std::runtime_error("num_parts " + std::to_string(num_parts) +
                                     " exceeds max_partitions_count " +
                                     std::to_string(extra_opts.max_partitions_count));
    };

    // --- Phase 1: Partition ---
    if (!has_partition_mode || (extra_opts.work_mode & wm_t::WM_PARTITION_INIT))
    {
        num_parts =
            partition_with_ram_budget<T>(data_file, sampling_rate, ram_budget, 2 * R / 3, merged_index_prefix, 2,
                                         extra_opts);
        validate_partitions_count();
        diskann::cout << timer.elapsed_seconds_for_step("partitioning data ") << std::endl;

        // partition_with_ram_budget writes centroids to
        // <merged_index_prefix>_centroids.bin. When merged_index_prefix already
        // IS the partition_init prefix (per-artifact routing), the file is
        // already at its final location and no rename is needed. Otherwise,
        // move it to the centroids artifact location.
        std::string cur_centroid_filepath = merged_index_prefix + "_centroids.bin";
        if (cur_centroid_filepath != centroids_file)
            rename_file(cur_centroid_filepath, centroids_file);
        did_partition = true;
    }

    if (extra_opts.work_mode & wm_t::WM_PARTITION_INIT)
        return 0;

    // --- Phase 2: Build indices on shards ---
    if (!has_partition_mode || (extra_opts.work_mode & wm_t::WM_PARTITION_BUILD_INDEX))
    {
        if (!did_partition)
        {
            // Re-derive num_parts from existing shard files
            num_parts = count_partitions(merged_index_prefix);
            validate_partitions_count();
        }

        int shard_start = 0;
        int shard_end = num_parts;
        if (extra_opts.work_mode & wm_t::WM_PARTITION_BUILD_INDEX)
        {
            if (static_cast<uint64_t>(extra_opts.partition_num) >=
                static_cast<uint64_t>(num_parts))
            {
                // Callers may schedule up to max_partitions_count jobs before
                // INIT determines the actual shard count. Jobs beyond the
                // actual count are successful no-ops.
                if (extra_opts.partition_num < extra_opts.max_partitions_count)
                    return 0;
                throw std::runtime_error("partition_num " + std::to_string(extra_opts.partition_num) +
                                         " is outside max_partitions_count " +
                                         std::to_string(extra_opts.max_partitions_count));
            }
            shard_start = static_cast<int>(extra_opts.partition_num);
            shard_end = shard_start + 1;
        }

        timer.reset();
        for (int p = shard_start; p < shard_end; p++)
        {
#if defined(DISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS) && defined(DISKANN_BUILD)
            MallocExtension::instance()->ReleaseFreeMemory();
#endif

            std::string shard_ids_file = merged_index_prefix + "_subshard-" + std::to_string(p) + "_ids_uint32.bin";
            std::string shard_labels_file = merged_index_prefix + "_subshard-" + std::to_string(p) + "_labels.txt";

            // Each shard may have its own BUILD_INDEX artifact prefix.
            std::string shard_index_file =
                artifacts.resolve(Artifact::partition_build_index, static_cast<size_t>(p)) + "_subshard-" +
                std::to_string(p) + "_mem.index";

            diskann::IndexWriteParameters low_degree_params = diskann::IndexWriteParametersBuilder(L, 2 * R / 3)
                                                              .with_filter_list_size(Lf)
                                                              .with_saturate_graph(false)
                                                              .with_num_threads(num_threads)
                                                              .build();

            uint64_t shard_base_pts = 0, shard_id_dim = 0;
            get_bin_metadata(shard_ids_file, shard_base_pts, shard_id_dim);
            if (shard_id_dim != 1)
                throw std::runtime_error("Invalid shard id-map dimension");

            if (use_native_vamana)
            {
                diskann::Index<T> _index(compareMetric, base_dim, shard_base_pts,
                                         std::make_shared<diskann::IndexWriteParameters>(low_degree_params), nullptr,
                                         defaults::NUM_FROZEN_POINTS_STATIC, false, false, false, build_pq_bytes > 0,
                                         build_pq_bytes, use_opq);
                if (!use_filters)
                {
                    // Populate the Index-owned buffer while scanning the base file.
                    // This avoids materializing and then rereading a shard .bin file.
                    const uint32_t populated =
                        retrieve_shard_data_from_ids<T>(data_file, shard_ids_file, _index, extra_opts);
                    if (populated != shard_base_pts)
                        throw std::runtime_error("Populated shard size does not match its id map");
                    _index.build(shard_base_pts);
                }
                else
                {
                    // The filtered path still uses the path-based build API.
                    diskann::TempFile shard_base_file(merged_index_prefix + "_subshard-" + std::to_string(p) + ".bin");
                    retrieve_shard_data_from_ids<T>(data_file, shard_ids_file, shard_base_file);
                    diskann::extract_shard_labels(label_file, shard_ids_file, shard_labels_file);
                    if (universal_label != "")
                    { //  indicates no universal label
                        LabelT unv_label_as_num = 0;
                        _index.set_universal_label(unv_label_as_num);
                    }
                    _index.build_filtered_index(shard_base_file.c_str(), shard_labels_file, shard_base_pts);
                }
                _index.save(shard_index_file.c_str(), false, true);
                // copy universal label file from first shard to the final destination
                // index, since all shards anyway share the universal label
                if (p == 0)
                {
                    std::string shard_universal_label_file = shard_index_file + "_universal_label.txt";
                    if (universal_label != "")
                    {
                        copy_file(shard_universal_label_file, final_index_universal_label_file);
                    }
                }
            }
            else
            {
                // Other graph builders consume contiguous vectors. Populate an
                // in-memory shard directly so a partitioned build does not
                // write and reread a temporary base file over network storage.
                if (base_dim != 0 && shard_base_pts > std::numeric_limits<size_t>::max() / base_dim)
                    throw std::runtime_error("Shard is too large to materialize in memory");
                auto shard_data = std::make_unique<T[]>(static_cast<size_t>(shard_base_pts) * base_dim);
                const uint32_t populated =
                    retrieve_shard_data_from_ids<T>(data_file, shard_ids_file, shard_data.get(), extra_opts);
                if (populated != shard_base_pts)
                    throw std::runtime_error("Populated shard size does not match its id map");
                dispatch_index_building<T>(extra_opts, shard_data.get(), populated, base_dim, compareMetric,
                                           low_degree_params, shard_index_file);
            }

        }
        diskann::cout << timer.elapsed_seconds_for_step("building indices on shards") << std::endl;
    }

    if (extra_opts.work_mode & wm_t::WM_PARTITION_BUILD_INDEX)
        return 0;

    // --- Phase 3: Merge shards ---
    if (!has_partition_mode || (extra_opts.work_mode & wm_t::WM_PARTITION_MERGE))
    {
        if (num_parts == 0)
        {
            // Re-derive num_parts from existing shard files
            num_parts = count_partitions(merged_index_prefix);
            validate_partitions_count();
        }

        timer.reset();
        // Read each shard index from its own BUILD_INDEX artifact prefix,
        // and shard ids from the shared INIT prefix.
        std::vector<std::string> shard_index_files;
        shard_index_files.reserve(num_parts);
        for (int p = 0; p < num_parts; ++p)
            shard_index_files.push_back(artifacts.resolve(Artifact::partition_build_index, static_cast<size_t>(p)) +
                                        "_subshard-" + std::to_string(p) + "_mem.index");
        const int merge_result =
            diskann::merge_shards(shard_index_files, merged_index_prefix + "_subshard-", "_ids_uint32.bin", num_parts,
                                  R, mem_index_path, medoids_file, use_filters, labels_to_medoids_file);
        if (merge_result != 0)
            throw std::runtime_error("Failed to merge shard indices (error " + std::to_string(merge_result) + ")");
        diskann::cout << timer.elapsed_seconds_for_step("merging indices") << std::endl;

        // Finish every operation that can make the MERGE stage fail before
        // deleting any shard index. These files are prohibitively expensive to
        // rebuild for large datasets and must remain available for a retry.
        // The MERGE stage owns both medoids and centroids: move the centroids
        // from the INIT prefix to the partition_merge prefix.
        std::string merge_prefix = artifacts.resolve(Artifact::partition_merge);
        std::string merge_centroids = merge_prefix + "_centroids.bin";
        if (centroids_file != merge_centroids && file_exists(centroids_file))
            rename_file(centroids_file, merge_centroids);

        // Delete auxiliary temporary files first. In particular, do not delete
        // a shard index and then discover an error while cleaning up one of its
        // associated files.
        for (int p = 0; p < num_parts; p++)
        {
            std::string shard_base_file = merged_index_prefix + "_subshard-" + std::to_string(p) + ".bin";
            std::string shard_id_file = merged_index_prefix + "_subshard-" + std::to_string(p) + "_ids_uint32.bin";
            delete_file(shard_base_file);
            delete_file(shard_id_file);

            if (use_filters)
            {
                std::string shard_labels_file =
                    merged_index_prefix + "_subshard-" + std::to_string(p) + "_labels.txt";
                const std::string &shard_index_file = shard_index_files[static_cast<size_t>(p)];
                delete_file(shard_labels_file);
                delete_file(shard_index_file + "_labels.txt");
                delete_file(shard_index_file + "_labels_to_medoids.txt");
                delete_file(shard_index_file + "_universal_label.txt");
            }
        }

        // Shard indices are the final artifacts removed: no subsequent merge
        // or finalization operation can fail after this point.
        for (const std::string &shard_index_file : shard_index_files)
            delete_file(shard_index_file);
    }

    return 0;
}

// General purpose support for DiskANN interface

// optimizes the beamwidth to maximize QPS for a given L_search subject to
// 99.9 latency not blowing up
template <typename T, typename CT, typename LabelT>
uint32_t optimize_beamwidth(std::unique_ptr<diskann::PQFlashIndex<T, CT, LabelT>> &pFlashIndex, T *tuning_sample,
                            uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L,
                            uint32_t nthreads, uint32_t start_bw)
{
    uint32_t cur_bw = start_bw;
    double max_qps = 0;
    uint32_t best_bw = start_bw;
    bool stop_flag = false;

    while (!stop_flag)
    {
        std::vector<uint64_t> tuning_sample_result_ids_64(tuning_sample_num, 0);
        std::vector<float> tuning_sample_result_dists(tuning_sample_num, 0);
        diskann::QueryStats *stats = new diskann::QueryStats[tuning_sample_num];

        auto s = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int64_t i = 0; i < (int64_t)tuning_sample_num; i++)
        {
            pFlashIndex->cached_beam_search(tuning_sample + (i * tuning_sample_aligned_dim), 1, L,
                                            tuning_sample_result_ids_64.data() + (i * 1),
                                            tuning_sample_result_dists.data() + (i * 1), cur_bw, false, stats + i);
        }
        auto e = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> diff = e - s;
        double qps = (1.0f * (float)tuning_sample_num) / (1.0f * (float)diff.count());

        double lat_999 = diskann::get_percentile_stats<float>(
            stats, tuning_sample_num, 0.999f, [](const diskann::QueryStats &stats) { return stats.total_us; });

        double mean_latency = diskann::get_mean_stats<float>(
            stats, tuning_sample_num, [](const diskann::QueryStats &stats) { return stats.total_us; });

        if (qps > max_qps && lat_999 < (15000) + mean_latency * 2)
        {
            max_qps = qps;
            best_bw = cur_bw;
            cur_bw = (uint32_t)(std::ceil)((float)cur_bw * 1.1f);
        }
        else
        {
            stop_flag = true;
        }
        if (cur_bw > 64)
            stop_flag = true;

        delete[] stats;
    }
    return best_bw;
}

namespace
{
template <typename T> constexpr SeparateElementType separate_element_type()
{
    if constexpr (std::is_same_v<T, int8_t>) return SeparateElementType::int8;
    if constexpr (std::is_same_v<T, uint8_t>) return SeparateElementType::uint8;
    if constexpr (std::is_same_v<T, float>) return SeparateElementType::float32;
    if constexpr (std::is_same_v<T, diskann::float16_t>) return SeparateElementType::float16;
    throw std::invalid_argument("Unsupported element type for separate graph/vector layout");
}

uint64_t checked_mul(uint64_t a, uint64_t b, const char *what)
{
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::overflow_error(std::string(what) + " overflow");
    return a * b;
}

uint64_t checked_add(uint64_t a, uint64_t b, const char *what)
{
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::overflow_error(std::string(what) + " overflow");
    return a + b;
}

void write_fixed_width_neighborhood(char *destination, uint64_t max_degree,
                                    std::span<const location_t> neighbors)
{
    if (neighbors.size() > max_degree)
        throw std::logic_error("Graph degree exceeds fixed-width disk record");
    // UINT32_MAX has all bits set, so one fill initializes every unused slot.
    std::memset(destination, 0xff, max_degree * sizeof(uint32_t));
    if (!neighbors.empty())
        std::memcpy(destination, neighbors.data(), neighbors.size() * sizeof(uint32_t));
}

struct disk_layout_vector_gather_times_t
{
    float gather_seconds = 0;
    float encode_seconds = 0;
};

template <typename T> class disk_layout_vector_source
{
  public:
    enum class mode_t { raw, pre_encoded, fused };

    disk_layout_vector_source(const fbin_file_t &data_file, mode_t mode,
                              const disk_vector_codec_t *codec = nullptr,
                              const std::string &encoded_path = {}, size_t working_set_bytes = 0)
        : data_file_(data_file), mode_(mode), codec_(codec),
          payload_bytes_(mode == mode_t::raw ? data_file.dim * sizeof(T) : codec ? codec->code_size() : 0),
          working_set_bytes_(working_set_bytes == 0 ? 256ULL * 1024 * 1024 : working_set_bytes)
    {
        if (payload_bytes_ == 0)
            throw std::invalid_argument("Disk layout vector payload size is zero");
#ifndef _WINDOWS
        const std::string logical_path = mode == mode_t::pre_encoded ? encoded_path : data_file.path;
        auto rp = resolve_storage(logical_path);
        const std::string local_path = mode == mode_t::pre_encoded
                                           ? rp.backend.ensure_local(rp.path)
                                           : ensure_local_fbin(data_file.path, data_file.num_points);
        reader_ = std::make_unique<layout_vector_reader_t>(local_path, get_file_size(local_path));
#else
        if (mode != mode_t::raw)
            throw std::runtime_error("Compressed disk-vector layout creation is not implemented on Windows");
#endif
    }

    uint64_t payload_bytes() const { return payload_bytes_; }
    bool compressed() const { return mode_ != mode_t::raw; }

    disk_layout_vector_gather_times_t gather(std::span<const layout_node_task_t> tasks, char *destinations)
    {
        disk_layout_vector_gather_times_t times;
#ifndef _WINDOWS
        Timer timer;
        if (mode_ == mode_t::raw)
        {
            gather_layout_vectors(*reader_, payload_bytes_, tasks, destinations, 8);
            times.gather_seconds = timer.elapsed_seconds();
            return times;
        }
        if (mode_ == mode_t::pre_encoded)
        {
            gather_layout_vectors(*reader_, payload_bytes_, tasks, destinations,
                                  disk_encoded_vector_header_t::SIZE);
            times.gather_seconds = timer.elapsed_seconds();
            return times;
        }

        if (tasks.empty())
            return times;

        const uint64_t raw_bytes = static_cast<uint64_t>(data_file_.dim) * sizeof(T);
        // Two raw buffers are needed to gather batch N+1 while batch N is being
        // converted and encoded. Keep the complete pipeline inside the caller's
        // working-set budget.
        const uint64_t per_row = 2 * raw_bytes + static_cast<uint64_t>(data_file_.dim) * sizeof(float) +
                                 payload_bytes_;
        const uint64_t destination_space = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1;
        const uint64_t max_rows_by_destination = destination_space / raw_bytes;
        if (max_rows_by_destination == 0)
            throw std::overflow_error("A raw vector exceeds the gather destination range");
        const size_t batch_capacity = static_cast<size_t>((std::min)(
            static_cast<uint64_t>(tasks.size()),
            (std::min)((std::max)(uint64_t{1}, working_set_bytes_ / per_row), max_rows_by_destination)));

        struct gather_batch_t
        {
            std::vector<T> typed;
            std::vector<layout_node_task_t> tasks;
            size_t first = 0;
            size_t count = 0;
        };
        std::array<gather_batch_t, 2> batches;
        for (auto &batch : batches)
        {
            batch.typed.resize(batch_capacity * data_file_.dim);
            batch.tasks.reserve(batch_capacity);
        }
        std::vector<float> converted(batch_capacity * data_file_.dim);
        std::vector<uint8_t> encoded(batch_capacity * payload_bytes_);

        auto prepare_batch = [&](gather_batch_t &batch, size_t first) {
            batch.first = first;
            batch.count = (std::min)(batch_capacity, tasks.size() - first);
            batch.tasks.resize(batch.count);
            for (size_t i = 0; i < batch.count; ++i)
                batch.tasks[i] = {tasks[first + i].id, static_cast<uint32_t>(i * raw_bytes)};
        };
        auto gather_batch = [&](gather_batch_t &batch) {
            Timer gather_timer;
            gather_layout_vectors(*reader_, raw_bytes, batch.tasks,
                                  reinterpret_cast<char *>(batch.typed.data()), 8);
            return gather_timer.elapsed_seconds();
        };

        size_t current = 0;
        prepare_batch(batches[current], 0);
        times.gather_seconds += gather_batch(batches[current]);
        for (;;)
        {
            gather_batch_t &batch = batches[current];
            const size_t next_first = batch.first + batch.count;
            const bool has_next = next_first < tasks.size();
            std::future<float> pending_gather;
            if (has_next)
            {
                gather_batch_t *next = &batches[1 - current];
                prepare_batch(*next, next_first);
                pending_gather = std::async(std::launch::async, [&gather_batch, next]() {
                    return gather_batch(*next);
                });
            }

            timer.reset();
            convert_types<T, float>(batch.typed.data(), converted.data(), batch.count, data_file_.dim);
            codec_->encode(batch.count, converted.data(), encoded.data());
            times.encode_seconds += timer.elapsed_seconds();
            timer.reset();
            for (size_t i = 0; i < batch.count; ++i)
                std::memcpy(destinations + tasks[batch.first + i].destination,
                            encoded.data() + i * payload_bytes_, payload_bytes_);
            times.gather_seconds += timer.elapsed_seconds();

            if (!has_next)
                break;
            times.gather_seconds += pending_gather.get();
            current = 1 - current;
        }
#else
        (void)tasks;
        (void)destinations;
#endif
        return times;
    }

  private:
    const fbin_file_t &data_file_;
    mode_t mode_;
    const disk_vector_codec_t *codec_;
    uint64_t payload_bytes_;
    size_t working_set_bytes_;
#ifndef _WINDOWS
    std::unique_ptr<layout_vector_reader_t> reader_;
#endif
};

// Uses mmap when a useful part of the graph fits in available RAM, otherwise
// reads graph records through the bounded asynchronous page reader used for
// vectors.
class disk_layout_graph_source_t
{
  public:
    disk_layout_graph_source_t(const std::string &path, size_t expected_num_points)
    {
#ifndef _WINDOWS
        auto resolved = resolve_storage(path);
        local_path_ = resolved.backend.ensure_local(resolved.path);
        file_size_ = get_file_size(local_path_);
        const uint64_t available_bytes = available_memory_bytes();
        const bool use_mmap = should_mmap_graph(file_size_, available_bytes);
        diskann::cout << "Graph gather source: " << (use_mmap ? "mmap" : "asynchronous reads")
                      << " (graph=" << file_size_ << "B, available memory=" << available_bytes << "B)"
                      << std::endl;
        if (use_mmap)
        {
            mmaped_graph_ = std::make_unique<mmaped_graph_t>(local_path_, expected_num_points);
            return;
        }

        constexpr uint64_t header_size = sizeof(size_t) + 2 * sizeof(uint32_t) + sizeof(size_t);
        if (file_size_ < header_size)
            throw std::runtime_error("Disk layout graph is smaller than its header");
        if (expected_num_points > std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("Disk layout graph node ids do not fit in uint32_t");

        cached_ifstream input(local_path_, 64ULL * 1024 * 1024);
        size_t ignored_file_size = 0;
        input.read(reinterpret_cast<char *>(&ignored_file_size), sizeof(ignored_file_size));
        input.read(reinterpret_cast<char *>(&max_degree_), sizeof(max_degree_));
        input.read(reinterpret_cast<char *>(&start_), sizeof(start_));
        input.read(reinterpret_cast<char *>(&frozen_points_), sizeof(frozen_points_));
        if (max_degree_ == std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("Disk layout graph has an invalid maximum degree");

        const uint64_t fixed_stride = (static_cast<uint64_t>(max_degree_) + 1) * sizeof(uint32_t);
        const bool fixed_size_fits = expected_num_points <= std::numeric_limits<uint64_t>::max() / fixed_stride;
        fixed_degree_ = max_degree_ != 0 && expected_num_points != 0 && fixed_size_fits &&
                        file_size_ - header_size == expected_num_points * fixed_stride;
        if (!fixed_degree_)
        {
            record_offsets_.reserve(expected_num_points + 1);
            uint64_t offset = header_size;
            std::array<char, 1024 * 1024> scratch{};
            for (size_t id = 0; id < expected_num_points; ++id)
            {
                if (file_size_ - offset < sizeof(uint32_t))
                    throw std::runtime_error("Disk layout graph has a truncated node degree");
                record_offsets_.push_back(offset);
                uint32_t degree = 0;
                input.read(reinterpret_cast<char *>(&degree), sizeof(degree));
                offset += sizeof(degree);
                const uint64_t neighbor_bytes = static_cast<uint64_t>(degree) * sizeof(uint32_t);
                if (degree > max_degree_ || neighbor_bytes > file_size_ - offset)
                    throw std::runtime_error("Disk layout graph has an invalid neighbor list");
                uint64_t remaining = neighbor_bytes;
                while (remaining != 0)
                {
                    const uint64_t bytes = (std::min)(remaining, static_cast<uint64_t>(scratch.size()));
                    input.read(scratch.data(), bytes);
                    remaining -= bytes;
                }
                offset += neighbor_bytes;
            }
            record_offsets_.push_back(offset);
            if (offset != file_size_)
                throw std::runtime_error("Disk layout graph node count does not match the data set");
        }
        num_nodes_ = static_cast<uint32_t>(expected_num_points);
        reader_ = std::make_unique<layout_vector_reader_t>(local_path_, file_size_);
#else
        mmaped_graph_ = std::make_unique<mmaped_graph_t>(path, expected_num_points);
#endif
    }

    size_t num_nodes() const { return mmaped_graph_ ? mmaped_graph_->num_nodes() : num_nodes_; }
    uint32_t start() const { return mmaped_graph_ ? mmaped_graph_->start() : start_; }
    size_t num_frozen_points() const
    {
        return mmaped_graph_ ? mmaped_graph_->num_frozen_points() : frozen_points_;
    }
    uint32_t max_observed_degree() const
    {
        return mmaped_graph_ ? mmaped_graph_->max_observed_degree() : max_degree_;
    }

    void gather(std::span<const layout_node_task_t> tasks, char *destinations, uint32_t destination_offset)
    {
        if (mmaped_graph_)
        {
            for (const auto &task : tasks)
            {
                if (task.id >= mmaped_graph_->num_nodes())
                    throw std::out_of_range("Mmaped disk layout graph task id is out of range");
                if (static_cast<uint64_t>(task.destination) + destination_offset >
                    std::numeric_limits<uint32_t>::max())
                    throw std::overflow_error("Mmaped disk layout graph destination exceeds the chunk limit");
            }
            const int gather_threads = gather_thread_count(tasks.size());
#pragma omp parallel for schedule(static) num_threads(gather_threads)
            for (int64_t task_number = 0; task_number < static_cast<int64_t>(tasks.size()); ++task_number)
            {
                const layout_node_task_t &task = tasks[static_cast<size_t>(task_number)];
                char *node_buf = destinations + task.destination;
                const auto neighbors = mmaped_graph_->get_neighbours(task.id);
                write_fixed_width_neighborhood(node_buf + destination_offset,
                                                mmaped_graph_->max_observed_degree(), neighbors);
            }
            return;
        }

#ifndef _WINDOWS
        struct scatter_t
        {
            uint16_t page_offset;
            uint16_t length;
            uint32_t destination;
        };
        for (size_t index = 1; index < tasks.size(); ++index)
            if (tasks[index].id < tasks[index - 1].id)
                throw std::invalid_argument("Disk layout graph tasks must be sorted by id");

        std::vector<uint64_t> pages;
        std::vector<std::vector<scatter_t>> scatters;
        pages.reserve(reader_->queue_depth());
        scatters.reserve(reader_->queue_depth());
        auto flush = [&]() {
            reader_->read_pages(pages);
            for (size_t slot = 0; slot < pages.size(); ++slot)
            {
                const char *page = reader_->pages() + slot * layout_vector_reader_t::read_alignment;
                for (const auto &scatter : scatters[slot])
                    std::memcpy(destinations + scatter.destination, page + scatter.page_offset, scatter.length);
            }
            pages.clear();
            scatters.clear();
        };

        const uint64_t header_size = sizeof(size_t) + 2 * sizeof(uint32_t) + sizeof(size_t);
        const uint64_t fixed_stride = (static_cast<uint64_t>(max_degree_) + 1) * sizeof(uint32_t);
        for (const auto &task : tasks)
        {
            if (task.id >= num_nodes_)
                throw std::out_of_range("Disk layout graph task id is out of range");
            const uint64_t task_destination = static_cast<uint64_t>(task.destination) + destination_offset;
            if (task_destination > std::numeric_limits<uint32_t>::max())
                throw std::overflow_error("Disk layout graph destination exceeds the chunk limit");
            std::memset(destinations + task_destination, 0xff,
                        static_cast<size_t>(max_degree_) * sizeof(uint32_t));
            uint64_t source;
            uint64_t remaining;
            if (fixed_degree_)
            {
                source = header_size + static_cast<uint64_t>(task.id) * fixed_stride + sizeof(uint32_t);
                remaining = static_cast<uint64_t>(max_degree_) * sizeof(uint32_t);
            }
            else
            {
                source = record_offsets_[task.id] + sizeof(uint32_t);
                remaining = record_offsets_[task.id + 1] - source;
            }
            uint64_t destination = task_destination;
            while (remaining != 0)
            {
                const uint64_t page = source & ~(static_cast<uint64_t>(layout_vector_reader_t::read_alignment) - 1);
                if (pages.empty() || pages.back() != page)
                {
                    if (pages.size() == reader_->queue_depth())
                        flush();
                    pages.push_back(page);
                    scatters.emplace_back();
                }
                const uint16_t page_offset = static_cast<uint16_t>(source - page);
                const uint16_t length = static_cast<uint16_t>((std::min)(
                    remaining, static_cast<uint64_t>(layout_vector_reader_t::read_alignment - page_offset)));
                scatters.back().push_back({page_offset, length, static_cast<uint32_t>(destination)});
                source += length;
                destination += length;
                remaining -= length;
            }
        }
        if (!pages.empty())
            flush();
#else
        throw std::logic_error("Windows graph source was not initialized for mmap gathering");
#endif
    }

  private:
    static int gather_thread_count(size_t task_count)
    {
        constexpr size_t io_threads_per_compute_thread = 4;
        const size_t compute_threads = static_cast<size_t>((std::max)(1, omp_get_max_threads()));
        const size_t requested = compute_threads > static_cast<size_t>(INT_MAX) / io_threads_per_compute_thread
                                     ? static_cast<size_t>(INT_MAX)
                                     : compute_threads * io_threads_per_compute_thread;
        return static_cast<int>((std::max)(size_t{1}, (std::min)(task_count, requested)));
    }

#ifndef _WINDOWS
    static uint64_t available_memory_bytes()
    {
        // MemAvailable includes reclaimable page cache and is a better estimate
        // for an mmap working set than MemFree. Fall back to the currently
        // available physical-page count on systems without procfs.
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t kib = 0;
        std::string unit;
        while (meminfo >> key >> kib >> unit)
        {
            if (key == "MemAvailable:")
                return kib > std::numeric_limits<uint64_t>::max() / 1024
                           ? std::numeric_limits<uint64_t>::max()
                           : kib * 1024;
        }

        const long pages = sysconf(_SC_AVPHYS_PAGES);
        const long page_size = sysconf(_SC_PAGESIZE);
        if (pages <= 0 || page_size <= 0)
            return 0;
        const uint64_t available_pages = static_cast<uint64_t>(pages);
        return available_pages > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(page_size)
                   ? std::numeric_limits<uint64_t>::max()
                   : available_pages * static_cast<uint64_t>(page_size);
    }

    static bool should_mmap_graph(uint64_t graph_bytes, uint64_t available_bytes)
    {
        // mmap remains useful when the kernel can retain at least half of the
        // graph; unlike an eager load it can evict the other pages as needed.
        return graph_bytes != 0 && available_bytes >= graph_bytes / 2 + graph_bytes % 2;
    }
#endif

    std::string local_path_;
    uint64_t file_size_ = 0;
    uint32_t num_nodes_ = 0;
    uint32_t max_degree_ = 0;
    uint32_t start_ = 0;
    size_t frozen_points_ = 0;
    bool fixed_degree_ = false;
    std::vector<uint64_t> record_offsets_;
#ifndef _WINDOWS
    std::unique_ptr<layout_vector_reader_t> reader_;
#endif
    std::unique_ptr<mmaped_graph_t> mmaped_graph_;
};

void write_separate_metadata_block(std::ostream &writer, const SeparateDiskLayoutMetadata &metadata,
                                   uint64_t block_size)
{
    std::ostringstream encoded(std::ios::binary);
    write_separate_disk_layout_metadata(encoded, metadata);
    const std::string bytes = encoded.str();
    if (bytes.size() > block_size)
        throw std::invalid_argument("Separate layout metadata does not fit in metadata block");
    std::vector<char> block(block_size, 0);
    std::memcpy(block.data(), bytes.data(), bytes.size());
    writer.write(block.data(), block.size());
}

struct separate_layout_geometry_t
{
    uint64_t point_count;
    uint64_t max_degree;
    uint64_t graph_record_bytes;
    uint64_t graph_nodes_per_block;
    uint64_t vector_bytes;
    uint64_t vectors_per_block;
    uint64_t blocks_per_vector;
    uint64_t graph_blocks;
    uint64_t vector_blocks;
    uint64_t graph_file_size;
    uint64_t vector_file_size;
};

template <typename T>
separate_layout_geometry_t make_separate_layout_geometry(const fbin_file_t &data_file, const mmaped_graph_t &graph,
                                                         uint64_t graph_block_size, uint64_t vector_block_size,
                                                         uint64_t vector_payload_bytes)
{
    auto valid_block_size = [](uint64_t size) { return size >= 4096 && (size & (size - 1)) == 0; };
    if (!valid_block_size(graph_block_size) || !valid_block_size(vector_block_size))
        throw std::invalid_argument("Graph and vector block sizes must be powers of two and at least 4096 bytes");
    if (data_file.num_points > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("Separate layout currently requires uint32 point IDs");
    if (graph.num_nodes() != data_file.num_points)
        throw std::invalid_argument("Graph and base point counts differ");

    separate_layout_geometry_t result{};
    result.point_count = data_file.num_points;
    result.max_degree = graph.max_observed_degree();
    result.graph_record_bytes = checked_mul(result.max_degree, sizeof(uint32_t), "graph record size");
    if (result.graph_record_bytes > graph_block_size)
        throw std::invalid_argument("A graph record does not fit in one graph block");
    if (graph.max_range_of_graph() > result.max_degree)
        throw std::logic_error("Graph degree exceeds recorded maximum");
    result.graph_nodes_per_block = graph_block_size / result.graph_record_bytes;
    result.vector_bytes = vector_payload_bytes;
    if (result.vector_bytes == 0)
        throw std::invalid_argument("Zero-dimensional vectors are unsupported");
    result.vectors_per_block =
        result.vector_bytes <= vector_block_size ? vector_block_size / result.vector_bytes : 0;
    result.blocks_per_vector = result.vector_bytes <= vector_block_size
                                   ? 0
                                   : checked_add(result.vector_bytes, vector_block_size - 1, "vector packing") /
                                         vector_block_size;
    result.graph_blocks = result.point_count == 0
                              ? 0
                              : (result.point_count - 1) / result.graph_nodes_per_block + 1;
    result.vector_blocks = result.vectors_per_block != 0
                               ? (result.point_count == 0
                                      ? 0
                                      : (result.point_count - 1) / result.vectors_per_block + 1)
                               : checked_mul(result.point_count, result.blocks_per_vector, "vector block count");
    result.graph_file_size = checked_add(
        graph_block_size, checked_mul(result.graph_blocks, graph_block_size, "graph file size"), "graph file size");
    result.vector_file_size = checked_add(vector_block_size,
                                          checked_mul(result.vector_blocks, vector_block_size, "vector file size"),
                                          "vector file size");
    return result;
}

template <typename T>
SeparateDiskLayoutMetadata make_separate_layout_metadata(const fbin_file_t &data_file, const mmaped_graph_t &graph,
                                                         const separate_layout_geometry_t &geometry,
                                                         uint64_t graph_block_size, uint64_t vector_block_size,
                                                         SeparatePhysicalOrder physical_order,
                                                         uint64_t mapping_version,
                                                         const disk_vector_codec_metadata_t *codec_metadata)
{
    SeparateDiskLayoutMetadata metadata;
    metadata.build_id = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    metadata.graph_block_size = graph_block_size;
    metadata.vector_block_size = vector_block_size;
    metadata.point_count = geometry.point_count;
    metadata.data_dim = data_file.dim;
    metadata.element_type = static_cast<uint64_t>(separate_element_type<T>());
    metadata.element_width = sizeof(T);
    metadata.medoid = graph.start();
    metadata.frozen_point_count = graph.num_frozen_points();
    metadata.frozen_location = metadata.frozen_point_count == 1 ? graph.start() : 0;
    metadata.graph_record_bytes = geometry.graph_record_bytes;
    metadata.max_degree = geometry.max_degree;
    metadata.graph_nodes_per_block = geometry.graph_nodes_per_block;
    metadata.vector_bytes = geometry.vector_bytes;
    metadata.vectors_per_block = geometry.vectors_per_block;
    metadata.blocks_per_vector = geometry.blocks_per_vector;
    metadata.physical_order = static_cast<uint64_t>(physical_order);
    metadata.mapping_version = mapping_version;
    metadata.graph_file_size = geometry.graph_file_size;
    metadata.vector_file_size = geometry.vector_file_size;
    if (codec_metadata)
    {
        metadata.vector_storage = static_cast<uint64_t>(SeparateVectorStorage::faiss_flat_code);
        metadata.codec_identity = codec_metadata->codec_identity;
        metadata.build_id = codec_metadata->build_id;
    }
    return metadata;
}

std::pair<std::vector<uint32_t>, std::vector<uint32_t>> make_separate_permutations(
    const blocks_mapping_t &mapping, uint64_t point_count)
{
    std::pair<std::vector<uint32_t>, std::vector<uint32_t>> result;
    result.first.resize(point_count);
    result.second.resize(point_count);
    for (uint64_t position = 0; position < point_count; ++position)
    {
        const uint32_t id = mapping.block2idx_[position];
        if (id == blocks_mapping_t::EMPTY)
            throw std::logic_error("Block assignment contains an empty physical position");
        result.second[position] = id;
        result.first[id] = static_cast<uint32_t>(position);
    }
    return result;
}
} // namespace

template <typename T>
void create_separate_disk_layout_with_source(const fbin_file_t &data_file, const std::string &mem_index_file,
                                             const std::string &graph_file, uint64_t graph_block_size,
                                             uint64_t vector_block_size,
                                             disk_layout_vector_source<T> &vector_source,
                                             const disk_vector_codec_metadata_t *codec_metadata)
{
    mmaped_graph_t graph(mem_index_file, data_file.num_points);
    const uint64_t payload_bytes = vector_source.payload_bytes();
    const auto geometry = make_separate_layout_geometry<T>(data_file, graph, graph_block_size, vector_block_size,
                                                           payload_bytes);
    const auto metadata = make_separate_layout_metadata<T>(
        data_file, graph, geometry, graph_block_size, vector_block_size, SeparatePhysicalOrder::identity, 1,
        codec_metadata);
    const std::string vector_file = separate_vector_path(graph_file);

    try
    {
        auto graph_writer = open_writer(graph_file, geometry.graph_file_size);
        auto vector_writer = open_writer(vector_file, geometry.vector_file_size);
        write_separate_metadata_block(*graph_writer, metadata, graph_block_size);
        write_separate_metadata_block(*vector_writer, metadata, vector_block_size);

        Timer graph_layout_timer;
        std::vector<char> graph_block(graph_block_size, 0);
        for (uint64_t block = 0; block < geometry.graph_blocks; ++block)
        {
            std::fill(graph_block.begin(), graph_block.end(), 0);
            for (uint64_t slot = 0; slot < geometry.graph_nodes_per_block; ++slot)
            {
                const uint64_t id = block * geometry.graph_nodes_per_block + slot;
                if (id >= geometry.point_count)
                    break;
                const auto neighbors = graph.get_neighbours(static_cast<uint32_t>(id));
                char *record = graph_block.data() + slot * geometry.graph_record_bytes;
                write_fixed_width_neighborhood(record, geometry.max_degree, neighbors);
            }
            graph_writer->write(graph_block.data(), graph_block.size());
        }
        diskann::cout << graph_layout_timer.elapsed_seconds_for_step("creating separate graph layout") << std::endl;

        Timer vector_layout_timer;
        disk_layout_vector_gather_times_t vector_times;
        std::vector<char> vector_block(vector_block_size, 0);
        if (geometry.vectors_per_block != 0)
        {
            for (uint64_t block = 0; block < geometry.vector_blocks; ++block)
            {
                std::fill(vector_block.begin(), vector_block.end(), 0);
                const uint64_t first_id = block * geometry.vectors_per_block;
                const size_t count = static_cast<size_t>((std::min)(geometry.vectors_per_block,
                                                                    geometry.point_count - first_id));
                std::vector<layout_node_task_t> tasks(count);
                for (size_t slot = 0; slot < count; ++slot)
                    tasks[slot] = {static_cast<uint32_t>(first_id + slot),
                                   static_cast<uint32_t>(slot * geometry.vector_bytes)};
                const auto block_times = vector_source.gather(tasks, vector_block.data());
                vector_times.gather_seconds += block_times.gather_seconds;
                vector_times.encode_seconds += block_times.encode_seconds;
                vector_writer->write(vector_block.data(), vector_block.size());
            }
        }
        else
        {
            const uint64_t padded_bytes = geometry.blocks_per_vector * vector_block_size;
            std::vector<char> padded_vector(padded_bytes, 0);
            for (uint64_t id = 0; id < geometry.point_count; ++id)
            {
                std::fill(padded_vector.begin(), padded_vector.end(), 0);
                const layout_node_task_t task{static_cast<uint32_t>(id), 0};
                const auto block_times = vector_source.gather(
                    std::span<const layout_node_task_t>(&task, 1), padded_vector.data());
                vector_times.gather_seconds += block_times.gather_seconds;
                vector_times.encode_seconds += block_times.encode_seconds;
                vector_writer->write(padded_vector.data(), padded_vector.size());
            }
        }
        diskann::cout << vector_layout_timer.elapsed_seconds_for_step("creating separate vector layout")
                      << " (gather=" << vector_times.gather_seconds
                      << ", encode=" << vector_times.encode_seconds << ")" << std::endl;

        finalize_writer(graph_file, graph_writer);
        finalize_writer(vector_file, vector_writer);
    }
    catch (...)
    {
        delete_file(graph_file);
        delete_file(vector_file);
        throw;
    }
    diskann::cout << "Separate graph/vector index written to " << graph_file << " and " << vector_file << std::endl;
}

template <typename T>
void create_separate_disk_layout(const fbin_file_t &data_file, const std::string &mem_index_file,
                                 const std::string &graph_file, uint64_t graph_block_size,
                                 uint64_t vector_block_size)
{
    disk_layout_vector_source<T> vector_source(data_file, disk_layout_vector_source<T>::mode_t::raw);
    create_separate_disk_layout_with_source<T>(data_file, mem_index_file, graph_file, graph_block_size,
                                               vector_block_size, vector_source, nullptr);
}

template <typename T>
void create_separate_disk_layout_with_source(const fbin_file_t &data_file, const std::string &mem_index_file,
                                 const std::string &graph_file, uint64_t graph_block_size,
                                 uint64_t vector_block_size, const blocks_mapping_t &graph_block_mapping,
                                 const blocks_mapping_t &vector_block_mapping,
                                 disk_layout_vector_source<T> &vector_source,
                                 const disk_vector_codec_metadata_t *codec_metadata)
{
    mmaped_graph_t graph(mem_index_file, data_file.num_points);
    graph.advise_random_access();
    const uint64_t payload_bytes = vector_source.payload_bytes();
    const auto geometry = make_separate_layout_geometry<T>(data_file, graph, graph_block_size, vector_block_size,
                                                           payload_bytes);

    graph_block_mapping.validate();
    vector_block_mapping.validate();
    if (graph_block_mapping.idx2block_.size() != geometry.point_count ||
        graph_block_mapping.points_per_block_ != geometry.graph_nodes_per_block)
        throw std::invalid_argument("Graph block assignment capacity does not match graph layout capacity");
    const uint64_t vector_points_per_block = geometry.vectors_per_block != 0 ? geometry.vectors_per_block : 1;
    if (vector_block_mapping.idx2block_.size() != geometry.point_count ||
        vector_block_mapping.points_per_block_ != vector_points_per_block)
        throw std::invalid_argument("Vector block assignment capacity does not match vector layout capacity");

    const auto metadata = make_separate_layout_metadata<T>(data_file, graph, geometry, graph_block_size,
        vector_block_size, SeparatePhysicalOrder::separate_position_maps, 2, codec_metadata);
    const std::string vector_file = separate_vector_path(graph_file);
    const std::string position_map_file = separate_position_map_path(graph_file);
    const std::string id_map_file = separate_id_map_path(graph_file);
    const std::string vector_position_map_file = separate_vector_position_map_path(graph_file);
    const std::string vector_id_map_file = separate_vector_id_map_path(graph_file);

    try
    {
        auto graph_writer = open_writer(graph_file, geometry.graph_file_size);
        auto vector_writer = open_writer(vector_file, geometry.vector_file_size);
        write_separate_metadata_block(*graph_writer, metadata, graph_block_size);
        write_separate_metadata_block(*vector_writer, metadata, vector_block_size);

        auto graph_permutations = make_separate_permutations(graph_block_mapping, geometry.point_count);
        std::vector<uint32_t> graph_position_by_id = std::move(graph_permutations.first);
        std::vector<uint32_t> graph_id_by_position = std::move(graph_permutations.second);
        auto vector_permutations = make_separate_permutations(vector_block_mapping, geometry.point_count);
        std::vector<uint32_t> vector_position_by_id = std::move(vector_permutations.first);
        std::vector<uint32_t> vector_id_by_position = std::move(vector_permutations.second);

        Timer graph_layout_timer;
        constexpr uint64_t graph_chunk_bytes = 4ULL * 1024 * 1024 * 1024;
        if (graph_block_size > graph_chunk_bytes)
            throw std::invalid_argument("A mapped graph block exceeds the layout chunk size");
        const uint64_t graph_blocks_per_chunk =
            (std::max)(uint64_t{1}, graph_chunk_bytes / graph_block_size);
        const uint64_t max_graph_chunk_blocks =
            (std::min)(geometry.graph_blocks, graph_blocks_per_chunk);
        std::vector<char> graph_chunk(max_graph_chunk_blocks * graph_block_size);
        std::vector<layout_node_task_t> graph_tasks;
        graph_tasks.reserve(static_cast<size_t>((std::min)(geometry.point_count,
            checked_mul(max_graph_chunk_blocks, geometry.graph_nodes_per_block,
                        "graph layout task capacity"))));

        for (uint64_t first_block = 0; first_block < geometry.graph_blocks;
             first_block += graph_blocks_per_chunk)
        {
            Timer chunk_timer;
            const uint64_t chunk_blocks =
                (std::min)(graph_blocks_per_chunk, geometry.graph_blocks - first_block);
            const size_t chunk_size = static_cast<size_t>(chunk_blocks * graph_block_size);
            std::memset(graph_chunk.data(), 0, chunk_size);
            const uint64_t first_position = first_block * geometry.graph_nodes_per_block;
            const size_t chunk_points = static_cast<size_t>((std::min)(
                geometry.point_count - first_position, chunk_blocks * geometry.graph_nodes_per_block));
            graph_tasks.resize(chunk_points);

#pragma omp parallel for schedule(static)
            for (int64_t local = 0; local < static_cast<int64_t>(chunk_points); ++local)
            {
                const uint64_t local_position = static_cast<uint64_t>(local);
                const uint64_t destination =
                    (local_position / geometry.graph_nodes_per_block) * graph_block_size +
                    (local_position % geometry.graph_nodes_per_block) * geometry.graph_record_bytes;
                graph_tasks[static_cast<size_t>(local)] = {
                    graph_id_by_position[first_position + local_position], static_cast<uint32_t>(destination)};
            }
            const float prepare_seconds = chunk_timer.elapsed_seconds();
            chunk_timer.reset();

            std::sort(graph_tasks.begin(), graph_tasks.end(),
                      [](const layout_node_task_t &left, const layout_node_task_t &right) {
                          return left.id < right.id;
                      });
            const float sort_seconds = chunk_timer.elapsed_seconds();
            chunk_timer.reset();

#pragma omp parallel for schedule(static)
            for (int64_t task_number = 0; task_number < static_cast<int64_t>(graph_tasks.size()); ++task_number)
            {
                const layout_node_task_t &task = graph_tasks[static_cast<size_t>(task_number)];
                const auto neighbors = graph.get_neighbours(task.id);
                char *record = graph_chunk.data() + task.destination;
                write_fixed_width_neighborhood(record, geometry.max_degree, neighbors);
            }
            const float populate_seconds = chunk_timer.elapsed_seconds();
            chunk_timer.reset();

            graph_writer->write(graph_chunk.data(), chunk_size);
            const float write_seconds = chunk_timer.elapsed_seconds();
            diskann::cout << "Separate graph blocks #" << first_block + chunk_blocks
                          << " written; chunk seconds: prepare=" << prepare_seconds
                          << ", sort=" << sort_seconds << ", graph=" << populate_seconds
                          << ", write=" << write_seconds << std::endl;
        }
        diskann::cout << graph_layout_timer.elapsed_seconds_for_step("creating separate graph layout") << std::endl;

        Timer vector_layout_timer;
#ifndef _WINDOWS
        constexpr uint64_t vector_chunk_bytes = 4ULL * 1024 * 1024 * 1024;
        if (geometry.vector_bytes > std::numeric_limits<uint32_t>::max() ||
            vector_block_size > vector_chunk_bytes)
            throw std::invalid_argument("Mapped separate-layout vectors or vector blocks exceed gather limits");

        std::vector<layout_node_task_t> vector_tasks;
        if (geometry.vectors_per_block != 0)
        {
            const uint64_t blocks_per_chunk =
                (std::max)(uint64_t{1}, vector_chunk_bytes / vector_block_size);
            const uint64_t max_chunk_blocks = (std::min)(geometry.vector_blocks, blocks_per_chunk);
            std::vector<char> vector_chunk(max_chunk_blocks * vector_block_size);
            vector_tasks.reserve(static_cast<size_t>((std::min)(geometry.point_count,
                checked_mul(max_chunk_blocks, geometry.vectors_per_block,
                            "vector gather task capacity"))));

            for (uint64_t first_block = 0; first_block < geometry.vector_blocks;
                 first_block += blocks_per_chunk)
            {
                Timer chunk_timer;
                const uint64_t chunk_blocks =
                    (std::min)(blocks_per_chunk, geometry.vector_blocks - first_block);
                const size_t chunk_size = static_cast<size_t>(chunk_blocks * vector_block_size);
                std::memset(vector_chunk.data(), 0, chunk_size);
                const uint64_t first_position = first_block * geometry.vectors_per_block;
                const size_t chunk_points = static_cast<size_t>((std::min)(
                    geometry.point_count - first_position, chunk_blocks * geometry.vectors_per_block));
                vector_tasks.resize(chunk_points);

#pragma omp parallel for schedule(static)
                for (int64_t local = 0; local < static_cast<int64_t>(chunk_points); ++local)
                {
                    const uint64_t local_position = static_cast<uint64_t>(local);
                    const uint64_t destination =
                        (local_position / geometry.vectors_per_block) * vector_block_size +
                        (local_position % geometry.vectors_per_block) * geometry.vector_bytes;
                    vector_tasks[static_cast<size_t>(local)] = {
                        vector_id_by_position[first_position + local_position],
                        static_cast<uint32_t>(destination)};
                }
                const float prepare_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                std::sort(vector_tasks.begin(), vector_tasks.end(),
                          [](const layout_node_task_t &left, const layout_node_task_t &right) {
                              return left.id < right.id;
                          });
                const float sort_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                const auto vector_times = vector_source.gather(vector_tasks, vector_chunk.data());
                const float vector_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                vector_writer->write(vector_chunk.data(), chunk_size);
                const float write_seconds = chunk_timer.elapsed_seconds();
                diskann::cout << "Separate vector blocks #" << first_block + chunk_blocks
                              << " written; chunk seconds: prepare=" << prepare_seconds
                              << ", sort=" << sort_seconds << ", vectors=" << vector_seconds
                              << " (gather=" << vector_times.gather_seconds
                              << ", encode=" << vector_times.encode_seconds << "), write=" << write_seconds
                              << std::endl;
            }
        }
        else
        {
            const uint64_t padded_bytes = checked_mul(geometry.blocks_per_vector, vector_block_size,
                                                       "padded vector size");
            if (padded_bytes > vector_chunk_bytes)
                throw std::invalid_argument("A padded mapped vector exceeds the gather chunk size");
            const uint64_t vectors_per_chunk =
                (std::max)(uint64_t{1}, vector_chunk_bytes / padded_bytes);
            const uint64_t max_chunk_points = (std::min)(geometry.point_count, vectors_per_chunk);
            std::vector<char> vector_chunk(max_chunk_points * padded_bytes);
            vector_tasks.reserve(static_cast<size_t>(max_chunk_points));

            for (uint64_t first_position = 0; first_position < geometry.point_count;
                 first_position += vectors_per_chunk)
            {
                Timer chunk_timer;
                const size_t chunk_points = static_cast<size_t>((std::min)(
                    vectors_per_chunk, geometry.point_count - first_position));
                const size_t chunk_size = static_cast<size_t>(chunk_points * padded_bytes);
                std::memset(vector_chunk.data(), 0, chunk_size);
                vector_tasks.resize(chunk_points);

#pragma omp parallel for schedule(static)
                for (int64_t local = 0; local < static_cast<int64_t>(chunk_points); ++local)
                {
                    const uint64_t local_position = static_cast<uint64_t>(local);
                    vector_tasks[static_cast<size_t>(local)] = {
                        vector_id_by_position[first_position + local_position],
                        static_cast<uint32_t>(local_position * padded_bytes)};
                }
                const float prepare_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                std::sort(vector_tasks.begin(), vector_tasks.end(),
                          [](const layout_node_task_t &left, const layout_node_task_t &right) {
                              return left.id < right.id;
                          });
                const float sort_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                const auto vector_times = vector_source.gather(vector_tasks, vector_chunk.data());
                const float vector_seconds = chunk_timer.elapsed_seconds();
                chunk_timer.reset();
                vector_writer->write(vector_chunk.data(), chunk_size);
                const float write_seconds = chunk_timer.elapsed_seconds();
                diskann::cout << "Separate vectors #" << first_position + chunk_points
                              << " written; chunk seconds: prepare=" << prepare_seconds
                              << ", sort=" << sort_seconds << ", vectors=" << vector_seconds
                              << " (gather=" << vector_times.gather_seconds
                              << ", encode=" << vector_times.encode_seconds << "), write=" << write_seconds
                              << std::endl;
            }
        }
#else
        std::vector<char> vector_block(vector_block_size, 0);
        if (geometry.vectors_per_block != 0)
        {
            for (uint64_t block = 0; block < geometry.vector_blocks; ++block)
            {
                std::fill(vector_block.begin(), vector_block.end(), 0);
                for (uint64_t slot = 0; slot < geometry.vectors_per_block; ++slot)
                {
                    const uint64_t position = block * geometry.vectors_per_block + slot;
                    if (position >= geometry.point_count)
                        break;
                    const layout_node_task_t task{vector_id_by_position[position],
                                                  static_cast<uint32_t>(slot * geometry.vector_bytes)};
                    vector_source.gather(std::span<const layout_node_task_t>(&task, 1), vector_block.data());
                }
                vector_writer->write(vector_block.data(), vector_block.size());
            }
        }
        else
        {
            const uint64_t padded_bytes = geometry.blocks_per_vector * vector_block_size;
            std::vector<char> padded_vector(padded_bytes, 0);
            for (uint64_t position = 0; position < geometry.point_count; ++position)
            {
                std::fill(padded_vector.begin(), padded_vector.end(), 0);
                const layout_node_task_t task{vector_id_by_position[position], 0};
                vector_source.gather(std::span<const layout_node_task_t>(&task, 1), padded_vector.data());
                vector_writer->write(padded_vector.data(), padded_vector.size());
            }
        }
#endif
        diskann::cout << vector_layout_timer.elapsed_seconds_for_step("creating separate vector layout") << std::endl;

        finalize_writer(graph_file, graph_writer);
        finalize_writer(vector_file, vector_writer);
        save_bin(position_map_file, graph_position_by_id.data(), geometry.point_count, 1);
        save_bin(id_map_file, graph_id_by_position.data(), geometry.point_count, 1);
        save_bin(vector_position_map_file, vector_position_by_id.data(), geometry.point_count, 1);
        save_bin(vector_id_map_file, vector_id_by_position.data(), geometry.point_count, 1);
    }
    catch (...)
    {
        delete_file(graph_file);
        delete_file(vector_file);
        delete_file(position_map_file);
        delete_file(id_map_file);
        delete_file(vector_position_map_file);
        delete_file(vector_id_map_file);
        throw;
    }
    diskann::cout << "Separate graph/vector index written to " << graph_file << " and " << vector_file << std::endl;
}

template <typename T>
void create_separate_disk_layout(const fbin_file_t &data_file, const std::string &mem_index_file,
                                 const std::string &graph_file, uint64_t graph_block_size,
                                 uint64_t vector_block_size, const blocks_mapping_t &graph_block_mapping,
                                 const blocks_mapping_t &vector_block_mapping)
{
    disk_layout_vector_source<T> vector_source(data_file, disk_layout_vector_source<T>::mode_t::raw);
    create_separate_disk_layout_with_source<T>(data_file, mem_index_file, graph_file, graph_block_size,
                                               vector_block_size, graph_block_mapping, vector_block_mapping,
                                               vector_source, nullptr);
}

template <typename T>
void create_disk_layout_with_source(const fbin_file_t& data_file, const std::string mem_index_file,
                                    const std::string output_file, const blocks_mapping_t *block_mapping,
                                    disk_layout_vector_source<T> &vector_source,
                                    const disk_vector_codec_metadata_t *codec_metadata)
{
    size_t npts_64 = data_file.num_points, ndims_64 = data_file.dim;
    const uint64_t payload_bytes = vector_source.payload_bytes();

    disk_layout_graph_source_t graph(mem_index_file, data_file.num_points);
    assert (graph.num_nodes() == data_file.num_points);

    uint32_t width_u32 = graph.max_observed_degree();
    uint64_t medoid, max_node_len, nnodes_per_sector;
    medoid = graph.start();
    auto vamana_frozen_loc = medoid;
    const uint64_t graph_bytes = static_cast<uint64_t>(width_u32) * sizeof(uint32_t);
    max_node_len = payload_bytes + graph_bytes;
    if (max_node_len > std::numeric_limits<uint32_t>::max())
        throw ANNException("Combined node record exceeds the layout gather limit", -1);
    nnodes_per_sector = defaults::SECTOR_LEN / max_node_len;
    if (block_mapping && nnodes_per_sector == 0)
        throw ANNException("Block assignment is unsupported when a combined node spans multiple blocks", -1);
    if (block_mapping &&
        (block_mapping->idx2block_.size() != npts_64 || block_mapping->points_per_block_ != nnodes_per_sector))
        throw ANNException("Block assignment capacity does not match combined layout geometry", -1);

    diskann::cout << "medoid: " << medoid << "B" << std::endl;
    diskann::cout << "max_node_len: " << max_node_len << "B" << std::endl;
    diskann::cout << "nnodes_per_sector: " << nnodes_per_sector << "B" << std::endl;


    // Number of data sectors (the metadata occupies one additional sector).
    // Records larger than a sector are padded to a whole number of sectors and
    // stored one record at a time, matching the geometry used by the reader.
    const uint64_t sectors_per_node =
        nnodes_per_sector == 0 ? DIV_ROUND_UP(max_node_len, defaults::SECTOR_LEN) : 1;
    const uint64_t n_sectors = nnodes_per_sector == 0
                                   ? checked_mul(npts_64, sectors_per_node, "combined layout sector count")
                                   : npts_64 / nnodes_per_sector + (npts_64 % nnodes_per_sector != 0);
    const uint64_t disk_index_file_size = checked_mul(
        checked_add(n_sectors, 1, "combined layout metadata sector"), defaults::SECTOR_LEN,
        "combined disk index file size");

    std::vector<uint64_t> output_file_meta;
    output_file_meta.push_back(defaults::SECTOR_LEN);
    output_file_meta.push_back(npts_64);
    output_file_meta.push_back(ndims_64);
    output_file_meta.push_back(medoid);
    output_file_meta.push_back(max_node_len);
    output_file_meta.push_back(nnodes_per_sector);
    output_file_meta.push_back(graph.num_frozen_points());
    output_file_meta.push_back(vamana_frozen_loc);
    //Keep for compatibility
    size_t starter_centrs_num = 0;
    output_file_meta.push_back(starter_centrs_num);
    auto append_reorder_data=false;
    output_file_meta.push_back((uint64_t)append_reorder_data);
    output_file_meta.push_back(disk_index_file_size);
    // The extension is mandatory: its version distinguishes sentinel-terminated
    // graph records from the obsolete leading-degree format.
    output_file_meta.push_back(DISK_VECTOR_LAYOUT_EXTENSION_MAGIC);
    output_file_meta.push_back(DISK_VECTOR_LAYOUT_EXTENSION_VERSION);
    output_file_meta.push_back(static_cast<uint64_t>(codec_metadata ? disk_vector_storage_kind::faiss_flat_code
                                                                    : disk_vector_storage_kind::raw));
    output_file_meta.push_back(ndims_64);
    output_file_meta.push_back(static_cast<uint64_t>(codec_metadata ? codec_metadata->element_type
                                                                    : disk_vector_element_type_for<T>()));
    output_file_meta.push_back(codec_metadata ? codec_metadata->element_width : sizeof(T));
    output_file_meta.push_back(payload_bytes);
    output_file_meta.push_back(codec_metadata ? codec_metadata->codec_identity : 0);
    output_file_meta.push_back(codec_metadata ? codec_metadata->build_id : 0);

    auto diskann_writer = diskann::open_writer(output_file, disk_index_file_size);
    write_disk_index_meta_sector(*diskann_writer, output_file_meta);

    diskann::cout << "# sectors: " << n_sectors << std::endl;

    // A large chunk amortizes sorting and gives more opportunities to combine
    // vectors sharing a source page. The completed chunk is still emitted by a
    // single ordered write and no temporary files are used.
    constexpr uint64_t layout_chunk_bytes = 4ULL * 1024 * 1024 * 1024;
    const uint64_t sectors_per_chunk =
        (std::max)(uint64_t{1}, layout_chunk_bytes / defaults::SECTOR_LEN);

    std::vector<layout_node_task_t> tasks;
    uint64_t next_progress_sector = 0;
    if (nnodes_per_sector == 0)
    {
        const uint64_t padded_node_len = checked_mul(sectors_per_node, defaults::SECTOR_LEN,
                                                     "padded combined node size");
        // task.destination is uint32_t, so keep every destination within its
        // representable 4 GiB window. A single unusually large record remains
        // valid because its destination is zero.
        const uint64_t nodes_per_chunk = padded_node_len >= layout_chunk_bytes
                                             ? 1
                                             : (std::max)(uint64_t{1}, layout_chunk_bytes / padded_node_len);
        const uint64_t max_chunk_nodes = (std::min)(npts_64, nodes_per_chunk);
        std::vector<char> chunk_buf(checked_mul(max_chunk_nodes, padded_node_len,
                                                "multi-sector layout chunk size"));
        tasks.reserve(static_cast<size_t>(max_chunk_nodes));

        for (uint64_t first_node = 0; first_node < npts_64; first_node += nodes_per_chunk)
        {
            Timer stage_timer;
            const uint64_t chunk_nodes = (std::min)(nodes_per_chunk, npts_64 - first_node);
            const size_t chunk_size = static_cast<size_t>(checked_mul(
                chunk_nodes, padded_node_len, "multi-sector layout write size"));
            std::memset(chunk_buf.data(), 0, chunk_size);
            tasks.resize(static_cast<size_t>(chunk_nodes));
            for (uint64_t node = 0; node < chunk_nodes; ++node)
                tasks[static_cast<size_t>(node)] = {
                    static_cast<uint32_t>(first_node + node),
                    static_cast<uint32_t>(node * padded_node_len)};
            const float prepare_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();

            // IDs are already ascending in the identity multi-sector layout.
            graph.gather(tasks, chunk_buf.data(), static_cast<uint32_t>(payload_bytes));
            const float graph_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();
            const auto vector_times = vector_source.gather(tasks, chunk_buf.data());
            const float vector_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();
            diskann_writer->write(chunk_buf.data(), chunk_size);
            const float write_seconds = stage_timer.elapsed_seconds();

            const uint64_t first_sector = first_node * sectors_per_node;
            if (first_sector >= next_progress_sector)
            {
                diskann::cout << "Sector #" << first_sector + chunk_nodes * sectors_per_node
                              << " written; chunk seconds: prepare=" << prepare_seconds
                              << ", sort=0, graph=" << graph_seconds << ", vectors=" << vector_seconds
                              << " (gather=" << vector_times.gather_seconds
                              << ", encode=" << vector_times.encode_seconds << "), write="
                              << write_seconds << std::endl;
                next_progress_sector = first_sector + 100000;
            }
        }
    }
    else
    {
        const uint64_t max_chunk_sectors = (std::min)(n_sectors, sectors_per_chunk);
        std::vector<char> chunk_buf(max_chunk_sectors * defaults::SECTOR_LEN);
        tasks.reserve(static_cast<size_t>(max_chunk_sectors * nnodes_per_sector));

        for (uint64_t first_sector = 0; first_sector < n_sectors; first_sector += sectors_per_chunk)
        {
            Timer stage_timer;
            const uint64_t chunk_sectors = (std::min)(sectors_per_chunk, n_sectors - first_sector);
            const size_t chunk_size = chunk_sectors * defaults::SECTOR_LEN;
            memset(chunk_buf.data(), 0, chunk_size);
            const uint64_t first_node = first_sector * nnodes_per_sector;
            const size_t chunk_nodes = static_cast<size_t>(
                (std::min)(npts_64 - first_node, chunk_sectors * nnodes_per_sector));
            tasks.resize(chunk_nodes);

#pragma omp parallel for schedule(static)
            for (int64_t chunk_sector = 0; chunk_sector < static_cast<int64_t>(chunk_sectors); ++chunk_sector)
            {
                const uint64_t sector = first_sector + static_cast<uint64_t>(chunk_sector);
                const uint64_t first_id = sector * nnodes_per_sector;
                const size_t nodes_in_sector = static_cast<size_t>((std::min)(
                    nnodes_per_sector, npts_64 - first_id));
                const std::span<const uint32_t> block_idxs = block_mapping
                    ? block_mapping->block_idxs(static_cast<uint32_t>(sector))
                    : std::span<const uint32_t>();
                for (size_t node_num = 0; node_num < nodes_in_sector; ++node_num)
                {
                    const uint32_t idx = block_mapping ? block_idxs[node_num]
                                                       : static_cast<uint32_t>(first_id + node_num);
                    assert(idx != blocks_mapping_t::EMPTY);
                    const size_t task_number = static_cast<size_t>(chunk_sector) * nnodes_per_sector + node_num;
                    tasks[task_number] = {
                        idx, static_cast<uint32_t>(static_cast<size_t>(chunk_sector) * defaults::SECTOR_LEN +
                                                   node_num * max_node_len)};
                }
            }
            const float prepare_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();

            std::sort(tasks.begin(), tasks.end(), [](const layout_node_task_t &left, const layout_node_task_t &right) {
                return left.id < right.id;
            });
            const float sort_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();

            // Sorted ids produce ascending graph reads for either the asynchronous
            // reader or mmap page faults.
            graph.gather(tasks, chunk_buf.data(), static_cast<uint32_t>(payload_bytes));
            const float graph_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();

            const auto vector_times = vector_source.gather(tasks, chunk_buf.data());
            const float vector_seconds = stage_timer.elapsed_seconds();
            stage_timer.reset();

            diskann_writer->write(chunk_buf.data(), chunk_size);
            const float write_seconds = stage_timer.elapsed_seconds();
            if (first_sector >= next_progress_sector)
            {
                diskann::cout << "Sector #" << first_sector + chunk_sectors << " written; chunk seconds: prepare="
                              << prepare_seconds << ", sort=" << sort_seconds << ", graph=" << graph_seconds
                              << ", vectors=" << vector_seconds << " (gather=" << vector_times.gather_seconds
                              << ", encode=" << vector_times.encode_seconds << "), write=" << write_seconds << std::endl;
                next_progress_sector = first_sector + 100000;
            }
        }
    }

    diskann::finalize_writer(output_file, diskann_writer);
    // Save mappings only for a physically mapped layout.
    if (block_mapping)
    {
        diskann::save_bin(output_file + "_idx2block_map.ibin", block_mapping->idx2block_.data(), data_file.num_points, 1);
        diskann::save_bin(output_file + "_block2idx_map.ibin", block_mapping->block2idx_.data(), n_sectors, nnodes_per_sector);
    }
    diskann::cout << "Output disk index file written to " << output_file << std::endl;
}

template <typename T>
void create_disk_layout(const fbin_file_t& data_file, const std::string mem_index_file,
                        const std::string output_file, const blocks_mapping_t& block_mapping)
{
    disk_layout_vector_source<T> vector_source(data_file, disk_layout_vector_source<T>::mode_t::raw);
    create_disk_layout_with_source<T>(data_file, mem_index_file, output_file, &block_mapping, vector_source, nullptr);
}

template <typename T>
void create_disk_layout(const fbin_file_t& data_file, const std::string mem_index_file, const std::string output_file,
                        const std::string reorder_data_file)
{
    // Reorder data belonged to the removed legacy disk-PQ layout. Route the
    // supported raw writer through the same versioned sentinel format used by
    // the build pipeline.
    if (!reorder_data_file.empty())
        throw ANNException("External reorder data is unsupported by the current disk layout", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    disk_layout_vector_source<T> vector_source(data_file, disk_layout_vector_source<T>::mode_t::raw);
    create_disk_layout_with_source<T>(data_file, mem_index_file, output_file, nullptr, vector_source, nullptr);
    return;

    uint32_t npts, ndims;

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    T* base_vecs = mmaped_data_file.buf_as<T>();
    size_t npts_64 = data_file.num_points, ndims_64 = data_file.dim;


    // Check if we need to append data for re-ordering
    bool append_reorder_data = false;
    std::ifstream reorder_data_reader;

    uint32_t npts_reorder_file = 0, ndims_reorder_file = 0;
    if (reorder_data_file != std::string(""))
    {
        append_reorder_data = true;
        size_t reorder_data_file_size = get_file_size(reorder_data_file);
        reorder_data_reader.exceptions(std::ofstream::failbit | std::ofstream::badbit);

        try
        {
            reorder_data_reader.open(reorder_data_file, std::ios::binary);
            reorder_data_reader.read((char *)&npts_reorder_file, sizeof(uint32_t));
            reorder_data_reader.read((char *)&ndims_reorder_file, sizeof(uint32_t));
            if (npts_reorder_file != npts)
                throw ANNException("Mismatch in num_points between reorder "
                                   "data file and base file",
                                   -1, __FUNCSIG__, __FILE__, __LINE__);
            if (reorder_data_file_size != 8 + sizeof(float) * (size_t)npts_reorder_file * (size_t)ndims_reorder_file)
                throw ANNException("Discrepancy in reorder data file size ", -1, __FUNCSIG__, __FILE__, __LINE__);
        }
        catch (std::system_error &e)
        {
            throw FileException(reorder_data_file, e, __FUNCSIG__, __FILE__, __LINE__);
        }
    }

    // read graph via mmap (no seeking)
    mmaped_graph_t graph(mem_index_file, data_file.num_points);
    assert(graph.num_nodes() == data_file.num_points);

    uint32_t width_u32 = graph.max_observed_degree();
    uint64_t vamana_frozen_num = graph.num_frozen_points(), vamana_frozen_loc = 0;
    uint64_t medoid = graph.start();
    if (vamana_frozen_num == 1)
        vamana_frozen_loc = medoid;
    uint64_t max_node_len, nnodes_per_sector;
    max_node_len = ((uint64_t)width_u32 * sizeof(uint32_t)) + (ndims_64 * sizeof(T));
    nnodes_per_sector = defaults::SECTOR_LEN / max_node_len; // 0 if max_node_len > SECTOR_LEN

    diskann::cout << "medoid: " << medoid << "B" << std::endl;
    diskann::cout << "max_node_len: " << max_node_len << "B" << std::endl;
    diskann::cout << "nnodes_per_sector: " << nnodes_per_sector << "B" << std::endl;


    // defaults::SECTOR_LEN buffer for each sector
    std::unique_ptr<char[]> sector_buf = std::make_unique<char[]>(defaults::SECTOR_LEN);
    std::unique_ptr<char[]> multisector_buf = std::make_unique<char[]>(ROUND_UP(max_node_len, defaults::SECTOR_LEN));
    std::unique_ptr<char[]> node_buf = std::make_unique<char[]>(max_node_len);

    // number of sectors (1 for meta data)
    uint64_t n_sectors = nnodes_per_sector > 0 ? ROUND_UP(npts_64, nnodes_per_sector) / nnodes_per_sector
                                               : npts_64 * DIV_ROUND_UP(max_node_len, defaults::SECTOR_LEN);
    uint64_t n_reorder_sectors = 0;
    uint64_t n_data_nodes_per_sector = 0;

    if (append_reorder_data)
    {
        n_data_nodes_per_sector = defaults::SECTOR_LEN / (ndims_reorder_file * sizeof(float));
        n_reorder_sectors = ROUND_UP(npts_64, n_data_nodes_per_sector) / n_data_nodes_per_sector;
    }
    uint64_t disk_index_file_size = (n_sectors + n_reorder_sectors + 1) * defaults::SECTOR_LEN;

    std::vector<uint64_t> output_file_meta;
    output_file_meta.push_back(defaults::SECTOR_LEN);
    output_file_meta.push_back(npts_64);
    output_file_meta.push_back(ndims_64);
    output_file_meta.push_back(medoid);
    output_file_meta.push_back(max_node_len);
    output_file_meta.push_back(nnodes_per_sector);
    output_file_meta.push_back(vamana_frozen_num);
    output_file_meta.push_back(vamana_frozen_loc);
    //Keep for compatibility
    size_t starter_centrs_num = 0;
    output_file_meta.push_back(starter_centrs_num);
    output_file_meta.push_back((uint64_t)append_reorder_data);
    if (append_reorder_data)
    {
        output_file_meta.push_back(n_sectors + 1);
        output_file_meta.push_back(ndims_reorder_file);
        output_file_meta.push_back(n_data_nodes_per_sector);
    }
    output_file_meta.push_back(disk_index_file_size);

    auto diskann_writer = diskann::open_writer(output_file, disk_index_file_size);
    write_disk_index_meta_sector(*diskann_writer, output_file_meta);

    diskann::cout << "# sectors: " << n_sectors << std::endl;
    uint64_t cur_node_id = 0;

    if (nnodes_per_sector > 0)
    { // Write multiple nodes per sector
        for (uint64_t sector = 0; sector < n_sectors; sector++)
        {
            if (sector % 100000 == 0)
            {
                diskann::cout << "Sector #" << sector << "written" << std::endl;
            }
            memset(sector_buf.get(), 0, defaults::SECTOR_LEN);
            for (uint64_t sector_node_id = 0; sector_node_id < nnodes_per_sector && cur_node_id < npts_64;
                 sector_node_id++)
            {
                memset(node_buf.get(), 0, max_node_len);

                // graph neighbours for cur_node_id
                const auto &nns = graph.get_neighbours((location_t)cur_node_id);
                uint32_t nnbrs = (uint32_t)nns.size();
                assert(nnbrs > 0);
                assert(nnbrs <= width_u32);
                uint32_t nns_num = (std::min)(nnbrs, width_u32);

                // write coords of node first
                T *node_coords = base_vecs + ((uint64_t)ndims_64 * cur_node_id);
                memcpy(node_buf.get(), node_coords, ndims_64 * sizeof(T));

                // write fixed-width sentinel-terminated neighborhood
                write_fixed_width_neighborhood(node_buf.get() + ndims_64 * sizeof(T), width_u32,
                                               nns.first(nns_num));

                // get offset into sector_buf
                char *sector_node_buf = sector_buf.get() + (sector_node_id * max_node_len);

                // copy node buf into sector_node_buf
                memcpy(sector_node_buf, node_buf.get(), max_node_len);
                cur_node_id++;
            }
            // flush sector to disk
            diskann_writer->write(sector_buf.get(), defaults::SECTOR_LEN);
        }
    }
    else
    { // Write multi-sector nodes
        uint64_t nsectors_per_node = DIV_ROUND_UP(max_node_len, defaults::SECTOR_LEN);
        for (uint64_t i = 0; i < npts_64; i++)
        {
            if ((i * nsectors_per_node) % 100000 == 0)
            {
                diskann::cout << "Sector #" << i * nsectors_per_node << "written" << std::endl;
            }
            memset(multisector_buf.get(), 0, nsectors_per_node * defaults::SECTOR_LEN);

            memset(node_buf.get(), 0, max_node_len);

            // graph neighbours for i
            const auto &nns = graph.get_neighbours((location_t)i);
            uint32_t nnbrs = (uint32_t)nns.size();
            assert(nnbrs > 0);
            assert(nnbrs <= width_u32);
            uint32_t nns_num = (std::min)(nnbrs, width_u32);

            // write coords of node first
            T *node_coords = base_vecs + ((uint64_t)ndims_64 * i);
            memcpy(multisector_buf.get(), node_coords, ndims_64 * sizeof(T));

            // write fixed-width sentinel-terminated neighborhood
            write_fixed_width_neighborhood(multisector_buf.get() + ndims_64 * sizeof(T), width_u32,
                                           nns.first(nns_num));

            // flush sector to disk
            diskann_writer->write(multisector_buf.get(), nsectors_per_node * defaults::SECTOR_LEN);
        }
    }

    if (append_reorder_data)
    {
        diskann::cout << "Index written. Appending reorder data..." << std::endl;

        auto vec_len = ndims_reorder_file * sizeof(float);
        std::unique_ptr<char[]> vec_buf = std::make_unique<char[]>(vec_len);

        for (uint64_t sector = 0; sector < n_reorder_sectors; sector++)
        {
            if (sector % 100000 == 0)
            {
                diskann::cout << "Reorder data Sector #" << sector << "written" << std::endl;
            }

            memset(sector_buf.get(), 0, defaults::SECTOR_LEN);

            for (uint64_t sector_node_id = 0; sector_node_id < n_data_nodes_per_sector && sector_node_id < npts_64;
                 sector_node_id++)
            {
                memset(vec_buf.get(), 0, vec_len);
                reorder_data_reader.read(vec_buf.get(), vec_len);

                // copy node buf into sector_node_buf
                memcpy(sector_buf.get() + (sector_node_id * vec_len), vec_buf.get(), vec_len);
            }
            // flush sector to disk
            diskann_writer->write(sector_buf.get(), defaults::SECTOR_LEN);
        }
    }
    diskann::finalize_writer(output_file, diskann_writer);
    diskann::cout << "Output disk index file written to " << output_file << std::endl;
}

// State shared by the disk-index pipeline stages.  Keep this deliberately as a
// context rather than growing the argument lists of individual stages.
template <typename T, typename LabelT> struct disk_index_build_context_t
{
    disk_index_build_context_t(
        const index_artifacts_t &artifacts, const disk_builder_extra_opts_t &extra_opts,
        fbin_file_t &data_file, Timer &timer, const std::vector<std::string> &param_list,
        Metric compare_metric, bool use_opq, bool use_filters, uint32_t R, uint32_t L,
        uint32_t num_threads, uint32_t Lf, size_t build_pq_bytes, double final_index_ram_limit,
        double indexing_ram_budget, const std::string &labels_file_to_use,
        const std::string &universal_label, std::unique_ptr<disk_vector_codec_t> &disk_vector_codec,
        disk_vector_codec_metadata_t &disk_codec_metadata, const fbin_file_t *disk_base_identity_file,
        bool &have_preencoded_disk_base, bool reorder_data)
        : artifacts(artifacts), extra_opts(extra_opts), data_file(data_file), timer(timer),
          param_list(param_list), compare_metric(compare_metric), use_opq(use_opq), use_filters(use_filters),
          R(R), L(L), num_threads(num_threads), Lf(Lf), build_pq_bytes(build_pq_bytes),
          final_index_ram_limit(final_index_ram_limit), indexing_ram_budget(indexing_ram_budget),
          labels_file_to_use(labels_file_to_use), universal_label(universal_label),
          compress_disk_vectors(!extra_opts.disk_vector_faiss_index.empty()),
          disk_vector_codec(disk_vector_codec), disk_codec_metadata(disk_codec_metadata),
          disk_base_identity_file(disk_base_identity_file),
          have_preencoded_disk_base(have_preencoded_disk_base), reorder_data(reorder_data)
    {
        pq_pivots_path = artifacts.resolve(Artifact::train_codec) + "_pq_pivots.bin";
        pq_compressed_vectors_path = artifacts.resolve(Artifact::encode_base) + "_pq_compressed.bin";
        center_vecs_path = artifacts.resolve(Artifact::train_starters) + "_starters.bin";
        center_assignments_file = center_assignments_path(
            artifacts.resolve(Artifact::assign_base_points_to_centers) + "_starters.bin");
        mem_index_path = artifacts.resolve_mem_index();
        starters_graph_path = artifacts.resolve(Artifact::assign_starters) + "_starters.bin_graph.bin";

        disk_index_path = artifacts.resolve(Artifact::create_disc_layout) + "_disk.index";
        labels_to_medoids_path = disk_index_path + "_labels_to_medoids.txt";
        const std::string blocks_mapping_prefix = artifacts.resolve(Artifact::assign_points_to_blocks);
        idx2block_mapping_path = blocks_mapping_prefix + "_idx2block_map.ibin";
        block2idx_mapping_path = blocks_mapping_prefix + "_block2idx_map.ibin";
        vector_idx2block_mapping_path = blocks_mapping_prefix + "_vector_idx2block_map.ibin";
        vector_block2idx_mapping_path = blocks_mapping_prefix + "_vector_block2idx_map.ibin";
        disk_vector_mapping_metadata_path = disk_vector_mapping_meta_path(blocks_mapping_prefix);

        trained_disk_codec_path = disk_vector_codec_path(artifacts.resolve(Artifact::train_disk_codec));
        trained_disk_codec_meta_path = disk_vector_codec_meta_path(artifacts.resolve(Artifact::train_disk_codec));
        encoded_disk_base_path = disk_encoded_vector_path(artifacts.resolve(Artifact::encode_disk_base));
        encoded_disk_base_meta_path = disk_encoded_vector_meta_path(artifacts.resolve(Artifact::encode_disk_base));
        runtime_disk_codec_path = disk_layout_codec_path(artifacts.resolve(Artifact::create_disc_layout));
        runtime_disk_codec_meta_path = disk_layout_codec_meta_path(artifacts.resolve(Artifact::create_disc_layout));
        medoids_path = artifacts.resolve(Artifact::partition_merge) + "_medoids.bin";
        centroids_path = artifacts.resolve(Artifact::partition_merge) + "_centroids.bin";
    }

    const index_artifacts_t &artifacts;
    const disk_builder_extra_opts_t &extra_opts;
    fbin_file_t &data_file;
    Timer &timer;
    const std::vector<std::string> &param_list;
    Metric compare_metric;
    bool use_opq;
    bool use_filters;
    uint32_t R;
    uint32_t L;
    uint32_t num_threads;
    uint32_t Lf;
    size_t build_pq_bytes;
    double final_index_ram_limit;
    double indexing_ram_budget;
    std::string labels_file_to_use;
    std::string universal_label;

    bool compress_disk_vectors;
    std::unique_ptr<disk_vector_codec_t> &disk_vector_codec;
    disk_vector_codec_metadata_t &disk_codec_metadata;
    const fbin_file_t *disk_base_identity_file;
    bool &have_preencoded_disk_base;
    bool reorder_data;

    std::string pq_pivots_path;
    std::string pq_compressed_vectors_path;
    std::string center_vecs_path;
    std::string center_assignments_file;
    std::string labels_to_medoids_path;
    std::string mem_index_path;
    std::string starters_graph_path;
    std::string disk_index_path;
    std::string idx2block_mapping_path;
    std::string block2idx_mapping_path;
    std::string vector_idx2block_mapping_path;
    std::string vector_block2idx_mapping_path;
    std::string disk_vector_mapping_metadata_path;
    std::string trained_disk_codec_path;
    std::string trained_disk_codec_meta_path;
    std::string encoded_disk_base_path;
    std::string encoded_disk_base_meta_path;
    std::string runtime_disk_codec_path;
    std::string runtime_disk_codec_meta_path;
    std::string medoids_path;
    std::string centroids_path;
};

template <typename T, typename LabelT>
void prepare_disk_vectors_stage(disk_index_build_context_t<T, LabelT> &context)
{
    if (!context.compress_disk_vectors)
        return;

    const auto &extra_opts = context.extra_opts;
    const disk_vector_codec_options_t codec_options{
        extra_opts.disk_vector_sq_rangestat,
        extra_opts.disk_vector_sq_rangestat_arg};
    const bool train_codec = extra_opts.work_mode & WM_TRAIN_DISK_CODEC;
    const bool encode_base = extra_opts.work_mode & WM_ENCODE_DISK_BASE;
    const bool create_layout = extra_opts.work_mode & WM_CREATE_DISC_LAYOUT;
    if (context.use_filters || context.reorder_data)
        throw ANNException("--disk_vector_faiss_index does not support filters or reorder data", -1);

    const bool codec_is_needed = train_codec || encode_base || create_layout ||
                                 (extra_opts.work_mode & WM_ASSIGN_POINTS_TO_BLOCKS);
    context.timer.reset();
    if (!codec_is_needed)
        (void)disk_vector_codec_t::create(context.data_file.dim, extra_opts.disk_vector_faiss_index, codec_options);

    if (train_codec){
        context.disk_codec_metadata =
            train_disk_vector_codec<T>(
                                       context.data_file, extra_opts.disk_vector_faiss_index,
                                       extra_opts.disk_vector_trainset_size, codec_options,
                                       context.trained_disk_codec_path, context.trained_disk_codec_meta_path);
        diskann::cout << context.timer.elapsed_seconds_for_step("training disk vectors") << std::endl;
        context.timer.reset();
    }

    if (encode_base || create_layout || (extra_opts.work_mode & WM_ASSIGN_POINTS_TO_BLOCKS))
    {
        if (!file_exists(context.trained_disk_codec_path) || !file_exists(context.trained_disk_codec_meta_path))
            throw ANNException("Disk-vector compression requires the train_disk_codec artifact", -1);
        context.disk_vector_codec =
            std::make_unique<disk_vector_codec_t>(disk_vector_codec_t::load(context.trained_disk_codec_path));
        context.disk_codec_metadata = read_disk_vector_metadata(context.trained_disk_codec_meta_path);
        validate_disk_vector_codec_metadata(context.disk_codec_metadata, *context.disk_vector_codec,
                                            disk_vector_metadata_kind::trained_codec);
        if (context.disk_codec_metadata.factory != extra_opts.disk_vector_faiss_index ||
            context.disk_codec_metadata.original_dim != context.data_file.dim ||
            context.disk_codec_metadata.element_type != disk_vector_element_type_for<T>() ||
            context.disk_codec_metadata.element_width != sizeof(T) ||
            (context.disk_codec_metadata.family == disk_vector_codec_family::scalar_quantizer &&
             (context.disk_codec_metadata.sq_rangestat != codec_options.sq_rangestat ||
              context.disk_codec_metadata.sq_rangestat_arg != codec_options.sq_rangestat_arg)))
            throw ANNException("Routed disk-vector codec does not match the requested factory or base type", -1);
    }

    const bool encoded_files_exist = (encode_base || create_layout) &&
                                     (file_exists(context.encoded_disk_base_path) ||
                                      file_exists(context.encoded_disk_base_meta_path));
    if (encoded_files_exist)
    {
        if (!file_exists(context.encoded_disk_base_path) || !file_exists(context.encoded_disk_base_meta_path))
            throw ANNException("Incomplete encode_disk_base artifact", -1);
        validate_disk_encoded_vectors(context.encoded_disk_base_path, context.encoded_disk_base_meta_path,
                                      *context.disk_vector_codec, *context.disk_base_identity_file,
                                      disk_vector_element_type_for<T>(), sizeof(T));
        context.have_preencoded_disk_base = true;
    }

    // In an encode+layout job, absence of reusable encoded vectors selects the
    // bounded fused source in create_disk_layout_stage.
    if (encode_base && !create_layout && !context.have_preencoded_disk_base)
    {
        encode_disk_vector_base<T>(context.data_file, *context.disk_vector_codec, context.disk_codec_metadata,
                                   extra_opts.disk_vector_encode_batch_bytes, context.encoded_disk_base_path,
                                   context.encoded_disk_base_meta_path, context.disk_base_identity_file);
        context.have_preencoded_disk_base = true;
        
        diskann::cout << context.timer.elapsed_seconds_for_step("encoding base vectors with disk encoder") << std::endl;
    }
    if (create_layout && !encode_base && !context.have_preencoded_disk_base)
        throw ANNException(
            "create_disc_layout with disk-vector compression requires encode_disk_base input or WM_ENCODE_DISK_BASE",
            -1);

}

template <typename T, typename LabelT>
void generate_quantized_data_stage(disk_index_build_context_t<T, LabelT> &context)
{
    auto &data_file = context.data_file;
    const auto &extra_opts = context.extra_opts;
    const bool train_codec = (extra_opts.work_mode & WM_TRAIN_CODEC) && !file_exists(context.pq_pivots_path);
    const bool encode_base = extra_opts.work_mode & WM_ENCODE_BASE;
    if (!train_codec && !encode_base)
        return;

    context.timer.reset();

    size_t num_pq_chunks = (size_t)(std::floor)(uint64_t(context.final_index_ram_limit / data_file.num_points));
    num_pq_chunks = num_pq_chunks <= 0 ? 1 : num_pq_chunks;
    num_pq_chunks = num_pq_chunks > data_file.dim ? data_file.dim : num_pq_chunks;
    num_pq_chunks = num_pq_chunks > MAX_PQ_CHUNKS ? MAX_PQ_CHUNKS : num_pq_chunks;

    if (context.param_list.size() >= 9 && atoi(context.param_list[8].c_str()) <= MAX_PQ_CHUNKS &&
        atoi(context.param_list[8].c_str()) > 0)
    {
        std::cout << "Use quantized dimension (QD) to overwrite derived quantized dimension from search_DRAM_budget (B)"
                  << std::endl;
        num_pq_chunks = atoi(context.param_list[8].c_str());
    }

    if (extra_opts.faiss_index.empty())
    {
        diskann::cout << "Compressing " << data_file.dim << "-dimensional data into " << num_pq_chunks
                      << " bytes per vector." << std::endl;
        generate_quantized_data<T>(data_file, context.pq_pivots_path, context.pq_compressed_vectors_path,
                                   context.compare_metric, num_pq_chunks, context.use_opq, extra_opts.trainset_size,
                                   extra_opts.work_mode);
    }
    else
    {
        diskann::cout << "Compressing " << data_file.dim << "-dimensional data data with faiss ("
                      << extra_opts.faiss_index << ")" << std::endl;
        faiss_generate_mcq_data<T>(extra_opts, data_file, context.pq_pivots_path,
                                   context.pq_compressed_vectors_path, context.compare_metric,
                                   extra_opts.faiss_index, extra_opts.work_mode);
    }
    diskann::cout << context.timer.elapsed_seconds_for_step("generating quantized data") << std::endl;
}

template <typename T, typename LabelT>
void build_graph_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    auto &data_file = context.data_file;
    if (!((extra_opts.work_mode & WM_BUILD_GRAPH) || work_mode_is_partitioned(extra_opts.work_mode)))
        return;

    context.timer.reset();
    if (data_file.num_points == 0)
        throw std::runtime_error("Cannot build an index for an empty dataset");
    const double sampling_rate = std::min(1.0, 1'000'000.0 / static_cast<double>(data_file.num_points));
    diskann::build_merged_vamana_index<T, LabelT>(
        extra_opts, data_file, diskann::Metric::L2, context.L, context.R, sampling_rate,
        context.indexing_ram_budget, context.artifacts, context.build_pq_bytes, context.use_opq,
        context.num_threads, context.use_filters, context.labels_file_to_use,
        context.labels_to_medoids_path, context.universal_label, context.Lf);
    diskann::cout << context.timer.elapsed_seconds_for_step("building merged graph index") << std::endl;
}

template <typename T, typename LabelT>
void train_starters_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    if (!(extra_opts.work_mode & WM_TRAIN_STARTERS) || extra_opts.create_n_starters == 0)
        return;
    context.timer.reset();
    train_starters<T>(context.data_file, context.center_vecs_path, diskann::Metric::L2, extra_opts);
    diskann::cout << context.timer.elapsed_seconds_for_step("train starters") << std::endl;
}

template <typename T, typename LabelT>
void assign_base_points_to_centers_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    if (!(extra_opts.work_mode & WM_ASSIGN_BASE_POINTS_TO_CENTERS) ||
        extra_opts.create_base_topk_assignment == 0)
        return;
    context.timer.reset();
    assign_base_points_to_centers<T>(context.data_file, context.center_vecs_path,
                                     context.center_assignments_file, extra_opts);
    diskann::cout << context.timer.elapsed_seconds_for_step("assign base points to centers") << std::endl;
}

template <typename T, typename LabelT>
void assign_starters_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    if (!((extra_opts.work_mode & WM_ASSIGN_STARTERS) &&
          (extra_opts.create_n_starters > 0 || file_exists(context.center_vecs_path))))
        return;
    context.timer.reset();
    assign_starters<T>(context.data_file, context.mem_index_path, context.center_vecs_path,
                       context.starters_graph_path, context.R, extra_opts);
    diskann::cout << context.timer.elapsed_seconds_for_step("assign starters") << std::endl;
}

template <typename T, typename LabelT>
size_t graph_points_per_layout_block(const disk_index_build_context_t<T, LabelT> &context)
{
    mmaped_graph_t layout_graph(context.mem_index_path, context.data_file.num_points);
    const uint64_t graph_bytes =
        static_cast<uint64_t>(layout_graph.max_observed_degree()) * sizeof(uint32_t);
    if (!context.extra_opts.separate_graph_vector_data)
    {
        const uint64_t payload_bytes = context.compress_disk_vectors ? context.disk_vector_codec->code_size()
                                                                      : context.data_file.dim * sizeof(T);
        const size_t capacity = defaults::SECTOR_LEN / (payload_bytes + graph_bytes);
        if (capacity == 0)
            throw ANNException("Combined graph/vector record does not fit in --block_size", -1);
        return capacity;
    }

    if (graph_bytes > context.extra_opts.block_size)
        throw ANNException("Graph record does not fit in --block_size", -1);
    return context.extra_opts.block_size / graph_bytes;
}

template <typename T, typename LabelT>
size_t vector_points_per_layout_block(const disk_index_build_context_t<T, LabelT> &context)
{
    const uint64_t vector_bytes = context.compress_disk_vectors ? context.disk_vector_codec->code_size()
                                                                 : context.data_file.dim * sizeof(T);
    return vector_bytes <= context.extra_opts.vector_block_size
               ? context.extra_opts.vector_block_size / vector_bytes
               : 1;
}

static void save_blocks_mapping(const blocks_mapping_t &mapping, const std::string &idx_path,
                                const std::string &block_path)
{
    mapping.validate();
    save_bin(idx_path, mapping.idx2block_.data(), mapping.idx2block_.size(), 1);
    save_bin(block_path, mapping.block2idx_.data(), mapping.num_blocks(), mapping.points_per_block_);
}

template <typename T, typename LabelT>
std::unique_ptr<blocks_mapping_t> load_blocks_mapping(const disk_index_build_context_t<T, LabelT> &context,
                                                       size_t points_per_block, const std::string &idx_path,
                                                       const std::string &block_path)
{
    auto mapping = std::make_unique<blocks_mapping_t>(context.data_file.num_points, points_per_block);
    std::unique_ptr<uint32_t[]> idx2block;
    std::unique_ptr<uint32_t[]> block2idx;
    size_t idx_rows = 0, idx_cols = 0, block_rows = 0, block_cols = 0;
    load_bin<uint32_t>(idx_path, idx2block, idx_rows, idx_cols);
    load_bin<uint32_t>(block_path, block2idx, block_rows, block_cols);
    if (idx_rows != context.data_file.num_points || idx_cols != 1 ||
        block_rows != mapping->num_blocks() || block_cols != points_per_block)
        throw ANNException("Block mapping dimensions do not match the requested disk layout", -1);
    mapping->idx2block_.assign(idx2block.get(), idx2block.get() + idx_rows);
    mapping->block2idx_.assign(block2idx.get(), block2idx.get() + block_rows * block_cols);
    mapping->validate();
    return mapping;
}

template <typename T, typename LabelT>
void assign_points_to_blocks_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    if (!(extra_opts.work_mode & WM_ASSIGN_POINTS_TO_BLOCKS) || extra_opts.block_assigning_algo == "none")
        return;

    context.timer.reset();
    blocks_mapping_t graph_mapping = assign_points_to_blocks<T>(
        context.data_file, context.center_vecs_path, context.mem_index_path, diskann::Metric::L2,
        graph_points_per_layout_block(context), extra_opts, true, false, context.center_assignments_file);
    save_blocks_mapping(graph_mapping, context.idx2block_mapping_path, context.block2idx_mapping_path);
    diskann::cout << context.timer.elapsed_seconds_for_step("assigning points to blocks") << std::endl;
    context.timer.reset();


    if (extra_opts.separate_graph_vector_data)
    {
        blocks_mapping_t vector_mapping = assign_points_to_blocks<T>(
            context.data_file, context.center_vecs_path, context.mem_index_path, diskann::Metric::L2,
            vector_points_per_layout_block(context), extra_opts, true, true, context.center_assignments_file);
        save_blocks_mapping(vector_mapping, context.vector_idx2block_mapping_path,
                            context.vector_block2idx_mapping_path);
        diskann::cout << context.timer.elapsed_seconds_for_step("assigning vectors to blocks") << std::endl;
    }
    if (context.compress_disk_vectors)
    {
        auto mapping_metadata = context.disk_codec_metadata;
        mapping_metadata.kind = disk_vector_metadata_kind::block_mapping;
        mapping_metadata.source_point_count = context.data_file.num_points;
        mapping_metadata.base_identity = disk_vector_base_identity(
            *context.disk_base_identity_file, disk_vector_element_type_for<T>(), sizeof(T));
        write_disk_vector_metadata(context.disk_vector_mapping_metadata_path, mapping_metadata);
    }
}

template <typename T, typename LabelT>
void create_disk_layout_stage(disk_index_build_context_t<T, LabelT> &context)
{
    const auto &extra_opts = context.extra_opts;
    auto &data_file = context.data_file;
    if (!(extra_opts.work_mode & WM_CREATE_DISC_LAYOUT))
        return;

    context.timer.reset();
    std::unique_ptr<blocks_mapping_t> graph_mapping;
    std::unique_ptr<blocks_mapping_t> vector_mapping;
    if (extra_opts.block_assigning_algo != "none")
    {
        if (context.compress_disk_vectors)
        {
            if (!file_exists(context.disk_vector_mapping_metadata_path))
                throw ANNException("Compressed layout block mapping is missing disk-vector metadata", -1);
            const auto mapping_metadata = read_disk_vector_metadata(context.disk_vector_mapping_metadata_path);
            validate_disk_vector_codec_metadata(mapping_metadata, *context.disk_vector_codec,
                                                disk_vector_metadata_kind::block_mapping);
            if (mapping_metadata.source_point_count != data_file.num_points ||
                mapping_metadata.base_identity != disk_vector_base_identity(
                    *context.disk_base_identity_file, disk_vector_element_type_for<T>(), sizeof(T)))
                throw ANNException("Block mapping was generated for a different disk-vector base", -1);
        }
        graph_mapping = load_blocks_mapping(context, graph_points_per_layout_block(context),
                                            context.idx2block_mapping_path, context.block2idx_mapping_path);
        if (extra_opts.separate_graph_vector_data)
            vector_mapping = load_blocks_mapping(context, vector_points_per_layout_block(context),
                                                 context.vector_idx2block_mapping_path,
                                                 context.vector_block2idx_mapping_path);
    }

    if (context.compress_disk_vectors)
    {
        context.disk_codec_metadata.kind = disk_vector_metadata_kind::layout_codec;
        context.disk_codec_metadata.source_point_count = data_file.num_points;
        context.disk_codec_metadata.base_identity = disk_vector_base_identity(
            *context.disk_base_identity_file, disk_vector_element_type_for<T>(), sizeof(T));
        context.disk_codec_metadata.build_id = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        disk_layout_vector_source<T> vector_source(
            data_file,
            context.have_preencoded_disk_base ? disk_layout_vector_source<T>::mode_t::pre_encoded
                                              : disk_layout_vector_source<T>::mode_t::fused,
            context.disk_vector_codec.get(),
            context.have_preencoded_disk_base ? context.encoded_disk_base_path : std::string{},
            extra_opts.disk_vector_encode_batch_bytes);
        if (!extra_opts.separate_graph_vector_data)
            create_disk_layout_with_source<T>(data_file, context.mem_index_path, context.disk_index_path,
                                              graph_mapping.get(), vector_source, &context.disk_codec_metadata);
        else if (graph_mapping && vector_mapping)
            create_separate_disk_layout_with_source<T>(
                data_file, context.mem_index_path, context.disk_index_path, extra_opts.block_size,
                extra_opts.vector_block_size, *graph_mapping, *vector_mapping, vector_source,
                &context.disk_codec_metadata);
        else if (!graph_mapping && !vector_mapping)
            create_separate_disk_layout_with_source<T>(
                data_file, context.mem_index_path, context.disk_index_path, extra_opts.block_size,
                extra_opts.vector_block_size, vector_source, &context.disk_codec_metadata);
        else
            throw ANNException("Separate layout requires both graph and vector mappings", -1);
    }
    else if (extra_opts.separate_graph_vector_data)
    {
        if (context.use_filters)
            throw ANNException("--separate_graph_vector_data requires an unfiltered index", -1);
        if (graph_mapping && vector_mapping)
            create_separate_disk_layout<T>(data_file, context.mem_index_path, context.disk_index_path,
                                           extra_opts.block_size, extra_opts.vector_block_size,
                                           *graph_mapping, *vector_mapping);
        else if (!graph_mapping && !vector_mapping)
            create_separate_disk_layout<T>(data_file, context.mem_index_path, context.disk_index_path,
                                           extra_opts.block_size, extra_opts.vector_block_size);
        else
            throw ANNException("Separate layout requires both graph and vector mappings", -1);
    }
    else if (graph_mapping)
        diskann::create_disk_layout<T>(data_file, context.mem_index_path, context.disk_index_path, *graph_mapping);
    else
        diskann::create_disk_layout<T>(data_file, context.mem_index_path, context.disk_index_path, "");

    if (context.compress_disk_vectors)
    {
        try
        {
            copy_file(context.trained_disk_codec_path, context.runtime_disk_codec_path);
            write_disk_vector_metadata(context.runtime_disk_codec_meta_path, context.disk_codec_metadata);
        }
        catch (...)
        {
            delete_file(context.runtime_disk_codec_path);
            delete_file(context.runtime_disk_codec_meta_path);
            delete_file(context.disk_index_path);
            if (extra_opts.separate_graph_vector_data)
                delete_file(separate_vector_path(context.disk_index_path));
            throw;
        }
    }
    diskann::cout << context.timer.elapsed_seconds_for_step("generating disk layout") << std::endl;

    const std::string layout_prefix = context.artifacts.resolve(Artifact::create_disc_layout);
    const std::string dst_medoids = layout_prefix + "_medoids.bin";
    const std::string dst_centroids = layout_prefix + "_centroids.bin";
    if (context.medoids_path != dst_medoids && file_exists(context.medoids_path))
        copy_file(context.medoids_path, dst_medoids);
    if (context.centroids_path != dst_centroids && file_exists(context.centroids_path))
        copy_file(context.centroids_path, dst_centroids);
}

template <typename T, typename LabelT>
int build_disk_index(const index_artifacts_t &artifacts, const char *indexBuildParameters,
                     diskann::Metric compareMetric, bool use_opq, bool use_filters,
                     const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold,
                     const disk_builder_extra_opts_t& extra_opts,
                     const uint32_t Lf)
{
    std::stringstream parser;
    parser << std::string(indexBuildParameters);
    std::string cur_param;
    std::vector<std::string> param_list;
    while (parser >> cur_param)
    {
        param_list.push_back(cur_param);
    }
    if (param_list.size() < 5 || param_list.size() > 9)
    {
        diskann::cout << "Correct usage of parameters is R (max degree)\n"
                         "L (indexing list size, better if >= R)\n"
                         "B (RAM limit of final index in GB)\n"
                         "M (memory limit while indexing)\n"
                         "T (number of threads for indexing)\n"
                         "B' (PQ bytes for disk index: optional parameter for "
                         "very large dimensional data)\n"
                         "reorder (set true to include full precision in data file"
                         ": optional paramter, use only when using disk PQ\n"
                         "build_PQ_byte (number of PQ bytes for inde build; set 0 to use "
                         "full precision vectors)\n"
                         "QD Quantized Dimension to overwrite the derived dim from B "
                      << std::endl;
        return -1;
    }

    if (!std::is_same<T, float>::value &&
        (compareMetric == diskann::Metric::INNER_PRODUCT || compareMetric == diskann::Metric::COSINE))
    {
        std::stringstream stream;
        stream << "Disk-index build currently only supports floating point data for Max "
                  "Inner Product Search/ cosine similarity. "
               << std::endl;
        throw diskann::ANNException(stream.str(), -1);
    }

    size_t disk_pq_dims = 0;
    bool use_disk_pq = false;
    size_t build_pq_bytes = 0;

    // if there is a 6th parameter, it means we compress the disk index
    // vectors also using PQ data (for very large dimensionality data). If the
    // provided parameter is 0, it means we store full vectors.
    if (param_list.size() > 5)
    {
        disk_pq_dims = atoi(param_list[5].c_str());
        use_disk_pq = true;
        if (disk_pq_dims == 0)
            use_disk_pq = false;
    }

    bool reorder_data = false;
    if (param_list.size() >= 7)
    {
        if (1 == atoi(param_list[6].c_str()))
        {
            reorder_data = true;
        }
    }

    if (param_list.size() >= 8)
    {
        build_pq_bytes = atoi(param_list[7].c_str());
    }

    if (use_disk_pq)
        throw ANNException("PQ_disk_bytes is no longer supported for new indexes; use --disk_vector_faiss_index", -1);
    if (reorder_data)
        throw ANNException("Disk reorder data belongs to the removed disk-PQ build path", -1);
    if (!extra_opts.disk_vector_faiss_index.empty() && use_filters)
        throw ANNException("--disk_vector_faiss_index does not support filters", -1);

    log_artifacts(artifacts);
    std::string base_file(artifacts.base_path);
    std::string data_file_to_use = base_file;
    std::string labels_file_original = label_file;
    const std::string &index_prefix_path = artifacts.output_prefix;
    std::string labels_file_to_use = index_prefix_path + "_label_formatted.txt";
    // These are needed during preprocessing and cleanup before/after the staged context exists.
    std::string mem_index_path = artifacts.resolve_mem_index();
    std::string disk_index_path = artifacts.resolve(Artifact::create_disc_layout) + "_disk.index";
    std::string mem_labels_file = mem_index_path + "_labels.txt";
    std::string disk_labels_file = disk_index_path + "_labels.txt";
    std::string mem_univ_label_file = mem_index_path + "_universal_label.txt";
    std::string disk_univ_label_file = disk_index_path + "_universal_label.txt";
    std::string disk_labels_int_map_file = disk_index_path + "_labels_map.txt";
    std::string dummy_remap_file = disk_index_path + "_dummy_map.txt"; // remap will be used if we break-up points of
                                                                       // high label-density to create copies

    std::string sample_base_prefix = index_prefix_path + "_sample";
    std::string prepped_base =
        index_prefix_path +
        "_prepped_base.bin"; // temp file for storing pre-processed base file for cosine/ mips metrics
    bool created_temp_file_for_processed_data = false;

    // output a new base file which contains extra dimension with sqrt(1 -
    // ||x||^2/M^2) for every x, M is max norm of all points. Extra space on
    // disk needed!
    if (compareMetric == diskann::Metric::INNER_PRODUCT)
    {
        //Code below does not work in general case. It may work for some
        //specific datasets that hold some prerequisites conditions. For example
        //it does not work on text2image dataset, you need to use other at least
        //10 extra dimensions to approx IP with l2 on text2image.
        //So instead of half-baked support just throw exception.
        throw new diskann::ANNException("Inner product is not supported", -1, __FUNCTION__, __FILE__,
                                        __LINE__);

        Timer timer;
        std::cout << "Using Inner Product search, so need to pre-process base "
                     "data into temp file. Please ensure there is additional "
                     "(n*(d+1)*4) bytes for storing pre-processed base vectors, "
                     "apart from the interim indices created by DiskANN and the final index."
                  << std::endl;
        data_file_to_use = prepped_base;
        float max_norm_of_base = diskann::prepare_base_for_inner_products<T>(base_file, prepped_base);
        std::string norm_file = disk_index_path + "_max_base_norm.bin";
        diskann::save_bin<float>(norm_file, &max_norm_of_base, 1, 1);
        diskann::cout << timer.elapsed_seconds_for_step("preprocessing data for inner product") << std::endl;
        created_temp_file_for_processed_data = true;
    }
    else if (compareMetric == diskann::Metric::COSINE)
    {
        Timer timer;
        std::cout << "Normalizing data for cosine to temporary file, please ensure there is additional "
                     "(n*d*4) bytes for storing normalized base vectors, "
                     "apart from the interim indices created by DiskANN and the final index."
                  << std::endl;
        data_file_to_use = prepped_base;
        diskann::normalize_data_file(base_file, prepped_base, extra_opts.base_points_limit);
        diskann::cout << timer.elapsed_seconds_for_step("preprocessing data for cosine") << std::endl;
        created_temp_file_for_processed_data = true;
    }

    uint32_t R = (uint32_t)atoi(param_list[0].c_str());
    uint32_t L = (uint32_t)atoi(param_list[1].c_str());

    double final_index_ram_limit = get_memory_budget(param_list[2]);
    if (final_index_ram_limit <= 0)
    {
        std::cerr << "Insufficient memory budget (or string was not in right "
                     "format). Should be > 0."
                  << std::endl;
        return -1;
    }
    double indexing_ram_budget = (float)atof(param_list[3].c_str());
    if (indexing_ram_budget <= 0)
    {
        std::cerr << "Not building index. Please provide more RAM budget" << std::endl;
        return -1;
    }
    uint32_t num_threads = (uint32_t)atoi(param_list[4].c_str());

    if (num_threads != 0)
    {
        omp_set_num_threads(num_threads);
        mkl_set_num_threads(num_threads);
    }

    diskann::cout << "Starting index build: R=" << R << " L=" << L << " Query RAM budget: " << final_index_ram_limit
                  << " Indexing ram budget: " << indexing_ram_budget << " T: " << num_threads << std::endl;

    auto s = std::chrono::high_resolution_clock::now();

    // If there is filter support, we break-up points which have too many labels
    // into replica dummy points which evenly distribute the filters. The rest
    // of index build happens on the augmented base and labels
    std::string augmented_data_file, augmented_labels_file;
    if (use_filters)
    {
        convert_labels_string_to_int(labels_file_original, labels_file_to_use, disk_labels_int_map_file,
                                     universal_label);
        augmented_data_file = index_prefix_path + "_augmented_data.bin";
        augmented_labels_file = index_prefix_path + "_augmented_labels.txt";
        if (filter_threshold != 0)
        {
            breakup_dense_points<T>(data_file_to_use, labels_file_to_use, filter_threshold, augmented_data_file,
                                    augmented_labels_file,
                                    dummy_remap_file); // RKNOTE: This has large memory footprint,
                                                       // need to make this streaming
            data_file_to_use = augmented_data_file;
            labels_file_to_use = augmented_labels_file;
        }
    }
    fbin_file_t data_file { create_data_file(data_file_to_use, extra_opts) };


    Timer timer;

    const bool compress_disk_vectors = !extra_opts.disk_vector_faiss_index.empty();
    std::unique_ptr<fbin_file_t> logical_disk_base;
    const fbin_file_t *disk_base_identity_file = &data_file;
    if (compress_disk_vectors && data_file.path != base_file)
    {
        logical_disk_base = std::make_unique<fbin_file_t>(base_file, extra_opts.base_points_limit);
        disk_base_identity_file = logical_disk_base.get();
    }
    std::unique_ptr<disk_vector_codec_t> disk_vector_codec;
    disk_vector_codec_metadata_t disk_codec_metadata;
    bool have_preencoded_disk_base = false;

    disk_index_build_context_t<T, LabelT> build_context(
        artifacts, extra_opts, data_file, timer, param_list, compareMetric, use_opq, use_filters,
        R, L, num_threads, Lf, build_pq_bytes, final_index_ram_limit, indexing_ram_budget,
        labels_file_to_use, universal_label, disk_vector_codec, disk_codec_metadata,
        disk_base_identity_file, have_preencoded_disk_base, reorder_data);

    prepare_disk_vectors_stage(build_context);
    generate_quantized_data_stage(build_context);

    train_starters_stage(build_context);
    assign_base_points_to_centers_stage(build_context);

// Gopal. Splitting diskann_dll into separate DLLs for search and build.
// This code should only be available in the "build" DLL.
#if defined(DISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS) && defined(DISKANN_BUILD)
    MallocExtension::instance()->ReleaseFreeMemory();
#endif
    build_graph_stage(build_context);


    assign_starters_stage(build_context);

    assign_points_to_blocks_stage(build_context);
    create_disk_layout_stage(build_context);

    if (extra_opts.generate_sample_from_base) {
        double ten_percent_points = std::ceil(data_file.num_points * 0.1);
        double num_sample_points =
            ten_percent_points > MAX_SAMPLE_POINTS_FOR_WARMUP ? MAX_SAMPLE_POINTS_FOR_WARMUP : ten_percent_points;
        double sample_sampling_rate = num_sample_points / data_file.num_points_total_;
        gen_random_slice<T>(data_file_to_use.c_str(), sample_base_prefix, sample_sampling_rate);
    }


    if (use_filters)
    {
        copy_file(labels_file_to_use, disk_labels_file);
        delete_file(mem_labels_file);
        if (universal_label != "")
        {
            copy_file(mem_univ_label_file, disk_univ_label_file);
            delete_file(mem_univ_label_file);
        }
        delete_file(augmented_data_file);
        delete_file(augmented_labels_file);
        delete_file(labels_file_to_use);
    }
    if (created_temp_file_for_processed_data)
        delete_file(prepped_base);

    delete_file(mem_index_path + ".tags");
    if(extra_opts.work_mode & WM_CREATE_DISC_LAYOUT){
        //Do not delete index.
        //We need it to experiments with disk layout.
        // delete_file(mem_index_path);
    }

    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = e - s;
    diskann::cout << "Indexing time: " << diff.count() << std::endl;

    return 0;
}

template DISKANN_DLLEXPORT void create_disk_layout<int8_t>(const fbin_file_t& data_file,
                                                           const std::string mem_index_file,
                                                           const std::string output_file,
                                                           const std::string reorder_data_file);
template DISKANN_DLLEXPORT void create_disk_layout<uint8_t>(const fbin_file_t& data_file,
                                                            const std::string mem_index_file,
                                                            const std::string output_file,
                                                            const std::string reorder_data_file);
template DISKANN_DLLEXPORT void create_disk_layout<float>(const fbin_file_t& data_file, const std::string mem_index_file,
                                                          const std::string output_file,
                                                          const std::string reorder_data_file);
template DISKANN_DLLEXPORT void create_disk_layout<float>(const fbin_file_t& data_file, const std::string mem_index_file,
                                                          const std::string output_file,
                                                          const blocks_mapping_t& block_mapping);

#define DISKANN_INSTANTIATE_SEPARATE_LAYOUT(T)                                                                        \
    template DISKANN_DLLEXPORT void create_separate_disk_layout<T>(                                                  \
        const fbin_file_t &, const std::string &, const std::string &, uint64_t, uint64_t);                          \
    template DISKANN_DLLEXPORT void create_separate_disk_layout<T>(                                                  \
        const fbin_file_t &, const std::string &, const std::string &, uint64_t, uint64_t, const blocks_mapping_t &, \
        const blocks_mapping_t &)

DISKANN_INSTANTIATE_SEPARATE_LAYOUT(int8_t);
DISKANN_INSTANTIATE_SEPARATE_LAYOUT(uint8_t);
DISKANN_INSTANTIATE_SEPARATE_LAYOUT(float);
DISKANN_INSTANTIATE_SEPARATE_LAYOUT(diskann::float16_t);

#undef DISKANN_INSTANTIATE_SEPARATE_LAYOUT

template DISKANN_DLLEXPORT int8_t *load_warmup<int8_t>(const std::string &cache_warmup_file, uint64_t &warmup_num,
                                                       uint64_t warmup_dim, uint64_t warmup_aligned_dim);
template DISKANN_DLLEXPORT uint8_t *load_warmup<uint8_t>(const std::string &cache_warmup_file, uint64_t &warmup_num,
                                                         uint64_t warmup_dim, uint64_t warmup_aligned_dim);
template DISKANN_DLLEXPORT float *load_warmup<float>(const std::string &cache_warmup_file, uint64_t &warmup_num,
                                                     uint64_t warmup_dim, uint64_t warmup_aligned_dim);

#ifdef EXEC_ENV_OLS
template DISKANN_DLLEXPORT int8_t *load_warmup<int8_t>(MemoryMappedFiles &files, const std::string &cache_warmup_file,
                                                       uint64_t &warmup_num, uint64_t warmup_dim,
                                                       uint64_t warmup_aligned_dim);
template DISKANN_DLLEXPORT uint8_t *load_warmup<uint8_t>(MemoryMappedFiles &files, const std::string &cache_warmup_file,
                                                         uint64_t &warmup_num, uint64_t warmup_dim,
                                                         uint64_t warmup_aligned_dim);
template DISKANN_DLLEXPORT float *load_warmup<float>(MemoryMappedFiles &files, const std::string &cache_warmup_file,
                                                     uint64_t &warmup_num, uint64_t warmup_dim,
                                                     uint64_t warmup_aligned_dim);
#endif

template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<int8_t, int8_t, uint32_t>(
    std::unique_ptr<diskann::PQFlashIndex<int8_t, int8_t, uint32_t>> &pFlashIndex, int8_t *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<uint8_t, uint8_t, uint32_t>(
    std::unique_ptr<diskann::PQFlashIndex<uint8_t, uint8_t, uint32_t>> &pFlashIndex, uint8_t *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<float, float, uint32_t>(
    std::unique_ptr<diskann::PQFlashIndex<float, float, uint32_t>> &pFlashIndex, float *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<float, uint8_t, uint32_t>(
    std::unique_ptr<diskann::PQFlashIndex<float, uint8_t, uint32_t>> &pFlashIndex, float *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);

template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<int8_t, int8_t, uint16_t>(
    std::unique_ptr<diskann::PQFlashIndex<int8_t, int8_t, uint16_t>> &pFlashIndex, int8_t *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<uint8_t, uint8_t, uint16_t>(
    std::unique_ptr<diskann::PQFlashIndex<uint8_t, uint8_t, uint16_t>> &pFlashIndex, uint8_t *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<float, float, uint16_t>(
    std::unique_ptr<diskann::PQFlashIndex<float, float, uint16_t>> &pFlashIndex, float *tuning_sample,
    uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L, uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<diskann::float16_t, diskann::float16_t, uint32_t>(
    std::unique_ptr<diskann::PQFlashIndex<diskann::float16_t, diskann::float16_t, uint32_t>> &pFlashIndex,
    diskann::float16_t *tuning_sample, uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L,
    uint32_t nthreads, uint32_t start_bw);
template DISKANN_DLLEXPORT uint32_t optimize_beamwidth<diskann::float16_t, diskann::float16_t, uint16_t>(
    std::unique_ptr<diskann::PQFlashIndex<diskann::float16_t, diskann::float16_t, uint16_t>> &pFlashIndex,
    diskann::float16_t *tuning_sample, uint64_t tuning_sample_num, uint64_t tuning_sample_aligned_dim, uint32_t L,
    uint32_t nthreads, uint32_t start_bw);

template DISKANN_DLLEXPORT int build_disk_index<int8_t, uint32_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<uint8_t, uint32_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<float, uint32_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
// LabelT = uint16
template DISKANN_DLLEXPORT int build_disk_index<int8_t, uint16_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<uint8_t, uint16_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<float, uint16_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<diskann::float16_t, uint16_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_disk_index<diskann::float16_t, uint32_t>(const index_artifacts_t &artifacts, const char *indexBuildParameters, diskann::Metric compareMetric, bool use_opq, bool use_filters, const std::string &label_file, const std::string &universal_label, const uint32_t filter_threshold, const disk_builder_extra_opts_t& extra_opts, const uint32_t Lf);

template DISKANN_DLLEXPORT int build_merged_vamana_index<int8_t, uint32_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_merged_vamana_index<float, uint32_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_merged_vamana_index<uint8_t, uint32_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
// Label=16_t
template DISKANN_DLLEXPORT int build_merged_vamana_index<int8_t, uint16_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_merged_vamana_index<float, uint16_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
template DISKANN_DLLEXPORT int build_merged_vamana_index<uint8_t, uint16_t>(
    const disk_builder_extra_opts_t& extra_opts,
    const fbin_file_t& data_file, diskann::Metric compareMetric, uint32_t L, uint32_t R, double sampling_rate,
    double ram_budget, const index_artifacts_t &artifacts, size_t build_pq_bytes, bool use_opq, uint32_t num_threads,
    bool use_filters, const std::string &label_file, const std::string &labels_to_medoids_file,
    const std::string &universal_label, const uint32_t Lf);
}; // namespace diskann
