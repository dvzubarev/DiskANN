// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "common_includes.h"

#include "timer.h"
#include "pq.h"
#include "pq_scratch.h"
#include "pq_flash_index.h"
#include "cosine_similarity.h"
#include "distance_dispatch.h"
#include "in_mem_data_store.h"
#include "faiss_io.h"
#include "faiss_codec.h"
#include "faiss_rq_distance.h"
#include "rq_gpu_distance.h"

#include <faiss/index_io.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/IndexNeuralNetCodec.h>
#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/hamming.h>

#include <ranges>

#ifdef _WINDOWS
#include "windows_aligned_file_reader.h"
#else
#include "linux_aligned_file_reader.h"
#endif

#define READ_U64(stream, val) stream.read((char *)&val, sizeof(uint64_t))
#define READ_U32(stream, val) stream.read((char *)&val, sizeof(uint32_t))
#define READ_UNSIGNED(stream, val) stream.read((char *)&val, sizeof(unsigned))

// sector # beyond the end of graph where data for id is present for reordering
#define VECTOR_SECTOR_NO(id) (((uint64_t)(id)) / _nvecs_per_sector + _reorder_data_start_sector)

// sector # beyond the end of graph where data for id is present for reordering
#define VECTOR_SECTOR_OFFSET(id) ((((uint64_t)(id)) % _nvecs_per_sector) * _data_dim * sizeof(float))

namespace diskann
{

template <typename T, typename CT, typename LabelT>
PQFlashIndex<T, CT, LabelT>::PQFlashIndex(std::shared_ptr<AlignedFileReader> &fileReader, diskann::Metric m)
    : reader(fileReader), metric(m), _thread_data(nullptr)
{
    diskann::Metric metric_to_invoke = m;
    if (m == diskann::Metric::COSINE || m == diskann::Metric::INNER_PRODUCT)
    {
        if (std::is_floating_point<T>::value || std::is_same_v<T, diskann::float16_t>)
        {
            diskann::cout << "Since data is floating point, we assume that it has been appropriately pre-processed "
                             "(normalization for cosine, and convert-to-l2 by adding extra dimension for MIPS). So we "
                             "shall invoke an l2 distance function."
                          << std::endl;
            metric_to_invoke = diskann::Metric::L2;
        }
        else
        {
            diskann::cerr << "WARNING: Cannot normalize integral data types."
                          << " This may result in erroneous results or poor recall."
                          << " Consider using L2 distance with integral data types." << std::endl;
        }
    }

    this->_dist_cmp.reset(diskann::get_distance_function<T>(metric_to_invoke));
    this->_dist_cmp_float.reset(diskann::get_distance_function<float>(metric_to_invoke));
    this->_compressed_dist_cmp.reset(diskann::get_distance_function<CT>(metric_to_invoke));
}

template <typename T, typename CT, typename LabelT> PQFlashIndex<T, CT, LabelT>::~PQFlashIndex()
{
#ifndef EXEC_ENV_OLS
    if (data != nullptr)
    {
        delete[] data;
    }
#endif

    if (_centroid_data != nullptr)
        aligned_free(_centroid_data);
    // delete backing bufs for nhood and coord cache
    if (_nhood_cache_buf != nullptr)
    {
        delete[] _nhood_cache_buf;
        diskann::aligned_free(_disk_payload_cache_buf);
    }

    if (_load_flag)
    {
        diskann::cout << "Clearing scratch" << std::endl;
        ScratchStoreManager<SSDThreadData<T, CT>> manager(this->_thread_data);
        manager.destroy();
        this->reader->deregister_all_threads();
        reader->close();
    }
    if (_pts_to_label_offsets != nullptr)
    {
        delete[] _pts_to_label_offsets;
    }
    if (_pts_to_label_counts != nullptr)
    {
        delete[] _pts_to_label_counts;
    }
    if (_pts_to_labels != nullptr)
    {
        delete[] _pts_to_labels;
    }
    if (_medoids != nullptr)
    {
        delete[] _medoids;
    }
}

template <typename T, typename CT, typename LabelT> inline uint64_t PQFlashIndex<T, CT, LabelT>::get_node_sector(uint64_t node_id)
{
    if (_separate_graph_vectors)
    {
        const uint64_t position = _position_by_id ? _position_by_id[node_id] : node_id;
        return 1 + position / _graph_nodes_per_block;
    }
    if (this->_idx2block_map) {
        //the first sector is meta.
        return 1 + this->_idx2block_map[node_id];
    }
    return 1 + (_nnodes_per_sector > 0 ? node_id / _nnodes_per_sector
                                       : node_id * DIV_ROUND_UP(_max_node_len, defaults::SECTOR_LEN));
}

template <typename T, typename CT, typename LabelT>
inline char *PQFlashIndex<T, CT, LabelT>::offset_to_node(char *sector_buf, uint64_t node_id)
{
    if (_separate_graph_vectors)
    {
        const uint64_t position = _position_by_id ? _position_by_id[node_id] : node_id;
        return sector_buf + (position % _graph_nodes_per_block) * _graph_record_bytes;
    }
    return sector_buf + (_nnodes_per_sector == 0 ? 0 : (node_id % _nnodes_per_sector) * _max_node_len);
}

template <typename T, typename CT, typename LabelT> inline uint32_t *PQFlashIndex<T, CT, LabelT>::offset_to_node_nhood(char *node_buf)
{
    return reinterpret_cast<uint32_t *>(node_buf + (_separate_graph_vectors ? 0 : _disk_bytes_per_point));
}

template <typename T, typename CT, typename LabelT>
inline uint32_t PQFlashIndex<T, CT, LabelT>::node_nhood_size(const uint32_t *neighbors) const
{
    // Valid records contain one contiguous neighbor prefix followed by
    // sentinels. Most Vamana nodes are close to full degree, so counting the
    // short sentinel suffix avoids rescanning all real neighbors.
    uint32_t count = static_cast<uint32_t>(_max_degree);
    while (count != 0 && neighbors[count - 1] == GRAPH_NEIGHBOR_SENTINEL)
        --count;
    return count;
}

template <typename T, typename CT, typename LabelT> inline T *PQFlashIndex<T, CT, LabelT>::offset_to_node_coords(char *node_buf)
{
    return reinterpret_cast<T *>(node_buf);
}

template <typename T, typename CT, typename LabelT>
float PQFlashIndex<T, CT, LabelT>::distance_to_disk_payload(
    const uint8_t *payload, const T *query, disk_vector_distance_t *codec_distance)
{
    if (_disk_vector_codec)
    {
        if (codec_distance == nullptr)
            throw ANNException("Missing per-query disk-vector distance computer", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        return codec_distance->distance_to_code(payload);
    }
    return _dist_cmp->compare(query, reinterpret_cast<const T *>(payload),
                              static_cast<uint32_t>(_data_dim));
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::setup_thread_data(uint64_t nthreads, uint64_t visited_reserve)
{
    diskann::cout << "Setting up thread-specific contexts for nthreads: " << nthreads << std::endl;
// omp parallel for to generate unique thread IDs
#pragma omp parallel for num_threads((int)nthreads)
    for (int64_t thread = 0; thread < (int64_t)nthreads; thread++)
    {
#pragma omp critical
        {
            SSDThreadData<T, CT> *data = new SSDThreadData<T, CT>(this->_aligned_dim,
                                                                  this->_aligned_compressed_vec_dim,
                                                                  this->_max_degree,
                                                                  this->_faiss_storage.get(),
                                                                  visited_reserve);
            this->reader->register_thread();
            data->ctx = this->reader->get_ctx();
            this->_thread_data.push(data);
        }
    }
    _load_flag = true;
}

template <typename T, typename CT, typename LabelT>
std::vector<bool> PQFlashIndex<T, CT, LabelT>::read_nodes(const std::vector<uint32_t> &node_ids,
                                                          std::vector<T *> &coord_buffers,
                                                          std::vector<std::pair<uint32_t, uint32_t *>> &nbr_buffers)
{
    std::vector<AlignedRead> read_reqs;
    std::vector<bool> retval(node_ids.size(), true);

    char *buf = nullptr;
    const uint64_t read_alignment = _separate_graph_vectors ? _graph_block_size : defaults::SECTOR_LEN;
    const uint64_t read_bytes = _separate_graph_vectors
        ? _graph_block_size
        : (_nnodes_per_sector > 0 ? 1 : DIV_ROUND_UP(_max_node_len, defaults::SECTOR_LEN)) * defaults::SECTOR_LEN;
    alloc_aligned((void **)&buf, node_ids.size() * read_bytes, read_alignment);

    // create read requests
    for (size_t i = 0; i < node_ids.size(); ++i)
    {
        auto node_id = node_ids[i];

        AlignedRead read;
        read.len = read_bytes;
        read.buf = buf + i * read_bytes;
        read.offset = get_node_sector(node_id) * read_alignment;
        read_reqs.push_back(read);
    }

    // borrow thread data and issue reads
    ScratchStoreManager<SSDThreadData<T, CT>> manager(this->_thread_data);
    auto this_thread_data = manager.scratch_space();
    IOContext &ctx = this_thread_data->ctx;
    reader->read(read_reqs, ctx);

    // copy reads into buffers
    for (uint32_t i = 0; i < read_reqs.size(); i++)
    {
#if defined(_WINDOWS) && defined(USE_BING_INFRA) // this block is to handle failed reads in
                                                 // production settings
        if ((*ctx.m_pRequestsStatus)[i] != IOContext::READ_SUCCESS)
        {
            retval[i] = false;
            continue;
        }
#endif

        char *node_buf = offset_to_node((char *)read_reqs[i].buf, node_ids[i]);

        if (coord_buffers[i] != nullptr && !_separate_graph_vectors)
        {
            T *node_coords = offset_to_node_coords(node_buf);
            memcpy(coord_buffers[i], node_coords, _disk_bytes_per_point);
        }

        if (nbr_buffers[i].second != nullptr)
        {
            uint32_t *node_nhood = offset_to_node_nhood(node_buf);
            const uint32_t num_nbrs = node_nhood_size(node_nhood);
            nbr_buffers[i].first = num_nbrs;
            memcpy(nbr_buffers[i].second, node_nhood, num_nbrs * sizeof(uint32_t));
        }
    }

    aligned_free(buf);

    return retval;
}

template <typename T, typename CT, typename LabelT> void PQFlashIndex<T, CT, LabelT>::load_cache_list(std::vector<uint32_t> &node_list)
{
    diskann::cout << "Loading the cache list into memory.." << std::flush;
    size_t num_cached_nodes = node_list.size();

    // Allocate space for neighborhood cache
    _nhood_cache_buf = new uint32_t[num_cached_nodes * _max_degree];
    memset(_nhood_cache_buf, 0, num_cached_nodes * _max_degree * sizeof(uint32_t));

    // Separate layouts cache graph neighborhoods only. Vector payloads remain
    // asynchronous primary data and are never preloaded with the graph cache.
    if (!_separate_graph_vectors && num_cached_nodes != 0)
    {
        const size_t payload_cache_bytes = num_cached_nodes * _disk_bytes_per_point;
        diskann::alloc_aligned((void **)&_disk_payload_cache_buf, payload_cache_bytes, 8 * sizeof(T));
        memset(_disk_payload_cache_buf, 0, payload_cache_bytes);
    }

    size_t BLOCK_SIZE = 8;
    size_t num_blocks = DIV_ROUND_UP(num_cached_nodes, BLOCK_SIZE);
    for (size_t block = 0; block < num_blocks; block++)
    {
        size_t start_idx = block * BLOCK_SIZE;
        size_t end_idx = (std::min)(num_cached_nodes, (block + 1) * BLOCK_SIZE);

        // Copy offset into buffers to read into
        std::vector<uint32_t> nodes_to_read;
        std::vector<T *> coord_buffers;
        std::vector<std::pair<uint32_t, uint32_t *>> nbr_buffers;
        for (size_t node_idx = start_idx; node_idx < end_idx; node_idx++)
        {
            nodes_to_read.push_back(node_list[node_idx]);
            coord_buffers.push_back(_separate_graph_vectors ? nullptr : reinterpret_cast<T *>(
                _disk_payload_cache_buf + node_idx * _disk_bytes_per_point));
            nbr_buffers.emplace_back(0, _nhood_cache_buf + node_idx * _max_degree);
        }

        // issue the reads
        auto read_status = read_nodes(nodes_to_read, coord_buffers, nbr_buffers);

        // check for success and insert into the cache.
        for (size_t i = 0; i < read_status.size(); i++)
        {
            if (read_status[i] == true)
            {
                if (!_separate_graph_vectors)
                    _disk_payload_cache.insert(std::make_pair(
                        nodes_to_read[i], reinterpret_cast<uint8_t *>(coord_buffers[i])));
                _nhood_cache.insert(std::make_pair(nodes_to_read[i], nbr_buffers[i]));
            }
        }
    }
    diskann::cout << "..done." << std::endl;
}

#ifdef EXEC_ENV_OLS
template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::generate_cache_list_from_sample_queries(MemoryMappedFiles &files, std::string sample_bin,
                                                                      uint64_t l_search, uint64_t beamwidth,
                                                                      uint64_t num_nodes_to_cache, uint32_t nthreads,
                                                                      std::vector<uint32_t> &node_list)
{
#else
template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::generate_cache_list_from_sample_queries(std::string sample_bin, uint64_t l_search,
                                                                      uint64_t beamwidth, uint64_t num_nodes_to_cache,
                                                                      uint32_t nthreads,
                                                                      std::vector<uint32_t> &node_list)
{
#endif
    if (num_nodes_to_cache >= this->_num_points)
    {
        // for small num_points and big num_nodes_to_cache, use below way to get the node_list quickly
        node_list.resize(this->_num_points);
        for (uint32_t i = 0; i < this->_num_points; ++i)
        {
            node_list[i] = i;
        }
        return;
    }

    this->_count_visited_nodes = true;
    this->_node_visit_counter.clear();
    this->_node_visit_counter.resize(this->_num_points);
    for (uint32_t i = 0; i < _node_visit_counter.size(); i++)
    {
        this->_node_visit_counter[i].first = i;
        this->_node_visit_counter[i].second = 0;
    }

    uint64_t sample_num, sample_dim, sample_aligned_dim;
    T *samples;

#ifdef EXEC_ENV_OLS
    if (files.fileExists(sample_bin))
    {
        diskann::load_aligned_bin<T>(files, sample_bin, samples, sample_num, sample_dim, sample_aligned_dim);
    }
#else
    if (file_exists(sample_bin))
    {
        diskann::load_aligned_bin<T>(sample_bin, samples, sample_num, sample_dim, sample_aligned_dim);
    }
#endif
    else
    {
        diskann::cerr << "Sample bin file not found. Not generating cache." << std::endl;
        return;
    }

    std::vector<uint64_t> tmp_result_ids_64(sample_num, 0);
    std::vector<float> tmp_result_dists(sample_num, 0);

    bool filtered_search = false;
    std::vector<LabelT> random_query_filters(sample_num);
    if (_filter_to_medoid_ids.size() != 0)
    {
        filtered_search = true;
        generate_random_labels(random_query_filters, (uint32_t)sample_num, nthreads);
    }

#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t i = 0; i < (int64_t)sample_num; i++)
    {
        auto &label_for_search = random_query_filters[i];
        // run a search on the sample query with a random label (sampled from base label distribution), and it will
        // concurrently update the node_visit_counter to track most visited nodes. The last false is to not use the
        // "use_reorder_data" option which enables a final reranking if the disk index itself contains only PQ data.
        cached_beam_search(samples + (i * sample_aligned_dim), 1, l_search, tmp_result_ids_64.data() + i,
                           tmp_result_dists.data() + i, beamwidth, filtered_search, label_for_search, false);
    }

    std::sort(this->_node_visit_counter.begin(), _node_visit_counter.end(),
              [](std::pair<uint32_t, uint32_t> &left, std::pair<uint32_t, uint32_t> &right) {
                  return left.second > right.second;
              });
    node_list.clear();
    node_list.shrink_to_fit();
    num_nodes_to_cache = std::min(num_nodes_to_cache, this->_node_visit_counter.size());
    node_list.reserve(num_nodes_to_cache);
    for (uint64_t i = 0; i < num_nodes_to_cache; i++)
    {
        node_list.push_back(this->_node_visit_counter[i].first);
    }
    this->_count_visited_nodes = false;

    diskann::aligned_free(samples);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cache_bfs_levels(uint64_t num_nodes_to_cache, std::vector<uint32_t> &node_list,
                                               const bool shuffle)
{
    std::random_device rng;
    std::mt19937 urng(rng());

    tsl::robin_set<uint32_t> node_set;

    // Do not cache more than 10% of the nodes in the index
    uint64_t tenp_nodes = (uint64_t)(std::round(this->_num_points * 0.1));
    if (num_nodes_to_cache > tenp_nodes)
    {
        diskann::cout << "Reducing nodes to cache from: " << num_nodes_to_cache << " to: " << tenp_nodes
                      << "(10 percent of total nodes:" << this->_num_points << ")" << std::endl;
        num_nodes_to_cache = tenp_nodes == 0 ? 1 : tenp_nodes;
    }
    diskann::cout << "Caching " << num_nodes_to_cache << "..." << std::endl;

    std::unique_ptr<tsl::robin_set<uint32_t>> cur_level, prev_level;
    cur_level = std::make_unique<tsl::robin_set<uint32_t>>();
    prev_level = std::make_unique<tsl::robin_set<uint32_t>>();

    for (uint64_t miter = 0; miter < _num_medoids && cur_level->size() < num_nodes_to_cache; miter++)
    {
        cur_level->insert(_medoids[miter]);
    }

    if ((_filter_to_medoid_ids.size() > 0) && (cur_level->size() < num_nodes_to_cache))
    {
        for (auto &x : _filter_to_medoid_ids)
        {
            for (auto &y : x.second)
            {
                cur_level->insert(y);
                if (cur_level->size() == num_nodes_to_cache)
                    break;
            }
            if (cur_level->size() == num_nodes_to_cache)
                break;
        }
    }

    uint64_t lvl = 1;
    uint64_t prev_node_set_size = 0;
    while ((node_set.size() + cur_level->size() < num_nodes_to_cache) && cur_level->size() != 0)
    {
        // swap prev_level and cur_level
        std::swap(prev_level, cur_level);
        // clear cur_level
        cur_level->clear();

        std::vector<uint32_t> nodes_to_expand;

        for (const uint32_t &id : *prev_level)
        {
            if (node_set.find(id) != node_set.end())
            {
                continue;
            }
            node_set.insert(id);
            nodes_to_expand.push_back(id);
        }

        if (shuffle)
            std::shuffle(nodes_to_expand.begin(), nodes_to_expand.end(), urng);
        else
            std::sort(nodes_to_expand.begin(), nodes_to_expand.end());

        diskann::cout << "Level: " << lvl << std::flush;
        bool finish_flag = false;

        uint64_t BLOCK_SIZE = 1024;
        uint64_t nblocks = DIV_ROUND_UP(nodes_to_expand.size(), BLOCK_SIZE);
        for (size_t block = 0; block < nblocks && !finish_flag; block++)
        {
            diskann::cout << "." << std::flush;
            size_t start = block * BLOCK_SIZE;
            size_t end = (std::min)((block + 1) * BLOCK_SIZE, nodes_to_expand.size());

            std::vector<uint32_t> nodes_to_read;
            std::vector<T *> coord_buffers(end - start, nullptr);
            std::vector<std::pair<uint32_t, uint32_t *>> nbr_buffers;

            for (size_t cur_pt = start; cur_pt < end; cur_pt++)
            {
                nodes_to_read.push_back(nodes_to_expand[cur_pt]);
                nbr_buffers.emplace_back(0, new uint32_t[_max_degree]);
            }

            // issue read requests
            auto read_status = read_nodes(nodes_to_read, coord_buffers, nbr_buffers);

            // process each nhood buf
            for (uint32_t i = 0; i < read_status.size(); i++)
            {
                if (read_status[i] == false)
                {
                    continue;
                }
                else
                {
                    uint32_t nnbrs = nbr_buffers[i].first;
                    uint32_t *nbrs = nbr_buffers[i].second;

                    // explore next level
                    for (uint32_t j = 0; j < nnbrs && !finish_flag; j++)
                    {
                        if (node_set.find(nbrs[j]) == node_set.end())
                        {
                            cur_level->insert(nbrs[j]);
                        }
                        if (cur_level->size() + node_set.size() >= num_nodes_to_cache)
                        {
                            finish_flag = true;
                        }
                    }
                }
                delete[] nbr_buffers[i].second;
            }
        }

        diskann::cout << ". #nodes: " << node_set.size() - prev_node_set_size
                      << ", #nodes thus far: " << node_set.size() << std::endl;
        prev_node_set_size = node_set.size();
        lvl++;
    }

    assert(node_set.size() + cur_level->size() == num_nodes_to_cache || cur_level->size() == 0);

    node_list.clear();
    node_list.reserve(node_set.size() + cur_level->size());
    for (auto node : node_set)
        node_list.push_back(node);
    for (auto node : *cur_level)
        node_list.push_back(node);

    diskann::cout << "Level: " << lvl << std::flush;
    diskann::cout << ". #nodes: " << node_list.size() - prev_node_set_size << ", #nodes thus far: " << node_list.size()
                  << std::endl;
    diskann::cout << "done" << std::endl;
}

template <typename T, typename CT, typename LabelT> void PQFlashIndex<T, CT, LabelT>::use_medoids_data_as_centroids()
{
    if (_centroid_data != nullptr)
        aligned_free(_centroid_data);
    alloc_aligned(((void **)&_centroid_data), _num_medoids * _aligned_dim * sizeof(float), 32);
    std::memset(_centroid_data, 0, _num_medoids * _aligned_dim * sizeof(float));

    diskann::cout << "Loading centroid data from medoids vector data of " << _num_medoids << " medoid(s)" << std::endl;

    if (_separate_graph_vectors)
    {
        std::ifstream vectors(_vector_local_path, std::ios::binary);
        if (!vectors) throw ANNException("Unable to open mandatory vector file for medoids", -1,
                                         __FUNCSIG__, __FILE__, __LINE__);
        std::vector<uint8_t> payload(_vector_bytes_per_point);
        std::vector<float> decoded(_disk_vector_codec ? _data_dim : 0);
        for (uint64_t cur_m = 0; cur_m < _num_medoids; ++cur_m)
        {
            const uint64_t id = _medoids[cur_m];
            const uint64_t position = _vector_position_by_id ? _vector_position_by_id[id] :
                                      (_position_by_id ? _position_by_id[id] : id);
            uint64_t offset = _vector_block_size;
            if (_separate_metadata.vectors_per_block)
                offset += (position / _separate_metadata.vectors_per_block) * _vector_block_size +
                          (position % _separate_metadata.vectors_per_block) * _vector_bytes_per_point;
            else
                offset += position * _separate_metadata.blocks_per_vector * _vector_block_size;
            vectors.seekg(static_cast<std::streamoff>(offset));
            vectors.read(reinterpret_cast<char *>(payload.data()), _vector_bytes_per_point);
            if (!vectors) throw ANNException("Unable to read medoid from mandatory vector file", -1,
                                             __FUNCSIG__, __FILE__, __LINE__);
            if (_disk_vector_codec)
            {
                _disk_vector_codec->decode(1, payload.data(), decoded.data());
                std::copy(decoded.begin(), decoded.end(), _centroid_data + cur_m * _aligned_dim);
            }
            else
            {
                const T *vector = reinterpret_cast<const T *>(payload.data());
                for (uint32_t dim = 0; dim < _data_dim; ++dim)
                    _centroid_data[cur_m * _aligned_dim + dim] = static_cast<float>(vector[dim]);
            }
        }
        return;
    }

    std::vector<uint32_t> nodes_to_read;
    std::vector<std::vector<uint8_t>> medoid_payloads(
        _num_medoids, std::vector<uint8_t>(_disk_bytes_per_point));
    std::vector<T *> medoid_bufs;
    std::vector<std::pair<uint32_t, uint32_t *>> nbr_bufs;

    for (uint64_t cur_m = 0; cur_m < _num_medoids; cur_m++)
    {
        nodes_to_read.push_back(_medoids[cur_m]);
        medoid_bufs.push_back(reinterpret_cast<T *>(medoid_payloads[cur_m].data()));
        nbr_bufs.emplace_back(0, nullptr);
    }

    auto read_status = read_nodes(nodes_to_read, medoid_bufs, nbr_bufs);
    std::vector<float> decoded(_disk_vector_codec ? _data_dim : 0);
    for (uint64_t cur_m = 0; cur_m < _num_medoids; cur_m++)
    {
        if (!read_status[cur_m])
            throw ANNException("Unable to read a medoid", -1, __FUNCSIG__, __FILE__, __LINE__);
        if (_disk_vector_codec)
        {
            _disk_vector_codec->decode(1, medoid_payloads[cur_m].data(), decoded.data());
            std::copy(decoded.begin(), decoded.end(), _centroid_data + cur_m * _aligned_dim);
        }
        else
        {
            const T *vector = reinterpret_cast<const T *>(medoid_payloads[cur_m].data());
            for (uint32_t i = 0; i < _data_dim; ++i)
                _centroid_data[cur_m * _aligned_dim + i] = static_cast<float>(vector[i]);
        }
    }
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::generate_random_labels(std::vector<LabelT> &labels, const uint32_t num_labels,
                                                     const uint32_t nthreads)
{
    std::random_device rd;
    labels.clear();
    labels.resize(num_labels);

    uint64_t num_total_labels = _pts_to_label_offsets[_num_points - 1] + _pts_to_label_counts[_num_points - 1];
    std::mt19937 gen(rd());
    if (num_total_labels == 0)
    {
        std::stringstream stream;
        stream << "No labels found in data. Not sampling random labels ";
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    std::uniform_int_distribution<uint64_t> dis(0, num_total_labels - 1);

#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t i = 0; i < num_labels; i++)
    {
        uint64_t rnd_loc = dis(gen);
        labels[i] = (LabelT)_pts_to_labels[rnd_loc];
    }
}

template <typename T, typename CT, typename LabelT>
std::unordered_map<std::string, LabelT> PQFlashIndex<T, CT, LabelT>::load_label_map(std::basic_istream<char> &map_reader)
{
    std::unordered_map<std::string, LabelT> string_to_int_mp;
    std::string line, token;
    LabelT token_as_num;
    std::string label_str;
    while (std::getline(map_reader, line))
    {
        std::istringstream iss(line);
        getline(iss, token, '\t');
        label_str = token;
        getline(iss, token, '\t');
        token_as_num = (LabelT)std::stoul(token);
        string_to_int_mp[label_str] = token_as_num;
    }
    return string_to_int_mp;
}

template <typename T, typename CT, typename LabelT>
LabelT PQFlashIndex<T, CT, LabelT>::get_converted_label(const std::string &filter_label)
{
    if (_label_map.find(filter_label) != _label_map.end())
    {
        return _label_map[filter_label];
    }
    if (_use_universal_label)
    {
        return _universal_filter_label;
    }
    std::stringstream stream;
    stream << "Unable to find label in the Label Map";
    diskann::cerr << stream.str() << std::endl;
    throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::reset_stream_for_reading(std::basic_istream<char> &infile)
{
    infile.clear();
    infile.seekg(0);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::get_label_file_metadata(const std::string &fileContent, uint32_t &num_pts,
                                                      uint32_t &num_total_labels)
{
    num_pts = 0;
    num_total_labels = 0;

    size_t file_size = fileContent.length();

    std::string label_str;
    size_t cur_pos = 0;
    size_t next_pos = 0;
    while (cur_pos < file_size && cur_pos != std::string::npos)
    {
        next_pos = fileContent.find('\n', cur_pos);
        if (next_pos == std::string::npos)
        {
            break;
        }

        size_t lbl_pos = cur_pos;
        size_t next_lbl_pos = 0;
        while (lbl_pos < next_pos && lbl_pos != std::string::npos)
        {
            next_lbl_pos = fileContent.find(',', lbl_pos);
            if (next_lbl_pos == std::string::npos) // the last label
            {
                next_lbl_pos = next_pos;
            }

            num_total_labels++;

            lbl_pos = next_lbl_pos + 1;
        }

        cur_pos = next_pos + 1;

        num_pts++;
    }

    diskann::cout << "Labels file metadata: num_points: " << num_pts << ", #total_labels: " << num_total_labels
                  << std::endl;
}

template <typename T, typename CT, typename LabelT>
inline bool PQFlashIndex<T, CT, LabelT>::point_has_label(uint32_t point_id, LabelT label_id)
{
    uint32_t start_vec = _pts_to_label_offsets[point_id];
    uint32_t num_lbls = _pts_to_label_counts[point_id];
    bool ret_val = false;
    for (uint32_t i = 0; i < num_lbls; i++)
    {
        if (_pts_to_labels[start_vec + i] == label_id)
        {
            ret_val = true;
            break;
        }
    }
    return ret_val;
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::parse_label_file(std::basic_istream<char> &infile, size_t &num_points_labels)
{
    infile.seekg(0, std::ios::end);
    size_t file_size = infile.tellg();

    std::string buffer(file_size, ' ');

    infile.seekg(0, std::ios::beg);
    infile.read(&buffer[0], file_size);

    std::string line;
    uint32_t line_cnt = 0;

    uint32_t num_pts_in_label_file;
    uint32_t num_total_labels;
    get_label_file_metadata(buffer, num_pts_in_label_file, num_total_labels);

    _pts_to_label_offsets = new uint32_t[num_pts_in_label_file];
    _pts_to_label_counts = new uint32_t[num_pts_in_label_file];
    _pts_to_labels = new LabelT[num_total_labels];
    uint32_t labels_seen_so_far = 0;

    std::string label_str;
    size_t cur_pos = 0;
    size_t next_pos = 0;
    while (cur_pos < file_size && cur_pos != std::string::npos)
    {
        next_pos = buffer.find('\n', cur_pos);
        if (next_pos == std::string::npos)
        {
            break;
        }

        _pts_to_label_offsets[line_cnt] = labels_seen_so_far;
        uint32_t &num_lbls_in_cur_pt = _pts_to_label_counts[line_cnt];
        num_lbls_in_cur_pt = 0;

        size_t lbl_pos = cur_pos;
        size_t next_lbl_pos = 0;
        while (lbl_pos < next_pos && lbl_pos != std::string::npos)
        {
            next_lbl_pos = buffer.find(',', lbl_pos);
            if (next_lbl_pos == std::string::npos) // the last label in the whole file
            {
                next_lbl_pos = next_pos;
            }

            if (next_lbl_pos > next_pos) // the last label in one line, just read to the end
            {
                next_lbl_pos = next_pos;
            }

            label_str.assign(buffer.c_str() + lbl_pos, next_lbl_pos - lbl_pos);
            if (label_str[label_str.length() - 1] == '\t') // '\t' won't exist in label file?
            {
                label_str.erase(label_str.length() - 1);
            }

            LabelT token_as_num = (LabelT)std::stoul(label_str);
            _pts_to_labels[labels_seen_so_far++] = (LabelT)token_as_num;
            num_lbls_in_cur_pt++;

            // move to next label
            lbl_pos = next_lbl_pos + 1;
        }

        // move to next line
        cur_pos = next_pos + 1;

        if (num_lbls_in_cur_pt == 0)
        {
            diskann::cout << "No label found for point " << line_cnt << std::endl;
            exit(-1);
        }

        line_cnt++;
    }

    num_points_labels = line_cnt;
    reset_stream_for_reading(infile);
}

template <typename T, typename CT, typename LabelT> void PQFlashIndex<T, CT, LabelT>::set_universal_label(const LabelT &label)
{
    _use_universal_label = true;
    _universal_filter_label = label;
}

#ifdef EXEC_ENV_OLS
template <typename T, typename CT, typename LabelT>
int PQFlashIndex<T, CT, LabelT>::load(MemoryMappedFiles &files, uint32_t num_threads, const char *index_prefix)
{
#else
template <typename T, typename CT, typename LabelT> int PQFlashIndex<T, CT, LabelT>::load(uint32_t num_threads,
                                                                                          const index_artifacts_t &artifacts)
{
#endif
    _artifacts = artifacts;
    std::string pq_table_bin = artifacts.resolve(Artifact::train_codec) + "_pq_pivots.bin";
    std::string pq_compressed_vectors = artifacts.resolve(Artifact::encode_base) + "_pq_compressed.bin";
    std::string _disk_index_file = artifacts.resolve(Artifact::create_disc_layout) + "_disk.index";
    std::string ext_compressed_data = artifacts.resolve(Artifact::encode_ext) + "_ext_compressed.bin";

    const std::string& base_path = artifacts.base_path;
    if(not base_path.empty()){
        diskann::cout<<"Loading base vecs from "<<base_path<<std::endl;
        _base_file = mmaped_fbin_file_t ( base_path );
    }
#ifdef EXEC_ENV_OLS
    return load_from_separate_paths(files, num_threads, _disk_index_file.c_str(), pq_table_bin.c_str(),
                                    pq_compressed_vectors.c_str());
#else
    return load_from_separate_paths(num_threads, _disk_index_file.c_str(), pq_table_bin.c_str(),
                                    pq_compressed_vectors.c_str(), ext_compressed_data.c_str());
#endif
}

#ifdef EXEC_ENV_OLS
template <typename T, typename CT, typename LabelT>
int PQFlashIndex<T, CT, LabelT>::load_from_separate_paths(diskann::MemoryMappedFiles &files, uint32_t num_threads,
                                                      const char *index_filepath, const char *pivots_filepath,
                                                      const char *compressed_filepath)
{
#else
template <typename T, typename CT, typename LabelT>
int PQFlashIndex<T, CT, LabelT>::load_from_separate_paths(uint32_t num_threads, const char *index_filepath,
                                                      const char *pivots_filepath, const char *compressed_filepath,
                                                      const char *ext_compressed_filepath)
{
#endif
    std::string pq_table_bin = pivots_filepath;
    std::string faiss_mcq_meta_file = std::string(pivots_filepath) + ".meta";
    std::string pq_compressed_vectors = compressed_filepath;
    std::string _disk_index_file = index_filepath;
    this->_disk_index_file = index_filepath;
    std::string ext_compressed_meta = std::string(ext_compressed_filepath) + ".meta";

    std::string labels_file = std ::string(_disk_index_file) + "_labels.txt";
    std::string labels_to_medoids = std ::string(_disk_index_file) + "_labels_to_medoids.txt";
    std::string dummy_map_file = std ::string(_disk_index_file) + "_dummy_map.txt";
    std::string labels_map_file = std ::string(_disk_index_file) + "_labels_map.txt";
    size_t num_pts_in_label_file = 0;

    //Dimension of original vectors is read from pq tables.
    //We have to keep pq_table_bin file around,
    //since its the only place where we can obtain original dimension.
    //meta from index (disk_ndims) is not suitable see comment below.
    size_t original_vecs_dim;
#ifdef EXEC_ENV_OLS
    get_bin_metadata(files, pq_table_bin, pq_file_num_centroids, pq_file_dim, METADATA_SIZE);
#else

    if (file_exists(faiss_mcq_meta_file)){
        //pq_table_bin is faiss index file
        size_t compressed_vec_size;
        get_bin_metadata(faiss_mcq_meta_file, compressed_vec_size, original_vecs_dim);
        size_t temp, center_dim;
        float* cd;
        diskann::load_bin<float>(faiss_mcq_meta_file, cd, temp, center_dim, 8);
        std::unique_ptr<float[]> centroid(cd);

        if ((center_dim != original_vecs_dim) || (temp != 1)){
            diskann::cout << "Error reading mcq meta file " << faiss_mcq_meta_file << ". file_dim  = " << center_dim
            << ", file_cols = " << temp << " but expecting " << original_vecs_dim << " entries in 1 dimension.";
            throw diskann::ANNException("Error reading mcq meta file.", -1, __FUNCSIG__, __FILE__, __LINE__);
        }
        validate_faiss_centroid(centroid.get(), center_dim);
    } else if(file_exists(pq_table_bin)){
        size_t pq_file_num_centroids;
        get_bin_metadata(pq_table_bin, pq_file_num_centroids, original_vecs_dim, METADATA_SIZE);
        if (pq_file_num_centroids != 256)
        {
            diskann::cout << "Error. Number of PQ centroids is not 256. Exiting." << std::endl;
            return -1;
        }
    }else if(file_exists(ext_compressed_meta)){
        size_t temp;
        get_bin_metadata(ext_compressed_meta, temp, original_vecs_dim);
    }else {
        throw diskann::ANNException("Meta file is not found!", -1, __FUNCSIG__, __FILE__, __LINE__);
    }
#endif


    this->_data_dim = original_vecs_dim;
    // will change later if we use PQ on disk or if we are using
    // inner product without PQ
    this->_disk_bytes_per_point = this->_data_dim * sizeof(T);
    this->_aligned_dim = ROUND_UP(this->_data_dim, 8);

    if (file_exists(faiss_mcq_meta_file)){
        // Materialize remote objects in the local cache, then let Faiss expose
        // MaybeOwnedVector fields (including flat codes) as zero-copy mmap
        // views. This avoids allocating a second packed copy before unpacking.
        auto compressed_rp = diskann::resolve_storage(compressed_filepath);
        const std::string local_compressed_path =
            compressed_rp.backend.ensure_local(compressed_rp.path);
        auto mapping = std::make_shared<faiss::MmappedFileMappingOwner>(
            local_compressed_path);
        faiss::MappedFileIOReader reader(mapping);
        std::unique_ptr<faiss::Index> index(faiss::read_index(&reader));
        if (faiss::IndexFlatCodes* flat_codes_index = dynamic_cast<faiss::IndexFlatCodes*>(index.get())) {
            this->_faiss_storage.reset(flat_codes_index);
            this->_num_points = _faiss_storage->ntotal;
            index.release();
            diskann::cout
            << "Loaded faiss index with compressed vectors. #points: " << _num_points
            << " #dim: " << _data_dim << " #aligned_dim: " << _aligned_dim
            << " #compressed_dim: " << _faiss_storage->d<< std::endl;

        }else {
            throw diskann::ANNException("Unknown faiss index is read from " +
                                        std::string(compressed_filepath), -1);
        }

    }else if(file_exists(pq_compressed_vectors)){

        size_t npts_u64, nchunks_u64;
#ifdef EXEC_ENV_OLS
    diskann::load_bin<uint8_t>(files, pq_compressed_vectors, this->data, npts_u64, nchunks_u64);
#else
    auto compressed_rp = diskann::resolve_storage(pq_compressed_vectors);
    const std::string local_compressed_path =
            compressed_rp.backend.ensure_local(compressed_rp.path);

    diskann::load_bin<uint8_t>(local_compressed_path, this->data, npts_u64, nchunks_u64);
#endif
        this->_num_points = npts_u64;
        this->_n_chunks = nchunks_u64;
    }else if (file_exists(ext_compressed_filepath)) {
        size_t points_num;
        diskann::get_bin_metadata(ext_compressed_filepath, points_num, _compressed_vec_dim);
        this->_num_points = points_num;
        this->_aligned_compressed_vec_dim = ROUND_UP(this->_compressed_vec_dim, 8);

        _compressed_data = std::make_shared<InMemDataStore<CT>>(points_num, _compressed_vec_dim,
                                                                std::move(_compressed_dist_cmp));
        _compressed_data->load(ext_compressed_filepath);
        diskann::cout
        << "Loaded in-memory externally compressed vectors. #points: " << _num_points
        << " #dim: " << _data_dim << " #aligned_dim: " << _aligned_dim
        << " #compressed_dim: " << _compressed_vec_dim<<" #aligned_compressed_dim: "<<_aligned_compressed_vec_dim
        << std::endl;

    }else{
        throw diskann::ANNException("Either pq compressed or ext compressed should be provided for pq_flash_index", -1);
    }
#ifdef EXEC_ENV_OLS
    if (files.fileExists(labels_file))
    {
        FileContent &content_labels = files.getContent(labels_file);
        std::stringstream infile(std::string((const char *)content_labels._content, content_labels._size));
#else
    if (file_exists(labels_file))
    {
        std::ifstream infile(labels_file, std::ios::binary);
        if (infile.fail())
        {
            throw diskann::ANNException(std::string("Failed to open file ") + labels_file, -1);
        }
#endif
        parse_label_file(infile, num_pts_in_label_file);
        assert(num_pts_in_label_file == this->_num_points);

#ifndef EXEC_ENV_OLS
        infile.close();
#endif

#ifdef EXEC_ENV_OLS
        FileContent &content_labels_map = files.getContent(labels_map_file);
        std::stringstream map_reader(std::string((const char *)content_labels_map._content, content_labels_map._size));
#else
        std::ifstream map_reader(labels_map_file);
#endif
        _label_map = load_label_map(map_reader);

#ifndef EXEC_ENV_OLS
        map_reader.close();
#endif

#ifdef EXEC_ENV_OLS
        if (files.fileExists(labels_to_medoids))
        {
            FileContent &content_labels_to_meoids = files.getContent(labels_to_medoids);
            std::stringstream medoid_stream(
                std::string((const char *)content_labels_to_meoids._content, content_labels_to_meoids._size));
#else
        if (file_exists(labels_to_medoids))
        {
            std::ifstream medoid_stream(labels_to_medoids);
            assert(medoid_stream.is_open());
#endif
            std::string line, token;

            _filter_to_medoid_ids.clear();
            try
            {
                while (std::getline(medoid_stream, line))
                {
                    std::istringstream iss(line);
                    uint32_t cnt = 0;
                    std::vector<uint32_t> medoids;
                    LabelT label;
                    while (std::getline(iss, token, ','))
                    {
                        if (cnt == 0)
                            label = (LabelT)std::stoul(token);
                        else
                            medoids.push_back((uint32_t)stoul(token));
                        cnt++;
                    }
                    _filter_to_medoid_ids[label].swap(medoids);
                }
            }
            catch (std::system_error &e)
            {
                throw FileException(labels_to_medoids, e, __FUNCSIG__, __FILE__, __LINE__);
            }
        }
        std::string univ_label_file = std ::string(_disk_index_file) + "_universal_label.txt";

#ifdef EXEC_ENV_OLS
        if (files.fileExists(univ_label_file))
        {
            FileContent &content_univ_label = files.getContent(univ_label_file);
            std::stringstream universal_label_reader(
                std::string((const char *)content_univ_label._content, content_univ_label._size));
#else
        if (file_exists(univ_label_file))
        {
            std::ifstream universal_label_reader(univ_label_file);
            assert(universal_label_reader.is_open());
#endif
            std::string univ_label;
            universal_label_reader >> univ_label;
#ifndef EXEC_ENV_OLS
            universal_label_reader.close();
#endif
            LabelT label_as_num = (LabelT)std::stoul(univ_label);
            set_universal_label(label_as_num);
        }

#ifdef EXEC_ENV_OLS
        if (files.fileExists(dummy_map_file))
        {
            FileContent &content_dummy_map = files.getContent(dummy_map_file);
            std::stringstream dummy_map_stream(
                std::string((const char *)content_dummy_map._content, content_dummy_map._size));
#else
        if (file_exists(dummy_map_file))
        {
            std::ifstream dummy_map_stream(dummy_map_file);
            assert(dummy_map_stream.is_open());
#endif
            std::string line, token;

            while (std::getline(dummy_map_stream, line))
            {
                std::istringstream iss(line);
                uint32_t cnt = 0;
                uint32_t dummy_id;
                uint32_t real_id;
                while (std::getline(iss, token, ','))
                {
                    if (cnt == 0)
                        dummy_id = (uint32_t)stoul(token);
                    else
                        real_id = (uint32_t)stoul(token);
                    cnt++;
                }
                _dummy_pts.insert(dummy_id);
                _has_dummy_pts.insert(real_id);
                _dummy_to_real_map[dummy_id] = real_id;

                if (_real_to_dummy_map.find(real_id) == _real_to_dummy_map.end())
                    _real_to_dummy_map[real_id] = std::vector<uint32_t>();

                _real_to_dummy_map[real_id].emplace_back(dummy_id);
            }
#ifndef EXEC_ENV_OLS
            dummy_map_stream.close();
#endif
            diskann::cout << "Loaded dummy map" << std::endl;
        }
    }

    if (file_exists(pq_compressed_vectors) && !file_exists(faiss_mcq_meta_file)){
#ifdef EXEC_ENV_OLS
    _pq_table.load_pq_centroid_bin(files, pq_table_bin.c_str(), this->_n_chunks);
#else
    _pq_table.load_pq_centroid_bin(pq_table_bin.c_str(), this->_n_chunks);
#endif

        diskann::cout << "Loaded PQ centroids and in-memory compressed vectors. #points: " << _num_points
                    << " #dim: " << _data_dim << " #aligned_dim: " << _aligned_dim << " #chunks: " << _n_chunks
                    << std::endl;

        if (_n_chunks > MAX_PQ_CHUNKS)
        {
            std::stringstream stream;
            stream << "Error loading index. Ensure that max PQ bytes for in-memory "
                    "PQ data does not exceed "
                << MAX_PQ_CHUNKS << std::endl;
            throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
        }
    }

    const std::string disk_pq_pivots_path = this->_disk_index_file + "_pq_pivots.bin";
#ifdef EXEC_ENV_OLS
    const bool has_disk_pq = files.fileExists(disk_pq_pivots_path);
#else
    const bool has_disk_pq = file_exists(disk_pq_pivots_path);
#endif
    if (has_disk_pq)
        throw ANNException("Legacy disk-PQ layouts are not supported; rebuild with raw or Faiss-compressed disk vectors",
                           -1, __FUNCSIG__, __FILE__, __LINE__);

// read index metadata
#ifdef EXEC_ENV_OLS
    // This is a bit tricky. We have to read the header from the
    // disk_index_file. But  this is now exclusively a preserve of the
    // DiskPriorityIO class. So, we need to estimate how many
    // bytes are needed to store the header and read in that many using our
    // 'standard' aligned file reader approach.
    reader->open(_disk_index_file);
    this->setup_thread_data(num_threads);
    this->_max_nthreads = num_threads;

    char *bytes = getHeaderBytes();
    ContentBuf buf(bytes, HEADER_SIZE);
    std::basic_istream<char> index_metadata(&buf);
#else
    // The metadata ifstream and the AlignedFileReader open the disk index by raw
    // path (syscall / fstream), so they need a *local* path resolved through
    // the storage backend (local_root join for local, cache download for S3).
    // Backend-aware calls (file_exists / load_bin) keep using the logical
    // `_disk_index_file`.
    auto rp = diskann::resolve_storage(_disk_index_file);
    std::string disk_index_local = rp.backend.ensure_local(rp.path);
#ifndef _WINDOWS
    // Also retained for the opt-in io_uring path for legacy combined files.
    _graph_local_path = disk_index_local;
#endif
    std::ifstream index_metadata(disk_index_local, std::ios::binary);
#endif

#ifndef EXEC_ENV_OLS
    auto load_runtime_disk_codec = [&](const disk_vector_identity_t &layout_identity,
                                       uint64_t layout_build_id, uint64_t payload_bytes) {
        std::string layout_prefix = _artifacts.resolve(Artifact::create_disc_layout);
        if (layout_prefix.empty())
        {
            layout_prefix = this->_disk_index_file;
            constexpr std::string_view disk_suffix = "_disk.index";
            if (layout_prefix.ends_with(disk_suffix))
                layout_prefix.resize(layout_prefix.size() - disk_suffix.size());
        }
        const std::string codec_path = disk_layout_codec_path(layout_prefix);
        const std::string metadata_path = disk_layout_codec_meta_path(layout_prefix);
        if (!file_exists(codec_path) || !file_exists(metadata_path))
            throw ANNException("Compressed disk layout is incomplete: runtime vector codec sidecar is missing", -1,
                               __FUNCSIG__, __FILE__, __LINE__);

        if (metric == diskann::Metric::INNER_PRODUCT)
            throw ANNException("Faiss disk-vector compression supports L2 and normalized cosine search only", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        auto codec_rp = resolve_storage(codec_path);
        const std::string local_codec_path = codec_rp.backend.ensure_local(codec_rp.path);
        auto codec = std::make_unique<disk_vector_codec_t>(disk_vector_codec_t::load(local_codec_path));
        const auto codec_metadata = read_disk_vector_metadata(metadata_path);
        validate_disk_vector_codec_metadata(codec_metadata, *codec,
                                            disk_vector_metadata_kind::layout_codec);
        if (codec_metadata.codec_identity != layout_identity ||
            codec_metadata.build_id != layout_build_id ||
            codec_metadata.source_point_count != _num_points ||
            codec_metadata.original_dim != _data_dim ||
            codec_metadata.element_type != disk_vector_element_type_for<T>() ||
            codec_metadata.element_width != sizeof(T) ||
            codec_metadata.code_size != payload_bytes)
            throw ANNException("Runtime disk-vector codec does not match the final layout", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        _disk_bytes_per_point = payload_bytes;
        _vector_bytes_per_point = payload_bytes;
        _disk_vector_storage = disk_vector_storage_kind::faiss_flat_code;
        _disk_vector_codec = std::move(codec);
        diskann::cout << "Disk reranking uses Faiss codec " << codec_metadata.factory << " ("
                      << payload_bytes << " bytes/vector, approximate query-to-code distance)" << std::endl;
    };

    if (is_separate_disk_layout(index_metadata))
    {
#ifdef _WINDOWS
        throw ANNException("Separate graph/vector indexes require Linux io_uring", -1, __FUNCSIG__, __FILE__, __LINE__);
#else
        const auto metadata = read_separate_disk_layout_metadata(index_metadata);
        const std::string vector_logical = separate_vector_path(this->_disk_index_file);
        if (!file_exists(vector_logical))
            throw ANNException("Separate graph/vector index is incomplete: mandatory vector file is missing", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        auto vector_rp = diskann::resolve_storage(vector_logical);
        const std::string vector_local = vector_rp.backend.ensure_local(vector_rp.path);
        validate_separate_disk_layout_metadata(metadata, get_file_size(this->_disk_index_file),
                                               get_file_size(vector_logical), _num_points, _data_dim, sizeof(T));
        if (metadata.element_type != static_cast<uint64_t>(disk_vector_element_type_for<T>()))
            throw ANNException("Separate vector element type does not match the search template type", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        const auto vector_storage = static_cast<SeparateVectorStorage>(metadata.vector_storage);
        if (vector_storage == SeparateVectorStorage::faiss_flat_code)
        {
            load_runtime_disk_codec(metadata.codec_identity, metadata.build_id, metadata.vector_bytes);
        }
        else
        {
            _disk_vector_storage = disk_vector_storage_kind::raw;
            _disk_bytes_per_point = metadata.vector_bytes;
            _vector_bytes_per_point = metadata.vector_bytes;
            diskann::cout << "Disk reranking uses raw vectors (exact L2 distance)" << std::endl;
        }
        if (_base_file.has_value())
            throw ANNException("Separate graph/vector indexes do not support --base_path", -1, __FUNCSIG__, __FILE__, __LINE__);
        _separate_graph_vectors = true;
        _separate_metadata = metadata;
        _graph_block_size = metadata.graph_block_size;
        _vector_block_size = metadata.vector_block_size;
        _graph_record_bytes = metadata.graph_record_bytes;
        _graph_nodes_per_block = metadata.graph_nodes_per_block;
        _max_node_len = metadata.graph_record_bytes;
        _nnodes_per_sector = metadata.graph_nodes_per_block;
        _max_degree = metadata.max_degree;
        _num_frozen_points = metadata.frozen_point_count;
        _frozen_location = metadata.frozen_location;
        _reorder_data_exists = false;
        _graph_local_path = disk_index_local;
        _vector_local_path = vector_local;
        if (metadata.physical_order == static_cast<uint64_t>(SeparatePhysicalOrder::position_maps) ||
            metadata.physical_order == static_cast<uint64_t>(SeparatePhysicalOrder::separate_position_maps))
        {
            size_t rows = 0, cols = 0;
            uint32_t *positions = nullptr;
            uint32_t *ids = nullptr;
            load_bin<uint32_t>(separate_position_map_path(this->_disk_index_file), positions, rows, cols);
            if (rows != _num_points || cols != 1)
            {
                delete[] positions;
                throw ANNException("Invalid separate position_by_id mapping dimensions", -1, __FUNCSIG__, __FILE__, __LINE__);
            }
            _position_by_id.reset(positions);
            load_bin<uint32_t>(separate_id_map_path(this->_disk_index_file), ids, rows, cols);
            if (rows != _num_points || cols != 1)
            {
                delete[] ids;
                throw ANNException("Invalid separate id_by_position mapping dimensions", -1, __FUNCSIG__, __FILE__, __LINE__);
            }
            _id_by_position.reset(ids);
            auto validate_maps = [&](const uint32_t *position_by_id, const uint32_t *id_by_position) {
                std::vector<uint8_t> seen(_num_points, 0);
                for (uint64_t id = 0; id < _num_points; ++id)
                {
                    const uint32_t position = position_by_id[id];
                    if (position >= _num_points || seen[position] || id_by_position[position] != id)
                        throw ANNException("Separate physical-order mappings are not inverse permutations", -1,
                                           __FUNCSIG__, __FILE__, __LINE__);
                    seen[position] = 1;
                }
            };
            validate_maps(_position_by_id.get(), _id_by_position.get());
            if (metadata.physical_order == static_cast<uint64_t>(SeparatePhysicalOrder::separate_position_maps))
            {
                positions = nullptr; ids = nullptr;
                load_bin<uint32_t>(separate_vector_position_map_path(this->_disk_index_file), positions, rows, cols);
                if (rows != _num_points || cols != 1)
                {
                    delete[] positions;
                    throw ANNException("Invalid separate vector position mapping dimensions", -1,
                                       __FUNCSIG__, __FILE__, __LINE__);
                }
                _vector_position_by_id.reset(positions);
                load_bin<uint32_t>(separate_vector_id_map_path(this->_disk_index_file), ids, rows, cols);
                if (rows != _num_points || cols != 1)
                {
                    delete[] ids;
                    throw ANNException("Invalid separate vector id mapping dimensions", -1,
                                       __FUNCSIG__, __FILE__, __LINE__);
                }
                _vector_id_by_position.reset(ids);
                validate_maps(_vector_position_by_id.get(), _vector_id_by_position.get());
            }
        }
        diskann::cout << "Detected separate graph/vector index: graph=" << disk_index_local << " ("
                      << metadata.graph_file_size << " bytes), vectors=" << vector_local << " ("
                      << metadata.vector_file_size << " bytes)" << std::endl;
        index_metadata.close();
        reader->open(disk_index_local);
        this->setup_thread_data(num_threads);
        this->_max_nthreads = num_threads;

        const uint64_t medoid_id_on_file = metadata.medoid;
        const std::string medoids_file = _artifacts.resolve(Artifact::create_disc_layout) + "_medoids.bin";
        const std::string centroids_file = _artifacts.resolve(Artifact::create_disc_layout) + "_centroids.bin";
        if (file_exists(medoids_file))
        {
            size_t tmp_dim = 0;
            load_bin<uint32_t>(medoids_file, _medoids, _num_medoids, tmp_dim);
            if (tmp_dim != 1) throw ANNException("Invalid medoids file", -1, __FUNCSIG__, __FILE__, __LINE__);
            if (file_exists(centroids_file))
            {
                size_t num_centroids = 0, aligned_tmp_dim = 0;
                load_aligned_bin<float>(centroids_file, _centroid_data, num_centroids, tmp_dim, aligned_tmp_dim);
                if (num_centroids != _num_medoids || aligned_tmp_dim != _aligned_dim)
                    throw ANNException("Invalid centroids file", -1, __FUNCSIG__, __FILE__, __LINE__);
            }
            else use_medoids_data_as_centroids();
        }
        else
        {
            _num_medoids = 1;
            _medoids = new uint32_t[1]{static_cast<uint32_t>(medoid_id_on_file)};
            use_medoids_data_as_centroids();
        }
        diskann::cout << "done.." << std::endl;
        return 0;
#endif
    }
#endif

    uint32_t nr = 0, nc = 0; // metadata is [nr=u32][nc=u32][nr uint64 values]
    READ_U32(index_metadata, nr);
    READ_U32(index_metadata, nc);
    if (!index_metadata || nc != 1 || nr < 11 || nr > defaults::SECTOR_LEN / sizeof(uint64_t) - 1)
        throw ANNException("Invalid combined disk-index metadata shape", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    std::vector<uint64_t> metadata_values(nr);
    index_metadata.read(reinterpret_cast<char *>(metadata_values.data()),
                        static_cast<std::streamsize>(nr * sizeof(uint64_t)));
    if (!index_metadata)
        throw ANNException("Truncated combined disk-index metadata", -1,
                           __FUNCSIG__, __FILE__, __LINE__);

    const uint64_t block_size = metadata_values[0];
    if (block_size > 128 * 4096 || block_size < 4096)
        throw ANNException("Unsupported block_size: " + std::to_string(block_size),
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    defaults::init_block_size(block_size);
    diskann::cout << "Block size is set to " << defaults::SECTOR_LEN << std::endl;

    const uint64_t disk_nnodes = metadata_values[1];
    const uint64_t disk_ndims = metadata_values[2];
    if (disk_nnodes != _num_points)
    {
        diskann::cout << "Mismatch in #points for compressed data file and disk index file: "
                      << disk_nnodes << " vs " << _num_points << std::endl;
        return -1;
    }

    const size_t medoid_id_on_file = metadata_values[3];
    _max_node_len = metadata_values[4];
    _nnodes_per_sector = metadata_values[5];
    _num_frozen_points = metadata_values[6];
    const uint64_t file_frozen_id = metadata_values[7];
    _starters_num = metadata_values[8]; // retained for compatibility
    _reorder_data_exists = metadata_values[9] != 0;

    if (_reorder_data_exists)
        throw ANNException("Legacy disk-PQ reorder data is not supported", -1,
                           __FUNCSIG__, __FILE__, __LINE__);

    constexpr size_t file_size_field = 10;
    const uint64_t recorded_file_size = metadata_values[file_size_field];
    if (recorded_file_size != get_file_size(this->_disk_index_file))
        throw ANNException("Combined disk-index recorded and physical file sizes differ", -1,
                           __FUNCSIG__, __FILE__, __LINE__);

    const size_t extension = file_size_field + 1;
    constexpr size_t extension_fields = 9;
    if (nr < extension + extension_fields)
        throw ANNException("Obsolete combined graph record format; rebuild the disk index", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    if (metadata_values[extension] != DISK_VECTOR_LAYOUT_EXTENSION_MAGIC ||
        metadata_values[extension + 1] != DISK_VECTOR_LAYOUT_EXTENSION_VERSION)
        throw ANNException("Unsupported combined disk layout version; rebuild the disk index", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    const auto storage = static_cast<disk_vector_storage_kind>(metadata_values[extension + 2]);
    if (storage != disk_vector_storage_kind::raw && storage != disk_vector_storage_kind::faiss_flat_code)
        throw ANNException("Unknown combined disk-vector storage kind", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    const uint64_t original_dim = metadata_values[extension + 3];
    const auto element_type = static_cast<disk_vector_element_type>(metadata_values[extension + 4]);
    const uint64_t element_width = metadata_values[extension + 5];
    const uint64_t payload_bytes = metadata_values[extension + 6];
    const disk_vector_identity_t identity = metadata_values[extension + 7];
    const uint64_t build_id = metadata_values[extension + 8];
    if (original_dim != _data_dim || disk_ndims != _data_dim ||
        element_type != disk_vector_element_type_for<T>() || element_width != sizeof(T) || payload_bytes == 0)
        throw ANNException("Combined disk-vector metadata does not match the search data type or dimension", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    if (storage == disk_vector_storage_kind::faiss_flat_code)
        load_runtime_disk_codec(identity, build_id, payload_bytes);
    else
    {
        if (payload_bytes != _data_dim * sizeof(T))
            throw ANNException("Combined raw-vector payload length is inconsistent", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        _disk_vector_storage = disk_vector_storage_kind::raw;
        _disk_bytes_per_point = payload_bytes;
        _vector_bytes_per_point = payload_bytes;
        diskann::cout << "Disk reranking uses raw vectors (exact distance)" << std::endl;
    }

    if (_max_node_len <= _disk_bytes_per_point ||
        (_max_node_len - _disk_bytes_per_point) % sizeof(uint32_t) != 0)
        throw ANNException("Combined disk layout has inconsistent record geometry", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    _max_degree = (_max_node_len - _disk_bytes_per_point) / sizeof(uint32_t);
    if (_max_degree > defaults::MAX_GRAPH_DEGREE)
    {
        std::stringstream stream;
        stream << "Error loading index. Ensure that max graph degree (R) does not exceed "
               << defaults::MAX_GRAPH_DEGREE << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    if (_num_frozen_points == 1)
    {
        _frozen_location = file_frozen_id;
        diskann::cout << " Detected frozen point in index at location " << _frozen_location
                      << ". Will not output it at search time." << std::endl;
    }

    diskann::cout << "Disk-Index File Meta-data: ";
    diskann::cout << "# nodes per sector: " << _nnodes_per_sector;
    diskann::cout << ", max node len (bytes): " << _max_node_len;
    diskann::cout << ", max node degree: " << _max_degree << std::endl;

    // Block mappings are produced by the independent ASSIGN_POINTS_TO_BLOCKS
    // stage, so they need not be colocated with the disk index.
    const std::string blocks_mapping_prefix = _artifacts.resolve(Artifact::assign_points_to_blocks);
    auto idx2block_path = blocks_mapping_prefix + "_idx2block_map.ibin";
    auto block2idx_path = blocks_mapping_prefix + "_block2idx_map.ibin";
    if (!file_exists(idx2block_path))
    {
        // Compatibility with indexes produced before block assignment became
        // a separate stage.
        idx2block_path = this->_disk_index_file + "_idx2block_map.ibin";
        block2idx_path = this->_disk_index_file + "_block2idx_map.ibin";
    }
    if (file_exists(idx2block_path)){
        size_t map_num_points, map_dim;
        uint32_t* pd;
        diskann::cout<<"Load idx2block and block2idxs mappings."<<std::endl;
        load_bin<uint32_t>(idx2block_path, pd, map_num_points, map_dim);
        _idx2block_map.reset(pd);
        if(map_num_points != this->_num_points)
            throw ANNException("Map num points does not equal to total points",
                               -1, __FUNCSIG__, __FILE__, __LINE__);

        size_t temp_blocks_n, nnodes_per_block;
        uint32_t* bd;
        load_bin<uint32_t>(block2idx_path, bd, temp_blocks_n, nnodes_per_block);
        _block2idx_map.reset(bd);
        if(nnodes_per_block != this->_nnodes_per_sector)
            throw ANNException("Invalid nnodes per block!",
                               -1, __FUNCSIG__, __FILE__, __LINE__);
    }

#ifdef EXEC_ENV_OLS
    delete[] bytes;
#else
    index_metadata.close();
#endif

#ifndef EXEC_ENV_OLS
    // open AlignedFileReader handle to index_file (local path, see above)
    reader->open(disk_index_local);
    this->setup_thread_data(num_threads);
    this->_max_nthreads = num_threads;

#endif

    auto starter_center_path = _artifacts.resolve(Artifact::train_starters) + "_starters.bin";
    if (file_exists(starter_center_path)){
        size_t starter_centrs_num, strtr_dim;
        get_bin_metadata(starter_center_path, this->_starters_num, strtr_dim);
        diskann::cout<< this->_starters_num << " starters points are indexed along with data."<< std::endl;
        _pstarters_graph = InMemGraphStore(_starters_num, _max_degree);
        auto starters_graph_file = _artifacts.resolve(Artifact::assign_starters) + "_starters.bin_graph.bin";
        _pstarters_graph->load(starters_graph_file, _starters_num);
    }


    // Medoids and centroids are produced by the partitioned build pipeline.
    // The MERGE stage leaves both at the partition_merge prefix; the
    // CREATE_DISC_LAYOUT stage then moves both to the create_disc_layout
    // prefix (next to the disk index). Search therefore probes the
    // create_disc_layout prefix directly for file existence — no need to know
    // whether the build was partitioned. If the medoids file is not there
    // (non-partitioned build_graph), fall through to the single-entry-point
    // path using the medoid_id stored in the disk index header.
    std::string medoids_file = _artifacts.resolve(Artifact::create_disc_layout) + "_medoids.bin";
    std::string centroids_file = _artifacts.resolve(Artifact::create_disc_layout) + "_centroids.bin";

    if (file_exists(medoids_file))
    {
        size_t tmp_dim;
        diskann::load_bin<uint32_t>(medoids_file, _medoids, _num_medoids, tmp_dim);

        if (tmp_dim != 1)
        {
            std::stringstream stream;
            stream << "Error loading medoids file. Expected bin format of m times "
                      "1 vector of uint32_t."
                   << std::endl;
            throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
        }
        if (!file_exists(centroids_file))
        {
            diskann::cout << "Centroid data file not found. Using corresponding vectors "
                             "for the medoids "
                          << std::endl;
            use_medoids_data_as_centroids();
        }
        else
        {
            size_t num_centroids, aligned_tmp_dim;
            diskann::load_aligned_bin<float>(centroids_file, _centroid_data, num_centroids, tmp_dim, aligned_tmp_dim);
            if (aligned_tmp_dim != _aligned_dim || num_centroids != _num_medoids)
            {
                std::stringstream stream;
                stream << "Error loading centroids data file. Expected bin format "
                          "of "
                          "m times data_dim vector of float, where m is number of "
                          "medoids "
                          "in medoids file.";
                diskann::cerr << stream.str() << std::endl;
                throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
            }
        }
    }
    else
    {
        // Non-partitioned build (build_graph): use single medoid from the
        // disk index header as the search entry point.
        _num_medoids = 1;
        _medoids = new uint32_t[1];
        _medoids[0] = (uint32_t)(medoid_id_on_file);
        use_medoids_data_as_centroids();
    }

    std::string norm_file = std::string(_disk_index_file) + "_max_base_norm.bin";

#ifdef EXEC_ENV_OLS
    if (files.fileExists(norm_file) && metric == diskann::Metric::INNER_PRODUCT)
    {
        uint64_t dumr, dumc;
        float *norm_val;
        diskann::load_bin<float>(files, norm_val, dumr, dumc);
#else
    if (file_exists(norm_file) && metric == diskann::Metric::INNER_PRODUCT)
    {
        uint64_t dumr, dumc;
        float *norm_val;
        diskann::load_bin<float>(norm_file, norm_val, dumr, dumc);
#endif
        this->_max_base_norm = norm_val[0];
        diskann::cout << "Setting re-scaling factor of base vectors to " << this->_max_base_norm << std::endl;
        delete[] norm_val;
    }
    diskann::cout << "done.." << std::endl;
    return 0;
}

#ifdef USE_BING_INFRA
bool getNextCompletedRequest(std::shared_ptr<AlignedFileReader> &reader, IOContext &ctx, size_t size,
                             int &completedIndex)
{
    if ((*ctx.m_pRequests)[0].m_callback)
    {
        bool waitsRemaining = false;
        long completeCount = ctx.m_completeCount;
        do
        {
            for (int i = 0; i < size; i++)
            {
                auto ithStatus = (*ctx.m_pRequestsStatus)[i];
                if (ithStatus == IOContext::Status::READ_SUCCESS)
                {
                    completedIndex = i;
                    return true;
                }
                else if (ithStatus == IOContext::Status::READ_WAIT)
                {
                    waitsRemaining = true;
                }
            }

            // if we didn't find one in READ_SUCCESS, wait for one to complete.
            if (waitsRemaining)
            {
                WaitOnAddress(&ctx.m_completeCount, &completeCount, sizeof(completeCount), 100);
                // this assumes the knowledge of the reader behavior (implicit
                // contract). need better factoring?
            }
        } while (waitsRemaining);

        completedIndex = -1;
        return false;
    }
    else
    {
        reader->wait(ctx, completedIndex);
        return completedIndex != -1;
    }
}
#endif

template <typename T, typename CT, typename LabelT>
std::unique_ptr<float[]>
PQFlashIndex<T, CT, LabelT>::get_starter_vecs(size_t& num, size_t& dim){
    std::unique_ptr<float[]> vecs;
    if (this->_starters_num == 0) {
        num = 0;
        dim = 0;
        return vecs;
    }

    auto starters_path = _artifacts.resolve(Artifact::train_starters) + "_starters.bin";
    float* temp;
    diskann::load_bin<float>(starters_path, temp, num, dim);
    vecs.reset(temp);
    return vecs;
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search(const T *query1, const uint64_t k_search, const uint64_t l_search,
                                                 uint64_t *indices, float *distances, const uint64_t beam_width,
                                                 const bool use_reorder_data, QueryStats *stats)
{
    cached_beam_search(query1, k_search, l_search, indices, distances, beam_width, std::numeric_limits<uint32_t>::max(),
                       use_reorder_data, stats);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search(const T *query1, const uint64_t k_search, const uint64_t l_search,
                                                 uint64_t *indices, float *distances, const uint64_t beam_width,
                                                 const bool use_filter, const LabelT &filter_label,
                                                 const bool use_reorder_data, QueryStats *stats)
{
    cached_beam_search(query1, k_search, l_search, indices, distances, beam_width, use_filter, filter_label,
                       std::numeric_limits<uint32_t>::max(), use_reorder_data, stats);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search(const T *query1, const uint64_t k_search, const uint64_t l_search,
                                                 uint64_t *indices, float *distances, const uint64_t beam_width,
                                                 const uint32_t io_limit, const bool use_reorder_data,
                                                 QueryStats *stats)
{
    LabelT dummy_filter = 0;
    cached_beam_search(query1, k_search, l_search, indices, distances, beam_width, false, dummy_filter, io_limit,
                       use_reorder_data, stats);
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search(const T *query1, const uint64_t k_search, const uint64_t l_search,
                                                     uint64_t *indices, float *distances, const uint64_t beam_width,
                                                     const bool use_filter, const LabelT &filter_label,
                                                     const uint32_t io_limit, const bool use_reorder_data,
                                                     QueryStats *stats,
                                                     const search_extra_args& extra_args)
{
    if (_faiss_storage){
        faiss_cached_beam_search(query1, k_search, l_search, indices, distances, beam_width, stats, extra_args);
        return;
    }
    Timer query_timer;

    ScratchStoreManager<SSDThreadData<T, CT>> manager(this->_thread_data);
    SSDThreadData<T, CT>* data = manager.scratch_space();
    SSDQueryScratch<T>* query_scratch = &(data->scratch);
    PQScratch<T>* pq_query_scratch = query_scratch->pq_scratch();

    // reset query scratch
    query_scratch->reset();

    // copy query to thread specific aligned and allocated memory (for distance
    // calculations we need aligned data)
    float query_norm = 0;
    T *aligned_query_T = query_scratch->aligned_query_T();
    float *query_rotated = pq_query_scratch->rotated_query;

    // normalization step. for cosine, we simply normalize the query
    // for mips, we normalize the first d-1 dims, and add a 0 for last dim, since an extra coordinate was used to
    // convert MIPS to L2 search
    if (metric == diskann::Metric::INNER_PRODUCT || metric == diskann::Metric::COSINE)
    {
        uint64_t inherent_dim = (metric == diskann::Metric::COSINE) ? this->_data_dim : (uint64_t)(this->_data_dim - 1);
        for (size_t i = 0; i < inherent_dim; i++)
        {
            aligned_query_T[i] = query1[i];
            query_norm += query1[i] * query1[i];
        }
        if (metric == diskann::Metric::INNER_PRODUCT)
            aligned_query_T[this->_data_dim - 1] = 0;

        query_norm = std::sqrt(query_norm);

        for (size_t i = 0; i < inherent_dim; i++)
        {
            aligned_query_T[i] = (T)(aligned_query_T[i] / query_norm);
        }
        pq_query_scratch->initialize(this->_data_dim, aligned_query_T);
    }
    else
    {
        for (size_t i = 0; i < this->_data_dim; i++)
        {
            aligned_query_T[i] = query1[i];
        }
        pq_query_scratch->initialize(this->_data_dim, aligned_query_T);
    }


    // query <-> PQ chunk centers distances
    Timer cpu_timer;
    _pq_table.preprocess_query(query_rotated); // center the query and rotate if
                                               // we have a rotation matrix
    float *pq_dists = pq_query_scratch->aligned_pqtable_dist_scratch;
    _pq_table.populate_chunk_distances(query_rotated, pq_dists);
    if (stats)
        stats->cpu_us += (float)cpu_timer.elapsed();

    // query <-> neighbor list
    uint8_t *pq_coord_scratch = pq_query_scratch->aligned_pq_coord_scratch;

    // lambda to batch compute query<-> node distances in PQ space
    auto compute_dists = [this, pq_coord_scratch, pq_dists](const uint32_t *ids, const uint64_t n_ids,
                                                            float *dists_out) {
        diskann::aggregate_coords(ids, n_ids, this->data, this->_n_chunks, pq_coord_scratch);
        diskann::pq_dist_lookup(pq_coord_scratch, n_ids, this->_n_chunks, pq_dists, dists_out);
    };
    if (stats)
        stats->query_prepare_us += (float)query_timer.elapsed();
    cached_beam_search_impl(query1, data, compute_dists, query_norm,
                            k_search, l_search, indices, distances,
                            beam_width,
                            use_filter, filter_label,
                            io_limit, use_reorder_data, stats, extra_args);
    if (stats != nullptr){
        stats->total_us += (float)query_timer.elapsed();
    }
}

//overload for searching on externally compressed vectors
template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search(const T *query1, const CT *compressed_query1, const uint64_t k_search, const uint64_t l_search,
                                                     uint64_t *indices, float *distances, const uint64_t beam_width, QueryStats *stats)
{

    Timer query_timer;

    ScratchStoreManager<SSDThreadData<T, CT>> manager(this->_thread_data);
    auto data = manager.scratch_space();
    auto query_scratch = &(data->scratch);
    auto compressed_query_scratch = &(data->compressed_data_scratch);
    //pq_query_scratch holds alse query_float that seems to be needed
    auto pq_query_scratch = query_scratch->pq_scratch();

    // reset query scratch
    query_scratch->reset();
    compressed_query_scratch->reset();

    // copy query to thread specific aligned and allocated memory (for distance
    // calculations we need aligned data)
    float query_norm = 0;
    float compressed_query_norm = 0;
    T *aligned_query_T = query_scratch->aligned_query_T();
    CT *aligned_compressed_query_T = compressed_query_scratch->aligned_query_T();
    float *query_float = pq_query_scratch->aligned_query_float;

    // normalization step. for cosine, we simply normalize the query
    // for mips, we normalize the first d-1 dims, and add a 0 for last dim, since an extra coordinate was used to
    // convert MIPS to L2 search
    if (metric == diskann::Metric::INNER_PRODUCT || metric == diskann::Metric::COSINE)
    {
        //TODO not sure about normalization of compressed vectors
        //anyway we will use l2 for now
        uint64_t inherent_dim = (metric == diskann::Metric::COSINE) ? this->_data_dim : (uint64_t)(this->_data_dim - 1);
        for (size_t i = 0; i < inherent_dim; i++)
        {
            aligned_query_T[i] = query1[i];
            query_norm += query1[i] * query1[i];
        }
        uint64_t compressed_inherent_dim = (metric == diskann::Metric::COSINE) ?
                                           this->_compressed_vec_dim :
                                           (uint64_t)(this->_compressed_vec_dim - 1);
        for (size_t i = 0; i < compressed_inherent_dim; i++)
        {
            aligned_compressed_query_T[i] = compressed_query1[i];
            compressed_query_norm += compressed_query1[i] * compressed_query1[i];
        }

        if (metric == diskann::Metric::INNER_PRODUCT){
            aligned_query_T[this->_data_dim - 1] = 0;
            aligned_compressed_query_T[this->_compressed_vec_dim - 1] = 0;
        }

        query_norm = std::sqrt(query_norm);
        compressed_query_norm = std::sqrt(compressed_query_norm);

        for (size_t i = 0; i < inherent_dim; i++)
        {
            aligned_query_T[i] = (T)(aligned_query_T[i] / query_norm);
        }
        pq_query_scratch->initialize(this->_data_dim, aligned_query_T);
        //initialize query_float


        for (size_t i = 0; i < compressed_inherent_dim; i++)
        {
            aligned_compressed_query_T[i] = (T)(aligned_compressed_query_T[i] / compressed_query_norm);
        }
    }
    else
    {
        for (size_t i = 0; i < this->_data_dim; i++)
            aligned_query_T[i] = query1[i];
        for (size_t i = 0; i < this->_compressed_vec_dim; i++)
            aligned_compressed_query_T[i] = compressed_query1[i];
        //initialize query_float
        pq_query_scratch->initialize(this->_data_dim, aligned_query_T);
    }

    // lambda to batch compute query<-> node distances
    auto compute_dists = [this, compressed_query_scratch](const uint32_t *ids, const uint64_t n_ids,
                                                          float *dists_out) {
        _compressed_data->get_distance(compressed_query_scratch->aligned_query_T(),
                                       ids, n_ids, dists_out, compressed_query_scratch);
    };
    LabelT dummy_filter = 0;
    auto io_limit = std::numeric_limits<uint32_t>::max();
    if (stats)
        stats->query_prepare_us += (float)query_timer.elapsed();
    cached_beam_search_impl(query1, data, compute_dists, query_norm,
                            k_search, l_search, indices, distances,
                            beam_width,
                            false, dummy_filter, io_limit, false, stats, search_extra_args());

    if (stats != nullptr){
        stats->total_us += (float)query_timer.elapsed();
    }
}

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::unpack_faiss_codes(){
    // The packed codes are released after a successful unpack, so subsequent
    // calls have nothing to do.
    if (_faiss_norms){
        return;
    }

    size_t M, nbits;
    if (faiss::IndexAdditiveQuantizer const* iaq = dynamic_cast<faiss::IndexAdditiveQuantizer*>(_faiss_storage.get())){
        faiss::AdditiveQuantizer* aq = iaq->aq;
        M = aq->M;
        nbits = aq->nbits[0];
        for (int m = 0; m < M; m++) {
            if (aq->nbits[m] != nbits){
                throw ANNException("Only the same bits for each stage supported in unpack faiss codes", -1);
            }
        }
        if (nbits > 16){
            throw ANNException("Unsupported bits per code in unpack faiss codes", -1);
        }
        if (aq->norm_bits != 8){
            throw ANNException("Unsupported norm bits in unpack faiss codes", -1);
        }
    }else{
        throw ANNException("Unsupported faiss storage type in unpack_faiss_codes", -1);
    }

    assert(_faiss_storage);
    const size_t n = static_cast<size_t>(_faiss_storage->ntotal);
    const size_t cs = _faiss_storage->code_size;
    const uint8_t* codes = _faiss_storage->codes.data();

    if (M != 0 && n > std::numeric_limits<size_t>::max() / M){
        throw ANNException("Too many faiss codes to unpack", -1);
    }
    const size_t code_count = n * M;
    _faiss_norms = std::make_unique_for_overwrite<uint8_t[]>(n);

    // Keep the common <= 8-bit case at one byte per stage. At 1B vectors this
    // saves M GB compared with storing every stage in a uint16_t.
    if (nbits <= 8){
        _faiss_codes16.reset();
        _faiss_codes8 = std::make_unique_for_overwrite<uint8_t[]>(code_count);
        uint8_t* unpacked_codes = _faiss_codes8.get();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i){
            faiss::BitstringReader bs(codes + i * cs, cs);
            const size_t offset = i * M;
            for (size_t m = 0; m < M; ++m){
                unpacked_codes[offset + m] = static_cast<uint8_t>(bs.read(nbits));
            }
            _faiss_norms[i] = static_cast<uint8_t>(bs.read(8));
        }
    }else{
        _faiss_codes8.reset();
        _faiss_codes16 = std::make_unique_for_overwrite<uint16_t[]>(code_count);
        uint16_t* unpacked_codes = _faiss_codes16.get();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i){
            faiss::BitstringReader bs(codes + i * cs, cs);
            const size_t offset = i * M;
            for (size_t m = 0; m < M; ++m){
                unpacked_codes[offset + m] = static_cast<uint16_t>(bs.read(nbits));
            }
            _faiss_norms[i] = static_cast<uint8_t>(bs.read(8));
        }
    }

    // Batched search still needs the additive quantizer and its codebooks to
    // compute LUTs, but all per-vector data now lives in the unpacked buffers.
    // Replacing the MaybeOwnedVector (rather than clear()) guarantees that an
    // owned allocation is returned to the allocator and also releases a view's
    // owner if Faiss adds mmap support for flat codes in the future.
    _faiss_storage->codes = faiss::MaybeOwnedVector<uint8_t>();
}


float dist_from_LUT_unpack_codes(faiss::AdditiveQuantizer* aq, const uint8_t* code, const float* code_lut){
    faiss::BitstringReader bs(code, aq->code_size);
    //calc IP
    float accu = 0;
    for (int m = 0; m < aq->M; m++) {
        size_t nbit = aq->nbits[m];
        int idx = bs.read(nbit);
        accu += code_lut[idx];
        code_lut += (uint64_t)1 << nbit;
    }
    float norm;
    if(aq->search_type == faiss::AdditiveQuantizer::Search_type_t::ST_norm_qint8){
        //reconstruct norm of the encoded vector
        uint32_t norm_i = bs.read(8);
        norm = (norm_i + 0.5) / 256 * (aq->norm_max - aq->norm_min) + aq->norm_min;
    }else if (aq->search_type == faiss::AdditiveQuantizer::Search_type_t::ST_norm_float){
        uint64_t n = bs.read(32);
        norm = *((float*)&n);
    }
    return norm - 2 * accu;
}

inline float rq_decode_norm(const faiss::AdditiveQuantizer* aq, uint8_t norm_i){
    return (static_cast<uint32_t>(norm_i) + 0.5f) / 256.0f * (aq->norm_max - aq->norm_min) + aq->norm_min;
}

template <typename CodeT>
float dist_from_LUT_impl(faiss::AdditiveQuantizer* aq, const CodeT* code, uint8_t norm_i,
                         const float* code_lut){
    // Calculate the query/code inner product from the per-stage LUT. Codes are
    // unpacked by unpack_faiss_codes(), which makes these independent gathers
    // vectorizable despite their non-contiguous LUT addresses.
    const uint32_t lut_stride = uint32_t{1} << aq->nbits[0];
    const float accu = rq_lut_distance_dispatch(code, code_lut, static_cast<uint32_t>(aq->M), lut_stride);
    return rq_decode_norm(aq, norm_i) - 2.0f * accu;
}

float dist_from_LUT(faiss::AdditiveQuantizer* aq, const uint8_t* code, uint8_t norm_i,
                    const float* code_lut){
    return dist_from_LUT_impl(aq, code, norm_i, code_lut);
}

float dist_from_LUT(faiss::AdditiveQuantizer* aq, const uint16_t* code, uint8_t norm_i,
                    const float* code_lut){
    return dist_from_LUT_impl(aq, code, norm_i, code_lut);
}

template <typename CodeT>
void dist_from_LUT_4(faiss::AdditiveQuantizer* aq, const CodeT* code0, const CodeT* code1,
                     const CodeT* code2, const CodeT* code3, const uint8_t* norms, const float* code_lut,
                     float* distances){
    const uint32_t lut_stride = uint32_t{1} << aq->nbits[0];
    rq_lut_distances_4_dispatch(code0, code1, code2, code3, code_lut, static_cast<uint32_t>(aq->M),
                                lut_stride, distances);
    for (uint32_t j = 0; j < 4; ++j){
        distances[j] = rq_decode_norm(aq, norms[j]) - 2.0f * distances[j];
    }
}


template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::faiss_cached_beam_search(const T *query1,
                                                           const uint64_t k_search,
                                                           const uint64_t l_search,
                                                           uint64_t *indices,
                                                           float *distances, const uint64_t beam_width,
                                                           QueryStats *stats,
                                                           const search_extra_args& extra_args)
{
    Timer query_timer;

    ScratchStoreManager<SSDThreadData<T, CT>> manager(this->_thread_data);
    SSDThreadData<T, CT>* data = manager.scratch_space();
    SSDQueryScratch<T>* query_scratch = &(data->scratch);
    PQScratch<T>* pq_query_scratch = query_scratch->pq_scratch();

    // reset query scratch
    query_scratch->reset();

    T *aligned_query_T = query_scratch->aligned_query_T();
    //use buffer for from pq_query_scratch since it has float type
    float *prepared_query = pq_query_scratch->aligned_query_float;


    //TODO check that metrics are the same
    //_faiss_index->metric_type

    float query_norm = 0.0f;
    for (size_t i = 0; i < this->_data_dim; i++)
    {
        aligned_query_T[i] = query1[i];
        prepared_query[i] = static_cast<float>(query1[i]);
        if (metric == diskann::Metric::COSINE)
            query_norm += prepared_query[i] * prepared_query[i];
    }
    if (metric == diskann::Metric::COSINE)
    {
        query_norm = std::sqrt(query_norm);
        if (query_norm != 0.0f)
            for (size_t i = 0; i < this->_data_dim; ++i)
            {
                prepared_query[i] /= query_norm;
                aligned_query_T[i] = static_cast<T>(prepared_query[i]);
            }
    }

    _faiss_storage->verbose = true;

    faiss::FlatCodesDistanceComputer* dist_comp = data->faiss_dist_comp.get();
    Timer cpu_timer;

    std::function<void(const uint32_t*, const uint64_t, float *)> dist_func;
    float rq_query_norm = 0.0f;

    if (extra_args.LUT.empty()){
        dist_comp->set_query(prepared_query);
        dist_func = [this, dist_comp](const uint32_t *ids, const uint64_t n_ids, float *dists_out) {
            for (int i = 0; i < n_ids; ++i){
                const uint8_t* code = dist_comp->codes + ids[i] * dist_comp->code_size;
                *(dists_out + i) = dist_comp->distance_to_code(code);
            }

        };
    }else if (faiss::IndexAdditiveQuantizer const* iaq = dynamic_cast<faiss::IndexAdditiveQuantizer*>(_faiss_storage.get())){

        const float norm_q = faiss::fvec_norm_L2sqr(prepared_query, _aligned_dim);
        rq_query_norm = norm_q;
        const float* LUT = extra_args.LUT.data();

        if (!_faiss_norms){
            //codes are not unpacked
            dist_func = [this, iaq, norm_q, LUT](const uint32_t *ids, const uint64_t n_ids, float *dists_out) {
                faiss::AdditiveQuantizer* aq = iaq->aq;
                for (int i = 0; i < n_ids; ++i){
                    const uint8_t* code = iaq->codes.data() + ids[i] * iaq->code_size;
                    float partial_dist = dist_from_LUT_unpack_codes(aq, code, LUT);
                    *(dists_out + i) =  norm_q + partial_dist;
                }
            };
        } else if (_faiss_codes8){
            dist_func = [this, iaq, norm_q, LUT](const uint32_t *ids, const uint64_t n_ids, float *dists_out) {
                faiss::AdditiveQuantizer* aq = iaq->aq;
                uint64_t i = 0;
                for (; i + 4 <= n_ids; i += 4){
                    const uint8_t* code0 = _faiss_codes8.get() + static_cast<size_t>(ids[i]) * aq->M;
                    const uint8_t* code1 = _faiss_codes8.get() + static_cast<size_t>(ids[i + 1]) * aq->M;
                    const uint8_t* code2 = _faiss_codes8.get() + static_cast<size_t>(ids[i + 2]) * aq->M;
                    const uint8_t* code3 = _faiss_codes8.get() + static_cast<size_t>(ids[i + 3]) * aq->M;
                    const uint8_t norms[4] = {_faiss_norms[ids[i]], _faiss_norms[ids[i + 1]],
                                              _faiss_norms[ids[i + 2]], _faiss_norms[ids[i + 3]]};
                    dist_from_LUT_4(aq, code0, code1, code2, code3, norms, LUT, dists_out + i);
                    for (uint32_t j = 0; j < 4; ++j) dists_out[i + j] += norm_q;
                }
                for (; i < n_ids; ++i){
                    const uint8_t* code = _faiss_codes8.get() + static_cast<size_t>(ids[i]) * aq->M;
                    dists_out[i] = norm_q + dist_from_LUT(aq, code, _faiss_norms[ids[i]], LUT);
                }
            };
        } else {
            dist_func = [this, iaq, norm_q, LUT](const uint32_t *ids, const uint64_t n_ids, float *dists_out) {
                faiss::AdditiveQuantizer* aq = iaq->aq;
                uint64_t i = 0;
                for (; i + 4 <= n_ids; i += 4){
                    const uint16_t* code0 = _faiss_codes16.get() + static_cast<size_t>(ids[i]) * aq->M;
                    const uint16_t* code1 = _faiss_codes16.get() + static_cast<size_t>(ids[i + 1]) * aq->M;
                    const uint16_t* code2 = _faiss_codes16.get() + static_cast<size_t>(ids[i + 2]) * aq->M;
                    const uint16_t* code3 = _faiss_codes16.get() + static_cast<size_t>(ids[i + 3]) * aq->M;
                    const uint8_t norms[4] = {_faiss_norms[ids[i]], _faiss_norms[ids[i + 1]],
                                              _faiss_norms[ids[i + 2]], _faiss_norms[ids[i + 3]]};
                    dist_from_LUT_4(aq, code0, code1, code2, code3, norms, LUT, dists_out + i);
                    for (uint32_t j = 0; j < 4; ++j) dists_out[i + j] += norm_q;
                }
                for (; i < n_ids; ++i){
                    const uint16_t* code = _faiss_codes16.get() + static_cast<size_t>(ids[i]) * aq->M;
                    dists_out[i] = norm_q + dist_from_LUT(aq, code, _faiss_norms[ids[i]], LUT);
                }
            };
        }
    }else{
        throw ANNException("Unsupported faiss storage type when LUT was provided", -1);
    }

    if (stats)
        stats->cpu_us += (float)cpu_timer.elapsed();


    if (dynamic_cast<faiss::IndexQINCo*>(_faiss_storage.get())){
        //this computer has special implementation of distances_batch_4,
        //use it to speed up qinco decompression
        dist_func = [this, dist_comp](const uint32_t *ids, const uint64_t n_ids,
                                      float *dists_out)
            {

                auto batches_cnt = n_ids / 4;
                for (int b = 0; b < batches_cnt; ++b){
                    int i = b * 4;
                    dist_comp->distances_batch_4(ids[i], ids[i+1], ids[i+2], ids[i+3],
                                                 dists_out[i], dists_out[i+1], dists_out[i+2],
                                                 dists_out[i+3]);
                }
                int leftover = n_ids % 4;
                for (int l = 0; l < leftover; ++l){
                    int i = 4 * batches_cnt + l;
                    const uint8_t* code = dist_comp->codes + ids[i] * dist_comp->code_size;
                    *(dists_out + i) = dist_comp->distance_to_code(code);
                }
            };
    }

    LabelT dummy_filter = 0;
    auto io_limit = std::numeric_limits<uint32_t>::max();
    if (stats)
        stats->query_prepare_us += (float)query_timer.elapsed();
    search_extra_args implementation_args = extra_args;
    implementation_args.rq_query_norm = rq_query_norm;
    cached_beam_search_impl(query1, data, dist_func, query_norm,
                            k_search, l_search, indices, distances,
                            beam_width,
                            false, dummy_filter,
                            io_limit, false, stats, implementation_args);
    if (stats != nullptr){
        stats->total_us += (float)query_timer.elapsed();
    }
}


template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::init_search_starters(SSDQueryScratch<T>* query_scratch,
                                                       const std::function<void(const uint32_t*,
                                                                                const uint64_t,
                                                                                float *)>& compute_dists,
                                                       QueryStats *stats,
                                                       const bool use_filter,
                                                       const LabelT &filter_label,
                                                       const search_extra_args& extra_args)
{
    auto pq_query_scratch = query_scratch->pq_scratch();
    const float *query_float = pq_query_scratch->aligned_query_float;
    const T *aligned_query = query_scratch->aligned_query_T();
    float *dist_scratch = pq_query_scratch->aligned_dist_scratch;
    NeighborPriorityQueue &retset = query_scratch->retset;
    auto &visited = query_scratch->visited;



    Timer cpu_timer;

    if (!extra_args.centr_idxs.empty()){
        auto max_sz = _pstarters_graph->get_max_range_of_graph();
        if (extra_args.starters_max_degree) {
            max_sz = std::min(max_sz, extra_args.starters_max_degree);
        }
        std::unordered_set<location_t> unique_starters(max_sz * extra_args.centr_idxs.size());

        std::vector <float> starters_dist_scratch(max_sz);
        for (auto centr_id : extra_args.centr_idxs){
            auto nnbs = _pstarters_graph->get_neighbours(centr_id);

            auto sz = std::min(max_sz, nnbs.size());
            if (stats) {
                stats->n_total_starters += sz;
            }
            cpu_timer.reset();
            if(extra_args.SL){
                assert(_base_file);
                for (auto starter_id : nnbs ){
                    if (unique_starters.insert(starter_id).second) {
                        const T* buf = _base_file->buf_as<T>();
                        const T* full_vec = buf + starter_id * _data_dim;
                        memcpy(query_scratch->coord_scratch, full_vec, sizeof(T) * _data_dim);

                        float dist = _dist_cmp->compare(aligned_query, query_scratch->coord_scratch, (uint32_t)_aligned_dim);
                        query_scratch->full_starters_queue.insert(Neighbor(starter_id, dist));
                    }

                }

            }else{
                compute_dists(nnbs.data(), sz, starters_dist_scratch.data());
                for (auto [idx, dist] : std::views::zip(nnbs, std::span(starters_dist_scratch.data(), sz))){
                    if (visited.insert(idx).second) {
                        retset.insert(Neighbor(idx, dist));
                        unique_starters.insert(idx);
                    }

                }
            }
            if (stats != nullptr)
            {
                stats->n_cmps += (uint32_t)nnbs.size();
                stats->cpu_us += (float)cpu_timer.elapsed();
            }
        }

        if (stats){
            stats->n_unique_starters += unique_starters.size();
        }
        if(extra_args.SL){
            for (size_t ni = 0; ni < query_scratch->full_starters_queue.size(); ++ni)
                visited.insert(query_scratch->full_starters_queue[ni].id);
        }

    } else{
        uint32_t best_medoid = 0;
        float best_dist = (std::numeric_limits<float>::max)();
        if (!use_filter)
        {
            for (uint64_t cur_m = 0; cur_m < _num_medoids; cur_m++)
            {
                float cur_expanded_dist =
                    _dist_cmp_float->compare(query_float, _centroid_data + _aligned_dim * cur_m, (uint32_t)_aligned_dim);
                if (cur_expanded_dist < best_dist)
                {
                    best_medoid = _medoids[cur_m];
                    best_dist = cur_expanded_dist;
                }
            }
        }
        else
        {
            if (_filter_to_medoid_ids.find(filter_label) != _filter_to_medoid_ids.end())
            {
                const auto &medoid_ids = _filter_to_medoid_ids[filter_label];
                for (uint64_t cur_m = 0; cur_m < medoid_ids.size(); cur_m++)
                {
                    // for filtered index, we dont store global centroid data as for unfiltered index, so we use PQ distance
                    // as approximation to decide closest medoid matching the query filter.
                    compute_dists(&medoid_ids[cur_m], 1, dist_scratch);
                    float cur_expanded_dist = dist_scratch[0];
                    if (cur_expanded_dist < best_dist)
                    {
                        best_medoid = medoid_ids[cur_m];
                        best_dist = cur_expanded_dist;
                    }
                }
            }
            else
            {
                throw ANNException("Cannot find medoid for specified filter.", -1, __FUNCSIG__, __FILE__, __LINE__);
            }
        }

        compute_dists(&best_medoid, 1, dist_scratch);
        retset.insert(Neighbor(best_medoid, dist_scratch[0]));
        visited.insert(best_medoid);
    }
}


template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search_separate_impl(
    const T *, SSDThreadData<T, CT> *req_data,
    const std::function<void(const uint32_t *, const uint64_t, float *)> &compute_dists,
    float query_norm, uint64_t k_search, uint64_t l_search, uint64_t *indices, float *distances,
    uint64_t beam_width, uint32_t io_limit, QueryStats *stats, const search_extra_args &extra_args)
{
    if (extra_args.async_vector_candidate_policy != "expanded_only" &&
        extra_args.async_vector_candidate_policy != "graph_block_all")
        throw ANNException("async_vector_candidate_policy must be expanded_only or graph_block_all", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    if (extra_args.async_io_queue_depth < 2)
        throw ANNException("async I/O queue depth must be at least 2", -1, __FUNCSIG__, __FILE__, __LINE__);

    SSDQueryScratch<T> *scratch = &req_data->scratch;
    const size_t vector_read_blocks = _separate_metadata.vectors_per_block
                                          ? 1
                                          : std::max<uint64_t>(1, _separate_metadata.blocks_per_vector);
    scratch->reserve_vector_io_buffers(extra_args.async_io_queue_depth,
                                       vector_read_blocks * _vector_block_size, _vector_block_size);

    WorkerIoContext::Options io_options;
    io_options.queue_depth = extra_args.async_io_queue_depth;
    io_options.use_page_cache = extra_args.async_use_page_cache;
    io_options.graph_read_alignment = _graph_block_size;
    io_options.vector_read_alignment = _vector_block_size;
    req_data->async_io.initialize(_graph_local_path, _vector_local_path, io_options);
    WorkerIoContext &io = req_data->async_io;

    struct VectorBlock
    {
        WorkerIoContext::Request request;
        void *buffer = nullptr;
        std::vector<std::pair<uint32_t, uint64_t>> candidates;
    };
    struct PendingGraphBlock
    {
        uint64_t sector = 0;
        WorkerIoContext::Request request;
        typename SSDQueryScratch<T>::GraphIoBuffer buffer;
        std::vector<uint32_t> requested_ids;
        bool active = false;
    };
    const size_t graph_pipeline_target = std::max<uint64_t>(1, beam_width);
    const size_t graph_buffer_count = std::min<size_t>(graph_pipeline_target, io_limit);
    auto pending_graph_slots = std::make_unique<PendingGraphBlock[]>(graph_pipeline_target);
    std::vector<PendingGraphBlock *> pending_graph;
    pending_graph.reserve(graph_pipeline_target);
    for (size_t i = 0; i < graph_pipeline_target; ++i)
        pending_graph_slots[i].requested_ids.reserve(l_search);

    std::unordered_set<uint32_t> candidate_ids;
    std::unordered_map<uint64_t, VectorBlock> vector_blocks;
    // Declared after request containers so it drains I/O before their elements
    // are destroyed if traversal exits through an exception.
    auto io_query = io.begin_query();
    const float *query_float = scratch->pq_scratch()->aligned_query_float;
    auto disk_distance = _disk_vector_codec ? _disk_vector_codec->make_distance_computer() : nullptr;
    if (disk_distance) disk_distance->set_query(query_float);
    std::vector<Neighbor> reranked;
    reranked.reserve(l_search);
    std::unordered_set<uint32_t> reranked_ids;
    reranked_ids.reserve(l_search);

    auto calculate_reranked = [&](uint32_t id, const std::byte *payload)
    {
        if (!reranked_ids.insert(id).second)
            return;
        reranked.emplace_back(id, distance_to_disk_payload(
            reinterpret_cast<const uint8_t *>(payload), scratch->aligned_query_T(), disk_distance.get()));
    };

    auto process_ready_vector_blocks = [&]
    {
        for (auto block = vector_blocks.begin(); block != vector_blocks.end();)
        {
            VectorBlock &state = block->second;
            if (!state.request.ready())
            {
                ++block;
                continue;
            }

            const std::byte *bytes = state.request.data();
            Timer distance_timer;
            if (extra_args.use_all_cached_orig_vecs && _separate_metadata.vectors_per_block)
            {
                const uint64_t first_position = block->first * _separate_metadata.vectors_per_block;
                const uint64_t count = std::min<uint64_t>(_separate_metadata.vectors_per_block,
                                                           _num_points - first_position);
                for (uint64_t slot = 0; slot < count; ++slot)
                {
                    const uint64_t position = first_position + slot;
                    const uint32_t id = _vector_id_by_position ? _vector_id_by_position[position] :
                                        (_id_by_position ? _id_by_position[position]
                                                         : static_cast<uint32_t>(position));
                    candidate_ids.insert(id);
                    calculate_reranked(id, bytes + slot * _vector_bytes_per_point);
                }
            }
            else
            {
                for (const auto &[id, within] : state.candidates)
                    calculate_reranked(id, bytes + within);
            }

            if (stats)
            {
                stats->full_vector_distance_us += static_cast<float>(distance_timer.elapsed());
                const float service_us = static_cast<float>(state.request.service_us());
                stats->vector_service_us += service_us;
                if (stats->read_call_metrics)
                    stats->read_call_metrics->async_vector_service_us.push_back(service_us);
                stats->vector_candidates = static_cast<unsigned>(candidate_ids.size());
            }
            scratch->release_vector_io_buffer(state.buffer);
            block = vector_blocks.erase(block);
        }
    };

    auto submit_candidate = [&](uint32_t id)
    {
        if (!candidate_ids.insert(id).second)
        {
            if (stats) ++stats->vector_blocks_coalesced;
            return;
        }
        const uint64_t position = _vector_position_by_id ? _vector_position_by_id[id] :
                                  (_position_by_id ? _position_by_id[id] : id);
        uint64_t block = 0, within = 0, read_blocks = 1;
        if (_separate_metadata.vectors_per_block)
        {
            block = position / _separate_metadata.vectors_per_block;
            within = (position % _separate_metadata.vectors_per_block) * _vector_bytes_per_point;
        }
        else
        {
            block = position * _separate_metadata.blocks_per_vector;
            read_blocks = _separate_metadata.blocks_per_vector;
        }
        auto found = vector_blocks.find(block);
        if (found == vector_blocks.end())
        {
            found = vector_blocks.try_emplace(block).first;
            const size_t read_size = read_blocks * _vector_block_size;
            found->second.buffer = scratch->acquire_vector_io_buffer(read_size, _vector_block_size);
            io.submit(found->second.request, WorkerIoContext::FileClass::vector,
                      (1 + block) * _vector_block_size, read_size, found->second.buffer);
            if (stats)
            {
                ++stats->vector_ios;
                ++stats->n_ios;
                stats->read_size += read_blocks * _vector_block_size;
            }
        }
        else if (stats) ++stats->vector_blocks_coalesced;
        found->second.candidates.emplace_back(id, within);
        if (stats) stats->vector_candidates = static_cast<unsigned>(candidate_ids.size());
    };

    cache_t<T> &cache = req_data->cache;
    cache.resize(extra_args.local_cache_max_size, false);
    NeighborPriorityQueue &retset = scratch->retset;
    retset.reserve(l_search);
    auto &visited = scratch->visited;
    float *dist_scratch = scratch->pq_scratch()->aligned_dist_scratch;
    init_search_starters(scratch, compute_dists, stats, false, LabelT{}, extra_args);

    uint32_t graph_ios = 0;
    // A completion batch retains its buffers while all replacement reads are
    // submitted, so reserve both the completed and in-flight sets.
    scratch->reserve_graph_io_buffers(graph_buffer_count * 2, _graph_block_size, _graph_block_size);

    auto process_neighborhood = [&](uint32_t id, const uint32_t *neighbors, uint32_t count)
    {
        submit_candidate(id);
        Timer cpu_timer;
        compute_dists(neighbors, count, dist_scratch);
        if (stats) { stats->n_cmps += count; stats->distance_compute_us += cpu_timer.elapsed(); }
        for (uint32_t i = 0; i < count; ++i)
            if (visited.insert(neighbors[i]).second && _dummy_pts.find(neighbors[i]) == _dummy_pts.end())
                retset.insert(Neighbor(neighbors[i], dist_scratch[i]));
        if (stats) stats->cpu_us += cpu_timer.elapsed();
    };

    struct DeferredCachedGraph
    {
        uint32_t id = 0;
        const uint32_t *neighbors = nullptr;
        uint32_t count = 0;
    };
    std::vector<DeferredCachedGraph> deferred_cached_graph;
    deferred_cached_graph.reserve(l_search);

    struct CompletedGraphBlock
    {
        uint64_t sector = 0;
        float service_us = 0;
        typename SSDQueryScratch<T>::GraphIoBuffer buffer;
        std::vector<uint32_t> requested_ids;
        bool retained = false;
    };
    auto completed_graph_slots = std::make_unique<CompletedGraphBlock[]>(graph_pipeline_target);
    for (size_t i = 0; i < graph_pipeline_target; ++i)
        completed_graph_slots[i].requested_ids.reserve(l_search);
    size_t completed_count = 0;

    auto completed_record_for = [&](const CompletedGraphBlock &completed, uint32_t id)
    {
        const uint64_t position = _position_by_id ? _position_by_id[id] : id;
        const uint64_t slot = position % _graph_nodes_per_block;
        const char *block_data = reinterpret_cast<const char *>(completed.buffer.data);
        return reinterpret_cast<const uint32_t *>(block_data + slot * _graph_record_bytes);
    };

    // Refill after every completion rather than waiting for a whole frontier.
    // Cached expansions are queued so they do not delay graph submissions.
    auto fill_graph_pipeline = [&]
    {
        while (pending_graph.size() < graph_pipeline_target && retset.has_unexpanded_node() &&
               graph_ios < io_limit)
        {
            const Neighbor node = retset.closest_unexpanded();
            auto local = cache.nhood_cache_.find(node.id);
            if (local != cache.nhood_cache_.end())
            {
                if (stats) ++stats->n_cache_hits;
                deferred_cached_graph.push_back(
                    DeferredCachedGraph{node.id, local->second.second, local->second.first});
                continue;
            }
            auto global = _nhood_cache.find(node.id);
            if (global != _nhood_cache.end())
            {
                if (stats) ++stats->n_cache_hits;
                deferred_cached_graph.push_back(
                    DeferredCachedGraph{node.id, global->second.second, global->second.first});
                continue;
            }

            const uint64_t sector = get_node_sector(node.id);
            auto pending_block = std::find_if(
                pending_graph.begin(), pending_graph.end(),
                [sector](const PendingGraphBlock *block) { return block->sector == sector; });
            if (pending_block != pending_graph.end())
            {
                (*pending_block)->requested_ids.push_back(node.id);
                continue;
            }

            auto retained = std::find_if(completed_graph_slots.get(),
                                         completed_graph_slots.get() + completed_count,
                                         [sector](const CompletedGraphBlock &block) {
                                             return block.retained && block.sector == sector;
                                         });
            if (retained != completed_graph_slots.get() + completed_count)
            {
                const uint32_t *record = completed_record_for(*retained, node.id);
                const uint32_t count = node_nhood_size(record);
                if (stats) ++stats->n_cache_hits;
                deferred_cached_graph.push_back(DeferredCachedGraph{node.id, record, count});
                continue;
            }

            PendingGraphBlock *block = nullptr;
            for (size_t i = 0; i < graph_pipeline_target; ++i)
            {
                if (!pending_graph_slots[i].active)
                {
                    block = &pending_graph_slots[i];
                    break;
                }
            }
            if (block == nullptr)
                throw ANNException("Asynchronous graph request slots are exhausted", -1,
                                   __FUNCSIG__, __FILE__, __LINE__);

            block->sector = sector;
            block->requested_ids.clear();
            block->requested_ids.push_back(node.id);
            block->buffer = scratch->acquire_graph_io_buffer(_graph_block_size, _graph_block_size);
            io.submit(block->request, WorkerIoContext::FileClass::graph,
                      sector * _graph_block_size, _graph_block_size, block->buffer.data);
            block->active = true;
            pending_graph.push_back(block);
            ++graph_ios;
            if (stats)
            {
                ++stats->graph_ios; ++stats->n_ios;
                stats->read_size += _graph_block_size;
            }
        }
    };

    auto drain_deferred_cached_graph = [&]
    {
        while (!deferred_cached_graph.empty())
        {
            for (const DeferredCachedGraph &entry : deferred_cached_graph)
                process_neighborhood(entry.id, entry.neighbors, entry.count);
            deferred_cached_graph.clear();
            fill_graph_pipeline();
        }
    };

    std::vector<WorkerIoContext::Request *> graph_requests;
    graph_requests.reserve(graph_pipeline_target);
    std::vector<PendingGraphBlock *> ready_graph_blocks;
    ready_graph_blocks.reserve(graph_pipeline_target);

    fill_graph_pipeline();
    drain_deferred_cached_graph();
    while (!pending_graph.empty())
    {
        graph_requests.clear();
        for (PendingGraphBlock *block : pending_graph) graph_requests.push_back(&block->request);

        Timer graph_timer;
        io.wait_any(graph_requests);
        const float graph_elapsed = static_cast<float>(graph_timer.elapsed());

        // pending_graph is maintained in submission order. Process every graph
        // completion reaped by wait_any before doing speculative block work.
        ready_graph_blocks.clear();
        for (PendingGraphBlock *block : pending_graph)
            if (block->request.ready()) ready_graph_blocks.push_back(block);
        if (stats) stats->graph_io_us += graph_elapsed;

        completed_count = 0;
        for (PendingGraphBlock *block : ready_graph_blocks)
        {
            CompletedGraphBlock &completed = completed_graph_slots[completed_count++];
            completed.sector = block->sector;
            completed.service_us = static_cast<float>(block->request.service_us());
            completed.buffer = block->buffer;
            completed.retained = true;
            completed.requested_ids.clear();
            completed.requested_ids.swap(block->requested_ids);

            // Validate completion before parsing the caller-owned scratch buffer.
            (void) block->request.data();
            const char *block_data = reinterpret_cast<const char *>(completed.buffer.data);
            const uint64_t first_position = (completed.sector - 1) * _graph_nodes_per_block;
            const uint64_t valid = std::min<uint64_t>(_graph_nodes_per_block, _num_points - first_position);

            // Do only the work needed to discover and submit replacement graph
            // reads. Expanded-only vector reads are submitted here as before.
            for (uint32_t id : completed.requested_ids)
            {
                const uint64_t position = _position_by_id ? _position_by_id[id] : id;
                const uint64_t slot = position % _graph_nodes_per_block;
                const uint32_t *record = reinterpret_cast<const uint32_t *>(
                    block_data + slot * _graph_record_bytes);
                process_neighborhood(id, record, node_nhood_size(record));
            }

            block->active = false;
            auto active = std::find(pending_graph.begin(), pending_graph.end(), block);
            pending_graph.erase(active);
            fill_graph_pipeline();
        }

        // Replacement graph reads are running. Expand cached neighborhoods now,
        // before releasing any retained graph block they may reference.
        drain_deferred_cached_graph();
        for (size_t completed_index = 0; completed_index < completed_count; ++completed_index)
        {
            CompletedGraphBlock &completed = completed_graph_slots[completed_index];
            const char *block_data = reinterpret_cast<const char *>(completed.buffer.data);
            const uint64_t first_position = (completed.sector - 1) * _graph_nodes_per_block;
            const uint64_t valid = std::min<uint64_t>(_graph_nodes_per_block, _num_points - first_position);

            // Persistent cache population is deferred until every completion in
            // the batch has refilled its graph slot.
            if (extra_args.cache_block_points)
            {
                for (uint64_t slot = 0; slot < valid; ++slot)
                {
                    const uint32_t id = _id_by_position ? _id_by_position[first_position + slot]
                                                        : static_cast<uint32_t>(first_position + slot);
                    const uint32_t *record = reinterpret_cast<const uint32_t *>(
                        block_data + slot * _graph_record_bytes);
                    cache.insert_nhood(id, record, node_nhood_size(record));
                }
            }

            for (uint64_t slot = 0; slot < valid; ++slot)
            {
                const uint32_t id = _id_by_position ? _id_by_position[first_position + slot]
                                                    : static_cast<uint32_t>(first_position + slot);
                if (extra_args.async_vector_candidate_policy == "graph_block_all") submit_candidate(id);
            }
            if (stats)
            {
                ++stats->n_hops;
                stats->graph_service_us += completed.service_us;
                if (stats->read_call_metrics)
                    stats->read_call_metrics->async_graph_service_us.push_back(completed.service_us);
            }
            completed.retained = false;
            scratch->release_graph_io_buffer(completed.buffer.slot);
        }
        process_ready_vector_blocks();
    }

    std::vector<WorkerIoContext::Request *> vector_requests;
    vector_requests.reserve(vector_blocks.size());
    for (auto &[unused, state] : vector_blocks)
        vector_requests.push_back(&state.request);
    Timer wait_timer;
    io.wait_all(vector_requests);
    if (stats)
    {
        stats->vector_final_wait_us += static_cast<float>(wait_timer.elapsed());
        stats->max_vector_inflight = io_query.max_vector_inflight();
    }
    process_ready_vector_blocks();
    std::sort(reranked.begin(), reranked.end());
    if (reranked.size() < k_search)
        throw ANNException("Separate graph/vector traversal produced fewer reranking candidates than k_search", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    for (uint64_t i = 0; i < k_search; ++i)
    {
        indices[i] = reranked[i].id;
        if (distances)
        {
            distances[i] = reranked[i].distance;
            if (metric == Metric::INNER_PRODUCT)
            {
                distances[i] = -distances[i];
                if (_max_base_norm != 0) distances[i] *= _max_base_norm * query_norm;
            }
        }
    }
}

#ifndef _WINDOWS
template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search_monolithic_async_impl(
    SSDThreadData<T, CT> *req_data,
    const std::function<void(const uint32_t *, const uint64_t, float *)> &compute_dists,
    float query_norm, uint64_t k_search, uint64_t l_search, uint64_t *indices, float *distances,
    uint64_t beam_width, uint32_t io_limit, QueryStats *stats, const search_extra_args &extra_args)
{
    if (extra_args.async_io_queue_depth < 2)
        throw ANNException("async I/O queue depth must be at least 2", -1, __FUNCSIG__, __FILE__, __LINE__);

    WorkerIoContext::Options io_options;
    io_options.queue_depth = extra_args.async_io_queue_depth;
    io_options.use_page_cache = extra_args.async_use_page_cache;
    io_options.graph_read_alignment = defaults::SECTOR_LEN;
    io_options.vector_read_alignment = defaults::SECTOR_LEN;
    req_data->async_io.initialize(_graph_local_path, _graph_local_path, io_options);
    WorkerIoContext &io = req_data->async_io;

    SSDQueryScratch<T> *scratch = &req_data->scratch;
    cache_t<T> &cache = req_data->cache;
    cache.resize(extra_args.local_cache_max_size, true, _disk_bytes_per_point);
    NeighborPriorityQueue &retset = scratch->retset;
    retset.reserve(l_search);
    NeighborPriorityQueue &full_starters = scratch->full_starters_queue;
    std::vector<Neighbor> &full_retset = scratch->full_retset;
    std::vector<uint32_t> &block_neighbors = scratch->block_neighbor_ids;
    std::vector<float> &block_distances = scratch->block_neighbor_distances;
    auto &visited = scratch->visited;
    if (extra_args.calc_dist_from_block_points)
        visited.reserve(5 * l_search * _max_degree);
    // `visited` tracks discovery/queue insertion, not neighborhood expansion.
    // Keep those states separate so block traversal also expands points that
    // were discovered before their containing block completed.
    boost::unordered_flat_set<uint32_t> expanded_neighborhoods;
    if (extra_args.calc_dist_from_block_points) expanded_neighborhoods.reserve(3 * l_search);
    float *dist_scratch = scratch->pq_scratch()->aligned_dist_scratch;
    T *aligned_query = scratch->aligned_query_T();
    const float *query_float = scratch->pq_scratch()->aligned_query_float;
    auto disk_distance = _disk_vector_codec ? _disk_vector_codec->make_distance_computer() : nullptr;
    if (disk_distance) disk_distance->set_query(query_float);

    auto compute_block_dists = [&](const uint32_t *ids, uint64_t count, float *out)
    {
        // Kernel launch and PCIe latency dominate tiny neighborhoods. Whole
        // disk blocks are large enough to amortize both; retain the CPU path
        // below this crossover. A saturated shared GPU also falls back to the
        // CPU so search workers use both processors instead of queueing.
        if (!extra_args.rq_gpu_distance || !_faiss_codes8 || !_faiss_norms ||
            count < extra_args.rq_gpu_distance->minimum_count() ||
            !extra_args.rq_gpu_distance->compute(static_cast<uint32_t>(omp_get_thread_num()),
                                                 _faiss_codes8.get(), _faiss_norms.get(), ids,
                                                 count, extra_args.rq_device_lut,
                                                 extra_args.rq_query_norm, out))
            compute_dists(ids, count, out);
    };
    auto reranking_distance = [&](const void *payload)
    {
        Timer timer;
        const float distance = distance_to_disk_payload(
            static_cast<const uint8_t *>(payload), aligned_query, disk_distance.get());
        if (stats) stats->full_vector_distance_us += static_cast<float>(timer.elapsed());
        return distance;
    };
    std::vector<Neighbor> neighbor_batch;
    neighbor_batch.reserve(_max_degree);
    auto process_approximate_neighborhood = [&](const uint32_t *neighbors, uint32_t count)
    {
        Timer timer;
        compute_dists(neighbors, count, dist_scratch);
        if (stats)
        {
            stats->distance_compute_us += static_cast<float>(timer.elapsed());
            stats->n_cmps += count;
        }
        neighbor_batch.clear();
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t neighbor = neighbors[i];
            if (visited.insert(neighbor).second && _dummy_pts.find(neighbor) == _dummy_pts.end())
                neighbor_batch.emplace_back(neighbor, dist_scratch[i]);
        }
        retset.insert_batch(neighbor_batch);
        if (stats) stats->cpu_us += static_cast<float>(timer.elapsed());
    };

    init_search_starters(scratch, compute_dists, stats, false, LabelT{}, extra_args);

    struct PendingBlock
    {
        uint64_t sector = 0;
        WorkerIoContext::Request request;
        typename SSDQueryScratch<T>::GraphIoBuffer buffer;
        std::vector<uint32_t> requested_ids;
        bool active = false;
    };
    const uint64_t sectors_per_node = _nnodes_per_sector ? 1 : DIV_ROUND_UP(_max_node_len, defaults::SECTOR_LEN);
    const size_t read_bytes = sectors_per_node * defaults::SECTOR_LEN;
    const size_t pipeline_target = std::max<uint64_t>(1, beam_width);
    const size_t graph_buffer_count = std::min<size_t>(pipeline_target, io_limit);

    // Requests are non-movable because their addresses are stored in io_uring.
    // Fixed slots keep those addresses stable and avoid map-node allocation.
    auto pending_slots = std::make_unique<PendingBlock[]>(pipeline_target);
    std::vector<PendingBlock *> pending;
    pending.reserve(pipeline_target);
    for (size_t i = 0; i < pipeline_target; ++i)
        pending_slots[i].requested_ids.reserve(l_search);

    [[maybe_unused]] auto io_query = io.begin_query();
    uint32_t graph_ios = 0;
    double graph_io_overlap_us = 0;
    std::chrono::steady_clock::time_point graph_io_overlap_started;
    bool graph_io_overlap_timing = false;

    struct DeferredCached
    {
        uint32_t id = 0;
        const uint8_t *payload = nullptr;
        const uint32_t *neighbors = nullptr;
        uint32_t count = 0;
    };
    std::vector<DeferredCached> deferred_cached;
    deferred_cached.reserve(l_search + full_starters.size());

    struct CompletedBlock
    {
        uint64_t sector = 0;
        float service_us = 0;
        typename SSDQueryScratch<T>::GraphIoBuffer buffer;
        std::vector<uint32_t> requested_ids;
        std::vector<uint32_t> block_ids;
        bool retained = false;
    };
    auto completed_slots = std::make_unique<CompletedBlock[]>(pipeline_target);
    for (size_t i = 0; i < pipeline_target; ++i)
    {
        completed_slots[i].requested_ids.reserve(l_search);
        completed_slots[i].block_ids.reserve(_nnodes_per_sector ? _nnodes_per_sector : pipeline_target);
    }
    size_t completed_count = 0;

    auto record_at = [&](const CompletedBlock &completed, size_t slot, uint32_t id)
    {
        char *bytes = const_cast<char *>(reinterpret_cast<const char *>(completed.buffer.data));
        if (_nnodes_per_sector == 0) return bytes;
        if (_block2idx_map) return bytes + slot * _max_node_len;
        return offset_to_node(bytes, id);
    };
    auto record_for = [&](const CompletedBlock &completed, uint32_t id)
    {
        if (!_block2idx_map) return record_at(completed, 0, id);
        auto slot = std::find(completed.block_ids.begin(), completed.block_ids.end(), id);
        if (slot == completed.block_ids.end())
            throw ANNException("Combined-layout block mapping does not contain requested node", -1,
                               __FUNCSIG__, __FILE__, __LINE__);
        return record_at(completed, static_cast<size_t>(slot - completed.block_ids.begin()), id);
    };

    // A completion batch can retain every completed buffer while replacement
    // reads are submitted. Reserve both sets so refilling does not allocate on
    // the completion-to-submission path.
    scratch->reserve_graph_io_buffers(graph_buffer_count * 2, read_bytes, defaults::SECTOR_LEN);

    // This measures the part of the worker timeline during which graph I/O can
    // be hidden by useful work. Request readiness changes are observed when
    // wait_any() reaps completions, so this is a scheduler-level overlap metric,
    // not a device-level completion timestamp.
    auto refresh_graph_io_overlap = [&]
    {
        if (!stats) return;
        const bool has_inflight = std::any_of(pending.begin(), pending.end(), [](const PendingBlock *block) {
            return !block->request.ready();
        });
        if (has_inflight && !graph_io_overlap_timing)
        {
            graph_io_overlap_started = std::chrono::steady_clock::now();
            graph_io_overlap_timing = true;
        }
        else if (!has_inflight && graph_io_overlap_timing)
        {
            graph_io_overlap_us += std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - graph_io_overlap_started)
                                       .count();
            graph_io_overlap_timing = false;
        }
    };
    auto pause_graph_io_overlap = [&]
    {
        if (stats && graph_io_overlap_timing)
        {
            graph_io_overlap_us += std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - graph_io_overlap_started)
                                       .count();
            graph_io_overlap_timing = false;
        }
    };

    auto fill_pipeline = [&]
    {
        while (pending.size() < pipeline_target &&
               (full_starters.has_unexpanded_node() || retset.has_unexpanded_node()) && graph_ios < io_limit)
        {
            const Neighbor node = full_starters.has_unexpanded_node() ? full_starters.closest_unexpanded()
                                                                       : retset.closest_unexpanded();
            // Block traversal may expand a point while its queue entry is still
            // waiting. closest_unexpanded() marks that stale entry expanded;
            // avoid issuing another read for the same neighborhood.
            if (extra_args.calc_dist_from_block_points && expanded_neighborhoods.find(node.id) !=
                                                              expanded_neighborhoods.end()){
                if (stats) ++stats->n_cache_hits;
                continue;
            }
            if (_count_visited_nodes)
                reinterpret_cast<std::atomic<uint32_t> &>(_node_visit_counter[node.id].second).fetch_add(1);
            auto cached = cache.nhood_cache_.find(node.id);
            if (cached != cache.nhood_cache_.end())
            {
                auto payload = cache.payload_cache_.find(node.id);
                if (payload == cache.payload_cache_.end())
                    throw ANNException("Combined-layout cache is missing its vector payload", -1,
                                       __FUNCSIG__, __FILE__, __LINE__);
                if (stats) ++stats->n_cache_hits;
                deferred_cached.push_back(
                    DeferredCached{node.id, payload->second, cached->second.second, cached->second.first});
                continue;
            }
            auto global = _nhood_cache.find(node.id);
            if (global != _nhood_cache.end())
            {
                auto payload = _disk_payload_cache.find(node.id);
                if (payload == _disk_payload_cache.end())
                    throw ANNException("Global combined cache is missing its vector payload", -1,
                                       __FUNCSIG__, __FILE__, __LINE__);
                if (stats) ++stats->n_cache_hits;
                deferred_cached.push_back(
                    DeferredCached{node.id, payload->second, global->second.second, global->second.first});
                continue;
            }

            const uint64_t sector = get_node_sector(node.id);
            auto found = std::find_if(pending.begin(), pending.end(),
                                      [sector](const PendingBlock *block) { return block->sector == sector; });
            if (found != pending.end())
            {
                (*found)->requested_ids.push_back(node.id);
                continue;
            }

            auto retained = std::find_if(completed_slots.get(), completed_slots.get() + completed_count,
                                         [sector](const CompletedBlock &block) {
                                             return block.retained && block.sector == sector;
                                         });
            if (retained != completed_slots.get() + completed_count)
            {
                char *record = record_for(*retained, node.id);
                uint32_t *nhood = offset_to_node_nhood(record);
                if (stats) ++stats->n_cache_hits;
                deferred_cached.push_back(DeferredCached{
                    node.id, reinterpret_cast<const uint8_t *>(record), nhood, node_nhood_size(nhood)});
                continue;
            }

            PendingBlock *block = nullptr;
            for (size_t i = 0; i < pipeline_target; ++i)
            {
                if (!pending_slots[i].active)
                {
                    block = &pending_slots[i];
                    break;
                }
            }
            if (block == nullptr)
                throw ANNException("Asynchronous graph request slots are exhausted", -1,
                                   __FUNCSIG__, __FILE__, __LINE__);

            block->sector = sector;
            block->requested_ids.clear();
            block->requested_ids.push_back(node.id);
            block->buffer = scratch->acquire_graph_io_buffer(read_bytes, defaults::SECTOR_LEN);
            io.submit(block->request, WorkerIoContext::FileClass::graph,
                      sector * defaults::SECTOR_LEN, read_bytes, block->buffer.data);
            block->active = true;
            pending.push_back(block);
            refresh_graph_io_overlap();
            ++graph_ios;
            if (stats)
            {
                ++stats->graph_ios; ++stats->n_ios; ++stats->n_4k;
                stats->read_size += read_bytes;
            }
        }
    };

    auto drain_deferred_cached = [&]
    {
        while (!deferred_cached.empty())
        {
            for (const DeferredCached &entry : deferred_cached)
            {
                process_approximate_neighborhood(entry.neighbors, entry.count);
                if (extra_args.calc_dist_from_block_points) expanded_neighborhoods.insert(entry.id);
                full_retset.emplace_back(entry.id, reranking_distance(entry.payload));
            }
            deferred_cached.clear();
            fill_pipeline();
        }
    };

    std::vector<WorkerIoContext::Request *> requests;
    requests.reserve(pipeline_target);
    std::vector<PendingBlock *> ready_blocks;
    ready_blocks.reserve(pipeline_target);

    fill_pipeline();
    drain_deferred_cached();
    while (!pending.empty())
    {
        requests.clear();
        for (PendingBlock *block : pending) requests.push_back(&block->request);

        // Time in wait_any() is exposed I/O latency. Time with an in-flight
        // request outside this call is counted separately as hidden/overlapped.
        pause_graph_io_overlap();
        Timer wait_timer;
        bool blocked_for_completion = false;
        io.wait_any(requests, &blocked_for_completion);
        const float wait_us = static_cast<float>(wait_timer.elapsed());
        refresh_graph_io_overlap();

        // pending is kept in submission order, so this also preserves the old
        // completion-batch processing order without rebuilding and sorting it.
        ready_blocks.clear();
        for (PendingBlock *block : pending)
            if (block->request.ready()) ready_blocks.push_back(block);

        if (stats)
        {
            stats->graph_io_us += wait_us;
            ++stats->graph_completion_rounds;
            if (blocked_for_completion) ++stats->graph_blocking_completion_rounds;
            if (stats->read_call_metrics)
            {
                stats->read_call_metrics->request_counts.push_back(static_cast<uint32_t>(ready_blocks.size()));
                stats->read_call_metrics->completion_us.push_back(wait_us);
            }
        }

        completed_count = 0;
        for (PendingBlock *block : ready_blocks)
        {
            CompletedBlock &completed = completed_slots[completed_count++];
            completed.sector = block->sector;
            completed.service_us = static_cast<float>(block->request.service_us());
            completed.buffer = block->buffer;
            completed.retained = true;
            completed.requested_ids.clear();
            completed.requested_ids.swap(block->requested_ids);
            completed.block_ids.clear();

            const uint64_t sector = block->sector;
            std::vector<uint32_t> &block_ids = completed.block_ids;
            if (_nnodes_per_sector == 0)
                block_ids = completed.requested_ids;
            else if (_block2idx_map)
            {
                const size_t offset = (sector - 1) * _nnodes_per_sector;
                const size_t count = std::min<uint64_t>(_nnodes_per_sector, _num_points - offset);
                block_ids.assign(_block2idx_map.get() + offset, _block2idx_map.get() + offset + count);
            }
            else
            {
                const uint64_t first = (sector - 1) * _nnodes_per_sector;
                const uint64_t count = std::min<uint64_t>(_nnodes_per_sector, _num_points - first);
                for (uint64_t i = 0; i < count; ++i) block_ids.push_back(static_cast<uint32_t>(first + i));
            }

            // Parse and expand only the requested neighborhoods first. This is
            // the minimum CPU work needed to discover replacement graph reads.
            for (uint32_t id : completed.requested_ids)
            {
                char *record = record_for(completed, id);
                uint32_t *nhood = offset_to_node_nhood(record);
                process_approximate_neighborhood(nhood, node_nhood_size(nhood));
                if (extra_args.calc_dist_from_block_points) expanded_neighborhoods.insert(id);
            }

            // Detach each completed sector and refill immediately. Other sectors
            // from this completion batch remain pending, so newly discovered
            // nodes can still coalesce into them before they are processed.
            block->active = false;
            auto found = std::find(pending.begin(), pending.end(), block);
            pending.erase(found);
            refresh_graph_io_overlap();
            fill_pipeline();
        }

        // Cached neighborhoods may be expensive, but replacement reads are now
        // running. Expand them before releasing any retained block they reference.
        drain_deferred_cached();
        bool expanded_block_point = false;
        block_neighbors.clear();
        block_distances.clear();
        if (extra_args.calc_dist_from_block_points)
        {
            size_t ready_points = 0;
            for (size_t i = 0; i < completed_count; ++i)
                ready_points += completed_slots[i].block_ids.size();
            const size_t max_block_neighbors = ready_points * _max_degree;
            block_neighbors.reserve(max_block_neighbors);
            block_distances.reserve(max_block_neighbors);
        }

        // Parse every completion returned by wait_any before submitting RQ
        // work. A single GPU request now covers all blocks that were already
        // ready, rather than one request per completed_index.
        for (size_t completed_index = 0; completed_index < completed_count; ++completed_index)
        {
            CompletedBlock &completed = completed_slots[completed_index];

            // Persistent cache population is deferred until after every ready
            // completion has refilled its graph slot.
            if (extra_args.cache_block_points && !extra_args.calc_dist_from_block_points)
            {
                for (size_t slot = 0; slot < completed.block_ids.size(); ++slot)
                {
                    const uint32_t id = completed.block_ids[slot];
                    char *record = record_at(completed, slot, id);
                    uint32_t *nhood = offset_to_node_nhood(record);
                    const uint32_t count = node_nhood_size(nhood);
                    cache.insert_payload(id, reinterpret_cast<const uint8_t *>(record),
                                         _disk_bytes_per_point, nhood, count);
                }
            }

            if (stats)
            {
                ++stats->n_hops;
                stats->graph_service_us += completed.service_us;
                if (stats->read_call_metrics)
                    stats->read_call_metrics->async_graph_service_us.push_back(completed.service_us);
            }

            // Cached expansions are handled above. These requested nodes came
            // from completed disk blocks and still need disk-payload reranking.
            for (uint32_t id : completed.requested_ids)
            {
                char *record = record_for(completed, id);
                full_retset.emplace_back(id, reranking_distance(record));
            }

            if (extra_args.calc_dist_from_block_points)
            {
                for (size_t slot = 0; slot < completed.block_ids.size(); ++slot)
                {
                    const uint32_t id = completed.block_ids[slot];
                    if (std::find(completed.requested_ids.begin(), completed.requested_ids.end(), id) !=
                        completed.requested_ids.end())
                        continue;
                    if (expanded_neighborhoods.find(id) != expanded_neighborhoods.end())
                        continue;
                    char *record = record_at(completed, slot, id);
                    uint32_t *nhood = offset_to_node_nhood(record);
                    const uint32_t count = node_nhood_size(nhood);

                    if (!extra_args.block_point_matches_query_center(id)) {
                        if (stats) stats->block_neighbor_entries_pruned += count;
                        continue;
                    }
                    const float distance = reranking_distance(record);
                    full_retset.emplace_back(id, distance);
                    if (!extra_args.block_point_passes_distance_filter(distance, retset, metric))
                    {
                        if (stats) stats->block_neighbor_entries_pruned += count;
                        continue;
                    }
                    expanded_neighborhoods.insert(id);
                    visited.insert(id);
                    for (uint32_t i = 0; i < count; ++i)
                        if (visited.insert(nhood[i]).second)
                            block_neighbors.push_back(nhood[i]);
                    expanded_block_point = true;
                }
            }
        }

        if (!block_neighbors.empty())
        {
            block_distances.resize(block_neighbors.size());
            Timer timer;
            compute_block_dists(block_neighbors.data(), block_neighbors.size(), block_distances.data());
            if (stats)
            {
                stats->n_cmps += static_cast<uint32_t>(block_neighbors.size());
                stats->distance_compute_us += static_cast<float>(timer.elapsed());
            }
            neighbor_batch.clear();
            neighbor_batch.reserve(block_neighbors.size());
            for (size_t i = 0; i < block_neighbors.size(); ++i)
                neighbor_batch.emplace_back(block_neighbors[i], block_distances[i]);
            retset.insert_batch(neighbor_batch);
            if (stats) stats->cpu_us += static_cast<float>(timer.elapsed());
        }

        // Keep every completed buffer alive until the shared GPU batch and all
        // disk-payload reranking above have consumed their records.
        for (size_t completed_index = 0; completed_index < completed_count; ++completed_index)
        {
            CompletedBlock &completed = completed_slots[completed_index];
            completed.retained = false;
            scratch->release_graph_io_buffer(completed.buffer.slot);
        }

        // Block-point expansion can discover work that was unavailable to the
        // first refill. All completed slots are free before those reads start.
        if (expanded_block_point)
        {
            fill_pipeline();
            drain_deferred_cached();
        }
    }

    pause_graph_io_overlap();
    if (stats) stats->graph_io_observed_overlap_us += static_cast<float>(graph_io_overlap_us);

    if (extra_args.use_all_cached_orig_vecs)
    {
        std::unordered_set<uint32_t> seen;
        seen.reserve(full_retset.size() * 2);
        for (const Neighbor &neighbor : full_retset) seen.insert(neighbor.id);
        for (const auto &entry : cache.payload_cache_)
            if (seen.insert(entry.first).second)
                full_retset.emplace_back(entry.first, reranking_distance(entry.second));
    }

    std::sort(full_retset.begin(), full_retset.end());
    if (full_retset.size() < k_search)
        throw ANNException("Asynchronous combined traversal produced fewer candidates than k_search", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    for (uint64_t i = 0; i < k_search; ++i)
    {
        indices[i] = full_retset[i].id;
        const auto dummy = _dummy_pts.find(static_cast<uint32_t>(indices[i]));
        if (dummy != _dummy_pts.end()) indices[i] = _dummy_to_real_map[static_cast<uint32_t>(indices[i])];
        if (distances)
        {
            distances[i] = full_retset[i].distance;
            if (metric == Metric::INNER_PRODUCT)
            {
                distances[i] = -distances[i];
                if (_max_base_norm != 0) distances[i] *= _max_base_norm * query_norm;
            }
        }
    }
}
#endif

template <typename T, typename CT, typename LabelT>
void PQFlashIndex<T, CT, LabelT>::cached_beam_search_impl(const T *query1,
                                                          SSDThreadData<T, CT>* req_data,
                                                          const std::function<void(const uint32_t*,
                                                                                   const uint64_t,
                                                                                   float *)>& compute_dists,
                                                          float query_norm,
                                                          const uint64_t k_search,
                                                          const uint64_t l_search,
                                                          uint64_t *indices, float *distances,
                                                          const uint64_t beam_width,
                                                          const bool use_filter, const LabelT &filter_label,
                                                          const uint32_t io_limit,
                                                          const bool use_reorder_data,
                                                          QueryStats *stats,
                                                          const search_extra_args& extra_args)
{
    if (_separate_graph_vectors)
    {
        if (use_filter || use_reorder_data || _reorder_data_exists || extra_args.SL != 0 ||
            _base_file.has_value())
            throw ANNException("Separate graph/vector search supports only unfiltered, no reorder/base-file, SL=0 queries",
                               -1, __FUNCSIG__, __FILE__, __LINE__);
        cached_beam_search_separate_impl(query1, req_data, compute_dists, query_norm, k_search, l_search,
                                         indices, distances, beam_width, io_limit, stats, extra_args);
        return;
    }
    if (extra_args.async_monolithic_io)
    {
#ifdef _WINDOWS
        throw ANNException("Asynchronous combined-layout search requires Linux io_uring", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
#else
        if (use_filter || use_reorder_data || _reorder_data_exists || extra_args.SL != 0)
            throw ANNException("Asynchronous combined-layout search supports only unfiltered, no reorder, SL=0 queries", -1, __FUNCSIG__, __FILE__, __LINE__);
        cached_beam_search_monolithic_async_impl(req_data, compute_dists, query_norm, k_search, l_search,
                                                 indices, distances, beam_width, io_limit, stats, extra_args);
        return;
#endif
    }
    uint64_t num_sector_per_nodes = DIV_ROUND_UP(_max_node_len, defaults::SECTOR_LEN);
    if (beam_width > num_sector_per_nodes * defaults::MAX_N_SECTOR_READS)
        throw ANNException("Beamwidth can not be higher than defaults::MAX_N_SECTOR_READS", -1, __FUNCSIG__, __FILE__,
                           __LINE__);

    Timer io_timer, cpu_timer;

    SSDQueryScratch<T>* query_scratch = &(req_data->scratch);
    cache_t<T>& cache = req_data->cache;
    cache.resize(extra_args.local_cache_max_size, true, _disk_bytes_per_point);
    assert (cache.cached_ == 0);

    T *aligned_query_T = query_scratch->aligned_query_T();

    auto ctx = req_data->ctx;
    auto &visited = query_scratch->visited;
    if (extra_args.calc_dist_from_block_points)
        visited.reserve(5 * l_search * _max_degree);
    // Discovery (`visited`) and neighborhood expansion are separate states:
    // block traversal can expand a node that is still waiting in retset.
    boost::unordered_flat_set<uint32_t> expanded_neighborhoods;
    if (extra_args.calc_dist_from_block_points)
        expanded_neighborhoods.reserve(3 * l_search);
    NeighborPriorityQueue &retset = query_scratch->retset;
    retset.reserve(l_search);
    NeighborPriorityQueue& full_starters_queue = query_scratch->full_starters_queue;
    if(extra_args.SL)
        full_starters_queue.reserve(extra_args.SL);

    std::vector<Neighbor> &full_retset = query_scratch->full_retset;

    auto pq_query_scratch = query_scratch->pq_scratch();
    float *query_float = pq_query_scratch->aligned_query_float;
    float *dist_scratch = pq_query_scratch->aligned_dist_scratch;

    auto timed_compute_dists = [&compute_dists, stats](const uint32_t *ids, const uint64_t count, float *out)
    {
        Timer timer;
        compute_dists(ids, count, out);
        if (stats)
            stats->distance_compute_us += (float)timer.elapsed();
    };
    auto timed_compute_block_dists = [this, &extra_args, &compute_dists, stats]
        (const uint32_t *ids, const uint64_t count, float *out)
    {
        Timer timer;
        if (!extra_args.rq_gpu_distance || !_faiss_codes8 || !_faiss_norms ||
            count < extra_args.rq_gpu_distance->minimum_count() ||
            !extra_args.rq_gpu_distance->compute(static_cast<uint32_t>(omp_get_thread_num()),
                                                 _faiss_codes8.get(), _faiss_norms.get(), ids,
                                                 count, extra_args.rq_device_lut,
                                                 extra_args.rq_query_norm, out))
            compute_dists(ids, count, out);
        if (stats)
            stats->distance_compute_us += (float)timer.elapsed();
    };
    auto disk_distance = _disk_vector_codec ? _disk_vector_codec->make_distance_computer() : nullptr;
    if (disk_distance) disk_distance->set_query(query_float);
    auto timed_disk_payload_distance = [this, aligned_query_T,
                                        codec_distance = disk_distance.get(), stats](const void *payload)
    {
        Timer timer;
        const float distance = distance_to_disk_payload(static_cast<const uint8_t *>(payload),
                                                        aligned_query_T, codec_distance);
        if (stats)
            stats->full_vector_distance_us += (float)timer.elapsed();
        return distance;
    };
    auto timed_raw_vector_distance = [this, aligned_query_T, stats](const T *coords, uint32_t dim)
    {
        Timer timer;
        const float distance = _dist_cmp->compare(aligned_query_T, coords, dim);
        if (stats)
            stats->full_vector_distance_us += (float)timer.elapsed();
        return distance;
    };

    init_search_starters(query_scratch, timed_compute_dists, stats,
                         use_filter, filter_label, extra_args);


    // sector scratch
    char *sector_scratch = query_scratch->sector_scratch;
    uint64_t &sector_scratch_idx = query_scratch->sector_idx;
    const uint64_t num_sectors_per_node =
        _nnodes_per_sector > 0 ? 1 : DIV_ROUND_UP(_max_node_len, defaults::SECTOR_LEN);



    uint32_t cmps = 0;
    uint32_t hops = 0;
    uint32_t num_ios = 0;

    // cleared every iteration
    std::vector<uint32_t> frontier;
    frontier.reserve(2 * beam_width);
    std::vector<std::pair<uint32_t, char *>> frontier_nhoods;
    frontier_nhoods.reserve(2 * beam_width);
    std::vector<AlignedRead> frontier_read_reqs;
    frontier_read_reqs.reserve(2 * beam_width);
    struct CachedNeighborhood
    {
        uint32_t id;
        const uint8_t *payload;
        uint32_t count;
        const uint32_t *neighbors;
    };
    std::vector<CachedNeighborhood> cached_nhoods;
    cached_nhoods.reserve(2 * beam_width);
    std::vector<Neighbor> neighbor_batch;
    neighbor_batch.reserve(_max_degree);

    while ((full_starters_queue.has_unexpanded_node() or retset.has_unexpanded_node()) && num_ios < io_limit)
    {
        // clear iteration state
        frontier.clear();
        frontier_nhoods.clear();
        frontier_read_reqs.clear();
        cached_nhoods.clear();
        sector_scratch_idx = 0;
        // find new beam
        uint32_t num_seen = 0;
        while ((full_starters_queue.has_unexpanded_node() or retset.has_unexpanded_node()) &&
               frontier.size() < beam_width && num_seen < beam_width)
        {

            Neighbor nbr;
            if(full_starters_queue.has_unexpanded_node())
                nbr = full_starters_queue.closest_unexpanded();
            else
                nbr = retset.closest_unexpanded();
            // A block-point expansion may have consumed this neighborhood
            // while its retset entry was still pending.
            if (extra_args.calc_dist_from_block_points &&
                expanded_neighborhoods.find(nbr.id) != expanded_neighborhoods.end())
                continue;
            num_seen++;

            auto iter = cache.nhood_cache_.find(nbr.id);
            if (iter != cache.nhood_cache_.end())
            {
                auto payload = cache.payload_cache_.find(nbr.id);
                if (payload == cache.payload_cache_.end())
                    throw ANNException("Local combined cache is missing its vector payload", -1,
                                       __FUNCSIG__, __FILE__, __LINE__);
                cached_nhoods.push_back({nbr.id, payload->second, iter->second.first, iter->second.second});
                if (stats != nullptr) stats->n_cache_hits++;
            }
            else
            {
                auto global = _nhood_cache.find(nbr.id);
                if (global != _nhood_cache.end())
                {
                    auto payload = _disk_payload_cache.find(nbr.id);
                    if (payload == _disk_payload_cache.end())
                        throw ANNException("Global combined cache is missing its vector payload", -1,
                                           __FUNCSIG__, __FILE__, __LINE__);
                    cached_nhoods.push_back({nbr.id, payload->second, global->second.first,
                                             global->second.second});
                    if (stats != nullptr) stats->n_cache_hits++;
                }
                else
                {
                    frontier.push_back(nbr.id);
                }
            }
            if (this->_count_visited_nodes)
            {
                reinterpret_cast<std::atomic<uint32_t> &>(this->_node_visit_counter[nbr.id].second).fetch_add(1);
            }
        }

        // read nhoods of frontier ids
        if (!frontier.empty())
        {
            if (stats != nullptr)
                stats->n_hops++;
            for (uint64_t i = 0; i < frontier.size(); i++)
            {
                auto id = frontier[i];
                std::pair<uint32_t, char *> fnhood;
                fnhood.first = id;
                fnhood.second = sector_scratch + num_sectors_per_node * sector_scratch_idx * defaults::SECTOR_LEN;
                sector_scratch_idx++;
                frontier_nhoods.push_back(fnhood);
                frontier_read_reqs.emplace_back(get_node_sector((size_t)id) * defaults::SECTOR_LEN,
                                                num_sectors_per_node * defaults::SECTOR_LEN, fnhood.second);
                if (stats != nullptr)
                {
                    stats->n_4k++;
                    stats->n_ios++;
                    stats->read_size += num_sectors_per_node * defaults::SECTOR_LEN;
                }
                num_ios++;
            }
            io_timer.reset();
#ifdef USE_BING_INFRA
            reader->read(frontier_read_reqs, ctx,
                         true); // asynhronous reader for Bing.
#else
            reader->read(frontier_read_reqs, ctx); // synchronous IO linux
#endif
            if (stats != nullptr)
            {
                const float elapsed_us = (float)io_timer.elapsed();
                stats->graph_io_us += elapsed_us;
                if (stats->read_call_metrics != nullptr)
                {
                    stats->read_call_metrics->request_counts.push_back(static_cast<uint32_t>(frontier_read_reqs.size()));
                    stats->read_call_metrics->completion_us.push_back(elapsed_us);
                }
            }
        }

        // process cached nhoods
        for (auto &cached_nhood : cached_nhoods)
        {
            if (extra_args.calc_dist_from_block_points &&
                expanded_neighborhoods.find(cached_nhood.id) != expanded_neighborhoods.end())
                continue;
            const float cur_expanded_dist = timed_disk_payload_distance(cached_nhood.payload);
            full_retset.push_back(Neighbor(cached_nhood.id, cur_expanded_dist));

            const uint64_t nnbrs = cached_nhood.count;
            const uint32_t *node_nbrs = cached_nhood.neighbors;

            // compute node_nbrs <-> query dists in PQ space
            cpu_timer.reset();
            timed_compute_dists(node_nbrs, nnbrs, dist_scratch);
            if (stats != nullptr)
            {
                stats->n_cmps += (uint32_t)nnbrs;
                stats->cpu_us += (float)cpu_timer.elapsed();
            }

            // process prefetched nhood
            neighbor_batch.clear();
            for (uint64_t m = 0; m < nnbrs; ++m)
            {
                uint32_t id = node_nbrs[m];
                if (visited.insert(id).second)
                {
                    if (!use_filter && _dummy_pts.find(id) != _dummy_pts.end())
                        continue;

                    if (use_filter && !(point_has_label(id, filter_label)) &&
                        (!_use_universal_label || !point_has_label(id, _universal_filter_label)))
                        continue;
                    cmps++;
                    neighbor_batch.emplace_back(id, dist_scratch[m]);
                }
            }
            retset.insert_batch(neighbor_batch);
            if (extra_args.calc_dist_from_block_points)
                expanded_neighborhoods.insert(cached_nhood.id);
        }
#ifdef USE_BING_INFRA
        // process each frontier nhood - compute distances to unvisited nodes
        int completedIndex = -1;
        long requestCount = static_cast<long>(frontier_read_reqs.size());
        // If we issued read requests and if a read is complete or there are
        // reads in wait state, then enter the while loop.
        while (requestCount > 0 && getNextCompletedRequest(reader, ctx, requestCount, completedIndex))
        {
            assert(completedIndex >= 0);
            auto &frontier_nhood = frontier_nhoods[completedIndex];
            (*ctx.m_pRequestsStatus)[completedIndex] = IOContext::PROCESS_COMPLETE;
#else
        for (auto &frontier_nhood : frontier_nhoods)
        {
#endif

            //save everything for cur_idx in those vars
            char *node_disk_buf = nullptr;
            uint32_t *node_buf;
            uint64_t nnbrs;
            T *node_fp_coords;


            char* block = frontier_nhood.second;
            uint32_t cur_idx = frontier_nhood.first;

            std::vector<uint32_t> block_idxs;
            block_idxs.reserve(_nnodes_per_sector);
            if(this->_block2idx_map){
                // get_node_sector returns +1 block num, cuz there is a meta block at the beginning of the index file.
                // We need here logical block num.
                size_t cur_offs = (get_node_sector(cur_idx) - 1) * _nnodes_per_sector;
                size_t cur_len = std::min(this->_nnodes_per_sector, this->get_num_points() - cur_offs);
                // std::span<uint32_t> block_idxs = std::span<uint32_t>(this->_block2idx_map.get() + cur_offs, cur_len);
                block_idxs.assign(this->_block2idx_map.get() + cur_offs, _block2idx_map.get() + cur_offs + cur_len);
            }else{
                auto start_idx = (get_node_sector(cur_idx) - 1) * _nnodes_per_sector;
                for (int i = 0; i< _nnodes_per_sector; ++i){
                    if (start_idx + i >= get_num_points())
                        break;
                    block_idxs.push_back(start_idx + i);
                }
            }

            std::vector<uint32_t> block_neighbor_ids;
            if (extra_args.calc_dist_from_block_points)
            {
                block_neighbor_ids.reserve(block_idxs.size() * _max_degree);
                cpu_timer.reset();
            }

            for (auto bidx : block_idxs){
                uint32_t *block_nhood = offset_to_node_nhood(block);
                const uint32_t nns = node_nhood_size(block_nhood);
                if (bidx == cur_idx){
                    node_disk_buf = block;
                    node_buf = block_nhood;
                    nnbrs = nns;
                    node_fp_coords = offset_to_node_coords(node_disk_buf);
                }else{
                    if (extra_args.cache_block_points and not extra_args.calc_dist_from_block_points) {
                        cache.insert_payload(
                            bidx, reinterpret_cast<const uint8_t *>(block), _disk_bytes_per_point,
                            block_nhood, nns);
                    }else if (extra_args.calc_dist_from_block_points) {
                        // `visited` only records that a point has been added to
                        // retset. It must not prevent an as-yet-unexpanded block
                        // point from contributing its neighborhood.
                        if (expanded_neighborhoods.find(bidx) == expanded_neighborhoods.end())
                        {
                            if (!extra_args.block_point_matches_query_center(bidx))
                            {
                                if (stats) stats->block_neighbor_entries_pruned += nns;
                            }
                            else
                            {
                                const float distance = timed_disk_payload_distance(block);
                                full_retset.emplace_back(bidx, distance);
                                if (!extra_args.block_point_passes_distance_filter(distance, retset, metric))
                                {
                                    if (stats) stats->block_neighbor_entries_pruned += nns;
                                }
                                else
                                {
                                    expanded_neighborhoods.insert(bidx);
                                    visited.insert(bidx);
                                    const uint32_t *nntemp = block_nhood;
                                    // Update discovery in the original point order so reranking
                                    // candidate selection is unchanged, and scan only rows
                                    // whose distances can actually enter the queue.
                                    for (uint32_t m = 0; m < nns; ++m)
                                        if (visited.insert(nntemp[m]).second)
                                            block_neighbor_ids.push_back(nntemp[m]);
                                }
                            }
                        }
                    }

                }
                block = block + _max_node_len;
            }
            if (!block_neighbor_ids.empty())
            {
                std::vector<float> block_distances(block_neighbor_ids.size());
                timed_compute_block_dists(block_neighbor_ids.data(), block_neighbor_ids.size(),
                                          block_distances.data());
                neighbor_batch.clear();
                neighbor_batch.reserve(block_neighbor_ids.size());
                for (size_t i = 0; i < block_neighbor_ids.size(); ++i)
                    neighbor_batch.emplace_back(block_neighbor_ids[i], block_distances[i]);
                retset.insert_batch(neighbor_batch);
                if (stats != nullptr) {
                    stats->n_cmps += static_cast<uint32_t>(block_neighbor_ids.size());
                    stats->cpu_us += (float)cpu_timer.elapsed();
                }
                cpu_timer.reset();
            }
            if (_nnodes_per_sector == 0){
                //one node does not fit into the block
                node_disk_buf = offset_to_node(block, cur_idx);
                node_buf = offset_to_node_nhood(node_disk_buf);
                nnbrs = node_nhood_size(node_buf);
                node_fp_coords = offset_to_node_coords(node_disk_buf);
            }

            assert(node_disk_buf);

            // This frontier entry may have been expanded as a non-requested
            // point of an earlier block in the same I/O batch.
            if (extra_args.calc_dist_from_block_points &&
                expanded_neighborhoods.find(cur_idx) != expanded_neighborhoods.end())
                continue;

            const float cur_expanded_dist = timed_disk_payload_distance(node_fp_coords);
            full_retset.push_back(Neighbor(frontier_nhood.first, cur_expanded_dist));
            uint32_t *node_nbrs = node_buf;
            // compute node_nbrs <-> query dist in PQ space
            cpu_timer.reset();
            timed_compute_dists(node_nbrs, nnbrs, dist_scratch);
            if (stats != nullptr)
            {
                stats->n_cmps += (uint32_t)nnbrs;
                stats->cpu_us += (float)cpu_timer.elapsed();
            }

            cpu_timer.reset();
            // process prefetch-ed nhood
            neighbor_batch.clear();
            for (uint64_t m = 0; m < nnbrs; ++m)
            {
                uint32_t id = node_nbrs[m];
                if (visited.insert(id).second)
                {
                    if (!use_filter && _dummy_pts.find(id) != _dummy_pts.end())
                        continue;

                    if (use_filter && !(point_has_label(id, filter_label)) &&
                        (!_use_universal_label || !point_has_label(id, _universal_filter_label)))
                        continue;
                    cmps++;
                    if (stats != nullptr)
                    {
                        stats->n_cmps++;
                    }
                    neighbor_batch.emplace_back(id, dist_scratch[m]);
                }
            }
            retset.insert_batch(neighbor_batch);
            if (extra_args.calc_dist_from_block_points)
                expanded_neighborhoods.insert(cur_idx);

            if (stats != nullptr)
            {
                stats->cpu_us += (float)cpu_timer.elapsed();
            }
        }

        hops++;
    }
    if (extra_args.use_all_cached_orig_vecs) {
        int cmps = 0;
        cpu_timer.reset();
        std::unordered_set<unsigned> seen(full_retset.size() * 5);
        for (const auto& nn : full_retset)
            seen.insert(nn.id);



        for (auto cache_it = cache.payload_cache_.begin(); cache_it != cache.payload_cache_.end(); ++cache_it) {
            auto cur_idx = cache_it->first;
            auto fit = seen.find(cur_idx);
            if (fit == std::end(seen)) {
                const auto dist = timed_disk_payload_distance(cache_it->second);
                full_retset.push_back(Neighbor(cur_idx, dist));
                ++cmps;
            }
        }
        if (stats != nullptr) {
            stats->n_cmps += cmps;
            stats->cpu_us += (float)cpu_timer.elapsed();
        }
    }



    // re-sort by distance
    std::sort(full_retset.begin(), full_retset.end());

    if (use_reorder_data)
    {
        if (!(this->_reorder_data_exists))
        {
            throw ANNException("Requested use of reordering data which does "
                               "not exist in index "
                               "file",
                               -1, __FUNCSIG__, __FILE__, __LINE__);
        }

        std::vector<AlignedRead> vec_read_reqs;

        if (full_retset.size() > k_search * FULL_PRECISION_REORDER_MULTIPLIER)
            full_retset.erase(full_retset.begin() + k_search * FULL_PRECISION_REORDER_MULTIPLIER, full_retset.end());

        for (size_t i = 0; i < full_retset.size(); ++i)
        {
            // MULTISECTORFIX
            vec_read_reqs.emplace_back(VECTOR_SECTOR_NO(((size_t)full_retset[i].id)) * defaults::SECTOR_LEN,
                                       defaults::SECTOR_LEN, sector_scratch + i * defaults::SECTOR_LEN);

            if (stats != nullptr)
            {
                stats->n_4k++;
                stats->n_ios++;
                stats->read_size += defaults::SECTOR_LEN;
            }
        }

#ifdef USE_BING_INFRA
        reader->read(vec_read_reqs, ctx, true); // async reader windows.
#else
        reader->read(vec_read_reqs, ctx); // synchronous IO linux
#endif
        for (size_t i = 0; i < full_retset.size(); ++i)
        {
            auto id = full_retset[i].id;
            // MULTISECTORFIX
            auto location = (sector_scratch + i * defaults::SECTOR_LEN) + VECTOR_SECTOR_OFFSET(id);
            full_retset[i].distance = timed_raw_vector_distance(
                reinterpret_cast<T *>(location), static_cast<uint32_t>(_data_dim));
        }

        std::sort(full_retset.begin(), full_retset.end());
    }

    // copy k_search values
    for (uint64_t i = 0; i < k_search; i++)
    {
        //calculate real id of the point
        indices[i] = full_retset[i].id;
        auto key = (uint32_t)indices[i];
        if (_dummy_pts.find(key) != _dummy_pts.end())
        {
            indices[i] = _dummy_to_real_map[key];
        }

        if (distances != nullptr)
        {
            distances[i] = full_retset[i].distance;
            if (metric == diskann::Metric::INNER_PRODUCT)
            {
                // flip the sign to convert min to max
                distances[i] = (-distances[i]);
                // rescale to revert back to original norms (cancelling the
                // effect of base and query pre-processing)
                if (_max_base_norm != 0)
                    distances[i] *= (_max_base_norm * query_norm);
            }
        }
    }

#ifdef USE_BING_INFRA
    ctx.m_completeCount = 0;
#endif

   
}

// range search returns results of all neighbors within distance of range.
// indices and distances need to be pre-allocated of size l_search and the
// return value is the number of matching hits.
template <typename T, typename CT, typename LabelT>
uint32_t PQFlashIndex<T, CT, LabelT>::range_search(const T *query1, const double range, const uint64_t min_l_search,
                                               const uint64_t max_l_search, std::vector<uint64_t> &indices,
                                               std::vector<float> &distances, const uint64_t min_beam_width,
                                               QueryStats *stats)
{
    uint32_t res_count = 0;

    bool stop_flag = false;

    uint32_t l_search = (uint32_t)min_l_search; // starting size of the candidate list
    while (!stop_flag)
    {
        indices.resize(l_search);
        distances.resize(l_search);
        uint64_t cur_bw = min_beam_width > (l_search / 5) ? min_beam_width : l_search / 5;
        cur_bw = (cur_bw > 100) ? 100 : cur_bw;
        for (auto &x : distances)
            x = std::numeric_limits<float>::max();
        this->cached_beam_search(query1, l_search, l_search, indices.data(), distances.data(), cur_bw, false, stats);
        for (uint32_t i = 0; i < l_search; i++)
        {
            if (distances[i] > (float)range)
            {
                res_count = i;
                break;
            }
            else if (i == l_search - 1)
                res_count = l_search;
        }
        if (res_count < (uint32_t)(l_search / 2.0))
            stop_flag = true;
        l_search = l_search * 2;
        if (l_search > max_l_search)
            stop_flag = true;
    }
    indices.resize(res_count);
    distances.resize(res_count);
    return res_count;
}

template <typename T, typename CT, typename LabelT> uint64_t PQFlashIndex<T, CT, LabelT>::get_data_dim()
{
    return _data_dim;
}

template <typename T, typename CT, typename LabelT> diskann::Metric PQFlashIndex<T, CT, LabelT>::get_metric()
{
    return this->metric;
}

#ifdef EXEC_ENV_OLS
    template <typename T, typename CT, typename LabelT> char *PQFlashIndex<T, CT, LabelT>::getHeaderBytes()
{
    IOContext &ctx = reader->get_ctx();
    AlignedRead readReq;
    readReq.buf = new char[PQFlashIndex<T, CT, LabelT>::HEADER_SIZE];
    readReq.len = PQFlashIndex<T, CT, LabelT>::HEADER_SIZE;
    readReq.offset = 0;

    std::vector<AlignedRead> readReqs;
    readReqs.push_back(readReq);

    reader->read(readReqs, ctx, false);

    return (char *)readReq.buf;
}
#endif

template <typename T, typename CT, typename LabelT>
std::vector<std::uint8_t> PQFlashIndex<T, CT, LabelT>::get_pq_vector(std::uint64_t vid)
{
    std::uint8_t *pqVec = &this->data[vid * this->_n_chunks];
    return std::vector<std::uint8_t>(pqVec, pqVec + this->_n_chunks);
}

template <typename T, typename CT, typename LabelT> std::uint64_t PQFlashIndex<T, CT, LabelT>::get_num_points()
{
    return _num_points;
}

// instantiations
template class PQFlashIndex<uint8_t>;
template class PQFlashIndex<int8_t>;
template class PQFlashIndex<float>;
template class PQFlashIndex<float, uint8_t>;
template class PQFlashIndex<uint8_t, uint8_t, uint16_t>;
template class PQFlashIndex<int8_t, int8_t, uint16_t>;
template class PQFlashIndex<float, float, uint16_t>;
template class PQFlashIndex<diskann::float16_t>;
template class PQFlashIndex<diskann::float16_t, diskann::float16_t, uint16_t>;

} // namespace diskann
