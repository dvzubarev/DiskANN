// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include <omp.h>
#include "tsl/robin_map.h"
#include "tsl/robin_set.h"

#if defined(DISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS) && defined(DISKANN_BUILD)
#include "gperftools/malloc_extension.h"
#endif

#include "utils.h"
#include "math_utils.h"
#include "index.h"
#include "parameters.h"
#include "memory_mapper.h"
#include "partition.h"
#include "faiss_graph_builders.h"
#ifdef _WINDOWS
#include <xmmintrin.h>
#endif

// block size for reading/ processing large files and matrices in blocks
#define BLOCK_SIZE 5000000

// #define SAVE_INFLATED_PQ true

template <typename T>
void gen_random_slice(const std::string base_file, const std::string output_prefix, double sampling_rate)
{
    size_t read_blk_size = 64 * 1024 * 1024;
    cached_ifstream base_reader(diskann::ensure_local_path(base_file), read_blk_size);
    std::ofstream sample_writer(std::string(output_prefix + "_data.bin").c_str(), std::ios::binary);
    std::ofstream sample_id_writer(std::string(output_prefix + "_ids.bin").c_str(), std::ios::binary);

    std::mt19937 generator(42u); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution<float> distribution(0, 1);

    size_t npts, nd;
    uint32_t npts_u32, nd_u32;
    uint32_t num_sampled_pts_u32 = 0;
    uint32_t one_const = 1;

    base_reader.read((char *)&npts_u32, sizeof(uint32_t));
    base_reader.read((char *)&nd_u32, sizeof(uint32_t));
    diskann::cout << "Loading base " << base_file << ". #points: " << npts_u32 << ". #dim: " << nd_u32 << "."
                  << std::endl;
    sample_writer.write((char *)&num_sampled_pts_u32, sizeof(uint32_t));
    sample_writer.write((char *)&nd_u32, sizeof(uint32_t));
    sample_id_writer.write((char *)&num_sampled_pts_u32, sizeof(uint32_t));
    sample_id_writer.write((char *)&one_const, sizeof(uint32_t));

    npts = npts_u32;
    nd = nd_u32;
    std::unique_ptr<T[]> cur_row = std::make_unique<T[]>(nd);

    for (size_t i = 0; i < npts; i++)
    {
        base_reader.read((char *)cur_row.get(), sizeof(T) * nd);
        float sample = distribution(generator);
        if (sample < sampling_rate)
        {
            sample_writer.write((char *)cur_row.get(), sizeof(T) * nd);
            uint32_t cur_i_u32 = (uint32_t)i;
            sample_id_writer.write((char *)&cur_i_u32, sizeof(uint32_t));
            num_sampled_pts_u32++;
        }
    }
    sample_writer.seekp(0, std::ios::beg);
    sample_writer.write((char *)&num_sampled_pts_u32, sizeof(uint32_t));
    sample_id_writer.seekp(0, std::ios::beg);
    sample_id_writer.write((char *)&num_sampled_pts_u32, sizeof(uint32_t));
    sample_writer.close();
    sample_id_writer.close();
    diskann::cout << "Wrote " << num_sampled_pts_u32 << " points to sample file: " << output_prefix + "_data.bin"
                  << std::endl;
}

// streams data from the file, and samples each vector with probability p_val
// and returns a matrix of size slice_size* ndims as floating point type.
// the slice_size and ndims are set inside the function.

/***********************************
 * Reimplement using gen_random_slice(const T* inputdata,...)
 ************************************/

template <typename T>
void gen_random_slice(const std::string data_file, double p_val, float *&sampled_data, size_t &slice_size,
                      size_t &ndims)
{
    size_t npts;
    uint32_t npts32, ndims32;
    std::vector<std::vector<float>> sampled_vectors;

    // amount to read in one shot
    size_t read_blk_size = 64 * 1024 * 1024;
    // create cached reader + writer
    cached_ifstream base_reader(diskann::ensure_local_path(data_file), read_blk_size);

    // metadata: npts, ndims
    base_reader.read((char *)&npts32, sizeof(uint32_t));
    base_reader.read((char *)&ndims32, sizeof(uint32_t));
    npts = npts32;
    ndims = ndims32;

    std::unique_ptr<T[]> cur_vector_T = std::make_unique<T[]>(ndims);
    p_val = p_val < 1 ? p_val : 1;

    std::mt19937 generator(42u);
    std::uniform_real_distribution<float> distribution(0, 1);

    for (size_t i = 0; i < npts; i++)
    {
        base_reader.read((char *)cur_vector_T.get(), ndims * sizeof(T));
        float rnd_val = distribution(generator);
        if (rnd_val < p_val)
        {
            std::vector<float> cur_vector_float;
            for (size_t d = 0; d < ndims; d++)
                cur_vector_float.push_back(cur_vector_T[d]);
            sampled_vectors.push_back(cur_vector_float);
        }
    }
    slice_size = sampled_vectors.size();
    sampled_data = new float[slice_size * ndims];
    for (size_t i = 0; i < slice_size; i++)
    {
        for (size_t j = 0; j < ndims; j++)
        {
            sampled_data[i * ndims + j] = sampled_vectors[i][j];
        }
    }
}

// Samples from the matrix inputdata using the supplied deterministic seed.
// Keeping the seed explicit here allows callers that need independent samples
// to use different random streams.
template <typename T>
static void gen_random_slice_with_seed(const T *inputdata, size_t npts, size_t ndims, double p_val,
                                       float *&sampled_data, size_t &slice_size, uint32_t random_seed)
{
    std::vector<std::vector<float>> sampled_vectors;
    const T *cur_vector_T;

    p_val = p_val < 1 ? p_val : 1;

    std::mt19937 generator(random_seed);
    std::uniform_real_distribution<float> distribution(0, 1);

    for (size_t i = 0; i < npts; i++)
    {
        cur_vector_T = inputdata + ndims * i;
        float rnd_val = distribution(generator);
        if (rnd_val < p_val)
        {
            std::vector<float> cur_vector_float;
            for (size_t d = 0; d < ndims; d++)
                cur_vector_float.push_back(cur_vector_T[d]);
            sampled_vectors.push_back(cur_vector_float);
        }
    }
    slice_size = sampled_vectors.size();
    sampled_data = new float[slice_size * ndims];
    for (size_t i = 0; i < slice_size; i++)
    {
        for (size_t j = 0; j < ndims; j++)
        {
            sampled_data[i * ndims + j] = sampled_vectors[i][j];
        }
    }
}

// Same as above, but uses the historical seed for reproducibility.
template <typename T>
void gen_random_slice(const T *inputdata, size_t npts, size_t ndims, double p_val, float *&sampled_data,
                      size_t &slice_size)
{
    gen_random_slice_with_seed<T>(inputdata, npts, ndims, p_val, sampled_data, slice_size, 42u);
}

// Samples the mmaped prefix represented by data_file with an explicit seed.
template <typename T>
static void gen_random_slice_with_seed(const diskann::fbin_file_t &data_file, double p_val, float *&sampled_data,
                                       size_t &slice_size, size_t &ndims, uint32_t random_seed)
{
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    gen_random_slice_with_seed<T>(mmaped_data_file.buf_as<T>(), data_file.num_points, data_file.dim, p_val,
                                  sampled_data, slice_size, random_seed);
    ndims = data_file.dim;
}

// Same as the file-path overload, but takes a high-level fbin_file_t and
// honors data_file.num_points (which may be < num_points_total_). Uses the
// historical seed for callers that require reproducible sampling.
template <typename T>
void gen_random_slice(const diskann::fbin_file_t &data_file, double p_val, float *&sampled_data, size_t &slice_size,
                      size_t &ndims)
{
    gen_random_slice_with_seed<T>(data_file, p_val, sampled_data, slice_size, ndims, 42u);
}

int estimate_cluster_sizes(float *test_data_float, size_t num_test, float *pivots, const size_t num_centers,
                           const size_t test_dim, const size_t k_base, std::vector<size_t> &cluster_sizes)
{
    cluster_sizes.clear();

    size_t *shard_counts = new size_t[num_centers];

    for (size_t i = 0; i < num_centers; i++)
    {
        shard_counts[i] = 0;
    }

    size_t block_size = num_test <= BLOCK_SIZE ? num_test : BLOCK_SIZE;
    uint32_t *block_closest_centers = new uint32_t[block_size * k_base];
    float *block_data_float;

    size_t num_blocks = DIV_ROUND_UP(num_test, block_size);

    for (size_t block = 0; block < num_blocks; block++)
    {
        size_t start_id = block * block_size;
        size_t end_id = (std::min)((block + 1) * block_size, num_test);
        size_t cur_blk_size = end_id - start_id;

        block_data_float = test_data_float + start_id * test_dim;

        math_utils::compute_closest_centers(block_data_float, cur_blk_size, test_dim, pivots, num_centers, k_base,
                                            block_closest_centers);

        for (size_t p = 0; p < cur_blk_size; p++)
        {
            for (size_t p1 = 0; p1 < k_base; p1++)
            {
                size_t shard_id = block_closest_centers[p * k_base + p1];
                shard_counts[shard_id]++;
            }
        }
    }

    diskann::cout << "Estimated cluster sizes: ";
    for (size_t i = 0; i < num_centers; i++)
    {
        uint32_t cur_shard_count = (uint32_t)shard_counts[i];
        cluster_sizes.push_back((size_t)cur_shard_count);
        diskann::cout << cur_shard_count << " ";
    }
    diskann::cout << std::endl;
    delete[] shard_counts;
    delete[] block_closest_centers;
    return 0;
}

template <typename T>
int shard_data_into_clusters(const std::string data_file, float *pivots, const size_t num_centers, const size_t dim,
                             const size_t k_base, std::string prefix_path)
{
    size_t read_blk_size = 64 * 1024 * 1024;
    //  uint64_t write_blk_size = 64 * 1024 * 1024;
    // create cached reader + writer
    cached_ifstream base_reader(diskann::ensure_local_path(data_file), read_blk_size);
    uint32_t npts32;
    uint32_t basedim32;
    base_reader.read((char *)&npts32, sizeof(uint32_t));
    base_reader.read((char *)&basedim32, sizeof(uint32_t));
    size_t num_points = npts32;
    if (basedim32 != dim)
    {
        diskann::cout << "Error. dimensions dont match for train set and base set" << std::endl;
        return -1;
    }

    std::unique_ptr<size_t[]> shard_counts = std::make_unique<size_t[]>(num_centers);
    std::vector<std::ofstream> shard_data_writer(num_centers);
    std::vector<std::ofstream> shard_idmap_writer(num_centers);
    uint32_t dummy_size = 0;
    uint32_t const_one = 1;

    for (size_t i = 0; i < num_centers; i++)
    {
        std::string data_filename = prefix_path + "_subshard-" + std::to_string(i) + ".bin";
        std::string idmap_filename = prefix_path + "_subshard-" + std::to_string(i) + "_ids_uint32.bin";
        shard_data_writer[i] = std::ofstream(data_filename.c_str(), std::ios::binary);
        shard_idmap_writer[i] = std::ofstream(idmap_filename.c_str(), std::ios::binary);
        shard_data_writer[i].write((char *)&dummy_size, sizeof(uint32_t));
        shard_data_writer[i].write((char *)&basedim32, sizeof(uint32_t));
        shard_idmap_writer[i].write((char *)&dummy_size, sizeof(uint32_t));
        shard_idmap_writer[i].write((char *)&const_one, sizeof(uint32_t));
        shard_counts[i] = 0;
    }

    size_t block_size = num_points <= BLOCK_SIZE ? num_points : BLOCK_SIZE;
    std::unique_ptr<uint32_t[]> block_closest_centers = std::make_unique<uint32_t[]>(block_size * k_base);
    std::unique_ptr<T[]> block_data_T = std::make_unique<T[]>(block_size * dim);
    std::unique_ptr<float[]> block_data_float = std::make_unique<float[]>(block_size * dim);

    size_t num_blocks = DIV_ROUND_UP(num_points, block_size);

    for (size_t block = 0; block < num_blocks; block++)
    {
        size_t start_id = block * block_size;
        size_t end_id = (std::min)((block + 1) * block_size, num_points);
        size_t cur_blk_size = end_id - start_id;

        base_reader.read((char *)block_data_T.get(), sizeof(T) * (cur_blk_size * dim));
        diskann::convert_types<T, float>(block_data_T.get(), block_data_float.get(), cur_blk_size, dim);

        math_utils::compute_closest_centers(block_data_float.get(), cur_blk_size, dim, pivots, num_centers, k_base,
                                            block_closest_centers.get());

        for (size_t p = 0; p < cur_blk_size; p++)
        {
            for (size_t p1 = 0; p1 < k_base; p1++)
            {
                size_t shard_id = block_closest_centers[p * k_base + p1];
                uint32_t original_point_map_id = (uint32_t)(start_id + p);
                shard_data_writer[shard_id].write((char *)(block_data_T.get() + p * dim), sizeof(T) * dim);
                shard_idmap_writer[shard_id].write((char *)&original_point_map_id, sizeof(uint32_t));
                shard_counts[shard_id]++;
            }
        }
    }

    size_t total_count = 0;
    diskann::cout << "Actual shard sizes: " << std::flush;
    for (size_t i = 0; i < num_centers; i++)
    {
        uint32_t cur_shard_count = (uint32_t)shard_counts[i];
        total_count += cur_shard_count;
        diskann::cout << cur_shard_count << " ";
        shard_data_writer[i].seekp(0);
        shard_data_writer[i].write((char *)&cur_shard_count, sizeof(uint32_t));
        shard_data_writer[i].close();
        shard_idmap_writer[i].seekp(0);
        shard_idmap_writer[i].write((char *)&cur_shard_count, sizeof(uint32_t));
        shard_idmap_writer[i].close();
    }

    diskann::cout << "\n Partitioned " << num_points << " with replication factor " << k_base << " to get "
                  << total_count << " points across " << num_centers << " shards " << std::endl;
    return 0;
}

// useful for partitioning large dataset. we first generate only the IDS for
// each shard, and retrieve the actual vectors on demand.
template <typename T>
int shard_data_into_clusters_only_ids(const std::string data_file, float *pivots, const size_t num_centers,
                                      const size_t dim, const size_t k_base, std::string prefix_path)
{
    // Construct a full-file fbin_file_t (num_points == num_points_total_) and
    // delegate to the fbin-based core overload, which is the single source of
    // truth for the partitioning body.
    return shard_data_into_clusters_only_ids<T>(diskann::fbin_file_t{data_file}, pivots, num_centers, dim, k_base,
                                                prefix_path);
}

// Same as the file-path overload above, but takes a high-level fbin_file_t and
// honors data_file.num_points (which may be < num_points_total_). Only the
// first data_file.num_points vectors are assigned to clusters so that the
// partitioning matches the (possibly partial) base set the caller is using.
template <typename T>
int shard_data_into_clusters_only_ids(const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers,
                                       const size_t dim, const size_t k_base, std::string prefix_path)
{
    size_t read_blk_size = 64 * 1024 * 1024;
    // open_cached_ifstream reads & skips the (npts, dim) header and positions
    // the reader at the start of the data block.
    auto base_reader_ptr = diskann::open_cached_ifstream(data_file, read_blk_size);
    cached_ifstream &base_reader = *base_reader_ptr;
    size_t num_points = data_file.num_points;
    if (data_file.dim != dim)
    {
        diskann::cout << "Error. dimensions dont match for train set and base set" << std::endl;
        return -1;
    }

    std::unique_ptr<size_t[]> shard_counts = std::make_unique<size_t[]>(num_centers);

    std::vector<std::vector<uint32_t>> shard_id_buffers(num_centers);
    // Every base point appears in k_base shards, so reserve up front to avoid
    // repeated reallocations.
    const size_t reserve_per_shard = (num_points * k_base) / num_centers;
    for (size_t i = 0; i < num_centers; i++)
    {
        shard_id_buffers[i].reserve(reserve_per_shard);
        shard_counts[i] = 0;
    }

    size_t block_size = num_points <= BLOCK_SIZE ? num_points : BLOCK_SIZE;
    std::unique_ptr<uint32_t[]> block_closest_centers = std::make_unique<uint32_t[]>(block_size * k_base);
    std::unique_ptr<T[]> block_data_T = std::make_unique<T[]>(block_size * dim);
    std::unique_ptr<float[]> block_data_float = std::make_unique<float[]>(block_size * dim);

    size_t num_blocks = DIV_ROUND_UP(num_points, block_size);

    for (size_t block = 0; block < num_blocks; block++)
    {
        size_t start_id = block * block_size;
        size_t end_id = (std::min)((block + 1) * block_size, num_points);
        size_t cur_blk_size = end_id - start_id;

        base_reader.read((char *)block_data_T.get(), sizeof(T) * (cur_blk_size * dim));
        diskann::convert_types<T, float>(block_data_T.get(), block_data_float.get(), cur_blk_size, dim);

        math_utils::compute_closest_centers(block_data_float.get(), cur_blk_size, dim, pivots, num_centers, k_base,
                                            block_closest_centers.get());

        for (size_t p = 0; p < cur_blk_size; p++)
        {
            for (size_t p1 = 0; p1 < k_base; p1++)
            {
                size_t shard_id = block_closest_centers[p * k_base + p1];
                uint32_t original_point_map_id = (uint32_t)(start_id + p);
                shard_id_buffers[shard_id].push_back(original_point_map_id);
                shard_counts[shard_id]++;
            }
        }
    }

    size_t total_count = 0;
    diskann::cout << "Actual shard sizes: " << std::flush;
    for (size_t i = 0; i < num_centers; i++)
    {
        uint32_t cur_shard_count = (uint32_t)shard_counts[i];
        total_count += cur_shard_count;
        diskann::cout << cur_shard_count << " ";

        std::string idmap_filename = prefix_path + "_subshard-" + std::to_string(i) + "_ids_uint32.bin";
        // save_bin writes the (npts, ndims) header followed by the payload,
        // matching the on-disk layout previously produced via streaming +
        // seekp. ndims is 1 because each id is a single uint32_t.
        diskann::save_bin<uint32_t>(idmap_filename, shard_id_buffers[i].data(), cur_shard_count, 1);
    }

    diskann::cout << "\n Partitioned " << num_points << " with replication factor " << k_base << " to get "
                  << total_count << " points across " << num_centers << " shards " << std::endl;
    return 0;
}

template <typename T>
int retrieve_shard_data_from_ids(const std::string data_file, std::string idmap_filename, std::string data_filename)
{
    // Construct a full-file fbin_file_t (num_points == num_points_total_) and
    // delegate to the fbin-based core overload, which is the single source of
    // truth for the retrieval body.
    return retrieve_shard_data_from_ids<T>(diskann::fbin_file_t{data_file}, idmap_filename, data_filename);
}

// Same as the file-path overload above, but takes a high-level fbin_file_t and
// honors data_file.num_points (which may be < num_points_total_). Only iterates
// over the first data_file.num_points vectors when matching shard ids. Since
// shard ids are produced by shard_data_into_clusters_only_ids over the same
// limited point set, every shard id is < data_file.num_points.
template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_impl(const diskann::fbin_file_t &data_file, const std::string &idmap_filename,
                                           Consumer &&consume)
{
    constexpr size_t read_blk_size = 64 * 1024 * 1024;
    // open_cached_ifstream reads and skips the (npts, dim) header.
    auto base_reader_ptr = diskann::open_cached_ifstream(data_file, read_blk_size);
    cached_ifstream &base_reader = *base_reader_ptr;
    const size_t num_points = data_file.num_points;
    const size_t dim = data_file.dim;

    uint32_t *raw_shard_ids = nullptr;
    uint64_t shard_size = 0, id_dim = 0;
    diskann::load_bin<uint32_t>(idmap_filename, raw_shard_ids, shard_size, id_dim);
    std::unique_ptr<uint32_t[]> shard_ids(raw_shard_ids);
    if (id_dim != 1)
        throw diskann::ANNException("Shard id map must have dimension 1", -1, __FUNCSIG__, __FILE__, __LINE__);

    uint64_t cur_pos = 0;
    uint32_t num_written = 0;
    std::cout << "Shard has " << shard_size << " points" << std::endl;

    if (num_points == 0)
        return 0;
    const size_t block_size = num_points <= BLOCK_SIZE ? num_points : BLOCK_SIZE;
    std::unique_ptr<T[]> block_data_T = std::make_unique<T[]>(block_size * dim);
    const size_t num_blocks = DIV_ROUND_UP(num_points, block_size);

    for (size_t block = 0; block < num_blocks; block++)
    {
        const size_t start_id = block * block_size;
        const size_t end_id = (std::min)((block + 1) * block_size, num_points);
        const size_t cur_blk_size = end_id - start_id;
        base_reader.read((char *)block_data_T.get(), sizeof(T) * cur_blk_size * dim);

        for (size_t p = 0; p < cur_blk_size && cur_pos < shard_size; p++)
        {
            const uint32_t original_point_map_id = (uint32_t)(start_id + p);
            if (original_point_map_id == shard_ids[cur_pos])
            {
                consume(num_written, block_data_T.get() + p * dim);
                ++cur_pos;
                ++num_written;
            }
        }
        if (cur_pos == shard_size)
            break;
    }

    if (cur_pos != shard_size)
        throw diskann::ANNException("Shard id map contains ids outside the base-file range", -1, __FUNCSIG__,
                                   __FILE__, __LINE__);
    return num_written;
}

template <typename T>
int retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                 std::string data_filename)
{
    uint32_t num_written = 0;
    const uint32_t basedim32 = (uint32_t)data_file.dim;
    std::ofstream shard_data_writer(data_filename.c_str(), std::ios::binary);
    shard_data_writer.write((char *)&num_written, sizeof(uint32_t));
    shard_data_writer.write((char *)&basedim32, sizeof(uint32_t));

    num_written = retrieve_shard_data_from_ids_impl<T>(
        data_file, idmap_filename,
        [&](uint32_t, const T *vector) { shard_data_writer.write((const char *)vector, sizeof(T) * data_file.dim); });

    diskann::cout << "Written file with " << num_written << " points" << std::endl;
    shard_data_writer.seekp(0);
    shard_data_writer.write((char *)&num_written, sizeof(uint32_t));
    return 0;
}

// Populate a caller-defined destination from a shard id map without scanning
// the complete base file. This is shared by Index and contiguous-buffer
// destinations so both retain the sparse mmap access pattern needed by remote
// storage.
template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_mmap_impl(const diskann::fbin_file_t &data_file,
                                                const std::string &idmap_filename, Consumer &&consume)
{
    uint32_t *raw_shard_ids = nullptr;
    uint64_t shard_size = 0, id_dim = 0;
    diskann::load_bin<uint32_t>(idmap_filename, raw_shard_ids, shard_size, id_dim);
    std::unique_ptr<uint32_t[]> shard_ids(raw_shard_ids);
    if (id_dim != 1)
        throw diskann::ANNException("Shard id map must have dimension 1", -1, __FUNCSIG__, __FILE__, __LINE__);
    if (shard_size > std::numeric_limits<uint32_t>::max())
        throw diskann::ANNException("Shard is too large for uint32 locations", -1, __FUNCSIG__, __FILE__, __LINE__);
    if (shard_size == 0)
        throw diskann::ANNException("Shard is empty", -1, __FUNCSIG__, __FILE__, __LINE__);

    // Validate before entering the OpenMP region so errors are reported as
    // normal exceptions rather than escaping a worker thread. Shards are
    // emitted in increasing point-id order, which preserves mmap locality.
    for (uint64_t i = 0; i < shard_size; ++i)
    {
        if (shard_ids[i] >= data_file.num_points)
            throw diskann::ANNException("Shard id map contains ids outside the base-file range", -1, __FUNCSIG__,
                                        __FILE__, __LINE__);
        if (i != 0 && shard_ids[i] <= shard_ids[i - 1])
            throw diskann::ANNException("Shard id map must contain strictly increasing ids", -1, __FUNCSIG__,
                                        __FILE__, __LINE__);
    }

    // Avoid sequentially reading the complete base file for each shard. On
    // network-backed storage this faults only the pages containing selected
    // vectors and permits several outstanding reads.
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    mmaped_data_file.advise_random_access();
    const T *base = mmaped_data_file.buf_as<T>();
    const size_t dim = data_file.dim;

    constexpr uint64_t chunks_per_configured_thread = 100;
    constexpr uint64_t io_thread_multiplier = 8;
    const int configured_threads = (std::max)(1, omp_get_max_threads());
    const uint64_t requested_io_threads = static_cast<uint64_t>(configured_threads) * io_thread_multiplier;
    const uint64_t io_thread_limit = std::min(requested_io_threads, 256ul);
    const int io_threads = static_cast<int>(std::min(shard_size, io_thread_limit));
    const uint64_t target_chunks = chunks_per_configured_thread * io_threads;
    const int64_t chunk_size = static_cast<int64_t>(1 + (shard_size - 1) / target_chunks);

#pragma omp parallel for num_threads(io_threads) schedule(dynamic, chunk_size)
    for (int64_t i = 0; i < static_cast<int64_t>(shard_size); ++i)
        consume(static_cast<uint32_t>(i), base + static_cast<size_t>(shard_ids[i]) * dim);

    return static_cast<uint32_t>(shard_size);
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      T *shard_data)
{
    if (shard_data == nullptr)
        throw diskann::ANNException("Shard data buffer must not be null", -1, __FUNCSIG__, __FILE__, __LINE__);

    const uint32_t num_written = retrieve_shard_data_from_ids_mmap_impl<T>(
        data_file, idmap_filename, [&](uint32_t i, const T *vector) {
            std::memcpy(shard_data + static_cast<size_t>(i) * data_file.dim, vector, sizeof(T) * data_file.dim);
        });
    diskann::cout << "Populated shard buffer with " << num_written << " points" << std::endl;
    return num_written;
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      diskann::Index<T, uint32_t, uint32_t> &index)
{
    const uint32_t num_written = retrieve_shard_data_from_ids_mmap_impl<T>(
        data_file, idmap_filename,
        [&](uint32_t i, const T *vector) { index.set_vector(i, vector); });
    diskann::cout << "Populated index with " << num_written << " points" << std::endl;
    return num_written;
}

// partitions a large base file into many shards using k-means hueristic
// on a random sample generated using sampling_rate probability. After this, it
// assignes each base point to the closest k_base nearest centers and creates
// the shards.
// The total number of points across all shards will be k_base * num_points.

template <typename T>
int partition(const std::string data_file, const float sampling_rate, size_t num_parts, size_t max_k_means_reps,
              const std::string prefix_path, size_t k_base)
{
    size_t train_dim;
    size_t num_train;
    float *train_data_float;

    gen_random_slice<T>(data_file, sampling_rate, train_data_float, num_train, train_dim);

    float *pivot_data;

    std::string cur_file = std::string(prefix_path);
    std::string output_file;

    // kmeans_partitioning on training data

    //  cur_file = cur_file + "_kmeans_partitioning-" +
    //  std::to_string(num_parts);
    output_file = cur_file + "_centroids.bin";

    pivot_data = new float[num_parts * train_dim];

    // Process Global k-means for kmeans_partitioning Step
    diskann::cout << "Processing global k-means (kmeans_partitioning Step)" << std::endl;
    kmeans::kmeanspp_selecting_pivots(train_data_float, num_train, train_dim, pivot_data, num_parts);

    kmeans::run_lloyds(train_data_float, num_train, train_dim, pivot_data, num_parts, max_k_means_reps, NULL, NULL);

    diskann::cout << "Saving global k-center pivots" << std::endl;
    diskann::save_bin<float>(output_file.c_str(), pivot_data, (size_t)num_parts, train_dim);

    // now pivots are ready. need to stream base points and assign them to
    // closest clusters.

    shard_data_into_clusters<T>(data_file, pivot_data, num_parts, train_dim, k_base, prefix_path);
    delete[] pivot_data;
    delete[] train_data_float;
    return 0;
}

template <typename T>
int partition_with_ram_budget(const std::string data_file, const double sampling_rate, double ram_budget,
                              size_t graph_degree, const std::string prefix_path, size_t k_base,
                              const diskann::disk_builder_extra_opts_t& extra_opts)
{
    // Construct a full-file fbin_file_t (num_points == num_points_total_) and
    // delegate to the fbin-based core overload, which is the single source of
    // truth for the partitioning body.
    return partition_with_ram_budget<T>(diskann::fbin_file_t{data_file}, sampling_rate, ram_budget, graph_degree,
                                        prefix_path, k_base, extra_opts);
}

// Same as the file-path overload above, but takes the high-level fbin_file_t
// abstraction and honors data_file.num_points. The caller estimates the RAM
// budget based on data_file.num_points, so the partitioning must operate on
// the same limited point set (sampling, clustering and id-assignment all use
// only the first data_file.num_points vectors).
template <typename T>
int partition_with_ram_budget(const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget,
                              size_t graph_degree, const std::string prefix_path, size_t k_base,
                              const diskann::disk_builder_extra_opts_t& extra_opts)
{
    size_t train_dim;
    size_t num_train;
    float *train_data_float;
    size_t max_k_means_reps = 10;

    int num_parts = 3;
    bool fit_in_ram = false;

    // Use independent deterministic streams: the test sample is used to
    // estimate shard sizes and must not duplicate the k-means training set.
    gen_random_slice_with_seed<T>(data_file, sampling_rate, train_data_float, num_train, train_dim, 42u);

    size_t test_dim;
    size_t num_test;
    float *test_data_float;
    gen_random_slice_with_seed<T>(data_file, sampling_rate, test_data_float, num_test, test_dim, 43u);

    float *pivot_data = nullptr;

    std::string cur_file = std::string(prefix_path);
    std::string output_file;

    output_file = cur_file + "_centroids.bin";

    while (!fit_in_ram)
    {
        fit_in_ram = true;

        double max_ram_usage = 0;
        bool shards_fit_in_gpu_memory = true;
        size_t largest_failing_shard = 0;
        diskann::index_memory_usage_t largest_failing_usage;
        if (pivot_data != nullptr)
            delete[] pivot_data;

        pivot_data = new float[num_parts * train_dim];
        // Process Global k-means for kmeans_partitioning Step
        diskann::cout << "Processing global k-means (kmeans_partitioning Step)" << std::endl;
        kmeans::kmeanspp_selecting_pivots(train_data_float, num_train, train_dim, pivot_data, num_parts);

        kmeans::run_lloyds(train_data_float, num_train, train_dim, pivot_data, num_parts, max_k_means_reps, NULL, NULL);

        // now pivots are ready. need to stream base points and assign them to
        // closest clusters.

        std::vector<size_t> cluster_sizes;
        estimate_cluster_sizes(test_data_float, num_test, pivot_data, num_parts, train_dim, k_base, cluster_sizes);

        for (auto &p : cluster_sizes)
        {
            // to account for the fact that p is the size of the shard over the
            // testing sample.
            p = (uint64_t)(p / sampling_rate);
            const auto shard_memory = diskann::estimate_index_memory_usage(
                extra_opts, p, static_cast<uint32_t>(train_dim), sizeof(T), static_cast<uint32_t>(graph_degree));
            if (shard_memory.host_ram_bytes > max_ram_usage)
                max_ram_usage = shard_memory.host_ram_bytes;
            const bool shard_fits_gpu = shard_memory.fits_in_device_memory();
            shards_fit_in_gpu_memory = shards_fit_in_gpu_memory && shard_fits_gpu;
            if (!shard_fits_gpu && p > largest_failing_shard) {
                largest_failing_shard = p;
                largest_failing_usage = shard_memory;
            }
        }
        diskann::cout << "With " << num_parts
                      << " parts, max estimated RAM usage: " << max_ram_usage / (1024 * 1024 * 1024)
                      << "GB, budget given is " << ram_budget << std::endl;
        if (max_ram_usage > 1024 * 1024 * 1024 * ram_budget || !shards_fit_in_gpu_memory)
        {
            if (!shards_fit_in_gpu_memory) {
                diskann::cout << "Largest failing shard has " << largest_failing_shard
                              << " vectors; increasing partitions" << std::endl;
                largest_failing_usage.log_device_memory_plan("CAGRA memory plan:");
            }
            fit_in_ram = false;
            num_parts += 2;
        }
    }

    diskann::cout << "Saving global k-center pivots" << std::endl;
    diskann::save_bin<float>(output_file, pivot_data, (size_t)num_parts, train_dim);

    shard_data_into_clusters_only_ids<T>(data_file, pivot_data, num_parts, train_dim, k_base, prefix_path);
    delete[] pivot_data;
    delete[] train_data_float;
    delete[] test_data_float;
    return num_parts;
}

// Instantations of supported templates

template void DISKANN_DLLEXPORT gen_random_slice<int8_t>(const std::string base_file, const std::string output_prefix,
                                                         double sampling_rate);
template void DISKANN_DLLEXPORT gen_random_slice<uint8_t>(const std::string base_file, const std::string output_prefix,
                                                          double sampling_rate);
template void DISKANN_DLLEXPORT gen_random_slice<float>(const std::string base_file, const std::string output_prefix,
                                                        double sampling_rate);
template void DISKANN_DLLEXPORT gen_random_slice<diskann::float16_t>(const std::string base_file, const std::string output_prefix,
                                                        double sampling_rate);

template void DISKANN_DLLEXPORT gen_random_slice<float>(const float *inputdata, size_t npts, size_t ndims, double p_val,
                                                        float *&sampled_data, size_t &slice_size);
template void DISKANN_DLLEXPORT gen_random_slice<uint8_t>(const uint8_t *inputdata, size_t npts, size_t ndims,
                                                          double p_val, float *&sampled_data, size_t &slice_size);
template void DISKANN_DLLEXPORT gen_random_slice<int8_t>(const int8_t *inputdata, size_t npts, size_t ndims,
                                                         double p_val, float *&sampled_data, size_t &slice_size);

template void DISKANN_DLLEXPORT gen_random_slice<float>(const std::string data_file, double p_val, float *&sampled_data,
                                                        size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<uint8_t>(const std::string data_file, double p_val,
                                                          float *&sampled_data, size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<int8_t>(const std::string data_file, double p_val,
                                                         float *&sampled_data, size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<diskann::float16_t>(const std::string data_file, double p_val,
                                                         float *&sampled_data, size_t &slice_size, size_t &ndims);
 // 1600 line

template void DISKANN_DLLEXPORT gen_random_slice<int8_t>(const diskann::fbin_file_t &data_file, double p_val,
                                                       float *&sampled_data, size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<uint8_t>(const diskann::fbin_file_t &data_file, double p_val,
                                                        float *&sampled_data, size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<float>(const diskann::fbin_file_t &data_file, double p_val,
                                                      float *&sampled_data, size_t &slice_size, size_t &ndims);
template void DISKANN_DLLEXPORT gen_random_slice<diskann::float16_t>(const diskann::fbin_file_t &data_file, double p_val,
                                                        float *&sampled_data, size_t &slice_size, size_t &ndims);

template DISKANN_DLLEXPORT int partition<int8_t>(const std::string data_file, const float sampling_rate,
                                                 size_t num_centers, size_t max_k_means_reps,
                                                 const std::string prefix_path, size_t k_base);
template DISKANN_DLLEXPORT int partition<uint8_t>(const std::string data_file, const float sampling_rate,
                                                  size_t num_centers, size_t max_k_means_reps,
                                                  const std::string prefix_path, size_t k_base);
template DISKANN_DLLEXPORT int partition<float>(const std::string data_file, const float sampling_rate,
                                                size_t num_centers, size_t max_k_means_reps,
                                                const std::string prefix_path, size_t k_base);

template DISKANN_DLLEXPORT int partition_with_ram_budget<int8_t>(
    const std::string data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<uint8_t>(
    const std::string data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<float>(
    const std::string data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<diskann::float16_t>(
    const std::string data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);

template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<float>(const std::string data_file,
                                                                   std::string idmap_filename,
                                                                   std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<uint8_t>(const std::string data_file,
                                                                     std::string idmap_filename,
                                                                     std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<int8_t>(const std::string data_file,
                                                                    std::string idmap_filename,
                                                                    std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<diskann::float16_t>(const std::string data_file,
                                                                    std::string idmap_filename,
                                                                    std::string data_filename);

template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<float>(const diskann::fbin_file_t &data_file,
                                                                   std::string idmap_filename,
                                                                   std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<uint8_t>(const diskann::fbin_file_t &data_file,
                                                                     std::string idmap_filename,
                                                                     std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<int8_t>(const diskann::fbin_file_t &data_file,
                                                                    std::string idmap_filename,
                                                                    std::string data_filename);
template DISKANN_DLLEXPORT int retrieve_shard_data_from_ids<diskann::float16_t>(const diskann::fbin_file_t &data_file,
                                                                    std::string idmap_filename,
                                                                    std::string data_filename);

#define INSTANTIATE_BUFFER_SHARD_RETRIEVAL(T)                                                                           \
    template DISKANN_DLLEXPORT uint32_t retrieve_shard_data_from_ids<T>(                                                \
        const diskann::fbin_file_t &, std::string, T *)
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(float);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(uint8_t);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(int8_t);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(diskann::float16_t);
#undef INSTANTIATE_BUFFER_SHARD_RETRIEVAL

#define INSTANTIATE_INDEX_SHARD_RETRIEVAL(T)                                                                            \
    template DISKANN_DLLEXPORT uint32_t retrieve_shard_data_from_ids<T>(                                                \
        const diskann::fbin_file_t &, std::string, diskann::Index<T, uint32_t, uint32_t> &)
INSTANTIATE_INDEX_SHARD_RETRIEVAL(float);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(uint8_t);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(int8_t);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(diskann::float16_t);
#undef INSTANTIATE_INDEX_SHARD_RETRIEVAL

template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<int8_t>(const diskann::fbin_file_t &data_file, float *pivots,
                                                                            const size_t num_centers, const size_t dim,
                                                                            const size_t k_base, std::string prefix_path);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<uint8_t>(const diskann::fbin_file_t &data_file, float *pivots,
                                                                             const size_t num_centers, const size_t dim,
                                                                             const size_t k_base, std::string prefix_path);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<float>(const diskann::fbin_file_t &data_file, float *pivots,
                                                                           const size_t num_centers, const size_t dim,
                                                                           const size_t k_base, std::string prefix_path);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<diskann::float16_t>(const diskann::fbin_file_t &data_file,
                                                                                      float *pivots, const size_t num_centers,
                                                                                      const size_t dim, const size_t k_base,
                                                                                      std::string prefix_path);

template DISKANN_DLLEXPORT int partition_with_ram_budget<int8_t>(
    const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<uint8_t>(
    const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<float>(
    const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
template DISKANN_DLLEXPORT int partition_with_ram_budget<diskann::float16_t>(
    const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget, size_t graph_degree,
    const std::string prefix_path, size_t k_base, const diskann::disk_builder_extra_opts_t&);
