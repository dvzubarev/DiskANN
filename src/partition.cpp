// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifndef _WINDOWS
#include <fcntl.h>
#include <unistd.h>
#endif

#include <omp.h>
#include "tsl/robin_map.h"
#include "tsl/robin_set.h"

#if defined(DISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS) && defined(DISKANN_BUILD)
#include "gperftools/malloc_extension.h"
#endif

#include "utils.h"
#include "math_utils.h"
#include "index.h"
#include "layout_vector_reader.h"
#include "parameters.h"
#include "memory_mapper.h"
#include "partition.h"
#include "faiss_gpu_utils.h"
#include "faiss_graph_builders.h"
#include "starters_utils.h"
#include "timer.h"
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
    mmaped_data_file.advise_random_access();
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

// Find additive center costs which make top-k nearest-center assignment balanced
// on a sample. cuVS balanced k-means balances labels while fitting, but its
// returned centroids are subsequently used with ordinary nearest-center
// prediction, which does not preserve that balance. These costs define a
// weighted Voronoi diagram that can be applied consistently to another sample
// and while streaming the full base set.
static std::vector<float> compute_balanced_center_biases(float *sample_data, size_t num_sample,
                                                          size_t dim, float *pivots, size_t num_centers,
                                                          size_t k_base)
{
    std::vector<float> biases(num_centers, 0.0f);
    if (num_sample == 0 || k_base == 0 || k_base >= num_centers)
        return biases;

    // Keep the temporary sample-to-center distance matrix bounded. One million
    // rows provide much better precision than is needed to distinguish 100M
    // point shards while using only 4 * num_centers MB for the matrix.
    constexpr size_t MAX_BALANCING_SAMPLE = 1000000;
    const size_t num_points = std::min(num_sample, MAX_BALANCING_SAMPLE);
    std::vector<float> point_norms(num_points);
    std::vector<float> center_norms(num_centers);
    std::vector<float> distances(num_points * num_centers);
    std::vector<uint32_t> ignored_assignments(num_points * k_base);
    math_utils::compute_vecs_l2sq(point_norms.data(), sample_data, num_points, dim);
    math_utils::compute_vecs_l2sq(center_norms.data(), pivots, num_centers, dim);
    math_utils::compute_closest_centers_in_block(sample_data, num_points, dim, pivots, num_centers,
                                                 point_norms.data(), center_norms.data(),
                                                 ignored_assignments.data(), distances.data(), k_base);

    const size_t ranks = k_base + 1;
    std::vector<float> ranked_scores(num_points * ranks);
    std::vector<uint32_t> ranked_centers(num_points * ranks);
    std::vector<size_t> counts(num_centers);
    std::vector<size_t> desired(num_centers, (num_points * k_base) / num_centers);
    for (size_t center = 0; center < (num_points * k_base) % num_centers; ++center)
        ++desired[center];

    auto rank_centers = [&]() {
        std::fill(counts.begin(), counts.end(), 0);
#pragma omp parallel for schedule(static, 8192)
        for (int64_t point = 0; point < static_cast<int64_t>(num_points); ++point)
        {
            float *best_scores = ranked_scores.data() + point * ranks;
            uint32_t *best_centers = ranked_centers.data() + point * ranks;
            std::fill_n(best_scores, ranks, std::numeric_limits<float>::max());
            for (size_t center = 0; center < num_centers; ++center)
            {
                const float score = distances[point * num_centers + center] + biases[center];
                if (score >= best_scores[k_base])
                    continue;
                size_t position = k_base;
                while (position > 0 && score < best_scores[position - 1])
                {
                    best_scores[position] = best_scores[position - 1];
                    best_centers[position] = best_centers[position - 1];
                    --position;
                }
                best_scores[position] = score;
                best_centers[position] = static_cast<uint32_t>(center);
            }
        }
        for (size_t point = 0; point < num_points; ++point)
            for (size_t rank = 0; rank < k_base; ++rank)
                ++counts[ranked_centers[point * ranks + rank]];
    };

    std::vector<float> thresholds(num_points);
    constexpr size_t MAX_ITERS = 40;
    constexpr float DAMPING = 0.5f;
    const size_t tolerance = std::max<size_t>(4, (num_points * k_base) / num_centers / 1000);
    size_t iteration = 0;
    for (; iteration < MAX_ITERS; ++iteration)
    {
        rank_centers();
        size_t max_error = 0;
        for (size_t center = 0; center < num_centers; ++center)
            max_error = std::max(max_error, counts[center] > desired[center]
                                                ? counts[center] - desired[center]
                                                : desired[center] - counts[center]);
        if (max_error <= tolerance)
            break;

        std::vector<float> new_biases(num_centers);
        // Holding all other center costs fixed, a point chooses `center` iff
        // its cost is below this threshold. The desired quantile is therefore
        // the exact coordinate-wise solution. Damping the simultaneous updates
        // prevents centers from swapping between over- and under-full states.
        for (size_t center = 0; center < num_centers; ++center)
        {
#pragma omp parallel for schedule(static, 8192)
            for (int64_t point = 0; point < static_cast<int64_t>(num_points); ++point)
            {
                const uint32_t *best_centers = ranked_centers.data() + point * ranks;
                bool selected = false;
                for (size_t rank = 0; rank < k_base; ++rank)
                    selected = selected || best_centers[rank] == center;
                const float competing_score = ranked_scores[point * ranks + (selected ? k_base : k_base - 1)];
                thresholds[point] = competing_score - distances[point * num_centers + center];
            }
            const size_t quantile = num_points - desired[center];
            std::nth_element(thresholds.begin(), thresholds.begin() + quantile, thresholds.end());
            new_biases[center] = thresholds[quantile];
        }
        const float mean_bias = std::accumulate(new_biases.begin(), new_biases.end(), 0.0f) / num_centers;
        for (size_t center = 0; center < num_centers; ++center)
            biases[center] = (1.0f - DAMPING) * biases[center] + DAMPING * (new_biases[center] - mean_bias);
    }

    rank_centers();
    diskann::cout << "Balanced assignment sample sizes after " << iteration << " iterations: ";
    for (size_t count : counts)
        diskann::cout << count << " ";
    diskann::cout << std::endl;
    return biases;
}

int estimate_cluster_sizes(float *test_data_float, size_t num_test, float *pivots, const size_t num_centers,
                           const size_t test_dim, const size_t k_base, std::vector<size_t> &cluster_sizes,
                           const float *center_biases)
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
                                            block_closest_centers, nullptr, nullptr, center_biases);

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
                                      const size_t dim, const size_t k_base, std::string prefix_path,
                                      const float *center_biases)
{
    // Construct a full-file fbin_file_t (num_points == num_points_total_) and
    // delegate to the fbin-based core overload, which is the single source of
    // truth for the partitioning body.
    return shard_data_into_clusters_only_ids<T>(diskann::fbin_file_t{data_file}, pivots, num_centers, dim, k_base,
                                                prefix_path, center_biases);
}

// Same as the file-path overload above, but takes a high-level fbin_file_t and
// honors data_file.num_points (which may be < num_points_total_). Only the
// first data_file.num_points vectors are assigned to clusters so that the
// partitioning matches the (possibly partial) base set the caller is using.
template <typename T>
int shard_data_into_clusters_only_ids(const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers,
                                       const size_t dim, const size_t k_base, std::string prefix_path,
                                       const float *center_biases)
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
                                            block_closest_centers.get(), nullptr, nullptr, center_biases);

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

struct shard_id_map_t
{
    std::unique_ptr<uint32_t[]> ids;
    uint64_t size;
};

shard_id_map_t load_shard_id_map(const diskann::fbin_file_t &data_file, const std::string &idmap_filename)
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

    // IDs are emitted in increasing point-id order. This preserves locality
    // for mmap and makes them ready for the sorted async gather path.
    for (uint64_t i = 0; i < shard_size; ++i)
    {
        if (shard_ids[i] >= data_file.num_points)
            throw diskann::ANNException("Shard id map contains ids outside the base-file range", -1, __FUNCSIG__,
                                        __FILE__, __LINE__);
        if (i != 0 && shard_ids[i] <= shard_ids[i - 1])
            throw diskann::ANNException("Shard id map must contain strictly increasing ids", -1, __FUNCSIG__,
                                        __FILE__, __LINE__);
    }
    return {std::move(shard_ids), shard_size};
}

// Previous sparse implementation: fault the selected base-file pages through
// mmap. Retained for comparison and filesystems where mmap is preferable.
template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_mmap_impl(const diskann::fbin_file_t &data_file,
                                                 const std::string &idmap_filename, Consumer &&consume,
                                                 uint32_t thread_count)
{
    diskann::Timer timer;
    auto shard_ids = load_shard_id_map(data_file, idmap_filename);
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    mmaped_data_file.advise_random_access();
    const T *base = mmaped_data_file.buf_as<T>();

    constexpr uint64_t chunks_per_thread = 100;
    const int reader_threads = static_cast<int>(thread_count);
    const uint64_t target_chunks = chunks_per_thread * reader_threads;
    const int64_t chunk_size = static_cast<int64_t>(1 + (shard_ids.size - 1) / target_chunks);

#pragma omp parallel for num_threads(reader_threads) schedule(dynamic, chunk_size)
    for (int64_t i = 0; i < static_cast<int64_t>(shard_ids.size); ++i)
        consume(static_cast<uint32_t>(i), base + static_cast<size_t>(shard_ids.ids[i]) * data_file.dim);

    diskann::cout << timer.elapsed_seconds_for_step("retrieving shard data with mmap") << std::endl;
    return static_cast<uint32_t>(shard_ids.size);
}

#ifndef _WINDOWS
// Bounded synchronous gather intended for buffered network filesystems. The
// sorted ID map lets each worker merge nearby vectors into larger pread calls
// without materializing a potentially enormous list of read tasks.
template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_pread_impl(const diskann::fbin_file_t &data_file,
                                                 const std::string &idmap_filename, Consumer &&consume,
                                                 uint32_t thread_count, uint64_t max_gap_bytes,
                                                 uint64_t max_read_bytes)
{
    diskann::Timer timer;
    const uint64_t vector_bytes = static_cast<uint64_t>(sizeof(T)) * data_file.dim;
    if (vector_bytes == 0 || vector_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        throw diskann::ANNException("Shard vectors are too large for pread gather", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
    if (thread_count == 0 || max_read_bytes == 0)
        throw std::invalid_argument("pread shard reader requires positive parallelism and maximum read size");

    auto shard_ids = load_shard_id_map(data_file, idmap_filename);
    const std::string local_data_path = diskann::ensure_local_fbin(data_file.path, data_file.num_points);
    const int fd = ::open(local_data_path.c_str(), O_RDONLY | O_LARGEFILE);
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "open " + local_data_path);
    // Coalescing below is the only intentional read-ahead. Avoid having the
    // buffered-read heuristics amplify these independent worker streams.
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    // Several chunks per worker provide load balancing without storing one
    // task per selected vector. Chunk boundaries only prevent an occasional
    // otherwise-mergeable read and do not change the result.
    const uint64_t target_chunks = static_cast<uint64_t>(thread_count) * 8;
    const uint64_t ids_per_chunk = (std::min)(
        uint64_t{4096}, (std::max)(uint64_t{1}, (shard_ids.size + target_chunks - 1) / target_chunks));
    const uint64_t read_capacity = (std::max)(max_read_bytes, vector_bytes);
    if (read_capacity > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    {
        ::close(fd);
        throw std::invalid_argument("pread shard reader maximum read size exceeds addressable memory");
    }

    std::atomic<uint64_t> next_id{0};
    std::atomic<uint64_t> read_calls{0};
    std::atomic<uint64_t> bytes_read{0};
    std::atomic<bool> failed{false};
    std::exception_ptr worker_error;
    std::mutex worker_error_mutex;
    const int reader_threads = static_cast<int>((std::min)(static_cast<uint64_t>(thread_count), shard_ids.size));

#pragma omp parallel num_threads(reader_threads)
    {
        try
        {
            std::vector<T> buffer(static_cast<size_t>((read_capacity + sizeof(T) - 1) / sizeof(T)));
            while (!failed.load(std::memory_order_relaxed))
            {
                const uint64_t chunk_begin = next_id.fetch_add(ids_per_chunk, std::memory_order_relaxed);
                if (chunk_begin >= shard_ids.size)
                    break;
                const uint64_t chunk_end = (std::min)(shard_ids.size, chunk_begin + ids_per_chunk);

                for (uint64_t first = chunk_begin; first < chunk_end && !failed.load(std::memory_order_relaxed);)
                {
                    const uint64_t first_id = shard_ids.ids[first];
                    const uint64_t read_offset = 8 + first_id * vector_bytes;
                    uint64_t after_last = read_offset + vector_bytes;
                    uint64_t last = first + 1;
                    while (last < chunk_end)
                    {
                        const uint64_t next_offset = 8 + static_cast<uint64_t>(shard_ids.ids[last]) * vector_bytes;
                        const uint64_t candidate_end = next_offset + vector_bytes;
                        if (next_offset - after_last > max_gap_bytes || candidate_end - read_offset > read_capacity)
                            break;
                        after_last = candidate_end;
                        ++last;
                    }

                    const size_t wanted = static_cast<size_t>(after_last - read_offset);
                    size_t done = 0;
                    while (done < wanted)
                    {
                        const ssize_t result = ::pread(fd, reinterpret_cast<char *>(buffer.data()) + done,
                                                       wanted - done, static_cast<off_t>(read_offset + done));
                        if (result < 0 && errno == EINTR)
                            continue;
                        if (result <= 0)
                            throw std::system_error(result < 0 ? errno : EIO, std::generic_category(),
                                                    "pread shard vectors from " + local_data_path);
                        read_calls.fetch_add(1, std::memory_order_relaxed);
                        bytes_read.fetch_add(static_cast<uint64_t>(result), std::memory_order_relaxed);
                        done += static_cast<size_t>(result);
                    }

                    for (uint64_t current = first; current < last; ++current)
                    {
                        const uint64_t byte_offset =
                            (static_cast<uint64_t>(shard_ids.ids[current]) - first_id) * vector_bytes;
                        consume(static_cast<uint32_t>(current),
                                reinterpret_cast<const T *>(reinterpret_cast<const char *>(buffer.data()) + byte_offset));
                    }
                    first = last;
                }
            }
        }
        catch (...)
        {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(worker_error_mutex);
            if (!worker_error)
                worker_error = std::current_exception();
        }
    }

    const int close_result = ::close(fd);
    if (worker_error)
        std::rethrow_exception(worker_error);
    if (close_result != 0)
        throw std::system_error(errno, std::generic_category(), "close " + local_data_path);

    const uint64_t useful_bytes = shard_ids.size * vector_bytes;
    const double amplification = useful_bytes == 0 ? 0.0 : static_cast<double>(bytes_read) / useful_bytes;
    diskann::cout << timer.elapsed_seconds_for_step("retrieving shard data with threaded pread")
                  << "; pread calls: " << read_calls << ", bytes: " << bytes_read
                  << ", read amplification: " << amplification << 'x' << std::endl;
    return static_cast<uint32_t>(shard_ids.size);
}

// Sparse, bounded asynchronous gather for base files much larger than RAM.
template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_async_impl(const diskann::fbin_file_t &data_file,
                                                  const std::string &idmap_filename, Consumer &&consume,
                                                  uint32_t queue_depth)
{
    const uint64_t vector_bytes = static_cast<uint64_t>(sizeof(T)) * data_file.dim;
    if (vector_bytes == 0 || vector_bytes > std::numeric_limits<uint32_t>::max())
        throw diskann::ANNException("Shard vectors are too large for direct gather", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);

    auto shard_ids = load_shard_id_map(data_file, idmap_filename);
    constexpr uint64_t target_chunk_bytes = 1ULL * 1024 * 1024 * 1024;
    const uint64_t vectors_per_chunk = (std::max)(uint64_t{1}, target_chunk_bytes / vector_bytes);
    const uint64_t chunk_capacity = (std::min)(shard_ids.size, vectors_per_chunk);
    std::vector<T> gathered_vectors(static_cast<size_t>(chunk_capacity * data_file.dim));
    std::vector<diskann::layout_node_task_t> tasks;
    tasks.reserve(static_cast<size_t>(chunk_capacity));

    const uint64_t file_size = 8 + static_cast<uint64_t>(data_file.num_points) * vector_bytes;
    const std::string local_data_path = diskann::ensure_local_fbin(data_file.path, data_file.num_points);
    diskann::layout_vector_reader_t reader(local_data_path, file_size, queue_depth);
    for (uint64_t chunk_begin = 0; chunk_begin < shard_ids.size; chunk_begin += chunk_capacity)
    {
        const uint64_t chunk_points = (std::min)(chunk_capacity, shard_ids.size - chunk_begin);
        tasks.clear();
        for (uint64_t local = 0; local < chunk_points; ++local)
            tasks.push_back({shard_ids.ids[chunk_begin + local], static_cast<uint32_t>(local * vector_bytes)});

        diskann::gather_layout_vectors(reader, vector_bytes, tasks, reinterpret_cast<char *>(gathered_vectors.data()));
        for (uint64_t local = 0; local < chunk_points; ++local)
            consume(static_cast<uint32_t>(chunk_begin + local),
                    gathered_vectors.data() + static_cast<size_t>(local * data_file.dim));
    }
    return static_cast<uint32_t>(shard_ids.size);
}
#endif

template <typename T, typename Consumer>
uint32_t retrieve_shard_data_from_ids_sparse_impl(const diskann::fbin_file_t &data_file,
                                                   const std::string &idmap_filename, Consumer &&consume,
                                                   const diskann::disk_builder_extra_opts_t &extra_opts)
{
#ifndef _WINDOWS
    if (extra_opts.partition_shard_data_reader == diskann::partition_shard_data_reader_t::async)
        return retrieve_shard_data_from_ids_async_impl<T>(
            data_file, idmap_filename, std::forward<Consumer>(consume),
            extra_opts.partition_shard_data_reader_parallelism);
    if (extra_opts.partition_shard_data_reader == diskann::partition_shard_data_reader_t::pread)
        return retrieve_shard_data_from_ids_pread_impl<T>(
            data_file, idmap_filename, std::forward<Consumer>(consume),
            extra_opts.partition_shard_data_reader_parallelism,
            extra_opts.partition_shard_data_reader_max_gap_bytes,
            extra_opts.partition_shard_data_reader_max_read_bytes);
#else
    (void)extra_opts;
#endif
    return retrieve_shard_data_from_ids_mmap_impl<T>(data_file, idmap_filename, std::forward<Consumer>(consume),
                                                     extra_opts.partition_shard_data_reader_parallelism);
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      T *shard_data, const diskann::disk_builder_extra_opts_t &extra_opts)
{
    if (shard_data == nullptr)
        throw diskann::ANNException("Shard data buffer must not be null", -1, __FUNCSIG__, __FILE__, __LINE__);

    const uint32_t num_written = retrieve_shard_data_from_ids_sparse_impl<T>(
        data_file, idmap_filename, [&](uint32_t i, const T *vector) {
            std::memcpy(shard_data + static_cast<size_t>(i) * data_file.dim, vector, sizeof(T) * data_file.dim);
        }, extra_opts);
    diskann::cout << "Populated shard buffer with " << num_written << " points" << std::endl;
    return num_written;
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      T *shard_data)
{
    return retrieve_shard_data_from_ids<T>(data_file, std::move(idmap_filename), shard_data,
                                           diskann::disk_builder_extra_opts_t{});
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      diskann::Index<T, uint32_t, uint32_t> &index,
                                      const diskann::disk_builder_extra_opts_t &extra_opts)
{
    const uint32_t num_written = retrieve_shard_data_from_ids_sparse_impl<T>(
        data_file, idmap_filename,
        [&](uint32_t i, const T *vector) { index.set_vector(i, vector); }, extra_opts);
    diskann::cout << "Populated index with " << num_written << " points" << std::endl;
    return num_written;
}

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      diskann::Index<T, uint32_t, uint32_t> &index)
{
    return retrieve_shard_data_from_ids<T>(data_file, std::move(idmap_filename), index,
                                           diskann::disk_builder_extra_opts_t{});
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

    const bool use_balanced_kmeans = extra_opts.partition_balanced_kmeans && diskann::gpu_avail();
    if (extra_opts.partition_balanced_kmeans && !use_balanced_kmeans)
    {
        diskann::cout << "Balanced partition k-means requested, but GPU is not available; "
                         "falling back to CPU k-means."
                      << std::endl;
    }

    // Do not start at three and walk only odd partition counts. Start at the
    // true lower bound implied by an exactly even distribution of the k_base
    // copies. In particular, 2B assignments with a 100M-vector limit must get
    // a chance to use 20 partitions rather than jumping from 19 to 21.
    const size_t total_assignments = data_file.num_points * k_base;
    while (true)
    {
        const size_t even_shard_size = DIV_ROUND_UP(total_assignments, static_cast<size_t>(num_parts));
        const auto even_shard_memory = diskann::estimate_index_memory_usage(
            extra_opts, even_shard_size, static_cast<uint32_t>(train_dim), sizeof(T),
            static_cast<uint32_t>(graph_degree));
        if (even_shard_memory.host_ram_bytes <= 1024 * 1024 * 1024 * ram_budget &&
            even_shard_memory.fits_in_device_memory())
            break;
        ++num_parts;
    }
    diskann::cout << "Minimum partition count for evenly sized shards: " << num_parts << std::endl;

    std::vector<float> center_biases;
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
        if (use_balanced_kmeans)
        {
            diskann::cuvs_balanced_kmeans(train_data_float, num_train, static_cast<uint32_t>(train_dim),
                                          static_cast<uint32_t>(num_parts), pivot_data);
        }
        else
        {
            diskann::cout << "Processing global k-means (kmeans_partitioning Step)" << std::endl;
            kmeans::kmeanspp_selecting_pivots(train_data_float, num_train, train_dim, pivot_data, num_parts);
            kmeans::run_lloyds(train_data_float, num_train, train_dim, pivot_data, num_parts, max_k_means_reps, NULL,
                               NULL);
        }

        // Balanced fitting alone is insufficient: cuVS predict (and DiskANN's
        // sharder) still use an unconstrained nearest-centroid assignment. Fit
        // additive center costs on the independent training sample, then
        // validate them on the test sample and use the same costs for sharding.
        center_biases.clear();
        if (extra_opts.partition_balanced_kmeans)
            center_biases = compute_balanced_center_biases(train_data_float, num_train, train_dim, pivot_data,
                                                            num_parts, k_base);
        const float *biases = center_biases.empty() ? nullptr : center_biases.data();

        std::vector<size_t> cluster_sizes;
        estimate_cluster_sizes(test_data_float, num_test, pivot_data, num_parts, train_dim, k_base, cluster_sizes,
                               biases);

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
            // Trying every count is important here: skipping by two can skip
            // the minimum feasible count, and balanced assignment makes the
            // next count very likely to fit.
            ++num_parts;
        }
    }

    diskann::cout << "Saving global k-center pivots" << std::endl;
    diskann::save_bin<float>(output_file, pivot_data, (size_t)num_parts, train_dim);

    shard_data_into_clusters_only_ids<T>(data_file, pivot_data, num_parts, train_dim, k_base, prefix_path,
                                         center_biases.empty() ? nullptr : center_biases.data());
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
        const diskann::fbin_file_t &, std::string, T *);                                                               \
    template DISKANN_DLLEXPORT uint32_t retrieve_shard_data_from_ids<T>(                                                \
        const diskann::fbin_file_t &, std::string, T *, const diskann::disk_builder_extra_opts_t &)
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(float);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(uint8_t);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(int8_t);
INSTANTIATE_BUFFER_SHARD_RETRIEVAL(diskann::float16_t);
#undef INSTANTIATE_BUFFER_SHARD_RETRIEVAL

#define INSTANTIATE_INDEX_SHARD_RETRIEVAL(T)                                                                            \
    template DISKANN_DLLEXPORT uint32_t retrieve_shard_data_from_ids<T>(                                                \
        const diskann::fbin_file_t &, std::string, diskann::Index<T, uint32_t, uint32_t> &);                           \
    template DISKANN_DLLEXPORT uint32_t retrieve_shard_data_from_ids<T>(                                                \
        const diskann::fbin_file_t &, std::string, diskann::Index<T, uint32_t, uint32_t> &,                            \
        const diskann::disk_builder_extra_opts_t &)
INSTANTIATE_INDEX_SHARD_RETRIEVAL(float);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(uint8_t);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(int8_t);
INSTANTIATE_INDEX_SHARD_RETRIEVAL(diskann::float16_t);
#undef INSTANTIATE_INDEX_SHARD_RETRIEVAL

template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<int8_t>(
    const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers, const size_t dim,
    const size_t k_base, std::string prefix_path, const float *center_biases);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<uint8_t>(
    const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers, const size_t dim,
    const size_t k_base, std::string prefix_path, const float *center_biases);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<float>(
    const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers, const size_t dim,
    const size_t k_base, std::string prefix_path, const float *center_biases);
template DISKANN_DLLEXPORT int shard_data_into_clusters_only_ids<diskann::float16_t>(
    const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers, const size_t dim,
    const size_t k_base, std::string prefix_path, const float *center_biases);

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
