// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once
#include <cassert>
#include <sstream>
#include <stack>
#include <string>
#include <unordered_map>

#include "neighbor.h"
#include "parameters.h"
#include "diskann_extra_opts.h"
#include "tsl/robin_set.h"
#include "utils.h"
#include "fbin_file.h"

#include "windows_customizations.h"

namespace diskann
{
template <typename T, typename TagT, typename LabelT> class Index;
}

template <typename T>
void gen_random_slice(const std::string base_file, const std::string output_prefix, double sampling_rate);

template <typename T>
void gen_random_slice(const std::string data_file, double p_val, float *&sampled_data, size_t &slice_size,
                      size_t &ndims);

// Same as the file-path overload above, but respects data_file.num_points
// (which may be < num_points_total_ when only a prefix of the base file is
// being used). Samples only the first data_file.num_points vectors.
template <typename T>
void gen_random_slice(const diskann::fbin_file_t &data_file, double p_val, float *&sampled_data, size_t &slice_size,
                      size_t &ndims);

template <typename T>
void gen_random_slice(const T *inputdata, size_t npts, size_t ndims, double p_val, float *&sampled_data,
                      size_t &slice_size);

int estimate_cluster_sizes(float *test_data_float, size_t num_test, float *pivots, const size_t num_centers,
                           const size_t dim, const size_t k_base, std::vector<size_t> &cluster_sizes,
                           const float *center_biases = nullptr);

template <typename T>
int shard_data_into_clusters(const std::string data_file, float *pivots, const size_t num_centers, const size_t dim,
                             const size_t k_base, std::string prefix_path);

template <typename T>
int shard_data_into_clusters_only_ids(const std::string data_file, float *pivots, const size_t num_centers,
                                      const size_t dim, const size_t k_base, std::string prefix_path,
                                      const float *center_biases = nullptr);

// Same as the file-path overload above, but respects data_file.num_points
// (which may be < num_points_total_ when only a prefix of the base file is
// being used). Only the first data_file.num_points vectors are assigned to
// clusters.
template <typename T>
int shard_data_into_clusters_only_ids(const diskann::fbin_file_t &data_file, float *pivots, const size_t num_centers,
                                       const size_t dim, const size_t k_base, std::string prefix_path,
                                       const float *center_biases = nullptr);

template <typename T>
int retrieve_shard_data_from_ids(const std::string data_file, std::string idmap_filename, std::string data_filename);

// Same as the file-path overload above, but respects data_file.num_points
// (which may be < num_points_total_ when only a prefix of the base file is
// being used). Only iterates over the first data_file.num_points vectors when
// looking up shard ids.
template <typename T>
int retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                  std::string data_filename);

// Copies the selected vectors into an already allocated contiguous buffer
// and returns the number of vectors populated. The caller must allocate space
// for the shard's vectors (shard_size * data_file.dim).
template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      T *shard_data);

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      T *shard_data, const diskann::disk_builder_extra_opts_t &extra_opts);

// Streams the selected vectors directly into an Index's already allocated
// data store and returns the number of vectors populated.
template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      diskann::Index<T, uint32_t, uint32_t> &index);

template <typename T>
uint32_t retrieve_shard_data_from_ids(const diskann::fbin_file_t &data_file, std::string idmap_filename,
                                      diskann::Index<T, uint32_t, uint32_t> &index,
                                      const diskann::disk_builder_extra_opts_t &extra_opts);

template <typename T>
int partition(const std::string data_file, const float sampling_rate, size_t num_centers, size_t max_k_means_reps,
              const std::string prefix_path, size_t k_base);

template <typename T>
int partition_with_ram_budget(const std::string data_file, const double sampling_rate, double ram_budget,
                              size_t graph_degree, const std::string prefix_path, size_t k_base,
                              const diskann::disk_builder_extra_opts_t& extra_opts = {});

// Same as the file-path overload above, but takes the high-level fbin_file_t
// abstraction and honors data_file.num_points (which may be <
// num_points_total_ when only a prefix of the base file is being used). The
// ram budget estimation in the caller already accounts for num_points, so the
// partitioning must operate on the same limited point set.
template <typename T>
int partition_with_ram_budget(const diskann::fbin_file_t &data_file, const double sampling_rate, double ram_budget,
                              size_t graph_degree, const std::string prefix_path, size_t k_base,
                              const diskann::disk_builder_extra_opts_t& extra_opts = {});
