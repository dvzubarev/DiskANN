#pragma once

#include <string>
#include <cstdint>

#include "distance.h"
#include "diskann_extra_opts.h"
#include "fbin_file.h"

namespace diskann{

// Runs cuVS balanced k-means on a GPU and writes num_clusters * dim
// row-major float centroids to `centroids`. Throws if a GPU is unavailable.
void cuvs_balanced_kmeans(float *vecs, size_t num_train, uint32_t dim,
                          uint32_t num_clusters, float *centroids);

uint32_t create_or_prepend_starters
(
 //it is train data or base data
 const std::string &data_file_to_use,
 //If this file does not exist train on data_file_to_use and save starters to the starters_vecs_path.
 //If it exists load vectors from it and prepend to the vectors from the data_file_to_use.
 const std::string &starters_vecs_path,
 const diskann::Metric compareMetric,
 const disk_builder_extra_opts_t& opts,
 std::string& new_data_file);


template <typename T>
void train_starters(const fbin_file_t& data_file,
                    const std::string &starters_vecs_path,
                    const diskann::Metric compareMetric,
                    const disk_builder_extra_opts_t& opts);


template <typename T>
void assign_starters (const fbin_file_t& data_file,
                      const std::string& mem_index_file,
                      const std::string &starters_vecs_path,
                      const std::string &starters_graph_path,
                      size_t R,
                      const disk_builder_extra_opts_t& opts);

}
