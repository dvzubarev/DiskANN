// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "types.h"

namespace diskann
{

// Read-only, mmap-backed view over a Vamana graph file (the same format
// written by InMemGraphStore::store / read by InMemGraphStore::load).
//
// File layout (little-endian, packed):
//   header (24 B):  expected_file_size   (size_t)   [always 0; not relied upon]
//                   max_observed_degree (uint32_t)
//                   start               (uint32_t)
//                   file_frozen_pts     (size_t)
//   per node i:     k_i (uint32_t)  followed by k_i neighbour ids (uint32_t)
//
class mmaped_graph_t
{
  public:
    mmaped_graph_t(const std::string &filename, size_t expected_num_points);
    ~mmaped_graph_t();

    mmaped_graph_t(const mmaped_graph_t &) = delete;
    mmaped_graph_t(mmaped_graph_t &&) noexcept;
    mmaped_graph_t &operator=(const mmaped_graph_t &) = delete;
    mmaped_graph_t &operator=(mmaped_graph_t &&) noexcept;

    // Span of neighbour ids for node i (points into the mmap'd buffer).
    std::span<const location_t> get_neighbours(location_t i) const;

    // Disable mmap readahead when callers visit a sparse subset of a graph
    // whose working set is larger than the page cache.
    void advise_random_access() const;

    size_t num_nodes() const { return nodes_read_; }
    uint32_t start() const { return start_; }
    size_t num_frozen_points() const { return file_frozen_pts_; }
    uint32_t max_observed_degree() const { return max_observed_degree_; }
    size_t max_range_of_graph() const { return max_range_of_graph_; }
    // True when every node has exactly max_observed_degree() neighbours; in that
    // case get_neighbours() uses pointer arithmetic and no per-node index is kept.
    bool is_fixed_degree() const { return fixed_degree_ != 0; }

  private:
    // Size of the on-disk graph header (see file layout above).
    static constexpr size_t kHeaderSize =
        sizeof(size_t) + sizeof(uint32_t) + sizeof(uint32_t) + sizeof(size_t);

    void init(const std::string &filename, size_t expected_num_points);

    char *buf_ = nullptr;
    size_t fileSize_ = 0;

    // node_offsets_[i] points at the 'k' field of node i inside buf_.
    // Empty when fixed_degree_ != 0 (offsets are computed arithmetically).
    std::vector<const uint32_t *> node_offsets_;

    // 0 => variable-length records (use node_offsets_); >0 => every node has
    // exactly fixed_degree_ neighbours (use arithmetic into buf_).
    uint32_t fixed_degree_ = 0;

    uint32_t max_observed_degree_ = 0;
    uint32_t start_ = 0;
    size_t file_frozen_pts_ = 0;
    size_t max_range_of_graph_ = 0;
    uint32_t nodes_read_ = 0;
};

} // namespace diskann
