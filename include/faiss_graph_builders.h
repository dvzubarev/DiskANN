#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "distance.h"
#include "diskann_extra_opts.h"
#include "parameters.h"
#include "fbin_file.h"
#include "in_mem_graph_store.h"

namespace diskann{

// Peak resources required to construct an in-memory graph.  Host RAM is
// always populated; device vectors are populated only by GPU builders.
// Device entries are rank-ordered and include the CAGRA build workspace, not
// merely the final index footprint. `free_device_ram_bytes` is the caller's
// configured available-memory budget (the historical field name is retained).
struct index_memory_usage_t {
    double host_ram_bytes = 0;
    std::vector<size_t> device_ram_bytes;
    std::vector<size_t> free_device_ram_bytes;
    std::vector<std::pair<std::string, size_t>> device_memory_components;
    double device_headroom_fraction = 0;
    double optimize_memory_reserve_fraction = 0;
    size_t cagra_intermediate_graph_degree = 0;

    [[nodiscard]] bool fits_in_device_memory() const;
    void log_device_memory_plan(const std::string& prefix,
                                const std::string& available_memory_label = "configured available") const;
};

// Generalizes the native DiskANN RAM estimate for graph builders. Non-GPU
// builders use that estimate. CAGRA additionally reports the peak allocation
// on every GPU that its sharded SNMG build will use.
index_memory_usage_t estimate_index_memory_usage(const disk_builder_extra_opts_t& opts, size_t num_points,
                                                 uint32_t dim, uint32_t data_size, uint32_t graph_degree);

template <typename T>
void dispatch_index_building (const disk_builder_extra_opts_t& opts,
                              const fbin_file_t& data_file,
                              const Metric compareMetric,
                              const IndexWriteParameters& params,
                              const std::string& index_out_path);

// Build a graph from caller-owned contiguous vectors. `base_data` must remain
// valid until this function returns.
template <typename T>
void dispatch_index_building (const disk_builder_extra_opts_t& opts,
                              T* base_data, size_t num_points, size_t dim,
                              const Metric compareMetric,
                              const IndexWriteParameters& params,
                              const std::string& index_out_path);
void print_graph_stat(const InMemGraphStore& graph, size_t num_points, const std::string& log_prefix);
}
