#include "faiss_graph_builders.h"

#include <faiss/IndexHNSW.h>
#include <faiss/IndexNSG.h>
#include <faiss/gpu/GpuIndexCagra.h>

#include <faiss/gpu/GpuDistance.h>
#include <cuvs/neighbors/vamana.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/device_resources.hpp>



#include "faiss_gpu_utils.h"
#include "utils.h"
#include "timer.h"
#include "locking.h"




#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace diskann{
namespace {

constexpr double kDiskannRamOverheadFactor = 1.1;
constexpr double kCagraIvfPqHeadroomFraction = 0.20;
constexpr double kCagraNnDescentHeadroomFraction = 0.30;

// Kept here, next to the generalized graph-builder estimator, so users of
// index_memory_usage_t do not have to include the full Index implementation.
double estimate_diskann_ram_usage(size_t size, uint32_t dim, uint32_t data_size, uint32_t degree)
{
    const double size_of_data = static_cast<double>(size) * ROUND_UP(dim, 8) * data_size;
    const double size_of_graph = static_cast<double>(size) * degree * sizeof(uint32_t) *
                                 defaults::GRAPH_SLACK_FACTOR;
    const double size_of_locks = static_cast<double>(size) * sizeof(non_recursive_mutex);
    const double size_of_outer_vector = static_cast<double>(size) * sizeof(ptrdiff_t);
    return kDiskannRamOverheadFactor * (size_of_data + size_of_graph + size_of_locks + size_of_outer_vector);
}

struct cagra_memory_plan_t {
    size_t local_num_points = 0;
    size_t intermediate_graph_degree = 0;
    double host_ram_bytes = 0;
    std::vector<int> device_ids;
    std::vector<size_t> device_ram_bytes;
    std::vector<size_t> available_device_ram_bytes;
    std::vector<std::pair<std::string, size_t>> device_memory_components;
    double device_headroom_fraction = 0;
    double optimize_memory_reserve_fraction = 0;
};

struct cagra_device_memory_t {
    size_t ivfpq_index = 0;
    size_t knn_build = 0;
    size_t knn_search = 0;
    size_t optimize = 0;
    size_t peak = 0;
};

size_t cagra_resolved_intermediate_degree(const disk_builder_extra_opts_t& opts, uint32_t graph_degree)
{
    const size_t requested = opts.graph_cagra_intermediate_graph_degree > 0
                                 ? opts.graph_cagra_intermediate_graph_degree
                                 : std::max<size_t>(128, (3 * static_cast<size_t>(graph_degree) + 1) / 2);
    const size_t minimum = ROUND_UP(std::max<size_t>(8, graph_degree), 8);
    const size_t resolved = ROUND_DOWN(requested, 8);
    if (resolved < minimum)
        throw std::runtime_error("FaissIndexBuilding:cagra: intermediate_graph_degree must be at least graph_degree");
    return resolved;
}

cuvs::neighbors::cagra::index_params resolve_cagra_index_params(
    const disk_builder_extra_opts_t& opts, size_t local_num_points, uint32_t dim,
    uint32_t graph_degree, size_t intermediate_degree)
{
    auto params = cuvs::neighbors::cagra::index_params();
    params.attach_dataset_on_build = false;
    params.guarantee_connectivity = opts.graph_cagra_ensure_conn;
    params.graph_degree = graph_degree;
    params.intermediate_graph_degree = intermediate_degree;

    if (opts.graph_cagra_build_type == "ivfpq") {
        auto build = cuvs::neighbors::cagra::graph_build_params::ivf_pq_params(
            raft::matrix_extent<int64_t>(local_num_points, dim));
        if (opts.graph_cagra_ivfpq_nprobes != 0)
            build.search_params.n_probes = opts.graph_cagra_ivfpq_nprobes;
        if (opts.graph_cagra_ivfpq_nlists != 0)
            build.build_params.n_lists = opts.graph_cagra_ivfpq_nlists;
        if (opts.graph_cagra_ivfpq_pq_dim != 0)
            build.build_params.pq_dim = opts.graph_cagra_ivfpq_pq_dim;
        if (opts.graph_cagra_ivfpq_pq_bits != 0)
            build.build_params.pq_bits = opts.graph_cagra_ivfpq_pq_bits;
        build.refinement_rate = static_cast<float>(opts.graph_cagra_ivfpq_refinement_rate);
        if (opts.graph_cagra_ivfpq_training_fraction > 0)
            build.build_params.kmeans_trainset_fraction = opts.graph_cagra_ivfpq_training_fraction;
        params.graph_build_params = build;
    } else if (opts.graph_cagra_build_type == "nndescent") {
        auto build = cuvs::neighbors::cagra::graph_build_params::nn_descent_params(intermediate_degree);
        build.max_iterations = opts.graph_cagra_nndescent_iters;
        params.graph_build_params = build;
    } else {
        throw std::runtime_error("FaissIndexBuilding: Unknown cagra build method: " + opts.graph_cagra_build_type);
    }
    return params;
}

void log_resolved_cagra_index_params(const cuvs::neighbors::cagra::index_params& params)
{
    diskann::cout << "Cagra resolved params: graph_degree=" << params.graph_degree
                  << ", intermediate_graph_degree=" << params.intermediate_graph_degree
                  << ", attach_dataset_on_build=" << params.attach_dataset_on_build
                  << ", guarantee_connectivity=" << params.guarantee_connectivity
                  << ", metric=" << static_cast<int>(params.metric) << std::endl;

    if (std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            params.graph_build_params)) {
        const auto& ivfpq = std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            params.graph_build_params);
        const auto& build = ivfpq.build_params;
        const auto& search = ivfpq.search_params;
        diskann::cout << "Cagra resolved IVF-PQ build params: n_lists=" << build.n_lists
                      << ", kmeans_n_iters=" << build.kmeans_n_iters
                      << ", kmeans_trainset_fraction=" << build.kmeans_trainset_fraction
                      << ", pq_bits=" << build.pq_bits
                      << ", pq_dim=" << build.pq_dim
                      << ", codebook_kind=" << static_cast<int>(build.codebook_kind)
                      << ", codes_layout=" << static_cast<int>(build.codes_layout)
                      << ", force_random_rotation=" << build.force_random_rotation
                      << ", conservative_memory_allocation=" << build.conservative_memory_allocation
                      << ", add_data_on_build=" << build.add_data_on_build
                      << ", max_train_points_per_pq_code=" << build.max_train_points_per_pq_code
                      << ", metric=" << static_cast<int>(build.metric) << std::endl;
        diskann::cout << "Cagra resolved IVF-PQ search params: n_probes=" << search.n_probes
                      << ", lut_dtype=" << static_cast<int>(search.lut_dtype)
                      << ", internal_distance_dtype=" << static_cast<int>(search.internal_distance_dtype)
                      << ", preferred_shmem_carveout=" << search.preferred_shmem_carveout
                      << ", coarse_search_dtype=" << static_cast<int>(search.coarse_search_dtype)
                      << ", max_internal_batch_size=" << search.max_internal_batch_size
                      << ", refinement_rate=" << ivfpq.refinement_rate << std::endl;
    } else {
        const auto& build = std::get<cuvs::neighbors::cagra::graph_build_params::nn_descent_params>(
            params.graph_build_params);
        diskann::cout << "Cagra resolved NN-descent params: graph_degree=" << build.graph_degree
                      << ", intermediate_graph_degree=" << build.intermediate_graph_degree
                      << ", max_iterations=" << build.max_iterations
                      << ", termination_threshold=" << build.termination_threshold
                      << ", return_distances=" << build.return_distances
                      << ", dist_comp_dtype=" << static_cast<int>(build.dist_comp_dtype)
                      << ", metric=" << static_cast<int>(build.metric) << std::endl;
    }
}

size_t round_up_to_multiple(size_t value, size_t multiple)
{
    return ((value + multiple - 1) / multiple) * multiple;
}

size_t gib_to_bytes(double gib)
{
    return static_cast<size_t>(gib * static_cast<double>(1ull << 30));
}

std::vector<size_t> current_free_device_memory(const std::vector<int>& device_ids)
{
    int device_count = 0;
    if (const cudaError_t err = cudaGetDeviceCount(&device_count); err != cudaSuccess)
        throw std::runtime_error("FaissIndexBuilding:cagra: cannot query CUDA device count: " +
                                 std::string(cudaGetErrorString(err)));
    if (device_count < static_cast<int>(device_ids.size()))
        throw std::runtime_error("FaissIndexBuilding:cagra: build requires " +
                                 std::to_string(device_ids.size()) + " GPUs, but this server has " +
                                 std::to_string(device_count));

    int original_device = 0;
    if (const cudaError_t err = cudaGetDevice(&original_device); err != cudaSuccess)
        throw std::runtime_error("FaissIndexBuilding:cagra: cannot get current CUDA device: " +
                                 std::string(cudaGetErrorString(err)));

    std::vector<size_t> free_bytes(device_ids.size());
    try {
        for (size_t rank = 0; rank < device_ids.size(); ++rank) {
            if (const cudaError_t err = cudaSetDevice(device_ids[rank]); err != cudaSuccess)
                throw std::runtime_error("FaissIndexBuilding:cagra: cannot select CUDA device " +
                                         std::to_string(device_ids[rank]) + ": " +
                                         cudaGetErrorString(err));
            size_t total_bytes = 0;
            if (const cudaError_t err = cudaMemGetInfo(&free_bytes[rank], &total_bytes); err != cudaSuccess)
                throw std::runtime_error("FaissIndexBuilding:cagra: cannot query CUDA device " +
                                         std::to_string(device_ids[rank]) + " memory: " +
                                         cudaGetErrorString(err));
        }
    } catch (...) {
        cudaSetDevice(original_device);
        throw;
    }
    if (const cudaError_t err = cudaSetDevice(original_device); err != cudaSuccess)
        throw std::runtime_error("FaissIndexBuilding:cagra: cannot restore CUDA device: " +
                                 std::string(cudaGetErrorString(err)));
    return free_bytes;
}

cagra_device_memory_t cagra_device_memory(const cuvs::neighbors::cagra::index_params& params,
                                          size_t num_points, uint32_t dim, uint32_t data_size,
                                          double knn_headroom_fraction)
{
    const auto reserve_knn_scratch = [knn_headroom_fraction](size_t bytes) {
        return static_cast<size_t>(std::ceil(bytes / (1.0 - knn_headroom_fraction)));
    };
    cagra_device_memory_t memory;
    const size_t intermediate_degree = params.intermediate_graph_degree;
    memory.optimize = num_points * (sizeof(uint32_t) +
                                    (sizeof(uint32_t) + sizeof(uint8_t)) * intermediate_degree);

    if (std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            params.graph_build_params)) {
        const auto& ivfpq = std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            params.graph_build_params);
        const auto& build = ivfpq.build_params;
        const size_t pq_dim = build.pq_dim;
        const size_t n_lists = build.n_lists;
        const size_t minimum_training_rows = std::max<size_t>(
            static_cast<size_t>(build.kmeans_trainset_fraction * num_points), n_lists);
        const size_t trainset_ratio = std::max<size_t>(1, num_points / minimum_training_rows);
        const size_t training_rows = num_points / trainset_ratio;
        const size_t conversion_bytes = data_size == sizeof(float) ? 0 : data_size;
        memory.knn_build = training_rows * static_cast<size_t>(dim) *
                               (sizeof(float) + conversion_bytes) +
                           n_lists * static_cast<size_t>(dim) * sizeof(float) +
                           training_rows * sizeof(uint32_t);

        // Host input is sampled and searched in batches; it is never copied in
        // full to the GPU. The persistent object is the compressed IVF-PQ index.
        const size_t rot_dim = round_up_to_multiple(dim, pq_dim);
        const size_t pq_len = rot_dim / pq_dim;
        const size_t codebook_size = pq_dim * pq_len * (size_t{1} << build.pq_bits) * sizeof(float);
        const size_t code_bytes_per_row = (pq_dim * build.pq_bits + 7) / 8;
        const size_t codes = round_up_to_multiple(num_points, 32) * code_bytes_per_row;
        const size_t ids = num_points * sizeof(int64_t);
        const size_t rotation = rot_dim * static_cast<size_t>(dim) * sizeof(float);
        const size_t centers = n_lists * (static_cast<size_t>(dim) + rot_dim) * sizeof(float);
        const size_t metadata = (2 * n_lists + 1) * sizeof(int64_t);
        memory.ivfpq_index = codebook_size + codes + ids + rotation + centers + metadata;

        const size_t query_rows = std::min<size_t>(
            num_points, ivfpq.search_params.max_internal_batch_size);
        const size_t refined_candidates = static_cast<size_t>(
            std::ceil(intermediate_degree * static_cast<double>(ivfpq.refinement_rate)));
        const size_t top_k = std::min(num_points, std::max(intermediate_degree + 1, refined_candidates));
        const size_t search_io = query_rows *
                                 (static_cast<size_t>(dim) * data_size +
                                  2 * (sizeof(float) + sizeof(int64_t)) * top_k);
        memory.knn_build = reserve_knn_scratch(memory.knn_build);
        memory.knn_search = reserve_knn_scratch(memory.ivfpq_index + search_io);
        memory.peak = std::max({memory.knn_build, memory.knn_search, memory.optimize});
    } else {
        constexpr size_t nnd_workspace_per_vector = 276 + sizeof(float); // includes L2 norms
        memory.knn_build = reserve_knn_scratch(
            num_points * (static_cast<size_t>(dim) * sizeof(half) + nnd_workspace_per_vector));
        memory.peak = std::max(memory.knn_build, memory.optimize);
    }
    return memory;
}

cagra_memory_plan_t make_cagra_memory_plan(const disk_builder_extra_opts_t& opts, size_t num_points, uint32_t dim,
                                           uint32_t data_size, uint32_t graph_degree)
{
    if (num_points == 0 || dim == 0 || data_size == 0 || graph_degree == 0)
        throw std::runtime_error("FaissIndexBuilding:cagra: dataset dimensions and graph degree must be non-zero");
    if (opts.graph_cagra_num_devices == 0 ||
        opts.graph_cagra_device_memory_gb.size() != opts.graph_cagra_num_devices)
        throw std::runtime_error("FaissIndexBuilding:cagra: provide one GPU memory budget for every CAGRA device");

    cagra_memory_plan_t plan;
    // A cuVS SHARDED multi-GPU index is a federation of independent graphs,
    // not one graph distributed across device memory. DiskANN needs one
    // connected graph per outer partition, so size every partition for one GPU
    // and build it on logical device 0. Multiple GPUs can still build different
    // outer partitions concurrently in separate processes.
    plan.device_ids = {0};
    const auto smallest_device_budget =
        *std::min_element(opts.graph_cagra_device_memory_gb.begin(),
                          opts.graph_cagra_device_memory_gb.end());
    if (smallest_device_budget <= 0)
        throw std::runtime_error("FaissIndexBuilding:cagra: GPU memory budgets must be positive");
    if (opts.graph_cagra_optimize_memory_reserve_fraction < 0 ||
        opts.graph_cagra_optimize_memory_reserve_fraction >= 1)
        throw std::runtime_error(
            "FaissIndexBuilding:cagra: optimization memory reserve fraction must be in [0, 1)");
    plan.local_num_points = num_points;
    plan.device_headroom_fraction = opts.graph_cagra_build_type == "ivfpq"
                                        ? kCagraIvfPqHeadroomFraction
                                        : kCagraNnDescentHeadroomFraction;

    // Resolve quality and algorithm parameters independently of memory. A shard
    // that cannot fit must be repartitioned; silently lowering the intermediate
    // degree would change graph quality between planning and build invocations.
    plan.intermediate_graph_degree = cagra_resolved_intermediate_degree(opts, graph_degree);
    const auto resolved_params = resolve_cagra_index_params(
        opts, plan.local_num_points, dim, graph_degree, plan.intermediate_graph_degree);
    const auto memory = cagra_device_memory(resolved_params, plan.local_num_points, dim, data_size,
                                            plan.device_headroom_fraction);
    plan.device_ram_bytes = {memory.peak};
    // KNN phases already include their algorithm-specific scratch reserve.
    // When optimization is the peak, instead keep a small fraction of the
    // configured total capacity available for CUDA contexts and cuVS/RMM state
    // omitted from the analytical optimization estimate. Runtime checks use
    // actual currently-free memory and do not deduct this reserve again.
    if (memory.optimize == memory.peak)
        plan.optimize_memory_reserve_fraction = opts.graph_cagra_optimize_memory_reserve_fraction;
    plan.available_device_ram_bytes = {gib_to_bytes(
        smallest_device_budget * (1.0 - plan.optimize_memory_reserve_fraction))};
    const std::string headroom_suffix = " (including " +
        std::to_string(plan.device_headroom_fraction * 100.0) + "% KNN scratch reserve)";
    const std::string optimize_suffix = plan.optimize_memory_reserve_fraction > 0
                                            ? " (covered by configured GPU budget reserve)"
                                            : "";
    plan.device_memory_components = {{opts.graph_cagra_build_type == "ivfpq"
                                          ? "compressed IVF-PQ index"
                                          : "resident dataset",
                                      memory.ivfpq_index},
                                     {opts.graph_cagra_build_type == "ivfpq"
                                          ? "IVF-PQ training/build phase" + headroom_suffix
                                          : "NN-descent KNN-build phase" + headroom_suffix,
                                      memory.knn_build},
                                     {"IVF-PQ index + batched-search phase" + headroom_suffix,
                                      memory.knn_search},
                                     {"CAGRA pruning/optimization phase" + optimize_suffix,
                                      memory.optimize}};

    const double host_dataset = static_cast<double>(num_points) * dim * data_size;
    const double final_graph = static_cast<double>(num_points) * graph_degree * sizeof(uint32_t) *
                               defaults::GRAPH_SLACK_FACTOR;
    const double knn_host = opts.graph_cagra_build_type == "nndescent"
                                ? static_cast<double>(num_points) *
                                      (13 * plan.intermediate_graph_degree + 912)
                                : static_cast<double>(num_points) * plan.intermediate_graph_degree *
                                      sizeof(uint32_t);
    plan.host_ram_bytes = host_dataset + final_graph + knn_host;
    return plan;
}

} // namespace

bool index_memory_usage_t::fits_in_device_memory() const
{
    if (device_ram_bytes.size() != free_device_ram_bytes.size())
        return false;
    for (size_t i = 0; i < device_ram_bytes.size(); ++i) {
        // KNN-stage scratch has already been included in device_ram_bytes.
        // Do not reserve it again from the whole GPU, particularly when the
        // pruning/optimization phase determines the peak.
        if (device_ram_bytes[i] > free_device_ram_bytes[i])
            return false;
    }
    return true;
}

void index_memory_usage_t::log_device_memory_plan(const std::string& prefix,
                                                  const std::string& available_memory_label) const
{
    constexpr double gib = static_cast<double>(1ull << 30);
    if (device_ram_bytes.empty())
        return;
    const double peak = static_cast<double>(device_ram_bytes.front());
    diskann::cout << prefix << " CAGRA resolved intermediate_graph_degree="
                  << cagra_intermediate_graph_degree << std::endl;
    diskann::cout << prefix << " CAGRA per-GPU phase estimates (sequential phases are not added):" << std::endl;
    size_t largest_phase_bytes = 0;
    std::string largest_phase;
    for (const auto& [name, bytes] : device_memory_components) {
        diskann::cout << prefix << "   " << name << ": " << bytes / gib << " GiB ("
                      << (peak == 0 ? 0 : 100.0 * bytes / peak) << "% of estimated peak)" << std::endl;
        if (name.find("phase") != std::string::npos && bytes > largest_phase_bytes) {
            largest_phase_bytes = bytes;
            largest_phase = name;
        }
    }
    diskann::cout << prefix << "   peak phase: " << largest_phase << " = "
                  << largest_phase_bytes / gib << " GiB" << std::endl;
    diskann::cout << prefix << "   KNN-stage scratch reserve="
                  << device_headroom_fraction * 100.0
                  << "% (not applied to pruning/optimization)" << std::endl;
    if (optimize_memory_reserve_fraction > 0)
        diskann::cout << prefix << "   optimization-phase configured GPU budget reserve="
                      << optimize_memory_reserve_fraction * 100.0
                      << "% (runtime checks use actual currently-free memory)" << std::endl;
    const bool configured_budget = available_memory_label == "configured available";
    const std::string effective_available_label =
        configured_budget && optimize_memory_reserve_fraction > 0
            ? "configured usable after optimization reserve"
            : available_memory_label;
    for (size_t rank = 0; rank < device_ram_bytes.size(); ++rank) {
        diskann::cout << prefix << "   GPU rank " << rank << ": estimated peak="
                      << device_ram_bytes[rank] / gib << " GiB, " << effective_available_label << "="
                      << free_device_ram_bytes[rank] / gib << " GiB -> "
                      << (device_ram_bytes[rank] <= free_device_ram_bytes[rank]
                              ? "fits"
                              : "DOES NOT FIT")
                      << std::endl;
    }
}

index_memory_usage_t estimate_index_memory_usage(const disk_builder_extra_opts_t& opts, size_t num_points,
                                                 uint32_t dim, uint32_t data_size, uint32_t graph_degree)
{
    if (opts.graph != "cagra")
        return {estimate_diskann_ram_usage(num_points, dim, data_size, graph_degree), {}, {}, {}, 0, 0, 0};

    const auto plan = make_cagra_memory_plan(opts, num_points, dim, data_size, graph_degree);
    return {plan.host_ram_bytes, plan.device_ram_bytes, plan.available_device_ram_bytes,
            plan.device_memory_components, plan.device_headroom_fraction,
            plan.optimize_memory_reserve_fraction, plan.intermediate_graph_degree};
}

// CUVS fp16 <-> half helper (cuvs_ptr) and the layout static_asserts live in
// faiss_gpu_utils.h so they can be shared with other translation units.

//Adaptation of the method with the same name
template <typename T>
uint32_t calculate_medoid(T* vecs, size_t num_vecs, uint32_t dim)
{
    // allocate and init centroid
    auto center = std::make_unique<float[]>(dim);
    for (size_t j = 0; j < dim; j++)
        center[j] = 0;

    for (size_t i = 0; i < num_vecs; i++)
        for (size_t j = 0; j < dim; j++)
            center[j] += static_cast<float>(vecs[i * dim + j]);

    for (size_t j = 0; j < dim; j++)
        center[j] /= (float)num_vecs;

    // compute all to one distance
    auto distances = std::make_unique<float[]>(num_vecs);

    // TODO: REFACTOR. Removing pragma might make this slow. Must revisit.
    //  Problem is that we need to pass num_threads here, it is not clear
    //  if data store must be aware of threads!
    // #pragma omp parallel for schedule(static, 65536)
    for (int64_t i = 0; i < (int64_t)num_vecs; i++)
    {
        // extract point and distance reference
        float &dist = distances[i];
        const T *cur_vec = vecs + (i * (size_t)dim);
        dist = 0;
        float diff = 0;
        for (size_t j = 0; j < dim; j++)
        {
            diff = (center[j] - static_cast<float>(cur_vec[j])) * (center[j] - static_cast<float>(cur_vec[j]));
            dist += diff;
        }
    }
    // find imin
    uint32_t min_idx = 0;
    float min_dist = distances[0];
    for (uint32_t i = 1; i < num_vecs; i++)
    {
        if (distances[i] < min_dist)
        {
            min_idx = i;
            min_dist = distances[i];
        }
    }

    return min_idx;
}

const raft::device_resources& _init_raft_handle(faiss::gpu::StandardGpuResources* gpu_res){
    auto resources = gpu_res->getResources();
    auto device = 0;
    resources->initializeForDevice(device);
    return resources->getRaftHandleCurrentDevice();

}

template <typename T>
void build_cagra_index(T* vecs, size_t num_vecs, uint32_t dim,
                       const diskann::Metric compareMetric,
                       const disk_builder_extra_opts_t& opts,
                       const IndexWriteParameters& params,
                       uint32_t& entry_point,
                       InMemGraphStore& out_graph)
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, int8_t> ||
                  std::is_same_v<T, uint8_t> || std::is_same_v<T, diskann::float16_t>,
                  "build_cagra_index only supports float, int8_t, uint8_t, or float16_t");

    const auto memory_plan =
        make_cagra_memory_plan(opts, num_vecs, dim, sizeof(T), params.max_degree);
    // Planning remains based on caller-supplied, stable budgets. At execution
    // time additionally reject a server whose selected GPUs do not currently
    // have enough free memory for that same plan.
    const auto current_free_bytes = current_free_device_memory(memory_plan.device_ids);
    const index_memory_usage_t runtime_memory_usage{
        memory_plan.host_ram_bytes, memory_plan.device_ram_bytes, current_free_bytes,
        memory_plan.device_memory_components, memory_plan.device_headroom_fraction,
        memory_plan.optimize_memory_reserve_fraction, memory_plan.intermediate_graph_degree};
    if (!runtime_memory_usage.fits_in_device_memory()) {
        runtime_memory_usage.log_device_memory_plan("Cagra runtime:", "currently free");
        throw std::runtime_error(
            "FaissIndexBuilding:cagra: selected shard fits the configured plan but not the GPUs currently available on this server");
    }
    auto gpu_res = get_faiss_gpu_res(0);
    const raft::device_resources& raft_handle = _init_raft_handle(gpu_res.get());

    auto index_params = resolve_cagra_index_params(opts, memory_plan.local_num_points, dim,
                                                   params.max_degree,
                                                   memory_plan.intermediate_graph_degree);

    diskann::cout << "Cagra: GPUs_per_shard=1"
                  << ", configured_GPUs=" << opts.graph_cagra_num_devices
                  << ", graph_degree=" << params.max_degree
                  << ", resolved_intermediate_degree=" << index_params.intermediate_graph_degree
                  << ", points_on_GPU_build=" << memory_plan.local_num_points << std::endl;
    runtime_memory_usage.log_device_memory_plan("Cagra plan:");
    constexpr double gib = static_cast<double>(1ull << 30);
    for (size_t rank = 0; rank < current_free_bytes.size(); ++rank) {
        diskann::cout << "Cagra runtime: GPU rank " << rank
                      << " configured=" << memory_plan.available_device_ram_bytes[rank] / gib
                      << " GiB, currently_free=" << current_free_bytes[rank] / gib << " GiB"
                      << std::endl;
    }

    log_resolved_cagra_index_params(index_params);

    try{
        Timer timer;

        auto cuvs_vecs = detail::cuvs_ptr(vecs);
        using cuvs_t = std::remove_const_t<typename std::remove_pointer_t<decltype(cuvs_vecs)>>;
        auto dataset = raft::make_host_matrix_view<const cuvs_t, int64_t>(cuvs_vecs, num_vecs, (size_t)dim);

        auto index = cuvs::neighbors::cagra::build(raft_handle, index_params, dataset);
        diskann::cout << timer.elapsed_seconds_for_step("build_graph_sec") << std::endl;

        if (index.size() != num_vecs)
            throw std::runtime_error("FaissIndexBuilding:cagra: built index size does not match input num_vecs");
        if (params.max_degree != index.graph_degree())
            throw std::runtime_error("FaissIndexBuilding:cagra: built graph degree does not match params.max_degree");

        auto device_graph = index.graph();
        auto graph = raft::make_host_matrix<uint32_t, int64_t, raft::row_major>(
            device_graph.extent(0), device_graph.extent(1));
        raft::copy(graph.data_handle(), device_graph.data_handle(), device_graph.size(),
                   raft::resource::get_cuda_stream(raft_handle));
        raft::resource::sync_stream(raft_handle);

        std::vector<location_t> nns;
        nns.reserve(params.max_degree);
        for (size_t i = 0; i < num_vecs; ++i) {
            for (size_t j = 0; j < params.max_degree; ++j) {
                const auto nn = graph(i, j);
                if (nn == raft::upper_bound<uint32_t>())
                    continue;
                if (nn >= index.size())
                    throw std::runtime_error("FaissIndexBuilding:cagra: GPU graph contains an invalid neighbor");
                nns.push_back(nn);
            }
            out_graph.set_neighbours(i, nns);
            nns.clear();
        }

        entry_point = calculate_medoid(vecs, num_vecs, dim);
    } catch (std::bad_alloc& e) {
        std::cerr<<"Insufficient GPU memory to construct Cagra index with dataset on GPU.";
        throw std::runtime_error("FaissIndexBuilding:cagra GPU OOM !");
    } catch (raft::logic_error& e) {
        std::cerr<<"Likely OOM GPU Error.";
        throw std::runtime_error("FaissIndexBuilding:cagra GPU OOM !");
    }
}

template <typename T>
void build_vamana_gpu(T* vecs, size_t num_vecs, uint32_t dim,
                      const diskann::Metric compareMetric,
                      const disk_builder_extra_opts_t& opts,
                      const IndexWriteParameters& params,
                      uint32_t& entry_point,
                      InMemGraphStore& out_graph)
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, int8_t> ||
                  std::is_same_v<T, uint8_t>,
                  "build_vamana_gpu only supports float, int8_t, uint8_t");

    auto gpu_res = get_faiss_gpu_res(0);
    const raft::device_resources& raft_handle = _init_raft_handle(gpu_res.get());

    auto index_params = cuvs::neighbors::vamana::index_params();
    index_params.graph_degree = params.max_degree;
    index_params.visited_size = params.search_list_size;
    index_params.alpha = params.alpha;
    index_params.queue_size = params.max_occlusion_size;
    index_params.max_fraction = opts.graph_vamana_gpu_max_fraction;
    index_params.reverse_batchsize = 10'000;

    try{
        Timer timer;

        auto cuvs_vecs = detail::cuvs_ptr(vecs);
        using cuvs_t = std::remove_const_t<typename std::remove_pointer_t<decltype(cuvs_vecs)>>;

        auto device_data = raft::make_device_matrix<cuvs_t>(raft_handle, num_vecs, (size_t)dim);
        raft::copy(device_data.data_handle(),
                   cuvs_vecs,
                   num_vecs * dim,
                   raft_handle.get_stream());
        raft::resource::sync_stream(raft_handle);
        auto dataset = raft::make_device_matrix_view<const cuvs_t, uint32_t>(device_data.data_handle(), num_vecs, dim);

        auto index = cuvs::neighbors::vamana::index<cuvs_t, uint32_t>{
            cuvs::neighbors::vamana::build(raft_handle, index_params, dataset)};
        diskann::cout << timer.elapsed_seconds_for_step("build_graph_sec") << std::endl;

        auto device_graph = index.graph();

        auto graph = raft::make_host_matrix<uint32_t, uint32_t>(device_graph.extent(0), device_graph.extent(1));

        raft::copy(graph.data_handle(),
                   device_graph.data_handle(),
                   device_graph.size(),
                   raft_handle.get_stream());
        raft::resource::sync_stream(raft_handle);

        std::vector<location_t> nns;
        nns.reserve(params.max_degree);

        entry_point = calculate_medoid(vecs, num_vecs, dim);

        for (size_t i = 0; i < num_vecs; i++) {
            for (size_t j = 0; j < params.max_degree; j++) {
                auto nn = graph(i, j);
                if (nn != raft::upper_bound<uint32_t>())
                    nns.push_back(nn);

            }
            //FIX nodes without connections
            if (nns.empty()) {
                nns.push_back(entry_point);
            }
            out_graph.set_neighbours(i, nns);
            nns.clear();
        }

    } catch (std::bad_alloc& e) {
        std::cerr<<"Insufficient GPU memory to construct VAMANA index with dataset on GPU.";
        throw std::runtime_error("FaissIndexBuilding:vamana GPU OOM !");
    } catch (raft::logic_error& e) {
        std::cerr<<"Likely OOM GPU Error.";
        throw std::runtime_error("FaissIndexBuilding:vamana GPU OOM !");
    }

}

void build_hnsw_index(float* vecs, size_t num_vecs, uint32_t dim,
                      const diskann::Metric compareMetric,
                      const disk_builder_extra_opts_t& opts,
                      const IndexWriteParameters& params,
                      uint32_t& entry_point,
                      InMemGraphStore& out_graph)

{
    // HNSW in faiss: 2*M links on level 0 and M links on levels > 0
    faiss::IndexHNSWFlat index(dim, params.max_degree/2, faiss::METRIC_L2);
    index.verbose = true;
    index.hnsw.efConstruction = params.search_list_size;

    Timer timer;

    index.add((faiss::idx_t)num_vecs, vecs);

    //TODO is it better to use medoid here?
    entry_point = index.hnsw.entry_point;
    diskann::cout << timer.elapsed_seconds_for_step("build_graph_sec") << std::endl;


    //Take layer-0 from HNSW and put it into InMemGraphStore
    assert(index.ntotal == num_vecs);

    std::vector<location_t> nns;
    nns.reserve(params.max_degree);
    for (size_t i = 0; i < index.ntotal; ++i) {
        size_t begin, end;
        index.hnsw.neighbor_range(i, 0, &begin, &end);
        for (size_t j = begin; j < end; j++) {
            auto nn = index.hnsw.neighbors[j];
            if (nn != -1)
                nns.push_back(nn);
        }
        out_graph.set_neighbours(i, nns);
        nns.clear();
    }
}

//Override assign method and optionally use GPU to speedup index building.
struct IndexFlatForNSG : faiss::IndexFlat {
    explicit IndexFlatForNSG(int d, bool use_gpu=false,
                             size_t gpu_query_mem_limit = 0,
                             size_t gpu_vec_mem_limit = 0,
                             faiss::MetricType metric = faiss::METRIC_L2)
    : IndexFlat(d, metric),
    use_gpu_(use_gpu),
    gpu_query_mem_limit_(gpu_query_mem_limit),
    gpu_vec_mem_limit_(gpu_vec_mem_limit)


    {}

    void assign(faiss::idx_t n, const float* x, faiss::idx_t* labels, faiss::idx_t k = 1) const override{
        if (not use_gpu_) {
            faiss::IndexFlat::assign(n, x, labels, k);
        }else{
            auto gpu_res = get_faiss_gpu_res();


            faiss::gpu::GpuDistanceParams args;
            args.k = k;
            args.dims = d;
            args.vectors = (float*)codes.data();
            args.numVectors = ntotal;

            args.queries = x;
            args.numQueries = n;
            args.ignoreOutDistances = true;
            //It seems we still have to pass some buffer although ignoreOutDistances is set.
            std::vector<float> dist(k * n);
            args.outDistances = dist.data();
            args.outIndices = labels;
            args.device = faiss::gpu::getCurrentDevice();
            diskann::cout<<"FaissGPU use device: "<<args.device<<" for kNN search."<<std::endl;
            diskann::cout<<"Query memory limit: "<<gpu_query_mem_limit_<<", base memory limit: "<<gpu_vec_mem_limit_<<std::endl;

            faiss::gpu::bfKnn_tiling(gpu_res.get(), args, gpu_vec_mem_limit_, gpu_query_mem_limit_);
        }

    }


    bool use_gpu_;
    size_t gpu_vec_mem_limit_;
    size_t gpu_query_mem_limit_;

};

struct IndexNSGFlatGPU: faiss::IndexNSG{
    IndexNSGFlatGPU() {
        is_trained = true;
    }

    IndexNSGFlatGPU(int d, int R, bool use_gpu, size_t gpu_query_mem_limit, size_t gpu_vec_mem_limit, faiss::MetricType metric)
    : IndexNSG(new IndexFlatForNSG(d, use_gpu, gpu_query_mem_limit, gpu_vec_mem_limit, metric), R)
    {
        own_fields = true;
        is_trained = true;
    }

};



void build_nsg_index(float* vecs, size_t num_vecs, uint32_t dim,
                     const diskann::Metric compareMetric,
                     const disk_builder_extra_opts_t& opts,
                     const IndexWriteParameters& params,
                     uint32_t& entry_point,
                     InMemGraphStore& out_graph)
{

    IndexNSGFlatGPU index(dim, params.max_degree,
                          opts.graph_nsg_use_gpu, opts.graph_nsg_query_mem_limit, opts.graph_nsg_vec_mem_limit,
                          faiss::METRIC_L2);
    index.verbose = true;

    //use exact knn for building index.
    index.build_type = 0;
    /// K of KNN graph for building
    index.GK = std::min(512u, params.max_degree * 2);
    index.nsg.L = params.search_list_size;
    index.nsg.C = params.max_occlusion_size;

    Timer timer;
    index.add((faiss::idx_t)num_vecs, vecs);

    entry_point = index.nsg.enterpoint;
    diskann::cout << timer.elapsed_seconds_for_step("build_graph_sec") << std::endl;

    assert(index.nsg.final_graph->K == params.max_degree);
    std::vector<location_t> nns(params.max_degree);

    for (size_t i = 0; i < index.ntotal; ++i) {
        auto cnt = index.nsg.final_graph->get_neighbors(i, (int32_t*)nns.data());
        out_graph.set_neighbours(i, std::span(nns.begin(), nns.begin()+cnt));
    }


}

void print_graph_stat(const InMemGraphStore& graph, size_t num_points, const std::string& log_prefix)
{
    size_t max = 0, min = SIZE_MAX, total = 0, less2cnt = 0;
    for (size_t i = 0; i < num_points; i++)
    {
        const auto &pool = graph.get_neighbours((location_t)i);
        max = std::max(max, pool.size());
        min = std::min(min, pool.size());
        total += pool.size();
        if (pool.size() < 2)
            less2cnt++;
    }
    diskann::cout<<log_prefix << ": max:" << max
                  << "  avg:" << (float)total / (float)(num_points)
                  << "  min:" << min << "  count(deg<2):" << less2cnt << std::endl;
}

template <typename T>
void dispatch_index_building_impl(const disk_builder_extra_opts_t& opts, T* base_data, size_t num_points, size_t dim,
                                  const std::string& data_description, const Metric compareMetric,
                                  const IndexWriteParameters& params, const std::string& index_out_path)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissIndexBuilding: Inner_product is not supported for now!");
    }
    if (base_data == nullptr)
        throw std::runtime_error("FaissIndexBuilding: base data must not be null");

    InMemGraphStore graph(num_points, params.max_degree);

    uint32_t entry_point;
    if (opts.graph == "hnsw") {
        diskann::cout << "Build HNSW index from " << data_description << std::endl;
        if constexpr (std::is_same_v<T, float>) {
            build_hnsw_index(base_data, num_points, dim, compareMetric, opts, params, entry_point, graph);
        } else {
            diskann::cout << "Warning: HNSW requires float data. Converting "
                          << typeid(T).name() << " to float. This doubles memory."
                          << std::endl;
            auto float_data = std::make_unique<float[]>(num_points * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < num_points * dim; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_hnsw_index(float_data.get(), num_points, dim, compareMetric, opts, params, entry_point, graph);
        }
    }else if(opts.graph == "nsg"){
        diskann::cout << "Build NSG index from " << data_description << std::endl;
        if constexpr (std::is_same_v<T, float>) {
            build_nsg_index(base_data, num_points, dim, compareMetric, opts, params, entry_point, graph);
        } else {
            diskann::cout << "Warning: NSG requires float data. Converting "
                          << typeid(T).name() << " to float. This doubles memory."
                          << std::endl;
            auto float_data = std::make_unique<float[]>(num_points * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < num_points * dim; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_nsg_index(float_data.get(), num_points, dim, compareMetric, opts, params, entry_point, graph);
        }
    }else if(opts.graph == "cagra"){
        diskann::cout << "Build CAGRA index from " << data_description << std::endl;
        build_cagra_index(base_data, num_points, dim, compareMetric, opts, params, entry_point, graph);
    }
    else if(opts.graph == "vamana_gpu"){
        diskann::cout << "Build vamana with CUVs implementation from " << data_description << std::endl;
        if constexpr (std::is_same_v<T, diskann::float16_t>) {
            diskann::cout << "Warning: vamana_gpu does not support float16_t natively. Converting to float."
                          << std::endl;
            auto float_data = std::make_unique<float[]>(num_points * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < num_points * dim; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_vamana_gpu(float_data.get(), num_points, dim, compareMetric, opts, params, entry_point, graph);
        } else {
            build_vamana_gpu(base_data, num_points, dim, compareMetric, opts, params, entry_point, graph);
        }
    }else
    {
        throw std::runtime_error("FaissIndexBuilding: Graph type is not supported " + opts.graph);
    }

    print_graph_stat(graph, num_points, "Index built with degree");
    graph.store(index_out_path, num_points, 0, entry_point);
}

template <typename T>
void dispatch_index_building(const disk_builder_extra_opts_t& opts, T* base_data, size_t num_points, size_t dim,
                             const Metric compareMetric, const IndexWriteParameters& params,
                             const std::string& index_out_path)
{
    dispatch_index_building_impl(opts, base_data, num_points, dim, "in-memory buffer", compareMetric, params,
                                 index_out_path);
}

template <typename T>
void dispatch_index_building(const disk_builder_extra_opts_t& opts, const fbin_file_t& data_file,
                             const Metric compareMetric, const IndexWriteParameters& params,
                             const std::string& index_out_path)
{
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    dispatch_index_building_impl(opts, mmaped_data_file.buf_as<T>(), data_file.num_points, data_file.dim,
                                 data_file.path, compareMetric, params, index_out_path);
}

// Explicit instantiations
template uint32_t calculate_medoid(float* vecs, size_t num_vecs, uint32_t dim);
template uint32_t calculate_medoid(int8_t* vecs, size_t num_vecs, uint32_t dim);
template uint32_t calculate_medoid(uint8_t* vecs, size_t num_vecs, uint32_t dim);
template uint32_t calculate_medoid(diskann::float16_t* vecs, size_t num_vecs, uint32_t dim);

template void build_cagra_index(float* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);
template void build_cagra_index(int8_t* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);
template void build_cagra_index(uint8_t* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);
template void build_cagra_index(diskann::float16_t* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);

template void build_vamana_gpu(float* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);
template void build_vamana_gpu(int8_t* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);
template void build_vamana_gpu(uint8_t* vecs, size_t num_vecs, uint32_t dim, const diskann::Metric, const disk_builder_extra_opts_t&, const IndexWriteParameters&, uint32_t&, InMemGraphStore&);

template void dispatch_index_building<float>(const disk_builder_extra_opts_t&, const fbin_file_t&, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<int8_t>(const disk_builder_extra_opts_t&, const fbin_file_t&, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<uint8_t>(const disk_builder_extra_opts_t&, const fbin_file_t&, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<diskann::float16_t>(const disk_builder_extra_opts_t&, const fbin_file_t&, const Metric, const IndexWriteParameters&, const std::string&);

template void dispatch_index_building<float>(const disk_builder_extra_opts_t&, float*, size_t, size_t, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<int8_t>(const disk_builder_extra_opts_t&, int8_t*, size_t, size_t, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<uint8_t>(const disk_builder_extra_opts_t&, uint8_t*, size_t, size_t, const Metric, const IndexWriteParameters&, const std::string&);
template void dispatch_index_building<diskann::float16_t>(const disk_builder_extra_opts_t&, diskann::float16_t*, size_t, size_t, const Metric, const IndexWriteParameters&, const std::string&);

}
