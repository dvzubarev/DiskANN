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




#include <cstdint>
#include <memory>
#include <type_traits>

namespace diskann{

// CUVS uses CUDA 'half' (__half) for fp16. diskann::float16_t (_Float16) is a
// distinct type with the same 2-byte IEEE-754 binary16 layout, so a
// reinterpret_cast is safe for handing raw buffers to CUVS: cuvs only uses the
// pointer to feed cudaMemcpy (raw byte copy) into device memory, and the host
// never reads through the half* pointer.
static_assert(sizeof(diskann::float16_t) == sizeof(half),  "float16 size mismatch");
static_assert(alignof(diskann::float16_t) == alignof(half), "float16 alignment mismatch");
static_assert(std::is_trivially_copyable_v<half>,
             "cuvs half must be trivially copyable (required for cudaMemcpy)");
static_assert(std::is_trivially_copyable_v<diskann::float16_t>,
             "diskann::float16_t must be trivially copyable");
static_assert(std::is_standard_layout_v<half>,
             "cuvs half must be standard-layout (no ABI padding/vptr)");

namespace detail{
    template <typename T>
    struct cuvs_fp16_helper {
        using type = T;
        static const T* ptr(const T* p) { return p; }
        static T* ptr(T* p) { return p; }
    };

    template <>
    struct cuvs_fp16_helper<diskann::float16_t> {
        using type = half;
        static const type* ptr(const diskann::float16_t* p) { return reinterpret_cast<const type*>(p); }
        static type* ptr(diskann::float16_t* p) { return reinterpret_cast<type*>(p); }
    };

    template <typename T>
    auto cuvs_ptr(const T* p) -> decltype(cuvs_fp16_helper<T>::ptr(p)) {
        return cuvs_fp16_helper<T>::ptr(p);
    }
}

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

    auto gpu_res = get_faiss_gpu_res(0);
    const raft::device_resources& raft_handle = _init_raft_handle(gpu_res.get());

    faiss::gpu::GpuIndexCagraConfig cfg;
    auto index_params = cuvs::neighbors::cagra::index_params();
    index_params.attach_dataset_on_build = false;
    index_params.guarantee_connectivity = opts.graph_cagra_ensure_conn;
    index_params.graph_degree = params.max_degree;
    size_t mf, mt;
    cudaMemGetInfo(&mf, &mt);
    double peak_usage_mem_b = mf - ( 2ul << 30 );
    //see https://docs.rapids.ai/api/cuvs/stable/indexes/cagra/#build-peak-memory-usage
    size_t max_intermediate_degree =(peak_usage_mem_b / (double) num_vecs - 4) / (sizeof(uint32_t) + 1);
    // intermediate_graph_degree controls nn-descent's internal candidate set
    // during KNN-graph construction. cuvs's own default is 128 and the
    // nn-descent docs recommend intermediate_graph_degree >= 1.5 *
    // graph_degree. Prefer an explicit override if provided, otherwise a
    // cagra-aware default.
    //
    // ceil(1.5 * max_degree) via integer math: (3*R + 1) / 2.
    size_t temp_inter = opts.graph_cagra_intermediate_graph_degree > 0
        ? opts.graph_cagra_intermediate_graph_degree
        : std::max<size_t>(128, (3 * (size_t)params.max_degree + 1) / 2);
    // Clamp to at least 8 so a tight-GPU-memory situation cannot drive the
    // intermediate graph degree to 0 (which would break nn-descent / ivf-pq
    // graph building). 8 is the smallest multiple-of-8 ROUND_DOWN can produce.
    size_t chosen_inter = ROUND_DOWN(std::min(max_intermediate_degree, temp_inter), 8);
    if (chosen_inter < 8) {
        throw std::runtime_error(
            "FaissIndexBuilding:cagra: too little free GPU memory ("
            + std::to_string(mf / (1024 * 1024)) + " MiB free) to choose a valid "
            "intermediate_graph_degree (max_intermediate_degree="
            + std::to_string(max_intermediate_degree) + ").");
    }
    index_params.intermediate_graph_degree = chosen_inter;

    diskann::cout << "Cagra: free mem MiB"<<mf/1024/1024<<"  guarantee_connectivity="<<index_params.guarantee_connectivity
    <<", graph_degree="<<params.max_degree<<std::endl;
    diskann::cout << "Cagra: intermediate_degree="<<index_params.intermediate_graph_degree<<
    ", max_intermediate_degree="<<max_intermediate_degree
    <<", requested_intermediate_degree="<<temp_inter<< std::endl;

    if (opts.graph_cagra_build_type == "nndescent") {
        if (not cuvs::neighbors::nn_descent::has_enough_device_memory(raft_handle, raft::matrix_extent<int64_t>(num_vecs, dim))) {
            throw std::runtime_error("Not enough GPU memory for nndescent.");
        }
        cuvs::neighbors::cagra::graph_build_params::nn_descent_params
        graph_build_params(index_params.intermediate_graph_degree);

        graph_build_params.max_iterations = opts.graph_cagra_nndescent_iters;
        index_params.graph_build_params = graph_build_params;
        diskann::cout << "Cagra: knn-build algo=nndescent, max_iters="<<graph_build_params.max_iterations<<std::endl;
    }else if(opts.graph_cagra_build_type == "ivfpq"){
        cuvs::neighbors::cagra::graph_build_params::ivf_pq_params graph_build_params(raft::matrix_extent<int64_t>(num_vecs, dim));
        if (opts.graph_cagra_ivfpq_nprobes) {
            graph_build_params.search_params.n_probes = opts.graph_cagra_ivfpq_nprobes;
        }
        if (opts.graph_cagra_ivfpq_nlists) {
            graph_build_params.build_params.n_lists = opts.graph_cagra_ivfpq_nlists;
        }
        graph_build_params.build_params.pq_dim = opts.graph_cagra_ivfpq_pq_dim;
        graph_build_params.build_params.pq_bits = 8;
        graph_build_params.build_params.kmeans_trainset_fraction = 0.25;

        index_params.graph_build_params = graph_build_params;

        diskann::cout << "Cagra: knn-build algo=ivf-pq, nlist="<<graph_build_params.build_params.n_lists
        <<", pqdim="<<graph_build_params.build_params.pq_dim<<", pqbits="<<graph_build_params.build_params.pq_bits
        <<", n_probes="<<graph_build_params.search_params.n_probes<<std::endl;
    }else{
        throw std::runtime_error("FaissIndexBuilding: Unknown cagra build method: " + opts.graph_cagra_build_type);
    }

    try{
        Timer timer;

        auto cuvs_vecs = detail::cuvs_ptr(vecs);
        using cuvs_t = std::remove_const_t<typename std::remove_pointer_t<decltype(cuvs_vecs)>>;

        auto dataset = raft::make_host_matrix_view<const cuvs_t, int64_t>(cuvs_vecs, num_vecs, (size_t)dim);
        auto index = cuvs::neighbors::cagra::index<cuvs_t, uint32_t>{
            cuvs::neighbors::cagra::build(raft_handle, index_params, dataset)};
        diskann::cout << timer.elapsed_seconds_for_step("build_graph_sec") << std::endl;

        auto device_graph = index.graph();

        auto graph = raft::make_host_matrix<uint32_t, int64_t, raft::row_major>(device_graph.extent(0), device_graph.extent(1));
        raft::copy(graph.data_handle(),
                   device_graph.data_handle(),
                   device_graph.size(),
                   raft::resource::get_cuda_stream(raft_handle));
        raft::resource::sync_stream(raft_handle);

        std::vector<location_t> nns;
        nns.reserve(params.max_degree);

        entry_point = calculate_medoid(vecs, num_vecs, dim);

        if (num_vecs != index.size()) {
            throw std::runtime_error(
                "FaissIndexBuilding:cagra: built index size ("
                + std::to_string(index.size())
                + ") does not match input num_vecs ("
                + std::to_string(num_vecs) + ")");
        }
        if (params.max_degree != index.graph_degree()) {
            throw std::runtime_error(
                "FaissIndexBuilding:cagra: built graph_degree ("
                + std::to_string(index.graph_degree())
                + ") does not match params.max_degree ("
                + std::to_string(params.max_degree) + ")");
        }
        for (size_t i = 0; i < num_vecs; i++) {
            for (size_t j = 0; j < params.max_degree; j++) {
                auto nn = graph(i, j);
                nns.push_back(nn);

            }
            out_graph.set_neighbours(i, nns);
            nns.clear();
        }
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
void dispatch_index_building (const disk_builder_extra_opts_t& opts,
                              const fbin_file_t& data_file,
                              const Metric compareMetric,
                              const IndexWriteParameters& params,
                              const std::string& index_out_path)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissIndexBuilding: Inner_product is not supported for now!");
    }

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    T* base_data = mmaped_data_file.buf_as<T>();

    InMemGraphStore graph(data_file.num_points, params.max_degree);

    uint32_t entry_point;
    if (opts.graph == "hnsw") {
        diskann::cout << "Build HNSW index from " << data_file.path << std::endl;
        if constexpr (std::is_same_v<T, float>) {
            build_hnsw_index(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                             params, entry_point, graph);
        } else {
            size_t n = data_file.num_points;
            size_t d = data_file.dim;
            diskann::cout << "Warning: HNSW requires float data. Converting "
                          << typeid(T).name() << " to float. This doubles memory."
                          << std::endl;
            auto float_data = std::make_unique<float[]>(n * d);
            #pragma omp parallel for
            for (size_t i = 0; i < n * d; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_hnsw_index(float_data.get(), n, d, compareMetric, opts, params, entry_point, graph);
        }
    }else if(opts.graph == "nsg"){
        diskann::cout << "Build NSG index from " << data_file.path << std::endl;
        if constexpr (std::is_same_v<T, float>) {
            build_nsg_index(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                            params, entry_point, graph);
        } else {
            size_t n = data_file.num_points;
            size_t d = data_file.dim;
            diskann::cout << "Warning: NSG requires float data. Converting "
                          << typeid(T).name() << " to float. This doubles memory."
                          << std::endl;
            auto float_data = std::make_unique<float[]>(n * d);
            #pragma omp parallel for
            for (size_t i = 0; i < n * d; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_nsg_index(float_data.get(), n, d, compareMetric, opts, params, entry_point, graph);
        }
    }else if(opts.graph == "cagra"){
        diskann::cout << "Build CAGRA index from " << data_file.path << std::endl;
        build_cagra_index(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                          params, entry_point, graph);
    }
    else if(opts.graph == "vamana_gpu"){
        diskann::cout << "Build vamana with CUVs implementation from " << data_file.path << std::endl;
        if constexpr (std::is_same_v<T, diskann::float16_t>) {
            diskann::cout << "Warning: vamana_gpu does not support float16_t natively. Converting to float."
                          << std::endl;
            size_t n = data_file.num_points;
            size_t d = data_file.dim;
            auto float_data = std::make_unique<float[]>(n * d);
            #pragma omp parallel for
            for (size_t i = 0; i < n * d; i++) {
                float_data[i] = static_cast<float>(base_data[i]);
            }
            build_vamana_gpu(float_data.get(), n, d, compareMetric, opts, params, entry_point, graph);
        } else {
            build_vamana_gpu(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                             params, entry_point, graph);
        }
    }else
    {
        throw std::runtime_error("FaissIndexBuilding: Graph type is not supported " + opts.graph);
    }

    print_graph_stat(graph, data_file.num_points, "Index built with degree");

    graph.store(index_out_path, data_file.num_points, 0, entry_point);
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

}
