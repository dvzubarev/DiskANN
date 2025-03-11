#include "faiss_graph_builders.h"

#include <faiss/IndexHNSW.h>
#include <faiss/IndexNSG.h>
#include <faiss/gpu/GpuDistance.h>



#include "faiss_gpu_utils.h"
#include "utils.h"
#include "timer.h"




#include <memory>

namespace diskann{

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

    //TODO try to avoid copying data here
    //faiss copies vecs them to the storage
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

    //use exact knn for building
    index.build_type = 0;
    /// K of KNN graph for building
    index.GK = std::min(512u, params.max_degree * 2);
    index.nsg.L = params.search_list_size;
    index.nsg.C = params.max_occlusion_size;

    Timer timer;
    //TODO try to avoid copying data here
    //faiss copies vecs them to the storage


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

void dispatch_index_building (const disk_builder_extra_opts_t& opts,
                              const fbin_file_t& data_file,
                              const Metric compareMetric,
                              const IndexWriteParameters& params,
                              const std::string& index_out_path)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissIndexBuilding: Inner_product is not supported for now!");
    }

    std::unique_ptr<float[]> base_data_guard = load_vecs_from_data_file(data_file);
    float* base_data = base_data_guard.get();

    InMemGraphStore graph(data_file.num_points, params.max_degree);

    uint32_t entry_point;
    if (opts.graph == "hnsw") {
        diskann::cout << "Build HNSW index from " << data_file.path << std::endl;

        build_hnsw_index(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                         params, entry_point, graph);
    }else if(opts.graph == "nsg"){
        diskann::cout << "Build NSG index from " << data_file.path << std::endl;
        build_nsg_index(base_data, data_file.num_points, data_file.dim, compareMetric, opts,
                        params, entry_point, graph);
    }
    else{
        throw std::runtime_error("FaissIndexBuilding: Graph type is not supported " + opts.graph);
    }

    print_graph_stat(graph, data_file.num_points, "Index built with degree");

    graph.store(index_out_path, data_file.num_points, 0, entry_point);


}


}
