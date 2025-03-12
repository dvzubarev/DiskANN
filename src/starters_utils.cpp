#include "starters_utils.h"

#include "utils.h"
#include "timer.h"
#include "faiss_gpu_utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/Clustering.h>
#include <faiss/utils/distances.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuDistance.h>


#include "in_mem_graph_store.h"
#include "faiss_graph_builders.h"


namespace diskann{

void faiss_clusterize(float* vecs, size_t num_train, uint32_t dim,
                      const diskann::Metric compareMetric,
                      const disk_builder_extra_opts_t& opts,
                      const std::string& out_file)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissClusterize: Inner_product is not supported for now!");
    }
    diskann::cout << "Clusterize " << num_train << " vecs ("<< dim<<" dim) using faiss K-means." << std::endl;

    faiss::ClusteringParameters cp;
    cp.niter = 10;
    cp.nredo = 1;
    cp.verbose = true;
    cp.spherical = false;
    cp.min_points_per_centroid = 30;
    cp.max_points_per_centroid = 256;
    // if (compareMetric == diskann::Metric::INNER_PRODUCT)
    //     cp.spherical = true;
    faiss::Clustering kMeans(dim, opts.create_n_starters, cp);
    try{
        //Support Gpu index?
        faiss::IndexFlat index(dim, faiss::METRIC_L2);
        kMeans.train(num_train, vecs, index);
    }catch(const std::exception& e){
        diskann::cerr<<"Unexpected error while clustering:"<<e.what()<<std::endl;
        throw diskann::ANNException("Clustering fatal error", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    diskann::save_bin(out_file, kMeans.centroids.data(), opts.create_n_starters, dim);
}

void prepend_starters(float* starter_vecs, size_t starters_num, uint32_t dim,
                      const std::string & data_file_to_use,
                      const std::string& out_data_file)
{
    constexpr size_t read_blk_size = 64 * 1024 * 1024;
    cached_ifstream base_reader(data_file_to_use, read_blk_size);
    cached_ofstream base_writer(out_data_file, read_blk_size);
    uint32_t basenpts;
    uint32_t basedim;
    base_reader.read((char *)&basenpts, sizeof(uint32_t));
    base_reader.read((char *)&basedim, sizeof(uint32_t));

    if (dim != basedim){
        throw diskann::ANNException("Starters dim does not match with base vectors dim!", -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    uint32_t total_vec_num = starters_num + basenpts;

    base_writer.write((char*)&total_vec_num, sizeof(uint32_t));
    base_writer.write((char*)&dim, sizeof(uint32_t));
    base_writer.write((char*)starter_vecs, starters_num * dim * sizeof(float));

    size_t fsize = basenpts * basedim * sizeof(float);
    if ( fsize != base_reader.get_file_size() - 8 ){
        throw diskann::ANNException("PrependStarters: logic error file sizes do not match!", -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    size_t num_blocks = DIV_ROUND_UP(fsize, read_blk_size);
    std::unique_ptr<char[]> pdump(new char[read_blk_size]);

    for (uint64_t i = 0; i < num_blocks; i++)
    {
        size_t cur_block_size =
            read_blk_size > fsize - (i * read_blk_size) ? fsize - (i * read_blk_size) : read_blk_size;
        base_reader.read(pdump.get(), cur_block_size);
        base_writer.write(pdump.get(), cur_block_size);
    }
    base_writer.close();

}

uint32_t create_or_prepend_starters (const std::string &data_file_to_use,
                                     const std::string &starters_vecs_path,
                                     const diskann::Metric compareMetric,
                                     const disk_builder_extra_opts_t& opts,
                                     std::string& new_data_file)
{

    //If starters_vecs_path file does not exist train on data_file_to_use and
    //save starters to the starters_vecs_path. If it exists load vectors from it,
    //prepend to the vectors from the data_file_to_use and save to the new_data_file.

    if (opts.create_n_starters > 0 and !file_exists(starters_vecs_path)){
        diskann::cout << "Clusterize " << data_file_to_use << " to obtain starter vectors." << std::endl;
        size_t vec_num, vec_dim;
        float* train_data;
        std::unique_ptr<float[]> train_data_guard;
        diskann::load_bin<float>(data_file_to_use, train_data, vec_num, vec_dim);
        train_data_guard.reset(train_data);
        //TODO add timer
        faiss_clusterize(train_data, vec_num, vec_dim, compareMetric, opts, starters_vecs_path);
        diskann::cout<<" Written "<<opts.create_n_starters<<" to the "<< starters_vecs_path<< " file";
        return opts.create_n_starters;
    }else if (file_exists(starters_vecs_path)){
        size_t vec_num, vec_dim;
        float* starter_vecs;
        std::unique_ptr<float[]> starter_vecs_guard;
        diskann::load_bin<float>(starters_vecs_path, starter_vecs, vec_num, vec_dim);
        starter_vecs_guard.reset(starter_vecs);
        diskann::cout << "Loaded " << vec_num << " starters from " <<starters_vecs_path<< std::endl;
        new_data_file = starters_vecs_path + "_with_data.fbin";
        prepend_starters(starter_vecs, vec_num, vec_dim, data_file_to_use, new_data_file);
        diskann::cout<< "Starters " << vec_num << " were prepended to "
        <<data_file_to_use<<" and saved to "<<new_data_file<<std::endl;
        return vec_num;
    }
    return 0;



}

//It holds distances between current starter and all its neighbours.
//Also this helper is used to calculate distances between neighbours.
struct prune_helper_t
{

    prune_helper_t(float* data, size_t dim, std::span<float> cur_starter_dists)
    : data_(data), dim_(dim), dists_(cur_starter_dists)
    {
        assert(std::is_sorted(dists_.begin(), dists_.end()));
    }

    float get_nn_dist(size_t nn_idx)const
    {
        return dists_[nn_idx];
    }

    float dist_between_nns(size_t base_idx1, size_t base_idx2)const
    {
        float dist;
        faiss::fvec_L2sqr_ny(&dist, data_ + base_idx1, data_ + base_idx2, dim_, 1);
        return dist;
    }

    float* data_;
    std::span<float> dists_;
    size_t dim_;

};

//adapted from index::occlude_list
std::vector<location_t> prune_starter_nns(std::span<int64_t> pool, const prune_helper_t& ph, size_t R, float alpha = 1.2){
    if (pool.size() == 0)
        return std::vector<location_t>();


    std::vector<location_t> result;
    std::vector<float> occlude_factor;
    // Initialize occlude_factor to pool.size() many 0.0f values for correctness
    occlude_factor.insert(occlude_factor.end(), pool.size(), 0.0f);

    float cur_alpha = 1;
    while (cur_alpha <= alpha && result.size() < R)
    {
        for (auto iter = pool.begin(); result.size() < R && iter != pool.end(); ++iter)
        {
            if (occlude_factor[iter - pool.begin()] > cur_alpha)
            {
                continue;
            }
            // Set the entry to float::max so that is not considered again
            occlude_factor[iter - pool.begin()] = std::numeric_limits<float>::max();

            result.push_back(*iter);

            // Update occlude factor for points from iter+1 to pool.end()
            for (auto iter2 = iter + 1; iter2 != pool.end(); iter2++)
            {
                auto t = iter2 - pool.begin();
                if (occlude_factor[t] > alpha)
                    continue;
                float djk = ph.dist_between_nns(*iter2, *iter);
                occlude_factor[t] = (djk == 0) ? std::numeric_limits<float>::max()
                                               : std::max(occlude_factor[t], ph.get_nn_dist(t) / djk);
            }
        }
        cur_alpha *= 1.2f;
    }
    return result;

}


void assign_points_to_starters(const disk_builder_extra_opts_t& opts,
                               float* starter_vecs, size_t starters_num, uint32_t dim,
                               size_t R,
                               const fbin_file_t& data_file,
                               const std::string& out_data_file,
                               bool use_gpu=true)
{

    //TODO do not load all points from data_file_to_use at once.
    std::unique_ptr<float[]> base_vecs_guard = load_vecs_from_data_file(data_file);
    float* base_vecs = base_vecs_guard.get();


    size_t C = opts.starters_nns_max_cands;
    std::vector<float> dist(C * starters_num);
    std::vector<int64_t> idxs(C * starters_num);

    if (opts.starters_nns_degree) {
        R = opts.starters_nns_degree;
    }

    if( C < R ){
        throw diskann::ANNException("R should be <= than C in starters assigning", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    diskann::cout<<"Calculate k="<<C<<" nearest points for "<<starters_num<<" starters among "<<data_file.num_points
    <<" all points to select R="<<R<<" neighbors."<<std::endl;
    if (not use_gpu){
        faiss::knn_L2sqr(starter_vecs, base_vecs, dim, starters_num, data_file.num_points, C, dist.data(), idxs.data());
    }else{
        auto gpu_res = get_faiss_gpu_res();
        int device = faiss::gpu::getCurrentDevice();

        faiss::gpu::GpuDistanceParams args;
        args.k = C;
        args.dims = dim;
        args.vectors = base_vecs;
        args.numVectors = data_file.num_points;
        args.queries = starter_vecs;
        args.numQueries = starters_num;
        args.outDistances = dist.data();
        args.outIndices = idxs.data();
        args.device = device;
        faiss::gpu::bfKnn(gpu_res.get(), args);
    }


    InMemGraphStore starters_graph(starters_num, R);
    for (auto i=0; i < starters_num; ++i){

        std::vector<location_t> nns;
        if (opts.starters_nns_prune_alpha >= 1) {
            prune_helper_t ph(base_vecs, data_file.dim, std::span(dist.data() + i * C, dist.data()+(i+1)*C));
            nns = prune_starter_nns(std::span(idxs.data() + i * C, idxs.data()+(i+1)*C), ph, R, opts.starters_nns_prune_alpha);
        }else{
            //assume that all ids fit into uint32.
            nns.resize(R);
            std::transform(idxs.data() + i * C, idxs.data() + R + i * C, nns.begin(),
                           [](int64_t idx){ return static_cast<uint32_t>(idx);});

        }

        starters_graph.set_neighbours(i, nns);
    }
    print_graph_stat(starters_graph, starters_num, "Starters built with degree");

    starters_graph.store(out_data_file, starters_num, 0, 0);
}

uint32_t create_or_assign_starters (const fbin_file_t& data_file,
                                    const std::string &starters_vecs_path,
                                    const diskann::Metric compareMetric,
                                    size_t R,
                                    const disk_builder_extra_opts_t& opts)
{

    //If starters_vecs_path file does not exist train on data_file_to_use and
    //save starters to the starters_vecs_path.
    //If it exists assign to every starter up to R points from data_file_to_use and save result to the new_data_file.

    if (opts.create_n_starters > 0 and !file_exists(starters_vecs_path)){
        diskann::cout << "Clusterize " << data_file.path << " to obtain starter vectors." << std::endl;
        std::unique_ptr<float[]> train_data_guard {load_vecs_from_data_file(data_file)};
        float* train_data = train_data_guard.get();
        //TODO add timer
        faiss_clusterize(train_data, data_file.num_points, data_file.dim, compareMetric, opts, starters_vecs_path);
        diskann::cout<<" Written "<<opts.create_n_starters<<" to the "<< starters_vecs_path<< " file";
        return opts.create_n_starters;
    }else if (file_exists(starters_vecs_path)){
        size_t vec_num, vec_dim;
        float* starter_vecs;
        std::unique_ptr<float[]> starter_vecs_guard;
        diskann::load_bin<float>(starters_vecs_path, starter_vecs, vec_num, vec_dim);
        starter_vecs_guard.reset(starter_vecs);
        diskann::cout << "Loaded " << vec_num << " starters from " <<starters_vecs_path<< std::endl;
        auto out_file = starters_vecs_path + "_graph.bin";
        assign_points_to_starters(opts, starter_vecs, vec_num, vec_dim, R, data_file, out_file);
        diskann::cout<< "All starters " << vec_num << " link to "<<R<<" neighbors from "
        <<data_file.path<<" and saved to "<<out_file<<std::endl;
        return vec_num;
    }
    return 0;



}

}
