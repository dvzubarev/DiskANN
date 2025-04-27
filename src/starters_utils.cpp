#include "starters_utils.h"

#include "utils.h"
#include "timer.h"
#include "faiss_gpu_utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/Clustering.h>
#include <faiss/utils/distances.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuDistance.h>
#include <faiss/gpu/GpuIndexFlat.h>

#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/device_mdarray.hpp>

#include <raft/core/device_resources.hpp>


#include "in_mem_graph_store.h"
#include "faiss_graph_builders.h"

#include <unordered_set>
#include <ranges>


namespace diskann{
void faiss_clusterize(float* vecs, size_t num_train, uint32_t dim,
                      const diskann::Metric compareMetric,
                      const disk_builder_extra_opts_t& opts,
                      const std::string& out_file,
                      bool use_gpu = true)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissClusterize: Inner_product is not supported for now!");
    }
    diskann::cout << "Clusterize (spherical? "<<opts.starters_clust_spherical<<") " << num_train << " vecs ("<< dim<<" dim) using faiss K-means." << std::endl;

    faiss::ClusteringParameters cp;
    cp.niter = 20;
    cp.nredo = 1;
    cp.verbose = true;
    cp.spherical = opts.starters_clust_spherical;
    cp.min_points_per_centroid = 20;
    cp.max_points_per_centroid = 1024;
    faiss::Clustering kMeans(dim, opts.create_n_starters, cp);
    try{
        if (use_gpu and gpu_avail()){
            diskann::cout<<"Clusterize on GPU"<<std::endl;
            std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res = get_faiss_gpu_res();
            faiss::gpu::GpuIndexFlatL2 index(gpu_res.get(), dim);
            kMeans.train(num_train, vecs, index);
        }else{
            faiss::IndexFlat index(dim, faiss::METRIC_L2);
            kMeans.train(num_train, vecs, index);
        }
    }catch(const std::exception& e){
        diskann::cerr<<"Unexpected error while clustering:"<<e.what()<<std::endl;
        throw diskann::ANNException("Clustering fatal error", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    diskann::save_bin(out_file, kMeans.centroids.data(), opts.create_n_starters, dim);
}

void cuvs_clusterize(float* vecs, size_t num_train, uint32_t dim,
                     const diskann::Metric compareMetric,
                     const disk_builder_extra_opts_t& opts,
                     const std::string& out_file, bool use_gpu = true)
{
    if (not use_gpu) {
        throw diskann::ANNException("Kmeans++ or balanced kmeans works only on GPU.", -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    if (not gpu_avail()) {
        throw diskann::ANNException("GPU is not available for clustering.", -1, __FUNCSIG__, __FILE__, __LINE__);

    }
    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res = get_faiss_gpu_res();
    auto resources = gpu_res->getResources();
    auto device = 0;
    resources->initializeForDevice(device);
    const raft::resources& raft_handle = resources->getRaftHandleCurrentDevice();

    size_t mf, mt;
    cudaMemGetInfo(&mf, &mt);
    auto device_mem_needed = num_train * dim * 4 + opts.create_n_starters * dim * 4;
    if (device_mem_needed > mf) {
        auto possib_train_num = mf - opts.create_n_starters * dim * 4;
        possib_train_num = possib_train_num / dim / 4;
        throw diskann::ANNException("cuvs_clusters: reduce train size to " + std::to_string(possib_train_num),
                                    -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    auto train_data = raft::make_device_matrix<float, int64_t>(raft_handle, num_train, dim);
    raft::copy(train_data.data_handle(),
               vecs,
               num_train * dim,
               raft::resource::get_cuda_stream(raft_handle));
    auto centroids = raft::make_device_matrix<float, int64_t>(raft_handle, opts.create_n_starters, dim);


    if (opts.starters_clusterize_algo == "kmeans++") {
        diskann::cout << "Clusterize  " << num_train << " vecs ("<< dim<<" dim) using cuvs K-means++." << std::endl;

        auto params = cuvs::cluster::kmeans::params();
        params.n_clusters = opts.create_n_starters;
        params.verbosity = rapids_logger::level_enum::debug;

        auto inertia = raft::make_host_scalar<float>(0);
        auto n_iter  = raft::make_host_scalar<int64_t>(0);

        cuvs::cluster::kmeans::fit(raft_handle,
                                   params,
                                   raft::make_device_matrix_view<const float, int64_t>(train_data.data_handle(), num_train, dim),
                                   std::nullopt,
                                   raft::make_device_matrix_view<float, int64_t>(centroids.data_handle(), params.n_clusters, dim),
                                   inertia.view(),
                                   n_iter.view());
        diskann::cout<<"Clustering done, num of iters="<<n_iter(0)<<", inertia="<<inertia(0)<<std::endl;


    }else if(opts.starters_clusterize_algo == "bal-kmeans"){
        diskann::cout << "Clusterize  " << num_train << " vecs ("<< dim<<" dim) using balanced K-means." << std::endl;

        auto params = cuvs::cluster::kmeans::balanced_params();
        params.n_iters = 20;
        params.metric = cuvs::distance::DistanceType::L2Expanded;
        cuvs::cluster::kmeans::fit(raft_handle,
                                   params,
                                   raft::make_device_matrix_view<const float, int64_t>(train_data.data_handle(), num_train, dim),
                                   raft::make_device_matrix_view<float, int64_t>(centroids.data_handle(), opts.create_n_starters, dim));
    }
    auto host_centrs = raft::make_host_matrix<float, int64_t>(opts.create_n_starters, dim);
    raft::copy(host_centrs.data_handle(),
               centroids.data_handle(),
               centroids.size(),
               raft::resource::get_cuda_stream(raft_handle));
    raft::resource::sync_stream(raft_handle);


    diskann::save_bin(out_file, host_centrs.data_handle(), opts.create_n_starters, dim);
}

void dispatch_clusterize(float* vecs, size_t num_train, uint32_t dim,
                         const diskann::Metric compareMetric,
                         const disk_builder_extra_opts_t& opts,
                         const std::string& out_file,
                         bool use_gpu)
{
    if (opts.starters_clusterize_algo == "kmeans") {
        faiss_clusterize(vecs, num_train, dim, compareMetric, opts, out_file, use_gpu);
    }else if(opts.starters_clusterize_algo == "kmeans++" || opts.starters_clusterize_algo == "bal-kmeans"){
        cuvs_clusterize(vecs, num_train, dim, compareMetric, opts, out_file, use_gpu);
    }else{
        throw diskann::ANNException("Unknown clusterize algo: " + opts.starters_clusterize_algo, -1, __FUNCSIG__, __FILE__, __LINE__);
    }

}


void prepend_starters(float* center_vecs, size_t centers_num, uint32_t dim,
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
    uint32_t total_vec_num = centers_num + basenpts;

    base_writer.write((char*)&total_vec_num, sizeof(uint32_t));
    base_writer.write((char*)&dim, sizeof(uint32_t));
    base_writer.write((char*)center_vecs, centers_num * dim * sizeof(float));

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
        dispatch_clusterize(train_data, vec_num, vec_dim, compareMetric, opts, starters_vecs_path, true);
        diskann::cout<<" Written "<<opts.create_n_starters<<" to the "<< starters_vecs_path<< " file";
        return opts.create_n_starters;
    }else if (file_exists(starters_vecs_path)){
        size_t vec_num, vec_dim;
        float* center_vecs;
        std::unique_ptr<float[]> starter_vecs_guard;
        diskann::load_bin<float>(starters_vecs_path, center_vecs, vec_num, vec_dim);
        starter_vecs_guard.reset(center_vecs);
        diskann::cout << "Loaded " << vec_num << " starters from " <<starters_vecs_path<< std::endl;
        new_data_file = starters_vecs_path + "_with_data.fbin";
        prepend_starters(center_vecs, vec_num, vec_dim, data_file_to_use, new_data_file);
        diskann::cout<< "Starters " << vec_num << " were prepended to "
        <<data_file_to_use<<" and saved to "<<new_data_file<<std::endl;
        return vec_num;
    }
    return 0;



}

struct starters_stat_t{
    uint32_t total_unique_points_assigned = 0;
    uint32_t unique_starters_assigned = 0;
    uint32_t pruned_total = 0;
    double avg_dist_between_center = 0.;
    double avg_dist_between_nns = 0.;
    uint32_t total_dists = 0;

    uint32_t diversified_centers = 0;
    uint32_t diversified_excluded = 0;

    uint32_t max_rank = 0;
    uint32_t min_rank = -1;
    double avg_rank = 0.;
    uint32_t total_ranks = 0;

    void on_starter_rank(uint32_t rank){
        max_rank = std::max(rank, max_rank);
        min_rank = std::min(rank, min_rank);
        avg_rank += rank;
        total_ranks += 1;

    }
};

std::ostream& operator << (std::ostream& os, const starters_stat_t& stat)
{
    float avg_c_dist = stat.total_dists ? stat.avg_dist_between_center/stat.total_dists : 0.;
    float avg_nn_dist = stat.total_dists ? stat.avg_dist_between_nns/stat.total_dists : 0.;

    os << "total unique points assigned: "<<stat.total_unique_points_assigned<<", unique starters after prune: "
    <<stat.unique_starters_assigned<<", pruned total: "<<stat.pruned_total
    <<", diversified: "<< stat.diversified_centers<<", excl by div: "<<stat.diversified_excluded
    <<"\n (cluster stat) Starters max rank: "<<stat.max_rank<<", min rank: "<<stat.min_rank<<", avg rank: "<<stat.avg_rank/stat.total_ranks
    <<"\n avg dist between center: "<<avg_c_dist<<", avg dist between nns: "<<avg_nn_dist
    <<", total dists: "<<stat.total_dists;
    return os;
}



//It holds distances between current starter and all its neighbours.
//Also this helper is used to calculate distances between neighbours.
struct prune_helper_t
{

    prune_helper_t(float* data, size_t dim, std::span<float> cur_starter_dists, std::span<float> center)
    : data_(data), dim_(dim), dists_(cur_starter_dists), center_(center), buf_(2 * dim)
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
        faiss::fvec_L2sqr_ny(&dist, data_ + base_idx1 * dim_, data_ + base_idx2 * dim_, dim_, 1);
        return dist;
    }

    float* data_;
    std::span<float> dists_;
    std::span<float> center_;
    size_t dim_;
    mutable std::vector<float> buf_;

};

//adapted from index::occlude_list
int32_t prune_starter_nns(std::span<int64_t> pool, const prune_helper_t& ph, size_t R,
                       std::vector<location_t>& result,
                       starters_stat_t& stat, float alpha = 1.2)
{
    if (pool.size() == 0)
        return 0;


    std::vector<float> occlude_factor;
    // Initialize occlude_factor to pool.size() many 0.0f values for correctness
    occlude_factor.insert(occlude_factor.end(), pool.size(), 0.0f);

    float cur_alpha = 1;
    int32_t last_rank = 0;
    while (cur_alpha <= alpha && result.size() < R)
    {
        for (auto iter = pool.begin(); result.size() < R && iter != pool.end(); ++iter)
        {
            if (*iter == -1){
                stat.diversified_excluded += 1;
                continue;
            }
            if (occlude_factor[iter - pool.begin()] > cur_alpha)
            {
                stat.pruned_total += 1;
                continue;
            }
            // Set the entry to float::max so that is not considered again
            occlude_factor[iter - pool.begin()] = std::numeric_limits<float>::max();

            result.push_back(*iter);
            last_rank = std::max(last_rank, (int32_t)(iter - pool.begin()));

            // Update occlude factor for points from iter+1 to pool.end()
            for (auto iter2 = iter + 1; iter2 != pool.end(); iter2++)
            {
                if (*iter2 == -1)
                    continue;

                auto t = iter2 - pool.begin();
                if (occlude_factor[t] > alpha)
                    continue;
                float djk = ph.dist_between_nns(*iter2, *iter);
                stat.avg_dist_between_nns += djk;
                stat.total_dists += 1;
                stat.avg_dist_between_center += ph.get_nn_dist(t);
                occlude_factor[t] = (djk == 0) ? std::numeric_limits<float>::max()
                                    : std::max(occlude_factor[t], ph.get_nn_dist(t) / djk);
            }
        }
        cur_alpha *= 1.2f;
    }
    return last_rank;
}


auto assign_most_similar_from_vecs(float* center_vecs, size_t centers_num, uint32_t dim,
                                   size_t C,
                                   float* base_vecs, size_t base_num,
                                   faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    std::vector<float> dist(C * centers_num);
    std::vector<int64_t> idxs(C * centers_num);

    if (not gpu_res){
        faiss::knn_L2sqr(center_vecs, base_vecs, dim, centers_num, base_num, C, dist.data(), idxs.data());
    }else{
        int device = faiss::gpu::getCurrentDevice();

        faiss::gpu::GpuDistanceParams args;
        args.k = C;
        args.dims = dim;
        args.vectors = base_vecs;
        args.numVectors = base_num;
        args.queries = center_vecs;
        args.numQueries = centers_num;
        args.outDistances = dist.data();
        args.outIndices = idxs.data();
        args.device = device;
        size_t vec_limit = 7'000'000'000;
        size_t query_limit = 2'000'000'000;
        faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
    }

    return std::tuple(std::move(dist), std::move(idxs));
}


auto sample_points(float* base_vecs, size_t vecs_num, size_t dim, const std::unordered_set<int64_t>& skip, size_t sample_num)
{

    assert(skip.size() <= vecs_num);
    size_t real_num = vecs_num - skip.size();
    sample_num = std::min(real_num, sample_num);
    double sampling_rate = (double)sample_num / (double)real_num;

    diskann::cout<<"Try to sample num="<<sample_num<<" points; skip points="<< skip.size()<<"; sampling_rate="<<sampling_rate<<std::endl;
    float *vecs = new float[sample_num * dim];

    std::random_device rd; // Will be used to obtain a seed for the random number engine
    auto x = rd();
    std::mt19937 generator(x); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution<float> distribution(0, 1);

    size_t sampled = 0;
    std::vector<uint32_t> mapping(sample_num);
    for (int i=0; i < vecs_num && sampled < sample_num; ++i) {
        if (skip.find(i) != skip.end()) {
            continue;
        }
        float sample = distribution(generator);
        if (sample < sampling_rate)
        {
            std::memcpy(vecs + sampled * dim, base_vecs + i * dim, dim * sizeof(float));
            mapping[sampled++] = i;
        }

    }
    return std::tuple(std::move(vecs), std::move(mapping));


}

//This function is not used for now.
//It was used for calculating NNs from different samples of datapoints that do not intersect between each other.
//It might be helpful to generate NNs with different levels of similarity to the given centroid vectors.
auto collect_starter_candidates(const disk_builder_extra_opts_t& opts,
                                float* center_vecs, size_t centers_num, uint32_t dim,
                                const fbin_file_t& data_file,
                                bool use_gpu=true)
{
    std::unique_ptr<float[]> base_vecs_guard = load_vecs_from_data_file(data_file);
    float* base_vecs = base_vecs_guard.get();


    size_t C = opts.starters_nns_max_cands;
    std::unordered_set<int64_t> unique_idxs;

    size_t max_iters = opts.starters_collect_vec_lvls;

    float* vecs = base_vecs;
    size_t vecs_num = data_file.num_points;
    std::unique_ptr<float[]> vecs_guard;
    std::vector<uint32_t> vecs_mapping(data_file.num_points);
    std::iota(std::begin(vecs_mapping), std::end(vecs_mapping), 0);

    std::vector<std::vector<float>> dists_per_level;
    std::vector<std::vector<int64_t>> idxs_per_level;
    for (int i = 0; i < max_iters && C > 0; ++i) {

        diskann::cout<<"AsignStarters: Level="<<i+1<<"; Calculate k="<<C<<" nearest points for "<<centers_num<<" starters among "<<vecs_num
        <<" all points."<<std::endl;

        std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
        if (use_gpu)
            gpu_res = get_faiss_gpu_res();
        auto [dist, idxs] = assign_most_similar_from_vecs(center_vecs, centers_num, dim, C, vecs, vecs_num, gpu_res.get());
        //map idxs to global base vec idxs
        for (auto i = 0; i<idxs.size(); ++i) {
            idxs[i] = vecs_mapping[idxs[i]];
        }
        dists_per_level.push_back(dist);
        idxs_per_level.push_back(idxs);

        unique_idxs.insert(idxs.begin(), idxs.end());

        //sample vecs for the next iteration
        C = C / 2;
        size_t sample_num = std::min(3 * centers_num * C, 10'000'000ul);
        if (unique_idxs.size() == data_file.num_points)
            break;

        auto [sampled_vecs, sampled_mapping] = sample_points(base_vecs, data_file.num_points, data_file.dim, unique_idxs, sample_num);
        vecs_guard.reset(sampled_vecs);
        vecs_num = sampled_mapping.size();
        vecs = sampled_vecs;
        vecs_mapping = std::move(sampled_mapping);

    }
    return std::tuple(dists_per_level, idxs_per_level);

}


auto diversify_staters(const disk_builder_extra_opts_t& opts,
                       const std::vector<std::vector<location_t>>& cur_results,
                       const std::unordered_map<location_t, std::vector<int>>& starters_inv_index,
                       int cur_centroid_num,
                       std::vector<location_t>& cur_starters,
                       std::span<int64_t> cur_pool,
                       starters_stat_t& stat)
{
    std::sort(std::begin(cur_starters), std::end(cur_starters));

    bool pool_changed = false;
    std::unordered_map<int, uint32_t> fast_inter_map(cur_centroid_num);
    for (location_t idx : cur_starters){
        auto iter = starters_inv_index.find(idx);
        if (iter == starters_inv_index.end()) {
            continue;
        }
        for (int c : iter->second){
            fast_inter_map[c] += 1;
        }
    }

    std::vector<location_t> inter(cur_starters.size());
    std::unordered_set<int64_t> nullified_starters(cur_starters.size() * 2);
    for(auto [center, inter_sz] : fast_inter_map){
        if ((float)inter_sz / cur_starters.size() > 0.4) {
            pool_changed = true;
            stat.diversified_centers += 1;

            auto& iter = cur_results[center];
            auto inter_end = std::set_intersection(cur_starters.begin(), cur_starters.end(), iter.begin(), iter.end(), inter.begin());
            nullified_starters.insert(inter.begin(), inter_end);
            for (auto& pv : cur_pool) {
                if(std::binary_search(inter.begin(), inter_end, pv)){
                    pv = -1;
                }
            }
            if ((float)nullified_starters.size() / (float)cur_starters.size() > 0.95 ) {
                return pool_changed;
            }


        }

    }

    return pool_changed;

}
struct assign_helper_t{
    assign_helper_t(const disk_builder_extra_opts_t& opts, size_t centers_num, size_t R)
    :opts_(opts),
    this_iter_results(centers_num),
    starters_inv_index(centers_num * opts.starters_nns_max_cands)
    {
        auto realR = R;
        if (opts.starters_nns_degree) {
            realR = opts.starters_nns_degree;
        }

        size_t C = opts.starters_nns_max_cands;
        if( C < R ){
            throw diskann::ANNException("R should be <= than C in starters assigning", -1, __FUNCSIG__, __FILE__, __LINE__);
        }


        init_Rs(realR);
        init_Cs(C)  ;

        for (int i = 0; i < centers_num ; ++i) {
            this_iter_results[i].reserve(R);
        }

    }


    void init_Rs(size_t R){
        size_t max_levels = opts_.starters_collect_vec_lvls;
        size_t firstR = max_levels == 1 ? R : std::ceil(2.0 * (float)R/3.0);
        Rs_[0] = firstR;
        if(max_levels > 10)
            throw diskann::ANNException("Unsupported max_iters", -1, __FUNCSIG__, __FILE__, __LINE__);

        auto cum = firstR;
        size_t rest = std::ceil((float)(R - firstR) / (max_levels - 1));
        for (int i = 1; i < max_levels; ++i, cum += rest){
            Rs_[i] = std::min(rest, R - cum);
        }
    }
    void init_Cs(size_t init_C){
        size_t cum = 0;
        size_t C = init_C;
        for(int i = 0; i < opts_.starters_collect_vec_lvls; ++i, C/=2){
            cum += C;
            Cs_[i] = cum;
        }
    }


    void level_reset(){
        for (auto& res : this_iter_results) {
            res.clear();
        }
        starters_inv_index.clear();
    }

    size_t level_R(int level){
        return Rs_[level];
    }
    size_t level_C(int level){
        return level < 0 ? 0 : Cs_[level];
    }

    size_t topk_for_knn() {
        return Cs_[max_levels()-1];
    }

    size_t max_levels(){
        return opts_.starters_collect_vec_lvls;
    }

    template <typename T>
    auto span_for_centroid(int level, int center_num, T* data){
        auto k = topk_for_knn();
        T* start = data + k * center_num;
        auto lvl_offs = level_C(level-1);
        auto lvl_len = level_C(level) - lvl_offs;
        return std::span(start + lvl_offs, lvl_len);
    }

    std::vector<std::vector<location_t>> this_iter_results;
    std::unordered_map<location_t, std::vector<int>> starters_inv_index;

    size_t Rs_[10] = {};
    size_t Cs_[10] = {};
    // size_t realR_;
    const disk_builder_extra_opts_t& opts_;

};

void assign_points_to_starters(const disk_builder_extra_opts_t& opts,
                               float* center_vecs, size_t centers_num, uint32_t dim,
                               size_t R,
                               const fbin_file_t& data_file,
                               const std::string& out_data_file,
                               bool use_gpu=true)
{
    assign_helper_t helper{opts, centers_num, R};

    size_t topk = helper.topk_for_knn();
    diskann::cout<<"AsignStarters: Calculate k="<<topk<<" nearest points for "<<centers_num<<" starters among "<<data_file.num_points
    <<" all points."<<std::endl;

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    float* base_vecs = mmaped_data_file.buf();

    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
    if (use_gpu)
        gpu_res = get_faiss_gpu_res();
    auto [all_dist, all_idxs] = assign_most_similar_from_vecs(center_vecs, centers_num, dim, topk,
                                                              base_vecs, data_file.num_points, gpu_res.get());


    InMemGraphStore starters_graph(centers_num, R);

    for (int lvl = 0; lvl < helper.max_levels(); ++lvl) {

        starters_stat_t iter_stat;

        std::unordered_set<int64_t> unique_pool_idxs(topk * centers_num);
        std::unordered_set<location_t> unique_staters(centers_num * R);
        size_t this_level_r = helper.level_R(lvl);
        diskann::cout<<"AssignStarters: Level="<<lvl+1<<"; C="<<helper.level_C(lvl)-helper.level_C(lvl-1)
        <<", Start pruning; R="<<this_level_r<<std::endl;

        helper.level_reset();

        for (int cn=0; cn < centers_num; ++cn){

            auto idxs_pool = helper.span_for_centroid(lvl, cn, all_idxs.data());
            auto dist = helper.span_for_centroid(lvl, cn, all_dist.data());

            unique_pool_idxs.insert(idxs_pool.cbegin(), idxs_pool.cend());

            auto& nns = helper.this_iter_results[cn];


            //limit the frequence of individial starter across clusters.
            //No point to populate centroids with the same stater.
            for (auto& idx : idxs_pool){
                if (helper.starters_inv_index[idx].size() > opts.starters_occ_limit) {
                    idx = -1;
                }
            }

            int diversified_times = 0;
            prune_helper_t ph(base_vecs, dim, dist,
                              std::span(center_vecs + cn * dim, dim));

            int32_t last_rank = -1;
            while(diversified_times < 50){

                nns.clear();
                if (opts.starters_nns_prune_alpha >= 1) {

                    last_rank = prune_starter_nns(idxs_pool,
                                                  ph, this_level_r,
                                                  nns, iter_stat,
                                                  opts.starters_nns_prune_alpha);

                }else{
                    for (auto vp : idxs_pool |
                                   std::views::filter([](int64_t i){return i != -1;}) |
                                   //assume that all ids fit into uint32.
                                   std::views::transform([](int64_t idx){ return static_cast<uint32_t>(idx);}) |
                                   std::views::take(this_level_r))
                    {
                        nns.push_back(vp);
                    }

                }

                if (opts.starters_diversify && diversify_staters(opts, helper.this_iter_results,
                                                                 helper.starters_inv_index, cn, nns, idxs_pool, iter_stat)){
                    ++diversified_times;
                }else{
                    break;
                }
            }

            if (nns.empty())
                iter_stat.on_starter_rank(0);
            else{
                if (last_rank == -1)
                    iter_stat.on_starter_rank(std::find(idxs_pool.begin() + nns.size() - 1, idxs_pool.end(), nns.back()) -
                                              idxs_pool.begin());
                else
                    iter_stat.on_starter_rank(last_rank);
            }


            for (const auto& nidx : nns){
                helper.starters_inv_index[nidx].push_back(cn);
            }
            unique_staters.insert(nns.begin(), nns.end());
            auto& graph_nns = starters_graph.neighbours(cn);
            graph_nns.insert(graph_nns.end(), nns.begin(), nns.end());
        }
        iter_stat.total_unique_points_assigned = unique_pool_idxs.size();
        iter_stat.unique_starters_assigned = unique_staters.size();

        std::cout<<"AssignStarters: Level="<<lvl+1<<"; Starters Stat:"<<std::endl;
        std::cout<<iter_stat<<std::endl;

        print_graph_stat(starters_graph, centers_num, "End of starters assign iter");
        diskann::cout<<std::endl;
    }

    starters_graph.store(out_data_file, centers_num, 0, 0);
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
        dispatch_clusterize(train_data, data_file.num_points, data_file.dim, compareMetric, opts, starters_vecs_path, true);
        diskann::cout<<" Written "<<opts.create_n_starters<<" to the "<< starters_vecs_path<< " file";
        return opts.create_n_starters;
    }else if (file_exists(starters_vecs_path)){
        size_t vec_num, vec_dim;
        float* center_vecs;
        std::unique_ptr<float[]> starter_vecs_guard;
        diskann::load_bin<float>(starters_vecs_path, center_vecs, vec_num, vec_dim);
        starter_vecs_guard.reset(center_vecs);
        diskann::cout << "Loaded " << vec_num << " starters from " <<starters_vecs_path<< std::endl;
        auto out_file = starters_vecs_path + "_graph.bin";
        assign_points_to_starters(opts, center_vecs, vec_num, vec_dim, R, data_file, out_file);
        diskann::cout<< "All starters " << vec_num << " link to "<<R<<" neighbors from "
        <<data_file.path<<" and saved to "<<out_file<<std::endl;
        return vec_num;
    }
    return 0;



}

}
