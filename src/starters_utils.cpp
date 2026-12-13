#include "starters_utils.h"

#include "assign_centers.h"

#include <algorithm>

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
#include "mmaped_graph_store.h"
#include "faiss_graph_builders.h"
#include "distance_dispatch.h"

#include <boost/unordered/unordered_flat_map.hpp>
#include <unordered_set>
#include <ranges>


namespace diskann{

// * Cluster code

template <typename T>
void faiss_clusterize(T* vecs, size_t num_train, uint32_t dim,
                     const diskann::Metric compareMetric,
                     const disk_builder_extra_opts_t& opts,
                     const std::string& out_file,
                     bool use_gpu = true)
{
    if (compareMetric == diskann::Metric::INNER_PRODUCT){
        throw std::runtime_error("FaissClusterize: Inner_product is not supported for now!");
    }
    diskann::cout << "Clusterize (spherical? "<<opts.starters_clust_spherical<<") " << num_train << " vecs ("<< dim<<" dim) using faiss K-means." << std::endl;

    // faiss::Clustering::train only accepts float* — convert the (possibly
    // narrower) on-disk type to float once into a temporary buffer.
    float* train_vecs = nullptr;
    std::unique_ptr<float[]> float_buf;
    if constexpr (std::is_same_v<T, float>) {
        train_vecs = vecs;
    } else {
        float_buf = std::make_unique<float[]>(num_train * dim);
        #pragma omp parallel for
        for (size_t i = 0; i < num_train * dim; i++) {
            float_buf[i] = static_cast<float>(vecs[i]);
        }
        train_vecs = float_buf.get();
    }

    faiss::ClusteringParameters cp;
    cp.niter = opts.starters_clust_niters;
    cp.nredo = 1;
    cp.verbose = true;
    cp.spherical = opts.starters_clust_spherical;
    cp.min_points_per_centroid = opts.starters_clust_min_points_per_centroid;
    cp.max_points_per_centroid = opts.starters_clust_max_points_per_centroid;
    faiss::Clustering kMeans(dim, opts.create_n_starters, cp);
    try{
        if (use_gpu and gpu_avail()){
            diskann::cout<<"Clusterize on GPU"<<std::endl;
            std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res = get_faiss_gpu_res();
            faiss::gpu::GpuIndexFlatL2 index(gpu_res.get(), dim);
            kMeans.train(num_train, train_vecs, index);
        }else{
            faiss::IndexFlat index(dim, faiss::METRIC_L2);
            kMeans.train(num_train, train_vecs, index);
        }
    }catch(const std::exception& e){
        diskann::cerr<<"Unexpected error while clustering:"<<e.what()<<std::endl;
        throw diskann::ANNException("Clustering fatal error", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    diskann::save_bin(out_file, kMeans.centroids.data(), opts.create_n_starters, dim);
}

template <typename T>
void cuvs_clusterize(T* vecs, size_t num_train, uint32_t dim,
                     const diskann::Metric compareMetric,
                     const disk_builder_extra_opts_t& opts,
                     const std::string& out_file, bool use_gpu = true,
                     float* output_centroids = nullptr)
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

    // cuvs kmeans::fit overloads natively accept float / int8_t (kmeans++) and
    // float / half / int8_t / uint8_t (balanced kmeans). float16_t maps to
    // cuvs 'half' via detail::cuvs_ptr (same 2-byte IEEE-754 binary16 layout).
    // For algo/type combinations not supported natively, fall back to float.
    using cuvs_t = std::remove_const_t<std::remove_pointer_t<decltype(detail::cuvs_ptr(vecs))>>;
    constexpr size_t cuvs_elem_bytes = sizeof(cuvs_t);


    size_t mf, mt;
    cudaMemGetInfo(&mf, &mt);
    auto device_mem_needed = num_train * dim * cuvs_elem_bytes + opts.create_n_starters * dim * sizeof(float);
    if (device_mem_needed > mf) {
        auto possib_train_num = mf - opts.create_n_starters * dim * sizeof(float);
        possib_train_num = possib_train_num / dim / cuvs_elem_bytes;
        throw diskann::ANNException("cuvs_clusters: reduce train size to " + std::to_string(possib_train_num),
                                    -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    auto centroids = raft::make_device_matrix<float, int64_t>(raft_handle, opts.create_n_starters, dim);
    auto stream = raft::resource::get_cuda_stream(raft_handle);

    // Helper that copies training data to the device in type DevT and runs
    // the clustering lambda. DevT can be cuvs_t (native) or float.
    auto copy_to_dev_and_run = [&]<class DevT>(auto run_algo, auto* host_src) {
        auto train_data = raft::make_device_matrix<DevT, int64_t>(raft_handle, num_train, dim);
        raft::copy(train_data.data_handle(), host_src, num_train * dim, stream);
        auto view = raft::make_device_matrix_view<const DevT, int64_t>(train_data.data_handle(), num_train, dim);
        run_algo(view);
    };

    auto run_kmeans_pp = [&](auto view) {
        diskann::cout << "Clusterize  " << num_train << " vecs ("<< dim<<" dim) using cuvs K-means++." << std::endl;

        auto params = cuvs::cluster::kmeans::params();
        params.n_clusters = opts.create_n_starters;
        params.verbosity = rapids_logger::level_enum::debug;

        auto inertia = raft::make_host_scalar<float>(0);
        auto n_iter  = raft::make_host_scalar<int64_t>(0);

        cuvs::cluster::kmeans::fit(raft_handle, params, view, std::nullopt,
                                   raft::make_device_matrix_view<float, int64_t>(centroids.data_handle(), opts.create_n_starters, dim),
                                   inertia.view(), n_iter.view());
        diskann::cout<<"Clustering done, num of iters="<<n_iter(0)<<", inertia="<<inertia(0)<<std::endl;
    };

    auto run_balanced = [&](auto view) {
        diskann::cout << "Clusterize  " << num_train << " vecs ("<< dim<<" dim) using balanced K-means." << std::endl;

        auto params = cuvs::cluster::kmeans::balanced_params();
        params.n_iters = 20;
        params.metric = cuvs::distance::DistanceType::L2Expanded;
        cuvs::cluster::kmeans::fit(raft_handle, params, view,
                                   raft::make_device_matrix_view<float, int64_t>(centroids.data_handle(), opts.create_n_starters, dim));
    };

    const bool is_balanced = opts.starters_clusterize_algo == "bal-kmeans";
    if (is_balanced) {
        // balanced kmeans: natively supports float / half / int8 / uint8.
        constexpr bool balanced_native =
            std::is_same_v<T, float> || std::is_same_v<T, int8_t> ||
            std::is_same_v<T, uint8_t> || std::is_same_v<T, diskann::float16_t>;
        if constexpr (balanced_native) {
            copy_to_dev_and_run.template operator()<cuvs_t>(run_balanced, detail::cuvs_ptr(vecs));
        } else {
            auto float_buf = std::make_unique<float[]>(num_train * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < num_train * dim; i++)
                float_buf[i] = static_cast<float>(vecs[i]);
            copy_to_dev_and_run.template operator()<float>(run_balanced, float_buf.get());
        }
    } else {
        // kmeans++ (kmeans::params) supports float/int8_t/double — but the int8_t
        // overload only accepts `int` as the index type, while we use int64_t.
        // So only float is natively usable here without index-type gymnastics.
        if constexpr (std::is_same_v<T, float>) {
            copy_to_dev_and_run.template operator()<float>(run_kmeans_pp, vecs);
            // upload_and_run(detail::cuvs_ptr(vecs), static_cast<cuvs_t*>(nullptr), cuvs_elem_bytes, run_kmeans_pp);
        } else {
            auto float_buf = std::make_unique<float[]>(num_train * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < num_train * dim; i++)
                float_buf[i] = static_cast<float>(vecs[i]);
            copy_to_dev_and_run.template operator()<float>(run_kmeans_pp, float_buf.get());
        }
    }

    auto host_centrs = raft::make_host_matrix<float, int64_t>(opts.create_n_starters, dim);
    raft::copy(host_centrs.data_handle(),
               centroids.data_handle(),
               centroids.size(),
               stream);
    raft::resource::sync_stream(raft_handle);


    if (output_centroids != nullptr) {
        std::copy_n(host_centrs.data_handle(), host_centrs.size(), output_centroids);
    }
    if (!out_file.empty()) {
        diskann::save_bin(out_file, host_centrs.data_handle(), opts.create_n_starters, dim);
    }
}

void cuvs_balanced_kmeans(float *vecs, size_t num_train, uint32_t dim,
                          uint32_t num_clusters, float *centroids)
{
    disk_builder_extra_opts_t opts;
    opts.create_n_starters = num_clusters;
    opts.starters_clusterize_algo = "bal-kmeans";
    cuvs_clusterize(vecs, num_train, dim, diskann::Metric::L2, opts,
                    std::string(), true, centroids);
}

template <typename T>
void dispatch_clusterize(T* vecs, size_t num_train, uint32_t dim,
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
// explicit instantiation for the unused create_or_prepend_starters path
// that still passes a float buffer.
template void dispatch_clusterize<float>(float*, size_t, uint32_t, const diskann::Metric, const disk_builder_extra_opts_t&, const std::string&, bool);

// * Relict (unused code)

void prepend_starters(float* center_vecs, size_t centers_num, uint32_t dim,
                      const std::string & data_file_to_use,
                      const std::string& out_data_file)
{
    constexpr size_t read_blk_size = 64 * 1024 * 1024;
    cached_ifstream base_reader(diskann::ensure_local_path(data_file_to_use), read_blk_size);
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

// * Assign
// ** Stat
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



// ** Prune helpers
//It holds distances between current starter and all its neighbours.
//Also this helper is used to calculate distances between neighbours.
template <typename T>
struct dist_helper_t
{

    dist_helper_t(const T* data, size_t dim,
                  std::span<float> cur_starter_dists, const float* center)
    : data_(data), dim_(dim), dists_(cur_starter_dists), center_(center)
    {
        // assert(std::is_sorted(dists_.begin(), dists_.end()));
    }

    float get_nn_dist(size_t nn_idx)const
    {
        return dists_[nn_idx];
    }

    float dist_between_nns(size_t base_idx1, size_t base_idx2)const
    {
        return l2_dist(data_ + base_idx1 * dim_, data_ + base_idx2 * dim_,
                       static_cast<uint32_t>(dim_));
    }

    float angular_sim(size_t base_idx1, size_t base_idx2)const
    {
        const T* v1 = data_ + base_idx1 * dim_;
        const T* v2 = data_ + base_idx2 * dim_;
        const uint32_t dim = static_cast<uint32_t>(dim_);
        // This is centered cosine, not plain cosine: each vector is first made
        // mean-zero by subtracting center_ (which is always float).
        std::vector<float> c1(dim), c2(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            c1[i] = static_cast<float>(v1[i]) - center_[i];
            c2[i] = static_cast<float>(v2[i]) - center_[i];
        }
        float n1  = ip_float_dispatch(c1.data(), c1.data(), dim);
        float n2  = ip_float_dispatch(c2.data(), c2.data(), dim);
        float dot = ip_float_dispatch(c1.data(), c2.data(), dim);
        float cos_m = dot / std::sqrt(n1) / std::sqrt(n2);
        float ang_dist = std::acos(cos_m - 1e-5) / M_PI;

        assert(ang_dist >= 0.);
        assert(ang_dist <= 1.);

        return 1 - ang_dist;
    }

    const T* data_;
    std::span<float> dists_;
    size_t dim_;
    const float* center_;

};

//adapted from index::occlude_list
template <typename T>
int32_t prune_starter_nns(std::span<int64_t> pool, const dist_helper_t<T>& ph, size_t R,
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

// ** KNN helpers

template <typename T>
auto assign_most_similar_from_vecs(const float* center_vecs, size_t centers_num, uint32_t dim,
                                   size_t C,
                                   const T* base_vecs, size_t base_num,
                                   faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    std::vector<float> dist(C * centers_num);
    std::vector<int64_t> idxs(C * centers_num);

    if (not gpu_res){
        // knn_L2sqr only supports float
        if constexpr (std::is_same_v<T, float>) {
            faiss::knn_L2sqr(center_vecs, base_vecs, dim, centers_num, base_num, C, dist.data(), idxs.data());
        } else {
            auto float_base = std::make_unique<float[]>(base_num * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < base_num * dim; i++) {
                float_base[i] = static_cast<float>(base_vecs[i]);
            }
            faiss::knn_L2sqr(center_vecs, float_base.get(), dim, centers_num, base_num, C, dist.data(), idxs.data());
        }
    }else{
        int device = faiss::gpu::getCurrentDevice();

        faiss::gpu::GpuDistanceParams args;
        args.k = C;
        args.dims = dim;
        args.numVectors = base_num;
        args.numQueries = centers_num;
        args.outDistances = dist.data();
        args.outIndices = idxs.data();
        args.device = device;

        size_t vec_limit = 7'000'000'000;
        size_t query_limit = 2'000'000'000;


        // bfKnn requires vectorType == queryType
        if constexpr (std::is_same_v<T, float>) {
            args.vectors = base_vecs;
            args.queries = center_vecs;
            args.vectorType = faiss::gpu::DistanceDataType::F32;
            args.queryType = faiss::gpu::DistanceDataType::F32;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        } else {
            // Convert centers to fp16 to match base data type
            auto fp16_centers = std::make_unique<diskann::float16_t[]>(centers_num * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < centers_num * dim; i++) {
                fp16_centers[i] = static_cast<diskann::float16_t>(center_vecs[i]);
            }
            const void* base_ptr;
            std::unique_ptr<diskann::float16_t[]> fp16_base;
            if constexpr (std::is_same_v<T, diskann::float16_t>) {
                base_ptr = base_vecs;
            } else {
                // int8/uint8 -> fp16
                fp16_base = std::make_unique<diskann::float16_t[]>(base_num * dim);
                #pragma omp parallel for
                for (size_t i = 0; i < base_num * dim; i++) {
                    fp16_base[i] = static_cast<diskann::float16_t>(base_vecs[i]);
                }
                base_ptr = fp16_base.get();
            }
            args.vectors = base_ptr;
            args.queries = fp16_centers.get();
            args.vectorType = faiss::gpu::DistanceDataType::F16;
            args.queryType = faiss::gpu::DistanceDataType::F16;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        }
    }

    return std::tuple(std::move(dist), std::move(idxs));
}

// ** Relict (unused for now)

auto sample_points(float* base_vecs, size_t vecs_num, size_t dim, const std::unordered_set<int64_t>& skip, size_t sample_num)
{

    assert(skip.size() <= vecs_num);
    size_t real_num = vecs_num - skip.size();
    sample_num = std::min(real_num, sample_num);
    double sampling_rate = (double)sample_num / (double)real_num;

    diskann::cout<<"Try to sample num="<<sample_num<<" points; skip points="<< skip.size()<<"; sampling_rate="<<sampling_rate<<std::endl;
    float *vecs = new float[sample_num * dim];

    std::mt19937 generator(2025u); // Standard mersenne_twister_engine seeded with rd()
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
        if (use_gpu and gpu_avail())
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

// ** Batched assign algo

const static location_t invalid_vertex_v = std::numeric_limits<location_t>::max();

// *** Finalize batches helper

struct batched_starters_assign_stat_t{

    uint32_t zero_score_cnt = 0;
    float avg_score = 0;
    uint32_t assigned_total = 0;

    uint32_t pruned_total = 0;
    double avg_dist_between_nns = 0.;
    double avg_dist_between_center = 0.;
    size_t dists_computed = 0;


    batched_starters_assign_stat_t& operator +=(const batched_starters_assign_stat_t& o){
        zero_score_cnt += o.zero_score_cnt;
        avg_score += o.avg_score;
        assigned_total += o.assigned_total;

        pruned_total += o.pruned_total;
        avg_dist_between_nns += o.avg_dist_between_nns;
        avg_dist_between_center += o.avg_dist_between_center;
        dists_computed += o.dists_computed;
        return *this;
    }
};

template <typename T>
struct batched_assign_finalize_helper_t{
    using vertex_id_type = location_t;

    batched_assign_finalize_helper_t(const disk_builder_extra_opts_t& opts,
                                     uint32_t SR,
                                     const mmaped_graph_t& graph, uint32_t* assigned_starters,
                                     const dist_helper_t<T>& dh,
                                     batched_starters_assign_stat_t& stat)
    :opts_(opts), graph_(graph), dh_(dh), stat_(stat), ntotal_(0), assigned_starters_(assigned_starters), assigned_cnt_(0)
    {
        // Pre-size the freq table: SR * (1 + avg_graph_degree) candidates per centroid.
        const size_t expected_entries = SR * (opts_.starters_interim_cnt_factor * opts_.starters_max_assigned_batches + 1);
        starters_freq_.reserve(expected_entries);
    }
    void add(int64_t idx, int64_t* cands, size_t n)
    {
        uint32_t vid = cands[idx];
        assigned_starters_[assigned_cnt_++] = vid;
        cands[idx] = invalid_vertex_v;

        if (opts_.starters_angle_weight > 0){
            if(avg_cands_angular_sim_.empty())
                avg_cands_angular_sim_.resize(n, 0.);
            //Update cache for new assigned
            for(size_t i = 0; i < n; ++i){
                if(cands[i] == invalid_vertex_v)
                    continue;
                float ang_sim = dh_.angular_sim(idx, cands[i]);
                avg_cands_angular_sim_[i] += ang_sim;
            }
        }

        if (opts_.starters_nns_weight > 0){
            starters_freq_[vid] += 1;
            ++ntotal_;

            const auto& nns = graph_.get_neighbours(vid);
            for (vertex_id_type nid : nns) {
                starters_freq_[nid] += 1;
                ++ntotal_;
            }
        }
    }
    float cand_score(size_t cand_idx, vertex_id_type vid, float dist)
    {
        float score = 0;
        if(opts_.starters_nns_weight > 0){
            auto fit = starters_freq_.find(vid);
            if (fit != starters_freq_.end())
                //This value will be high if this node is frequent neighbor of the current starters.
                //So there is high chance to find this node after expanding existing starters.
                //It has less value for adding it to starters on its own.
                score = static_cast<float>(fit->second) / assigned_cnt_;

            const auto& nns = graph_.get_neighbours(vid);
            size_t in_common = 0, total = 0;
            for (vertex_id_type nid : nns) {
                auto nit = starters_freq_.find(nid);
                if(nit != starters_freq_.end()){
                    in_common += nit->second;
                    total += nit->second;
                }else{
                    total += 1;
                }
            }
            // score += (float)in_common / (float)ntotal_;
            score += (float)in_common / (float)total;
            score *= opts_.starters_nns_weight;
        }
        if (opts_.starters_angle_weight > 0){
            assert(cand_idx < avg_cands_angular_sim_.size());
            score += avg_cands_angular_sim_[cand_idx] / assigned_cnt_ * opts_.starters_angle_weight;
        }


        return score + dist * opts_.starters_dist_weight;
    }

    int64_t select_next(const int64_t* cands, const float* dists, size_t n)
    {
        float min_score = 1;
        int64_t min_idx = -1;
        for(size_t i = 0; i < n; ++i){
            if(cands[i] == invalid_vertex_v)
                continue;
            float score = cand_score(i, cands[i], dists[i]);
            if (score == 0){
                stat_.zero_score_cnt += 1;
                return i;
            }

            if(score < min_score){
                min_score = score;
                min_idx = i;
            }
        }
        stat_.avg_score += min_score;

        return min_idx;
    }

    const disk_builder_extra_opts_t& opts_;
    const mmaped_graph_t& graph_;
    const dist_helper_t<T>& dh_;
    batched_starters_assign_stat_t& stat_;

    uint32_t ntotal_;
    boost::unordered_flat_map<vertex_id_type, uint32_t> starters_freq_;
    std::vector<float> avg_cands_angular_sim_;


    uint32_t* assigned_starters_;
    uint32_t assigned_cnt_;
};


template <typename T>
struct cands_pruner_t {
    cands_pruner_t(const disk_builder_extra_opts_t& opts,
                   const dist_helper_t<T>& dh,
                   batched_starters_assign_stat_t& stat)
    : opts_(opts), stat_(stat), dh_(dh)
    {}

    void prune(int64_t* cands, size_t n,
               const uint32_t* assigned, size_t assigned_cnt)
    {
        const int64_t* cands_end = cands + n;
        for (int64_t* cands_i = cands; cands_i != cands_end; ++cands_i) {
            if(*cands_i == invalid_vertex_v)
                continue;

            ptrdiff_t t = cands_i - cands;
            for(const uint32_t* ass_i = assigned; ass_i != assigned + assigned_cnt; ++ass_i){
                float djk = dh_.dist_between_nns(*ass_i, *cands_i);
                stat_.avg_dist_between_nns += djk;
                stat_.dists_computed += 1;
                if (djk == 0 or dh_.get_nn_dist(t) / djk > opts_.starters_nns_prune_alpha){
                    *cands_i = invalid_vertex_v;
                    stat_.pruned_total += 1;
                    break;
                }
            }
        }

    }

    const disk_builder_extra_opts_t& opts_;
    const dist_helper_t<T>& dh_;
    batched_starters_assign_stat_t& stat_;
};


// *** Batched assign
template <typename T>
struct batched_assign_helper_t{
    batched_assign_helper_t(const disk_builder_extra_opts_t& opts, size_t R,
                            uint32_t dim,
                            const float* centers, size_t centers_cnt)
    :opts_(opts), dim_(dim), centers_(centers), centrs_cnt_(centers_cnt),cur_batch_(0)
    {
        if (opts.starters_nns_degree) {
            starters_graph_degree_ = opts.starters_nns_degree;
        }else{
            starters_graph_degree_ = R;
        }

        size_t interim_starters_per_centr = starters_graph_degree_ * opts_.starters_interim_cnt_factor;
        size_t total_per_centr = opts_.starters_max_assigned_batches * interim_starters_per_centr;
        size_t total = centers_cnt * total_per_centr;
        interim_assign_table_.resize(total);
        interim_assign_table_dists_.resize(total);

        // knn_result_.resize(centers_cnt * opts.starters_nns_max_cands);
        // knn_dists_.resize(centers_cnt * opts.starters_nns_max_cands);

        seed_dists_.resize(centrs_cnt_, std::numeric_limits<float>::max());
        seed_idx_.resize(centrs_cnt_);
    }

    uint32_t diversify_cands(int64_t* cands, size_t ncands, const std::unordered_map<int64_t, size_t>& occ_index, size_t total)
    {
        uint32_t discarded = 0;
        std::uniform_real_distribution<> uniform(0, 1);
        constexpr float t = 1e-3;
        for (int64_t* cands_i = cands; cands_i != cands + ncands; ++cands_i){
            auto fit = occ_index.find(*cands_i);
            if(fit != occ_index.end() and fit->second > opts_.starters_occ_limit){
                float f = float(fit->second) / float(total);
                float thresh = std::sqrt(t / f) + t / f;
                if(uniform(rng_) > thresh){
                    discarded += 1;
                    *cands_i = invalid_vertex_v;
                }

            }
        }
        return discarded;
    }

    void assign_batch(const T* base_vecs, size_t n, const float* centrs, bool use_gpu,
                      uint32_t batch_idx_offs)
    {
        std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
        if (use_gpu and gpu_avail())
            gpu_res = get_faiss_gpu_res();
        auto topk = opts_.starters_nns_max_cands;
        auto [knn_dists, knn_result] = assign_most_similar_from_vecs<T>(centrs, centrs_cnt_, dim_, topk,
                                                                        base_vecs, n, gpu_res.get());

        size_t interim_starters_per_centr = starters_graph_degree_ * opts_.starters_interim_cnt_factor;
        size_t total_per_centr = opts_.starters_max_assigned_batches * interim_starters_per_centr;
        size_t copy_first_k = std::floor((float)interim_starters_per_centr / 2.0);
        size_t random_last_k = interim_starters_per_centr - copy_first_k;


        std::unordered_map<int64_t, size_t> occ_index;
        if(opts_.starters_diversify)
            occ_index.reserve(centrs_cnt_ * interim_starters_per_centr);


        for(uint32_t c = 0; c < centrs_cnt_; ++c){
            int64_t* assign_table_c = interim_assign_table_.data() + c * total_per_centr;
            float* dist_table_c = interim_assign_table_dists_.data() + c * total_per_centr;
            int64_t* assign_table_cb = assign_table_c + cur_batch_ * interim_starters_per_centr;
            float* dist_table_cb = dist_table_c + cur_batch_ * interim_starters_per_centr;

            int64_t* result_c = knn_result.data() + c * topk;
            float* dist_c = knn_dists.data() + c * topk;



            memcpy(assign_table_cb, result_c, copy_first_k * sizeof(int64_t));
            for (size_t i = 0; i < copy_first_k; ++i)
                assign_table_cb[i] += batch_idx_offs;

            memcpy(dist_table_cb, dist_c, copy_first_k * sizeof(float));

            size_t step = (topk - copy_first_k) / random_last_k;

            for(size_t ri = copy_first_k, i = copy_first_k; ri < topk; ri += step, ++i){
                assign_table_cb[i] = batch_idx_offs + result_c[ri];
                dist_table_cb[i] = dist_c[ri];
            }
            if(opts_.starters_diversify){
                for (const int64_t* cands_i = assign_table_cb; cands_i != assign_table_cb + interim_starters_per_centr; ++cands_i)
                    //inc counter at first
                    occ_index[*cands_i] += 1;
            }

        }
        if(opts_.starters_diversify){
            uint32_t discarded = 0;
            for(uint32_t c = 0; c < centrs_cnt_; ++c){
                int64_t* assign_table_c = interim_assign_table_.data() + c * total_per_centr;
                int64_t* assign_table_cb = assign_table_c + cur_batch_ * interim_starters_per_centr;
                discarded += diversify_cands(assign_table_cb, interim_starters_per_centr, occ_index, centrs_cnt_);
            }
            std::cout<<"AsignStarters(Batched algo) diversify stat: discarded="<<discarded<<std::endl;
        }

        for(uint32_t c = 0; c < centrs_cnt_; ++c){
            int64_t* assign_table_c = interim_assign_table_.data() + c * total_per_centr;
            float* dist_table_c = interim_assign_table_dists_.data() + c * total_per_centr;
            int64_t* assign_table_cb = assign_table_c + cur_batch_ * interim_starters_per_centr;
            float* dist_table_cb = dist_table_c + cur_batch_ * interim_starters_per_centr;
            for(uint32_t i = 0; i < interim_starters_per_centr; ++i){
                if(assign_table_cb[i] != invalid_vertex_v){
                    if(dist_table_cb[i] < seed_dists_[c]){
                        seed_dists_[c] = dist_table_cb[i];
                        seed_idx_[c] = cur_batch_ * interim_starters_per_centr + i;
                    }
                    break;
                }
            }
        }
        ++cur_batch_;
    }

    void add_i(int64_t idx, int64_t* cands, float* dists, size_t ncands,
               batched_assign_finalize_helper_t<T>& helper,
               cands_pruner_t<T>* pruner)
    {
        helper.add(idx, cands, ncands);
        helper.stat_.avg_dist_between_center += dists[idx];
        if (pruner){
            pruner->prune(cands, ncands, helper.assigned_starters_, helper.assigned_cnt_);
        }
    }

    void renorm_dists(float* dists, size_t ncands)
    {
        auto [min_dist_it, max_dist_it] = std::minmax_element(dists, dists + ncands);
        float min_dist = *min_dist_it, max_dist = *max_dist_it;

        for(float* dist_i = dists; dist_i != dists + ncands; ++dist_i){
            *dist_i = (*dist_i - min_dist) / ( max_dist - min_dist );
            assert(*dist_i <= 1.0);
            assert(*dist_i >= 0.0);
        }

    }

    template <typename mmaped_graph_t>
    auto finalize(const mmaped_graph_t& graph, const T* base_vecs, size_t num_data_points)
    {
        uint32_t SR = starters_graph_degree_;
        size_t interim_starters_per_centr = SR * opts_.starters_interim_cnt_factor;
        size_t total_per_centr = opts_.starters_max_assigned_batches * interim_starters_per_centr;

        std::vector<uint32_t> starters_cnt_arr(centrs_cnt_);
        std::vector<uint32_t> assigned_starters(SR * centrs_cnt_);

        // dist_helper_t converts on demand

        std::vector<batched_starters_assign_stat_t> stat_arr(centrs_cnt_);
#pragma omp parallel for
        for (int64_t c = 0; c < centrs_cnt_; ++c) {

            int64_t* cands = interim_assign_table_.data() + c * total_per_centr;
            float* dists = interim_assign_table_dists_.data() + c * total_per_centr;
            size_t ncands = cur_batch_ * interim_starters_per_centr;
#ifndef NDEBUG
            if(not opts_.starters_diversify)
                for(size_t ti = 0; ti < ncands; ++ti)
                    assert(cands[ti] != invalid_vertex_v);
#endif
            const float* center = centers_ + c * dim_;
            dist_helper_t<T> dh(base_vecs, dim_, std::span(dists, ncands), center);

            uint32_t* out_table = assigned_starters.data() + c * SR;
            batched_assign_finalize_helper_t<T> helper(opts_, starters_graph_degree_, graph, out_table, dh, stat_arr[c]);

            std::vector<float> renormed_dists(ncands);
            std::memcpy(renormed_dists.data(), dists, ncands * sizeof(float));
            renorm_dists(renormed_dists.data(), ncands);


            std::unique_ptr<cands_pruner_t<T>> pruner;
            if(opts_.starters_nns_prune_alpha > 0)
                pruner.reset(new cands_pruner_t<T>(opts_, dh, stat_arr[c]));

            assert(seed_idx_[c] < total_per_centr);
            add_i(seed_idx_[c], cands, dists, ncands, helper, pruner.get());
            while(true){
                int64_t idx = helper.select_next(cands, renormed_dists.data(), ncands);
                if(idx == -1)
                    break;
                add_i(idx, cands, dists, ncands, helper, pruner.get());
                if(helper.assigned_cnt_ >= SR)
                    break;
            }

            starters_cnt_arr[c] = helper.assigned_cnt_;
            stat_arr[c].assigned_total += helper.assigned_cnt_;
        }
        batched_starters_assign_stat_t stat;
        for ( const auto& s : stat_arr){
            stat += s;
        }

        float avg_dist_between_nns = stat.dists_computed ? stat.avg_dist_between_nns / stat.dists_computed : -1;
        float avg_center_dist = stat.avg_dist_between_center / stat.assigned_total;
        std::cout<<"AsignStarters(Batched algo) stat: zero_scores="<<stat.zero_score_cnt<<
        ", avg_score="<<stat.avg_score / stat.assigned_total<<
        ", avg_assigned="<<stat.assigned_total / centrs_cnt_<<
        ", pruned="<<stat.pruned_total<<", dists_computed="<<stat.dists_computed<<
        ", avg_dist_nns="<<avg_dist_between_nns<<
        ", avg_center_dist="<<avg_center_dist<<
        std::endl;
        return std::tuple(std::move(starters_cnt_arr), std::move(assigned_starters));
    }

    const disk_builder_extra_opts_t& opts_;
    uint32_t dim_;
    const float* centers_;
    uint32_t centrs_cnt_;
    uint32_t starters_graph_degree_;
    uint32_t cur_batch_;


    std::vector<int64_t> interim_assign_table_;
    std::vector<float> interim_assign_table_dists_;

    std::vector<float> seed_dists_;
    std::vector<int64_t> seed_idx_;

    std::minstd_rand rng_;
};

// *** Batched assign algo

template <typename T>
void batched_assign_starters(const disk_builder_extra_opts_t& opts,
                             const float* center_vecs, size_t centers_num, uint32_t dim,
                             size_t R,
                             const fbin_file_t& data_file,
                             const std::string& mem_index_file,
                             const std::string& out_data_file,
                             bool use_gpu=true)
{
    Timer timer;
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    T* base_vecs = mmaped_data_file.buf_as<T>();

    uint64_t max_mem_usage_per_batch = 8ul << 30;
    uint64_t base_mem_usage = data_file.num_points * dim * sizeof(T);
    uint32_t batches_num = std::ceil((double)base_mem_usage / (double)max_mem_usage_per_batch);
    batches_num = std::max(opts.starters_min_assigned_batches, batches_num);
    uint32_t per_batch_num = (data_file.num_points + batches_num - 1) / batches_num;

    //collect candidates
    batched_assign_helper_t<T> hb(opts, R, dim, center_vecs, centers_num);
    diskann::cout << timer.elapsed_seconds_for_step("StartersAssign: data mmap and batch setup") << std::endl;
    timer.reset();

    diskann::cout<<"AsignStarters(Batched algo): base sz="<<data_file.num_points<<", batches="<<
                 std::min(batches_num, opts.starters_max_assigned_batches)<<
                 ", per_batch="<<per_batch_num<<" SR="<<hb.starters_graph_degree_<<std::endl;

    for (uint32_t offs = 0; offs < data_file.num_points && hb.cur_batch_ < opts.starters_max_assigned_batches; offs+= per_batch_num) {
        uint32_t vecs_cnt = std::min(data_file.num_points - offs, (size_t)per_batch_num);
        const T* batch_vecs = base_vecs + offs * dim;

        diskann::cout<<"AsignStarters(Batched algo): #"<<hb.cur_batch_<<", batch offs="<<offs<<", cnt="<<vecs_cnt<<std::endl;
        hb.assign_batch(batch_vecs, vecs_cnt, center_vecs, use_gpu, offs);
    }
    diskann::cout << timer.elapsed_seconds_for_step("StartersAssign: batched candidate collection") << std::endl;
    timer.reset();

    // Finalize candidates using the memory graph.
    Timer graph_timer;
    mmaped_graph_t graph(mem_index_file, data_file.num_points);
    graph.advise_random_access();
    assert (graph.num_nodes() == data_file.num_points);
    diskann::cout << graph_timer.elapsed_seconds_for_step("StartersAssign: graph mmap/index setup") << std::endl;

    auto [starters_cnt_arr, assigned_starters] = hb.finalize(graph, base_vecs, data_file.num_points);
    diskann::cout << timer.elapsed_seconds_for_step("StartersAssign: finalize starter assignments") << std::endl;
    timer.reset();

    InMemGraphStore starters_graph(centers_num, hb.starters_graph_degree_);
    for (int cn=0; cn < centers_num; ++cn){
        auto& nns = starters_graph.neighbours(cn);
        uint32_t* starters_c = assigned_starters.data() + cn * hb.starters_graph_degree_;
        nns.assign(starters_c, starters_c + starters_cnt_arr[cn]);
    }
    print_graph_stat(starters_graph, centers_num, "End of starters assign iter");
    diskann::cout<<std::endl;
    diskann::cout << timer.elapsed_seconds_for_step("StartersAssign: starter graph construction") << std::endl;
    timer.reset();

    starters_graph.store(out_data_file, centers_num, 0, 0);
    diskann::cout << timer.elapsed_seconds_for_step("StartersAssign: store starter graph") << std::endl;
}

// ** NNS assign algo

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
        if( C < realR ){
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

template <typename T>
void assign_starters_from_nns(const disk_builder_extra_opts_t& opts,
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
    T* base_vecs = mmaped_data_file.buf_as<T>();

    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
    if (use_gpu and gpu_avail())
        gpu_res = get_faiss_gpu_res();
    auto [all_dist, all_idxs] = assign_most_similar_from_vecs<T>(center_vecs, centers_num, dim, topk,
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
            dist_helper_t<T> ph(base_vecs, dim, dist, center_vecs + cn * dim);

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
                                                                 helper.starters_inv_index, cn, nns, idxs_pool, iter_stat))
                {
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
// ** Dispatch assign

template <typename T>
void assign_points_to_starters(const disk_builder_extra_opts_t& opts,
                               float* center_vecs, size_t centers_num, uint32_t dim,
                               size_t R,
                               const fbin_file_t& data_file,
                               const std::string& mem_index_file,
                               const std::string& out_data_file,
                               bool use_gpu=true)
{
    if(opts.starters_assign_algo == "nns"){
        assign_starters_from_nns<T>(opts, center_vecs, centers_num, dim, R, data_file, out_data_file, use_gpu);
    }else if(opts.starters_assign_algo == "nns-batched"){
        batched_assign_starters<T>(opts, center_vecs, centers_num, dim, R, data_file, mem_index_file, out_data_file, use_gpu);
    }else{
        throw std::runtime_error("Unknown starters_assign_algo value: " + opts.starters_assign_algo);
    }

}

// * Main entry points
template <typename T>
void train_starters(const fbin_file_t& data_file,
                    const std::string &center_vecs_path,
                    const diskann::Metric compareMetric,
                    const disk_builder_extra_opts_t& opts)
{

    if(opts.create_n_starters > 0){
        diskann::cout << "Clusterize " << data_file.path << " to obtain starter vectors." << std::endl;
        diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
        T* train_data = mmaped_data_file.buf_as<T>();
        //TODO add timer
        dispatch_clusterize(train_data, data_file.num_points, data_file.dim, compareMetric, opts, center_vecs_path, true);
        diskann::cout<<" Written "<<opts.create_n_starters<<" to the "<< center_vecs_path<< " file";
    }


}

template <typename T>
void assign_starters (const fbin_file_t& data_file,
                      const std::string& mem_index_file,
                      const std::string &center_vecs_path,
                      const std::string &starters_graph_path,
                      size_t R,
                      const disk_builder_extra_opts_t& opts)
{

    //Assign to every centroid up to R points from data_file and save result to the out_file.

    if (file_exists(center_vecs_path)){
        size_t vec_num, vec_dim;
        float* center_vecs;
        std::unique_ptr<float[]> center_vecs_guard;
        diskann::load_bin<float>(center_vecs_path, center_vecs, vec_num, vec_dim);
        center_vecs_guard.reset(center_vecs);
        diskann::cout << "Loaded " << vec_num << " starters from " <<center_vecs_path<< std::endl;
        assign_points_to_starters<T>(opts, center_vecs, vec_num, vec_dim, R, data_file, mem_index_file, starters_graph_path);
        diskann::cout<< "All starters " << vec_num << " link to "<<R<<" neighbors from "
        <<data_file.path<<" and saved to "<<starters_graph_path<<std::endl;
    }



}


// Explicit instantiations

template void train_starters<float>(const fbin_file_t&, const std::string&, const diskann::Metric, const disk_builder_extra_opts_t&);
template void train_starters<int8_t>(const fbin_file_t&, const std::string&, const diskann::Metric, const disk_builder_extra_opts_t&);
template void train_starters<uint8_t>(const fbin_file_t&, const std::string&, const diskann::Metric, const disk_builder_extra_opts_t&);
template void train_starters<diskann::float16_t>(const fbin_file_t&, const std::string&, const diskann::Metric, const disk_builder_extra_opts_t&);

template void assign_starters<float>(const fbin_file_t&, const std::string&, const std::string&, const std::string&, size_t, const disk_builder_extra_opts_t&);
template void assign_starters<int8_t>(const fbin_file_t&, const std::string&, const std::string&, const std::string&, size_t, const disk_builder_extra_opts_t&);
template void assign_starters<uint8_t>(const fbin_file_t&, const std::string&, const std::string&, const std::string&, size_t, const disk_builder_extra_opts_t&);
template void assign_starters<diskann::float16_t>(const fbin_file_t&, const std::string&, const std::string&, const std::string&, size_t, const disk_builder_extra_opts_t&);

}

