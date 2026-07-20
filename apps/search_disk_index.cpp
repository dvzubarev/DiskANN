// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "common_includes.h"
#include <boost/program_options.hpp>

#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/gpu/GpuDistance.h>
#include <faiss/gpu/StandardGpuResources.h>

#include <mkl.h>

#include "ann_exception.h"
#include "index.h"
#include "disk_utils.h"
#include "math_utils.h"
#include "memory_mapper.h"
#include "partition.h"
#include "pq_flash_index.h"
#include "timer.h"
#include "percentile_stats.h"
#include "program_options_utils.hpp"

#include <queue>
#include <condition_variable>
#include <mutex>
#include <thread>

#ifndef _WINDOWS
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "linux_aligned_file_reader.h"
#include "mem_utils.h"

#else
#ifdef USE_BING_INFRA
#include "bing_aligned_file_reader.h"
#else
#include "windows_aligned_file_reader.h"
#endif
#endif

#define WARMUP false

namespace po = boost::program_options;

struct search_disk_extra_opts{
    uint32_t runs_cnt = 1;
    std::string runs_aggregate_strategy = "avg";

    uint32_t batch_size = 1;
    bool precompute_on_gpu = false;
    bool unpack_faiss_codes = false;

    bool enable_starters = true;
    uint32_t starters_topk = 3;
    uint32_t starters_degree = 0;

    uint32_t local_cache_max_size = 3000;
    bool calc_dist_from_block_points = false;
    bool use_all_cached_orig_vecs = false;

    bool use_os_page_cache = false;
    double os_page_cache_loading_rate = 0.5;

    uint32_t faiss_gpu_pinned_mem_gb = 0;
    uint32_t faiss_gpu_temp_mem_gb = 0;


    std::vector<uint32_t> SLvec;
    std::string base_path;
};


void print_stats(std::string category, std::vector<float> percentiles, std::vector<float> results)
{
    diskann::cout << std::setw(20) << category << ": " << std::flush;
    for (uint32_t s = 0; s < percentiles.size(); s++)
    {
        diskann::cout << std::setw(8) << percentiles[s] << "%";
    }
    diskann::cout << std::endl;
    diskann::cout << std::setw(22) << " " << std::flush;
    for (uint32_t s = 0; s < percentiles.size(); s++)
    {
        diskann::cout << std::setw(9) << results[s];
    }
    diskann::cout << std::endl;
}

// * Helpers

struct starters_t{
    std::unique_ptr<float[]> vecs;
    size_t vecs_num = 0;
    size_t dim;

    //select k starters
    size_t k = 3;
};

void alloc_on_gpu(void** on_dev_ptr, float* data, size_t sz){
   cudaError_t err = cudaMalloc(on_dev_ptr, sz);
   if (err != cudaSuccess)
       throw diskann::ANNException("Failed to cuda malloc: code " + std::to_string(err), -1);
   err = cudaMemcpy(*on_dev_ptr, data, sz, cudaMemcpyHostToDevice);
   if (err != cudaSuccess)
       throw diskann::ANNException("Failed to copy to device mem: code " + std::to_string(err), -1);

}


// * Batched search

template <typename T,  typename CT = T, typename LabelT = uint32_t>
class BatchedSearch{
    using starter_idxs_t = std::vector<int64_t>;

public:
    BatchedSearch(faiss::IndexFlatCodes* storage,
                  starters_t&& starters,
                  const search_disk_extra_opts& opts,
                  const T* query,
                  size_t query_num,
                  size_t dim,
                  diskann::QueryStats* stats):
                      opts_(opts),
                      batch_size_(opts.batch_size),
                      query_(query),
                      query_num_(query_num),
                      query_dim_(dim),
                      stats_(stats),
                      max_lut_slots_(10),
                      lut_slots_(max_lut_slots_),
                      starter_idxs_slots_(max_lut_slots_),
                      starter_dists_slots_(max_lut_slots_),
                      cbs_on_dev_ptr_(nullptr)

    {
        if constexpr(std::is_same_v<float, T>){
            query_float_ = query;
        }else{
            query_float_guard_ = std::make_unique<float[]>(query_num * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < query_num * dim; i++) {
                query_float_guard_[i] = static_cast<float>(query[i]);
            }
            query_float_ = query_float_guard_.get();
        }
        for (auto i=0; i < max_lut_slots_; ++i)
            free_precomp_slots_.push(i);

        if (!storage){
            throw diskann::ANNException("Batched search only supported on faiss indices", -1);
        }

        //init lookup tables
        if (faiss::IndexAdditiveQuantizer* iaq = dynamic_cast<faiss::IndexAdditiveQuantizer*>(storage)){
            check_rq_input(iaq);
            precompute_lut_ = true;
            NCb_ = iaq->aq->total_codebook_size;
            //Nxdim * dim x NCb
            //LUT: N x NCb
            for (auto& lut : lut_slots_)
                lut.resize(batch_size_ * NCb_);

            if (!opts.precompute_on_gpu)
                precompute_func_ = [this, iaq](size_t i0, size_t i1, float* lut){
                    iaq->aq->compute_LUT(i1 - i0, query_float_ + (i0 * query_dim_), lut);
                };
            else{
                device_ = init_gpu(opts.faiss_gpu_pinned_mem_gb, opts.faiss_gpu_temp_mem_gb);
                //put codebooks on gpu
                size_t szb = 4 * NCb_ * query_dim_;
                alloc_on_gpu(&cbs_on_dev_ptr_, iaq->aq->codebooks.data(), szb);

                precompute_func_ = [this](size_t i0, size_t i1, float* lut){
                    faiss::gpu::GpuDistanceParams args;
                    // We need to calculate only IP
                    args.metric = faiss::MetricType::METRIC_INNER_PRODUCT;

                    // calculate all pairwise distances
                    args.k = -1;
                    args.dims = query_dim_;
                    args.vectors = cbs_on_dev_ptr_;
                    args.numVectors = NCb_;
                    args.queries = query_float_ + i0 * query_dim_;
                    args.numQueries = i1 - i0;
                    args.outDistances = lut;
                    args.device = device_;
                    faiss::gpu::bfKnn(&gpu_res_, args);
                };

            }

        }

        //Init starters

        if ( starters.vecs_num > 0 ){
            for (auto& st : starter_idxs_slots_)
                st.resize(batch_size_ * starters.k);
            for (auto& st : starter_dists_slots_)
                st.resize(batch_size_ * starters.k);

            if (starters.dim != query_dim_){
                throw diskann::ANNException("Starters dim and query dim does not match", -1);
            }
            if( device_ == -1 ){
                device_ = init_gpu(opts.faiss_gpu_pinned_mem_gb, opts.faiss_gpu_temp_mem_gb);
            }
            compute_starters_ = true;
            starters_num_ = starters.vecs_num;
            starters_topk_ = starters.k;
            size_t szb = 4 * starters.vecs_num * starters.dim;
            alloc_on_gpu(&starters_on_dev_ptr_, starters.vecs.get(), szb);

        }



    }
    ~BatchedSearch()
    {

        if (cbs_on_dev_ptr_)
            cudaFree(cbs_on_dev_ptr_);
        if (starters_on_dev_ptr_){
            cudaFree(starters_on_dev_ptr_);
        }
    }

    void check_rq_input(faiss::IndexAdditiveQuantizer* iaq)
    {
        if(not opts_.unpack_faiss_codes){
            if (iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_qint8 and
                iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_float)
                throw diskann::ANNException("Unsupported search type: " + std::to_string((int)iaq->aq->search_type), -1);
        } else if (iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_qint8)
                 throw diskann::ANNException("Unsupported search type (unpack_faiss_codes=true): " + std::to_string((int)iaq->aq->search_type), -1);

    }

    int init_gpu(uint32_t faiss_gpu_pinned_mem_gb, uint32_t faiss_gpu_temp_mem_gb){
        int numDev = -1;
        cudaError_t err = cudaGetDeviceCount(&numDev);
        if (err != cudaSuccess)
            throw diskann::ANNException("precompute_on_gpu flag is set, but GPU returns err code " + std::to_string(err), -1);

        //Init faiss resources
        gpu_res_.setTempMemory(faiss_gpu_temp_mem_gb * 1024 * 1024 * 1024);
        gpu_res_.setPinnedMemory(faiss_gpu_pinned_mem_gb * 1024 * 1024 * 1024);

        int device = faiss::gpu::getCurrentDevice();
        //init devices for faiss
        gpu_res_.getResources()->initializeForDevice(device);
        return device;
    }

    void compute_lut_for_range(size_t i0, size_t i1, int precomp_slot){
        auto& precomp_buf = lut_slots_[precomp_slot];

        diskann::Timer cpu_timer;

        //Precompute distances for a batch
        precompute_func_(i0, i1, precomp_buf.data());
        //add once to the first query
        if (stats_){
            (stats_ + i0)->batch_precompute_us += (float)cpu_timer.elapsed();
            (stats_ + i0)->total_us += (float)cpu_timer.elapsed();
        }



    }

    void compute_starters_for_range(size_t i0, size_t i1, int precomp_slot){

        faiss::gpu::GpuDistanceParams args;
        args.metric = faiss::MetricType::METRIC_L2;

        args.k = starters_topk_;
        args.dims = query_dim_;
        args.vectors = starters_on_dev_ptr_;
        args.numVectors = starters_num_;
        args.queries = query_float_ + i0 * query_dim_;
        args.numQueries = i1 - i0;
        args.outDistances = starter_dists_slots_[precomp_slot].data();
        args.outIndices = starter_idxs_slots_[precomp_slot].data();

        args.device = device_;

        diskann::Timer cpu_timer;
        faiss::gpu::bfKnn(&gpu_res_, args);

        if (stats_){
            (stats_ + i0)->batch_precompute_us += (float)cpu_timer.elapsed();
            (stats_ + i0)->total_us += (float)cpu_timer.elapsed();
        }
    }

    int acquire_slot(diskann::QueryStats* stats){
        //acquire precompute slot where to save precompute table
        diskann::Timer wait_timer;

        std::unique_lock lk(free_slots_access_);
        free_precom_slots_cond_.wait(lk, [this]{return !free_precomp_slots_.empty();});
        int precomp_slot = free_precomp_slots_.front();
        free_precomp_slots_.pop();
        if (stats) {
            stats_->precompute_wait_us += (float)wait_timer.elapsed();
            stats_->total_us += (float)wait_timer.elapsed();
        }
        return precomp_slot;
    }

    void precomp_thread_func(){
        for (size_t i0 = 0; i0 < query_num_; i0 += batch_size_){
            size_t i1 = std::min(i0 + batch_size_, query_num_);

            int precomp_slot = -1;


            if (precompute_lut_){
                precomp_slot = acquire_slot(stats_ ? (stats_ + i0) : nullptr);
                compute_lut_for_range(i0, i1, precomp_slot);
            }

            starter_idxs_t starter_idxs;
            if (compute_starters_) {
                if (precomp_slot == -1){
                    precomp_slot = acquire_slot(stats_ ? (stats_ + i0) : nullptr);
                }
                compute_starters_for_range(i0, i1, precomp_slot);
            }

            std::lock_guard lg(search_queue_access_);
            search_queue_.push({i0, i1, precomp_slot});
            search_queue_cond_.notify_one();
        }
        std::lock_guard lg(search_queue_access_);
        search_queue_.push({0, 0, 0});
        search_queue_cond_.notify_one();

    }


    void search(diskann::PQFlashIndex<T, CT, LabelT>* flash_index,
                uint32_t L, uint32_t SL,
                const uint32_t recall_at,
                uint32_t optimized_beamwidth,
                std::vector<float>& query_result_dists,
                std::vector<uint64_t>& query_result_ids_64,
                const bool use_reorder_data)
    {

        //start precompute thread
        std::thread precomp_thread(&BatchedSearch::precomp_thread_func, this);


        size_t i0, i1, precomp_slot;
        while (true) {
            {
                diskann::Timer wait_timer;

                std::unique_lock lk(search_queue_access_);
                search_queue_cond_.wait(lk, [this]{return !search_queue_.empty();});
                std::tie(i0, i1, precomp_slot) = search_queue_.front();
                search_queue_.pop();

                if (stats_) {
                    (stats_ + i0)->search_wait_us += (float)wait_timer.elapsed();
                    (stats_ + i0)->total_us += (float)wait_timer.elapsed();
                }

            }
            if (i0 == 0 && i1 == 0)
                break;


#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = i0; i < i1; i++) {
                diskann::search_extra_args args;
                if(precompute_lut_)
                    args.LUT = std::span(lut_slots_[precomp_slot].data() + (i-i0) * NCb_, NCb_);
                if(compute_starters_){
                    args.centr_idxs = std::span(starter_idxs_slots_[precomp_slot].data() + (i-i0) * starters_topk_, starters_topk_);
                    args.centr_dists = std::span(starter_dists_slots_[precomp_slot].data() + (i-i0) * starters_topk_, starters_topk_);
                    args.starters_max_degree = opts_.starters_degree;
                }
                args.local_cache_max_size = opts_.local_cache_max_size;
                args.calc_dist_from_block_points = opts_.calc_dist_from_block_points;
                args.use_all_cached_orig_vecs = opts_.use_all_cached_orig_vecs;
                args.SL = SL;


                flash_index->faiss_cached_beam_search(query_ + (i * query_dim_),
                                                      recall_at, L,
                                                      query_result_ids_64.data() + (i * recall_at),
                                                      query_result_dists.data() + (i * recall_at),
                                                      optimized_beamwidth,
                                                      stats_ + i,
                                                      args);


            }

            std::lock_guard lg(free_slots_access_);
            free_precomp_slots_.push(precomp_slot);
            free_precom_slots_cond_.notify_one();
        }

        precomp_thread.join();
    }


    search_disk_extra_opts opts_;
    uint32_t batch_size_;

    const T* query_;
    const float* query_float_;
    std::unique_ptr<float[]> query_float_guard_;
    size_t query_num_;
    size_t query_dim_;
    diskann::QueryStats* stats_;

    faiss::gpu::StandardGpuResources gpu_res_;

    bool precompute_lut_ = false;
    std::function<void(size_t, size_t, float*)> precompute_func_;
    //number of codebooks
    uint32_t NCb_;
    //For precomputing on GPU
    void* cbs_on_dev_ptr_ = nullptr;

    //Starters
    bool compute_starters_ = false;
    void* starters_on_dev_ptr_  = nullptr;
    uint32_t starters_num_;
    uint32_t starters_topk_;


    //GPU device
    int device_ = -1;




    int max_lut_slots_;
    std::vector<std::vector<float>> lut_slots_;
    std::vector<starter_idxs_t> starter_idxs_slots_;
    std::vector<std::vector<float>> starter_dists_slots_;

    //all concurent machinery
    std::queue<std::tuple<size_t, size_t, int>> search_queue_;
    std::mutex search_queue_access_;
    std::condition_variable search_queue_cond_;

    std::queue<size_t> free_precomp_slots_;
    std::mutex free_slots_access_;
    std::condition_variable free_precom_slots_cond_;

   
};

void prepare_index_page_cache(const std::string& index_path_prefix, const search_disk_extra_opts& opts){
    auto disk_index_file = index_path_prefix + "_disk.index";
    diskann::drop_page_cache(disk_index_file);
    if (opts.use_os_page_cache){
        diskann::load_pages(disk_index_file, opts.os_page_cache_loading_rate);
        auto cached_ratio = diskann::cached_pages_percentage(disk_index_file);
        diskann::cerr<<"after load cache: index file cached_pages_ratio="<<cached_ratio<<std::endl;
    }

}

struct search_result_t{
    double recall=0;
    double qps=0;
    double mean_latency=0;
    double mean_ios=0;
    double mean_cpu_us=0;
    double mean_precompute_wait_us=0;
    double mean_search_wait_us=0;
    double mean_precompute_cpu_us=0;
    double mean_io_us=0;
    double mean_cache_hits=0;

};

// * Search functions

search_result_t aggregate_run_results(const std::string& aggr, std::list<search_result_t>& run_results){
    // avg, drop_minmax_avg_rest, min.
    if (aggr == "drop_minmax_avg_rest" and run_results.size() < 3){
        throw std::runtime_error("For drop_minmax_avg_rest strategy at least 3 runs should be available!");
    }

    if (aggr == "drop_minmax_avg_rest"){
        auto [min_it, max_it] = std::minmax_element(std::begin(run_results), std::end(run_results),
                                                    [](const search_result_t& r1, const search_result_t& r2){ return r1.qps < r2.qps;});

        run_results.erase(min_it);
        run_results.erase(max_it);
    }
    if (aggr == "drop_minmax_avg_rest" or aggr == "avg") {
        search_result_t avg_result;
        auto cnt = run_results.size();
        for (const auto& res : run_results){
            avg_result.qps += res.qps/cnt;
            avg_result.recall += res.recall/cnt;
            avg_result.mean_latency += res.mean_latency/cnt;
            avg_result.mean_ios += res.mean_ios/cnt;
            avg_result.mean_cpu_us += res.mean_cpu_us/cnt;
            avg_result.mean_precompute_wait_us += res.mean_precompute_wait_us/cnt;
            avg_result.mean_search_wait_us += res.mean_search_wait_us/cnt;
            avg_result.mean_precompute_cpu_us += res.mean_precompute_cpu_us/cnt;
            avg_result.mean_io_us += res.mean_io_us/cnt;
            avg_result.mean_cache_hits += res.mean_cache_hits/cnt;
        }
        return avg_result;
    }else if (aggr == "min"){
        auto min_it = std::min_element(std::begin(run_results), std::end(run_results),
                                       [](const search_result_t& r1, const search_result_t& r2){ return r1.qps < r2.qps;});

        return *min_it;
    }

    throw std::runtime_error("Unknown aggregation strategy: " + aggr);
}

template<typename T>
std::string type_to_ext()
{
    if constexpr (std::is_same_v<T, std::uint8_t>){
        return ".u8bin";
    }
    else if constexpr (std::is_same_v<T, diskann::float16_t>){
        return ".f16bin";
    }
    else if constexpr (std::is_same_v<T, float>){
        return ".fbin";
    }
    else{
        throw std::invalid_argument("unknown type");
    }
}

template <typename T,  typename CT = T, typename LabelT = uint32_t>
int search_disk_index(diskann::Metric &metric, const std::string &index_path_prefix,
                      const std::string &result_output_prefix, const std::string &query_file_prefix, std::string &gt_file,
                      const uint32_t num_threads, const uint32_t recall_at, const uint32_t beamwidth,
                      const uint32_t num_nodes_to_cache, const uint32_t search_io_limit,
                      const std::vector<uint32_t> &Lvec, const float fail_if_recall_below,
                      const std::vector<std::string> &query_filters, const bool use_reorder_data = false,
                      const bool print_io_time = false,
                      const search_disk_extra_opts& extra_opts = search_disk_extra_opts())
{
    diskann::cout << "Search parameters: #threads: " << num_threads << ", ";
    if (beamwidth <= 0)
        diskann::cout << "beamwidth to be optimized for each L value" << std::flush;
    else
        diskann::cout << " beamwidth: " << beamwidth << std::flush;
    if (search_io_limit == std::numeric_limits<uint32_t>::max())
        diskann::cout << "." << std::endl;
    else
        diskann::cout << ", io_limit: " << search_io_limit << "." << std::endl;

    std::string warmup_query_file = index_path_prefix + "_sample_data.bin";

    // load query bin
    T *query = nullptr;
    uint32_t *gt_ids = nullptr;
    float *gt_dists = nullptr;
    size_t query_num, query_dim, query_aligned_dim, gt_num, gt_dim;
    if(extra_opts.batch_size > 1){
        diskann::load_bin<T>(query_file_prefix + type_to_ext<T>(), query, query_num, query_dim);
        query_aligned_dim = query_dim;
    }else{
        diskann::load_aligned_bin<T>(query_file_prefix + type_to_ext<T>(), query, query_num, query_dim, query_aligned_dim);
    }


    // load compressed query vectors if they exist
    CT *compressed_query = nullptr;
    size_t compressed_num, compressed_query_dim, aligned_compressed_query_dim;
    auto compressed_query_file = query_file_prefix + "_compressed" + type_to_ext<CT>();
    if (file_exists(compressed_query_file)) {
        diskann::load_aligned_bin<CT>(compressed_query_file, compressed_query,
                                      compressed_num, compressed_query_dim,
                                      aligned_compressed_query_dim);
        if (compressed_num != query_num) {
            throw diskann::ANNException("Compressed points num != original vectors num", -1);
        }

    }


    bool filtered_search = false;
    if (!query_filters.empty())
    {
        filtered_search = true;
        if (query_filters.size() != 1 && query_filters.size() != query_num)
        {
            std::cout << "Error. Mismatch in number of queries and size of query "
                         "filters file"
                      << std::endl;
            return -1; // To return -1 or some other error handling?
        }
    }

    bool calc_recall_flag = false;
    if (gt_file != std::string("null") && gt_file != std::string("NULL") && file_exists(gt_file))
    {
        diskann::load_truthset(gt_file, gt_ids, gt_dists, gt_num, gt_dim);
        if (gt_num != query_num)
        {
            diskann::cout << "Error. Mismatch in number of queries and ground truth data" << std::endl;
        }
        calc_recall_flag = true;
    }

    std::shared_ptr<AlignedFileReader> reader = nullptr;
#ifdef _WINDOWS
#ifndef USE_BING_INFRA
    reader.reset(new WindowsAlignedFileReader());
#else
    reader.reset(new diskann::BingAlignedFileReader());
#endif
#else
    reader.reset(new LinuxAlignedFileReader(extra_opts.use_os_page_cache));
#endif

    std::unique_ptr<diskann::PQFlashIndex<T, CT, LabelT>> _pFlashIndex(
       new diskann::PQFlashIndex<T, CT, LabelT>(reader, metric));

    int res = _pFlashIndex->load(num_threads, index_path_prefix.c_str(), extra_opts.base_path);

    if (res != 0)
    {
        return res;
    }

    std::vector<uint32_t> node_list;
    diskann::cout << "Caching " << num_nodes_to_cache << " nodes around medoid(s)" << std::endl;
    _pFlashIndex->cache_bfs_levels(num_nodes_to_cache, node_list);
    // if (num_nodes_to_cache > 0)
    //     _pFlashIndex->generate_cache_list_from_sample_queries(warmup_query_file, 15, 6, num_nodes_to_cache,
    //     num_threads, node_list);
    _pFlashIndex->load_cache_list(node_list);
    node_list.clear();
    node_list.shrink_to_fit();

    omp_set_num_threads(num_threads);

    uint64_t warmup_L = 20;
    uint64_t warmup_num = 0, warmup_dim = 0, warmup_aligned_dim = 0;
    T *warmup = nullptr;

    if (WARMUP)
    {
        if (file_exists(warmup_query_file))
        {
            diskann::load_aligned_bin<T>(warmup_query_file, warmup, warmup_num, warmup_dim, warmup_aligned_dim);
        }
        else
        {
            warmup_num = (std::min)((uint32_t)150000, (uint32_t)15000 * num_threads);
            warmup_dim = query_dim;
            warmup_aligned_dim = query_aligned_dim;
            diskann::alloc_aligned(((void **)&warmup), warmup_num * warmup_aligned_dim * sizeof(T), 8 * sizeof(T));
            std::memset(warmup, 0, warmup_num * warmup_aligned_dim * sizeof(T));
            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_int_distribution<> dis(-128, 127);
            for (uint32_t i = 0; i < warmup_num; i++)
            {
                for (uint32_t d = 0; d < warmup_dim; d++)
                {
                    warmup[i * warmup_aligned_dim + d] = (T)dis(gen);
                }
            }
        }
        diskann::cout << "Warming up index... " << std::flush;
        std::vector<uint64_t> warmup_result_ids_64(warmup_num, 0);
        std::vector<float> warmup_result_dists(warmup_num, 0);

#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)warmup_num; i++)
        {
            _pFlashIndex->cached_beam_search(warmup + (i * warmup_aligned_dim), 1, warmup_L,
                                             warmup_result_ids_64.data() + (i * 1),
                                             warmup_result_dists.data() + (i * 1), 4);
        }
        diskann::cout << "..done" << std::endl;
    }

    //load starters
    starters_t starters;
    if (extra_opts.enable_starters) {
        starters.k = extra_opts.starters_topk;
        starters.vecs = _pFlashIndex->get_starter_vecs(starters.vecs_num, starters.dim);
    }


    diskann::cout.setf(std::ios_base::fixed, std::ios_base::floatfield);
    diskann::cout.precision(2);

    std::string recall_string = "Recall@" + std::to_string(recall_at);
    diskann::cout << std::setw(6) << "L" << std::setw(12) << "Cache hits" << std::setw(16) << "QPS" << std::setw(19)
    << "Mean Latency (μs)" << std::setw(16) << "Mean IOs" << std::setw(20) << "Precompute (μs)" << std::setw(16)
    << "CPU (μs)";
    if (print_io_time){
        diskann::cout << std::setw(16) << "IO (μs)"<< std::setw(20) << "Precomp wait (μs)"
        << std::setw(20) << "Search wait (μs)";
    }
    if (calc_recall_flag){
        diskann::cout << std::setw(16) << recall_string;
    }
    diskann::cout << std::endl;

    diskann::cout << "==============================================================="
                     "======================================================="
                  << std::endl;

    std::vector<std::vector<uint32_t>> query_result_ids(Lvec.size());
    std::vector<std::vector<float>> query_result_dists(Lvec.size());

    uint32_t optimized_beamwidth = 2;

    double best_recall = 0.0;

    double starters_diversification = -1;
    std::vector<std::vector<search_result_t>> all_results;
    for (int run_num=0; run_num < extra_opts.runs_cnt; ++run_num) {
        std::vector<search_result_t> run_resutlts;
        for (uint32_t test_id = 0; test_id < Lvec.size(); test_id++) {

            prepare_index_page_cache(index_path_prefix, extra_opts);

            uint32_t L = Lvec[test_id];
            uint32_t SL = 0;
            if(not extra_opts.SLvec.empty())
                SL = extra_opts.SLvec[test_id];

            if (L + SL < recall_at)
            {
                diskann::cout << "Ignoring search with L:" << L + SL << " since it's smaller than K:" << recall_at << std::endl;
                continue;
            }

            if (beamwidth <= 0)
            {
                diskann::cout << "Tuning beamwidth.." << std::endl;
                optimized_beamwidth =
                    optimize_beamwidth(_pFlashIndex, warmup, warmup_num, warmup_aligned_dim, L, optimized_beamwidth);
            }
            else
                optimized_beamwidth = beamwidth;

            query_result_ids[test_id].resize(recall_at * query_num);
            query_result_dists[test_id].resize(recall_at * query_num);

            auto stats = new diskann::QueryStats[query_num];

            std::vector<uint64_t> query_result_ids_64(recall_at * query_num);
            //delete caches from previous runs
            mkl_free_buffers();
            auto s = std::chrono::high_resolution_clock::now();

            if (extra_opts.batch_size > 1){
                faiss::IndexFlatCodes* storage = _pFlashIndex->get_faiss_storage();
                BatchedSearch<T, CT, LabelT> bs(storage, std::move(starters), extra_opts,
                                                query, query_num, query_aligned_dim, stats);

                if (extra_opts.unpack_faiss_codes){
                    //prepare faiss codes to speed up distance computation
                    _pFlashIndex->unpack_faiss_codes();
                }

                //Do not add preparation time to the total time
                s = std::chrono::high_resolution_clock::now();

                bs.search(_pFlashIndex.get(), L, SL, recall_at, optimized_beamwidth, query_result_dists[test_id], query_result_ids_64, use_reorder_data);
            }else{

#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t i = 0; i < (int64_t)query_num; i++)
                {
                    if (!filtered_search)
                    {
                        if (!compressed_query) {

                            _pFlashIndex->cached_beam_search(query + (i * query_aligned_dim), recall_at, L,
                                                             query_result_ids_64.data() + (i * recall_at),
                                                             query_result_dists[test_id].data() + (i * recall_at),
                                                             optimized_beamwidth, use_reorder_data, stats + i);
                        }else{
                            _pFlashIndex->cached_beam_search(query + (i * query_aligned_dim),
                                                             compressed_query + (i * aligned_compressed_query_dim),
                                                             recall_at, L,
                                                             query_result_ids_64.data() + (i * recall_at),
                                                             query_result_dists[test_id].data() + (i * recall_at),
                                                             optimized_beamwidth, stats + i);
                        }

                    }
                    else
                    {
                        LabelT label_for_search;
                        if (query_filters.size() == 1)
                        { // one label for all queries
                            label_for_search = _pFlashIndex->get_converted_label(query_filters[0]);
                        }
                        else
                        { // one label for each query
                            label_for_search = _pFlashIndex->get_converted_label(query_filters[i]);
                        }
                        _pFlashIndex->cached_beam_search(
                                                         query + (i * query_aligned_dim), recall_at, L, query_result_ids_64.data() + (i * recall_at),
                                                         query_result_dists[test_id].data() + (i * recall_at), optimized_beamwidth, true, label_for_search,
                                                         use_reorder_data, stats + i);
                    }
                }
            }
            auto e = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> diff = e - s;
            search_result_t result;
            result.qps = (1.0 * query_num) / (1.0 * diff.count());

            diskann::convert_types<uint64_t, uint32_t>(query_result_ids_64.data(), query_result_ids[test_id].data(),
                                                       query_num, recall_at);

            result.mean_latency = diskann::get_mean_stats<float>(
                                                                 stats, query_num, [](const diskann::QueryStats &stats) { return stats.total_us; });

            result.mean_ios = diskann::get_mean_stats<uint32_t>(stats, query_num,
                                                                [](const diskann::QueryStats &stats) { return stats.n_ios; });

            result.mean_cpu_us = diskann::get_mean_stats<float>(stats, query_num,
                                                                [](const diskann::QueryStats &stats) { return stats.cpu_us; });

            result.mean_precompute_wait_us = diskann::get_mean_stats<float>(stats, query_num,
                                                                            [](const diskann::QueryStats &stats) { return stats.precompute_wait_us; });



            result.mean_search_wait_us = diskann::get_mean_stats<float>(stats, query_num,
                                                                        [](const diskann::QueryStats &stats) { return stats.search_wait_us; });

            result.mean_precompute_cpu_us = diskann::get_mean_stats<float>(stats, query_num,
                                                                           [](const diskann::QueryStats &stats) { return stats.batch_precompute_us; });
            result.mean_io_us = diskann::get_mean_stats<float>(stats, query_num,
                                                               [](const diskann::QueryStats &stats) { return stats.io_us; });


            result.mean_cache_hits = diskann::get_mean_stats<float>(stats, query_num,
                                                                    [](const diskann::QueryStats &stats) { return stats.n_cache_hits; });

            // double recall = 0;
            if (calc_recall_flag)
            {
                result.recall = diskann::calculate_recall((uint32_t)query_num, gt_ids, gt_dists, (uint32_t)gt_dim,
                                                          query_result_ids[test_id].data(), recall_at, recall_at);
                best_recall = std::max(result.recall, best_recall);
            }
            run_resutlts.push_back(result);

            if (starters_diversification == -1)
                starters_diversification = diskann::get_starters_diversification(stats, query_num);
            delete[] stats;
        }
        all_results.push_back(run_resutlts);
    }

    for(int level=0; level < Lvec.size(); ++level){
        std::list<search_result_t> level_results;
        for (const auto& run_results : all_results){
            level_results.push_back(run_results[level]);
        }
        auto ar = aggregate_run_results(extra_opts.runs_aggregate_strategy, level_results);
        diskann::cout << std::setw(6) << Lvec[level] << std::setw(12) << ar.mean_cache_hits << std::setw(16) << ar.qps
        << std::setw(16) << ar.mean_latency << std::setw(16) << ar.mean_ios
        << std::setw(20) << ar.mean_precompute_cpu_us << std::setw(16) << ar.mean_cpu_us;
        if (print_io_time){
            diskann::cout << std::setw(16) << ar.mean_io_us <<std::setw(20) << ar.mean_precompute_wait_us
            << std::setw(20) << ar.mean_search_wait_us;
        }
        if (calc_recall_flag){
            diskann::cout << std::setw(16) << ar.recall;
        }
        diskann::cout << std::endl;
    }







    diskann::cout<<"Starters diversification across all queries: "
    <<starters_diversification<<std::endl;

    diskann::cout << "Done searching. Now saving results " << std::endl;
    uint64_t test_id = 0;
    for (auto L : Lvec)
    {
        if (L < recall_at)
            continue;

        std::string cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_idx_uint32.bin";
        diskann::save_bin<uint32_t>(cur_result_path, query_result_ids[test_id].data(), query_num, recall_at);

        cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_dists_float.bin";
        diskann::save_bin<float>(cur_result_path, query_result_dists[test_id++].data(), query_num, recall_at);
    }

    if(extra_opts.batch_size > 1)
        delete[] query;
    else
        diskann::aligned_free(query);
    diskann::aligned_free(compressed_query);
    delete [] gt_ids;
    delete [] gt_dists;
    if (warmup != nullptr)
        diskann::aligned_free(warmup);
    return best_recall >= fail_if_recall_below ? 0 : -1;
}

int main(int argc, char **argv)
{
    std::string data_type, comp_data_type, dist_fn, index_path_prefix, result_path_prefix, query_file, gt_file, filter_label,
        label_type, query_filters_file;
    uint32_t num_threads, K, W, num_nodes_to_cache, search_io_limit;
    std::vector<uint32_t> Lvec, SLvec;
    bool use_reorder_data = false, print_io_time = false;
    float fail_if_recall_below = 0.0f;
    search_disk_extra_opts extra_opts;
    std::string base_path;

    po::options_description desc{
        program_options_utils::make_program_description("search_disk_index", "Searches on-disk DiskANN indexes")};
    try
    {
        desc.add_options()("help,h", "Print information on arguments");

        // Required parameters
        po::options_description required_configs("Required");
        required_configs.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                                       program_options_utils::DATA_TYPE_DESCRIPTION);
        required_configs.add_options()("comp_data_type", po::value<std::string>(&comp_data_type)->default_value("float"),
                                       program_options_utils::DATA_TYPE_DESCRIPTION);
        required_configs.add_options()("dist_fn", po::value<std::string>(&dist_fn)->required(),
                                       program_options_utils::DISTANCE_FUNCTION_DESCRIPTION);
        required_configs.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(),
                                       program_options_utils::INDEX_PATH_PREFIX_DESCRIPTION);
        required_configs.add_options()("result_path", po::value<std::string>(&result_path_prefix)->required(),
                                       program_options_utils::RESULT_PATH_DESCRIPTION);
        required_configs.add_options()("query_file", po::value<std::string>(&query_file)->required(),
                                       program_options_utils::QUERY_FILE_DESCRIPTION);
        required_configs.add_options()("recall_at,K", po::value<uint32_t>(&K)->required(),
                                       program_options_utils::NUMBER_OF_RESULTS_DESCRIPTION);
        required_configs.add_options()("search_list,L",
                                       po::value<std::vector<uint32_t>>(&Lvec)->multitoken()->required(),
                                       program_options_utils::SEARCH_LIST_DESCRIPTION);


        // Optional parameters
        po::options_description optional_configs("Optional");

        optional_configs.add_options()("full_starters_list",
                                       po::value<std::vector<uint32_t>>(&extra_opts.SLvec)->multitoken(),
                                       "Size of starters queue to use.");
        optional_configs.add_options()("base_path", po::value<std::string>(&extra_opts.base_path)->default_value(std::string()),
                                       "temp");
        optional_configs.add_options()("gt_file", po::value<std::string>(&gt_file)->default_value(std::string("null")),
                                       program_options_utils::GROUND_TRUTH_FILE_DESCRIPTION);
        optional_configs.add_options()("beamwidth,W", po::value<uint32_t>(&W)->default_value(2),
                                       program_options_utils::BEAMWIDTH);
        optional_configs.add_options()("num_nodes_to_cache", po::value<uint32_t>(&num_nodes_to_cache)->default_value(0),
                                       program_options_utils::NUMBER_OF_NODES_TO_CACHE);
        optional_configs.add_options()("local_cache_max_size", po::value<uint32_t>(&extra_opts.local_cache_max_size)->default_value(extra_opts.local_cache_max_size),
                                       program_options_utils::NUMBER_OF_NODES_TO_CACHE);
        optional_configs.add_options()("runs_cnt", po::value<uint32_t>(&extra_opts.runs_cnt)->default_value(extra_opts.runs_cnt),
                                       "If runs_cnt > 1 launch specified number of runs and aggregate results according to --runs_aggregate_strategy.");
        optional_configs.add_options()("runs_aggregate_strategy", po::value<std::string>(&extra_opts.runs_aggregate_strategy)->default_value(extra_opts.runs_aggregate_strategy),
                                       "Runs aggregation strategy (avg by default)."
                                       "Possible values: avg - average all metrics; drop_minmax_avg_rest - drop runs with min/max QPS and average the rest;"
                                       " min - select the run with minimal QPS.");

        optional_configs.add_options()("batch_size", po::value<uint32_t>(&extra_opts.batch_size)->default_value(extra_opts.batch_size),
                                       "Process queries in batches. It has effect only when using with faiss indices.");
        optional_configs.add_options()("precompute_on_gpu", po::bool_switch()->default_value(false),
                                       "Precompute distance for batched queries on gpu (for batch_size > 1).");
        optional_configs.add_options()("unpack_faiss_codes", po::bool_switch()->default_value(false),
                                       "Unpack compressed vectors to uint16_t codes to speed up search.");

        optional_configs.add_options()("disable_starters", po::bool_switch()->default_value(false),
                                       "Do not use starters even if they are stored along with index.");
        optional_configs.add_options()("starters_topk", po::value<uint32_t>(&extra_opts.starters_topk)->default_value(extra_opts.starters_topk),
                                       "For each query vector perform knn on starters and select k most similar of them to start search from their neighbors.");
        optional_configs.add_options()("starters_degree", po::value<uint32_t>(&extra_opts.starters_degree)->default_value(extra_opts.starters_degree),
                                       "Limit max number of neighbors for a starter to this number. "
                                       "If 0 use all neighbours.");

        optional_configs.add_options()("calc_dist_from_block_points", po::bool_switch()->default_value(false),
                                       "Add all points and their neighbour from the block to the search queue.");
        optional_configs.add_options()("use_all_cached_orig_vecs", po::bool_switch()->default_value(false),
                                       "Add all original vectors from the loaded blocks to the final neighbors list(full_retset).");

        optional_configs.add_options()("use_os_page_cache", po::bool_switch()->default_value(false),
                                       "When set to true do not pass O_DIRECT when opening index file.");

        optional_configs.add_options()("os_page_cache_loading_rate", po::value<double>(&extra_opts.os_page_cache_loading_rate)->default_value(extra_opts.os_page_cache_loading_rate),
                                       "When use_os_page_cache is true, preload a portion of pages before search."
                                       "When this value is 0, drop cache for all pages, when 1 load all pages sequentially.");
        optional_configs.add_options()("faiss_gpu_pinned_mem_gb", po::value<uint32_t>(&extra_opts.faiss_gpu_pinned_mem_gb)->default_value(extra_opts.faiss_gpu_pinned_mem_gb),
                                       "Propagated to faiss::gpu::StandardGpuResources::setPinnedMemory()");
        optional_configs.add_options()("faiss_gpu_temp_mem_gb", po::value<uint32_t>(&extra_opts.faiss_gpu_temp_mem_gb)->default_value(extra_opts.faiss_gpu_temp_mem_gb),
                                       "Propagated to faiss::gpu::StandardGpuResources::setTempMemory()");



        optional_configs.add_options()(
            "search_io_limit",
            po::value<uint32_t>(&search_io_limit)->default_value(std::numeric_limits<uint32_t>::max()),
            "Max #IOs for search.  Default value: uint32::max()");
        optional_configs.add_options()("num_threads,T",
                                       po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                                       program_options_utils::NUMBER_THREADS_DESCRIPTION);
        optional_configs.add_options()("use_reorder_data", po::bool_switch()->default_value(false),
                                       "Include full precision data in the index. Use only in "
                                       "conjuction with compressed data on SSD.  Default value: false");
        optional_configs.add_options()("filter_label",
                                       po::value<std::string>(&filter_label)->default_value(std::string("")),
                                       program_options_utils::FILTER_LABEL_DESCRIPTION);
        optional_configs.add_options()("query_filters_file",
                                       po::value<std::string>(&query_filters_file)->default_value(std::string("")),
                                       program_options_utils::FILTERS_FILE_DESCRIPTION);
        optional_configs.add_options()("label_type", po::value<std::string>(&label_type)->default_value("uint"),
                                       program_options_utils::LABEL_TYPE_DESCRIPTION);
        optional_configs.add_options()("fail_if_recall_below",
                                       po::value<float>(&fail_if_recall_below)->default_value(0.0f),
                                       program_options_utils::FAIL_IF_RECALL_BELOW);
        optional_configs.add_options()("print_io_time", po::bool_switch()->default_value(false),
                                       "Print time spent in IO");


        // Merge required and optional parameters
        desc.add(required_configs).add(optional_configs);

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help"))
        {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
        if (vm["use_reorder_data"].as<bool>())
            use_reorder_data = true;
        if (vm["print_io_time"].as<bool>())
            print_io_time = true;
        if (vm["precompute_on_gpu"].as<bool>())
            extra_opts.precompute_on_gpu = true;
        if (vm["unpack_faiss_codes"].as<bool>())
            extra_opts.unpack_faiss_codes = true;
        if (vm["disable_starters"].as<bool>())
            extra_opts.enable_starters = false;
        if (vm["calc_dist_from_block_points"].as<bool>())
            extra_opts.calc_dist_from_block_points = true;
        if (vm["use_all_cached_orig_vecs"].as<bool>())
            extra_opts.use_all_cached_orig_vecs = true;
        if (vm["use_os_page_cache"].as<bool>())
            extra_opts.use_os_page_cache = true;

    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    diskann::Metric metric;
    if (dist_fn == std::string("mips"))
    {
        metric = diskann::Metric::INNER_PRODUCT;
    }
    else if (dist_fn == std::string("l2"))
    {
        metric = diskann::Metric::L2;
    }
    else if (dist_fn == std::string("cosine"))
    {
        metric = diskann::Metric::COSINE;
    }
    else
    {
        std::cout << "Unsupported distance function. Currently only L2/ Inner "
                     "Product/Cosine are supported."
                  << std::endl;
        return -1;
    }

    if ((data_type != std::string("float")) && (metric == diskann::Metric::INNER_PRODUCT))
    {
        std::cout << "Currently support only floating point data for Inner Product." << std::endl;
        return -1;
    }

    if (use_reorder_data && data_type != std::string("float"))
    {
        std::cout << "Error: Reorder data for reordering currently only "
                     "supported for float data type."
                  << std::endl;
        return -1;
    }

    if (filter_label != "" && query_filters_file != "")
    {
        std::cerr << "Only one of filter_label and query_filters_file should be provided" << std::endl;
        return -1;
    }

    if(not extra_opts.SLvec.empty() and extra_opts.SLvec.size() != Lvec.size()){
        std::cerr << "SLvec should have the same number of values as Lvec" << std::endl;
        return -1;
    }

    std::vector<std::string> query_filters;
    if (filter_label != "")
    {
        query_filters.push_back(filter_label);
    }
    else if (query_filters_file != "")
    {
        query_filters = read_file_to_vector_of_strings(query_filters_file);
    }

    try
    {
        if (!query_filters.empty() && label_type == "ushort")
        {
            if (data_type == std::string("float"))
                return search_disk_index<float, float, uint16_t>(
                    metric, index_path_prefix, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t, diskann::float16_t, uint16_t>(
                    metric, index_path_prefix, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t, int8_t, uint16_t>(
                    metric, index_path_prefix, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t, uint8_t, uint16_t>(
                    metric, index_path_prefix, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else
            {
                std::cerr << "Unsupported data type. Use float or int8 or uint8" << std::endl;
                return -1;
            }
        }
        else {
            if (data_type == std::string("float"))
                if (comp_data_type == std::string("float"))
                    return search_disk_index<float, float>(metric, index_path_prefix,
                                                           result_path_prefix, query_file, gt_file,
                                                           num_threads, K, W, num_nodes_to_cache,
                                                           search_io_limit, Lvec,
                                                           fail_if_recall_below, query_filters,
                                                           use_reorder_data, print_io_time, extra_opts);
                else if (comp_data_type == std::string("uint8"))
                    return search_disk_index<float, uint8_t>(metric, index_path_prefix,
                                                             result_path_prefix, query_file, gt_file,
                                                             num_threads, K, W, num_nodes_to_cache,
                                                             search_io_limit, Lvec,
                                                             fail_if_recall_below, query_filters,
                                                             use_reorder_data, print_io_time, extra_opts);
                else {
                    std::cerr << "Unsupported comp data type. Use float or uint8" << std::endl;
                    return -1;
                }

            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t>(
                    metric, index_path_prefix, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);

            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t>(metric, index_path_prefix, result_path_prefix, query_file, gt_file,
                                                 num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                 fail_if_recall_below, query_filters, use_reorder_data,
                                                 print_io_time, extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t>(metric, index_path_prefix, result_path_prefix, query_file, gt_file,
                                                  num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                  fail_if_recall_below, query_filters, use_reorder_data,
                                                  print_io_time, extra_opts);
            else {
                std::cerr << "Unsupported data type. Use float or int8 or uint8" << std::endl;
                return -1;
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cout << std::string(e.what()) << std::endl;
        diskann::cerr << "Index search failed." << std::endl;
        return -1;
    }
}
