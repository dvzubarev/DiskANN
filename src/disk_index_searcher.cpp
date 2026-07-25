// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Definitions for DiskIndexSearcher and its helpers (BatchedSearch,
/// type_to_ext, prepare_index_page_cache, aggregate_run_results).
///
/// All template method bodies are defined here and explicitly instantiated
/// at the bottom of the file. The header contains declarations only, so TUs
/// that include it do not recompile the implementation.

#include "disk_index_searcher.h"

#include "math_utils.h"
#include "memory_mapper.h"
#include "mem_utils.h"
#include "partition.h"
#include "timer.h"
#include "percentile_stats.h"

#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/gpu/GpuDistance.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/utils/distances.h>

#include <mkl.h>

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <queue>
#include <thread>

// ===========================================================================
// Non-template helpers
// ===========================================================================

void prepare_index_page_cache(const std::string &index_path_prefix, const search_disk_extra_opts &opts)
{
    auto disk_index_file = index_path_prefix + "_disk.index";
    diskann::drop_page_cache(disk_index_file);
    if (opts.use_os_page_cache)
    {
        diskann::load_pages(disk_index_file, opts.os_page_cache_loading_rate);
        auto cached_ratio = diskann::cached_pages_percentage(disk_index_file);
        diskann::cerr << "after load cache: index file cached_pages_ratio=" << cached_ratio << std::endl;
    }
}

search_result_t aggregate_run_results(const std::string &aggr, std::list<search_result_t> &run_results)
{
    if (aggr == "drop_minmax_avg_rest" and run_results.size() < 3)
    {
        throw std::runtime_error("For drop_minmax_avg_rest strategy at least 3 runs should be available!");
    }

    if (aggr == "drop_minmax_avg_rest")
    {
        auto [min_it, max_it] = std::minmax_element(std::begin(run_results), std::end(run_results),
                                                    [](const search_result_t &r1, const search_result_t &r2)
                                                    { return r1.qps < r2.qps; });

        run_results.erase(min_it);
        run_results.erase(max_it);
    }
    if (aggr == "drop_minmax_avg_rest" or aggr == "avg")
    {
        search_result_t avg_result;
        auto cnt = run_results.size();
        for (const auto &res : run_results)
        {
            avg_result.qps += res.qps / cnt;
            avg_result.recall += res.recall / cnt;
            avg_result.mean_latency += res.mean_latency / cnt;
            avg_result.mean_ios += res.mean_ios / cnt;
            avg_result.mean_cpu_us += res.mean_cpu_us / cnt;
            avg_result.mean_precompute_wait_us += res.mean_precompute_wait_us / cnt;
            avg_result.mean_search_wait_us += res.mean_search_wait_us / cnt;
            avg_result.mean_precompute_cpu_us += res.mean_precompute_cpu_us / cnt;
            avg_result.mean_io_us += res.mean_io_us / cnt;
            avg_result.mean_cache_hits += res.mean_cache_hits / cnt;
        }
        return avg_result;
    }
    else if (aggr == "min")
    {
        auto min_it = std::min_element(std::begin(run_results), std::end(run_results),
                                      [](const search_result_t &r1, const search_result_t &r2)
                                      { return r1.qps < r2.qps; });

        return *min_it;
    }

    throw std::runtime_error("Unknown aggregation strategy: " + aggr);
}

// ===========================================================================
// type_to_ext (implicit instantiation via DiskIndexSearcher methods)
// ===========================================================================

template <typename T>
static std::string type_to_ext()
{
    if constexpr (std::is_same_v<T, std::uint8_t>)
    {
        return ".u8bin";
    }
    else if constexpr (std::is_same_v<T, diskann::float16_t>)
    {
        return ".f16bin";
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return ".fbin";
    }
    else
    {
        throw std::invalid_argument("unknown type");
    }
}

// ===========================================================================
// BatchedSearch — GPU-accelerated batched query pre-computation + search
// (internal to DiskIndexSearcher, not exported in the header)
// ===========================================================================

template <typename T, typename CT = T, typename LabelT = uint32_t>
class BatchedSearch
{
    using starter_idxs_t = std::vector<int64_t>;

  public:
    BatchedSearch(faiss::IndexFlatCodes *storage, starters_t &&starters, const search_disk_extra_opts &opts,
                  const T *query, size_t query_num, size_t dim, diskann::QueryStats *stats)
        : opts_(opts), batch_size_(opts.batch_size), query_(query), query_num_(query_num), query_dim_(dim),
          stats_(stats), max_lut_slots_(10), lut_slots_(max_lut_slots_), starter_idxs_slots_(max_lut_slots_),
          starter_dists_slots_(max_lut_slots_), cbs_on_dev_ptr_(nullptr)
    {
        if constexpr (std::is_same_v<float, T>)
        {
            query_float_ = query;
        }
        else
        {
            query_float_guard_ = std::make_unique<float[]>(query_num * dim);
#pragma omp parallel for
            for (size_t i = 0; i < query_num * dim; i++)
            {
                query_float_guard_[i] = static_cast<float>(query[i]);
            }
            query_float_ = query_float_guard_.get();
        }
        for (auto i = 0; i < max_lut_slots_; ++i)
            free_precomp_slots_.push(i);

        if (!storage)
        {
            throw diskann::ANNException("Batched search only supported on faiss indices", -1);
        }

        // init lookup tables
        if (faiss::IndexAdditiveQuantizer *iaq = dynamic_cast<faiss::IndexAdditiveQuantizer *>(storage))
        {
            check_rq_input(iaq);
            precompute_lut_ = true;
            NCb_ = iaq->aq->total_codebook_size;
            for (auto &lut : lut_slots_)
                lut.resize(batch_size_ * NCb_);

            if (!opts.precompute_on_gpu)
                precompute_func_ = [this, iaq](size_t i0, size_t i1, float *lut)
                {
                    iaq->aq->compute_LUT(i1 - i0, query_float_ + (i0 * query_dim_), lut);
                };
            else
            {
                device_ = init_gpu(opts.faiss_gpu_pinned_mem_gb, opts.faiss_gpu_temp_mem_gb);
                size_t szb = 4 * NCb_ * query_dim_;
                alloc_on_gpu(&cbs_on_dev_ptr_, iaq->aq->codebooks.data(), szb);

                precompute_func_ = [this](size_t i0, size_t i1, float *lut)
                {
                    faiss::gpu::GpuDistanceParams args;
                    args.metric = faiss::MetricType::METRIC_INNER_PRODUCT;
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

        // Init starters
        if (starters.vecs_num > 0)
        {
            for (auto &st : starter_idxs_slots_)
                st.resize(batch_size_ * starters.k);
            for (auto &st : starter_dists_slots_)
                st.resize(batch_size_ * starters.k);

            if (starters.dim != query_dim_)
            {
                throw diskann::ANNException("Starters dim and query dim does not match", -1);
            }
            compute_starters_ = true;
            starters_num_ = starters.vecs_num;
            starters_topk_ = starters.k;
            if (opts.precompute_on_gpu)
            {
                if (device_ == -1)
                {
                    device_ = init_gpu(opts.faiss_gpu_pinned_mem_gb, opts.faiss_gpu_temp_mem_gb);
                }
                size_t szb = 4 * starters.vecs_num * starters.dim;
                alloc_on_gpu(&starters_on_dev_ptr_, starters.vecs, szb);
            }
            else
            {
                // CPU path: keep a host copy of the starter vectors for
                // faiss::knn_L2sqr in compute_starters_for_range().
                size_t szb = sizeof(float) * starters.vecs_num * starters.dim;
                starters_on_cpu_ptr_ = std::make_unique<float[]>(szb / sizeof(float));
                std::memcpy(starters_on_cpu_ptr_.get(), starters.vecs, szb);
            }
        }
    }

    ~BatchedSearch()
    {
        if (cbs_on_dev_ptr_)
            cudaFree(cbs_on_dev_ptr_);
        if (starters_on_dev_ptr_)
        {
            cudaFree(starters_on_dev_ptr_);
        }
    }

    void check_rq_input(faiss::IndexAdditiveQuantizer *iaq)
    {
        if (not opts_.unpack_faiss_codes)
        {
            if (iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_qint8 and
                iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_float)
                throw diskann::ANNException("Unsupported search type: " + std::to_string((int)iaq->aq->search_type),
                                            -1);
        }
        else if (iaq->aq->search_type != faiss::AdditiveQuantizer::Search_type_t::ST_norm_qint8)
            throw diskann::ANNException("Unsupported search type (unpack_faiss_codes=true): " +
                                            std::to_string((int)iaq->aq->search_type),
                                        -1);
    }

    int init_gpu(uint32_t faiss_gpu_pinned_mem_gb, uint32_t faiss_gpu_temp_mem_gb)
    {
        int numDev = -1;
        cudaError_t err = cudaGetDeviceCount(&numDev);
        if (err != cudaSuccess)
            throw diskann::ANNException("precompute_on_gpu flag is set, but GPU returns err code " +
                                            std::to_string(err),
                                        -1);

        gpu_res_.setTempMemory(faiss_gpu_temp_mem_gb * 1024 * 1024 * 1024);
        gpu_res_.setPinnedMemory(faiss_gpu_pinned_mem_gb * 1024 * 1024 * 1024);

        int device = faiss::gpu::getCurrentDevice();
        gpu_res_.getResources()->initializeForDevice(device);
        return device;
    }

    void compute_lut_for_range(size_t i0, size_t i1, int precomp_slot)
    {
        auto &precomp_buf = lut_slots_[precomp_slot];

        diskann::Timer cpu_timer;
        precompute_func_(i0, i1, precomp_buf.data());
        if (stats_)
        {
            (stats_ + i0)->batch_precompute_us += (float)cpu_timer.elapsed();
            (stats_ + i0)->total_us += (float)cpu_timer.elapsed();
        }
    }

    void compute_starters_for_range(size_t i0, size_t i1, int precomp_slot)
    {
        diskann::Timer cpu_timer;
        if (starters_on_dev_ptr_)
        {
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

            faiss::gpu::bfKnn(&gpu_res_, args);
        }
        else
        {
            // CPU path: brute-force L2 k-NN of the query batch against the
            // starter vectors with faiss::knn_L2sqr.
            faiss::knn_L2sqr(query_float_ + i0 * query_dim_, starters_on_cpu_ptr_.get(), query_dim_,
                            /*nq=*/i1 - i0, /*nb=*/starters_num_, starters_topk_,
                            starter_dists_slots_[precomp_slot].data(),
                            starter_idxs_slots_[precomp_slot].data());
        }

        if (stats_)
        {
            (stats_ + i0)->batch_precompute_us += (float)cpu_timer.elapsed();
            (stats_ + i0)->total_us += (float)cpu_timer.elapsed();
        }
    }

    int acquire_slot(diskann::QueryStats *stats)
    {
        diskann::Timer wait_timer;

        std::unique_lock lk(free_slots_access_);
        free_precom_slots_cond_.wait(lk, [this] { return !free_precomp_slots_.empty(); });
        int precomp_slot = free_precomp_slots_.front();
        free_precomp_slots_.pop();
        if (stats)
        {
            stats_->precompute_wait_us += (float)wait_timer.elapsed();
            stats_->total_us += (float)wait_timer.elapsed();
        }
        return precomp_slot;
    }

    void precomp_thread_func()
    {
        for (size_t i0 = 0; i0 < query_num_; i0 += batch_size_)
        {
            size_t i1 = std::min(i0 + batch_size_, query_num_);

            int precomp_slot = -1;

            if (precompute_lut_)
            {
                precomp_slot = acquire_slot(stats_ ? (stats_ + i0) : nullptr);
                compute_lut_for_range(i0, i1, precomp_slot);
            }

            starter_idxs_t starter_idxs;
            if (compute_starters_)
            {
                if (precomp_slot == -1)
                {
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

    void search(diskann::PQFlashIndex<T, CT, LabelT> *flash_index, uint32_t L, uint32_t SL, const uint32_t recall_at,
                uint32_t optimized_beamwidth, std::vector<float> &query_result_dists,
                std::vector<uint64_t> &query_result_ids_64, const bool use_reorder_data)
    {
        std::thread precomp_thread(&BatchedSearch::precomp_thread_func, this);

        size_t i0, i1, precomp_slot;
        while (true)
        {
            {
                diskann::Timer wait_timer;

                std::unique_lock lk(search_queue_access_);
                search_queue_cond_.wait(lk, [this] { return !search_queue_.empty(); });
                std::tie(i0, i1, precomp_slot) = search_queue_.front();
                search_queue_.pop();

                if (stats_)
                {
                    (stats_ + i0)->search_wait_us += (float)wait_timer.elapsed();
                    (stats_ + i0)->total_us += (float)wait_timer.elapsed();
                }
            }
            if (i0 == 0 && i1 == 0)
                break;

#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = i0; i < i1; i++)
            {
                diskann::search_extra_args args;
                if (precompute_lut_)
                    args.LUT = std::span(lut_slots_[precomp_slot].data() + (i - i0) * NCb_, NCb_);
                if (compute_starters_)
                {
                    args.centr_idxs =
                        std::span(starter_idxs_slots_[precomp_slot].data() + (i - i0) * starters_topk_, starters_topk_);
                    args.centr_dists =
                        std::span(starter_dists_slots_[precomp_slot].data() + (i - i0) * starters_topk_, starters_topk_);
                    args.starters_max_degree = opts_.starters_degree;
                }
                args.local_cache_max_size = opts_.local_cache_max_size;
                args.calc_dist_from_block_points = opts_.calc_dist_from_block_points;
                args.use_all_cached_orig_vecs = opts_.use_all_cached_orig_vecs;
                args.SL = SL;

                flash_index->faiss_cached_beam_search(query_ + (i * query_dim_), recall_at, L,
                                                      query_result_ids_64.data() + (i * recall_at),
                                                      query_result_dists.data() + (i * recall_at), optimized_beamwidth,
                                                      stats_ + i, args);
            }

            std::lock_guard lg(free_slots_access_);
            free_precomp_slots_.push(precomp_slot);
            free_precom_slots_cond_.notify_one();
        }

        precomp_thread.join();
    }

    search_disk_extra_opts opts_;
    uint32_t batch_size_;

    const T *query_;
    const float *query_float_;
    std::unique_ptr<float[]> query_float_guard_;
    size_t query_num_;
    size_t query_dim_;
    diskann::QueryStats *stats_;

    faiss::gpu::StandardGpuResources gpu_res_;

    bool precompute_lut_ = false;
    std::function<void(size_t, size_t, float *)> precompute_func_;
    uint32_t NCb_;
    void *cbs_on_dev_ptr_ = nullptr;

    bool compute_starters_ = false;
    void *starters_on_dev_ptr_ = nullptr;
    std::unique_ptr<float[]> starters_on_cpu_ptr_;
    uint32_t starters_num_;
    uint32_t starters_topk_;

    int device_ = -1;

    int max_lut_slots_;
    std::vector<std::vector<float>> lut_slots_;
    std::vector<starter_idxs_t> starter_idxs_slots_;
    std::vector<std::vector<float>> starter_dists_slots_;

    std::queue<std::tuple<size_t, size_t, int>> search_queue_;
    std::mutex search_queue_access_;
    std::condition_variable search_queue_cond_;

    std::queue<size_t> free_precomp_slots_;
    std::mutex free_slots_access_;
    std::condition_variable free_precom_slots_cond_;

  private:
    static void alloc_on_gpu(void **on_dev_ptr, float *data, size_t sz)
    {
        cudaError_t err = cudaMalloc(on_dev_ptr, sz);
        if (err != cudaSuccess)
            throw diskann::ANNException("Failed to cuda malloc: code " + std::to_string(err), -1);
        err = cudaMemcpy(*on_dev_ptr, data, sz, cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
            throw diskann::ANNException("Failed to copy to device mem: code " + std::to_string(err), -1);
    }
};

// ===========================================================================
// DiskIndexSearcher method definitions
// ===========================================================================

template <typename T, typename CT, typename LabelT>
DiskIndexSearcher<T, CT, LabelT>::DiskIndexSearcher(diskann::Metric metric, const std::string &index_path_prefix,
                                                    const std::string &query_file_prefix, const std::string &gt_file,
                                                    uint32_t num_threads, uint32_t num_nodes_to_cache,
                                                    const search_disk_extra_opts &extra_opts)
    : opts_(extra_opts), num_threads_(num_threads), num_nodes_to_cache_(num_nodes_to_cache),
      index_path_prefix_(index_path_prefix)
{
    // --- load query bin -------------------------------------------------
    if (opts_.batch_size > 1)
    {
        diskann::load_bin<T>(query_file_prefix + type_to_ext<T>(), query_, query_num_, query_dim_);
        query_aligned_dim_ = query_dim_;
        query_aligned_ = false;
    }
    else
    {
        diskann::load_aligned_bin<T>(query_file_prefix + type_to_ext<T>(), query_, query_num_, query_dim_,
                                     query_aligned_dim_);
        query_aligned_ = true;
    }

    // --- load compressed query vectors if they exist --------------------
    auto compressed_query_file = query_file_prefix + "_compressed" + type_to_ext<CT>();
    if (file_exists(compressed_query_file))
    {
        diskann::load_aligned_bin<CT>(compressed_query_file, compressed_query_, compressed_num_,
                                       compressed_query_dim_, aligned_compressed_query_dim_);
        if (compressed_num_ != query_num_)
        {
            throw diskann::ANNException("Compressed points num != original vectors num", -1);
        }
    }

    // --- load ground truth ----------------------------------------------
    if (gt_file != std::string("null") && gt_file != std::string("NULL") && file_exists(gt_file))
    {
        diskann::load_truthset(gt_file, gt_ids_, gt_dists_, gt_num_, gt_dim_);
        if (gt_num_ != query_num_)
        {
            diskann::cout << "Error. Mismatch in number of queries and ground truth data" << std::endl;
        }
        calc_recall_ = true;
    }

    // --- create reader + load flash index -------------------------------
    reader_ = create_reader(opts_.use_os_page_cache);
    flash_index_ = std::make_unique<diskann::PQFlashIndex<T, CT, LabelT>>(reader_, metric);

    int res = flash_index_->load(num_threads_, index_path_prefix.c_str(), opts_.base_path);
    if (res != 0)
    {
        throw diskann::ANNException("Failed to load flash index: " + index_path_prefix, res);
    }

    // --- node caching ---------------------------------------------------
    diskann::cout << "Caching " << num_nodes_to_cache_ << " nodes around medoid(s)" << std::endl;
    std::vector<uint32_t> node_list;
    flash_index_->cache_bfs_levels(num_nodes_to_cache_, node_list);
    flash_index_->load_cache_list(node_list);

    // --- load starters --------------------------------------------------
    if (opts_.enable_starters)
    {
        starters_.k = opts_.starters_topk;
        // get_starter_vecs returns an owning unique_ptr; we hold it for
        // the lifetime of the searcher and expose a non-owning raw pointer
        // via starters_ (which BatchedSearch copies to GPU each call).
        starters_owned_ = flash_index_->get_starter_vecs(starters_.vecs_num, starters_.dim);
        starters_.vecs = starters_owned_.get();
    }
}

template <typename T, typename CT, typename LabelT>
DiskIndexSearcher<T, CT, LabelT>::~DiskIndexSearcher()
{
    if (query_)
    {
        if (query_aligned_)
            diskann::aligned_free(query_);
        else
            delete[] query_;
    }
    diskann::aligned_free(compressed_query_);
    delete[] gt_ids_;
    delete[] gt_dists_;
}

template <typename T, typename CT, typename LabelT>
search_result_t DiskIndexSearcher<T, CT, LabelT>::search(uint32_t recall_at, uint32_t L, uint32_t SL,
                                                          uint32_t beamwidth, bool use_reorder_data,
                                                          const std::vector<std::string> &query_filters,
                                                          std::vector<uint64_t> &result_ids_64,
                                                          std::vector<float> &result_dists)
{
    result_ids_64.assign((size_t)recall_at * query_num_, 0);
    result_dists.assign((size_t)recall_at * query_num_, 0.0f);

    auto stats = std::make_unique<diskann::QueryStats[]>(query_num_);

    bool filtered_search = !query_filters.empty();
    if (filtered_search && query_filters.size() != 1 && query_filters.size() != query_num_)
    {
        throw std::runtime_error("Mismatch in number of queries and size of query filters file");
    }

    omp_set_num_threads((int)num_threads_);
    // delete MKL buffers from previous runs
    mkl_free_buffers();

    auto s = std::chrono::high_resolution_clock::now();

    if (opts_.batch_size > 1)
    {
        faiss::IndexFlatCodes *storage = flash_index_->get_faiss_storage();
        BatchedSearch<T, CT, LabelT> bs(storage, std::move(starters_copy()), opts_, query_, query_num_,
                                        query_aligned_dim_, stats.get());

        if (opts_.unpack_faiss_codes)
        {
            flash_index_->unpack_faiss_codes();
        }

        // Do not add preparation time to the total time
        s = std::chrono::high_resolution_clock::now();

        bs.search(flash_index_.get(), L, SL, recall_at, beamwidth, result_dists, result_ids_64, use_reorder_data);
    }
    else
    {
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)query_num_; i++)
        {
            if (!filtered_search)
            {
                if (!compressed_query_)
                {
                    flash_index_->cached_beam_search(query_ + (i * query_aligned_dim_), recall_at, L,
                                                     result_ids_64.data() + (i * recall_at),
                                                     result_dists.data() + (i * recall_at), beamwidth,
                                                     use_reorder_data, stats.get() + i);
                }
                else
                {
                    flash_index_->cached_beam_search(query_ + (i * query_aligned_dim_),
                                                     compressed_query_ + (i * aligned_compressed_query_dim_),
                                                     recall_at, L, result_ids_64.data() + (i * recall_at),
                                                     result_dists.data() + (i * recall_at), beamwidth, stats.get() + i);
                }
            }
            else
            {
                LabelT label_for_search;
                if (query_filters.size() == 1)
                {
                    label_for_search = flash_index_->get_converted_label(query_filters[0]);
                }
                else
                {
                    label_for_search = flash_index_->get_converted_label(query_filters[i]);
                }
                flash_index_->cached_beam_search(query_ + (i * query_aligned_dim_), recall_at, L,
                                                 result_ids_64.data() + (i * recall_at),
                                                 result_dists.data() + (i * recall_at), beamwidth, true,
                                                 label_for_search, use_reorder_data, stats.get() + i);
            }
        }
    }

    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = e - s;

    search_result_t result;
    result.qps = (1.0 * query_num_) / (1.0 * diff.count());

    // convert uint64 ids → uint32 for recall calculation
    result_ids_u32_.assign((size_t)recall_at * query_num_, 0);
    diskann::convert_types<uint64_t, uint32_t>(result_ids_64.data(), result_ids_u32_.data(), query_num_, recall_at);

    result.mean_latency = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.total_us; });

    result.mean_ios = diskann::get_mean_stats<uint32_t>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.n_ios; });

    result.mean_cpu_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.cpu_us; });

    result.mean_precompute_wait_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.precompute_wait_us; });

    result.mean_search_wait_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.search_wait_us; });

    result.mean_precompute_cpu_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.batch_precompute_us; });

    result.mean_io_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.io_us; });

    result.mean_cache_hits = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.n_cache_hits; });

    if (calc_recall_)
    {
        result.recall = diskann::calculate_recall((uint32_t)query_num_, gt_ids_, gt_dists_, (uint32_t)gt_dim_,
                                                  result_ids_u32_.data(), recall_at, recall_at);
    }

    result.starters_diversification = diskann::get_starters_diversification(stats.get(), query_num_);

    return result;
}

template <typename T, typename CT, typename LabelT>
search_result_t DiskIndexSearcher<T, CT, LabelT>::search(uint32_t recall_at, uint32_t L, uint32_t SL,
                                                          uint32_t beamwidth, bool use_reorder_data,
                                                          std::vector<uint64_t> &result_ids_64,
                                                          std::vector<float> &result_dists)
{
    return search(recall_at, L, SL, beamwidth, use_reorder_data, {}, result_ids_64, result_dists);
}

template <typename T, typename CT, typename LabelT>
size_t DiskIndexSearcher<T, CT, LabelT>::query_num() const
{
    return query_num_;
}

template <typename T, typename CT, typename LabelT>
size_t DiskIndexSearcher<T, CT, LabelT>::query_dim() const
{
    return query_dim_;
}

template <typename T, typename CT, typename LabelT>
size_t DiskIndexSearcher<T, CT, LabelT>::gt_dim() const
{
    return gt_dim_;
}

template <typename T, typename CT, typename LabelT>
bool DiskIndexSearcher<T, CT, LabelT>::has_ground_truth() const
{
    return calc_recall_;
}

template <typename T, typename CT, typename LabelT>
diskann::PQFlashIndex<T, CT, LabelT> &DiskIndexSearcher<T, CT, LabelT>::index()
{
    return *flash_index_;
}

template <typename T, typename CT, typename LabelT>
std::shared_ptr<AlignedFileReader> DiskIndexSearcher<T, CT, LabelT>::create_reader(bool use_os_page_cache)
{
#ifdef _WINDOWS
#ifdef USE_BING_INFRA
    return std::make_shared<diskann::BingAlignedFileReader>();
#else
    return std::make_shared<WindowsAlignedFileReader>();
#endif
#else
    return std::make_shared<LinuxAlignedFileReader>(use_os_page_cache);
#endif
}

template <typename T, typename CT, typename LabelT>
starters_t DiskIndexSearcher<T, CT, LabelT>::starters_copy()
{
    starters_t s;
    s.k = starters_.k;
    s.vecs_num = starters_.vecs_num;
    s.dim = starters_.dim;
    s.vecs = starters_.vecs;
    return s;
}

// ===========================================================================
// Explicit template instantiations
// (matches the type combos dispatched by apps/search_disk_index.cpp)
// ===========================================================================

template class DiskIndexSearcher<float, float, uint32_t>;
template class DiskIndexSearcher<float, uint8_t, uint32_t>;
template class DiskIndexSearcher<int8_t, int8_t, uint32_t>;
template class DiskIndexSearcher<uint8_t, uint8_t, uint32_t>;
template class DiskIndexSearcher<diskann::float16_t, diskann::float16_t, uint32_t>;

template class DiskIndexSearcher<float, float, uint16_t>;
template class DiskIndexSearcher<int8_t, int8_t, uint16_t>;
template class DiskIndexSearcher<uint8_t, uint8_t, uint16_t>;
template class DiskIndexSearcher<diskann::float16_t, diskann::float16_t, uint16_t>;
