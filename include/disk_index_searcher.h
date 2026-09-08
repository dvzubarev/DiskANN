// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Reusable disk-index search driver.
///
/// `DiskIndexSearcher` encapsulates everything that the
/// `search_disk_index` application used to do inline: loading the query set,
/// ground truth, (optionally) compressed queries, the `PQFlashIndex`, node
/// caching and starter vectors. A single `search()` call performs one pass
/// over the full query set at a given list size `L` (and short-list `SL`)
/// and returns a `search_result_t` with recall / QPS / latency statistics.
///
/// The two outer loops — over `runs_cnt` and over the `Lvec` sweep — stay in
/// the application / test code so callers retain full control of the
/// experiment structure (aggregation strategy, result saving, etc.).
///
/// All template method bodies live in `src/disk_index_searcher.cpp` and are
/// explicitly instantiated there. This header contains declarations only.

#pragma once

#include "common_includes.h"
#include "utils.h"
#include "disk_utils.h"
#include "memory_mapper.h"
#include "pq_flash_index.h"
#include "index_artifacts.h"

#include <memory>
#include <list>
#include <string>
#include <vector>

namespace diskann
{
class cluster_assignment_view;
}

#ifndef _WINDOWS
#include "linux_aligned_file_reader.h"
#else
#ifdef USE_BING_INFRA
#include "bing_aligned_file_reader.h"
#else
#include "windows_aligned_file_reader.h"
#endif
#endif

// ===========================================================================
// Extra options for disk-index search (moved from apps/search_disk_index.cpp)
// ===========================================================================

struct search_disk_extra_opts
{
    uint32_t runs_cnt = 1;
    std::string runs_aggregate_strategy = "avg";
    // Maximum number of queries to benchmark; zero uses the entire query file.
    uint32_t query_num = 0;

    // Optional steady-state warm-up. A deterministic strided subset is
    // repeated until both the duration and query-count requirements are met.
    bool warmup = false;
    // Traverse the ZFS block-pointer tree for the disk-index file with
    // SEEK_DATA/SEEK_HOLE. This warms indirect blocks without reading L0 data.
    bool zfs_metadata_warmup = false;
    double warmup_seconds = 5.0;
    uint64_t warmup_min_queries = 300;
    double warmup_query_fraction = 0.001;

    uint32_t batch_size = 1;
    bool precompute_on_gpu = false;
    bool unpack_faiss_codes = false;
    // RaBitQ reranking query precision. Zero uses the FP32 query.
    uint32_t disk_vector_rabitq_query_bits = 0;

    bool enable_starters = true;
    uint32_t starters_topk = 3;
    uint32_t starters_degree = 0;

    uint32_t local_cache_max_size = 3000;
    bool calc_dist_from_block_points = false;
    // cpu, gpu_direct, gpu_batched, or gpu_auto. CPU is the default.
    std::string calc_dist_from_block_points_impl = "cpu";
    // Block-point filtering compares the query's nearest centers with each
    // base point's persisted center assignments. Both values must be nonzero
    // to enable the filter.
    uint32_t block_points_query_centers_topk = 0;
    uint32_t block_points_base_centers_topk = 0;
    // Skip a co-located block point when its disk-reranking distance exceeds
    // multiplier * the selected retset distance. Zero disables this filter.
    float block_points_distance_threshold_multiplier = 0.0f;
    // Quantile in the current L-sized retset used as the distance threshold;
    // 1.0 is the tail, 0.5 is the median.
    float block_points_distance_threshold_quantile = 1.0f;
    bool use_all_cached_orig_vecs = false;
    bool cache_block_points = false;


    std::string async_vector_candidate_policy = "expanded_only";
    uint32_t async_io_queue_depth = 128;
    bool async_monolithic_io = false;

    bool use_os_page_cache = false;
    double os_page_cache_loading_rate = 0.5;
    // Opt-in because mincore() must inspect every page of the disk-index file.
    // Also records system-wide ZFS demand-data ARC counters when the index is on ZFS.
    bool filesystem_cache_metrics = false;

    // Optional Linux block device (for example "nvme3n1" or
    // "/dev/nvme3n1") whose kernel counters are sampled around each run.
    std::string iostat_device;

    // Optional tidy CSV containing one aggregate metric per row and its
    // run-to-run variation. Empty disables structured statistics output.
    std::string stats_csv;

    // Optional wide CSV containing one correlated record per measured (run, L).
    // Intended as the machine-readable input to external ABBA aggregation.
    std::string run_stats_csv;
    // Opaque experiment/arm identifier copied into every run record.
    std::string run_tag;

    uint32_t faiss_gpu_pinned_mem_gb = 0;
    uint32_t faiss_gpu_temp_mem_gb = 0;

    std::vector<uint32_t> SLvec;

    // Storage configuration (same shape as disk_builder_extra_opts_t)
    std::vector<std::string> roots;
    std::string s3_endpoint;
    std::string s3_region = "us-east-1";
    std::string s3_access_key;
    std::string s3_secret_key;
    std::string local_cache_dir;
    std::string local_tmp_dir;
    long s3_connect_timeout_ms = 10000;
    long s3_request_timeout_ms = 60000;
    int  s3_max_retries = 3;
    bool s3_use_anon_creds = false;
};

// ===========================================================================
// Result + helpers (moved from apps/search_disk_index.cpp)
// ===========================================================================

struct pipeline_stats_t
{
    // Run-level batched-pipeline diagnostics. These are deliberately not
    // attributed to individual queries: precompute and search overlap.
    double precompute_wall_us = 0;
    double producer_blocked_us = 0;
    // Sum of time persistent search workers wait for a prepared query batch.
    double consumer_idle_us = 0;
    double precompute_thread_cpu_us = 0;
    uint64_t batches = 0;
    uint64_t queries = 0;
};

struct stage_stats_t
{
    // Accumulated worker wall time over the whole run. In a concurrent run
    // these values may exceed run wall time.
    double query_prepare_work_us = 0;
    double distance_compute_work_us = 0;
    double graph_io_wait_work_us = 0;
    // Not part of the stage partition: wall time outside wait_any() while an
    // asynchronous graph request was known to be in flight. The derived
    // observed-overlap percentage is capped by construction at 100%. Near 100%
    // means the worker had no observed slack; it may be over-saturated by an
    // unknown margin because completions are timestamped only when CQEs are reaped.
    double graph_io_observed_overlap_work_us = 0;
    double full_vector_distance_work_us = 0;
    // Remaining query work, including stages too small to instrument separately.
    double other_work_us = 0;
};

struct cpu_stats_t
{
    double process_cpu_seconds = 0;
    double cpu_us_per_query = 0;
    double average_cores = 0;
};

struct block_io_stats_t
{
    bool available = false;
    std::string device;
    uint64_t reads = 0;
    uint64_t sectors_read = 0;
    uint64_t read_ms = 0;
    uint64_t writes = 0;
    uint64_t sectors_written = 0;
    uint64_t write_ms = 0;
    uint64_t discards = 0;
    uint64_t sectors_discarded = 0;
    uint64_t discard_ms = 0;
    uint64_t io_ms = 0;
    uint64_t weighted_io_ms = 0;
    double sampling_seconds = 0;

    double reads_per_second = 0;
    double read_mib_per_second = 0;
    double read_await_ms = 0;
    double average_read_kib = 0;
    double average_queue_depth = 0;
    double utilization_percent = 0;
    double physical_read_kib_per_query = 0;
    double logical_read_kib_per_query = 0;
    double read_amplification = 0;

    // Composite NVMe temperature sampled immediately before and after the
    // timed search. Available through the controller's hwmon interface.
    bool temperature_available = false;
    double temperature_before_celsius = 0;
    double temperature_after_celsius = 0;
};

struct filesystem_cache_stats_t
{
    // Per-file Linux page-cache residency reported by mincore(). This reports
    // residency, not hit/miss counts.
    bool page_cache_available = false;
    double page_cache_resident_before_percent = 0;
    double page_cache_resident_after_percent = 0;

    // System-wide ZFS demand-data ARC counters. These are only sampled when
    // the index file is on ZFS and may include activity from other processes.
    bool zfs_arc_available = false;
    uint64_t zfs_arc_hits = 0;
    uint64_t zfs_arc_misses = 0;
    double zfs_arc_hit_percent = 0;
};

struct distribution_stats_t
{
    uint64_t count = 0;
    double mean = 0;
    double min = 0;
    double p50 = 0;
    double p95 = 0;
    double p99 = 0;
    double max = 0;
};

struct read_call_stats_t
{
    uint64_t calls = 0;
    distribution_stats_t requests_per_call;
    distribution_stats_t completion_us;

    // Fixed, merge-friendly histogram of request counts in reader->read().
    uint64_t requests_1 = 0;
    uint64_t requests_2 = 0;
    uint64_t requests_3_4 = 0;
    uint64_t requests_5_8 = 0;
    uint64_t requests_9_16 = 0;
    uint64_t requests_17_32 = 0;
    uint64_t requests_33_64 = 0;
    uint64_t requests_65_plus = 0;
};

struct per_query_stats_t
{
    distribution_stats_t total_latency_us;
    distribution_stats_t graph_io_wait_us;
    distribution_stats_t logical_reads;
    distribution_stats_t read_calls;
    // Pearson correlation over queries. Zero when either input has no variance.
    double logical_reads_graph_io_wait_correlation = 0;
};

struct async_scheduler_stats_t
{
    uint64_t graph_requests = 0;
    uint64_t vector_requests = 0;
    uint64_t vector_candidates = 0;
    uint64_t vector_blocks_coalesced = 0;
    double vector_final_wait_us_total = 0;
    double graph_service_us_total = 0;
    double vector_service_us_total = 0;
    // Number of graph completion rounds, and rounds that had to enter a
    // blocking kernel wait because the initial nonblocking CQE reap was empty.
    uint64_t graph_completion_rounds = 0;
    uint64_t graph_blocking_completion_rounds = 0;
    distribution_stats_t graph_service_us;
    distribution_stats_t vector_service_us;
};

struct metric_variation_t
{
    double mean = 0;
    double median = 0;
    double min = 0;
    double max = 0;
    double variance = 0; // sample variance across selected runs
    double stddev = 0;
    double cv_percent = 0;
};

struct run_variation_t
{
    metric_variation_t qps;
    metric_variation_t recall;
    metric_variation_t mean_latency;
    metric_variation_t mean_ios;
    metric_variation_t mean_read_calls;
    metric_variation_t mean_cpu_us;
    metric_variation_t mean_cache_hits;
    metric_variation_t query_prepare_work_us;
    metric_variation_t distance_compute_work_us;
    metric_variation_t distance_comparisons_per_query;
    metric_variation_t graph_io_wait_work_us;
    metric_variation_t graph_io_observed_overlap_work_us;
    metric_variation_t graph_io_observed_overlap_percent;
    metric_variation_t full_vector_distance_work_us;
    metric_variation_t other_work_us;
    metric_variation_t logical_read_kib_per_query;
    metric_variation_t process_cpu_seconds;
    metric_variation_t cpu_us_per_query;
    metric_variation_t average_cores;
    metric_variation_t physical_read_kib_per_query;
    metric_variation_t read_amplification;
    metric_variation_t reads_per_second;
    metric_variation_t read_mib_per_second;
    metric_variation_t read_await_ms;
    metric_variation_t average_read_kib;
    metric_variation_t average_queue_depth;
    metric_variation_t utilization_percent;
    metric_variation_t temperature_before_celsius;
    metric_variation_t temperature_after_celsius;
    metric_variation_t page_cache_resident_before_percent;
    metric_variation_t page_cache_resident_after_percent;
    metric_variation_t zfs_arc_hit_percent;
    metric_variation_t starters_diversification;
    metric_variation_t precompute_wall_us;
    metric_variation_t producer_blocked_us;
    metric_variation_t consumer_idle_us;
    metric_variation_t precompute_thread_cpu_us;
};

struct search_result_t
{
    // System-clock timestamps make records from separate ABBA invocations
    // chronologically sortable. Duration still uses a monotonic clock.
    uint64_t started_at_unix_ns = 0;
    uint64_t ended_at_unix_ns = 0;

    double recall = 0;
    double qps = 0;
    uint64_t query_count = 0;
    double elapsed_seconds = 0;
    uint64_t runs = 1;

    double mean_latency = 0;
    double mean_ios = 0; // mean logical read requests issued per query
    double mean_read_calls = 0; // reader->read() calls per query (legacy n_hops)
    double mean_cpu_us = 0; // legacy traversal wall-time accumulator per query
    double mean_cache_hits = 0;
    double logical_read_kib_per_query = 0;
    double starters_diversification = -1;
    uint32_t max_vector_inflight = 0;
    uint64_t graph_ios = 0;
    uint64_t vector_ios = 0;
    uint64_t graph_hops = 0;
    uint64_t distance_comparisons = 0;
    // Raw neighbor entries in block-point rows rejected before deduplication.
    uint64_t block_point_neighbor_entries_pruned = 0;
    stage_stats_t stages;
    cpu_stats_t cpu;
    block_io_stats_t block_io;
    filesystem_cache_stats_t filesystem_cache;
    pipeline_stats_t pipeline;
    read_call_stats_t read_calls;
    per_query_stats_t per_query;
    async_scheduler_stats_t async_scheduler;
    run_variation_t variation; // populated by aggregate_run_results()
};

/// Drop the OS page cache for the disk index file (and optionally preload a
/// fraction of pages). Called between search passes to get cold-cache
/// measurements. `disk_index_file` is the fully-resolved path to the
/// *_disk.index file (the caller resolves it via diskann::index_artifacts_t).
void prepare_index_page_cache(const std::string &disk_index_file, const search_disk_extra_opts &opts);

/// Aggregate per-run results for a single L value.
/// Strategies: "avg", "drop_minmax_avg_rest" (needs >= 3 runs), "min".
search_result_t aggregate_run_results(const std::string &aggr, std::list<search_result_t> &run_results);

// ===========================================================================
// Starter vectors container
// (kept in the header because DiskIndexSearcher stores it as a member)
// ===========================================================================

struct starters_t
{
    float *vecs = nullptr; // non-owning pointer to starter vectors
    size_t vecs_num = 0;
    size_t dim = 0;

    size_t k = 3; // select k starters
};

// ===========================================================================
// DiskIndexSearcher — init-once, search-many disk index driver
// ===========================================================================

template <typename T, typename CT = T, typename LabelT = uint32_t>
class DiskIndexSearcher
{
  public:
    /// Construct and fully initialise the search driver.
    ///
    /// Loads the query set, (optionally) compressed queries, ground truth,
    /// the `PQFlashIndex` (with BFS node caching) and starter vectors.
    /// `artifacts` routes each logical index artifact (codebook, compressed
    /// vectors, disk index, medoids, centroids, starters, starters_graph) to
    /// its own prefix; in single-prefix mode (no input prefixes) every file
    /// is read from `artifacts.output_prefix`, matching the legacy behaviour.
    /// `artifacts.base_path` (if non-empty) supplies the full-precision base
    /// file for reorder data. `artifacts.query_path` and `artifacts.gt_path`
    /// supply the query set and ground truth.
    /// After construction, call `search()` once per (run, L) combination.
    DiskIndexSearcher(diskann::Metric metric, const diskann::index_artifacts_t &artifacts,
                      uint32_t num_threads, uint32_t num_nodes_to_cache, const search_disk_extra_opts &extra_opts = {});

    ~DiskIndexSearcher();

    // Non-copyable, non-movable (PQFlashIndex holds a reference to reader_).
    DiskIndexSearcher(const DiskIndexSearcher &) = delete;
    DiskIndexSearcher &operator=(const DiskIndexSearcher &) = delete;

    /// Run one search pass over the full query set at list size `L`.
    ///
    /// @param recall_at           K (number of neighbours to return)
    /// @param L                   search list size
    /// @param SL                  short-list size (0 = none)
    /// @param beamwidth           beamwidth (0 = let caller optimise beforehand)
    /// @param use_reorder_data    use full-precision reorder data
    /// @param query_filters       label filters (empty = unfiltered)
    /// @param result_ids_64       [out] uint64 ids, size `recall_at * query_num`
    /// @param result_dists        [out] distances, size `recall_at * query_num`
    /// @return                    recall + QPS + latency statistics
    search_result_t search(uint32_t recall_at, uint32_t L, uint32_t SL, uint32_t beamwidth, bool use_reorder_data,
                           const std::vector<std::string> &query_filters,
                           std::vector<uint64_t> &result_ids_64, std::vector<float> &result_dists);

    /// Convenience overload without filters.
    search_result_t search(uint32_t recall_at, uint32_t L, uint32_t SL, uint32_t beamwidth,
                           bool use_reorder_data, std::vector<uint64_t> &result_ids_64,
                           std::vector<float> &result_dists);

    /// Exercise deterministic, evenly spaced queries without recording them.
    void warmup(uint32_t recall_at, uint32_t L, uint32_t SL, uint32_t beamwidth, bool use_reorder_data,
                const std::vector<std::string> &query_filters);

    /// Populate the kernel ZFS ARC with this index file's indirect blocks.
    void warmup_zfs_metadata();

    size_t query_num() const;
    size_t query_dim() const;
    size_t gt_dim() const;
    bool has_ground_truth() const;

    diskann::PQFlashIndex<T, CT, LabelT> &index();

  private:
    std::shared_ptr<AlignedFileReader> create_reader(bool use_os_page_cache);

    /// Create a starters_t that shares the (non-owning) raw pointer. Since
    /// starters_t::vecs is a plain pointer, BatchedSearch can move the
    /// struct without consuming the memory.
    starters_t starters_copy();

    search_disk_extra_opts opts_;
    uint32_t num_threads_;
    uint32_t num_nodes_to_cache_;
    diskann::index_artifacts_t artifacts_;

    // query
    T *query_ = nullptr;
    size_t query_num_ = 0, query_dim_ = 0, query_aligned_dim_ = 0;
    bool query_aligned_ = true;

    // compressed query
    CT *compressed_query_ = nullptr;
    size_t compressed_num_ = 0, compressed_query_dim_ = 0, aligned_compressed_query_dim_ = 0;

    // ground truth
    uint32_t *gt_ids_ = nullptr;
    float *gt_dists_ = nullptr;
    size_t gt_num_ = 0, gt_dim_ = 0;
    bool calc_recall_ = false;

    // index (reader_ must outlive flash_index_ — declared first)
    std::shared_ptr<AlignedFileReader> reader_;
    std::unique_ptr<diskann::PQFlashIndex<T, CT, LabelT>> flash_index_;

    // starters and optional point-to-starter-center assignments
    starters_t starters_;
    std::unique_ptr<float[]> starters_owned_; // owns the memory starters_.vecs points to
    std::unique_ptr<diskann::cluster_assignment_view> block_point_centers_;

    // scratch (reused across calls)
    std::vector<uint32_t> result_ids_u32_;
};
