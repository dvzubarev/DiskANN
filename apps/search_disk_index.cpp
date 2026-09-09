// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "common_includes.h"
#include <boost/program_options.hpp>
#include <fstream>
#include <sstream>

#include "disk_index_searcher.h"
#include "program_options_utils.hpp"

namespace po = boost::program_options;

// ===========================================================================
// search_disk_index — thin wrapper around DiskIndexSearcher.
//
// The two outer loops (over runs_cnt and Lvec) plus aggregation, printing and
// result saving live here. All the heavy lifting (query / GT / index loading,
// node caching, starter vectors, batched search) is handled by
// DiskIndexSearcher (see include/disk_index_searcher.h).
// ===========================================================================

template <typename T, typename CT = T, typename LabelT = uint32_t>
int search_disk_index(diskann::Metric &metric, const diskann::index_artifacts_t &artifacts,
                      const std::string &result_output_prefix, const uint32_t num_threads, const uint32_t recall_at,
                      const uint32_t beamwidth, const uint32_t num_nodes_to_cache,
                      const uint32_t search_io_limit, const std::vector<uint32_t> &Lvec,
                      const float fail_if_recall_below, const std::vector<std::string> &query_filters,
                      const bool use_reorder_data = false,
                      const search_disk_extra_opts &extra_opts = search_disk_extra_opts())
{
    (void)search_io_limit; // unused — kept for API compatibility

    diskann::cout << "Search parameters: #threads: " << num_threads << ", ";
    if (beamwidth <= 0)
        diskann::cout << "beamwidth to be optimized for each L value" << std::endl;
    else
        diskann::cout << " beamwidth: " << beamwidth << std::endl;

    // --- construct the searcher (loads query, GT, index, starters) --------
    DiskIndexSearcher<T, CT, LabelT> searcher(metric, artifacts, num_threads,
                                               num_nodes_to_cache, extra_opts);

    size_t query_num = searcher.query_num();

    // result storage (per L test_id) — last run's results are saved
    std::vector<std::vector<uint32_t>> query_result_ids(Lvec.size());
    std::vector<std::vector<float>> query_result_dists(Lvec.size());

    uint32_t optimized_beamwidth = beamwidth > 0 ? beamwidth : 2;
    double best_recall = 0.0;
    double starters_diversification = -1;

    std::vector<std::vector<search_result_t>> all_results;
    bool warmup_complete = !extra_opts.warmup;
    bool zfs_metadata_warmup_complete = !extra_opts.zfs_metadata_warmup;
    for (int run_num = 0; run_num < extra_opts.runs_cnt; ++run_num)
    {
        std::vector<search_result_t> run_results(Lvec.size());
        for (uint32_t test_id = 0; test_id < Lvec.size(); test_id++)
        {
            // In steady-state mode, prepare the cache only before warm-up.
            // Re-evicting between measured repetitions would undo the warmed state.
            if (!extra_opts.warmup || !warmup_complete)
                prepare_index_page_cache(artifacts.resolve(diskann::Artifact::create_disc_layout) + "_disk.index",
                                         extra_opts);

            if (!zfs_metadata_warmup_complete)
            {
                searcher.warmup_zfs_metadata();
                zfs_metadata_warmup_complete = true;
            }

            uint32_t L = Lvec[test_id];
            uint32_t SL = 0;
            if (not extra_opts.SLvec.empty())
                SL = extra_opts.SLvec[test_id];

            if (L + SL < recall_at)
            {
                diskann::cout << "Ignoring search with L:" << L + SL << " since it's smaller than K:" << recall_at
                              << std::endl;
                continue;
            }

            if (!warmup_complete)
            {
                searcher.warmup(recall_at, L, SL, optimized_beamwidth, use_reorder_data, query_filters);
                warmup_complete = true;
            }

            query_result_ids[test_id].resize(recall_at * query_num);
            query_result_dists[test_id].resize(recall_at * query_num);

            std::vector<uint64_t> result_ids_64(recall_at * query_num);
            search_result_t result =
                searcher.search(recall_at, L, SL, optimized_beamwidth, use_reorder_data, query_filters, result_ids_64,
                                query_result_dists[test_id]);

            diskann::convert_types<uint64_t, uint32_t>(result_ids_64.data(), query_result_ids[test_id].data(),
                                                       query_num, recall_at);

            best_recall = std::max(result.recall, best_recall);
            if (starters_diversification == -1)
                starters_diversification = result.starters_diversification;
            run_results[test_id] = result;
        }
        all_results.push_back(run_results);
    }

    // Wide, one-row-per-(run,L) records preserve cross-metric correlation and
    // are the primary machine-readable input for external ABBA analysis.
    if (!extra_opts.run_stats_csv.empty())
    {
        std::ofstream csv(extra_opts.run_stats_csv);
        if (!csv)
            throw std::runtime_error("Unable to open per-run statistics CSV: " + extra_opts.run_stats_csv);

        auto escape_csv = [](const std::string &value)
        {
            if (value.find_first_of(",\"\r\n") == std::string::npos)
                return value;
            std::string escaped = "\"";
            for (char c : value)
            {
                if (c == '"')
                    escaped += "\"\"";
                else
                    escaped += c;
            }
            return escaped + "\"";
        };
        bool wrote_header = false;
        for (size_t run_index = 0; run_index < all_results.size(); ++run_index)
        {
            for (size_t level = 0; level < Lvec.size(); ++level)
            {
                const auto &r = all_results[run_index][level];
                if (r.query_count == 0)
                    continue;

                std::vector<std::pair<std::string, std::string>> fields;
                auto add_text = [&fields](const char *name, const std::string &value)
                { fields.emplace_back(name, value); };
                auto add = [&fields](const char *name, const auto &value)
                {
                    std::ostringstream formatted;
                    formatted << std::setprecision(17) << value;
                    fields.emplace_back(name, formatted.str());
                };
                auto add_optional = [&add, &add_text](const char *name, bool available, const auto &value)
                {
                    if (available)
                        add(name, value);
                    else
                        add_text(name, "");
                };
                auto add_distribution = [&add](const std::string &prefix, const distribution_stats_t &d)
                {
                    add((prefix + "_count").c_str(), d.count);
                    add((prefix + "_mean").c_str(), d.mean);
                    add((prefix + "_min").c_str(), d.min);
                    add((prefix + "_p50").c_str(), d.p50);
                    add((prefix + "_p95").c_str(), d.p95);
                    add((prefix + "_p99").c_str(), d.p99);
                    add((prefix + "_max").c_str(), d.max);
                };

                const uint32_t SL = extra_opts.SLvec.empty() ? 0 : extra_opts.SLvec[level];
                add("schema_version", 4);
                add_text("run_tag", extra_opts.run_tag);
                add("run_index", run_index + 1); // one-based within this invocation
                add("l", Lvec[level]);
                add("sl", SL);
                add("started_at_unix_ns", r.started_at_unix_ns);
                add("ended_at_unix_ns", r.ended_at_unix_ns);
                add("num_threads", num_threads);
                add("batch_size", extra_opts.batch_size);
                add("beam_width", optimized_beamwidth);
                add("recall_at", recall_at);
                add("num_nodes_to_cache", num_nodes_to_cache);
                add("precompute_on_gpu", extra_opts.precompute_on_gpu);
                add("unpack_faiss_codes", extra_opts.unpack_faiss_codes);
                add("local_cache_max_size", extra_opts.local_cache_max_size);
                add("calc_dist_from_block_points", extra_opts.calc_dist_from_block_points);
                add_text("calc_dist_from_block_points_impl", extra_opts.calc_dist_from_block_points_impl);
                add("block_points_query_centers_topk", extra_opts.block_points_query_centers_topk);
                add("block_points_base_centers_topk", extra_opts.block_points_base_centers_topk);
                add("block_points_distance_threshold_multiplier",
                    extra_opts.block_points_distance_threshold_multiplier);
                add("block_points_distance_threshold_quantile",
                    extra_opts.block_points_distance_threshold_quantile);
                add("use_all_cached_orig_vecs", extra_opts.use_all_cached_orig_vecs);
                add("cache_block_points", extra_opts.cache_block_points);
                add("starters_enabled", extra_opts.enable_starters);
                add("starters_topk", extra_opts.starters_topk);
                add("starters_degree", extra_opts.starters_degree);
                add("warmup_enabled", extra_opts.warmup);
                add("zfs_metadata_warmup_enabled", extra_opts.zfs_metadata_warmup);
                add("os_page_cache_enabled", extra_opts.use_os_page_cache);
                add("reorder_data_enabled", use_reorder_data);
                add("filtered_search", !query_filters.empty());
                add_text("async_vector_candidate_policy", extra_opts.async_vector_candidate_policy);
                add("async_io_queue_depth", extra_opts.async_io_queue_depth);
                add("async_monolithic_io", extra_opts.async_monolithic_io);

                add("query_count", r.query_count);
                add("elapsed_seconds", r.elapsed_seconds);
                add("qps", r.qps);
                add_optional("recall_percent", searcher.has_ground_truth(), r.recall);
                add("query_latency_mean_us", r.mean_latency);
                add("logical_reads_mean_per_query", r.mean_ios);
                add("read_calls_mean_per_query", r.mean_read_calls);
                add("logical_kib_mean_per_query", r.logical_read_kib_per_query);
                add("cache_hits_mean_per_query", r.mean_cache_hits);
                add("traversal_wall_mean_us_per_query", r.mean_cpu_us);
                add("starters_diversification", r.starters_diversification);
                add("async_max_vector_inflight", r.max_vector_inflight);
                add("pq_distance_comparisons_total", r.distance_comparisons);
                add("pq_distance_comparisons_per_query",
                    r.query_count > 0 ? static_cast<double>(r.distance_comparisons) / r.query_count : 0.0);
                add("block_point_neighbor_entries_pruned_total", r.block_point_neighbor_entries_pruned);
                add("block_point_neighbor_entries_pruned_per_query",
                    r.query_count > 0 ? static_cast<double>(r.block_point_neighbor_entries_pruned) / r.query_count : 0.0);

                add_distribution("query_latency_us", r.per_query.total_latency_us);
                add_distribution("query_graph_io_wait_us", r.per_query.graph_io_wait_us);
                add_distribution("query_logical_reads", r.per_query.logical_reads);
                add_distribution("query_read_calls", r.per_query.read_calls);
                add("query_logical_reads_graph_io_wait_correlation",
                    r.per_query.logical_reads_graph_io_wait_correlation);

                add("read_call_count", r.read_calls.calls);
                add_distribution("read_call_requests", r.read_calls.requests_per_call);
                add_distribution("read_call_completion_us", r.read_calls.completion_us);
                add("read_call_requests_1", r.read_calls.requests_1);
                add("read_call_requests_2", r.read_calls.requests_2);
                add("read_call_requests_3_4", r.read_calls.requests_3_4);
                add("read_call_requests_5_8", r.read_calls.requests_5_8);
                add("read_call_requests_9_16", r.read_calls.requests_9_16);
                add("read_call_requests_17_32", r.read_calls.requests_17_32);
                add("read_call_requests_33_64", r.read_calls.requests_33_64);
                add("read_call_requests_65_plus", r.read_calls.requests_65_plus);

                const auto &scheduler = r.async_scheduler;
                add("async_graph_request_count", scheduler.graph_requests);
                add("async_vector_request_count", scheduler.vector_requests);
                add("async_vector_candidate_count", scheduler.vector_candidates);
                add("async_vector_blocks_coalesced", scheduler.vector_blocks_coalesced);
                add("async_vector_final_wait_us_total", scheduler.vector_final_wait_us_total);
                add("async_graph_service_us_total", scheduler.graph_service_us_total);
                add("async_vector_service_us_total", scheduler.vector_service_us_total);
                add("graph_io_completion_round_count", scheduler.graph_completion_rounds);
                add("graph_io_blocking_completion_round_count", scheduler.graph_blocking_completion_rounds);
                add("graph_io_blocking_completion_round_percent",
                    scheduler.graph_completion_rounds > 0
                        ? 100.0 * scheduler.graph_blocking_completion_rounds / scheduler.graph_completion_rounds
                        : 0.0);
                add_distribution("async_graph_request_service_us", scheduler.graph_service_us);
                add_distribution("async_vector_request_service_us", scheduler.vector_service_us);

                const auto &s = r.stages;
                add("query_prepare_worker_us_total", s.query_prepare_work_us);
                add("pq_distance_worker_us_total", s.distance_compute_work_us);
                add("graph_io_wait_worker_us_total", s.graph_io_wait_work_us);
                add("graph_io_observed_overlap_worker_us_total", s.graph_io_observed_overlap_work_us);
                add("graph_io_observed_overlap_worker_us_per_query",
                    s.graph_io_observed_overlap_work_us / r.query_count);
                const double graph_io_active_us =
                    s.graph_io_wait_work_us + s.graph_io_observed_overlap_work_us;
                add("graph_io_observed_overlap_percent",
                    graph_io_active_us > 0 ? 100.0 * s.graph_io_observed_overlap_work_us / graph_io_active_us : 0.0);
                // Request service time ends when the CQE is reaped, whereas device await
                // ends at device completion. Their ratio estimates the worker load beyond
                // the observed-overlap ceiling. It is meaningful near 100% observed overlap
                // and remains approximate because the block counters are device-wide.
                const bool graph_io_saturation_available =
                    r.block_io.available && scheduler.graph_requests > 0 && r.block_io.read_await_ms > 0;
                const double graph_service_mean_us = scheduler.graph_requests > 0
                                                         ? scheduler.graph_service_us_total / scheduler.graph_requests
                                                         : 0.0;
                const double device_await_us = r.block_io.read_await_ms * 1000.0;
                const double graph_io_estimated_saturation_percent =
                    graph_io_saturation_available ? 100.0 * graph_service_mean_us / device_await_us : 0.0;
                add_optional("graph_io_estimated_saturation_percent", graph_io_saturation_available,
                             graph_io_estimated_saturation_percent);
                add_optional("graph_io_estimated_reap_delay_us", graph_io_saturation_available,
                             std::max(0.0, graph_service_mean_us - device_await_us));
                add("full_vector_distance_worker_us_total", s.full_vector_distance_work_us);
                add("other_worker_us_total", s.other_work_us);
                add("graph_io_wait_worker_us_per_query", s.graph_io_wait_work_us / r.query_count);
                add("process_cpu_seconds", r.cpu.process_cpu_seconds);
                add("process_cpu_us_per_query", r.cpu.cpu_us_per_query);
                add("process_cpu_average_cores", r.cpu.average_cores);

                const auto &io = r.block_io;
                add("block_io_available", io.available);
                add_text("block_device", io.available ? io.device : "");
                add_optional("device_reads", io.available, io.reads);
                add_optional("device_sectors_read", io.available, io.sectors_read);
                add_optional("device_read_milliseconds", io.available, io.read_ms);
                add_optional("device_writes", io.available, io.writes);
                add_optional("device_sectors_written", io.available, io.sectors_written);
                add_optional("device_write_milliseconds", io.available, io.write_ms);
                add_optional("device_discards", io.available, io.discards);
                add_optional("device_io_milliseconds", io.available, io.io_ms);
                add_optional("device_weighted_io_milliseconds", io.available, io.weighted_io_ms);
                add_optional("device_metrics_elapsed_seconds", io.available, io.sampling_seconds);
                add_optional("device_reads_per_second", io.available, io.reads_per_second);
                add_optional("device_read_mib_per_second", io.available, io.read_mib_per_second);
                add_optional("device_read_await_ms", io.available, io.read_await_ms);
                add_optional("device_read_request_mean_kib", io.available, io.average_read_kib);
                add_optional("device_queue_depth_mean", io.available, io.average_queue_depth);
                add_optional("device_utilization_percent", io.available, io.utilization_percent);
                add_optional("physical_read_kib_per_query", io.available, io.physical_read_kib_per_query);
                add_optional("physical_to_logical_read_amplification", io.available, io.read_amplification);
                add("nvme_temperature_available", io.temperature_available);
                add_optional("nvme_temperature_before_celsius", io.temperature_available,
                             io.temperature_before_celsius);
                add_optional("nvme_temperature_after_celsius", io.temperature_available,
                             io.temperature_after_celsius);

                const auto &cache = r.filesystem_cache;
                add("page_cache_metrics_available", cache.page_cache_available);
                add_optional("index_page_cache_resident_before_percent", cache.page_cache_available,
                             cache.page_cache_resident_before_percent);
                add_optional("index_page_cache_resident_after_percent", cache.page_cache_available,
                             cache.page_cache_resident_after_percent);
                add("zfs_arc_metrics_available", cache.zfs_arc_available);
                add_optional("zfs_arc_demand_data_hits", cache.zfs_arc_available, cache.zfs_arc_hits);
                add_optional("zfs_arc_demand_data_misses", cache.zfs_arc_available, cache.zfs_arc_misses);
                add_optional("zfs_arc_demand_data_hit_percent", cache.zfs_arc_available,
                             cache.zfs_arc_hit_percent);

                add("pipeline_precompute_wall_us", r.pipeline.precompute_wall_us);
                add("pipeline_producer_blocked_us", r.pipeline.producer_blocked_us);
                add("pipeline_consumer_idle_us", r.pipeline.consumer_idle_us);
                add("pipeline_precompute_thread_cpu_us", r.pipeline.precompute_thread_cpu_us);
                add("pipeline_batches", r.pipeline.batches);
                add("pipeline_queries", r.pipeline.queries);

                if (!wrote_header)
                {
                    for (size_t i = 0; i < fields.size(); ++i)
                        csv << (i == 0 ? "" : ",") << escape_csv(fields[i].first);
                    csv << '\n';
                    wrote_header = true;
                }
                for (size_t i = 0; i < fields.size(); ++i)
                    csv << (i == 0 ? "" : ",") << escape_csv(fields[i].second);
                csv << '\n';
            }
        }
        diskann::cout << "Wrote per-run statistics to " << extra_opts.run_stats_csv << std::endl;
    }

    // --- print aggregated table -------------------------------------------
    diskann::cout.setf(std::ios_base::fixed, std::ios_base::floatfield);
    diskann::cout.precision(2);

    std::string recall_string = "Recall@" + std::to_string(recall_at);
    const char *qps_heading = extra_opts.runs_cnt > 1 ? "Mean QPS" : "QPS";
    diskann::cout << std::setw(6) << "L" << std::setw(12) << "Cache hits/q" << std::setw(14) << qps_heading
                  << std::setw(8) << "Runs" << std::setw(22) << "Mean query wall (μs)" << std::setw(22)
                  << "Logical read reqs/q" << std::setw(18) << "Logical KiB/q" << std::setw(26)
                  << "Traversal wall (μs/q)";
    if (searcher.has_ground_truth())
    {
        diskann::cout << std::setw(16) << recall_string;
    }
    diskann::cout << std::endl;

    diskann::cout << "==================================================================================================="
                     "============================"
                  << std::endl;

    std::vector<search_result_t> aggregated_results(Lvec.size());
    for (size_t level = 0; level < Lvec.size(); ++level)
    {
        std::list<search_result_t> level_results;
        for (const auto &run_results : all_results)
        {
            if (run_results[level].query_count != 0)
                level_results.push_back(run_results[level]);
        }
        if (level_results.empty())
            continue;
        auto ar = aggregate_run_results(extra_opts.runs_aggregate_strategy, level_results);
        aggregated_results[level] = ar;
        diskann::cout << std::setw(6) << Lvec[level] << std::setw(12) << ar.mean_cache_hits << std::setw(14) << ar.qps
                      << std::setw(8) << ar.runs << std::setw(22) << ar.mean_latency << std::setw(22) << ar.mean_ios
                      << std::setw(18) << ar.logical_read_kib_per_query << std::setw(26) << ar.mean_cpu_us;
        if (searcher.has_ground_truth())
            diskann::cout << std::setw(16) << ar.recall;
        diskann::cout << std::endl;
    }

    if (extra_opts.runs_cnt > 1)
    {
        diskann::cout << "\nRun-to-run variability over selected runs (Var is sample variance):\n";
        diskann::cout << std::setw(6) << "L" << std::setw(24) << "Metric" << std::setw(16) << "Mean"
                      << std::setw(16) << "Min" << std::setw(16) << "Max" << std::setw(16) << "StdDev"
                      << std::setw(14) << "CV (%)" << std::setw(18) << "Variance" << std::endl;
        auto print_variation = [](uint32_t L, const std::string &name, const metric_variation_t &v,
                                  double scale = 1.0)
        {
            diskann::cout << std::setw(6) << L << std::setw(24) << name << std::setw(16) << v.mean / scale
                          << std::setw(16) << v.min / scale << std::setw(16) << v.max / scale << std::setw(16)
                          << v.stddev / scale << std::setw(14) << v.cv_percent << std::setw(18)
                          << v.variance / (scale * scale) << std::endl;
        };
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            if (ar.query_count == 0)
                continue;
            const auto &v = ar.variation;
            print_variation(Lvec[level], "QPS", v.qps);
            if (searcher.has_ground_truth())
                print_variation(Lvec[level], recall_string, v.recall);
            print_variation(Lvec[level], "Mean query wall (us/q)", v.mean_latency);
            print_variation(Lvec[level], "Logical read requests/q", v.mean_ios);
            print_variation(Lvec[level], "Reader calls/query", v.mean_read_calls);
            print_variation(Lvec[level], "Traversal wall (us/q)", v.mean_cpu_us);
            print_variation(Lvec[level], "Cache hits/query", v.mean_cache_hits);
            print_variation(Lvec[level], "Prepare work (ms)", v.query_prepare_work_us, 1000.0);
            print_variation(Lvec[level], "Distance work (ms)", v.distance_compute_work_us, 1000.0);
            print_variation(Lvec[level], "PQ comparisons/query", v.distance_comparisons_per_query);
            print_variation(Lvec[level], "Graph IO wait work(ms)", v.graph_io_wait_work_us, 1000.0);
            print_variation(Lvec[level], "Graph IO observed overlap work(ms)",
                            v.graph_io_observed_overlap_work_us, 1000.0);
            print_variation(Lvec[level], "Graph IO observed overlap (%)", v.graph_io_observed_overlap_percent);
            print_variation(Lvec[level], "Disk rerank dist (ms)", v.full_vector_distance_work_us, 1000.0);
            print_variation(Lvec[level], "Other work(ms)", v.other_work_us, 1000.0);
            print_variation(Lvec[level], "Logical KiB/query", v.logical_read_kib_per_query);
            print_variation(Lvec[level], "Process CPU (s)", v.process_cpu_seconds);
            print_variation(Lvec[level], "Process CPU (us/query)", v.cpu_us_per_query);
            print_variation(Lvec[level], "Average CPU cores", v.average_cores);
            if (ar.block_io.available)
            {
                print_variation(Lvec[level], "Physical KiB/query", v.physical_read_kib_per_query);
                print_variation(Lvec[level], "Read amplification", v.read_amplification);
                print_variation(Lvec[level], "Device reads/s", v.reads_per_second);
                print_variation(Lvec[level], "Device read MiB/s", v.read_mib_per_second);
                print_variation(Lvec[level], "Device read await (ms)", v.read_await_ms);
                print_variation(Lvec[level], "Device read request KiB", v.average_read_kib);
                print_variation(Lvec[level], "Device average queue", v.average_queue_depth);
                print_variation(Lvec[level], "Device utilization (%)", v.utilization_percent);
            }
            if (ar.block_io.temperature_available)
            {
                print_variation(Lvec[level], "NVMe temp before (C)", v.temperature_before_celsius);
                print_variation(Lvec[level], "NVMe temp after (C)", v.temperature_after_celsius);
            }
            if (ar.filesystem_cache.page_cache_available)
            {
                print_variation(Lvec[level], "Page cache before (%)", v.page_cache_resident_before_percent);
                print_variation(Lvec[level], "Page cache after (%)", v.page_cache_resident_after_percent);
            }
            if (ar.filesystem_cache.zfs_arc_available)
                print_variation(Lvec[level], "ZFS ARC hit rate (%)", v.zfs_arc_hit_percent);
            if (ar.starters_diversification >= 0)
                print_variation(Lvec[level], "Starter diversification", v.starters_diversification);
            if (extra_opts.batch_size > 1)
            {
                print_variation(Lvec[level], "Precompute wall (ms)", v.precompute_wall_us, 1000.0);
                print_variation(Lvec[level], "Producer blocked (ms)", v.producer_blocked_us, 1000.0);
                print_variation(Lvec[level], "Consumer idle (ms)", v.consumer_idle_us, 1000.0);
                print_variation(Lvec[level], "Precompute thread CPU(ms)", v.precompute_thread_cpu_us, 1000.0);
            }
        }
    }

    diskann::cout << "\nCoarse search stages (accumulated worker wall time across selected runs; stages add up to Query work; "
                     "observed IO overlap is additional and 100% means no observed worker slack):\n";
    diskann::cout << std::setw(6) << "L" << std::setw(16) << "Query work s"
                  << std::setw(14) << "Prepare s" << std::setw(11) << "Prepare %"
                  << std::setw(15) << "PQ distance s" << std::setw(10) << "PQ dist %"
                  << std::setw(16) << "PQ cmps/q" << std::setw(18) << "Block nbrs cut/q"
                  << std::setw(15) << "Graph IO s" << std::setw(11) << "Graph IO %"
                  << std::setw(16) << "Obs overlap s" << std::setw(13) << "Obs overlap %"
                  << std::setw(16) << "Disk rerank s" << std::setw(11) << "Rerank %"
                  << std::setw(12) << "Other s" << std::setw(10) << "Other %"
                  << std::setw(16) << "Work/run wall" << std::endl;
    for (size_t level = 0; level < Lvec.size(); ++level)
    {
        const auto &ar = aggregated_results[level];
        if (ar.query_count == 0)
            continue;
        const auto &s = ar.stages;
        const double query_work_us = s.query_prepare_work_us + s.distance_compute_work_us +
                                     s.graph_io_wait_work_us + s.full_vector_distance_work_us +
                                     s.other_work_us;
        const double wall_us = ar.elapsed_seconds * 1e6;
        const double graph_io_active_us = s.graph_io_wait_work_us + s.graph_io_observed_overlap_work_us;
        const double graph_io_observed_overlap_percent =
            graph_io_active_us > 0 ? 100.0 * s.graph_io_observed_overlap_work_us / graph_io_active_us : 0.0;
        const auto percent = [query_work_us](double stage_us)
        { return query_work_us > 0 ? 100.0 * stage_us / query_work_us : 0.0; };
        diskann::cout << std::setw(6) << Lvec[level] << std::setw(16) << query_work_us / 1e6
                      << std::setw(14) << s.query_prepare_work_us / 1e6
                      << std::setw(11) << percent(s.query_prepare_work_us)
                      << std::setw(15) << s.distance_compute_work_us / 1e6
                      << std::setw(10) << percent(s.distance_compute_work_us)
                      << std::setw(16) << static_cast<double>(ar.distance_comparisons) / ar.query_count
                      << std::setw(18) << static_cast<double>(ar.block_point_neighbor_entries_pruned) / ar.query_count
                      << std::setw(15) << s.graph_io_wait_work_us / 1e6
                      << std::setw(11) << percent(s.graph_io_wait_work_us)
                      << std::setw(16) << s.graph_io_observed_overlap_work_us / 1e6
                      << std::setw(13) << graph_io_observed_overlap_percent
                      << std::setw(16) << s.full_vector_distance_work_us / 1e6
                      << std::setw(11) << percent(s.full_vector_distance_work_us)
                      << std::setw(12) << s.other_work_us / 1e6
                      << std::setw(10) << percent(s.other_work_us)
                      << std::setw(16) << (wall_us > 0 ? query_work_us / wall_us : 0) << std::endl;
    }

    diskann::cout << "\nCPU diagnostics (selected-run totals and derived values):\n";
    diskann::cout << std::setw(6) << "L" << std::setw(20) << "Process CPU (s)" << std::setw(22)
                  << "Process CPU (us/q)" << std::setw(18) << "Average cores" << std::endl;
    for (size_t level = 0; level < Lvec.size(); ++level)
    {
        const auto &ar = aggregated_results[level];
        if (ar.query_count == 0)
            continue;
        diskann::cout << std::setw(6) << Lvec[level] << std::setw(20) << ar.cpu.process_cpu_seconds << std::setw(22)
                      << ar.cpu.cpu_us_per_query << std::setw(18) << ar.cpu.average_cores << std::endl;
    }

    if (!extra_opts.iostat_device.empty())
    {
        diskann::cout << "\nBlock-device diagnostics (device-wide counters; concurrent IO contaminates these values):\n";
        diskann::cout << std::setw(6) << "L" << std::setw(12) << "Device" << std::setw(14) << "Reads/s"
                      << std::setw(16) << "Read MiB/s" << std::setw(14) << "Await ms" << std::setw(14)
                      << "Req KiB" << std::setw(12) << "Avg QD" << std::setw(12) << "Util %" << std::setw(15)
                      << "Temp before C" << std::setw(14) << "Temp after C" << std::setw(18) << "Physical KiB/q"
                      << std::setw(17) << "Logical KiB/q" << std::setw(12) << "Read amp"
                      << std::setw(12) << "Writes" << std::setw(12) << "Discards" << std::endl;
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            if (ar.query_count == 0 || !ar.block_io.available)
                continue;
            const auto &io = ar.block_io;
            diskann::cout << std::setw(6) << Lvec[level] << std::setw(12) << io.device << std::setw(14)
                          << io.reads_per_second << std::setw(16) << io.read_mib_per_second << std::setw(14)
                          << io.read_await_ms << std::setw(14) << io.average_read_kib << std::setw(12)
                          << io.average_queue_depth << std::setw(12) << io.utilization_percent;
            if (io.temperature_available)
                diskann::cout << std::setw(15) << io.temperature_before_celsius << std::setw(14)
                              << io.temperature_after_celsius;
            else
                diskann::cout << std::setw(15) << "n/a" << std::setw(14) << "n/a";
            diskann::cout << std::setw(18) << io.physical_read_kib_per_query << std::setw(17)
                          << io.logical_read_kib_per_query << std::setw(12) << io.read_amplification << std::setw(12)
                          << io.writes << std::setw(12) << io.discards << std::endl;
        }
    }

    if (extra_opts.filesystem_cache_metrics)
    {
        diskann::cout << "\nFilesystem-cache diagnostics (page residency is per-file; ZFS ARC counters are system-wide):\n";
        diskann::cout << std::setw(6) << "L" << std::setw(24) << "Page cache before %" << std::setw(23)
                      << "Page cache after %" << std::setw(18) << "ZFS ARC hits" << std::setw(18)
                      << "ZFS ARC misses" << std::setw(20) << "ZFS ARC hit %" << std::endl;
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            if (ar.query_count == 0)
                continue;
            const auto &cache = ar.filesystem_cache;
            diskann::cout << std::setw(6) << Lvec[level];
            if (cache.page_cache_available)
                diskann::cout << std::setw(24) << cache.page_cache_resident_before_percent << std::setw(23)
                              << cache.page_cache_resident_after_percent;
            else
                diskann::cout << std::setw(24) << "n/a" << std::setw(23) << "n/a";
            if (cache.zfs_arc_available)
                diskann::cout << std::setw(18) << cache.zfs_arc_hits << std::setw(18) << cache.zfs_arc_misses
                              << std::setw(20) << cache.zfs_arc_hit_percent;
            else
                diskann::cout << std::setw(18) << "n/a" << std::setw(18) << "n/a" << std::setw(20) << "n/a";
            diskann::cout << std::endl;
        }
    }

    if (extra_opts.batch_size > 1)
    {
        diskann::cout << "\nBatched pipeline diagnostics (totals across selected runs; waits are pipeline stalls, not latency):\n";
        diskann::cout << std::setw(6) << "L" << std::setw(18) << "Precompute (ms)" << std::setw(22)
                      << "Producer blocked (ms)" << std::setw(20) << "Consumer idle (ms)" << std::setw(14)
                      << "Precomp CPU (ms)" << std::setw(14) << "Batches" << std::setw(14) << "Queries" << std::endl;
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            if (ar.query_count == 0)
                continue;
            diskann::cout << std::setw(6) << Lvec[level] << std::setw(18) << ar.pipeline.precompute_wall_us / 1000.0
                          << std::setw(22) << ar.pipeline.producer_blocked_us / 1000.0 << std::setw(20)
                          << ar.pipeline.consumer_idle_us / 1000.0 << std::setw(20)
                          << ar.pipeline.precompute_thread_cpu_us / 1000.0 << std::setw(14) << ar.pipeline.batches
                          << std::setw(14) << ar.pipeline.queries << std::endl;
        }
    }

    diskann::cout << "Starters diversification across all queries: " << starters_diversification << std::endl;

    const bool has_async_scheduler_metrics = std::any_of(
        aggregated_results.begin(), aggregated_results.end(),
        [](const search_result_t &result) { return result.async_scheduler.graph_requests != 0; });
    if (has_async_scheduler_metrics)
    {
        diskann::cout << "\nAsync I/O diagnostics (means in microseconds):\n";
        diskann::cout << std::setw(6) << "L" << std::setw(18) << "Graph latency" << std::setw(18)
                      << "Vector latency" << std::setw(18) << "Final wait/q" << std::setw(17)
                      << "Est saturation %" << std::setw(16) << "Est reap delay" << std::setw(17)
                      << "Blocking rounds %" << std::setw(15) << "Vector IOs/q" << std::setw(17)
                      << "Candidates/q" << std::setw(16) << "Coalesced/q" << std::setw(17) << "Max vec/query" << std::endl;
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            const auto &scheduler = ar.async_scheduler;
            if (scheduler.graph_requests == 0)
                continue;
            const auto mean = [](double total, uint64_t count) { return count ? total / count : 0.0; };
            const double graph_service_us = mean(scheduler.graph_service_us_total, scheduler.graph_requests);
            const bool saturation_available = ar.block_io.available && ar.block_io.read_await_ms > 0;
            diskann::cout << std::setw(6) << Lvec[level] << std::setw(18) << graph_service_us
                          << std::setw(18) << mean(scheduler.vector_service_us_total, scheduler.vector_requests)
                          << std::setw(18) << mean(scheduler.vector_final_wait_us_total, ar.query_count);
            if (saturation_available)
            {
                const double device_await_us = ar.block_io.read_await_ms * 1000.0;
                diskann::cout << std::setw(17) << 100.0 * graph_service_us / device_await_us
                              << std::setw(16) << std::max(0.0, graph_service_us - device_await_us);
            }
            else
                diskann::cout << std::setw(17) << "n/a" << std::setw(16) << "n/a";
            diskann::cout << std::setw(17)
                          << mean(100.0 * scheduler.graph_blocking_completion_rounds,
                                  scheduler.graph_completion_rounds)
                          << std::setw(15) << mean(scheduler.vector_requests, ar.query_count)
                          << std::setw(17) << mean(scheduler.vector_candidates, ar.query_count)
                          << std::setw(16) << mean(scheduler.vector_blocks_coalesced, ar.query_count)
                          << std::setw(17) << ar.max_vector_inflight << std::endl;
        }
    }

    if (!extra_opts.stats_csv.empty())
    {
        std::ofstream csv(extra_opts.stats_csv);
        if (!csv)
            throw std::runtime_error("Unable to open statistics CSV: " + extra_opts.stats_csv);
        csv << "l,selected_runs,device,metric,unit,value,run_mean,run_min,run_max,run_stddev,run_cv_percent,"
               "run_sample_variance\n";
        csv << std::setprecision(17);
        auto emit = [&csv](uint32_t L, const search_result_t &ar, const char *metric, const char *unit,
                           double value, const metric_variation_t *v = nullptr)
        {
            csv << L << ',' << ar.runs << ',' << ar.block_io.device << ',' << metric << ',' << unit << ',' << value;
            if (v)
                csv << ',' << v->mean << ',' << v->min << ',' << v->max << ',' << v->stddev << ',' << v->cv_percent
                    << ',' << v->variance;
            else
                csv << ",,,,,,";
            csv << '\n';
        };
        for (size_t level = 0; level < Lvec.size(); ++level)
        {
            const auto &ar = aggregated_results[level];
            if (ar.query_count == 0)
                continue;
            const auto &v = ar.variation;
            const auto &s = ar.stages;
            const double query_work_us = s.query_prepare_work_us + s.distance_compute_work_us +
                                         s.graph_io_wait_work_us + s.full_vector_distance_work_us +
                                         s.other_work_us;
            emit(Lvec[level], ar, "qps", "queries_per_second", ar.qps, &v.qps);
            if (searcher.has_ground_truth())
                emit(Lvec[level], ar, "recall", "percent", ar.recall, &v.recall);
            emit(Lvec[level], ar, "query_count_total", "queries", ar.query_count);
            emit(Lvec[level], ar, "run_wall_time_total", "seconds", ar.elapsed_seconds);
            emit(Lvec[level], ar, "mean_query_wall_time", "microseconds_per_query", ar.mean_latency,
                 &v.mean_latency);
            emit(Lvec[level], ar, "logical_read_requests_mean", "requests_per_query", ar.mean_ios, &v.mean_ios);
            emit(Lvec[level], ar, "reader_read_calls_mean", "calls_per_query", ar.mean_read_calls,
                 &v.mean_read_calls);
            emit(Lvec[level], ar, "logical_read_volume_mean", "kibibytes_per_query",
                 ar.logical_read_kib_per_query, &v.logical_read_kib_per_query);
            emit(Lvec[level], ar, "cache_hits_mean", "hits_per_query", ar.mean_cache_hits, &v.mean_cache_hits);
            emit(Lvec[level], ar, "traversal_wall_time_mean", "microseconds_per_query", ar.mean_cpu_us,
                 &v.mean_cpu_us);
            emit(Lvec[level], ar, "query_worker_wall_time_total", "microseconds", query_work_us);
            emit(Lvec[level], ar, "query_prepare_worker_wall_time_total", "microseconds",
                 s.query_prepare_work_us, &v.query_prepare_work_us);
            emit(Lvec[level], ar, "pq_distance_worker_wall_time_total", "microseconds",
                 s.distance_compute_work_us, &v.distance_compute_work_us);
            emit(Lvec[level], ar, "graph_io_wait_worker_wall_time_total", "microseconds",
                 s.graph_io_wait_work_us, &v.graph_io_wait_work_us);
            emit(Lvec[level], ar, "graph_io_observed_overlap_worker_wall_time_total", "microseconds",
                 s.graph_io_observed_overlap_work_us, &v.graph_io_observed_overlap_work_us);
            const double graph_io_active_us = s.graph_io_wait_work_us + s.graph_io_observed_overlap_work_us;
            emit(Lvec[level], ar, "graph_io_observed_overlap", "percent",
                 graph_io_active_us > 0 ? 100.0 * s.graph_io_observed_overlap_work_us / graph_io_active_us : 0.0,
                 &v.graph_io_observed_overlap_percent);
            emit(Lvec[level], ar, "full_vector_distance_worker_wall_time_total", "microseconds",
                 s.full_vector_distance_work_us, &v.full_vector_distance_work_us);
            emit(Lvec[level], ar, "other_worker_wall_time_total", "microseconds",
                 s.other_work_us, &v.other_work_us);
            emit(Lvec[level], ar, "process_cpu_time_total", "seconds", ar.cpu.process_cpu_seconds,
                 &v.process_cpu_seconds);
            emit(Lvec[level], ar, "process_cpu_time_mean", "microseconds_per_query", ar.cpu.cpu_us_per_query,
                 &v.cpu_us_per_query);
            emit(Lvec[level], ar, "process_cpu_average_cores", "cores", ar.cpu.average_cores, &v.average_cores);
            emit(Lvec[level], ar, "graph_logical_read_requests_total", "requests", ar.graph_ios);
            emit(Lvec[level], ar, "vector_logical_read_requests_total", "requests", ar.vector_ios);
            emit(Lvec[level], ar, "graph_hops_total", "hops", ar.graph_hops);
            emit(Lvec[level], ar, "distance_comparisons_total", "comparisons", ar.distance_comparisons);
            emit(Lvec[level], ar, "distance_comparisons_mean", "comparisons_per_query",
                 static_cast<double>(ar.distance_comparisons) / ar.query_count,
                 &v.distance_comparisons_per_query);
            emit(Lvec[level], ar, "block_point_neighbor_entries_pruned_total", "neighbor_entries",
                 ar.block_point_neighbor_entries_pruned);
            emit(Lvec[level], ar, "block_point_neighbor_entries_pruned_mean", "neighbor_entries_per_query",
                 static_cast<double>(ar.block_point_neighbor_entries_pruned) / ar.query_count);
            const auto &scheduler = ar.async_scheduler;
            emit(Lvec[level], ar, "async_graph_service_time_total", "microseconds",
                 scheduler.graph_service_us_total);
            emit(Lvec[level], ar, "async_vector_service_time_total", "microseconds",
                 scheduler.vector_service_us_total);
            emit(Lvec[level], ar, "async_vector_final_wait_time_total", "microseconds",
                 scheduler.vector_final_wait_us_total);
            emit(Lvec[level], ar, "async_vector_candidates_total", "candidates", scheduler.vector_candidates);
            emit(Lvec[level], ar, "async_vector_blocks_coalesced_total", "events",
                 scheduler.vector_blocks_coalesced);
            emit(Lvec[level], ar, "async_vector_max_inflight_per_query", "requests",
                 ar.max_vector_inflight);
            if (scheduler.graph_requests)
            {
                const double graph_service_us = scheduler.graph_service_us_total / scheduler.graph_requests;
                emit(Lvec[level], ar, "async_graph_service_time_mean", "microseconds_per_request",
                     graph_service_us);
                emit(Lvec[level], ar, "graph_io_completion_round_count", "rounds",
                     scheduler.graph_completion_rounds);
                emit(Lvec[level], ar, "graph_io_blocking_completion_round_count", "rounds",
                     scheduler.graph_blocking_completion_rounds);
                emit(Lvec[level], ar, "graph_io_blocking_completion_rounds", "percent",
                     scheduler.graph_completion_rounds > 0
                         ? 100.0 * scheduler.graph_blocking_completion_rounds /
                               scheduler.graph_completion_rounds
                         : 0.0);
                if (ar.block_io.available && ar.block_io.read_await_ms > 0)
                {
                    const double device_await_us = ar.block_io.read_await_ms * 1000.0;
                    emit(Lvec[level], ar, "graph_io_estimated_saturation", "percent",
                         100.0 * graph_service_us / device_await_us);
                    emit(Lvec[level], ar, "graph_io_estimated_reap_delay", "microseconds_per_request",
                         std::max(0.0, graph_service_us - device_await_us));
                }
            }
            if (scheduler.vector_requests)
                emit(Lvec[level], ar, "async_vector_service_time_mean", "microseconds_per_request",
                     scheduler.vector_service_us_total / scheduler.vector_requests);
            if (ar.block_io.available)
            {
                const auto &io = ar.block_io;
                emit(Lvec[level], ar, "device_reads", "requests", io.reads);
                emit(Lvec[level], ar, "device_metrics_elapsed_time_total", "seconds", io.sampling_seconds);
                emit(Lvec[level], ar, "device_reads_rate", "requests_per_second", io.reads_per_second,
                     &v.reads_per_second);
                emit(Lvec[level], ar, "device_read_throughput", "mebibytes_per_second", io.read_mib_per_second,
                     &v.read_mib_per_second);
                emit(Lvec[level], ar, "device_read_await", "milliseconds", io.read_await_ms, &v.read_await_ms);
                emit(Lvec[level], ar, "device_read_request_size_mean", "kibibytes", io.average_read_kib,
                     &v.average_read_kib);
                emit(Lvec[level], ar, "device_queue_depth_mean", "requests", io.average_queue_depth,
                     &v.average_queue_depth);
                emit(Lvec[level], ar, "device_utilization", "percent", io.utilization_percent,
                     &v.utilization_percent);
                emit(Lvec[level], ar, "physical_read_volume_mean", "kibibytes_per_query",
                     io.physical_read_kib_per_query, &v.physical_read_kib_per_query);
                emit(Lvec[level], ar, "physical_to_logical_read_amplification", "ratio", io.read_amplification,
                     &v.read_amplification);
                emit(Lvec[level], ar, "device_writes", "requests", io.writes);
                emit(Lvec[level], ar, "device_discards", "requests", io.discards);
                if (io.temperature_available)
                {
                    emit(Lvec[level], ar, "nvme_temperature_before", "degrees_celsius",
                         io.temperature_before_celsius, &v.temperature_before_celsius);
                    emit(Lvec[level], ar, "nvme_temperature_after", "degrees_celsius",
                         io.temperature_after_celsius, &v.temperature_after_celsius);
                }
            }
            const auto &cache = ar.filesystem_cache;
            if (cache.page_cache_available)
            {
                emit(Lvec[level], ar, "index_page_cache_resident_before", "percent",
                     cache.page_cache_resident_before_percent, &v.page_cache_resident_before_percent);
                emit(Lvec[level], ar, "index_page_cache_resident_after", "percent",
                     cache.page_cache_resident_after_percent, &v.page_cache_resident_after_percent);
            }
            if (cache.zfs_arc_available)
            {
                emit(Lvec[level], ar, "zfs_arc_demand_data_hits", "hits", cache.zfs_arc_hits);
                emit(Lvec[level], ar, "zfs_arc_demand_data_misses", "misses", cache.zfs_arc_misses);
                emit(Lvec[level], ar, "zfs_arc_demand_data_hit_rate", "percent", cache.zfs_arc_hit_percent,
                     &v.zfs_arc_hit_percent);
            }
            if (extra_opts.batch_size > 1)
            {
                emit(Lvec[level], ar, "pipeline_precompute_wall_time_total", "microseconds",
                     ar.pipeline.precompute_wall_us, &v.precompute_wall_us);
                emit(Lvec[level], ar, "pipeline_producer_blocked_wall_time_total", "microseconds",
                     ar.pipeline.producer_blocked_us, &v.producer_blocked_us);
                emit(Lvec[level], ar, "pipeline_consumer_idle_wall_time_total", "microseconds",
                     ar.pipeline.consumer_idle_us, &v.consumer_idle_us);
                emit(Lvec[level], ar, "precompute_thread_cpu_time_total", "microseconds",
                     ar.pipeline.precompute_thread_cpu_us, &v.precompute_thread_cpu_us);
                emit(Lvec[level], ar, "pipeline_batches_total", "batches", ar.pipeline.batches);
                emit(Lvec[level], ar, "pipeline_queries_total", "queries", ar.pipeline.queries);
            }
        }
        diskann::cout << "Wrote structured statistics to " << extra_opts.stats_csv << std::endl;
    }

    // --- save results -----------------------------------------------------
    diskann::cout << "Done searching. Now saving results " << std::endl;
    for (size_t test_id = 0; test_id < Lvec.size(); ++test_id)
    {
        const uint32_t L = Lvec[test_id];
        const uint32_t SL = extra_opts.SLvec.empty() ? 0 : extra_opts.SLvec[test_id];
        if (L + SL < recall_at)
            continue;

        std::string cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_idx_uint32.bin";
        diskann::save_bin<uint32_t>(cur_result_path, query_result_ids[test_id].data(), query_num, recall_at);

        cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_dists_float.bin";
        diskann::save_bin<float>(cur_result_path, query_result_dists[test_id].data(), query_num, recall_at);
    }

    return best_recall >= fail_if_recall_below ? 0 : -1;
}

int main(int argc, char **argv)
{
    std::string data_type, comp_data_type, dist_fn, index_path_prefix, result_path_prefix, filter_label,
        label_type, query_filters_file, query_file, gt_file;
    uint32_t num_threads, K, W, num_nodes_to_cache, search_io_limit;
    std::vector<uint32_t> Lvec, SLvec;
    bool use_reorder_data = false;
    float fail_if_recall_below = 0.0f;
    search_disk_extra_opts extra_opts;
    std::string base_path;
    std::vector<std::string> input_prefix_args;
    program_options_utils::s3_options_t s3_opts;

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
        required_configs.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix),
                                       program_options_utils::INDEX_PATH_PREFIX_DESCRIPTION);
        required_configs.add_options()("input_prefix", po::value<std::vector<std::string>>(&input_prefix_args)->multitoken(),
                                       "Override the prefix used to read a specific artifact produced by an "
                                       "earlier build step. Repeatable, format: <artifact=prefix>. "
                                       "Artifacts: train_codec, encode_base, train_disk_codec, encode_disk_base, create_disc_layout, "
                                       "assign_points_to_blocks, train_starters, assign_starters. "
                                       "When omitted, the artifact is read from --index_path_prefix.");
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
        optional_configs.add_options()("base_path", po::value<std::string>(&base_path)->default_value(std::string()),
                                       "Path to full-precision base file (for reorder data). Routed through the mount table.");
        // Storage configuration (shared S3 options with env-var fallback)
        program_options_utils::add_s3_options(optional_configs, s3_opts);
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
                                       "Runs aggregation strategy (avg by default). "
                                       "Reported QPS is the arithmetic mean of selected run QPS values. "
                                       "Possible values: avg - use all runs; drop_minmax_avg_rest - drop runs with min/max QPS; "
                                       "min - select the run with minimal QPS.");
        optional_configs.add_options()("query_num", po::value<uint32_t>(&extra_opts.query_num)->default_value(extra_opts.query_num),
                                       "Maximum number of queries to issue during the benchmark (0 uses all queries).");
        optional_configs.add_options()("warmup", po::bool_switch(&extra_opts.warmup)->default_value(false),
                                       "Warm up a deterministic strided query subset before measured runs.");
        optional_configs.add_options()("zfs_metadata_warmup", po::bool_switch(&extra_opts.zfs_metadata_warmup)->default_value(false),
                                       "Warm the ZFS ARC with disk-index indirect blocks, without reading index data blocks.");
        optional_configs.add_options()("warmup_seconds", po::value<double>(&extra_opts.warmup_seconds)->default_value(extra_opts.warmup_seconds),
                                       "Minimum warm-up elapsed time in seconds.");
        optional_configs.add_options()("warmup_min_queries", po::value<uint64_t>(&extra_opts.warmup_min_queries)->default_value(extra_opts.warmup_min_queries),
                                       "Minimum number of warm-up queries completed.");
        optional_configs.add_options()("warmup_query_fraction", po::value<double>(&extra_opts.warmup_query_fraction)->default_value(extra_opts.warmup_query_fraction),
                                       "Fraction of evenly spaced queries in each warm-up pass (0 < fraction <= 1).");

        optional_configs.add_options()("batch_size", po::value<uint32_t>(&extra_opts.batch_size)->default_value(extra_opts.batch_size),
                                       "Process queries in batches. It has effect only when using with faiss indices.");
        optional_configs.add_options()("precompute_on_gpu", po::bool_switch()->default_value(false),
                                       "Precompute distance for batched queries on gpu (for batch_size > 1).");
        optional_configs.add_options()("unpack_faiss_codes", po::bool_switch()->default_value(false),
                                       "Unpack compressed vectors to uint16_t codes to speed up search.");
        optional_configs.add_options()("disk_vector_rabitq_query_bits",
                                       po::value<uint32_t>(&extra_opts.disk_vector_rabitq_query_bits)
                                           ->default_value(extra_opts.disk_vector_rabitq_query_bits),
                                       "RaBitQ reranking query bits (0 uses the FP32 query)");

        optional_configs.add_options()("disable_starters", po::bool_switch()->default_value(false),
                                       "Do not use starters even if they are stored along with index.");
        optional_configs.add_options()("starters_topk", po::value<uint32_t>(&extra_opts.starters_topk)->default_value(extra_opts.starters_topk),
                                       "For each query vector perform knn on starters and select k most similar of them to start search from their neighbors.");
        optional_configs.add_options()("starters_degree", po::value<uint32_t>(&extra_opts.starters_degree)->default_value(extra_opts.starters_degree),
                                       "Limit max number of neighbors for a starter to this number. "
                                       "If 0 use all neighbours.");

        optional_configs.add_options()("calc_dist_from_block_points", po::bool_switch()->default_value(false),
                                       "Add all points and their neighbour from the block to the search queue.");
        optional_configs.add_options()("calc_dist_from_block_points_impl",
                                       po::value<std::string>(&extra_opts.calc_dist_from_block_points_impl)
                                           ->default_value(extra_opts.calc_dist_from_block_points_impl),
                                       "Hardware used for block-point approximate distances: cpu, gpu_direct, "
                                       "gpu_batched, or gpu_auto.");
        optional_configs.add_options()("block_points_query_centers_topk",
                                       po::value<uint32_t>(&extra_opts.block_points_query_centers_topk)->default_value(0),
                                       "Number of nearest query centers used to filter block points. Must be used "
                                       "with block_points_base_centers_topk.");
        optional_configs.add_options()("block_points_base_centers_topk",
                                       po::value<uint32_t>(&extra_opts.block_points_base_centers_topk)->default_value(0),
                                       "Number of persisted center assignments per base point used by the block "
                                       "filter. Must be used with block_points_query_centers_topk.");
        optional_configs.add_options()("block_points_distance_threshold_multiplier",
                                       po::value<float>(&extra_opts.block_points_distance_threshold_multiplier)
                                           ->default_value(extra_opts.block_points_distance_threshold_multiplier),
                                       "Expand a co-located block point only when its disk-reranking distance is at most "
                                       "this multiplier times a current retset distance. Zero disables filtering.");
        optional_configs.add_options()("block_points_distance_threshold_quantile",
                                       po::value<float>(&extra_opts.block_points_distance_threshold_quantile)
                                           ->default_value(extra_opts.block_points_distance_threshold_quantile),
                                       "Retset distance quantile used by block-point distance filtering (0, 1].");
        optional_configs.add_options()("use_all_cached_orig_vecs", po::bool_switch()->default_value(false),
                                       "Add all original vectors from the loaded blocks to the final neighbors list(full_retset).");
        optional_configs.add_options()("cache_block_points", po::bool_switch()->default_value(false),
                                       "Add all points from loaded blocks to the local cache of each search thread");
        optional_configs.add_options()("async_vector_candidate_policy",
                                       po::value<std::string>(&extra_opts.async_vector_candidate_policy)->default_value(extra_opts.async_vector_candidate_policy),
                                       "Separate layout policy: expanded_only or graph_block_all.");
        optional_configs.add_options()("async_io_queue_depth",
                                       po::value<uint32_t>(&extra_opts.async_io_queue_depth)->default_value(extra_opts.async_io_queue_depth),
                                       "io_uring queue depth for each search-worker context.");
        optional_configs.add_options()("async_monolithic_io",
                                       po::bool_switch(&extra_opts.async_monolithic_io)->default_value(false),
                                       "Use completion-driven io_uring traversal for a legacy combined disk-index file.");

        optional_configs.add_options()("use_os_page_cache", po::bool_switch()->default_value(false),
                                       "When set to true do not pass O_DIRECT when opening index file.");

        optional_configs.add_options()("os_page_cache_loading_rate", po::value<double>(&extra_opts.os_page_cache_loading_rate)->default_value(extra_opts.os_page_cache_loading_rate),
                                       "When use_os_page_cache is true, preload a portion of pages before search."
                                       "When this value is 0, drop cache for all pages, when 1 load all pages sequentially.");
        optional_configs.add_options()("filesystem_cache_metrics", po::bool_switch(&extra_opts.filesystem_cache_metrics)->default_value(false),
                                       "Measure index-file Linux page-cache residency before/after each run and, on ZFS, system-wide demand-data ARC hits/misses. mincore scans every index page.");
        optional_configs.add_options()("iostat_device", po::value<std::string>(&extra_opts.iostat_device)->default_value(""),
                                       "Linux block device whose /sys/class/block/<device>/stat counters are sampled "
                                       "around each run (for example nvme3n1 or /dev/nvme3n1).");
        optional_configs.add_options()("stats_csv", po::value<std::string>(&extra_opts.stats_csv)->default_value(""),
                                       "Write aggregate metrics and run-to-run variation as tidy CSV.");
        optional_configs.add_options()("run_stats_csv", po::value<std::string>(&extra_opts.run_stats_csv)->default_value(""),
                                       "Write one wide, correlated CSV record per measured (run, L) for external aggregation. Enables per-query and per-read-call instrumentation.");
        optional_configs.add_options()("run_tag", po::value<std::string>(&extra_opts.run_tag)->default_value(""),
                                       "Opaque experiment or ABBA-arm identifier copied to each per-run CSV record.");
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
        if (vm["cache_block_points"].as<bool>())
            extra_opts.cache_block_points = true;
        if (vm["use_os_page_cache"].as<bool>())
            extra_opts.use_os_page_cache = true;
        if (extra_opts.warmup_seconds < 0 || extra_opts.warmup_query_fraction <= 0 ||
            extra_opts.warmup_query_fraction > 1)
            throw std::invalid_argument("warmup_seconds must be non-negative and warmup_query_fraction must be in (0, 1]");
        if (extra_opts.async_vector_candidate_policy != "expanded_only" &&
            extra_opts.async_vector_candidate_policy != "graph_block_all")
            throw std::invalid_argument("async_vector_candidate_policy must be expanded_only or graph_block_all");
        if (extra_opts.async_io_queue_depth < 2)
            throw std::invalid_argument("async_io_queue_depth must be at least 2");
        if (extra_opts.block_points_distance_threshold_multiplier < 0)
            throw std::invalid_argument("block_points_distance_threshold_multiplier must be non-negative");
        if (extra_opts.block_points_distance_threshold_quantile <= 0 ||
            extra_opts.block_points_distance_threshold_quantile > 1)
            throw std::invalid_argument("block_points_distance_threshold_quantile must be in (0, 1]");
        if (extra_opts.block_points_distance_threshold_multiplier > 0 &&
            !extra_opts.calc_dist_from_block_points)
            throw std::invalid_argument(
                "block-point distance filtering requires calc_dist_from_block_points");
        if (extra_opts.calc_dist_from_block_points_impl != "cpu" &&
            extra_opts.calc_dist_from_block_points_impl != "gpu_direct" &&
            extra_opts.calc_dist_from_block_points_impl != "gpu_batched" &&
            extra_opts.calc_dist_from_block_points_impl != "gpu_auto")
            throw std::invalid_argument(
                "calc_dist_from_block_points_impl must be cpu, gpu_direct, gpu_batched, or gpu_auto");
        if (extra_opts.calc_dist_from_block_points_impl != "cpu" && !extra_opts.unpack_faiss_codes)
            throw std::invalid_argument(
                "GPU block-point distance calculation requires unpack_faiss_codes");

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

    // Copy S3 options back to extra_opts for downstream consumers.
    extra_opts.roots = s3_opts.roots;
    extra_opts.s3_endpoint = s3_opts.s3_endpoint;
    extra_opts.s3_region = s3_opts.s3_region;
    extra_opts.s3_access_key = s3_opts.s3_access_key;
    extra_opts.s3_secret_key = s3_opts.s3_secret_key;
    extra_opts.local_cache_dir = s3_opts.local_cache_dir;
    extra_opts.local_tmp_dir = s3_opts.local_tmp_dir;

    // --- storage backend + artifact routing -----------------------------
    if (!s3_opts.roots.empty() || !s3_opts.s3_endpoint.empty() ||
        !s3_opts.local_tmp_dir.empty() || !s3_opts.local_cache_dir.empty())
    {
        diskann::StorageConfig cfg;
        for (const auto &spec : s3_opts.roots)
            cfg.mounts.push_back(diskann::parse_mount_spec(spec));
        cfg.s3_endpoint = s3_opts.s3_endpoint;
        cfg.s3_region = s3_opts.s3_region;
        cfg.s3_access_key = s3_opts.s3_access_key;
        cfg.s3_secret_key = s3_opts.s3_secret_key;
        cfg.s3_connect_timeout_ms = s3_opts.s3_connect_timeout_ms;
        cfg.s3_request_timeout_ms = s3_opts.s3_request_timeout_ms;
        cfg.s3_max_retries = s3_opts.s3_max_retries;
        cfg.s3_use_anon_creds = s3_opts.s3_use_anon_creds;
        cfg.local_cache_dir = s3_opts.local_cache_dir;
        cfg.local_tmp_dir = s3_opts.local_tmp_dir;
        diskann::init_global_storage_backend(cfg);
    }

    diskann::index_artifacts_t artifacts;
    artifacts.output_prefix = index_path_prefix;
    artifacts.query_path = query_file;
    artifacts.gt_path = gt_file;
    artifacts.base_path = base_path;
    for (const auto &spec : input_prefix_args)
    {
        auto eq = spec.find('=');
        if (eq == std::string::npos)
        {
            std::cerr << "Invalid --input_prefix '" << spec << "' (expected <artifact=prefix>)" << std::endl;
            return -1;
        }
        std::string name = spec.substr(0, eq), prefix = spec.substr(eq + 1);
        auto a = diskann::artifact_from_name(name);
        if (a == diskann::Artifact::kCount)
        {
            std::cerr << "Unknown artifact name in --input_prefix: '" << name << "'" << std::endl;
            return -1;
        }
        artifacts.set_input(a, prefix);
    }

    try
    {
        if (!query_filters.empty() && label_type == "ushort")
        {
            if (data_type == std::string("float"))
                return search_disk_index<float, float, uint16_t>(
                    metric, artifacts, result_path_prefix, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, extra_opts);
            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t, diskann::float16_t, uint16_t>(
                    metric, artifacts, result_path_prefix, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, extra_opts);
            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t, int8_t, uint16_t>(
                    metric, artifacts, result_path_prefix, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t, uint8_t, uint16_t>(
                    metric, artifacts, result_path_prefix, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, extra_opts);
            else
            {
                std::cerr << "Unsupported data type. Use float or int8 or uint8" << std::endl;
                return -1;
            }
        }
        else {
            if (data_type == std::string("float"))
                if (comp_data_type == std::string("float"))
                    return search_disk_index<float, float>(metric, artifacts,
                                                           result_path_prefix,
                                                           num_threads, K, W, num_nodes_to_cache,
                                                           search_io_limit, Lvec,
                                                           fail_if_recall_below, query_filters,
                                                           use_reorder_data, extra_opts);
                else if (comp_data_type == std::string("uint8"))
                    return search_disk_index<float, uint8_t>(metric, artifacts,
                                                             result_path_prefix,
                                                             num_threads, K, W, num_nodes_to_cache,
                                                             search_io_limit, Lvec,
                                                             fail_if_recall_below, query_filters,
                                                             use_reorder_data, extra_opts);
                else {
                    std::cerr << "Unsupported comp data type. Use float or uint8" << std::endl;
                    return -1;
                }

            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t>(
                    metric, artifacts, result_path_prefix, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, extra_opts);

            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t>(metric, artifacts, result_path_prefix,
                                                 num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                 fail_if_recall_below, query_filters, use_reorder_data,
                                                 extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t>(metric, artifacts, result_path_prefix,
                                                  num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                  fail_if_recall_below, query_filters, use_reorder_data,
                                                  extra_opts);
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
