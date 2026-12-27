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

#include "assign_centers.h"
#include "math_utils.h"
#include "memory_mapper.h"
#include "mem_utils.h"
#include "partition.h"
#include "storage_backend.h"
#include "timer.h"
#include "percentile_stats.h"
#include "rq_gpu_distance.h"

#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/gpu/GpuDistance.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/utils/distances.h>

#include <mkl.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <numeric>
#include <queue>
#include <sstream>
#include <thread>

#ifndef _WINDOWS
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

// ===========================================================================
// Non-template helpers
// ===========================================================================

namespace
{
uint64_t process_cpu_time_ns()
{
#ifndef _WINDOWS
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0)
        throw std::runtime_error("clock_gettime(CLOCK_PROCESS_CPUTIME_ID) failed");
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#else
    return static_cast<uint64_t>(std::clock()) * 1000000000ULL / CLOCKS_PER_SEC;
#endif
}

uint64_t thread_cpu_time_ns()
{
#ifndef _WINDOWS
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
        throw std::runtime_error("clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#else
    return 0;
#endif
}

struct block_counters_t
{
    bool available = false;
    std::string device;
    uint64_t reads = 0, sectors_read = 0, read_ms = 0;
    uint64_t writes = 0, sectors_written = 0, write_ms = 0;
    uint64_t io_ms = 0, weighted_io_ms = 0;
    uint64_t discards = 0, sectors_discarded = 0, discard_ms = 0;
    std::chrono::steady_clock::time_point sampled_at;
};

struct filesystem_cache_counters_t
{
    bool page_cache_available = false;
    double page_cache_resident_percent = 0;
    bool zfs_arc_available = false;
    uint64_t zfs_arc_hits = 0;
    uint64_t zfs_arc_misses = 0;
};

std::string block_device_name(const std::string &device)
{
    const auto slash = device.find_last_of('/');
    return slash == std::string::npos ? device : device.substr(slash + 1);
}

std::optional<double> read_nvme_temperature_celsius(const std::string &device)
{
#ifndef _WINDOWS
    // Namespace names have the form nvme<controller>n<namespace>, optionally
    // followed by p<partition>. The temperature belongs to the controller.
    if (!device.starts_with("nvme"))
        return std::nullopt;
    const size_t namespace_separator = device.find('n', 4);
    if (namespace_separator == std::string::npos)
        return std::nullopt;
    const std::string controller = device.substr(0, namespace_separator);
    const std::filesystem::path controller_root = std::filesystem::path("/sys/class/nvme") / controller;
    // Kernel/sysfs versions expose NVMe hwmon either directly below the
    // controller (nvme3/hwmon5) or below its device directory
    // (nvme3/device/hwmon/hwmon5).
    const std::filesystem::path hwmon_roots[] = {controller_root, controller_root / "device/hwmon"};
    for (const auto &hwmon_root : hwmon_roots)
    {
        std::error_code error;
        for (std::filesystem::directory_iterator it(hwmon_root, error), end; !error && it != end;
             it.increment(error))
        {
            std::ifstream input(it->path() / "temp1_input");
            double millidegrees = 0;
            if (input >> millidegrees)
                return millidegrees / 1000.0;
        }
    }
#endif
    return std::nullopt;
}

bool index_is_on_zfs(const std::string &path)
{
#ifndef _WINDOWS
    struct statfs fs_info{};
    const std::string local_path = diskann::ensure_local_path(path);
    // ZFS_SUPER_MAGIC is not exposed by every libc's magic header.
    constexpr decltype(fs_info.f_type) zfs_super_magic = 0x2fc12fc1;
    return statfs(local_path.c_str(), &fs_info) == 0 && fs_info.f_type == zfs_super_magic;
#else
    (void)path;
    return false;
#endif
}

struct zfs_arc_snapshot_t
{
    bool available = false;
    uint64_t size = 0;
    uint64_t target_size = 0;
    uint64_t max_size = 0;
    uint64_t metadata_size = 0;
    uint64_t demand_data_hits = 0;
    uint64_t demand_data_misses = 0;
    uint64_t demand_metadata_hits = 0;
    uint64_t demand_metadata_misses = 0;
};

zfs_arc_snapshot_t read_zfs_arc_snapshot()
{
    zfs_arc_snapshot_t snapshot;
#ifndef _WINDOWS
    std::ifstream input("/proc/spl/kstat/zfs/arcstats");
    if (!input)
        return snapshot;

    bool found_data_hits = false, found_data_misses = false;
    std::string line;
    while (std::getline(input, line))
    {
        std::istringstream fields(line);
        std::string name;
        uint64_t type = 0, value = 0;
        if (!(fields >> name >> type >> value))
            continue;
        if (name == "size")
            snapshot.size = value;
        else if (name == "c")
            snapshot.target_size = value;
        else if (name == "c_max")
            snapshot.max_size = value;
        else if (name == "metadata_size")
            snapshot.metadata_size = value;
        else if (name == "demand_data_hits")
        {
            snapshot.demand_data_hits = value;
            found_data_hits = true;
        }
        else if (name == "demand_data_misses")
        {
            snapshot.demand_data_misses = value;
            found_data_misses = true;
        }
        else if (name == "demand_metadata_hits")
            snapshot.demand_metadata_hits = value;
        else if (name == "demand_metadata_misses")
            snapshot.demand_metadata_misses = value;
    }
    snapshot.available = found_data_hits && found_data_misses;
#endif
    return snapshot;
}

bool read_zfs_arc_counters(uint64_t &hits, uint64_t &misses)
{
    const zfs_arc_snapshot_t snapshot = read_zfs_arc_snapshot();
    hits = snapshot.demand_data_hits;
    misses = snapshot.demand_data_misses;
    return snapshot.available;
}

filesystem_cache_counters_t read_filesystem_cache_counters(const std::string &index_file)
{
    filesystem_cache_counters_t counters;
    const float resident_ratio = diskann::cached_pages_percentage(index_file);
    if (resident_ratio >= 0)
    {
        counters.page_cache_available = true;
        counters.page_cache_resident_percent = 100.0 * resident_ratio;
    }
    if (index_is_on_zfs(index_file))
        counters.zfs_arc_available = read_zfs_arc_counters(counters.zfs_arc_hits, counters.zfs_arc_misses);
    return counters;
}

block_counters_t read_block_counters(const std::string &configured_device)
{
    block_counters_t counters;
    if (configured_device.empty())
        return counters;
#ifndef _WINDOWS
    counters.device = block_device_name(configured_device);
    std::ifstream input("/sys/class/block/" + counters.device + "/stat");
    if (!input)
        throw std::runtime_error("Cannot read block statistics for device '" + counters.device + "'");

    std::vector<uint64_t> fields;
    uint64_t value = 0;
    while (input >> value)
        fields.push_back(value);
    counters.sampled_at = std::chrono::steady_clock::now();
    if (fields.size() < 11)
        throw std::runtime_error("Unexpected /sys/class/block/" + counters.device + "/stat format");

    counters.reads = fields[0];
    counters.sectors_read = fields[2];
    counters.read_ms = fields[3];
    counters.writes = fields[4];
    counters.sectors_written = fields[6];
    counters.write_ms = fields[7];
    counters.io_ms = fields[9];
    counters.weighted_io_ms = fields[10];
    if (fields.size() >= 15)
    {
        counters.discards = fields[11];
        counters.sectors_discarded = fields[13];
        counters.discard_ms = fields[14];
    }
    counters.available = true;
#else
    throw std::runtime_error("--iostat_device is supported only on Linux");
#endif
    return counters;
}

uint64_t counter_delta(const char *name, uint64_t after, uint64_t before)
{
    if (after >= before)
        return after - before;

    // Some Linux block-stat counters are 32-bit and wrap during long-running
    // benchmarks even though we store their sampled values in uint64_t.
    constexpr uint64_t uint32_modulus = uint64_t{1} << 32;
    if (before < uint32_modulus && after < uint32_modulus)
        return uint32_modulus - before + after;

    throw std::runtime_error("Block-device counter decreased during benchmark: " + std::string(name) + " before=" +
                             std::to_string(before) + " after=" + std::to_string(after));
}

block_io_stats_t calculate_block_io_stats(const block_counters_t &before, const block_counters_t &after,
                                          double elapsed_seconds, uint64_t query_count, uint64_t logical_read_bytes)
{
    block_io_stats_t stats;
    if (!before.available || !after.available)
        return stats;
    stats.available = true;
    stats.device = after.device;
    stats.sampling_seconds = elapsed_seconds;
    stats.reads = counter_delta("reads", after.reads, before.reads);
    stats.sectors_read = counter_delta("sectors_read", after.sectors_read, before.sectors_read);
    stats.read_ms = counter_delta("read_ms", after.read_ms, before.read_ms);
    stats.writes = counter_delta("writes", after.writes, before.writes);
    stats.sectors_written = counter_delta("sectors_written", after.sectors_written, before.sectors_written);
    stats.write_ms = counter_delta("write_ms", after.write_ms, before.write_ms);
    stats.discards = counter_delta("discards", after.discards, before.discards);
    stats.sectors_discarded = counter_delta("sectors_discarded", after.sectors_discarded, before.sectors_discarded);
    stats.discard_ms = counter_delta("discard_ms", after.discard_ms, before.discard_ms);
    stats.io_ms = counter_delta("io_ms", after.io_ms, before.io_ms);
    stats.weighted_io_ms = counter_delta("weighted_io_ms", after.weighted_io_ms, before.weighted_io_ms);

    constexpr double sector_bytes = 512.0; // Linux block-stat sectors are always 512 bytes.
    const double physical_read_bytes = stats.sectors_read * sector_bytes;
    stats.reads_per_second = elapsed_seconds > 0 ? stats.reads / elapsed_seconds : 0;
    stats.read_mib_per_second = elapsed_seconds > 0 ? physical_read_bytes / (1024.0 * 1024.0) / elapsed_seconds : 0;
    stats.read_await_ms = stats.reads > 0 ? static_cast<double>(stats.read_ms) / stats.reads : 0;
    stats.average_read_kib = stats.reads > 0 ? physical_read_bytes / 1024.0 / stats.reads : 0;
    stats.average_queue_depth = elapsed_seconds > 0 ? stats.weighted_io_ms / (elapsed_seconds * 1000.0) : 0;
    stats.utilization_percent = elapsed_seconds > 0 ? 100.0 * stats.io_ms / (elapsed_seconds * 1000.0) : 0;
    stats.physical_read_kib_per_query = query_count > 0 ? physical_read_bytes / 1024.0 / query_count : 0;
    stats.logical_read_kib_per_query = query_count > 0 ? logical_read_bytes / 1024.0 / query_count : 0;
    stats.read_amplification = logical_read_bytes > 0 ? physical_read_bytes / logical_read_bytes : 0;
    return stats;
}

filesystem_cache_stats_t calculate_filesystem_cache_stats(const filesystem_cache_counters_t &before,
                                                           const filesystem_cache_counters_t &after)
{
    filesystem_cache_stats_t stats;
    if (before.page_cache_available && after.page_cache_available)
    {
        stats.page_cache_available = true;
        stats.page_cache_resident_before_percent = before.page_cache_resident_percent;
        stats.page_cache_resident_after_percent = after.page_cache_resident_percent;
    }
    if (before.zfs_arc_available && after.zfs_arc_available && after.zfs_arc_hits >= before.zfs_arc_hits &&
        after.zfs_arc_misses >= before.zfs_arc_misses)
    {
        stats.zfs_arc_available = true;
        stats.zfs_arc_hits = after.zfs_arc_hits - before.zfs_arc_hits;
        stats.zfs_arc_misses = after.zfs_arc_misses - before.zfs_arc_misses;
        const uint64_t accesses = stats.zfs_arc_hits + stats.zfs_arc_misses;
        stats.zfs_arc_hit_percent = accesses > 0 ? 100.0 * stats.zfs_arc_hits / accesses : 0;
    }
    return stats;
}
} // namespace

void prepare_index_page_cache(const std::string &disk_index_file, const search_disk_extra_opts &opts)
{
    diskann::drop_page_cache(disk_index_file);
    if (opts.use_os_page_cache)
    {
        diskann::load_pages(disk_index_file, opts.os_page_cache_loading_rate);
        auto cached_ratio = diskann::cached_pages_percentage(disk_index_file);
        diskann::cerr << "after load cache: index file cached_pages_ratio=" << cached_ratio << std::endl;
    }
}

namespace
{
metric_variation_t summarize_metric(const std::vector<search_result_t> &runs,
                                    const std::function<double(const search_result_t &)> &value_of)
{
    metric_variation_t summary;
    std::vector<double> values;
    values.reserve(runs.size());
    for (const auto &run : runs)
        values.push_back(value_of(run));

    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    summary.min = values.front();
    summary.max = values.back();
    summary.median = n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
    summary.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(n);

    if (n > 1)
    {
        double squared_error = 0;
        for (double value : values)
            squared_error += (value - summary.mean) * (value - summary.mean);
        summary.variance = squared_error / static_cast<double>(n - 1);
        summary.stddev = std::sqrt(summary.variance);
    }
    summary.cv_percent = summary.mean != 0 ? 100.0 * summary.stddev / std::abs(summary.mean) : 0;
    return summary;
}

template <typename T> distribution_stats_t summarize_distribution(std::vector<T> values)
{
    distribution_stats_t result;
    if (values.empty())
        return result;

    std::sort(values.begin(), values.end());
    result.count = values.size();
    result.min = static_cast<double>(values.front());
    result.max = static_cast<double>(values.back());
    result.mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    const auto nearest_rank = [&values](double percentile)
    {
        const size_t rank = std::max<size_t>(1, static_cast<size_t>(std::ceil(percentile * values.size())));
        return static_cast<double>(values[std::min(rank, values.size()) - 1]);
    };
    result.p50 = nearest_rank(0.50);
    result.p95 = nearest_rank(0.95);
    result.p99 = nearest_rank(0.99);
    return result;
}

template <typename Getter>
distribution_stats_t summarize_queries(const diskann::QueryStats *stats, size_t count, Getter value_of)
{
    std::vector<double> values;
    values.reserve(count);
    for (size_t i = 0; i < count; ++i)
        values.push_back(static_cast<double>(value_of(stats[i])));
    return summarize_distribution(std::move(values));
}

} // namespace

search_result_t aggregate_run_results(const std::string &aggr, std::list<search_result_t> &run_results)
{
    if (run_results.empty())
        throw std::runtime_error("Cannot aggregate an empty run set");
    if (aggr == "drop_minmax_avg_rest" && run_results.size() < 3)
        throw std::runtime_error("For drop_minmax_avg_rest strategy at least 3 runs should be available!");

    std::vector<search_result_t> selected(run_results.begin(), run_results.end());
    if (aggr == "drop_minmax_avg_rest")
    {
        std::sort(selected.begin(), selected.end(),
                  [](const search_result_t &a, const search_result_t &b) { return a.qps < b.qps; });
        selected.erase(selected.begin());
        selected.pop_back();
    }
    else if (aggr == "min")
    {
        auto min_it = std::min_element(selected.begin(), selected.end(),
                                       [](const search_result_t &a, const search_result_t &b) { return a.qps < b.qps; });
        selected = {*min_it};
    }
    else if (aggr != "avg")
    {
        throw std::runtime_error("Unknown aggregation strategy: " + aggr);
    }

    search_result_t result;
    const double count = static_cast<double>(selected.size());
    result.runs = selected.size();
    result.block_io.available = !selected.empty() && selected.front().block_io.available;
    result.block_io.temperature_available =
        !selected.empty() && selected.front().block_io.temperature_available;
    result.filesystem_cache.page_cache_available =
        !selected.empty() && selected.front().filesystem_cache.page_cache_available;
    result.filesystem_cache.zfs_arc_available =
        !selected.empty() && selected.front().filesystem_cache.zfs_arc_available;
    if (result.block_io.available)
        result.block_io.device = selected.front().block_io.device;

    for (const auto &res : selected)
    {
        result.query_count += res.query_count;
        result.elapsed_seconds += res.elapsed_seconds;
        result.qps += res.qps / count;
        result.recall += res.recall / count;
        result.mean_latency += res.mean_latency / count;
        result.mean_ios += res.mean_ios / count;
        result.mean_cpu_us += res.mean_cpu_us / count;
        result.mean_cache_hits += res.mean_cache_hits / count;
        result.max_vector_inflight = std::max(result.max_vector_inflight, res.max_vector_inflight);
        result.graph_ios += res.graph_ios;
        result.vector_ios += res.vector_ios;
        result.graph_hops += res.graph_hops;
        result.distance_comparisons += res.distance_comparisons;
        result.block_point_neighbor_entries_pruned += res.block_point_neighbor_entries_pruned;
        result.async_scheduler.graph_requests += res.async_scheduler.graph_requests;
        result.async_scheduler.vector_requests += res.async_scheduler.vector_requests;
        result.async_scheduler.vector_candidates += res.async_scheduler.vector_candidates;
        result.async_scheduler.vector_blocks_coalesced += res.async_scheduler.vector_blocks_coalesced;
        result.async_scheduler.vector_final_wait_us_total += res.async_scheduler.vector_final_wait_us_total;
        result.async_scheduler.graph_service_us_total += res.async_scheduler.graph_service_us_total;
        result.async_scheduler.vector_service_us_total += res.async_scheduler.vector_service_us_total;
        result.async_scheduler.graph_completion_rounds += res.async_scheduler.graph_completion_rounds;
        result.async_scheduler.graph_completions_reaped += res.async_scheduler.graph_completions_reaped;
        result.stages.query_prepare_work_us += res.stages.query_prepare_work_us;
        result.stages.distance_compute_work_us += res.stages.distance_compute_work_us;
        result.stages.graph_io_wait_work_us += res.stages.graph_io_wait_work_us;
        result.stages.full_vector_distance_work_us += res.stages.full_vector_distance_work_us;
        result.stages.other_work_us += res.stages.other_work_us;
        result.logical_read_kib_per_query += res.logical_read_kib_per_query / count;
        result.starters_diversification += (res.starters_diversification + 1.0) / count;
        result.cpu.process_cpu_seconds += res.cpu.process_cpu_seconds;
        result.block_io.available = result.block_io.available && res.block_io.available &&
                                    res.block_io.device == result.block_io.device;
        result.block_io.reads += res.block_io.reads;
        result.block_io.sectors_read += res.block_io.sectors_read;
        result.block_io.read_ms += res.block_io.read_ms;
        result.block_io.writes += res.block_io.writes;
        result.block_io.sectors_written += res.block_io.sectors_written;
        result.block_io.write_ms += res.block_io.write_ms;
        result.block_io.discards += res.block_io.discards;
        result.block_io.sectors_discarded += res.block_io.sectors_discarded;
        result.block_io.discard_ms += res.block_io.discard_ms;
        result.block_io.io_ms += res.block_io.io_ms;
        result.block_io.weighted_io_ms += res.block_io.weighted_io_ms;
        result.block_io.sampling_seconds += res.block_io.sampling_seconds;
        result.block_io.temperature_available =
            result.block_io.temperature_available && res.block_io.temperature_available;
        result.block_io.temperature_before_celsius += res.block_io.temperature_before_celsius / count;
        result.block_io.temperature_after_celsius += res.block_io.temperature_after_celsius / count;
        result.filesystem_cache.page_cache_available =
            result.filesystem_cache.page_cache_available && res.filesystem_cache.page_cache_available;
        result.filesystem_cache.page_cache_resident_before_percent +=
            res.filesystem_cache.page_cache_resident_before_percent / count;
        result.filesystem_cache.page_cache_resident_after_percent +=
            res.filesystem_cache.page_cache_resident_after_percent / count;
        result.filesystem_cache.zfs_arc_available =
            result.filesystem_cache.zfs_arc_available && res.filesystem_cache.zfs_arc_available;
        result.filesystem_cache.zfs_arc_hits += res.filesystem_cache.zfs_arc_hits;
        result.filesystem_cache.zfs_arc_misses += res.filesystem_cache.zfs_arc_misses;
        result.pipeline.precompute_wall_us += res.pipeline.precompute_wall_us;
        result.pipeline.producer_blocked_us += res.pipeline.producer_blocked_us;
        result.pipeline.consumer_idle_us += res.pipeline.consumer_idle_us;
        result.pipeline.precompute_thread_cpu_us += res.pipeline.precompute_thread_cpu_us;
        result.pipeline.batches += res.pipeline.batches;
        result.pipeline.queries += res.pipeline.queries;
        for (const auto &[size, batches] : res.pipeline.batch_size_histogram)
            result.pipeline.batch_size_histogram[size] += batches;
        result.pipeline.peak_occupied_slots =
            std::max(result.pipeline.peak_occupied_slots, res.pipeline.peak_occupied_slots);
        result.pipeline.slot_wait_us += res.pipeline.slot_wait_us;
        result.pipeline.queue_us += res.pipeline.queue_us;
        result.pipeline.batch_latency_us += res.pipeline.batch_latency_us;
    }

    result.cpu.cpu_us_per_query =
        result.query_count > 0 ? result.cpu.process_cpu_seconds * 1e6 / result.query_count : 0;
    result.cpu.average_cores =
        result.elapsed_seconds > 0 ? result.cpu.process_cpu_seconds / result.elapsed_seconds : 0;
    if (result.filesystem_cache.zfs_arc_available)
    {
        const uint64_t accesses =
            result.filesystem_cache.zfs_arc_hits + result.filesystem_cache.zfs_arc_misses;
        result.filesystem_cache.zfs_arc_hit_percent =
            accesses > 0 ? 100.0 * result.filesystem_cache.zfs_arc_hits / accesses : 0;
    }
    if (result.block_io.available)
    {
        const bool temperature_available = result.block_io.temperature_available;
        const double temperature_before_celsius = result.block_io.temperature_before_celsius;
        const double temperature_after_celsius = result.block_io.temperature_after_celsius;
        block_counters_t zero;
        zero.available = true;
        zero.device = result.block_io.device;
        block_counters_t totals = zero;
        totals.reads = result.block_io.reads;
        totals.sectors_read = result.block_io.sectors_read;
        totals.read_ms = result.block_io.read_ms;
        totals.writes = result.block_io.writes;
        totals.sectors_written = result.block_io.sectors_written;
        totals.write_ms = result.block_io.write_ms;
        totals.discards = result.block_io.discards;
        totals.sectors_discarded = result.block_io.sectors_discarded;
        totals.discard_ms = result.block_io.discard_ms;
        totals.io_ms = result.block_io.io_ms;
        totals.weighted_io_ms = result.block_io.weighted_io_ms;
        const uint64_t logical_bytes =
            static_cast<uint64_t>(result.logical_read_kib_per_query * 1024.0 * result.query_count);
        result.block_io = calculate_block_io_stats(zero, totals, result.block_io.sampling_seconds,
                                                   result.query_count, logical_bytes);
        result.block_io.temperature_available = temperature_available;
        result.block_io.temperature_before_celsius = temperature_before_celsius;
        result.block_io.temperature_after_celsius = temperature_after_celsius;
    }

    auto &v = result.variation;
    v.qps = summarize_metric(selected, [](const search_result_t &r) { return r.qps; });
    v.recall = summarize_metric(selected, [](const search_result_t &r) { return r.recall; });
    v.mean_latency = summarize_metric(selected, [](const search_result_t &r) { return r.mean_latency; });
    v.mean_ios = summarize_metric(selected, [](const search_result_t &r) { return r.mean_ios; });
    v.mean_cpu_us = summarize_metric(selected, [](const search_result_t &r) { return r.mean_cpu_us; });
    v.mean_cache_hits = summarize_metric(selected, [](const search_result_t &r) { return r.mean_cache_hits; });
    v.query_prepare_work_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.stages.query_prepare_work_us; });
    v.distance_compute_work_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.stages.distance_compute_work_us; });
    v.distance_comparisons_per_query = summarize_metric(selected, [](const search_result_t &r) {
        return r.query_count > 0 ? static_cast<double>(r.distance_comparisons) / r.query_count : 0.0;
    });
    v.graph_io_wait_work_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.stages.graph_io_wait_work_us; });
    v.full_vector_distance_work_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.stages.full_vector_distance_work_us; });
    v.other_work_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.stages.other_work_us; });
    v.logical_read_kib_per_query =
        summarize_metric(selected, [](const search_result_t &r) { return r.logical_read_kib_per_query; });
    v.process_cpu_seconds =
        summarize_metric(selected, [](const search_result_t &r) { return r.cpu.process_cpu_seconds; });
    v.cpu_us_per_query = summarize_metric(selected, [](const search_result_t &r) { return r.cpu.cpu_us_per_query; });
    v.average_cores = summarize_metric(selected, [](const search_result_t &r) { return r.cpu.average_cores; });
    v.physical_read_kib_per_query =
        summarize_metric(selected, [](const search_result_t &r) { return r.block_io.physical_read_kib_per_query; });
    v.read_amplification =
        summarize_metric(selected, [](const search_result_t &r) { return r.block_io.read_amplification; });
    v.reads_per_second = summarize_metric(selected, [](const search_result_t &r) { return r.block_io.reads_per_second; });
    v.read_mib_per_second =
        summarize_metric(selected, [](const search_result_t &r) { return r.block_io.read_mib_per_second; });
    v.read_await_ms = summarize_metric(selected, [](const search_result_t &r) { return r.block_io.read_await_ms; });
    v.average_read_kib = summarize_metric(selected, [](const search_result_t &r) { return r.block_io.average_read_kib; });
    v.average_queue_depth =
        summarize_metric(selected, [](const search_result_t &r) { return r.block_io.average_queue_depth; });
    v.utilization_percent =
        summarize_metric(selected, [](const search_result_t &r) { return r.block_io.utilization_percent; });
    v.temperature_before_celsius = summarize_metric(
        selected, [](const search_result_t &r) { return r.block_io.temperature_before_celsius; });
    v.temperature_after_celsius = summarize_metric(
        selected, [](const search_result_t &r) { return r.block_io.temperature_after_celsius; });
    v.page_cache_resident_before_percent = summarize_metric(
        selected, [](const search_result_t &r) { return r.filesystem_cache.page_cache_resident_before_percent; });
    v.page_cache_resident_after_percent = summarize_metric(
        selected, [](const search_result_t &r) { return r.filesystem_cache.page_cache_resident_after_percent; });
    v.zfs_arc_hit_percent = summarize_metric(
        selected, [](const search_result_t &r) { return r.filesystem_cache.zfs_arc_hit_percent; });
    v.starters_diversification =
        summarize_metric(selected, [](const search_result_t &r) { return r.starters_diversification; });
    v.precompute_wall_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.pipeline.precompute_wall_us; });
    v.producer_blocked_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.pipeline.producer_blocked_us; });
    v.consumer_idle_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.pipeline.consumer_idle_us; });
    v.precompute_thread_cpu_us =
        summarize_metric(selected, [](const search_result_t &r) { return r.pipeline.precompute_thread_cpu_us; });
    return result;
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
    using Clock = std::chrono::steady_clock;
    struct AdaptiveSlot
    {
        enum State { Free, Filling, Computing, Ready } state = Free;
        size_t size = 0;
        Clock::time_point picked_up;
        double compute_us = 0;
        std::condition_variable ready;
    };

    static double micros(Clock::duration duration)
    {
        return std::chrono::duration<double, std::micro>(duration).count();
    }

  public:
    BatchedSearch(faiss::IndexFlatCodes *storage, starters_t &&starters, const search_disk_extra_opts &opts,
                  const T *query, size_t query_num, size_t dim, diskann::QueryStats *stats,
                  std::vector<diskann::ReadCallMetrics> *read_call_metrics,
                  const diskann::cluster_assignment_view *block_point_centers)
        : opts_(opts), batch_size_(opts.batch_size), query_(query), query_num_(query_num), query_dim_(dim),
          stats_(stats), read_call_metrics_(read_call_metrics), block_point_centers_(block_point_centers),
          max_lut_slots_(opts.slot_count()), slot_queries_remaining_(max_lut_slots_),
          adaptive_slots_(opts.batch_mode == "adaptive" ? max_lut_slots_ : 0)
    {
        const size_t rows = max_lut_slots_ * batch_size_;
        const auto elements = [rows](size_t stride) {
            if (stride > std::numeric_limits<size_t>::max() / rows)
                throw std::length_error("Batch slot buffer size overflow");
            return rows * stride;
        };
        if (!adaptive_slots_.empty())
        {
            // Convert/copy only admitted queries, inside their latency window.
            query_float_guard_ = std::make_unique<float[]>(elements(dim));
            query_float_ = query_float_guard_.get();
        }
        else if constexpr (std::is_same_v<float, T>)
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
            lut_slots_.resize(elements(NCb_));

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

            // GPU accumulation is worthwhile for the hundreds or thousands
            // of neighbors collected from a whole disk block. CPU mode leaves
            // rq_gpu_distance_ null, which makes PQFlashIndex always use its
            // CPU LUT path. Retain a device copy of every in-flight query LUT
            // for either GPU LUT precomputation or CPU LUT precomputation.
            if (opts.calc_dist_from_block_points && opts.calc_dist_from_block_points_impl != "cpu" &&
                opts.unpack_faiss_codes)
            {
                if (device_ == -1)
                    device_ = init_gpu(opts.faiss_gpu_pinned_mem_gb, opts.faiss_gpu_temp_mem_gb);

                diskann::RqGpuDistance::Implementation implementation;
                if (opts.calc_dist_from_block_points_impl == "gpu_direct")
                    implementation = diskann::RqGpuDistance::Implementation::direct;
                else if (opts.calc_dist_from_block_points_impl == "gpu_batched")
                    implementation = diskann::RqGpuDistance::Implementation::batched;
                else if (opts.calc_dist_from_block_points_impl == "gpu_auto")
                    implementation = diskann::RqGpuDistance::Implementation::auto_select;
                else
                    throw diskann::ANNException("Unsupported calc_dist_from_block_points_impl value: " +
                                                   opts.calc_dist_from_block_points_impl, -1);

                const uint32_t lut_stride = uint32_t{1} << iaq->aq->nbits[0];
                rq_gpu_distance_ = diskann::RqGpuDistance::create(
                    device_, static_cast<uint32_t>(iaq->aq->M), lut_stride,
                    iaq->aq->norm_min, iaq->aq->norm_max,
                    static_cast<uint32_t>(std::max(1, omp_get_max_threads())),
                    /*initial_vectors=*/4096, implementation);
                const size_t lut_count = lut_slots_.size();
                cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&rq_device_luts_),
                                               lut_count * sizeof(float));
                if (error != cudaSuccess)
                    throw diskann::ANNException("Failed to allocate GPU RQ LUTs: code " +
                                                   std::to_string(error), -1);
            }
        }

        // Compute one nearest-center row wide enough for both starter
        // selection and block-point filtering. Each consumer receives the
        // prefix it requested.
        if (starters.vecs_num > 0)
        {
            starters_topk_ = static_cast<uint32_t>(starters.k);
            centers_topk_ = std::max(starters_topk_, opts.block_points_query_centers_topk);
            if (centers_topk_ > starters.vecs_num)
                throw diskann::ANNException("Requested center top-k exceeds the number of starter centers", -1);
            starter_idxs_slots_.resize(elements(centers_topk_));
            starter_dists_slots_.resize(elements(centers_topk_));

            if (starters.dim != query_dim_)
            {
                throw diskann::ANNException("Starters dim and query dim does not match", -1);
            }
            compute_starters_ = true;
            starters_num_ = starters.vecs_num;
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
        // Destroy stream users before releasing their LUT storage.
        rq_gpu_distance_.reset();
        if (rq_device_luts_)
            cudaFree(rq_device_luts_);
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
        const size_t offset = precomp_slot * batch_size_ * NCb_;
        float *precomp_buf = lut_slots_.data() + offset;

        diskann::Timer wall_timer;
        precompute_func_(i0, i1, precomp_buf);
        if (rq_device_luts_)
        {
            const size_t count = (i1 - i0) * NCb_;
            float *device_lut = rq_device_luts_ + offset;
            // Keep LUT publication ordered on FAISS's stream and independent
            // of the per-worker CUDA-graph streams used by RQ accumulation.
            cudaStream_t stream = gpu_res_.getDefaultStream(device_);
            cudaError_t error = cudaMemcpyAsync(device_lut, precomp_buf, count * sizeof(float),
                                                cudaMemcpyHostToDevice, stream);
            if (error == cudaSuccess)
                error = cudaStreamSynchronize(stream);
            if (error != cudaSuccess)
                throw diskann::ANNException("Failed to retain RQ LUT on GPU: code " +
                                               std::to_string(error), -1);
        }
        pipeline_stats_.precompute_wall_us += wall_timer.elapsed();
    }

    void compute_starters_for_range(size_t i0, size_t i1, int precomp_slot)
    {
        diskann::Timer cpu_timer;
        const size_t offset = precomp_slot * batch_size_ * centers_topk_;
        auto *dists = starter_dists_slots_.data() + offset;
        auto *ids = starter_idxs_slots_.data() + offset;
        if (starters_on_dev_ptr_)
        {
            faiss::gpu::GpuDistanceParams args;
            args.metric = faiss::MetricType::METRIC_L2;

            args.k = centers_topk_;
            args.dims = query_dim_;
            args.vectors = starters_on_dev_ptr_;
            args.numVectors = starters_num_;
            args.queries = query_float_ + i0 * query_dim_;
            args.numQueries = i1 - i0;
            args.outDistances = dists;
            args.outIndices = ids;

            args.device = device_;

            faiss::gpu::bfKnn(&gpu_res_, args);
        }
        else
        {
            // CPU path: brute-force L2 k-NN of the query batch against the
            // starter vectors with faiss::knn_L2sqr.
            faiss::knn_L2sqr(query_float_ + i0 * query_dim_, starters_on_cpu_ptr_.get(), query_dim_,
                            /*nq=*/i1 - i0, /*nb=*/starters_num_, centers_topk_,
                            dists, ids);
        }

        pipeline_stats_.precompute_wall_us += cpu_timer.elapsed();
    }

    // Caller holds free_slots_access_ and has waited for a free buffer.
    int take_free_slot()
    {
        const int id = free_precomp_slots_.front();
        free_precomp_slots_.pop();
        pipeline_stats_.peak_occupied_slots = std::max(pipeline_stats_.peak_occupied_slots,
                                                       max_lut_slots_ - free_precomp_slots_.size());
        return id;
    }

    int acquire_slot()
    {
        diskann::Timer wait_timer;
        std::unique_lock lk(free_slots_access_);
        free_precom_slots_cond_.wait(lk, [this] { return !free_precomp_slots_.empty(); });
        pipeline_stats_.producer_blocked_us += wait_timer.elapsed();
        return take_free_slot();
    }

    void precompute_batch(size_t i0, size_t i1, int slot)
    {
        if (precompute_lut_)
            compute_lut_for_range(i0, i1, slot);
        if (compute_starters_)
            compute_starters_for_range(i0, i1, slot);
        ++pipeline_stats_.batches;
        pipeline_stats_.queries += i1 - i0;
        ++pipeline_stats_.batch_size_histogram[i1 - i0];
        if (slot >= 0)
        {
            assert(slot_queries_remaining_[slot].load(std::memory_order_relaxed) == 0);
            slot_queries_remaining_[slot].store(i1 - i0, std::memory_order_release);
        }
    }

    void precomp_thread_func()
    {
        const uint64_t cpu_start_ns = thread_cpu_time_ns();
        for (size_t i0 = 0; i0 < query_num_; i0 += batch_size_)
        {
            size_t i1 = std::min(i0 + batch_size_, query_num_);

            const int precomp_slot = (precompute_lut_ || compute_starters_) ? acquire_slot() : -1;
            precompute_batch(i0, i1, precomp_slot);
            {
                std::lock_guard lg(search_queue_access_);
                search_queue_.push({i0, i1, i0, precomp_slot});
            }
            search_queue_cond_.notify_all();
        }
        {
            std::lock_guard lg(search_queue_access_);
            search_queue_.push({0, 0, 0, -1});
        }
        search_queue_cond_.notify_all();
        pipeline_stats_.precompute_thread_cpu_us = (thread_cpu_time_ns() - cpu_start_ns) / 1000.0;
    }

    template <typename SearchOne> void search_prefetched(const SearchOne &search_one)
    {
        std::thread precomp_thread(&BatchedSearch::precomp_thread_func, this);

        // Keep one OpenMP team alive for the whole search. Workers pull
        // individual queries from prepared batches, so they can continue into
        // the next batch without draining the search and I/O pipelines at an
        // implicit barrier. The final worker using a slot returns it to the
        // producer.
#pragma omp parallel
        {
            while (true)
            {
                size_t i = 0;
                size_t batch_i0 = 0;
                int precomp_slot = -1;
                bool stop = false;
                {
                    diskann::Timer wait_timer;
                    std::unique_lock lk(search_queue_access_);
                    search_queue_cond_.wait(lk, [this] { return !search_queue_.empty(); });

                    auto &batch = search_queue_.front();
                    const size_t i1 = std::get<1>(batch);
                    if (std::get<0>(batch) == 0 && i1 == 0)
                    {
                        // Leave the sentinel in place for the other workers.
                        stop = true;
                    }
                    else
                    {
                        batch_i0 = std::get<0>(batch);
                        i = std::get<2>(batch)++;
                        precomp_slot = std::get<3>(batch);
                        if (std::get<2>(batch) == i1)
                            search_queue_.pop();
                    }

                    // Serialized by search_queue_access_. This is now the sum
                    // of idle time across all persistent search workers.
                    pipeline_stats_.consumer_idle_us += wait_timer.elapsed();
                }
                if (stop)
                    break;

                search_one(i, precomp_slot < 0 ? 0 : precomp_slot * batch_size_ + (i - batch_i0));
                release_slot_after_query(precomp_slot);
            }
        }
        precomp_thread.join();
        search_queue_.pop(); // discard sentinel before the next warmup pass
    }

    // The slot mutex serializes appends with pickup. There is at most one
    // partially filled writable slot; full ones remain eligible for pickup.
    size_t submit_and_wait(size_t i, Clock::time_point admitted)
    {
        std::unique_lock lk(free_slots_access_);
        free_precom_slots_cond_.wait(lk, [this] { return filling_slot_ >= 0 || !free_precomp_slots_.empty(); });
        stats_[i].precompute_wait_us = micros(Clock::now() - admitted);
        if (filling_slot_ < 0)
        {
            filling_slot_ = take_free_slot();
            auto &slot = adaptive_slots_[filling_slot_];
            assert(slot.state == AdaptiveSlot::Free);
            slot.state = AdaptiveSlot::Filling;
            slot.size = 0;
        }
        auto &slot = adaptive_slots_[filling_slot_];
        const size_t row = filling_slot_ * batch_size_ + slot.size++;
        std::copy_n(query_ + i * query_dim_, query_dim_, query_float_guard_.get() + row * query_dim_);
        if (slot.size == batch_size_)
            filling_slot_ = -1;
        const auto submitted = Clock::now();
        if (slot.size == 1)
            pending_cond_.notify_one();
        slot.ready.wait(lk, [&slot] { return slot.state == AdaptiveSlot::Ready; });
        // Our outstanding reference keeps the published slot immutable.
        lk.unlock();
        stats_[i].search_wait_us = micros(Clock::now() - submitted);
        stats_[i].precompute_queue_us = micros(slot.picked_up - submitted);
        stats_[i].batch_precompute_us = slot.compute_us;
        return row;
    }

    void adaptive_precomp_thread()
    {
        const uint64_t cpu_start_ns = thread_cpu_time_ns();
        int cursor = 0;
        for (size_t processed = 0; processed < query_num_;)
        {
            const auto waiting = Clock::now();
            std::unique_lock lk(free_slots_access_);
            pending_cond_.wait(lk, [&] {
                for (int n = 0; n < max_lut_slots_; ++n)
                {
                    if (adaptive_slots_[cursor].state == AdaptiveSlot::Filling)
                        return true;
                    cursor = (cursor + 1) % max_lut_slots_;
                }
                return false;
            });
            const int id = cursor;
            cursor = (cursor + 1) % max_lut_slots_;
            if (filling_slot_ == id)
                filling_slot_ = -1;
            auto &slot = adaptive_slots_[id];
            slot.state = AdaptiveSlot::Computing;
            slot.picked_up = Clock::now();
            pipeline_stats_.producer_blocked_us += micros(slot.picked_up - waiting);
            lk.unlock();

            const size_t first = id * batch_size_;
            precompute_batch(first, first + slot.size, id);
            processed += slot.size;
            const auto computed = Clock::now();

            lk.lock();
            slot.compute_us = micros(computed - slot.picked_up);
            slot.state = AdaptiveSlot::Ready;
            lk.unlock();
            slot.ready.notify_all();
        }
        pipeline_stats_.precompute_thread_cpu_us = (thread_cpu_time_ns() - cpu_start_ns) / 1000.0;
    }

    void search(diskann::PQFlashIndex<T, CT, LabelT> *flash_index, uint32_t L, uint32_t SL, const uint32_t recall_at,
                uint32_t optimized_beamwidth, std::vector<float> &query_result_dists,
                std::vector<uint64_t> &query_result_ids_64, const bool use_reorder_data)
    {
        pipeline_stats_ = {};
        auto search_one = [&](size_t i, size_t row) {
            diskann::search_extra_args args{};
            if (precompute_lut_)
                args.LUT = std::span(lut_slots_.data() + row * NCb_, NCb_);
            if (rq_gpu_distance_)
            {
                args.rq_gpu_distance = rq_gpu_distance_.get();
                args.rq_device_lut = rq_device_luts_ + row * NCb_;
            }
            if (compute_starters_)
            {
                const size_t center_row = row * centers_topk_;
                auto *ids = starter_idxs_slots_.data() + center_row;
                args.centr_idxs = std::span(ids, starters_topk_);
                args.centr_dists = std::span(starter_dists_slots_.data() + center_row, starters_topk_);
                if (block_point_centers_)
                    args.block_point_centr_idxs = std::span(ids, opts_.block_points_query_centers_topk);
                args.starters_max_degree = opts_.starters_degree;
            }
            args.local_cache_max_size = opts_.local_cache_max_size;
            args.calc_dist_from_block_points = opts_.calc_dist_from_block_points;
            args.block_points_distance_threshold_multiplier = opts_.block_points_distance_threshold_multiplier;
            args.block_points_distance_threshold_quantile = opts_.block_points_distance_threshold_quantile;
            if (block_point_centers_)
            {
                args.block_point_centers = block_point_centers_->data();
                args.block_point_centers_stride = block_point_centers_->stored_topk();
                args.block_point_centers_topk = opts_.block_points_base_centers_topk;
            }
            args.use_all_cached_orig_vecs = opts_.use_all_cached_orig_vecs;
            args.cache_block_points = opts_.cache_block_points;
            args.async_vector_candidate_policy = opts_.async_vector_candidate_policy;
            args.async_io_queue_depth = opts_.async_io_queue_depth;
            args.async_use_page_cache = opts_.use_os_page_cache;
            args.async_monolithic_io = opts_.async_monolithic_io;
            args.SL = SL;

            if (read_call_metrics_ != nullptr)
                stats_[i].read_call_metrics = &(*read_call_metrics_)[omp_get_thread_num()];
            flash_index->faiss_cached_beam_search(
                query_ + (i * query_dim_), recall_at, L, query_result_ids_64.data() + (i * recall_at),
                query_result_dists.data() + (i * recall_at), optimized_beamwidth, stats_ + i, args);
        };
        if (adaptive_slots_.empty())
            return search_prefetched(search_one);

        std::thread precomp_thread(&BatchedSearch::adaptive_precomp_thread, this);
        // Like the baseline, a worker cannot admit another query until its
        // current search finishes. Include slot pressure and wakeup in latency.
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < query_num_; ++i)
        {
            const auto admitted = Clock::now();
            const size_t row = submit_and_wait(i, admitted);
            search_one(i, row);
            stats_[i].total_us = micros(Clock::now() - admitted);
            // Each worker experiences the full batch compute time. Slot and queue waits stay in Other.
            stats_[i].query_prepare_us += stats_[i].batch_precompute_us;
            release_slot_after_query(static_cast<int>(row / batch_size_));
        }
        precomp_thread.join();
    }

    void release_slot_after_query(int precomp_slot)
    {
        if (precomp_slot < 0)
            return;

        const size_t previous =
            slot_queries_remaining_[precomp_slot].fetch_sub(1, std::memory_order_acq_rel);
        assert(previous > 0);
        if (previous != 1)
            return;

        std::lock_guard lg(free_slots_access_);
        free_precomp_slots_.push(precomp_slot);
        if (adaptive_slots_.empty())
            free_precom_slots_cond_.notify_one();
        else
        {
            adaptive_slots_[precomp_slot].state = AdaptiveSlot::Free;
            // A newly writable slot can admit more than one blocked worker.
            free_precom_slots_cond_.notify_all();
        }
    }

    const pipeline_stats_t &pipeline_stats() const
    {
        return pipeline_stats_;
    }

    search_disk_extra_opts opts_;
    size_t batch_size_;

    const T *query_;
    const float *query_float_;
    std::unique_ptr<float[]> query_float_guard_;
    size_t query_num_;
    size_t query_dim_;
    diskann::QueryStats *stats_;
    std::vector<diskann::ReadCallMetrics> *read_call_metrics_;
    const diskann::cluster_assignment_view *block_point_centers_;
    pipeline_stats_t pipeline_stats_;

    faiss::gpu::StandardGpuResources gpu_res_;

    bool precompute_lut_ = false;
    std::function<void(size_t, size_t, float *)> precompute_func_;
    uint32_t NCb_;
    void *cbs_on_dev_ptr_ = nullptr;
    std::unique_ptr<diskann::RqGpuDistance> rq_gpu_distance_;
    float *rq_device_luts_ = nullptr;

    bool compute_starters_ = false;
    void *starters_on_dev_ptr_ = nullptr;
    std::unique_ptr<float[]> starters_on_cpu_ptr_;
    uint32_t starters_num_;
    uint32_t starters_topk_;
    uint32_t centers_topk_;

    int device_ = -1;

    int max_lut_slots_;
    std::vector<float> lut_slots_;
    std::vector<int64_t> starter_idxs_slots_;
    std::vector<float> starter_dists_slots_;
    std::vector<std::atomic<size_t>> slot_queries_remaining_;

    // (batch begin, batch end, next unclaimed query, precompute slot)
    std::queue<std::tuple<size_t, size_t, size_t, int>> search_queue_;
    std::mutex search_queue_access_;
    std::condition_variable search_queue_cond_;

    std::queue<int> free_precomp_slots_;
    std::mutex free_slots_access_;
    std::condition_variable free_precom_slots_cond_;
    std::vector<AdaptiveSlot> adaptive_slots_;
    int filling_slot_ = -1;
    std::condition_variable pending_cond_;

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
DiskIndexSearcher<T, CT, LabelT>::DiskIndexSearcher(diskann::Metric metric, const diskann::index_artifacts_t &artifacts,
                                                    uint32_t num_threads, uint32_t num_nodes_to_cache,
                                                    const search_disk_extra_opts &extra_opts)
    : opts_(extra_opts), num_threads_(num_threads), num_nodes_to_cache_(num_nodes_to_cache),
      artifacts_(artifacts)
{
    if (opts_.batch_mode != "prefetch" && opts_.batch_mode != "adaptive")
        throw std::invalid_argument("batch_mode must be prefetch or adaptive");
    if (opts_.slot_count() > std::numeric_limits<int>::max())
        throw std::invalid_argument("precomp_slots exceeds the supported slot count");
    log_artifacts(artifacts);
    const std::string &query_file = artifacts.query_path;
    const std::string &gt_file = artifacts.gt_path;
    // --- load query bin -------------------------------------------------
    if (opts_.batch_size > 1)
    {
        diskann::load_bin<T>(query_file, query_, query_num_, query_dim_);
        query_aligned_dim_ = query_dim_;
        query_aligned_ = false;
    }
    else
    {
        diskann::load_aligned_bin<T>(query_file, query_, query_num_, query_dim_,
                                     query_aligned_dim_);
        query_aligned_ = true;
    }

    // --- load compressed query vectors if they exist --------------------
    auto compressed_query_file = artifacts.resolve(diskann::Artifact::encode_ext) + "_query_compressed.bin";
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

    // Apply the limit after validating the complete query, compressed-query,
    // and ground-truth files above. All search paths use query_num_, so this
    // restricts the benchmark to the first requested queries.
    if (opts_.query_num != 0 && opts_.query_num < query_num_)
    {
        diskann::cout << "Limiting benchmark to " << opts_.query_num << " of " << query_num_ << " queries"
                      << std::endl;
        query_num_ = opts_.query_num;
    }

    // --- create reader + load flash index -------------------------------
    reader_ = create_reader(opts_.use_os_page_cache);
    flash_index_ = std::make_unique<diskann::PQFlashIndex<T, CT, LabelT>>(reader_, metric);

    int res = flash_index_->load(num_threads_, artifacts_);
    if (res != 0)
    {
        throw diskann::ANNException("Failed to load flash index: " + artifacts_.output_prefix, res);
    }
    flash_index_->set_disk_vector_rabitq_query_bits(opts_.disk_vector_rabitq_query_bits);

    if (opts_.batch_size > 1 && opts_.unpack_faiss_codes)
        flash_index_->unpack_faiss_codes();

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

    const bool query_center_filter_enabled = opts_.block_points_query_centers_topk != 0;
    const bool base_center_filter_enabled = opts_.block_points_base_centers_topk != 0;
    if (query_center_filter_enabled != base_center_filter_enabled)
        throw std::invalid_argument(
            "block_points_query_centers_topk and block_points_base_centers_topk must both be zero or nonzero");
    if (query_center_filter_enabled)
    {
        if (!opts_.calc_dist_from_block_points)
            throw std::invalid_argument("block-point center filtering requires calc_dist_from_block_points");
        if (opts_.batch_size <= 1 || !opts_.enable_starters || opts_.starters_topk == 0)
            throw std::invalid_argument(
                "block-point center filtering requires batched search with at least one query starter");
        const std::string assignments_file = diskann::center_assignments_path(
            artifacts_.resolve(diskann::Artifact::assign_base_points_to_centers) + "_starters.bin");
        block_point_centers_ = std::make_unique<diskann::cluster_assignment_view>(
            assignments_file, flash_index_->get_num_points(), opts_.block_points_base_centers_topk);
        diskann::cout << "Filtering block points using " << opts_.block_points_query_centers_topk
                      << " nearest query centers and the first " << opts_.block_points_base_centers_topk
                      << " of " << block_point_centers_->stored_topk()
                      << " persisted base-point assignments" << std::endl;
    }
    if (opts_.block_points_distance_threshold_multiplier > 0)
        diskann::cout << "Filtering block points at "
                      << opts_.block_points_distance_threshold_multiplier << " times retset quantile "
                      << opts_.block_points_distance_threshold_quantile << std::endl;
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
    // Per-call vectors add work to the timed path, so collect them only when
    // the caller requested per-run records that can report them.
    std::vector<diskann::ReadCallMetrics> read_call_metrics;
    if (!opts_.run_stats_csv.empty())
    {
        const size_t worker_count = std::max<uint32_t>(1, num_threads_);
        read_call_metrics.resize(worker_count);
        const uint64_t effective_beamwidth = std::max<uint32_t>(1, beamwidth);
        const uint64_t estimated_hops_per_query =
            std::max<uint64_t>(1, (static_cast<uint64_t>(L) + effective_beamwidth - 1) / effective_beamwidth);
        // Avoid reallocations in the timed path without allowing an extreme L
        // to reserve unbounded diagnostic memory.
        const uint64_t estimated_requests =
            std::min<uint64_t>(10000000, static_cast<uint64_t>(query_num_) * estimated_hops_per_query);
        const size_t requests_per_worker = (estimated_requests + worker_count - 1) / worker_count;
        for (auto &worker : read_call_metrics)
        {
            worker.async_graph_service_us.reserve(requests_per_worker);
            worker.async_vector_service_us.reserve(requests_per_worker);
        }
    }

    bool filtered_search = !query_filters.empty();
    if (filtered_search && query_filters.size() != 1 && query_filters.size() != query_num_)
    {
        throw std::runtime_error("Mismatch in number of queries and size of query filters file");
    }

    omp_set_num_threads((int)num_threads_);
    // delete MKL buffers from previous runs
    mkl_free_buffers();

    const std::string disk_index_file =
        artifacts_.resolve(diskann::Artifact::create_disc_layout) + "_disk.index";
    filesystem_cache_counters_t filesystem_cache_before;
    if (opts_.filesystem_cache_metrics && opts_.batch_size <= 1)
        filesystem_cache_before = read_filesystem_cache_counters(disk_index_file);
    // Complete diagnostics before taking the block-counter baseline so the IO
    // sampling window starts with the search.
    auto temperature_before = read_nvme_temperature_celsius(block_device_name(opts_.iostat_device));
    block_counters_t block_before = read_block_counters(opts_.iostat_device);
    uint64_t process_cpu_start_ns = process_cpu_time_ns();
    auto wall_started = std::chrono::system_clock::now();
    auto s = std::chrono::steady_clock::now();
    pipeline_stats_t pipeline_stats;

    if (opts_.batch_size > 1)
    {
        faiss::IndexFlatCodes *storage = flash_index_->get_faiss_storage();
        BatchedSearch<T, CT, LabelT> bs(storage, std::move(starters_copy()), opts_, query_, query_num_,
                                        query_aligned_dim_, stats.get(),
                                        read_call_metrics.empty() ? nullptr : &read_call_metrics,
                                        block_point_centers_.get());

        // Do not add preparation or diagnostics time to the search counters.
        if (opts_.filesystem_cache_metrics)
            filesystem_cache_before = read_filesystem_cache_counters(disk_index_file);
        temperature_before = read_nvme_temperature_celsius(block_device_name(opts_.iostat_device));
        block_before = read_block_counters(opts_.iostat_device);
        process_cpu_start_ns = process_cpu_time_ns();
        wall_started = std::chrono::system_clock::now();
        s = std::chrono::steady_clock::now();

        bs.search(flash_index_.get(), L, SL, recall_at, beamwidth, result_dists, result_ids_64, use_reorder_data);
        pipeline_stats = bs.pipeline_stats();
    }
    else
    {
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)query_num_; i++)
        {
            if (!read_call_metrics.empty())
                stats[i].read_call_metrics = &read_call_metrics[omp_get_thread_num()];
            diskann::search_extra_args args;
            args.local_cache_max_size = opts_.local_cache_max_size;
            args.calc_dist_from_block_points = opts_.calc_dist_from_block_points;
            args.block_points_distance_threshold_multiplier =
                opts_.block_points_distance_threshold_multiplier;
            args.block_points_distance_threshold_quantile =
                opts_.block_points_distance_threshold_quantile;
            args.use_all_cached_orig_vecs = opts_.use_all_cached_orig_vecs;
            args.cache_block_points = opts_.cache_block_points;
            args.async_vector_candidate_policy = opts_.async_vector_candidate_policy;
            args.async_io_queue_depth = opts_.async_io_queue_depth;
            args.async_use_page_cache = opts_.use_os_page_cache;
            args.async_monolithic_io = opts_.async_monolithic_io;
            args.SL = SL;
            if (!filtered_search)
            {
                if (!compressed_query_)
                {
                    LabelT unused_label{};
                    flash_index_->cached_beam_search(query_ + (i * query_aligned_dim_), recall_at, L,
                                                     result_ids_64.data() + (i * recall_at),
                                                     result_dists.data() + (i * recall_at), beamwidth, false,
                                                     unused_label, std::numeric_limits<uint32_t>::max(),
                                                     use_reorder_data, stats.get() + i, args);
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
                                                 label_for_search, std::numeric_limits<uint32_t>::max(),
                                                 use_reorder_data, stats.get() + i, args);
            }
        }
    }

    auto e = std::chrono::steady_clock::now();
    const auto wall_ended = std::chrono::system_clock::now();
    const uint64_t process_cpu_end_ns = process_cpu_time_ns();
    const block_counters_t block_after = read_block_counters(opts_.iostat_device);
    const auto temperature_after = read_nvme_temperature_celsius(block_device_name(opts_.iostat_device));
    filesystem_cache_counters_t filesystem_cache_after;
    if (opts_.filesystem_cache_metrics)
        filesystem_cache_after = read_filesystem_cache_counters(disk_index_file);
    std::chrono::duration<double> diff = e - s;

    search_result_t result;
    result.started_at_unix_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(wall_started.time_since_epoch()).count());
    result.ended_at_unix_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(wall_ended.time_since_epoch()).count());
    result.query_count = query_num_;
    result.elapsed_seconds = diff.count();
    result.qps = result.elapsed_seconds > 0 ? result.query_count / result.elapsed_seconds : 0;
    result.cpu.process_cpu_seconds = (process_cpu_end_ns - process_cpu_start_ns) / 1e9;
    result.cpu.cpu_us_per_query = query_num_ > 0 ? result.cpu.process_cpu_seconds * 1e6 / query_num_ : 0;
    result.cpu.average_cores = result.elapsed_seconds > 0 ? result.cpu.process_cpu_seconds / result.elapsed_seconds : 0;
    result.pipeline = pipeline_stats;

    // convert uint64 ids → uint32 for recall calculation
    result_ids_u32_.assign((size_t)recall_at * query_num_, 0);
    diskann::convert_types<uint64_t, uint32_t>(result_ids_64.data(), result_ids_u32_.data(), query_num_, recall_at);

    result.mean_latency = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.total_us; });

    result.mean_ios = diskann::get_mean_stats<uint32_t>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.n_ios; });

    result.mean_cpu_us = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.cpu_us; });

    result.mean_cache_hits = diskann::get_mean_stats<float>(
        stats.get(), query_num_, [](const diskann::QueryStats &stats) { return stats.n_cache_hits; });

    uint64_t logical_read_bytes = 0;
    double total_query_work_us = 0;
    for (size_t i = 0; i < query_num_; ++i)
    {
        logical_read_bytes += stats[i].read_size;
        total_query_work_us += stats[i].total_us;
        result.pipeline.slot_wait_us += stats[i].precompute_wait_us;
        result.pipeline.queue_us += stats[i].precompute_queue_us;
        result.pipeline.batch_latency_us += stats[i].batch_precompute_us;
        result.pipeline.consumer_idle_us += stats[i].precompute_wait_us + stats[i].search_wait_us;
        result.stages.query_prepare_work_us += stats[i].query_prepare_us;
        result.stages.distance_compute_work_us += stats[i].distance_compute_us;
        result.stages.graph_io_wait_work_us += stats[i].graph_io_us;
        result.stages.full_vector_distance_work_us += stats[i].full_vector_distance_us;
        result.max_vector_inflight = std::max(result.max_vector_inflight, stats[i].max_vector_inflight);
        result.graph_ios += stats[i].graph_ios;
        result.vector_ios += stats[i].vector_ios;
        result.graph_hops += stats[i].n_hops;
        result.distance_comparisons += stats[i].n_cmps;
        result.block_point_neighbor_entries_pruned += stats[i].block_neighbor_entries_pruned;
        result.async_scheduler.graph_requests += stats[i].graph_ios;
        result.async_scheduler.vector_requests += stats[i].vector_ios;
        result.async_scheduler.vector_candidates += stats[i].vector_candidates;
        result.async_scheduler.vector_blocks_coalesced += stats[i].vector_blocks_coalesced;
        result.async_scheduler.vector_final_wait_us_total += stats[i].vector_final_wait_us;
        result.async_scheduler.graph_service_us_total += stats[i].graph_service_us;
        result.async_scheduler.vector_service_us_total += stats[i].vector_service_us;
        result.async_scheduler.graph_completion_rounds += stats[i].graph_completion_rounds;
        result.async_scheduler.graph_completions_reaped += stats[i].graph_completions_reaped;
    }
    const double measured_stage_work_us = result.stages.query_prepare_work_us +
                                          result.stages.distance_compute_work_us +
                                          result.stages.graph_io_wait_work_us +
                                          result.stages.full_vector_distance_work_us;
    result.stages.other_work_us = std::max(0.0, total_query_work_us - measured_stage_work_us);
    result.logical_read_kib_per_query = query_num_ > 0 ? logical_read_bytes / 1024.0 / query_num_ : 0;
    const double block_sampling_seconds =
        std::chrono::duration<double>(block_after.sampled_at - block_before.sampled_at).count();
    result.block_io =
        calculate_block_io_stats(block_before, block_after, block_sampling_seconds, query_num_, logical_read_bytes);
    if (temperature_before && temperature_after)
    {
        result.block_io.temperature_available = true;
        result.block_io.temperature_before_celsius = *temperature_before;
        result.block_io.temperature_after_celsius = *temperature_after;
    }
    result.filesystem_cache = calculate_filesystem_cache_stats(filesystem_cache_before, filesystem_cache_after);

    if (!opts_.run_stats_csv.empty())
    {
        result.per_query.total_latency_us = summarize_queries(
            stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.total_us; });
        if (opts_.batch_size > 1 && opts_.batch_mode == "adaptive")
        {
            result.per_query.slot_wait_us = summarize_queries(
                stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.precompute_wait_us; });
            result.per_query.precompute_queue_us = summarize_queries(
                stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.precompute_queue_us; });
            result.per_query.batch_precompute_us = summarize_queries(
                stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.batch_precompute_us; });
        }
        result.per_query.graph_io_wait_us = summarize_queries(
            stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.graph_io_us; });
        result.per_query.logical_reads = summarize_queries(
            stats.get(), query_num_, [](const diskann::QueryStats &query) { return query.n_ios; });
        std::vector<float> graph_service_us, vector_service_us;
        for (auto &worker : read_call_metrics)
        {
            graph_service_us.insert(graph_service_us.end(), worker.async_graph_service_us.begin(),
                                    worker.async_graph_service_us.end());
            vector_service_us.insert(vector_service_us.end(), worker.async_vector_service_us.begin(),
                                     worker.async_vector_service_us.end());
        }
        result.async_scheduler.graph_service_us = summarize_distribution(std::move(graph_service_us));
        result.async_scheduler.vector_service_us = summarize_distribution(std::move(vector_service_us));
    }

    if (calc_recall_)
    {
        result.recall = diskann::calculate_recall((uint32_t)query_num_, gt_ids_, gt_dists_, (uint32_t)gt_dim_,
                                                  result_ids_u32_.data(), recall_at, recall_at);
    }

    result.starters_diversification = diskann::get_starters_diversification(stats.get(), query_num_);

    return result;
}

template <typename T, typename CT, typename LabelT>
void DiskIndexSearcher<T, CT, LabelT>::warmup_zfs_metadata()
{
    const std::string index_file =
        artifacts_.resolve(diskann::Artifact::create_disc_layout) + "_disk.index";
    if (!index_is_on_zfs(index_file))
        throw std::runtime_error("--zfs_metadata_warmup requires the disk-index file to be on ZFS: " + index_file);

#if !defined(_WINDOWS) && defined(SEEK_DATA) && defined(SEEK_HOLE)
    const zfs_arc_snapshot_t before = read_zfs_arc_snapshot();
    auto print_arc = [](const char *when, const zfs_arc_snapshot_t &arc)
    {
        if (!arc.available)
        {
            diskann::cout << "ZFS ARC " << when << ": metrics unavailable" << std::endl;
            return;
        }
        constexpr double gib = 1024.0 * 1024.0 * 1024.0;
        diskann::cout << "ZFS ARC " << when << ": size=" << arc.size / gib << " GiB, metadata="
                      << arc.metadata_size / gib << " GiB, target=" << arc.target_size / gib
                      << " GiB, max=" << arc.max_size / gib << " GiB, demand-metadata hits="
                      << arc.demand_metadata_hits << ", misses=" << arc.demand_metadata_misses << std::endl;
    };
    print_arc("before metadata warm-up", before);

    const std::string local_path = diskann::ensure_local_path(index_file);
    const int fd = ::open(local_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        throw std::runtime_error("Cannot open ZFS index for metadata warm-up: " + local_path + ": " +
                                 std::strerror(errno));

    struct stat st{};
    if (::fstat(fd, &st) != 0)
    {
        const std::string error = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("Cannot stat ZFS index for metadata warm-up: " + local_path + ": " + error);
    }

    const auto started = std::chrono::steady_clock::now();

    // A 128 KiB ZFS indirect block contains 1024 128-byte block pointers.
    // st_blksize is the file's data record size on ZFS, so this stride visits
    // one logical offset covered by every lowest-level indirect block. Unlike
    // SEEK_HOLE on a dense file, SEEK_DATA must descend to that level. It does
    // not read the pointed-to L0 data block.
    constexpr off_t block_pointers_per_indirect = 1024;
    constexpr uint64_t indirect_block_bytes = 128ULL * 1024;
    const off_t record_size = std::max<off_t>(1, st.st_blksize);
    const off_t stride = record_size * block_pointers_per_indirect;
    const uint64_t lowest_indirect_blocks =
        (static_cast<uint64_t>(st.st_size) + static_cast<uint64_t>(stride) - 1) /
        static_cast<uint64_t>(stride);
    const double estimated_metadata_gib =
        lowest_indirect_blocks * indirect_block_bytes / (1024.0 * 1024.0 * 1024.0);
    diskann::cout << "ZFS metadata warm-up plan: record size=" << record_size / 1024.0
                  << " KiB, stride=" << stride / (1024.0 * 1024.0) << " MiB, estimated lowest-level indirects="
                  << estimated_metadata_gib << " GiB" << std::endl;
    if (before.available && before.target_size < lowest_indirect_blocks * indirect_block_bytes)
        diskann::cout << "Warning: current ARC target is smaller than the estimated lowest-level indirect tree; "
                         "the complete tree may not remain resident"
                      << std::endl;

    uint64_t seeks = 0;
    for (off_t offset = 0; offset < st.st_size; )
    {
        errno = 0;
        const off_t data = ::lseek(fd, offset, SEEK_DATA);
        if (data < 0)
        {
            if (errno == ENXIO) // no data at or after this offset
                break;
            const std::string error = std::strerror(errno);
            ::close(fd);
            throw std::runtime_error("SEEK_DATA failed during ZFS metadata warm-up: " + error);
        }
        ++seeks;
        if (st.st_size - offset <= stride)
            break;
        offset += stride;
    }
    ::close(fd);

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const zfs_arc_snapshot_t after = read_zfs_arc_snapshot();
    print_arc("after metadata warm-up", after);
    diskann::cout << "ZFS metadata warm-up complete in " << elapsed << " s; " << seeks
                  << " SEEK_DATA calls at " << stride / (1024.0 * 1024.0) << " MiB stride";
    if (before.available && after.available)
    {
        diskann::cout << "; demand-metadata delta: hits="
                      << counter_delta("demand_metadata_hits", after.demand_metadata_hits, before.demand_metadata_hits)
                      << ", misses="
                      << counter_delta("demand_metadata_misses", after.demand_metadata_misses,
                                       before.demand_metadata_misses);
    }
    diskann::cout << std::endl;
#else
    throw std::runtime_error("--zfs_metadata_warmup requires Linux SEEK_DATA/SEEK_HOLE support");
#endif
}

template <typename T, typename CT, typename LabelT>
void DiskIndexSearcher<T, CT, LabelT>::warmup(uint32_t recall_at, uint32_t L, uint32_t SL, uint32_t beamwidth,
                                               bool use_reorder_data,
                                               const std::vector<std::string> &query_filters)
{
    if (query_num_ == 0)
        return;

    const bool filtered_search = !query_filters.empty();
    if (filtered_search && query_filters.size() != 1 && query_filters.size() != query_num_)
        throw std::runtime_error("Mismatch in number of queries and size of query filters file");

    size_t pass_queries = std::max<size_t>(1, (size_t)std::ceil(query_num_ * opts_.warmup_query_fraction));
    pass_queries = std::max<size_t>(pass_queries, num_threads_);
    if (opts_.batch_size > 1)
        pass_queries = std::max<size_t>(pass_queries, opts_.batch_size);
    pass_queries = std::min(pass_queries, query_num_);

    std::vector<size_t> source_ids(pass_queries);
    std::vector<T> warm_queries(pass_queries * query_aligned_dim_);
    std::vector<CT> warm_compressed;
    if (compressed_query_)
        warm_compressed.resize(pass_queries * aligned_compressed_query_dim_);
    for (size_t j = 0; j < pass_queries; ++j)
    {
        const size_t source = j * query_num_ / pass_queries;
        source_ids[j] = source;
        std::copy_n(query_ + source * query_aligned_dim_, query_aligned_dim_,
                    warm_queries.data() + j * query_aligned_dim_);
        if (compressed_query_)
            std::copy_n(compressed_query_ + source * aligned_compressed_query_dim_, aligned_compressed_query_dim_,
                        warm_compressed.data() + j * aligned_compressed_query_dim_);
    }

    omp_set_num_threads((int)num_threads_);
    std::vector<uint64_t> ids(pass_queries * recall_at);
    std::vector<float> dists(pass_queries * recall_at);
    uint64_t completed = 0;
    uint64_t passes = 0;
    const auto start = std::chrono::steady_clock::now();

    diskann::cout << "Warm-up: " << pass_queries << " evenly spaced queries/pass, minimum "
                  << opts_.warmup_seconds << " s and " << opts_.warmup_min_queries << " queries" << std::endl;

    if (opts_.batch_size > 1)
    {
        auto stats = std::make_unique<diskann::QueryStats[]>(pass_queries);
        BatchedSearch<T, CT, LabelT> bs(flash_index_->get_faiss_storage(), std::move(starters_copy()), opts_,
                                        warm_queries.data(), pass_queries, query_aligned_dim_, stats.get(), nullptr,
                                        block_point_centers_.get());
        do
        {
            bs.search(flash_index_.get(), L, SL, recall_at, beamwidth, dists, ids, use_reorder_data);
            completed += pass_queries;
            ++passes;
        } while (completed < opts_.warmup_min_queries ||
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() <
                     opts_.warmup_seconds);
    }
    else
    {
        do
        {
#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t j = 0; j < (int64_t)pass_queries; ++j)
            {
                diskann::QueryStats stats;
                diskann::search_extra_args args;
                args.local_cache_max_size = opts_.local_cache_max_size;
                args.calc_dist_from_block_points = opts_.calc_dist_from_block_points;
                args.block_points_distance_threshold_multiplier =
                    opts_.block_points_distance_threshold_multiplier;
                args.block_points_distance_threshold_quantile =
                    opts_.block_points_distance_threshold_quantile;
                args.use_all_cached_orig_vecs = opts_.use_all_cached_orig_vecs;
                args.cache_block_points = opts_.cache_block_points;
                args.async_vector_candidate_policy = opts_.async_vector_candidate_policy;
                args.async_io_queue_depth = opts_.async_io_queue_depth;
                args.async_use_page_cache = opts_.use_os_page_cache;
                args.async_monolithic_io = opts_.async_monolithic_io;
                args.SL = SL;
                if (!filtered_search)
                {
                    if (!compressed_query_)
                    {
                        LabelT unused_label{};
                        flash_index_->cached_beam_search(warm_queries.data() + j * query_aligned_dim_, recall_at, L,
                                                         ids.data() + j * recall_at, dists.data() + j * recall_at,
                                                         beamwidth, false, unused_label,
                                                         std::numeric_limits<uint32_t>::max(), use_reorder_data,
                                                         &stats, args);
                    }
                    else
                        flash_index_->cached_beam_search(warm_queries.data() + j * query_aligned_dim_,
                                                         warm_compressed.data() + j * aligned_compressed_query_dim_,
                                                         recall_at, L, ids.data() + j * recall_at,
                                                         dists.data() + j * recall_at, beamwidth, &stats);
                }
                else
                {
                    const std::string &filter =
                        query_filters.size() == 1 ? query_filters[0] : query_filters[source_ids[j]];
                    LabelT label = flash_index_->get_converted_label(filter);
                    flash_index_->cached_beam_search(warm_queries.data() + j * query_aligned_dim_, recall_at, L,
                                                     ids.data() + j * recall_at, dists.data() + j * recall_at,
                                                     beamwidth, true, label, std::numeric_limits<uint32_t>::max(),
                                                     use_reorder_data, &stats, args);
                }
            }
            completed += pass_queries;
            ++passes;
        } while (completed < opts_.warmup_min_queries ||
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() <
                     opts_.warmup_seconds);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    diskann::cout << "Warm-up complete: " << completed << " queries in " << elapsed << " s (" << passes
                  << " passes)" << std::endl;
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
