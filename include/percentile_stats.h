// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#ifdef _WINDOWS
#include <numeric>
#endif
#include <string>
#include <vector>

#include "distance.h"
#include "parameters.h"

namespace diskann
{
// One collector is assigned to each search worker, so recording asynchronous
// request service latency requires no synchronization on the timed path.
struct ReadCallMetrics
{
    // Request-level io_uring timing for the asynchronous paths. These vectors
    // are populated only when per-run CSV instrumentation is enabled. The
    // legacy type name is retained to avoid an unnecessary API break.
    std::vector<float> async_graph_service_us;
    std::vector<float> async_vector_service_us;
};

struct QueryStats
{
    float total_us = 0; // total time to process query in micros
    float cpu_us = 0;   // legacy accumulated traversal wall time (not CPU time)
    // Adaptive batching: wall times experienced by this query, included in total_us.
    float batch_precompute_us = 0; // full batch compute time, not divided by batch size
    float precompute_wait_us = 0; // acquisition of a writable slot
    float precompute_queue_us = 0; // submission to batch pickup
    float search_wait_us = 0; // submission to worker resumption, including compute

    // Disjoint accumulated-worker wall-time stages. Together with the
    // residual "other" bucket calculated by DiskIndexSearcher they partition
    // total_us (apart from small timer-boundary error). They are not process
    // CPU time, and the request-service counters below are not stages.
    float query_prepare_us = 0;
    float distance_compute_us = 0;
    // Worker wall time spent waiting for graph-I/O completions.
    float graph_io_us = 0;
    // Exact distance calculations against full-dimensional original vectors.
    // For a non-disk-PQ index these happen as graph nodes are read/expanded,
    // rather than in a separate final reranking pass.
    float full_vector_distance_us = 0;

    unsigned graph_ios = 0;
    unsigned vector_ios = 0;
    unsigned vector_blocks_coalesced = 0;
    float vector_final_wait_us = 0;
    unsigned vector_candidates = 0;
    unsigned max_vector_inflight = 0;
    float graph_service_us = 0;
    float vector_service_us = 0;
    // Completion rounds are wait_any() calls. graph_completions_reaped counts
    // ready graph requests consumed by those rounds and supports the average
    // completion-batch size metric.
    unsigned graph_completion_rounds = 0;
    unsigned graph_completions_reaped = 0;

    unsigned n_4k = 0;         // # of 4kB reads
    unsigned n_8k = 0;         // # of 8kB reads
    unsigned n_12k = 0;        // # of 12kB reads
    unsigned n_ios = 0;        // total # of IOs issued
    uint64_t read_size = 0;    // total # of bytes requested from the index reader
    unsigned block_neighbor_entries_pruned = 0; // raw entries pruned before visited-set deduplication
    unsigned n_cmps = 0;       // # cmps
    unsigned n_cache_hits = 0; // # cache_hits
    unsigned n_hops = 0;       // # search hops / reader->read() calls
    ReadCallMetrics *read_call_metrics = nullptr; // legacy name; non-owning, worker-local

    unsigned n_unique_starters = 0;
    unsigned n_total_starters = 0;
};


template <typename T>
inline T get_percentile_stats(QueryStats *stats, uint64_t len, float percentile,
                              const std::function<T(const QueryStats &)> &member_fn)
{
    std::vector<T> vals(len);
    for (uint64_t i = 0; i < len; i++)
    {
        vals[i] = member_fn(stats[i]);
    }

    std::sort(vals.begin(), vals.end(), [](const T &left, const T &right) { return left < right; });

    auto retval = vals[(uint64_t)(percentile * len)];
    vals.clear();
    return retval;
}

template <typename T>
inline double get_mean_stats(QueryStats *stats, uint64_t len, const std::function<T(const QueryStats &)> &member_fn)
{
    double avg = 0;
    for (uint64_t i = 0; i < len; i++)
    {
        avg += (double)member_fn(stats[i]);
    }
    return avg / len;
}


inline float get_starters_diversification(QueryStats* stats, uint64_t len)
{
    uint64_t unique = 0, total = 0;
    for (uint64_t i = 0; i < len; i++)
    {
        unique += stats[i].n_unique_starters;
        total += stats[i].n_total_starters;
    }
    return (double)unique/(double)total;


}
} // namespace diskann
