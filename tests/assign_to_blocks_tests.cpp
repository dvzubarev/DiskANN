// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include <omp.h>

#include <boost/test/unit_test.hpp>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "assign_centers.h"
#include "assign_to_blocks.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace
{
struct block_files
{
    block_files()
    {
        static std::atomic<uint32_t> serial{0};
        stem = (std::filesystem::temp_directory_path() /
                ("diskann-assign-blocks-test-" + std::to_string(serial.fetch_add(1))))
                   .string();
    }
    ~block_files()
    {
        std::filesystem::remove(stem + ".data");
        std::filesystem::remove(stem + ".graph");
        std::filesystem::remove(stem + ".centers");
        std::filesystem::remove(diskann::center_assignments_path(stem + ".centers"));
    }
    std::string stem;
};

template <typename T>
void write_vectors(const std::string &path, uint32_t count, uint32_t dim)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&count), sizeof(count));
    out.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
    for (uint32_t i = 0; i < count * dim; ++i)
    {
        const T value = static_cast<T>(i % 11);
        out.write(reinterpret_cast<const char *>(&value), sizeof(value));
    }
}

template <typename T>
void write_vector_values(const std::string &path, uint32_t count, uint32_t dim,
                         const std::vector<T> &values)
{
    BOOST_REQUIRE_EQUAL(values.size(), static_cast<size_t>(count) * dim);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&count), sizeof(count));
    out.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
}

uint64_t locality_score(const diskann::blocks_mapping_t &mapping,
                        const std::vector<std::vector<uint32_t>> &adjacency)
{
    uint64_t score = 0;
    for (uint32_t point = 0; point < adjacency.size(); ++point)
        for (uint32_t neighbor : adjacency[point])
            score += mapping.idx_block(point) == mapping.idx_block(neighbor);
    return score;
}

void write_graph(const std::string &path, const std::vector<std::vector<uint32_t>> &adjacency)
{
    std::ofstream out(path, std::ios::binary);
    const size_t unused_size = 0;
    uint32_t max_degree = 0;
    for (const auto &neighbors : adjacency)
        max_degree = std::max(max_degree, static_cast<uint32_t>(neighbors.size()));
    const uint32_t start = 0;
    const size_t frozen = 0;
    out.write(reinterpret_cast<const char *>(&unused_size), sizeof(unused_size));
    out.write(reinterpret_cast<const char *>(&max_degree), sizeof(max_degree));
    out.write(reinterpret_cast<const char *>(&start), sizeof(start));
    out.write(reinterpret_cast<const char *>(&frozen), sizeof(frozen));
    for (const auto &neighbors : adjacency)
    {
        const uint32_t degree = static_cast<uint32_t>(neighbors.size());
        out.write(reinterpret_cast<const char *>(&degree), sizeof(degree));
        out.write(reinterpret_cast<const char *>(neighbors.data()), degree * sizeof(uint32_t));
    }
}

template <typename T>
void run_cluster_assignment_type()
{
    block_files files;
    write_vectors<T>(files.stem + ".data", 7, 2);
    write_vectors<float>(files.stem + ".centers", 3, 2);
    // Persist one extra center per point; block assignment must use only its requested prefix.
    write_vector_values<uint32_t>(diskann::center_assignments_path(files.stem + ".centers"), 7, 3,
                                  {0, 1, 2, 0, 2, 1, 1, 0, 2, 1, 2, 0, 2, 1, 0, 2, 0, 1, 0, 1, 2});
    write_graph(files.stem + ".graph", {{1, 2}, {0, 2}, {0, 1}, {4, 5}, {3, 5}, {3, 4}, {0, 1}});
    diskann::fbin_file_t data(files.stem + ".data");
    diskann::disk_builder_extra_opts_t opts;
    opts.block_assigning_algo = "nns_max_clust";
    opts.block_assigning_clust_topk = 2;
    auto mapping = diskann::assign_points_to_blocks<T>(data, files.stem + ".centers", files.stem + ".graph",
                                                        diskann::Metric::L2, 3, opts, false);
    mapping.validate();
}

template <typename T>
void run_l2_reranking_type()
{
    block_files files;
    write_vector_values<T>(files.stem + ".data", 5, 1,
                           {static_cast<T>(0), static_cast<T>(10), static_cast<T>(20),
                            static_cast<T>(9), static_cast<T>(120)});
    write_graph(files.stem + ".graph", {{1, 2}, {3}, {}, {}, {}});
    diskann::fbin_file_t data(files.stem + ".data");
    diskann::disk_builder_extra_opts_t opts;
    opts.block_assigning_algo = "nns_max";
    opts.block_assigning_graph_l2_rerank_k = 2;

    const int prior_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    auto mapping = diskann::assign_points_to_blocks<T>(data, "", files.stem + ".graph",
                                                        diskann::Metric::L2, 3, opts, false);
    omp_set_num_threads(prior_threads);

    mapping.validate();
    BOOST_CHECK_EQUAL(mapping.idx_block(0), mapping.idx_block(1));
    BOOST_CHECK_EQUAL(mapping.idx_block(0), mapping.idx_block(3));
    BOOST_CHECK_NE(mapping.idx_block(0), mapping.idx_block(2));
}
} // namespace

BOOST_AUTO_TEST_SUITE(assign_to_blocks_tests)

BOOST_AUTO_TEST_CASE(rejects_zero_block_size)
{
    BOOST_CHECK_THROW(diskann::blocks_mapping_t(1, 0), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(handles_one_and_partial_final_block)
{
    diskann::blocks_mapping_t one(1, 8);
    BOOST_CHECK(one.try_claim(0, 0, 0));
    one.validate();
    BOOST_CHECK_EQUAL(one.block_idxs(0).size(), 1);

    diskann::blocks_mapping_t partial(10, 4);
    for (uint32_t point = 0; point < 10; ++point)
        BOOST_CHECK(partial.try_claim(point, point / 4, point % 4));
    partial.validate();
    BOOST_CHECK_EQUAL(partial.num_blocks(), 3);
    BOOST_CHECK_EQUAL(partial.block_idxs(2).size(), 2);
}

BOOST_AUTO_TEST_CASE(atomic_claim_has_one_winner_under_contention)
{
    diskann::blocks_mapping_t mapping(1, 1);
    std::atomic<uint32_t> winners{0};
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < 32; ++i)
        workers.emplace_back([&] { winners.fetch_add(mapping.try_claim(0, 0, 0), std::memory_order_relaxed); });
    for (auto &worker : workers)
        worker.join();
    BOOST_CHECK_EQUAL(winners.load(), 1);
    mapping.validate();
}

BOOST_AUTO_TEST_CASE(validation_detects_incomplete_mapping)
{
    diskann::blocks_mapping_t mapping(3, 2);
    BOOST_CHECK(mapping.try_claim(0, 0, 0));
    BOOST_CHECK_THROW(mapping.validate(), std::logic_error);
}

BOOST_AUTO_TEST_CASE(parallel_variable_degree_disconnected_graph)
{
    block_files files;
    write_vectors<float>(files.stem + ".data", 11, 2);
    write_graph(files.stem + ".graph", {{1, 2}, {0}, {0, 3}, {2}, {}, {6}, {5}, {}, {9, 10}, {8}, {8}});
    diskann::fbin_file_t data(files.stem + ".data");
    diskann::disk_builder_extra_opts_t opts;
    opts.block_assigning_algo = "nns_max";
    const int prior_threads = omp_get_max_threads();
    omp_set_num_threads(16); // deliberately more workers than blocks
    auto mapping = diskann::assign_points_to_blocks<float>(data, "", files.stem + ".graph", diskann::Metric::L2,
                                                            4, opts, false);
    omp_set_num_threads(prior_threads);
    mapping.validate();
    BOOST_CHECK_EQUAL(mapping.block_idxs(2).size(), 3);
}

BOOST_AUTO_TEST_CASE(fixed_degree_high_contention_graph)
{
    block_files files;
    write_vectors<float>(files.stem + ".data", 12, 2);
    std::vector<std::vector<uint32_t>> graph(12);
    for (uint32_t i = 0; i < graph.size(); ++i)
        graph[i] = {(i + 1) % 12, (i + 2) % 12};
    write_graph(files.stem + ".graph", graph);
    diskann::fbin_file_t data(files.stem + ".data");
    diskann::disk_builder_extra_opts_t opts;
    opts.block_assigning_algo = "nns_max";
    const int prior_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    auto baseline = diskann::assign_points_to_blocks<float>(data, "", files.stem + ".graph", diskann::Metric::L2,
                                                             3, opts, false);
    omp_set_num_threads(8);
    auto parallel = diskann::assign_points_to_blocks<float>(data, "", files.stem + ".graph", diskann::Metric::L2,
                                                             3, opts, false);
    omp_set_num_threads(prior_threads);
    baseline.validate();
    parallel.validate();
    const uint64_t baseline_score = locality_score(baseline, graph);
    const uint64_t parallel_score = locality_score(parallel, graph);
    BOOST_TEST_MESSAGE("locality edges: one_thread=" << baseline_score << ", parallel=" << parallel_score);
    BOOST_CHECK_GE(parallel_score * 2, baseline_score); // no material (>50%) regression on the contention fixture
}

BOOST_AUTO_TEST_CASE(l2_reranking_selects_the_centroid_nearest_graph_candidate)
{
    run_l2_reranking_type<float>();
    run_l2_reranking_type<int8_t>();
    run_l2_reranking_type<uint8_t>();
    run_l2_reranking_type<diskann::float16_t>();
}

BOOST_AUTO_TEST_CASE(cluster_topk_and_explicit_data_types)
{
    run_cluster_assignment_type<float>();
    run_cluster_assignment_type<int8_t>();
    run_cluster_assignment_type<uint8_t>();
    run_cluster_assignment_type<diskann::float16_t>();
}

BOOST_AUTO_TEST_SUITE_END()
