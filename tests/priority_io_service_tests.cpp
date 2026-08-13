// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef _WINDOWS

#include <boost/test/unit_test.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "defaults.h"
#include "priority_io_service.h"

namespace
{
struct PriorityIoFiles
{
    std::filesystem::path graph = std::filesystem::temp_directory_path() / "diskann-priority-graph.bin";
    std::filesystem::path vectors = std::filesystem::temp_directory_path() / "diskann-priority-vectors.bin";
    PriorityIoFiles()
    {
        write(graph, 'g'); write(vectors, 'v');
    }
    ~PriorityIoFiles()
    {
        std::error_code error; std::filesystem::remove(graph, error); std::filesystem::remove(vectors, error);
    }
    static void write(const std::filesystem::path &path, char value)
    {
        std::string bytes(4 * 4096, value);
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), bytes.size());
    }
};
} // namespace

BOOST_AUTO_TEST_SUITE(priority_io_service_tests)

BOOST_AUTO_TEST_CASE(real_io_uring_reads_both_files_and_drains_query)
{
    PriorityIoFiles files;
    try
    {
        diskann::PriorityIoService service(files.graph.string(), files.vectors.string(), {16, 2, false});
        auto query = service.begin_query();
        auto vector = service.submit_vector(query, 4096, 4096);
        auto graph = service.submit_graph({{4096, 4096}});
        graph.wait();
        service.wait_query_vectors(query);
        BOOST_TEST(static_cast<char>(*graph.requests().front().data()) == 'g');
        BOOST_TEST(static_cast<char>(*vector.data()) == 'v');
        BOOST_TEST(!query.has_outstanding());
        BOOST_TEST(query.max_inflight() <= 2u);
    }
    catch (const std::exception &error)
    {
        const std::string message = error.what();
        if (message.find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("Skipped: kernel/container disables io_uring: " << message);
            return;
        }
        throw;
    }
}

BOOST_AUTO_TEST_CASE(scheduler_overtakes_reserves_capacity_and_promotes)
{
    PriorityIoFiles files;
    try
    {
        // Pause before enqueueing so ordering assertions do not depend on disk timing.
        diskann::PriorityIoService service(files.graph.string(), files.vectors.string(), {8, 2, false, true});
        auto low_query = service.begin_query();
        auto low0 = service.submit_vector(low_query, 4096, 4096);
        auto low1 = service.submit_vector(low_query, 8192, 4096);
        auto low2 = service.submit_vector(low_query, 12288, 4096);
        BOOST_TEST(!low0.ready()); // submission returned without waiting for a CQE

        auto graph = service.submit_graph({{4096, 4096}});
        service.resume();
        graph.wait();
        service.wait_query_vectors(low_query);

        BOOST_TEST(graph.requests().front().issue_sequence() < low0.issue_sequence());
        const auto stats = service.scheduler_stats();
        BOOST_TEST(stats.max_low_vector_inflight <= 2u);
        BOOST_TEST(stats.max_vector_inflight <= 2u);
        BOOST_TEST(stats.max_inflight <= 8u);

        diskann::PriorityIoService promoted_service(files.graph.string(), files.vectors.string(),
                                                     {8, 1, false, true});
        auto promoted_query = promoted_service.begin_query();
        auto promoted = promoted_service.submit_vector(promoted_query, 4096, 4096);
        promoted_service.promote_query_vectors(promoted_query);
        promoted_service.resume();
        promoted_service.wait_query_vectors(promoted_query);
        BOOST_TEST(!promoted.issued_as_low_priority());
    }
    catch (const std::exception &error)
    {
        if (std::string(error.what()).find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("Skipped: kernel/container disables io_uring: " << error.what());
            return;
        }
        throw;
    }
}

BOOST_AUTO_TEST_CASE(completion_failures_propagate_to_request_and_query)
{
    PriorityIoFiles files;
    try
    {
        diskann::PriorityIoService service(files.graph.string(), files.vectors.string(), {8, 1, false});
        auto query = service.begin_query();
        // The aligned request starts exactly at EOF and therefore completes short.
        auto vector = service.submit_vector(query, 4 * 4096, 4096);
        BOOST_CHECK_THROW(vector.wait(), std::runtime_error);
        BOOST_CHECK_THROW(service.wait_query_vectors(query), std::runtime_error);
        BOOST_TEST(!query.has_outstanding());

        auto graph = service.submit_graph({{4 * 4096, 4096}});
        BOOST_CHECK_THROW(graph.wait(), std::runtime_error);
    }
    catch (const std::exception &error)
    {
        if (std::string(error.what()).find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("Skipped: kernel/container disables io_uring: " << error.what());
            return;
        }
        throw;
    }
}

BOOST_AUTO_TEST_CASE(rejects_unaligned_direct_io)
{
    PriorityIoFiles files;
    try
    {
        diskann::PriorityIoService service(files.graph.string(), files.vectors.string(), {8, 1, false});
        auto query = service.begin_query();
        BOOST_CHECK_THROW(service.submit_vector(query, 1, 4096), std::invalid_argument);
        BOOST_CHECK_THROW(service.submit_graph({{4096, 100}}), std::invalid_argument);
    }
    catch (const std::runtime_error &error)
    {
        if (std::string(error.what()).find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("Skipped: kernel/container disables io_uring: " << error.what());
            return;
        }
        throw;
    }
}

BOOST_AUTO_TEST_CASE(default_alignment_tracks_runtime_diskann_block_size)
{
    PriorityIoFiles files;
    const uint64_t previous_block_size = diskann::defaults::SECTOR_LEN;
    diskann::defaults::init_block_size(8192);
    diskann::PriorityIoService::Options options;
    diskann::defaults::init_block_size(previous_block_size);
    BOOST_TEST(options.graph_read_alignment == 8192u);
    BOOST_TEST(options.vector_read_alignment == 8192u);

    try
    {
        options.queue_depth = 8;
        options.low_vector_max_inflight = 1;
        diskann::PriorityIoService service(files.graph.string(), files.vectors.string(), options);
        auto query = service.begin_query();
        auto graph = service.submit_graph({{8192, 8192}});
        auto vector = service.submit_vector(query, 8192, 8192);
        graph.wait();
        service.wait_query_vectors(query);
        BOOST_TEST(graph.requests().front().size() == 8192u);
        BOOST_TEST(vector.size() == 8192u);
        BOOST_CHECK_THROW(service.submit_graph({{4096, 4096}}), std::invalid_argument);
    }
    catch (const std::runtime_error &error)
    {
        if (std::string(error.what()).find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("Skipped: kernel/container disables io_uring: " << error.what());
            return;
        }
        throw;
    }
}

BOOST_AUTO_TEST_SUITE_END()
#endif
