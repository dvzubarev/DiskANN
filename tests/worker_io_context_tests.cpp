// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef _WINDOWS

#include <boost/test/unit_test.hpp>

#include <filesystem>
#include <fstream>
#include <string>

#include "worker_io_context.h"

namespace
{
struct WorkerIoFiles
{
    std::filesystem::path graph = std::filesystem::temp_directory_path() / "diskann-worker-graph.bin";
    std::filesystem::path vectors = std::filesystem::temp_directory_path() / "diskann-worker-vectors.bin";
    WorkerIoFiles()
    {
        write(graph, 'g');
        write(vectors, 'v');
    }
    ~WorkerIoFiles()
    {
        std::error_code error;
        std::filesystem::remove(graph, error);
        std::filesystem::remove(vectors, error);
    }
    static void write(const std::filesystem::path &path, char value)
    {
        std::string bytes(4 * 4096, value);
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), bytes.size());
    }
};

struct AlignedBuffer
{
    explicit AlignedBuffer(size_t size)
    {
        if (posix_memalign(&data, 4096, size) != 0)
            throw std::bad_alloc();
    }
    ~AlignedBuffer() { std::free(data); }
    void *data = nullptr;
};
} // namespace

BOOST_AUTO_TEST_SUITE(worker_io_context_tests)

BOOST_AUTO_TEST_CASE(reads_both_files_and_reuses_context)
{
    WorkerIoFiles files;
    try
    {
        diskann::WorkerIoContext context;
        diskann::WorkerIoContext::Options options;
        options.queue_depth = 8;
        context.initialize(files.graph.string(), files.vectors.string(), options);

        diskann::WorkerIoContext::Request graph;
        diskann::WorkerIoContext::Request vector;
        AlignedBuffer graph_buffer(4096);
        AlignedBuffer vector_buffer(4096);
        auto query = context.begin_query();
        context.submit(graph, diskann::WorkerIoContext::FileClass::graph, 4096, 4096, graph_buffer.data);
        context.submit(vector, diskann::WorkerIoContext::FileClass::vector, 4096, 4096, vector_buffer.data);
        diskann::WorkerIoContext::Request *requests[] = {&graph, &vector};
        context.wait_all(requests);
        BOOST_TEST(static_cast<char>(*graph.data()) == 'g');
        BOOST_TEST(static_cast<char>(*vector.data()) == 'v');
        BOOST_TEST(query.max_vector_inflight() == 1u);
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

BOOST_AUTO_TEST_CASE(propagates_short_reads_and_rejects_unaligned_io)
{
    WorkerIoFiles files;
    try
    {
        diskann::WorkerIoContext context;
        context.initialize(files.graph.string(), files.vectors.string(), {});
        diskann::WorkerIoContext::Request short_read;
        diskann::WorkerIoContext::Request unaligned;
        AlignedBuffer buffer(4096);
        auto query = context.begin_query();
        BOOST_CHECK_THROW(context.submit(unaligned, diskann::WorkerIoContext::FileClass::graph,
                                         1, 4096, buffer.data), std::invalid_argument);
        context.submit(short_read, diskann::WorkerIoContext::FileClass::graph,
                       4 * 4096, 4096, buffer.data);
        diskann::WorkerIoContext::Request *requests[] = {&short_read};
        context.wait_all(requests);
        BOOST_CHECK_THROW(short_read.data(), std::runtime_error);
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

BOOST_AUTO_TEST_SUITE_END()
#endif
