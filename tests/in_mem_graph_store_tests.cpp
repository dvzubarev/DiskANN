// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <boost/test/unit_test.hpp>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "in_mem_graph_store.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace
{
struct graph_file
{
    graph_file()
    {
        static std::atomic<uint32_t> serial{0};
        path = (std::filesystem::temp_directory_path() /
                ("diskann-in-mem-graph-store-test-" + std::to_string(serial.fetch_add(1)) + ".index"))
                   .string();
    }

    ~graph_file()
    {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    std::string path;
};
} // namespace

BOOST_AUTO_TEST_SUITE(in_mem_graph_store_tests)

BOOST_AUTO_TEST_CASE(saved_header_contains_final_maximum_degree)
{
    graph_file file;
    diskann::InMemGraphStore graph(3, 4);

    std::vector<diskann::location_t> transient_neighbors{1, 2, 0, 1};
    graph.set_neighbours(0, transient_neighbors);

    std::vector<diskann::location_t> final_neighbors_0{1};
    std::vector<diskann::location_t> final_neighbors_1{0, 2};
    std::vector<diskann::location_t> final_neighbors_2{1};
    graph.set_neighbours(0, final_neighbors_0);
    graph.set_neighbours(1, final_neighbors_1);
    graph.set_neighbours(2, final_neighbors_2);

    BOOST_REQUIRE_EQUAL(graph.store(file.path, 3, 0, 0), 52);

    std::ifstream input(file.path, std::ios::binary);
    BOOST_REQUIRE(input);
    uint64_t unused_file_size = 0;
    uint32_t saved_max_degree = 0;
    input.read(reinterpret_cast<char *>(&unused_file_size), sizeof(unused_file_size));
    input.read(reinterpret_cast<char *>(&saved_max_degree), sizeof(saved_max_degree));

    BOOST_REQUIRE(input);
    BOOST_CHECK_EQUAL(saved_max_degree, 2);
}

BOOST_AUTO_TEST_SUITE_END()
