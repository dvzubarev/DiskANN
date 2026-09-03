// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <boost/test/unit_test.hpp>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include "fp16_type.h"
#include "pq_flash_index.h"
#include "scratch.h"

BOOST_AUTO_TEST_SUITE(ScratchCacheTests)

BOOST_AUTO_TEST_CASE(neighbor_queue_batch_insert_matches_individual_inserts)
{
    diskann::NeighborPriorityQueue individual(6);
    diskann::NeighborPriorityQueue batched(6);
    for (const diskann::Neighbor neighbor : {diskann::Neighbor(1, 1.0f), diskann::Neighbor(3, 3.0f),
                                             diskann::Neighbor(5, 5.0f)})
    {
        individual.insert(neighbor);
        batched.insert(neighbor);
    }
    BOOST_TEST(individual.closest_unexpanded().id == batched.closest_unexpanded().id);

    std::vector<diskann::Neighbor> neighbors = {
        diskann::Neighbor(2, 2.0f), diskann::Neighbor(4, 4.0f),
        diskann::Neighbor(6, 6.0f), diskann::Neighbor(7, 7.0f)};
    for (const auto &neighbor : neighbors)
        individual.insert(neighbor);
    batched.insert_batch(neighbors);

    BOOST_REQUIRE_EQUAL(individual.size(), batched.size());
    for (size_t i = 0; i < individual.size(); ++i)
    {
        BOOST_TEST(individual[i].id == batched[i].id);
        BOOST_TEST(individual[i].distance == batched[i].distance);
        BOOST_TEST(individual[i].expanded == batched[i].expanded);
    }
    while (individual.has_unexpanded_node())
    {
        BOOST_REQUIRE(batched.has_unexpanded_node());
        BOOST_TEST(individual.closest_unexpanded().id == batched.closest_unexpanded().id);
    }
    BOOST_TEST(!batched.has_unexpanded_node());
}

BOOST_AUTO_TEST_CASE(block_point_distance_filter_uses_full_retset_quantile)
{
    diskann::NeighborPriorityQueue retset(4);
    retset.insert(diskann::Neighbor(1, 1.0f));
    retset.insert(diskann::Neighbor(2, 2.0f));
    retset.insert(diskann::Neighbor(3, 3.0f));

    diskann::search_extra_args args;
    args.block_points_distance_threshold_multiplier = 1.25f;
    args.block_points_distance_threshold_quantile = 0.5f;
    // Do not filter while the list is still gathering its first L candidates.
    BOOST_TEST(args.block_point_passes_distance_filter(100.0f, retset, diskann::Metric::L2));

    retset.insert(diskann::Neighbor(4, 4.0f));
    BOOST_TEST(args.block_point_passes_distance_filter(2.5f, retset, diskann::Metric::L2));
    BOOST_TEST(!args.block_point_passes_distance_filter(2.51f, retset, diskann::Metric::L2));

    args.block_points_distance_threshold_quantile = 1.0f;
    BOOST_TEST(args.block_point_passes_distance_filter(5.0f, retset, diskann::Metric::L2));
    BOOST_TEST(!args.block_point_passes_distance_filter(5.01f, retset, diskann::Metric::L2));
    // The distance ordering is only valid for L2.
    BOOST_TEST(args.block_point_passes_distance_filter(100.0f, retset, diskann::Metric::INNER_PRODUCT));
}

BOOST_AUTO_TEST_CASE(vector_io_arena_grows_without_moving_live_buffers_and_reuses_slots)
{
    diskann::SSDQueryScratch<float> scratch(32, 64);
    scratch.reserve_vector_io_buffers(2, 8192, 4096);
    auto *first = static_cast<std::byte *>(scratch.acquire_vector_io_buffer(4096, 4096));
    first[0] = std::byte{0x2a};

    auto *second = static_cast<std::byte *>(scratch.acquire_vector_io_buffer(8192, 4096));
    BOOST_TEST(first != second);
    BOOST_TEST(std::to_integer<unsigned>(first[0]) == 0x2au);
    BOOST_TEST(reinterpret_cast<uintptr_t>(first) % 4096 == 0u);
    BOOST_TEST(reinterpret_cast<uintptr_t>(second) % 4096 == 0u);

    scratch.release_vector_io_buffer(first);
    BOOST_TEST(scratch.acquire_vector_io_buffer(4096, 4096) == first);

    scratch.reset();
    BOOST_TEST(scratch.acquire_vector_io_buffer(4096, 4096) == first);
    BOOST_TEST(scratch.acquire_vector_io_buffer(4096, 4096) == second);
}

BOOST_AUTO_TEST_CASE(graph_io_arena_can_be_preallocated_and_reuses_released_slots)
{
    diskann::SSDQueryScratch<float> scratch(32, 64);
    scratch.reserve_graph_io_buffers(3, 4096, 4096);

    const auto first = scratch.acquire_graph_io_buffer(4096, 4096);
    const auto second = scratch.acquire_graph_io_buffer(4096, 4096);
    const auto third = scratch.acquire_graph_io_buffer(4096, 4096);
    BOOST_TEST(first.data != second.data);
    BOOST_TEST(second.data != third.data);
    BOOST_TEST(reinterpret_cast<uintptr_t>(first.data) % 4096 == 0u);
    BOOST_TEST(reinterpret_cast<uintptr_t>(second.data) % 4096 == 0u);
    BOOST_TEST(reinterpret_cast<uintptr_t>(third.data) % 4096 == 0u);

    scratch.release_graph_io_buffer(second.slot);
    const auto reused = scratch.acquire_graph_io_buffer(4096, 4096);
    BOOST_TEST(reused.slot == second.slot);
    BOOST_TEST(reused.data == second.data);
}

BOOST_AUTO_TEST_CASE(float16_insert_copies_only_the_coordinate)
{
    constexpr size_t dim = 4;
    constexpr uint32_t degree = 2;
    constexpr diskann::float16_t sentinel = static_cast<diskann::float16_t>(-123.0f);

    diskann::cache_t<diskann::float16_t> cache(dim, degree);
    cache.resize(2, true);
    std::fill(cache.coord_cache_buf_.begin(), cache.coord_cache_buf_.end(), sentinel);

    // Keep a second coordinate's worth of readable source memory so this
    // test detects an oversized copy by checking the destination guard.
    diskann::float16_t coords[2 * dim] = {
        static_cast<diskann::float16_t>(1.0f), static_cast<diskann::float16_t>(2.0f),
        static_cast<diskann::float16_t>(3.0f), static_cast<diskann::float16_t>(4.0f),
        static_cast<diskann::float16_t>(5.0f), static_cast<diskann::float16_t>(6.0f),
        static_cast<diskann::float16_t>(7.0f), static_cast<diskann::float16_t>(8.0f)};
    uint32_t neighbors[degree] = {10, 20};

    BOOST_REQUIRE(cache.insert(7, coords, dim, neighbors, degree));

    const auto cached = cache.lookup_coord(7);
    BOOST_REQUIRE_EQUAL(cached.size(), dim);
    for (size_t i = 0; i < dim; ++i)
        BOOST_TEST(static_cast<float>(cached[i]) == static_cast<float>(coords[i]));
    for (size_t i = dim; i < 2 * dim; ++i)
        BOOST_TEST(static_cast<float>(cache.coord_cache_buf_[i]) == static_cast<float>(sentinel));
}

BOOST_AUTO_TEST_CASE(opaque_payload_cache_preserves_packed_codes)
{
    diskann::cache_t<float> cache(/*dim=*/8, /*degree=*/3);
    cache.resize(/*max_sz=*/2, /*cache_coordinates=*/true, /*payload_bytes=*/5);
    const uint8_t code[5] = {3, 1, 4, 1, 5};
    const uint32_t neighbors[3] = {8, 9, 10};

    BOOST_REQUIRE(cache.insert_payload(7, code, sizeof(code), neighbors, 3));
    const auto payload = cache.payload_cache_.find(7);
    BOOST_REQUIRE(payload != cache.payload_cache_.end());
    BOOST_TEST(std::equal(code, code + sizeof(code), payload->second));
    const auto nhood = cache.lookup_nns(7);
    BOOST_REQUIRE_EQUAL(nhood.size(), 3u);
    BOOST_TEST(std::equal(neighbors, neighbors + 3, nhood.begin()));
    BOOST_TEST(cache.coord_cache_.empty());
}

BOOST_AUTO_TEST_SUITE_END()
