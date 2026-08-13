// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>

#include <boost/test/unit_test.hpp>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include "fp16_type.h"
#include "scratch.h"

BOOST_AUTO_TEST_SUITE(ScratchCacheTests)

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

BOOST_AUTO_TEST_SUITE_END()
