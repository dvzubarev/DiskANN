// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <boost/test/unit_test.hpp>

#include <vector>

#include "distance.h"
#include "distance_dispatch.h"

BOOST_AUTO_TEST_SUITE(distance_tests)

BOOST_AUTO_TEST_CASE(normalized_cosine_preprocesses_arbitrary_length_query)
{
    std::vector<float> query(19);
    for (size_t i = 0; i < query.size(); ++i)
    {
        query[i] = static_cast<float>(static_cast<int>(i) - 9);
    }
    std::vector<float> normalized(query.size(), -1.0f);

    diskann::AVXNormalizedCosineDistanceFloat distance;
    distance.preprocess_query(query.data(), query.size(), normalized.data());

    float norm_squared = 0.0f;
    for (float value : normalized)
    {
        norm_squared += value * value;
    }
    BOOST_CHECK_CLOSE(norm_squared, 1.0f, 1e-4f);

    const float expected_scale = normalized[0] / query[0];
    for (size_t i = 0; i < query.size(); ++i)
    {
        BOOST_CHECK_SMALL(normalized[i] - query[i] * expected_scale, 1e-6f);
    }
}

BOOST_AUTO_TEST_CASE(normalized_cosine_supports_in_place_and_zero_queries)
{
    std::vector<float> query = {3.0f, 4.0f, 0.0f, 0.0f, 0.0f};
    diskann::normalize_float_dispatch(query.data(), query.data(), static_cast<uint32_t>(query.size()));
    BOOST_CHECK_CLOSE(query[0], 0.6f, 1e-4f);
    BOOST_CHECK_CLOSE(query[1], 0.8f, 1e-4f);

    std::vector<float> zero_query(21, 0.0f);
    std::vector<float> normalized(zero_query.size(), 1.0f);
    diskann::normalize_float_dispatch(zero_query.data(), normalized.data(),
                                      static_cast<uint32_t>(zero_query.size()));
    for (float value : normalized)
    {
        BOOST_CHECK_EQUAL(value, 0.0f);
    }
}

BOOST_AUTO_TEST_CASE(pq_preprocess_centers_and_rotates_query)
{
    constexpr uint32_t size = 19;
    std::vector<float> query(size);
    std::vector<float> centroid(size);
    std::vector<float> rotation(size * size);
    for (uint32_t i = 0; i < size; ++i)
    {
        query[i] = static_cast<float>(i + 1);
        centroid[i] = static_cast<float>(i) * 0.125f;
        for (uint32_t output = 0; output < size; ++output)
        {
            rotation[static_cast<size_t>(i) * size + output] =
                static_cast<float>(static_cast<int>((i + 3 * output) % 11) - 5) * 0.0625f;
        }
    }

    std::vector<float> centered(size);
    std::vector<float> expected(size, 0.0f);
    for (uint32_t input = 0; input < size; ++input)
    {
        centered[input] = query[input] - centroid[input];
        for (uint32_t output = 0; output < size; ++output)
        {
            expected[output] += centered[input] * rotation[static_cast<size_t>(input) * size + output];
        }
    }

    std::vector<float> actual(size);
    diskann::pq_preprocess_float_dispatch(query.data(), centroid.data(), rotation.data(), actual.data(), size);
    for (uint32_t i = 0; i < size; ++i)
    {
        BOOST_CHECK_SMALL(query[i] - centered[i], 1e-6f);
        BOOST_CHECK_SMALL(actual[i] - expected[i], 1e-5f);
    }
}

BOOST_AUTO_TEST_SUITE_END()
