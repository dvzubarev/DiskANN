// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <boost/test/unit_test.hpp>

#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/hamming.h>
#include <cuda_runtime_api.h>

#include "distance.h"
#include "distance_dispatch.h"
#include "faiss_codec.h"
#include "faiss_rq_distance.h"
#include "rq_gpu_distance.h"
#include "ann_exception.h"

BOOST_AUTO_TEST_SUITE(distance_tests)

BOOST_AUTO_TEST_CASE(avx2_l2_handles_unaligned_vectors_and_non_multiple_dimensions)
{
    constexpr uint32_t dim = 201;
    // Offset both pointers differently to model packed disk records whose raw
    // vector payloads are not guaranteed to start at a 32-byte boundary.
    std::vector<float> left_storage(dim + 8, 0.0f);
    std::vector<float> right_storage(dim + 8, 0.0f);
    float *left = left_storage.data() + 1;
    float *right = right_storage.data() + 2;
    left[dim - 1] = 2.0f;
    right[dim - 1] = -3.0f;

    BOOST_CHECK_CLOSE(diskann::l2_float_avx2(left, right, dim), 25.0f, 1e-5f);
}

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

template <typename CodeT>
void check_rq_lut_distance(uint32_t lut_stride)
{
    constexpr uint32_t max_M = 33;
    std::vector<CodeT> codes(max_M);
    std::vector<float> lut(static_cast<size_t>(max_M) * lut_stride);
    for (uint32_t m = 0; m < max_M; ++m)
    {
        codes[m] = static_cast<CodeT>((m * 37 + 11) % lut_stride);
        for (uint32_t i = 0; i < lut_stride; ++i)
        {
            const int value = static_cast<int>((m * 13 + i * 7) % 31) - 15;
            lut[static_cast<size_t>(m) * lut_stride + i] = static_cast<float>(value) * 0.0625f;
        }
    }

    const std::vector<uint32_t> stage_counts = {0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33};
    for (uint32_t M : stage_counts)
    {
        float expected = 0.0f;
        for (uint32_t m = 0; m < M; ++m)
            expected += lut[static_cast<size_t>(m) * lut_stride + codes[m]];

        float avx2;
        float dispatched;
        if constexpr (std::is_same_v<CodeT, uint8_t>)
        {
            avx2 = diskann::rq_lut_distance_uint8_avx2(codes.data(), lut.data(), M, lut_stride);
            dispatched = diskann::rq_lut_distance_dispatch(codes.data(), lut.data(), M, lut_stride);
            if (__builtin_cpu_supports("avx512f"))
            {
                const float avx512 =
                    diskann::rq_lut_distance_uint8_avx512(codes.data(), lut.data(), M, lut_stride);
                BOOST_CHECK_SMALL(avx512 - expected, 1e-5f);
            }
        }
        else
        {
            avx2 = diskann::rq_lut_distance_uint16_avx2(codes.data(), lut.data(), M, lut_stride);
            dispatched = diskann::rq_lut_distance_dispatch(codes.data(), lut.data(), M, lut_stride);
            if (__builtin_cpu_supports("avx512f"))
            {
                const float avx512 =
                    diskann::rq_lut_distance_uint16_avx512(codes.data(), lut.data(), M, lut_stride);
                BOOST_CHECK_SMALL(avx512 - expected, 1e-5f);
            }
        }
        BOOST_CHECK_SMALL(avx2 - expected, 1e-5f);
        BOOST_CHECK_SMALL(dispatched - expected, 1e-5f);

        std::vector<CodeT> codes1 = codes;
        std::vector<CodeT> codes2 = codes;
        std::vector<CodeT> codes3 = codes;
        for (uint32_t m = 0; m < max_M; ++m)
        {
            codes1[m] = static_cast<CodeT>((m * 17 + 3) % lut_stride);
            codes2[m] = static_cast<CodeT>((m * 29 + 5) % lut_stride);
            codes3[m] = static_cast<CodeT>((m * 43 + 7) % lut_stride);
        }
        float expected4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const CodeT *batch_codes[4] = {codes.data(), codes1.data(), codes2.data(), codes3.data()};
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < 4; ++j)
                expected4[j] += lut[static_cast<size_t>(m) * lut_stride + batch_codes[j][m]];

        float actual4[4];
        diskann::rq_lut_distances_4_dispatch(batch_codes[0], batch_codes[1], batch_codes[2], batch_codes[3],
                                              lut.data(), M, lut_stride, actual4);
        for (uint32_t j = 0; j < 4; ++j)
            BOOST_CHECK_SMALL(actual4[j] - expected4[j], 1e-5f);
    }
}

BOOST_AUTO_TEST_CASE(rq_lut_distance_vectorizes_unpacked_uint8_and_uint16_codes)
{
    check_rq_lut_distance<uint8_t>(256);
    check_rq_lut_distance<uint16_t>(1024);
}

BOOST_AUTO_TEST_CASE(centered_faiss_codecs_are_rejected)
{
    BOOST_CHECK_NO_THROW(diskann::validate_faiss_factory_string("RQ2x4_Nqint8"));
    BOOST_CHECK_THROW(diskann::validate_faiss_factory_string("zmRQ2x4_Nqint8"), diskann::ANNException);

    const std::vector<float> zero_centroid(8, 0.0f);
    BOOST_CHECK_NO_THROW(diskann::validate_faiss_centroid(zero_centroid.data(), zero_centroid.size()));

    std::vector<float> nonzero_centroid(8, 0.0f);
    nonzero_centroid[3] = 4.25f;
    BOOST_CHECK_THROW(diskann::validate_faiss_centroid(nonzero_centroid.data(), nonzero_centroid.size()),
                      diskann::ANNException);
}

BOOST_AUTO_TEST_CASE(rq_packed_and_unpacked_lut_match_faiss_distance_computer)
{
    constexpr size_t dim = 8;
    constexpr size_t train_count = 640;
    constexpr size_t base_count = 7;

    std::vector<float> training(train_count * dim);
    for (size_t i = 0; i < train_count; ++i)
        for (size_t d = 0; d < dim; ++d)
            training[i * dim + d] =
                10.0f + static_cast<float>((i * 17 + d * 31 + (i * d) % 23) % 101) * 0.125f;

    faiss::IndexResidualQuantizer index(
        dim, 2, 4, faiss::METRIC_L2, faiss::AdditiveQuantizer::ST_norm_qint8);
    index.rq.cp.niter = 4;
    index.train(train_count, training.data());
    index.add(base_count, training.data() + 37 * dim);

    std::vector<float> query(dim);
    for (size_t d = 0; d < dim; ++d)
        query[d] = 13.0f + static_cast<float>((d * 19 + 7) % 29) * 0.2f;

    std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(index.get_FlatCodesDistanceComputer());
    dc->set_query(query.data());

    faiss::AdditiveQuantizer *aq = index.aq;
    std::vector<float> lut(aq->total_codebook_size);
    aq->compute_LUT(1, query.data(), lut.data());
    const float query_norm = faiss::fvec_norm_L2sqr(query.data(), dim);

    std::vector<uint8_t> unpacked(aq->M);
    for (size_t i = 0; i < base_count; ++i)
    {
        const uint8_t *packed_code = index.codes.data() + i * index.code_size;
        const float expected = dc->distance_to_code(packed_code);
        const float packed = query_norm + diskann::dist_from_LUT_unpack_codes(aq, packed_code, lut.data());

        faiss::BitstringReader reader(packed_code, aq->code_size);
        for (size_t m = 0; m < aq->M; ++m)
            unpacked[m] = static_cast<uint8_t>(reader.read(aq->nbits[m]));
        const uint8_t norm = static_cast<uint8_t>(reader.read(8));
        const float unpacked_distance = query_norm + diskann::dist_from_LUT(aq, unpacked.data(), norm, lut.data());

        BOOST_CHECK_SMALL(packed - expected, 1e-4f);
        BOOST_CHECK_SMALL(unpacked_distance - expected, 1e-4f);
    }
}

BOOST_AUTO_TEST_CASE(rq_gpu_lut_distance_matches_scalar_accumulation)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    {
        BOOST_TEST_MESSAGE("CUDA device unavailable; skipping RQ GPU distance test");
        return;
    }

    constexpr uint32_t stages = 5;
    constexpr uint32_t stride = 16;
    constexpr size_t count = 257;
    constexpr float norm_min = 2.0f;
    constexpr float norm_max = 18.0f;
    constexpr float query_norm = 7.25f;

    std::vector<uint8_t> codes(count * stages);
    std::vector<uint8_t> norms(count);
    std::vector<uint32_t> ids(count);
    std::vector<float> lut(stages * stride);
    for (size_t i = 0; i < count; ++i)
    {
        ids[i] = static_cast<uint32_t>((i * 37) % count);
        norms[i] = static_cast<uint8_t>((i * 29) & 255);
        for (uint32_t m = 0; m < stages; ++m)
            codes[i * stages + m] = static_cast<uint8_t>((i * 11 + m * 7) % stride);
    }
    for (size_t i = 0; i < lut.size(); ++i)
        lut[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;

    float *device_lut = nullptr;
    BOOST_REQUIRE_EQUAL(cudaMalloc(reinterpret_cast<void **>(&device_lut), lut.size() * sizeof(float)),
                        cudaSuccess);
    BOOST_REQUIRE_EQUAL(cudaMemcpy(device_lut, lut.data(), lut.size() * sizeof(float),
                                   cudaMemcpyHostToDevice), cudaSuccess);

    auto gpu = diskann::RqGpuDistance::create(0, stages, stride, norm_min, norm_max,
                                               /*worker_count=*/2, /*initial_vectors=*/32);
    std::vector<float> actual(count);
    gpu->compute(1, codes.data(), norms.data(), ids.data(), ids.size(), device_lut,
                 query_norm, actual.data());

    for (size_t i = 0; i < count; ++i)
    {
        const uint32_t id = ids[i];
        float inner_product = 0.0f;
        for (uint32_t m = 0; m < stages; ++m)
            inner_product += lut[m * stride + codes[id * stages + m]];
        const float decoded_norm = (static_cast<float>(norms[id]) + 0.5f) / 256.0f *
                                       (norm_max - norm_min) + norm_min;
        const float expected = query_norm + decoded_norm - 2.0f * inner_product;
        BOOST_CHECK_SMALL(actual[i] - expected, 1e-5f);
    }

    gpu.reset();

    // More than eight workers selects the inter-query slot batcher. Exercise
    // concurrent requests and chunking with worker-specific query norms.
    constexpr uint32_t workers = 12;
    auto batched_gpu = diskann::RqGpuDistance::create(
        0, stages, stride, norm_min, norm_max, workers, /*initial_vectors=*/32);
    std::vector<std::vector<float>> batched_results(workers, std::vector<float>(count));
    std::vector<std::thread> threads;
    for (uint32_t worker = 0; worker < workers; ++worker)
        threads.emplace_back([&, worker]
        {
            batched_gpu->compute(worker, codes.data(), norms.data(), ids.data(), ids.size(),
                                 device_lut, query_norm + worker, batched_results[worker].data());
        });
    for (std::thread &thread : threads)
        thread.join();
    for (uint32_t worker = 0; worker < workers; ++worker)
        for (size_t i = 0; i < count; ++i)
            BOOST_CHECK_SMALL(batched_results[worker][i] - actual[i] - worker, 1e-5f);

    batched_gpu.reset();
    BOOST_CHECK_EQUAL(cudaFree(device_lut), cudaSuccess);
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
