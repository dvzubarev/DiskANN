// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

// AVX512 (F + CD + VL + DQ + BW) specializations of the float distance kernels.
//
// This translation unit is compiled with -mavx512f -mavx512cd -mavx512vl
// -mavx512dq -mavx512bw (see src/CMakeLists.txt) and USE_AVX512 defined. It
// provides:
//
//   * 512-bit fp32 kernels (l2_float_avx512, ip_float_avx512) — straightforward
//     widening of the AVX2 `_mm256_*` kernels to `_mm512_*` (16 floats/iter),
//     with a masked tail so any size (not only multiples of 16) is handled.
//
//   * An F16C-style float16 L2 kernel (l2_float16_avx512): load 16 fp16, widen
//     to fp32 with `_mm512_cvtph_ps` (an AVX512F intrinsic — no -mf16c flag
//     needed), compute the L2 in fp32, reduce. Works on every AVX512F CPU.
//     This is the immediately-useful fp16 speedup; native fp16 arithmetic
//     (32 lanes/iter, AVX512_FP16) lives in distance_avx512_spr.cpp and is
//     selected only on CPUs that report avx512fp16.
//
// Kernels are free functions declared in include/distance_dispatch.h and
// selected at runtime by the dispatch initializer in distance.cpp.

#ifdef USE_AVX512

#include <immintrin.h>

#include <cmath>

#include "distance_dispatch.h"

namespace diskann
{

// ------------------------------------------------------------------
// fp32 L2: sum((a-b)^2). 16 floats per iter, masked tail.
// ------------------------------------------------------------------
float l2_float_avx512(const float *a, const float *b, uint32_t size)
{
    __m512 sum = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= size; i += 16)
    {
        __m512 av = _mm512_loadu_ps(a + i);
        __m512 bv = _mm512_loadu_ps(b + i);
        __m512 d = _mm512_sub_ps(av, bv);
        sum = _mm512_fmadd_ps(d, d, sum);
    }
    if (i < size)
    {
        // size - i is in [1, 15]; mask selects exactly those lanes.
        __mmask16 mask = (1u << (size - i)) - 1u;
        __m512 av = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 bv = _mm512_maskz_loadu_ps(mask, b + i);
        __m512 d = _mm512_sub_ps(av, bv);
        sum = _mm512_fmadd_ps(d, d, sum);
    }
    return _mm512_reduce_add_ps(sum);
}

// ------------------------------------------------------------------
// fp32 Inner Product: sum(a*b). Same shape as L2.
// ------------------------------------------------------------------
float ip_float_avx512(const float *a, const float *b, uint32_t size)
{
    __m512 sum = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= size; i += 16)
    {
        __m512 av = _mm512_loadu_ps(a + i);
        __m512 bv = _mm512_loadu_ps(b + i);
        sum = _mm512_fmadd_ps(av, bv, sum);
    }
    if (i < size)
    {
        __mmask16 mask = (1u << (size - i)) - 1u;
        __m512 av = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 bv = _mm512_maskz_loadu_ps(mask, b + i);
        sum = _mm512_fmadd_ps(av, bv, sum);
    }
    return _mm512_reduce_add_ps(sum);
}

// ------------------------------------------------------------------
// fp16 L2 via F16C-style conversion (AVX512F only, no -mf16c needed):
// load 16 fp16 (256 bits) -> widen to 16 fp32 with _mm512_cvtph_ps ->
// compute L2 in fp32 -> reduce. Masked tail handles any remainder.
// ------------------------------------------------------------------
float l2_float16_avx512(const float16_t *a, const float16_t *b, uint32_t length)
{
    __m512 sum = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= length; i += 16)
    {
        __m256i ah = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        __m512 av = _mm512_cvtph_ps(ah);
        __m512 bv = _mm512_cvtph_ps(bh);
        __m512 d = _mm512_sub_ps(av, bv);
        sum = _mm512_fmadd_ps(d, d, sum);
    }
    if (i < length)
    {
        // length - i in [1, 15]: load 16 fp16 with a lane mask, zeroing the rest.
        __mmask16 mask = (1u << (length - i)) - 1u;
        __m256i ah = _mm256_maskz_loadu_epi16(mask, a + i);
        __m256i bh = _mm256_maskz_loadu_epi16(mask, b + i);
        __m512 av = _mm512_cvtph_ps(ah);
        __m512 bv = _mm512_cvtph_ps(bh);
        __m512 d = _mm512_sub_ps(av, bv);
        sum = _mm512_fmadd_ps(d, d, sum);
    }
    return _mm512_reduce_add_ps(sum);
}

// ------------------------------------------------------------------
// uint8 L2: 32 bytes/iter. Same scheme as the AVX2 kernel but 512-bit:
// widen 32 uint8 -> 32 int16 with _mm512_cvtepu8_epi16, subtract in int16,
// _mm512_madd_epi16(diff, diff) squares pairs into 16 int32 lanes,
// accumulate in a __m512i, reduce, scalar tail for size % 32.
// ------------------------------------------------------------------
float l2_uint8_avx512(const uint8_t *a, const uint8_t *b, uint32_t size)
{
    __m512i acc = _mm512_setzero_si512();
    uint32_t i = 0;
    for (; i + 32 <= size; i += 32)
    {
        __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        __m512i a16 = _mm512_cvtepu8_epi16(a8);
        __m512i b16 = _mm512_cvtepu8_epi16(b8);
        __m512i diff = _mm512_sub_epi16(a16, b16);
        __m512i sq = _mm512_madd_epi16(diff, diff);
        acc = _mm512_add_epi32(acc, sq);
    }
    int32_t result = _mm512_reduce_add_epi32(acc);
    // Scalar tail (size % 32, in [0, 31]).
    for (; i < size; i++)
    {
        int32_t d = (int32_t)((int16_t)a[i] - (int16_t)b[i]);
        result += d * d;
    }
    return (float)result;
}

// ------------------------------------------------------------------
// PQ query centering and optional OPQ rotation. The rotation matrix is laid
// out by input dimension, so this SAXPY-style traversal reads every matrix row
// contiguously and accumulates 16 output dimensions at a time. This avoids the
// cache-hostile strided matrix reads in the original output-major scalar loop.
// ------------------------------------------------------------------
void pq_preprocess_float_avx512(float *query, const float *centroid, const float *rotation,
                                float *rotation_scratch, uint32_t size)
{
    uint32_t i = 0;
    for (; i + 16 <= size; i += 16)
    {
        _mm512_storeu_ps(query + i,
                         _mm512_sub_ps(_mm512_loadu_ps(query + i), _mm512_loadu_ps(centroid + i)));
    }
    if (i < size)
    {
        const __mmask16 mask = (__mmask16)((1u << (size - i)) - 1u);
        _mm512_mask_storeu_ps(query + i, mask,
                              _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, query + i),
                                            _mm512_maskz_loadu_ps(mask, centroid + i)));
    }

    if (rotation == nullptr)
    {
        return;
    }

    i = 0;
    for (; i + 16 <= size; i += 16)
    {
        _mm512_storeu_ps(rotation_scratch + i, _mm512_setzero_ps());
    }
    for (; i < size; ++i)
    {
        rotation_scratch[i] = 0.0f;
    }

    for (uint32_t input = 0; input < size; ++input)
    {
        const __m512 value = _mm512_set1_ps(query[input]);
        const float *row = rotation + static_cast<size_t>(input) * size;
        uint32_t output = 0;
        for (; output + 16 <= size; output += 16)
        {
            const __m512 accumulated = _mm512_loadu_ps(rotation_scratch + output);
            _mm512_storeu_ps(rotation_scratch + output,
                             _mm512_fmadd_ps(value, _mm512_loadu_ps(row + output), accumulated));
        }
        if (output < size)
        {
            const __mmask16 mask = (__mmask16)((1u << (size - output)) - 1u);
            const __m512 accumulated = _mm512_maskz_loadu_ps(mask, rotation_scratch + output);
            const __m512 coefficients = _mm512_maskz_loadu_ps(mask, row + output);
            _mm512_mask_storeu_ps(rotation_scratch + output, mask,
                                  _mm512_fmadd_ps(value, coefficients, accumulated));
        }
    }
}

// ------------------------------------------------------------------
// fp32 normalization: vectorized sum-of-squares followed by scale/copy.
// Unaligned loads/stores and a masked tail support arbitrary query buffers
// and dimensions. A zero vector remains zero.
// ------------------------------------------------------------------
void normalize_float_avx512(const float *source, float *target, uint32_t size)
{
    __m512 sum = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= size; i += 16)
    {
        const __m512 values = _mm512_loadu_ps(source + i);
        sum = _mm512_fmadd_ps(values, values, sum);
    }
    if (i < size)
    {
        const __mmask16 mask = (__mmask16)((1u << (size - i)) - 1u);
        const __m512 values = _mm512_maskz_loadu_ps(mask, source + i);
        sum = _mm512_fmadd_ps(values, values, sum);
    }
    const float norm_squared = _mm512_reduce_add_ps(sum);

    if (norm_squared == 0.0f)
    {
        for (i = 0; i + 16 <= size; i += 16)
        {
            _mm512_storeu_ps(target + i, _mm512_setzero_ps());
        }
        for (; i < size; ++i)
        {
            target[i] = 0.0f;
        }
        return;
    }

    const __m512 inverse_norm = _mm512_set1_ps(1.0f / std::sqrt(norm_squared));
    for (i = 0; i + 16 <= size; i += 16)
    {
        _mm512_storeu_ps(target + i, _mm512_mul_ps(_mm512_loadu_ps(source + i), inverse_norm));
    }
    if (i < size)
    {
        const __mmask16 mask = (__mmask16)((1u << (size - i)) - 1u);
        const __m512 values = _mm512_maskz_loadu_ps(mask, source + i);
        _mm512_mask_storeu_ps(target + i, mask, _mm512_mul_ps(values, inverse_norm));
    }
}

} // namespace diskann

#endif // USE_AVX512
