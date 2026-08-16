// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>
#include <type_traits>

#include "fp16_type.h"

// Dynamic-dispatch declarations for the float / float16 distance kernels.
//
// Each kernel has one implementation per ISA level:
//
//   * AVX2 baseline  (`*_avx2`,    defined in src/distance.cpp)
//     — compiled with -mavx2 -mfma -mf16c (the project's common-code floor;
//       -mf16c is universally available on AVX2 CPUs since Haswell). Always
//       available; the runtime falls back to it on AVX2-only CPUs. The float16
//       baseline uses F16C to widen 8 fp16 -> 8 fp32 and compute in fp32.
//
//   * AVX512         (`*_avx512`,  defined in src/distance_avx512.cpp)
//     — compiled with -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw.
//       512-bit fp32 kernels, plus an F16C-style float16 path that widens 16
//       fp16 to fp32 with _mm512_cvtph_ps (AVX512F) and computes in fp32. This
//       is a further ~2x over the AVX2+F16C path (16 vs 8 lanes/iter) and works
//       on every AVX512F CPU.
//
//   * AVX512_SPR     (`*_avx512_spr`, defined in src/distance_avx512_spr.cpp)
//     — compiled with the AVX512 flags above plus -mavx512fp16. Native fp16
//       arithmetic, 32 fp16 lanes/iter. Selected only when the host CPU
//       reports avx512fp16.
//
// The dispatch initializer (src/distance.cpp, `pick_*_kernel`) selects the
// highest available kernel once via __builtin_cpu_supports and exposes
// thin dispatch wrappers (`*_dispatch`) that indirect through a static
// function pointer — so per-comparison overhead is a single indirect call,
// never a CPUID probe.

namespace diskann
{

// ------------------------------------------------------------------
// Kernel typedefs.
// ------------------------------------------------------------------
using L2FloatKernel = float (*)(const float *a, const float *b, uint32_t size);
using IPFloatKernel = float (*)(const float *a, const float *b, uint32_t size);
using L2Float16Kernel = float (*)(const float16_t *a, const float16_t *b, uint32_t length);
using L2UInt8Kernel = float (*)(const uint8_t *a, const uint8_t *b, uint32_t size);
using NormalizeFloatKernel = void (*)(const float *source, float *target, uint32_t size);
using PQPreprocessFloatKernel = void (*)(float *query, const float *centroid, const float *rotation,
                                         float *rotation_scratch, uint32_t size);
using RQLUTDistanceUInt8Kernel = float (*)(const uint8_t *code, const float *lut, uint32_t M,
                                           uint32_t lut_stride);
using RQLUTDistanceUInt16Kernel = float (*)(const uint16_t *code, const float *lut, uint32_t M,
                                            uint32_t lut_stride);
using RQLUTDistances4UInt8Kernel = void (*)(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                            const uint8_t *code3, const float *lut, uint32_t M,
                                            uint32_t lut_stride, float *results);
using RQLUTDistances4UInt16Kernel = void (*)(const uint16_t *code0, const uint16_t *code1,
                                             const uint16_t *code2, const uint16_t *code3, const float *lut,
                                             uint32_t M, uint32_t lut_stride, float *results);

// ------------------------------------------------------------------
// AVX2 baseline kernels (src/distance.cpp). Always linked; the fallback.
// ------------------------------------------------------------------
float l2_float_avx2(const float *a, const float *b, uint32_t size);
float ip_float_avx2(const float *a, const float *b, uint32_t size);
// F16C-vectorized float16 baseline with a scalar tail.
float l2_float16_avx2(const float16_t *a, const float16_t *b, uint32_t length);
// uint8 L2: widen to int16, subtract, _mm256_madd_epi16 squares pairs to int32.
// 16 bytes/iter; scalar tail for size % 16.
float l2_uint8_avx2(const uint8_t *a, const uint8_t *b, uint32_t size);
// Normalize source into target. Source and target may be the same buffer.
void normalize_float_avx2(const float *source, float *target, uint32_t size);
void pq_preprocess_float_avx2(float *query, const float *centroid, const float *rotation,
                              float *rotation_scratch, uint32_t size);
// RQ LUT accumulation: sum(lut[m * lut_stride + code[m]]).
float rq_lut_distance_uint8_avx2(const uint8_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
float rq_lut_distance_uint16_avx2(const uint16_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
void rq_lut_distances_4_uint8_avx2(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                    const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                    float *results);
void rq_lut_distances_4_uint16_avx2(const uint16_t *code0, const uint16_t *code1, const uint16_t *code2,
                                     const uint16_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                     float *results);

// ------------------------------------------------------------------
// AVX512 kernels (src/distance_avx512.cpp). 512-bit fp32 + F16C-style fp16.
// ------------------------------------------------------------------
float l2_float_avx512(const float *a, const float *b, uint32_t size);
float ip_float_avx512(const float *a, const float *b, uint32_t size);
float l2_float16_avx512(const float16_t *a, const float16_t *b, uint32_t length);
// uint8 L2: 32 bytes/iter via _mm512_cvtepu8_epi16 + _mm512_madd_epi16.
float l2_uint8_avx512(const uint8_t *a, const uint8_t *b, uint32_t size);
void normalize_float_avx512(const float *source, float *target, uint32_t size);
void pq_preprocess_float_avx512(float *query, const float *centroid, const float *rotation,
                                float *rotation_scratch, uint32_t size);
float rq_lut_distance_uint8_avx512(const uint8_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
float rq_lut_distance_uint16_avx512(const uint16_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
void rq_lut_distances_4_uint8_avx512(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                      const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                      float *results);
void rq_lut_distances_4_uint16_avx512(const uint16_t *code0, const uint16_t *code1, const uint16_t *code2,
                                       const uint16_t *code3, const float *lut, uint32_t M,
                                       uint32_t lut_stride, float *results);

// ------------------------------------------------------------------
// AVX512_SPR kernels (src/distance_avx512_spr.cpp). Native fp16 math.
// Selected by pick_l2_float16_kernel() when the host CPU reports
// avx512fp16; otherwise the F16C-style AVX512 path is used.
// ------------------------------------------------------------------
float l2_float16_avx512_spr(const float16_t *a, const float16_t *b, uint32_t length);

// ------------------------------------------------------------------
// Dispatch initializer + wrappers (src/distance.cpp).
//
// `pick_*_kernel()` probes the host CPU once and returns the selected kernel
// function pointer. The `*_dispatch` wrappers cache that pointer in a
// thread-safe static local, so every call costs one indirect call and zero
// CPUID probes. Call sites are the Distance subclass `compare` methods.
// ------------------------------------------------------------------
L2FloatKernel pick_l2_float_kernel();
IPFloatKernel pick_ip_float_kernel();
L2Float16Kernel pick_l2_float16_kernel();
L2UInt8Kernel pick_l2_uint8_kernel();
NormalizeFloatKernel pick_normalize_float_kernel();
PQPreprocessFloatKernel pick_pq_preprocess_float_kernel();
RQLUTDistanceUInt8Kernel pick_rq_lut_distance_uint8_kernel();
RQLUTDistanceUInt16Kernel pick_rq_lut_distance_uint16_kernel();
RQLUTDistances4UInt8Kernel pick_rq_lut_distances_4_uint8_kernel();
RQLUTDistances4UInt16Kernel pick_rq_lut_distances_4_uint16_kernel();

float l2_float_dispatch(const float *a, const float *b, uint32_t size);
float ip_float_dispatch(const float *a, const float *b, uint32_t size);
float l2_float16_dispatch(const float16_t *a, const float16_t *b, uint32_t length);
float l2_uint8_dispatch(const uint8_t *a, const uint8_t *b, uint32_t size);
void normalize_float_dispatch(const float *source, float *target, uint32_t size);
void pq_preprocess_float_dispatch(float *query, const float *centroid, const float *rotation,
                                  float *rotation_scratch, uint32_t size);
float rq_lut_distance_dispatch(const uint8_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
float rq_lut_distance_dispatch(const uint16_t *code, const float *lut, uint32_t M, uint32_t lut_stride);
void rq_lut_distances_4_dispatch(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                 const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                 float *results);
void rq_lut_distances_4_dispatch(const uint16_t *code0, const uint16_t *code1, const uint16_t *code2,
                                 const uint16_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                 float *results);

template <typename T>
inline float l2_dist(const T *a, const T *b, uint32_t size)
{
    if constexpr (std::is_same_v<T, float>)
    {
        return l2_float_dispatch(a, b, size);
    }
    else if constexpr (std::is_same_v<T, float16_t>)
    {
        return l2_float16_dispatch(a, b, size);
    }
    else if constexpr (std::is_same_v<T, uint8_t>)
    {
        return l2_uint8_dispatch(a, b, size);
    }
    else
    {
        float result = 0.0f;
        for (uint32_t i = 0; i < size; i++)
        {
            float d = static_cast<float>(a[i]) - static_cast<float>(b[i]);
            result += d * d;
        }
        return result;
    }
}

} // namespace diskann
