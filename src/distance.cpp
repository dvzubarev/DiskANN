// TODO
// CHECK COSINE ON LINUX

#ifdef _WINDOWS
#include <immintrin.h>
#include <smmintrin.h>
#include <tmmintrin.h>
#include <intrin.h>
#else
#include <immintrin.h>
#endif

#include "simd_utils.h"
#include <cosine_similarity.h>
#include <cmath>
#include <iostream>

#include "distance.h"
#include "distance_dispatch.h"
#include "utils.h"
#include "logger.h"
#include "ann_exception.h"

namespace diskann
{

// ==================================================================
// AVX2 baseline kernels (free functions).
//
// The bodies of the float / float16 Distance subclass methods live here as
// plain free functions so the runtime dispatch can swap in higher-ISA
// variants (distance_avx512.cpp / distance_avx512_spr.cpp) without touching
// the class hierarchy. The class methods below are now one-line wrappers.
//
// This TU is compiled at the project's AVX2 floor (-mavx2 -mfma -mf16c
// -msse2, -DUSE_AVX2), so only `_mm256_*` and F16C intrinsics are used. The
// float16 baseline (l2_float16_avx2) widens 8 fp16 -> 8 fp32 via F16C and
// computes in AVX2 fp32; higher-ISA fp16 paths (AVX512 F16C-style, native
// AVX512_FP16) live in the per-ISA TUs.
// ==================================================================

// ---- fp32 L2 -----------------------------------------------------
float l2_float_avx2(const float *a, const float *b, uint32_t size)
{
    float result = 0;
#ifdef USE_AVX2
    uint32_t i = 0;
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= size; i += 8)
    {
        if (i + 16 <= size)
        {
            _mm_prefetch(reinterpret_cast<const char *>(a + i + 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(b + i + 8), _MM_HINT_T0);
        }
        // Disk-layout payloads are not necessarily 32-byte aligned: a packed
        // record begins at payload_bytes + max_degree * sizeof(uint32_t).
        const __m256 a_vec = _mm256_loadu_ps(a + i);
        const __m256 b_vec = _mm256_loadu_ps(b + i);
        const __m256 tmp_vec = _mm256_sub_ps(a_vec, b_vec);
        sum = _mm256_fmadd_ps(tmp_vec, tmp_vec, sum);
    }

    result = _mm256_reduce_add_ps(sum);
    // Raw disk vectors use the logical dimension, which need not be a multiple
    // of eight (for example, 201D vectors have a one-float AVX2 tail).
    for (; i < size; ++i)
    {
        const float difference = a[i] - b[i];
        result += difference * difference;
    }
#else
    for (uint32_t i = 0; i < size; i++)
    {
        result += (a[i] - b[i]) * (a[i] - b[i]);
    }
#endif
    return result;
}

// ---- fp32 Inner Product -----------------------------------------
float ip_float_avx2(const float *a, const float *b, uint32_t size)
{
    float result = 0;

#ifdef __GNUC__
#ifdef USE_AVX2
#define AVX_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm256_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm256_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm256_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm256_add_ps(dest, tmp1);

    __m256 sum;
    __m256 l0, l1;
    __m256 r0, r1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *r = (float *)b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_DOT(e_l, e_r, sum, l0, r0);
    }

    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        AVX_DOT(l, r, sum, l0, r0);
        AVX_DOT(l + 8, r + 8, sum, l1, r1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];
#else
#ifdef __SSE2__
#define SSE_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm128_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm128_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm128_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm128_add_ps(dest, tmp1);
    __m128 sum;
    __m128 l0, l1, l2, l3;
    __m128 r0, r1, r2, r3;
    uint32_t D = (size + 3) & ~3U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = a;
    const float *r = b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR)
    {
    case 12:
        SSE_DOT(e_l + 8, e_r + 8, sum, l2, r2);
    case 8:
        SSE_DOT(e_l + 4, e_r + 4, sum, l1, r1);
    case 4:
        SSE_DOT(e_l, e_r, sum, l0, r0);
    default:
        break;
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        SSE_DOT(l, r, sum, l0, r0);
        SSE_DOT(l + 4, r + 4, sum, l1, r1);
        SSE_DOT(l + 8, r + 8, sum, l2, r2);
        SSE_DOT(l + 12, r + 12, sum, l3, r3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else
    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group)
    {
        dot0 = a[0] * b[0];
        dot1 = a[1] * b[1];
        dot2 = a[2] * b[2];
        dot3 = a[3] * b[3];
        result += dot0 + dot1 + dot2 + dot3;
        a += 4;
        b += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last)
    {
        result += *a++ * *b++;
    }
#endif
#endif
#endif
    return result;
}

// ---- fp16 L2 (F16C-vectorized baseline) -----------------------
// Widens 8 fp16 -> 8 fp32 with _mm256_cvtph_ps (F16C, available on every
// AVX2 CPU since Haswell) and computes the L2 in AVX2 fp32. Scalar tail
// handles lengths that are not a multiple of 8. -mf16c is part of the project's
// common-code floor (CMakeLists.txt), so this TU may use F16C intrinsics
// directly; the higher-ISA paths (native fp16, AVX512_FP16) live in
// distance_avx512.cpp / distance_avx512_spr.cpp.
float l2_float16_avx2(const float16_t *a, const float16_t *b, uint32_t length)
{
    __m256 sum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= length; i += 8)
    {
        __m128i ah = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
        __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
        __m256 av = _mm256_cvtph_ps(ah);
        __m256 bv = _mm256_cvtph_ps(bh);
        __m256 d = _mm256_sub_ps(av, bv);
        sum = _mm256_fmadd_ps(d, d, sum);
    }
    float result = _mm256_reduce_add_ps(sum);
    // Scalar tail (length % 8, in [0, 7]).
    for (; i < length; i++)
    {
        result += ((float)(a[i] - b[i])) * (a[i] - b[i]);
    }
    return result;
}

// ---- uint8 L2 -----------------------------------------------------
// sum((a[i]-b[i])^2). Widens 16 uint8 -> 16 int16 (zero-extend, range
// [0,255]) with _mm256_cvtepu8_epi16, subtracts in int16 (range [-255,255],
// fits), then _mm256_madd_epi16(diff, diff) squares pairs into 8 int32 lanes
// (each lane max 2*65025 = 130050, fits int32). Accumulates in a __m256i,
// horizontal-sums, scalar tail for size % 16. Matches the original cast chain
// `uint8 -> int16 -> diff -> int32 square` exactly.
float l2_uint8_avx2(const uint8_t *a, const uint8_t *b, uint32_t size)
{
#ifdef USE_AVX2
    __m256i acc = _mm256_setzero_si256();
    uint32_t i = 0;
    for (; i + 16 <= size; i += 16)
    {
        __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
        __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
        __m256i a16 = _mm256_cvtepu8_epi16(a8);
        __m256i b16 = _mm256_cvtepu8_epi16(b8);
        __m256i diff = _mm256_sub_epi16(a16, b16);
        __m256i sq = _mm256_madd_epi16(diff, diff);
        acc = _mm256_add_epi32(acc, sq);
    }
    // Horizontal sum of 8 int32 lanes.
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    int32_t result = _mm_cvtsi128_si32(s);
    // Scalar tail (size % 16, in [0, 15]).
    for (; i < size; i++)
    {
        int32_t d = (int32_t)((int16_t)a[i] - (int16_t)b[i]);
        result += d * d;
    }
    return (float)result;
#else
    uint32_t result = 0;
#ifndef _WINDOWS
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
#endif
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
#endif
}

// ---- PQ query preprocessing --------------------------------------
// Center the query and, when requested, multiply by the transposed OPQ
// rotation matrix using contiguous matrix reads and AVX2 FMA.
void pq_preprocess_float_avx2(float *query, const float *centroid, const float *rotation,
                              float *rotation_scratch, uint32_t size)
{
    uint32_t i = 0;
    for (; i + 8 <= size; i += 8)
    {
        _mm256_storeu_ps(query + i,
                         _mm256_sub_ps(_mm256_loadu_ps(query + i), _mm256_loadu_ps(centroid + i)));
    }
    for (; i < size; ++i)
    {
        query[i] -= centroid[i];
    }

    if (rotation == nullptr)
    {
        return;
    }

    i = 0;
    for (; i + 8 <= size; i += 8)
    {
        _mm256_storeu_ps(rotation_scratch + i, _mm256_setzero_ps());
    }
    for (; i < size; ++i)
    {
        rotation_scratch[i] = 0.0f;
    }

    // rotmat_tr stores one contiguous output row for each input dimension.
    // Broadcasting each query value lets us accumulate eight outputs at once.
    for (uint32_t input = 0; input < size; ++input)
    {
        const __m256 value = _mm256_set1_ps(query[input]);
        const float *row = rotation + static_cast<size_t>(input) * size;
        uint32_t output = 0;
        for (; output + 8 <= size; output += 8)
        {
            const __m256 accumulated = _mm256_loadu_ps(rotation_scratch + output);
            _mm256_storeu_ps(rotation_scratch + output,
                             _mm256_fmadd_ps(value, _mm256_loadu_ps(row + output), accumulated));
        }
        for (; output < size; ++output)
        {
            rotation_scratch[output] += query[input] * row[output];
        }
    }
}

// ---- fp32 normalization ------------------------------------------
// Two vectorized passes: accumulate sum-of-squares, then scale and copy.
// A zero vector is kept zero instead of producing NaNs by dividing by zero.
void normalize_float_avx2(const float *source, float *target, uint32_t size)
{
    __m256 sum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= size; i += 8)
    {
        const __m256 values = _mm256_loadu_ps(source + i);
        sum = _mm256_fmadd_ps(values, values, sum);
    }
    float norm_squared = _mm256_reduce_add_ps(sum);
    for (; i < size; ++i)
    {
        norm_squared += source[i] * source[i];
    }

    if (norm_squared == 0.0f)
    {
        for (i = 0; i + 8 <= size; i += 8)
        {
            _mm256_storeu_ps(target + i, _mm256_setzero_ps());
        }
        for (; i < size; ++i)
        {
            target[i] = 0.0f;
        }
        return;
    }

    const __m256 inverse_norm = _mm256_set1_ps(1.0f / std::sqrt(norm_squared));
    for (i = 0; i + 8 <= size; i += 8)
    {
        _mm256_storeu_ps(target + i, _mm256_mul_ps(_mm256_loadu_ps(source + i), inverse_norm));
    }
    const float scalar_inverse_norm = _mm_cvtss_f32(_mm256_castps256_ps128(inverse_norm));
    for (; i < size; ++i)
    {
        target[i] = source[i] * scalar_inverse_norm;
    }
}

// ==================================================================
// RQ LUT accumulation kernels.
//
// Codes are unpacked before search, so each stage is an independent gather
// from a row of the LUT. AVX2 gathers 8 rows at a time; a 4-row path keeps the
// common small-M case vectorized without reading beyond the code buffer.
// ==================================================================
namespace
{
inline float reduce_add_ps_128(__m128 value)
{
    const __m128 pairs = _mm_add_ps(value, _mm_movehl_ps(value, value));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

inline __m256i rq_lut_offsets_8(uint32_t lut_stride)
{
    const int stride = static_cast<int>(lut_stride);
    return _mm256_setr_epi32(0, stride, 2 * stride, 3 * stride, 4 * stride, 5 * stride, 6 * stride,
                             7 * stride);
}

inline __m128i rq_lut_offsets_4(uint32_t lut_stride)
{
    const int stride = static_cast<int>(lut_stride);
    return _mm_setr_epi32(0, stride, 2 * stride, 3 * stride);
}
} // namespace

float rq_lut_distance_uint8_avx2(const uint8_t *code, const float *lut, uint32_t M, uint32_t lut_stride)
{
    const __m256i offsets8 = rq_lut_offsets_8(lut_stride);
    __m256 partial_sum = _mm256_setzero_ps();
    uint32_t m = 0;
    for (; m + 8 <= M; m += 8)
    {
        const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(code + m));
        const __m256i indices = _mm256_add_epi32(_mm256_cvtepu8_epi32(packed), offsets8);
        partial_sum = _mm256_add_ps(partial_sum, _mm256_i32gather_ps(lut, indices, sizeof(float)));
        lut += static_cast<size_t>(8) * lut_stride;
    }

    float result = _mm256_reduce_add_ps(partial_sum);
    if (m + 4 <= M)
    {
        uint32_t packed_code;
        __builtin_memcpy(&packed_code, code + m, sizeof(packed_code));
        const __m128i indices = _mm_add_epi32(
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(packed_code))), rq_lut_offsets_4(lut_stride));
        result += reduce_add_ps_128(_mm_i32gather_ps(lut, indices, sizeof(float)));
        m += 4;
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        result += lut[code[m]];
        lut += lut_stride;
    }
    return result;
}

float rq_lut_distance_uint16_avx2(const uint16_t *code, const float *lut, uint32_t M, uint32_t lut_stride)
{
    const __m256i offsets8 = rq_lut_offsets_8(lut_stride);
    __m256 partial_sum = _mm256_setzero_ps();
    uint32_t m = 0;
    for (; m + 8 <= M; m += 8)
    {
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(code + m));
        const __m256i indices = _mm256_add_epi32(_mm256_cvtepu16_epi32(packed), offsets8);
        partial_sum = _mm256_add_ps(partial_sum, _mm256_i32gather_ps(lut, indices, sizeof(float)));
        lut += static_cast<size_t>(8) * lut_stride;
    }

    float result = _mm256_reduce_add_ps(partial_sum);
    if (m + 4 <= M)
    {
        const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(code + m));
        const __m128i indices = _mm_add_epi32(_mm_cvtepu16_epi32(packed), rq_lut_offsets_4(lut_stride));
        result += reduce_add_ps_128(_mm_i32gather_ps(lut, indices, sizeof(float)));
        m += 4;
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        result += lut[code[m]];
        lut += lut_stride;
    }
    return result;
}

namespace
{
template <typename CodeT>
void rq_lut_distances_4_avx2_impl(const CodeT *code0, const CodeT *code1, const CodeT *code2,
                                   const CodeT *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                   float *results)
{
    // Vectorize across candidates rather than stages. Each lane remains one
    // candidate throughout, so no horizontal reductions are needed. Four
    // independent accumulators hide gather/add latency for larger M.
    const CodeT *codes[4] = {code0, code1, code2, code3};
    __m128 partial_sums[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
    uint32_t m = 0;
    for (; m + 4 <= M; m += 4)
    {
        for (uint32_t stage = 0; stage < 4; ++stage)
        {
            const __m128i indices = _mm_setr_epi32(static_cast<int>(codes[0][m + stage]),
                                                    static_cast<int>(codes[1][m + stage]),
                                                    static_cast<int>(codes[2][m + stage]),
                                                    static_cast<int>(codes[3][m + stage]));
            partial_sums[stage] = _mm_add_ps(
                partial_sums[stage],
                _mm_i32gather_ps(lut + static_cast<size_t>(stage) * lut_stride, indices, sizeof(float)));
        }
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        const __m128i indices = _mm_setr_epi32(static_cast<int>(codes[0][m]), static_cast<int>(codes[1][m]),
                                                static_cast<int>(codes[2][m]), static_cast<int>(codes[3][m]));
        partial_sums[0] = _mm_add_ps(partial_sums[0], _mm_i32gather_ps(lut, indices, sizeof(float)));
        lut += lut_stride;
    }
    const __m128 sums01 = _mm_add_ps(partial_sums[0], partial_sums[1]);
    const __m128 sums23 = _mm_add_ps(partial_sums[2], partial_sums[3]);
    _mm_storeu_ps(results, _mm_add_ps(sums01, sums23));
}
} // namespace

void rq_lut_distances_4_uint8_avx2(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                    const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                    float *results)
{
    rq_lut_distances_4_avx2_impl(code0, code1, code2, code3, lut, M, lut_stride, results);
}

void rq_lut_distances_4_uint16_avx2(const uint16_t *code0, const uint16_t *code1, const uint16_t *code2,
                                     const uint16_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                     float *results)
{
    rq_lut_distances_4_avx2_impl(code0, code1, code2, code3, lut, M, lut_stride, results);
}

// ==================================================================
// Runtime dispatch initializer + wrappers.
//
// `pick_*_kernel()` probes the host CPU exactly once with
// __builtin_cpu_supports and returns the highest-ISA kernel function pointer
// available. The `*_dispatch` wrappers cache that pointer in a thread-safe
// static local, so every distance comparison costs a single indirect call and
// zero CPUID probes.
//
// Gating — always on CPUID feature bits, never on tier labels:
//   * fp32 L2 / IP : avx512f    -> AVX512 fp32, else AVX2.
//   * fp16 L2       : avx512fp16 -> native AVX512_FP16 (32 fp16 lanes/iter,
//                  no fp32 widening); else avx512f -> the F16C-style AVX512
//                  fp32 path; else the AVX2+F16C baseline.
// Gating the fp16 path on avx512f alone would be unsound: some AVX512 CPUs
// lack avx512fp16, and dispatching them to a native-fp16 kernel would SIGILL.
// Gating on the avx512fp16 bit instead lets such CPUs fall through to the
// AVX512 fp32 path, which is correct on every AVX512F CPU.
// ==================================================================
L2FloatKernel pick_l2_float_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return l2_float_avx512;
    return l2_float_avx2;
}

IPFloatKernel pick_ip_float_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return ip_float_avx512;
    return ip_float_avx2;
}

L2Float16Kernel pick_l2_float16_kernel()
{
    // Native fp16 (AVX512_FP16) is the highest tier: 32 fp16 lanes/iter via
    // _mm512_*_ph with no fp32 widening. Gated on the avx512fp16 CPUID bit —
    // not avx512f, because some AVX512 CPUs lack avx512fp16 and would SIGILL
    // on a native-fp16 instruction. Boxes without avx512fp16 fall through to
    // the F16C-style AVX512 fp32 path (correct on every AVX512F CPU) or the
    // AVX2+F16C baseline.
    if (__builtin_cpu_supports("avx512fp16"))
        return l2_float16_avx512_spr;
    if (__builtin_cpu_supports("avx512f"))
        return l2_float16_avx512;
    return l2_float16_avx2;
}

float l2_float_dispatch(const float *a, const float *b, uint32_t size)
{
    static const L2FloatKernel kernel = pick_l2_float_kernel();
    return kernel(a, b, size);
}

float ip_float_dispatch(const float *a, const float *b, uint32_t size)
{
    static const IPFloatKernel kernel = pick_ip_float_kernel();
    return kernel(a, b, size);
}

float l2_float16_dispatch(const float16_t *a, const float16_t *b, uint32_t length)
{
    static const L2Float16Kernel kernel = pick_l2_float16_kernel();
    return kernel(a, b, length);
}

L2UInt8Kernel pick_l2_uint8_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return l2_uint8_avx512;
    return l2_uint8_avx2;
}

float l2_uint8_dispatch(const uint8_t *a, const uint8_t *b, uint32_t size)
{
    static const L2UInt8Kernel kernel = pick_l2_uint8_kernel();
    return kernel(a, b, size);
}

NormalizeFloatKernel pick_normalize_float_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return normalize_float_avx512;
    return normalize_float_avx2;
}

void normalize_float_dispatch(const float *source, float *target, uint32_t size)
{
    static const NormalizeFloatKernel kernel = pick_normalize_float_kernel();
    kernel(source, target, size);
}

PQPreprocessFloatKernel pick_pq_preprocess_float_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return pq_preprocess_float_avx512;
    return pq_preprocess_float_avx2;
}

void pq_preprocess_float_dispatch(float *query, const float *centroid, const float *rotation,
                                  float *rotation_scratch, uint32_t size)
{
    static const PQPreprocessFloatKernel kernel = pick_pq_preprocess_float_kernel();
    kernel(query, centroid, rotation, rotation_scratch, size);
}

RQLUTDistanceUInt8Kernel pick_rq_lut_distance_uint8_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return rq_lut_distance_uint8_avx512;
    return rq_lut_distance_uint8_avx2;
}

RQLUTDistanceUInt16Kernel pick_rq_lut_distance_uint16_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return rq_lut_distance_uint16_avx512;
    return rq_lut_distance_uint16_avx2;
}

float rq_lut_distance_dispatch(const uint8_t *code, const float *lut, uint32_t M, uint32_t lut_stride)
{
    static const RQLUTDistanceUInt8Kernel kernel = pick_rq_lut_distance_uint8_kernel();
    return kernel(code, lut, M, lut_stride);
}

float rq_lut_distance_dispatch(const uint16_t *code, const float *lut, uint32_t M, uint32_t lut_stride)
{
    static const RQLUTDistanceUInt16Kernel kernel = pick_rq_lut_distance_uint16_kernel();
    return kernel(code, lut, M, lut_stride);
}

RQLUTDistances4UInt8Kernel pick_rq_lut_distances_4_uint8_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return rq_lut_distances_4_uint8_avx512;
    return rq_lut_distances_4_uint8_avx2;
}

RQLUTDistances4UInt16Kernel pick_rq_lut_distances_4_uint16_kernel()
{
    if (__builtin_cpu_supports("avx512f"))
        return rq_lut_distances_4_uint16_avx512;
    return rq_lut_distances_4_uint16_avx2;
}

void rq_lut_distances_4_dispatch(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                 const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                 float *results)
{
    static const RQLUTDistances4UInt8Kernel kernel = pick_rq_lut_distances_4_uint8_kernel();
    kernel(code0, code1, code2, code3, lut, M, lut_stride, results);
}

void rq_lut_distances_4_dispatch(const uint16_t *code0, const uint16_t *code1, const uint16_t *code2,
                                 const uint16_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                 float *results)
{
    static const RQLUTDistances4UInt16Kernel kernel = pick_rq_lut_distances_4_uint16_kernel();
    kernel(code0, code1, code2, code3, lut, M, lut_stride, results);
}

//
// Base Class Implementatons
//
template <typename T>
float Distance<T>::compare(const T *a, const T *b, const float normA, const float normB, uint32_t length) const
{
    throw std::logic_error("This function is not implemented.");
}

template <typename T> uint32_t Distance<T>::post_normalization_dimension(uint32_t orig_dimension) const
{
    return orig_dimension;
}

template <typename T> diskann::Metric Distance<T>::get_metric() const
{
    return _distance_metric;
}

template <typename T> bool Distance<T>::preprocessing_required() const
{
    return false;
}

template <typename T>
void Distance<T>::preprocess_base_points(T *original_data, const size_t orig_dim, const size_t num_points)
{
}

template <typename T> void Distance<T>::preprocess_query(const T *query_vec, const size_t query_dim, T *scratch_query)
{
    std::memcpy(scratch_query, query_vec, query_dim * sizeof(T));
}

template <typename T> size_t Distance<T>::get_required_alignment() const
{
    return _alignment_factor;
}

//
// Cosine distance functions.
//

float DistanceCosineInt8::compare(const int8_t *a, const int8_t *b, uint32_t length) const
{
#ifdef _WINDOWS
    return diskann::CosineSimilarity2<int8_t>(a, b, length);
#else
    int magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += ((int32_t)a[i]) * ((int32_t)a[i]);
        magB += ((int32_t)b[i]) * ((int32_t)b[i]);
        scalarProduct += ((int32_t)a[i]) * ((int32_t)b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (float)(scalarProduct / (sqrt(magA) * sqrt(magB)));
#endif
}

float DistanceCosineFloat::compare(const float *a, const float *b, uint32_t length) const
{
#ifdef _WINDOWS
    return diskann::CosineSimilarity2<float>(a, b, length);
#else
    float magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += (a[i]) * (a[i]);
        magB += (b[i]) * (b[i]);
        scalarProduct += (a[i]) * (b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (scalarProduct / (sqrt(magA) * sqrt(magB)));
#endif
}

float SlowDistanceCosineUInt8::compare(const uint8_t *a, const uint8_t *b, uint32_t length) const
{
    int magA = 0, magB = 0, scalarProduct = 0;
    for (uint32_t i = 0; i < length; i++)
    {
        magA += ((uint32_t)a[i]) * ((uint32_t)a[i]);
        magB += ((uint32_t)b[i]) * ((uint32_t)b[i]);
        scalarProduct += ((uint32_t)a[i]) * ((uint32_t)b[i]);
    }
    // similarity == 1-cosine distance
    return 1.0f - (float)(scalarProduct / (sqrt(magA) * sqrt(magB)));
}

//
// L2 distance functions.
//

float DistanceL2Int8::compare(const int8_t *a, const int8_t *b, uint32_t size) const
{
#ifdef _WINDOWS
#ifdef USE_AVX2
    __m256 r = _mm256_setzero_ps();
    char *pX = (char *)a, *pY = (char *)b;
    while (size >= 32)
    {
        __m256i r1 = _mm256_subs_epi8(_mm256_loadu_si256((__m256i *)pX), _mm256_loadu_si256((__m256i *)pY));
        r = _mm256_add_ps(r, _mm256_mul_epi8(r1, r1));
        pX += 32;
        pY += 32;
        size -= 32;
    }
    while (size > 0)
    {
        __m128i r2 = _mm_subs_epi8(_mm_loadu_si128((__m128i *)pX), _mm_loadu_si128((__m128i *)pY));
        r = _mm256_add_ps(r, _mm256_mul32_pi8(r2, r2));
        pX += 4;
        pY += 4;
        size -= 4;
    }
    r = _mm256_hadd_ps(_mm256_hadd_ps(r, r), r);
    return r.m256_f32[0] + r.m256_f32[4];
#else
    int32_t result = 0;
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
#endif
#else
    int32_t result = 0;
#pragma omp simd reduction(+ : result) aligned(a, b : 8)
    for (int32_t i = 0; i < (int32_t)size; i++)
    {
        result += ((int32_t)((int16_t)a[i] - (int16_t)b[i])) * ((int32_t)((int16_t)a[i] - (int16_t)b[i]));
    }
    return (float)result;
#endif
}

float DistanceL2UInt8::compare(const uint8_t *a, const uint8_t *b, uint32_t size) const
{
    return l2_uint8_dispatch(a, b, size);
}

#ifndef _WINDOWS
float DistanceL2Float::compare(const float *a, const float *b, uint32_t size) const
{
    return l2_float_dispatch(a, b, size);
}
#else
float DistanceL2Float::compare(const float *a, const float *b, uint32_t size) const
{
    return l2_float_dispatch(a, b, size);
}
#endif

template <typename T> float SlowDistanceL2<T>::compare(const T *a, const T *b, uint32_t length) const
{
    if constexpr (std::is_same_v<T, diskann::float16_t>)
    {
        return l2_float16_dispatch(a, b, length);
    }
    else
    {
        float result = 0.0f;
        for (uint32_t i = 0; i < length; i++)
        {
            result += ((float)(a[i] - b[i])) * (a[i] - b[i]);
        }
        return result;
    }
}

#ifdef _WINDOWS
float AVXDistanceL2Int8::compare(const int8_t *a, const int8_t *b, uint32_t length) const
{
    __m128 r = _mm_setzero_ps();
    __m128i r1;
    while (length >= 16)
    {
        r1 = _mm_subs_epi8(_mm_load_si128((__m128i *)a), _mm_load_si128((__m128i *)b));
        r = _mm_add_ps(r, _mm_mul_epi8(r1));
        a += 16;
        b += 16;
        length -= 16;
    }
    r = _mm_hadd_ps(_mm_hadd_ps(r, r), r);
    float res = r.m128_f32[0];

    if (length >= 8)
    {
        __m128 r2 = _mm_setzero_ps();
        __m128i r3 = _mm_subs_epi8(_mm_load_si128((__m128i *)(a - 8)), _mm_load_si128((__m128i *)(b - 8)));
        r2 = _mm_add_ps(r2, _mm_mulhi_epi8(r3));
        a += 8;
        b += 8;
        length -= 8;
        r2 = _mm_hadd_ps(_mm_hadd_ps(r2, r2), r2);
        res += r2.m128_f32[0];
    }

    if (length >= 4)
    {
        __m128 r2 = _mm_setzero_ps();
        __m128i r3 = _mm_subs_epi8(_mm_load_si128((__m128i *)(a - 12)), _mm_load_si128((__m128i *)(b - 12)));
        r2 = _mm_add_ps(r2, _mm_mulhi_epi8_shift32(r3));
        res += r2.m128_f32[0] + r2.m128_f32[1];
    }

    return res;
}

float AVXDistanceL2Float::compare(const float *a, const float *b, uint32_t length) const
{
    __m128 diff, v1, v2;
    __m128 sum = _mm_set1_ps(0);

    while (length >= 4)
    {
        v1 = _mm_loadu_ps(a);
        a += 4;
        v2 = _mm_loadu_ps(b);
        b += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        length -= 4;
    }

    return sum.m128_f32[0] + sum.m128_f32[1] + sum.m128_f32[2] + sum.m128_f32[3];
}
#else
float AVXDistanceL2Int8::compare(const int8_t *, const int8_t *, uint32_t) const
{
    return 0;
}
float AVXDistanceL2Float::compare(const float *, const float *, uint32_t) const
{
    return 0;
}
#endif

template <typename T> float DistanceInnerProduct<T>::inner_product(const T *a, const T *b, uint32_t size) const
{
    if (!std::is_floating_point<T>::value)
    {
        diskann::cerr << "ERROR: Inner Product only defined for float currently." << std::endl;
        throw diskann::ANNException("ERROR: Inner Product only defined for float currently.", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
    }

    // Route the float specialization through the dynamic dispatch so AVX512
    // (and later AVX512_FP16) kernels are picked when the host CPU supports
    // them. The generic AVX2/SSE/scalar fallback below is kept for any other
    // floating-point instantiation that does not have a dedicated kernel.
    if constexpr (std::is_same_v<T, float>)
    {
        return ip_float_dispatch(a, b, size);
    }

    float result = 0;

#ifdef __GNUC__
#ifdef USE_AVX2
#define AVX_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm256_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm256_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm256_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm256_add_ps(dest, tmp1);

    __m256 sum;
    __m256 l0, l1;
    __m256 r0, r1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *r = (float *)b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_DOT(e_l, e_r, sum, l0, r0);
    }

    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        AVX_DOT(l, r, sum, l0, r0);
        AVX_DOT(l + 8, r + 8, sum, l1, r1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];

#else
#ifdef __SSE2__
#define SSE_DOT(addr1, addr2, dest, tmp1, tmp2)                                                                        \
    tmp1 = _mm128_loadu_ps(addr1);                                                                                     \
    tmp2 = _mm128_loadu_ps(addr2);                                                                                     \
    tmp1 = _mm128_mul_ps(tmp1, tmp2);                                                                                  \
    dest = _mm128_add_ps(dest, tmp1);
    __m128 sum;
    __m128 l0, l1, l2, l3;
    __m128 r0, r1, r2, r3;
    uint32_t D = (size + 3) & ~3U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = a;
    const float *r = b;
    const float *e_l = l + DD;
    const float *e_r = r + DD;
    float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR)
    {
    case 12:
        SSE_DOT(e_l + 8, e_r + 8, sum, l2, r2);
    case 8:
        SSE_DOT(e_l + 4, e_r + 4, sum, l1, r1);
    case 4:
        SSE_DOT(e_l, e_r, sum, l0, r0);
    default:
        break;
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16, r += 16)
    {
        SSE_DOT(l, r, sum, l0, r0);
        SSE_DOT(l + 4, r + 4, sum, l1, r1);
        SSE_DOT(l + 8, r + 8, sum, l2, r2);
        SSE_DOT(l + 12, r + 12, sum, l3, r3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else

    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group)
    {
        dot0 = a[0] * b[0];
        dot1 = a[1] * b[1];
        dot2 = a[2] * b[2];
        dot3 = a[3] * b[3];
        result += dot0 + dot1 + dot2 + dot3;
        a += 4;
        b += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last)
    {
        result += *a++ * *b++;
    }
#endif
#endif
#endif
    return result;
}

template <typename T> float DistanceFastL2<T>::compare(const T *a, const T *b, float norm, uint32_t size) const
{
    float result = -2 * DistanceInnerProduct<T>::inner_product(a, b, size);
    result += norm;
    return result;
}

template <typename T> float DistanceFastL2<T>::norm(const T *a, uint32_t size) const
{
    if (!std::is_floating_point<T>::value)
    {
        diskann::cerr << "ERROR: FastL2 only defined for float currently." << std::endl;
        throw diskann::ANNException("ERROR: FastL2 only defined for float currently.", -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
    }
    float result = 0;
#ifdef __GNUC__
#ifdef __AVX__
#define AVX_L2NORM(addr, dest, tmp)                                                                                    \
    tmp = _mm256_loadu_ps(addr);                                                                                       \
    tmp = _mm256_mul_ps(tmp, tmp);                                                                                     \
    dest = _mm256_add_ps(dest, tmp);

    __m256 sum;
    __m256 l0, l1;
    uint32_t D = (size + 7) & ~7U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = (float *)a;
    const float *e_l = l + DD;
    float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

    sum = _mm256_loadu_ps(unpack);
    if (DR)
    {
        AVX_L2NORM(e_l, sum, l0);
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16)
    {
        AVX_L2NORM(l, sum, l0);
        AVX_L2NORM(l + 8, sum, l1);
    }
    _mm256_storeu_ps(unpack, sum);
    result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];
#else
#ifdef __SSE2__
#define SSE_L2NORM(addr, dest, tmp)                                                                                    \
    tmp = _mm128_loadu_ps(addr);                                                                                       \
    tmp = _mm128_mul_ps(tmp, tmp);                                                                                     \
    dest = _mm128_add_ps(dest, tmp);

    __m128 sum;
    __m128 l0, l1, l2, l3;
    uint32_t D = (size + 3) & ~3U;
    uint32_t DR = D % 16;
    uint32_t DD = D - DR;
    const float *l = a;
    const float *e_l = l + DD;
    float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR)
    {
    case 12:
        SSE_L2NORM(e_l + 8, sum, l2);
    case 8:
        SSE_L2NORM(e_l + 4, sum, l1);
    case 4:
        SSE_L2NORM(e_l, sum, l0);
    default:
        break;
    }
    for (uint32_t i = 0; i < DD; i += 16, l += 16)
    {
        SSE_L2NORM(l, sum, l0);
        SSE_L2NORM(l + 4, sum, l1);
        SSE_L2NORM(l + 8, sum, l2);
        SSE_L2NORM(l + 12, sum, l3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else
    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group)
    {
        dot0 = a[0] * a[0];
        dot1 = a[1] * a[1];
        dot2 = a[2] * a[2];
        dot3 = a[3] * a[3];
        result += dot0 + dot1 + dot2 + dot3;
        a += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last)
    {
        result += (*a) * (*a);
        a++;
    }
#endif
#endif
#endif
    return result;
}

float AVXDistanceInnerProductFloat::compare(const float *a, const float *b, uint32_t size) const
{
    // Distance convention: return the negation of the inner product.
    return -ip_float_dispatch(a, b, size);
}

uint32_t AVXNormalizedCosineDistanceFloat::post_normalization_dimension(uint32_t orig_dimension) const
{
    return orig_dimension;
}
bool AVXNormalizedCosineDistanceFloat::preprocessing_required() const
{
    return true;
}
void AVXNormalizedCosineDistanceFloat::preprocess_base_points(float *original_data, const size_t orig_dim,
                                                              const size_t num_points)
{
    for (uint32_t i = 0; i < num_points; i++)
    {
        normalize((float *)(original_data + i * orig_dim), orig_dim);
    }
}

void AVXNormalizedCosineDistanceFloat::preprocess_query(const float *query_vec, const size_t query_dim,
                                                        float *query_scratch)
{
    normalize_and_copy(query_vec, (uint32_t)query_dim, query_scratch);
}

void AVXNormalizedCosineDistanceFloat::normalize_and_copy(const float *query_vec, const uint32_t query_dim,
                                                          float *query_target) const
{
    normalize_float_dispatch(query_vec, query_target, query_dim);
}

// Get the right distance function for the given metric.
template <> diskann::Distance<float> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
        if (Avx2SupportedCPU)
        {
            diskann::cout << "L2: Using AVX2 distance computation DistanceL2Float" << std::endl;
            return new diskann::DistanceL2Float();
        }
        else if (AvxSupportedCPU)
        {
            diskann::cout << "L2: AVX2 not supported. Using AVX distance computation" << std::endl;
            return new diskann::AVXDistanceL2Float();
        }
        else
        {
            diskann::cout << "L2: Older CPU. Using slow distance computation" << std::endl;
            return new diskann::SlowDistanceL2<float>();
        }
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "Cosine: Using either AVX or AVX2 implementation" << std::endl;
        return new diskann::DistanceCosineFloat();
    }
    else if (m == diskann::Metric::INNER_PRODUCT)
    {
        diskann::cout << "Inner product: Using AVX2 implementation "
                         "AVXDistanceInnerProductFloat"
                      << std::endl;
        return new diskann::AVXDistanceInnerProductFloat();
    }
    else if (m == diskann::Metric::FAST_L2)
    {
        diskann::cout << "Fast_L2: Using AVX2 implementation with norm "
                         "memoization DistanceFastL2<float>"
                      << std::endl;
        return new diskann::DistanceFastL2<float>();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2, cosine, and inner product supported for floating "
                  "point vectors as of now."
               << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template <> diskann::Distance<int8_t> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
        if (Avx2SupportedCPU)
        {
            diskann::cout << "Using AVX2 distance computation DistanceL2Int8." << std::endl;
            return new diskann::DistanceL2Int8();
        }
        else if (AvxSupportedCPU)
        {
            diskann::cout << "AVX2 not supported. Using AVX distance computation" << std::endl;
            return new diskann::AVXDistanceL2Int8();
        }
        else
        {
            diskann::cout << "Older CPU. Using slow distance computation "
                             "SlowDistanceL2Int<int8_t>."
                          << std::endl;
            return new diskann::SlowDistanceL2<int8_t>();
        }
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "Using either AVX or AVX2 for Cosine similarity "
                         "DistanceCosineInt8."
                      << std::endl;
        return new diskann::DistanceCosineInt8();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2 and cosine supported for signed byte vectors." << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template <> diskann::Distance<uint8_t> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
#ifdef _WINDOWS
        diskann::cout << "WARNING: AVX/AVX2 distance function not defined for Uint8. "
                         "Using "
                         "slow version. "
                         "Contact gopalsr@microsoft.com if you need AVX/AVX2 support."
                      << std::endl;
#endif
        return new diskann::DistanceL2UInt8();
    }
    else if (m == diskann::Metric::COSINE)
    {
        diskann::cout << "AVX/AVX2 distance function not defined for Uint8. Using "
                         "slow version SlowDistanceCosineUint8() "
                         "Contact gopalsr@microsoft.com if you need AVX/AVX2 support."
                      << std::endl;
        return new diskann::SlowDistanceCosineUInt8();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2 and cosine supported for uint32_t byte vectors." << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template <> diskann::Distance<diskann::float16_t> *get_distance_function(diskann::Metric m)
{
    if (m == diskann::Metric::L2)
    {
        return new diskann::SlowDistanceL2<diskann::float16_t>();
    }
    else
    {
        std::stringstream stream;
        stream << "Only L2 supported for float16 vectors." << std::endl;
        diskann::cerr << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
}

template DISKANN_DLLEXPORT class DistanceInnerProduct<float>;
template DISKANN_DLLEXPORT class DistanceInnerProduct<int8_t>;
template DISKANN_DLLEXPORT class DistanceInnerProduct<uint8_t>;
template DISKANN_DLLEXPORT class DistanceInnerProduct<diskann::float16_t>;

template DISKANN_DLLEXPORT class DistanceFastL2<float>;
template DISKANN_DLLEXPORT class DistanceFastL2<int8_t>;
template DISKANN_DLLEXPORT class DistanceFastL2<uint8_t>;
template DISKANN_DLLEXPORT class DistanceFastL2<diskann::float16_t>;

template DISKANN_DLLEXPORT class SlowDistanceL2<float>;
template DISKANN_DLLEXPORT class SlowDistanceL2<int8_t>;
template DISKANN_DLLEXPORT class SlowDistanceL2<uint8_t>;
template DISKANN_DLLEXPORT class SlowDistanceL2<diskann::float16_t>;

template DISKANN_DLLEXPORT Distance<float> *get_distance_function(Metric m);
template DISKANN_DLLEXPORT Distance<int8_t> *get_distance_function(Metric m);
template DISKANN_DLLEXPORT Distance<uint8_t> *get_distance_function(Metric m);
template DISKANN_DLLEXPORT Distance<diskann::float16_t> *get_distance_function(Metric m);

} // namespace diskann
