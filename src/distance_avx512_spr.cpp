// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

// AVX512_SPR (Sapphire Rapids / Zen 5) specialization of the float16 L2
// kernel, using native FP16 arithmetic via AVX512_FP16.
//
// This translation unit is compiled with -mavx512f -mavx512cd -mavx512vl
// -mavx512dq -mavx512bw -mavx512fp16 (see src/CMakeLists.txt) and both
// USE_AVX512 and USE_AVX512_SPR defined. It is selected at runtime only when
// the host CPU supports AVX512_FP16 (__builtin_cpu_supports("avx512fp16")).
// The dispatch gates on the avx512fp16 CPUID bit specifically, never on
// avx512f alone: Zen 4 has avx512f but no avx512fp16 and would SIGILL on a
// native fp16 instruction.
//
// l2_float16_avx512_spr: 32 fp16 lanes/iter via _mm512_loadu_ph /
// _mm512_sub_ph / _mm512_fmadd_ph, with a masked tail so any length (not only
// multiples of 32) is handled. The accumulator is a 32-lane __m512h (native
// fp16) — this "no conversion step" path is what yields the additional ~2x
// over the F16C-style AVX512 kernel (l2_float16_avx512, which widens to fp32).
//
// Range note: each accumulator lane holds a partial sum of squared fp16
// differences; this stays within fp16 range for the bounded-magnitude vectors
// DiskANN stores as fp16 (the same range assumption that makes fp16 storage
// viable). Should a pathological input risk overflowing a lane, the F16C-style
// path (l2_float16_avx512) remains a correct fp32-accumulating fallback.

#ifdef USE_AVX512_SPR

#include <immintrin.h>

#include "distance_dispatch.h"

namespace diskann
{

// ------------------------------------------------------------------
// fp16 L2 via native AVX512_FP16: sum((a-b)^2). 32 fp16 lanes/iter,
// masked tail. Mirrors l2_float16_avx512 (the F16C path) but with native
// half-precision ops and 32-wide lanes — no fp32 widening.
//
// GCC's <immintrin.h> does not provide _mm512_maskz_loadu_ph; the masked fp16
// load goes through _mm512_maskz_loadu_epi16 (AVX512BW) and a bitwise cast to
// __m512h — the same __m512i/__m512h punning GCC itself uses internally.
// ------------------------------------------------------------------
float l2_float16_avx512_spr(const float16_t *a, const float16_t *b, uint32_t length)
{
    __m512h sum = _mm512_setzero_ph();
    uint32_t i = 0;
    for (; i + 32 <= length; i += 32)
    {
        __m512h av = _mm512_loadu_ph(a + i);
        __m512h bv = _mm512_loadu_ph(b + i);
        __m512h d = _mm512_sub_ph(av, bv);
        sum = _mm512_fmadd_ph(d, d, sum);
    }
    if (i < length)
    {
        // length - i in [1, 31]: load 32 fp16 with a lane mask, zeroing the rest.
        __mmask32 mask = (__mmask32)((1ULL << (length - i)) - 1ULL);
        __m512h av = (__m512h)_mm512_maskz_loadu_epi16(mask, a + i);
        __m512h bv = (__m512h)_mm512_maskz_loadu_epi16(mask, b + i);
        __m512h d = _mm512_sub_ph(av, bv);
        sum = _mm512_fmadd_ph(d, d, sum);
    }
    return (float)_mm512_reduce_add_ph(sum);
}

} // namespace diskann

#endif // USE_AVX512_SPR
