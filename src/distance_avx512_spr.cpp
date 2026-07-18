// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

// AVX512_SPR (Sapphire Rapids / Zen 5) specializations of the float distance
// kernels, using native FP16 arithmetic via AVX512_FP16.
//
// This translation unit is compiled with -mavx512f -mavx512cd -mavx512vl
// -mavx512dq -mavx512bw -mavx512fp16 (see src/CMakeLists.txt) and both
// USE_AVX512 and USE_AVX512_SPR defined. It is selected at runtime only when
// the host CPU supports AVX512_FP16 (__builtin_cpu_supports("avx512fp16")).
//
// Step 4 (deferred): native fp16 kernels (l2_float16_avx512_spr etc.) using
// _mm512_*_ph intrinsics — 32 fp16 lanes/iter. Until these land, the runtime
// dispatch routes float16 L2 to the F16C-style AVX512 path
// (l2_float16_avx512, defined in distance_avx512.cpp) even on SPR boxes; that
// path already captures the bandwidth + AVX512-fp32 gains. Native fp16 compute
// (the additional ~2x) is what this TU will add.

#ifdef USE_AVX512_SPR
// TODO (step 4): AVX512_FP16 distance kernels (native half-precision L2 / IP).
#endif
