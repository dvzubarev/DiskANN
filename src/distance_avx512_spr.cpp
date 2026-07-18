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
// Stub for now — implementations land in a subsequent step.

#ifdef USE_AVX512_SPR
// TODO: AVX512_FP16 distance kernels (native half-precision L2 / InnerProduct).
#endif
