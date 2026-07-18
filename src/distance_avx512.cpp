// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

// AVX512 (F + CD + VL + DQ + BW) specializations of the float distance kernels.
//
// This translation unit is compiled with -mavx512f -mavx512cd -mavx512vl
// -mavx512dq -mavx512bw (see src/CMakeLists.txt) and USE_AVX512 defined. It
// provides 512-bit fp32 implementations of the kernels declared in distance.h,
// selected at runtime by the dynamic-dispatch initializer (added in a later
// step) when the host CPU supports AVX512.
//
// Stub for now — implementations land in a subsequent step.

#ifdef USE_AVX512
// TODO: AVX512 float distance kernels (L2, InnerProduct, FastL2).
#endif
