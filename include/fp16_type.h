// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

// Portable fp16 type alias.
// std::float16_t from <stdfloat> is only available in GCC 13+ with
// -std=gnu++23 and is not provided by Clang (even with libc++).
// _Float16 is supported by both GCC and Clang.

#if defined(__STDCPP_FLOAT16_T__)
#include <stdfloat>
#endif

namespace diskann {

#if defined(__clang__)
using float16_t = _Float16;
#elif defined(__STDCPP_FLOAT16_T__)
using float16_t = std::float16_t;
#else
using float16_t = _Float16;
#endif

} // namespace diskann
