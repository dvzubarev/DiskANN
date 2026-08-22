// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>

namespace faiss
{
struct AdditiveQuantizer;
}

namespace diskann
{

// RQ LUT distance helpers shared by search and equivalence tests. Both return
// the code-dependent portion of squared L2 distance; callers add ||query||^2.
float dist_from_LUT_unpack_codes(faiss::AdditiveQuantizer *aq, const uint8_t *code,
                                 const float *code_lut);
float dist_from_LUT(faiss::AdditiveQuantizer *aq, const uint8_t *code, uint8_t norm_i,
                    const float *code_lut);
float dist_from_LUT(faiss::AdditiveQuantizer *aq, const uint16_t *code, uint8_t norm_i,
                    const float *code_lut);

} // namespace diskann
