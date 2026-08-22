// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <string>

namespace diskann
{

// DiskANN Faiss codecs operate in the original vector coordinate system.
// The historical "zm" factory prefix and metadata containing a nonzero
// centering vector are deliberately unsupported.
void validate_faiss_factory_string(const std::string &faiss_factory_str);
void validate_faiss_centroid(const float *centroid, size_t dim);

} // namespace diskann
