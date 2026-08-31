// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace diskann
{

// Executes RQ LUT scans for the relatively large groups of codes discovered
// while traversing every point in a disk block. At high concurrency query
// threads fill independent pinned slots; a GPU worker snapshots all ready slots
// into one launch. Low-concurrency searches use direct bucketed CUDA graphs.
class RqGpuDistance
{
  public:
    enum class Implementation
    {
        auto_select,
        direct,
        batched,
    };

    static std::unique_ptr<RqGpuDistance> create(int device, uint32_t stages, uint32_t lut_stride,
                                                  float norm_min, float norm_max,
                                                  uint32_t worker_count,
                                                  size_t initial_vectors = 4096,
                                                  Implementation implementation = Implementation::auto_select);

    virtual ~RqGpuDistance() = default;

    RqGpuDistance(const RqGpuDistance &) = delete;
    RqGpuDistance &operator=(const RqGpuDistance &) = delete;

    // device_lut points to stages * lut_stride floats on device. codes and
    // norms are the unpacked host arrays for the full index; only rows named by
    // ids are gathered into the small pinned staging buffer.
    // Returns false when the high-concurrency backend is saturated; callers
    // should compute that request on the CPU instead of waiting for the GPU.
    virtual bool compute(uint32_t worker, const uint8_t *codes, const uint8_t *norms,
                         const uint32_t *ids, size_t count, const float *device_lut,
                         float query_norm, float *distances) = 0;

    // Below this size the selected backend expects the CPU LUT scan to be
    // cheaper. The batched backend can profitably accept smaller requests.
    virtual size_t minimum_count() const noexcept = 0;

  protected:
    RqGpuDistance() = default;
};

} // namespace diskann
