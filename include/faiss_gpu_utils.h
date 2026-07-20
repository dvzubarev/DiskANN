#pragma once

#include <faiss/gpu/StandardGpuResources.h>

#include <cuda_fp16.h>
#include <type_traits>

#include "ann_exception.h"
#include "fp16_type.h"


namespace diskann{

bool gpu_avail();
std::unique_ptr<faiss::gpu::StandardGpuResources> get_faiss_gpu_res(size_t temp_mem = 2u * 1024 * 1024 * 1024, size_t pin_mem = 0u);

// CUVS uses CUDA 'half' (__half) for fp16. diskann::float16_t (_Float16) is a
// distinct type with the same 2-byte IEEE-754 binary16 layout, so a
// reinterpret_cast is safe for handing raw buffers to CUVS: cuvs only uses the
// pointer to feed cudaMemcpy (raw byte copy) into device memory, and the host
// never reads through the half* pointer.
static_assert(sizeof(diskann::float16_t) == sizeof(half),  "float16 size mismatch");
static_assert(alignof(diskann::float16_t) == alignof(half), "float16 alignment mismatch");
static_assert(std::is_trivially_copyable_v<half>,
             "cuvs half must be trivially copyable (required for cudaMemcpy)");
static_assert(std::is_trivially_copyable_v<diskann::float16_t>,
             "diskann::float16_t must be trivially copyable");
static_assert(std::is_standard_layout_v<half>,
             "cuvs half must be standard-layout (no ABI padding/vptr)");

namespace detail{
    template <typename T>
    struct cuvs_fp16_helper {
        using type = T;
        static const T* ptr(const T* p) { return p; }
        static T* ptr(T* p) { return p; }
    };

    template <>
    struct cuvs_fp16_helper<diskann::float16_t> {
        using type = half;
        static const type* ptr(const diskann::float16_t* p) { return reinterpret_cast<const type*>(p); }
        static type* ptr(diskann::float16_t* p) { return reinterpret_cast<type*>(p); }
    };

    template <typename T>
    auto cuvs_ptr(const T* p) -> decltype(cuvs_fp16_helper<T>::ptr(p)) {
        return cuvs_fp16_helper<T>::ptr(p);
    }
}

}
