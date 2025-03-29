#pragma once

#include <faiss/gpu/StandardGpuResources.h>

#include "ann_exception.h"


namespace diskann{

bool gpu_avail();
std::unique_ptr<faiss::gpu::StandardGpuResources> get_faiss_gpu_res(size_t temp_mem = 2u * 1024 * 1024 * 1024, size_t pin_mem = 0u);

}
