#pragma once

#include <faiss/gpu/StandardGpuResources.h>

#include "ann_exception.h"


namespace diskann{

bool gpu_avail();
std::unique_ptr<faiss::gpu::StandardGpuResources> get_faiss_gpu_res();

}
