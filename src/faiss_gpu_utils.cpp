#include "faiss_gpu_utils.h"

namespace diskann{

bool gpu_avail(){
    int numDev = -1;
    cudaError_t err = cudaGetDeviceCount(&numDev);
    if (err != cudaSuccess)
        return false;
    return numDev > 0;
}

std::unique_ptr<faiss::gpu::StandardGpuResources> get_faiss_gpu_res(){
    int numDev = -1;
    cudaError_t err = cudaGetDeviceCount(&numDev);
    if (err != cudaSuccess)
        throw diskann::ANNException("GPU returns err code " + std::to_string(err), -1);


    auto faiss_gpu_res = std::make_unique<faiss::gpu::StandardGpuResources>();
    faiss_gpu_res->setTempMemory(2u * 1024 * 1024 * 1024);
    // faiss_gpu_res->setPinnedMemory(1u * 1024 * 1024 * 1024);
    faiss_gpu_res->setPinnedMemory(0u);
    return faiss_gpu_res;
}



}
