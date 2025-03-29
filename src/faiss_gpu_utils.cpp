#include "faiss_gpu_utils.h"

namespace diskann{

bool gpu_avail(){
    int numDev = -1;
    cudaError_t err = cudaGetDeviceCount(&numDev);
    if (err != cudaSuccess)
        return false;
    return numDev > 0;
}

std::unique_ptr<faiss::gpu::StandardGpuResources> get_faiss_gpu_res(size_t temp_mem, size_t pin_mem){
    int numDev = -1;
    cudaError_t err = cudaGetDeviceCount(&numDev);
    if (err != cudaSuccess)
        throw diskann::ANNException("GPU returns err code " + std::to_string(err), -1);


    auto faiss_gpu_res = std::make_unique<faiss::gpu::StandardGpuResources>();
    faiss_gpu_res->setTempMemory(temp_mem);
    faiss_gpu_res->setPinnedMemory(pin_mem);
    return faiss_gpu_res;
}



}
