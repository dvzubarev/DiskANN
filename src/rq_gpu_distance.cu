// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "rq_gpu_distance.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace diskann
{
namespace
{

void check_cuda(cudaError_t error, const char *operation)
{
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

struct alignas(64) SlotMetadata
{
    uint32_t count = 0;
    const float *lut = nullptr;
    float query_norm = 0.0f;
};

// One warp evaluates one code. blockIdx.y selects one of the requests captured
// by the worker while the preceding GPU batch was running.
__global__ void rq_lut_distance_batch_kernel(const SlotMetadata *slots,
                                             const uint32_t *batch_slots,
                                             uint32_t batch_count,
                                             const uint8_t *codes,
                                             const uint8_t *norms,
                                             size_t slot_capacity,
                                             uint32_t stages,
                                             uint32_t lut_stride,
                                             float norm_scale,
                                             float norm_min,
                                             float *distances)
{
    if (blockIdx.y >= batch_count)
        return;

    constexpr uint32_t warps_per_block = 8;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps_per_block + warp;
    const uint32_t slot = batch_slots[blockIdx.y];
    const SlotMetadata metadata = slots[slot];
    if (row >= metadata.count)
        return;

    const size_t slot_row = static_cast<size_t>(slot) * slot_capacity + row;
    const uint8_t *code = codes + slot_row * stages;
    float sum = 0.0f;
    for (uint32_t stage = lane; stage < stages; stage += 32)
        sum += metadata.lut[static_cast<size_t>(stage) * lut_stride + code[stage]];
#pragma unroll
    for (uint32_t offset = 16; offset != 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);

    if (lane == 0)
    {
        const float decoded_norm =
            (static_cast<float>(norms[slot_row]) + 0.5f) * norm_scale + norm_min;
        distances[slot_row] = metadata.query_norm + decoded_norm - 2.0f * sum;
    }
}

// Low-concurrency searches avoid the queue hop entirely. Bucketed CUDA graphs
// keep launch overhead low without scheduling blocks for unused slot rows.
__global__ void rq_lut_distance_direct_kernel(const SlotMetadata *metadata,
                                              const uint8_t *codes,
                                              const uint8_t *norms,
                                              uint32_t stages,
                                              uint32_t lut_stride,
                                              float norm_scale,
                                              float norm_min,
                                              float *distances)
{
    constexpr uint32_t warps_per_block = 8;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps_per_block + warp;
    if (row >= metadata->count)
        return;

    const uint8_t *code = codes + row * stages;
    float sum = 0.0f;
    for (uint32_t stage = lane; stage < stages; stage += 32)
        sum += metadata->lut[static_cast<size_t>(stage) * lut_stride + code[stage]];
#pragma unroll
    for (uint32_t offset = 16; offset != 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
    {
        const float decoded_norm =
            (static_cast<float>(norms[row]) + 0.5f) * norm_scale + norm_min;
        distances[row] = metadata->query_norm + decoded_norm - 2.0f * sum;
    }
}

class RqGpuDistanceDirect final : public RqGpuDistance
{
    struct Context
    {
        SlotMetadata *metadata = nullptr;
        uint8_t *codes = nullptr;
        uint8_t *norms = nullptr;
        float *distances = nullptr;
        cudaStream_t stream = nullptr;
        std::vector<size_t> limits;
        std::vector<cudaGraph_t> graphs;
        std::vector<cudaGraphExec_t> graph_execs;
    };

  public:
    RqGpuDistanceDirect(int device, uint32_t stages, uint32_t lut_stride, float norm_min,
                        float norm_max, uint32_t worker_count, size_t slot_capacity)
        : device_(device), stages_(stages), lut_stride_(lut_stride), norm_min_(norm_min),
          norm_scale_((norm_max - norm_min) / 256.0f),
          slot_capacity_(std::max<size_t>(1, slot_capacity)), contexts_(std::max(1u, worker_count))
    {
        if (stages == 0 || lut_stride == 0)
            throw std::invalid_argument("RQ GPU distance requires non-empty codes and LUTs");
        if (slot_capacity_ > std::numeric_limits<size_t>::max() / stages_)
            throw std::overflow_error("RQ GPU staging slot is too large");
        check_cuda(cudaSetDevice(device_), "cudaSetDevice");
        try
        {
            for (Context &context : contexts_)
                initialize(context);
        }
        catch (...)
        {
            release();
            throw;
        }
    }

    ~RqGpuDistanceDirect() override
    {
        cudaSetDevice(device_);
        release();
    }

    size_t minimum_count() const noexcept override
    {
        return 512;
    }

    void compute(uint32_t worker, const uint8_t *all_codes, const uint8_t *all_norms,
                 const uint32_t *ids, size_t count, const float *device_lut,
                 float query_norm, float *out) override
    {
        if (worker >= contexts_.size())
            throw std::out_of_range("RQ GPU distance worker index is out of range");
        check_cuda(cudaSetDevice(device_), "cudaSetDevice");
        Context &context = contexts_[worker];
        size_t consumed = 0;
        while (consumed < count)
        {
            const size_t chunk = std::min(slot_capacity_, count - consumed);
            for (size_t i = 0; i < chunk; ++i)
            {
                const uint32_t id = ids[consumed + i];
                std::memcpy(context.codes + i * stages_,
                            all_codes + static_cast<size_t>(id) * stages_, stages_);
                context.norms[i] = all_norms[id];
            }
            context.metadata->count = static_cast<uint32_t>(chunk);
            context.metadata->lut = device_lut;
            context.metadata->query_norm = query_norm;

            const auto graph = std::lower_bound(context.limits.begin(), context.limits.end(), chunk);
            const size_t graph_index = static_cast<size_t>(graph - context.limits.begin());
            check_cuda(cudaGraphLaunch(context.graph_execs[graph_index], context.stream),
                       "launch RQ LUT distance graph");
            check_cuda(cudaStreamSynchronize(context.stream), "wait for RQ GPU distances");
            std::memcpy(out + consumed, context.distances, chunk * sizeof(float));
            consumed += chunk;
        }
    }

  private:
    void initialize(Context &context)
    {
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&context.metadata), sizeof(SlotMetadata),
                                 cudaHostAllocMapped | cudaHostAllocPortable),
                   "allocate mapped RQ metadata");
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&context.codes), slot_capacity_ * stages_,
                                 cudaHostAllocMapped | cudaHostAllocPortable),
                   "allocate mapped RQ codes");
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&context.norms), slot_capacity_,
                                 cudaHostAllocMapped | cudaHostAllocPortable),
                   "allocate mapped RQ norms");
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&context.distances),
                                 slot_capacity_ * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable),
                   "allocate mapped RQ distances");
        std::memset(context.metadata, 0, sizeof(SlotMetadata));

        SlotMetadata *device_metadata = nullptr;
        uint8_t *device_codes = nullptr;
        uint8_t *device_norms = nullptr;
        float *device_distances = nullptr;
        check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_metadata),
                                            context.metadata, 0), "map RQ metadata to GPU");
        check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_codes),
                                            context.codes, 0), "map RQ codes to GPU");
        check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_norms),
                                            context.norms, 0), "map RQ norms to GPU");
        check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_distances),
                                            context.distances, 0), "map RQ distances to GPU");
        check_cuda(cudaStreamCreateWithFlags(&context.stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");

        for (size_t limit = std::min<size_t>(128, slot_capacity_);; limit = std::min(slot_capacity_, limit * 2))
        {
            context.limits.push_back(limit);
            context.graphs.push_back(nullptr);
            context.graph_execs.push_back(nullptr);
            check_cuda(cudaStreamBeginCapture(context.stream, cudaStreamCaptureModeThreadLocal),
                       "begin RQ CUDA graph capture");
            constexpr uint32_t threads = 256;
            constexpr uint32_t warps_per_block = threads / 32;
            const uint32_t blocks = static_cast<uint32_t>((limit + warps_per_block - 1) / warps_per_block);
            rq_lut_distance_direct_kernel<<<blocks, threads, 0, context.stream>>>(
                device_metadata, device_codes, device_norms, stages_, lut_stride_,
                norm_scale_, norm_min_, device_distances);
            check_cuda(cudaGetLastError(), "capture RQ LUT distance kernel");
            check_cuda(cudaStreamEndCapture(context.stream, &context.graphs.back()),
                       "end RQ CUDA graph capture");
            check_cuda(cudaGraphInstantiate(&context.graph_execs.back(), context.graphs.back(),
                                            nullptr, nullptr, 0),
                       "instantiate RQ CUDA graph");
            if (limit == slot_capacity_)
                break;
        }
    }

    static void free_context(Context &context) noexcept
    {
        if (context.stream) cudaStreamSynchronize(context.stream);
        for (cudaGraphExec_t graph : context.graph_execs)
            if (graph) cudaGraphExecDestroy(graph);
        for (cudaGraph_t graph : context.graphs)
            if (graph) cudaGraphDestroy(graph);
        if (context.stream) cudaStreamDestroy(context.stream);
        if (context.metadata) cudaFreeHost(context.metadata);
        if (context.codes) cudaFreeHost(context.codes);
        if (context.norms) cudaFreeHost(context.norms);
        if (context.distances) cudaFreeHost(context.distances);
        context = Context{};
    }

    void release() noexcept
    {
        for (Context &context : contexts_)
            free_context(context);
    }

    int device_;
    uint32_t stages_;
    uint32_t lut_stride_;
    float norm_min_;
    float norm_scale_;
    size_t slot_capacity_;
    std::vector<Context> contexts_;
};

class RqGpuDistanceBatched final : public RqGpuDistance
{
    struct SlotState
    {
        bool queued = false;
        bool done = false;
        std::exception_ptr error;
    };

  public:
    RqGpuDistanceBatched(int device, uint32_t stages, uint32_t lut_stride, float norm_min,
                      float norm_max, uint32_t worker_count, size_t slot_capacity)
        : device_(device), stages_(stages), lut_stride_(lut_stride), norm_min_(norm_min),
          norm_scale_((norm_max - norm_min) / 256.0f),
          worker_count_(std::max(1u, worker_count)),
          slot_capacity_(std::max<size_t>(1, slot_capacity)), states_(worker_count_)
    {
        if (stages == 0 || lut_stride == 0)
            throw std::invalid_argument("RQ GPU distance requires non-empty codes and LUTs");
        if (slot_capacity_ > std::numeric_limits<size_t>::max() / worker_count_ ||
            slot_capacity_ * worker_count_ > std::numeric_limits<size_t>::max() / stages_)
            throw std::overflow_error("RQ GPU staging arena is too large");

        check_cuda(cudaSetDevice(device_), "cudaSetDevice");
        const size_t rows = slot_capacity_ * worker_count_;
        try
        {
            // Query threads gather scattered index codes directly into their
            // own pinned slots. The GPU worker can therefore snapshot the
            // ready queue without doing CPU-side preparation.
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_codes_), rows * stages_,
                                     cudaHostAllocPortable), "allocate pinned RQ code slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_norms_), rows,
                                     cudaHostAllocPortable), "allocate pinned RQ norm slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_distances_), rows * sizeof(float),
                                     cudaHostAllocPortable), "allocate pinned RQ result slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_metadata_),
                                     worker_count_ * sizeof(SlotMetadata), cudaHostAllocPortable),
                       "allocate pinned RQ slot metadata");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_batch_slots_),
                                     worker_count_ * sizeof(uint32_t), cudaHostAllocPortable),
                       "allocate pinned RQ batch descriptors");
            std::memset(host_metadata_, 0, worker_count_ * sizeof(SlotMetadata));

            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_codes_), rows * stages_),
                       "allocate device RQ code slots");
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_norms_), rows),
                       "allocate device RQ norm slots");
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_distances_), rows * sizeof(float)),
                       "allocate device RQ result slots");
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_metadata_),
                                  worker_count_ * sizeof(SlotMetadata)),
                       "allocate device RQ slot metadata");
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_batch_slots_),
                                  worker_count_ * sizeof(uint32_t)),
                       "allocate device RQ batch descriptors");
            check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags");
            gpu_worker_ = std::thread(&RqGpuDistanceBatched::run, this);
        }
        catch (...)
        {
            release();
            throw;
        }
    }

    ~RqGpuDistanceBatched() override
    {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        queue_changed_.notify_one();
        if (gpu_worker_.joinable())
            gpu_worker_.join();
        cudaSetDevice(device_);
        release();
    }

    size_t minimum_count() const noexcept override
    {
        return 128;
    }

    void compute(uint32_t worker, const uint8_t *all_codes, const uint8_t *all_norms,
                 const uint32_t *ids, size_t count, const float *device_lut,
                 float query_norm, float *out) override
    {
        if (worker >= worker_count_)
            throw std::out_of_range("RQ GPU distance worker index is out of range");

        size_t consumed = 0;
        while (consumed < count)
        {
            const size_t chunk = std::min(slot_capacity_, count - consumed);
            const size_t row_offset = static_cast<size_t>(worker) * slot_capacity_;
            uint8_t *slot_codes = host_codes_ + row_offset * stages_;
            uint8_t *slot_norms = host_norms_ + row_offset;
            for (size_t i = 0; i < chunk; ++i)
            {
                const uint32_t id = ids[consumed + i];
                std::memcpy(slot_codes + i * stages_,
                            all_codes + static_cast<size_t>(id) * stages_, stages_);
                slot_norms[i] = all_norms[id];
            }
            host_metadata_[worker].count = static_cast<uint32_t>(chunk);
            host_metadata_[worker].lut = device_lut;
            host_metadata_[worker].query_norm = query_norm;

            {
                std::unique_lock lock(mutex_);
                SlotState &state = states_[worker];
                if (state.queued)
                    throw std::logic_error("RQ GPU slot submitted twice by one search worker");
                state.queued = true;
                state.done = false;
                state.error = nullptr;
                ready_slots_.push_back(worker);
                queue_changed_.notify_one();
                slot_finished_.wait(lock, [&] { return state.done; });
                state.queued = false;
                if (state.error)
                    std::rethrow_exception(state.error);
            }

            std::memcpy(out + consumed, host_distances_ + row_offset, chunk * sizeof(float));
            consumed += chunk;
        }
    }

  private:
    void run() noexcept
    {
        cudaSetDevice(device_);
        while (true)
        {
            std::vector<uint32_t> batch;
            {
                std::unique_lock lock(mutex_);
                queue_changed_.wait(lock, [&] { return stopping_ || !ready_slots_.empty(); });
                if (stopping_ && ready_slots_.empty())
                    break;
                // Never wait to fill a batch. Requests arriving while this one
                // is on the GPU naturally form the next batch.
                batch.swap(ready_slots_);
            }

            std::exception_ptr error;
            try
            {
                process(batch);
            }
            catch (...)
            {
                error = std::current_exception();
            }

            {
                std::lock_guard lock(mutex_);
                for (uint32_t slot : batch)
                {
                    states_[slot].error = error;
                    states_[slot].done = true;
                }
            }
            slot_finished_.notify_all();
        }
    }

    void process(const std::vector<uint32_t> &batch)
    {
        uint32_t max_count = 0;
        for (size_t i = 0; i < batch.size(); ++i)
        {
            const uint32_t slot = batch[i];
            host_batch_slots_[i] = slot;
            max_count = std::max(max_count, host_metadata_[slot].count);
            const size_t row_offset = static_cast<size_t>(slot) * slot_capacity_;
            const size_t count = host_metadata_[slot].count;
            check_cuda(cudaMemcpyAsync(device_codes_ + row_offset * stages_,
                                       host_codes_ + row_offset * stages_, count * stages_,
                                       cudaMemcpyHostToDevice, stream_),
                       "copy RQ code slot to GPU");
            check_cuda(cudaMemcpyAsync(device_norms_ + row_offset,
                                       host_norms_ + row_offset, count,
                                       cudaMemcpyHostToDevice, stream_),
                       "copy RQ norm slot to GPU");
            check_cuda(cudaMemcpyAsync(device_metadata_ + slot, host_metadata_ + slot,
                                       sizeof(SlotMetadata), cudaMemcpyHostToDevice, stream_),
                       "copy RQ slot metadata to GPU");
        }
        check_cuda(cudaMemcpyAsync(device_batch_slots_, host_batch_slots_,
                                   batch.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream_),
                   "copy RQ batch descriptors to GPU");

        constexpr uint32_t threads = 256;
        constexpr uint32_t warps_per_block = threads / 32;
        const uint32_t row_blocks = (max_count + warps_per_block - 1) / warps_per_block;
        rq_lut_distance_batch_kernel<<<dim3(row_blocks, static_cast<uint32_t>(batch.size())),
                                       threads, 0, stream_>>>(
            device_metadata_, device_batch_slots_, static_cast<uint32_t>(batch.size()),
            device_codes_, device_norms_, slot_capacity_, stages_, lut_stride_,
            norm_scale_, norm_min_, device_distances_);
        check_cuda(cudaGetLastError(), "launch batched RQ LUT distance kernel");

        for (uint32_t slot : batch)
        {
            const size_t row_offset = static_cast<size_t>(slot) * slot_capacity_;
            const size_t count = host_metadata_[slot].count;
            check_cuda(cudaMemcpyAsync(host_distances_ + row_offset,
                                       device_distances_ + row_offset, count * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_),
                       "copy RQ result slot from GPU");
        }
        check_cuda(cudaStreamSynchronize(stream_), "wait for batched RQ GPU distances");
    }

    void release() noexcept
    {
        if (stream_) cudaStreamDestroy(stream_);
        if (host_codes_) cudaFreeHost(host_codes_);
        if (host_norms_) cudaFreeHost(host_norms_);
        if (host_distances_) cudaFreeHost(host_distances_);
        if (host_metadata_) cudaFreeHost(host_metadata_);
        if (host_batch_slots_) cudaFreeHost(host_batch_slots_);
        if (device_codes_) cudaFree(device_codes_);
        if (device_norms_) cudaFree(device_norms_);
        if (device_distances_) cudaFree(device_distances_);
        if (device_metadata_) cudaFree(device_metadata_);
        if (device_batch_slots_) cudaFree(device_batch_slots_);
        stream_ = nullptr;
        host_codes_ = nullptr;
        host_norms_ = nullptr;
        host_distances_ = nullptr;
        host_metadata_ = nullptr;
        host_batch_slots_ = nullptr;
        device_codes_ = nullptr;
        device_norms_ = nullptr;
        device_distances_ = nullptr;
        device_metadata_ = nullptr;
        device_batch_slots_ = nullptr;
    }

    int device_;
    uint32_t stages_;
    uint32_t lut_stride_;
    float norm_min_;
    float norm_scale_;
    uint32_t worker_count_;
    size_t slot_capacity_;
    std::vector<SlotState> states_;

    cudaStream_t stream_ = nullptr;
    uint8_t *host_codes_ = nullptr;
    uint8_t *host_norms_ = nullptr;
    float *host_distances_ = nullptr;
    SlotMetadata *host_metadata_ = nullptr;
    uint32_t *host_batch_slots_ = nullptr;
    uint8_t *device_codes_ = nullptr;
    uint8_t *device_norms_ = nullptr;
    float *device_distances_ = nullptr;
    SlotMetadata *device_metadata_ = nullptr;
    uint32_t *device_batch_slots_ = nullptr;

    std::thread gpu_worker_;
    std::mutex mutex_;
    std::condition_variable queue_changed_;
    std::condition_variable slot_finished_;
    std::vector<uint32_t> ready_slots_;
    bool stopping_ = false;
};

} // namespace

std::unique_ptr<RqGpuDistance> RqGpuDistance::create(int device, uint32_t stages,
                                                      uint32_t lut_stride, float norm_min,
                                                      float norm_max, uint32_t worker_count,
                                                      size_t initial_vectors)
{
    // At low concurrency a queue hop costs more than it saves. Once enough
    // search workers can overlap, use the slot worker so one launch serves all
    // requests that accumulated during the preceding batch.
    if (worker_count <= 8)
        return std::make_unique<RqGpuDistanceDirect>(device, stages, lut_stride, norm_min, norm_max,
                                                     worker_count, initial_vectors);
    return std::make_unique<RqGpuDistanceBatched>(device, stages, lut_stride, norm_min, norm_max,
                                                  worker_count, initial_vectors);
}

} // namespace diskann
