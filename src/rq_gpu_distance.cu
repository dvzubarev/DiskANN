// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "rq_gpu_distance.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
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

struct BatchTile
{
    uint32_t slot = 0;
    uint32_t row_begin = 0;
};

constexpr uint32_t rq_warps_per_block = 8;

// One warp evaluates one code. Each block descriptor names an exact eight-row
// tile, so differently sized requests do not launch blocks up to the largest
// request in the batch.
__global__ void rq_lut_distance_batch_kernel(const SlotMetadata *slots,
                                             const BatchTile *batch_tiles,
                                             const uint8_t *codes,
                                             const uint8_t *norms,
                                             size_t slot_capacity,
                                             uint32_t stages,
                                             uint32_t lut_stride,
                                             float norm_scale,
                                             float norm_min,
                                             float *distances)
{
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const BatchTile tile = batch_tiles[blockIdx.x];
    const size_t row = static_cast<size_t>(tile.row_begin) + warp;
    const uint32_t slot = tile.slot;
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

    bool compute(uint32_t worker, const uint8_t *all_codes, const uint8_t *all_norms,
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
        return true;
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
    enum class SlotStatus : uint8_t
    {
        available,
        preparing,
        queued,
        processing,
        done
    };

    struct SlotState
    {
        std::atomic<SlotStatus> status{SlotStatus::available};
        std::exception_ptr error;
    };

  public:
    RqGpuDistanceBatched(int device, uint32_t stages, uint32_t lut_stride, float norm_min,
                      float norm_max, uint32_t worker_count, size_t slot_capacity)
        : device_(device), stages_(stages), lut_stride_(lut_stride), norm_min_(norm_min),
          norm_scale_((norm_max - norm_min) / 256.0f),
          worker_count_(std::max(1u, worker_count)),
          slot_capacity_(std::max<size_t>(1, slot_capacity)),
          states_(std::make_unique<SlotState[]>(worker_count_))
    {
        if (stages == 0 || lut_stride == 0)
            throw std::invalid_argument("RQ GPU distance requires non-empty codes and LUTs");
        if (slot_capacity_ > std::numeric_limits<uint32_t>::max() ||
            slot_capacity_ > std::numeric_limits<size_t>::max() / worker_count_ ||
            slot_capacity_ * worker_count_ > std::numeric_limits<size_t>::max() / stages_)
            throw std::overflow_error("RQ GPU staging arena is too large");
        const size_t tiles_per_slot =
            (slot_capacity_ + rq_warps_per_block - 1) / rq_warps_per_block;
        if (tiles_per_slot > std::numeric_limits<size_t>::max() / worker_count_ ||
            tiles_per_slot * worker_count_ > std::numeric_limits<size_t>::max() / sizeof(BatchTile))
            throw std::overflow_error("RQ GPU tile arena is too large");
        tile_capacity_ = tiles_per_slot * worker_count_;
        if (tile_capacity_ > std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("RQ GPU batch has too many tiles");
        // CUDA events perturb this very short path, so collect launch metrics
        // only in explicitly instrumented runs.
        const char *metrics = std::getenv("DISKANN_RQ_GPU_METRICS");
        metrics_enabled_ = metrics != nullptr && std::strcmp(metrics, "0") != 0;

        check_cuda(cudaSetDevice(device_), "cudaSetDevice");
        const size_t rows = slot_capacity_ * worker_count_;
        try
        {
            // Query threads gather scattered index codes directly into their
            // own pinned slots. The GPU worker can therefore snapshot the
            // ready queue without doing CPU-side preparation.
            constexpr unsigned mapped_flags = cudaHostAllocMapped | cudaHostAllocPortable;
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_codes_), rows * stages_,
                                     mapped_flags), "allocate mapped RQ code slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_norms_), rows,
                                     mapped_flags), "allocate mapped RQ norm slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_distances_), rows * sizeof(float),
                                     mapped_flags), "allocate mapped RQ result slots");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_metadata_),
                                     worker_count_ * sizeof(SlotMetadata), mapped_flags),
                       "allocate mapped RQ slot metadata");
            check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_batch_tiles_),
                                     tile_capacity_ * sizeof(BatchTile), mapped_flags),
                       "allocate mapped RQ batch tiles");
            std::memset(host_metadata_, 0, worker_count_ * sizeof(SlotMetadata));

            // The batches are transfer-bound: each code is consumed exactly
            // once and never reused on the device. Let the kernel read the
            // gathered pinned slots over PCIe instead of issuing several small
            // H2D/D2H copies per request through one serialized stream.
            check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_codes_),
                                                host_codes_, 0), "map RQ code slots to GPU");
            check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_norms_),
                                                host_norms_, 0), "map RQ norm slots to GPU");
            check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_distances_),
                                                host_distances_, 0), "map RQ result slots to GPU");
            check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_metadata_),
                                                host_metadata_, 0), "map RQ metadata to GPU");
            check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_batch_tiles_),
                                                host_batch_tiles_, 0), "map RQ tiles to GPU");
            check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags");
            if (metrics_enabled_)
            {
                check_cuda(cudaEventCreate(&kernel_started_), "create RQ kernel start event");
                check_cuda(cudaEventCreate(&kernel_finished_), "create RQ kernel finish event");
            }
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
        stopping_.store(true, std::memory_order_release);
        queue_epoch_.fetch_add(1, std::memory_order_release);
        std::atomic_notify_one(&queue_epoch_);
        if (gpu_worker_.joinable())
            gpu_worker_.join();
        if (metrics_enabled_)
            report_metrics();
        cudaSetDevice(device_);
        release();
    }

    size_t minimum_count() const noexcept override
    {
        return 128;
    }

    bool compute(uint32_t worker, const uint8_t *all_codes, const uint8_t *all_norms,
                 const uint32_t *ids, size_t count, const float *device_lut,
                 float query_norm, float *out) override
    {
        if (worker >= worker_count_)
            throw std::out_of_range("RQ GPU distance worker index is out of range");
        if (count == 0)
            return true;

        SlotState &state = states_[worker];
        SlotStatus expected = SlotStatus::available;
        if (!state.status.compare_exchange_strong(expected, SlotStatus::preparing,
                                                  std::memory_order_acquire))
            throw std::logic_error("RQ GPU slot submitted twice by one search worker");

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

            state.error = nullptr;
            state.status.store(SlotStatus::queued, std::memory_order_release);
            queue_epoch_.fetch_add(1, std::memory_order_release);
            std::atomic_notify_one(&queue_epoch_);

            SlotStatus status = state.status.load(std::memory_order_acquire);
            while (status != SlotStatus::done)
            {
                std::atomic_wait_explicit(&state.status, status, std::memory_order_acquire);
                status = state.status.load(std::memory_order_acquire);
            }
            if (state.error)
            {
                const std::exception_ptr error = state.error;
                state.status.store(SlotStatus::available, std::memory_order_release);
                std::rethrow_exception(error);
            }

            std::memcpy(out + consumed, host_distances_ + row_offset, chunk * sizeof(float));
            consumed += chunk;
            state.status.store(consumed < count ? SlotStatus::preparing : SlotStatus::available,
                               std::memory_order_release);
        }
        return true;
    }

  private:
    void run() noexcept
    {
        cudaSetDevice(device_);
        uint64_t observed_epoch = queue_epoch_.load(std::memory_order_acquire);
        while (true)
        {
            std::vector<uint32_t> batch;
            for (uint32_t slot = 0; slot < worker_count_; ++slot)
            {
                SlotStatus expected = SlotStatus::queued;
                if (states_[slot].status.compare_exchange_strong(
                        expected, SlotStatus::processing, std::memory_order_acquire))
                    batch.push_back(slot);
            }

            if (batch.empty())
            {
                if (stopping_.load(std::memory_order_acquire))
                    break;
                std::atomic_wait_explicit(&queue_epoch_, observed_epoch,
                                          std::memory_order_acquire);
                observed_epoch = queue_epoch_.load(std::memory_order_acquire);
                continue;
            }

            // Never wait to fill a batch. Requests arriving while this one is
            // on the GPU naturally form the next batch.
            std::exception_ptr error;
            try
            {
                process(batch);
            }
            catch (...)
            {
                error = std::current_exception();
            }

            for (uint32_t slot : batch)
            {
                SlotState &state = states_[slot];
                state.error = error;
                state.status.store(SlotStatus::done, std::memory_order_release);
                std::atomic_notify_one(&state.status);
            }
            observed_epoch = queue_epoch_.load(std::memory_order_acquire);
        }
    }

    void process(const std::vector<uint32_t> &batch)
    {
        using clock = std::chrono::steady_clock;
        const auto prepare_started = metrics_enabled_ ? clock::now() : clock::time_point{};
        uint32_t max_count = 0;
        size_t tile_count = 0;
        uint64_t vector_count = 0;
        for (uint32_t slot : batch)
        {
            const uint32_t count = host_metadata_[slot].count;
            max_count = std::max(max_count, count);
            vector_count += count;
            for (size_t row = 0; row < count; row += rq_warps_per_block)
            {
                if (tile_count == tile_capacity_)
                    throw std::logic_error("RQ GPU batch tile arena is exhausted");
                host_batch_tiles_[tile_count++] =
                    BatchTile{slot, static_cast<uint32_t>(row)};
            }
        }

        if (metrics_enabled_)
        {
            prepare_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - prepare_started).count());
            ++batch_count_;
            request_count_ += batch.size();
            vector_count_ += vector_count;
            compact_blocks_ += tile_count;
            legacy_blocks_ +=
                ((max_count + rq_warps_per_block - 1) / rq_warps_per_block) * batch.size();
        }

        constexpr uint32_t threads = rq_warps_per_block * 32;
        const auto submit_started = metrics_enabled_ ? clock::now() : clock::time_point{};
        if (metrics_enabled_)
            check_cuda(cudaEventRecord(kernel_started_, stream_), "record RQ kernel start");
        rq_lut_distance_batch_kernel<<<static_cast<uint32_t>(tile_count), threads, 0, stream_>>>(
            device_metadata_, device_batch_tiles_, device_codes_, device_norms_,
            slot_capacity_, stages_, lut_stride_, norm_scale_, norm_min_, device_distances_);
        check_cuda(cudaGetLastError(), "launch batched RQ LUT distance kernel");
        if (metrics_enabled_)
        {
            check_cuda(cudaEventRecord(kernel_finished_, stream_), "record RQ kernel finish");
            check_cuda(cudaEventSynchronize(kernel_finished_), "wait for timed RQ GPU distances");
            float elapsed_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&elapsed_ms, kernel_started_, kernel_finished_),
                       "measure RQ GPU kernel");
            kernel_ms_ += elapsed_ms;
            submit_wait_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - submit_started).count());
        }
        else
        {
            check_cuda(cudaStreamSynchronize(stream_), "wait for batched RQ GPU distances");
        }
    }

    void report_metrics() const
    {
        const double prepare_ms = static_cast<double>(prepare_ns_) / 1e6;
        const double submit_wait_ms = static_cast<double>(submit_wait_ns_) / 1e6;
        const double non_kernel_ms = std::max(0.0, submit_wait_ms - kernel_ms_);
        const uint64_t avoided_blocks = legacy_blocks_ - compact_blocks_;
        const double block_reduction = legacy_blocks_ == 0 ? 0.0 :
            100.0 * static_cast<double>(avoided_blocks) / static_cast<double>(legacy_blocks_);
        const double kernel_us_per_batch = batch_count_ == 0 ? 0.0 :
            kernel_ms_ * 1000.0 / static_cast<double>(batch_count_);
        const double non_kernel_us_per_batch = batch_count_ == 0 ? 0.0 :
            non_kernel_ms * 1000.0 / static_cast<double>(batch_count_);
        std::cerr << "RQ GPU metrics: batches=" << batch_count_
                  << " requests=" << request_count_
                  << " vectors=" << vector_count_
                  << " compact_blocks=" << compact_blocks_
                  << " legacy_blocks=" << legacy_blocks_
                  << " avoided_blocks=" << avoided_blocks
                  << " block_reduction_pct=" << block_reduction
                  << " prepare_ms=" << prepare_ms
                  << " kernel_ms=" << kernel_ms_
                  << " kernel_us_per_batch=" << kernel_us_per_batch
                  << " submit_wait_ms=" << submit_wait_ms
                  << " non_kernel_submit_ms=" << non_kernel_ms
                  << " non_kernel_submit_us_per_batch=" << non_kernel_us_per_batch
                  << std::endl;
    }

    void release() noexcept
    {
        if (kernel_started_) cudaEventDestroy(kernel_started_);
        if (kernel_finished_) cudaEventDestroy(kernel_finished_);
        if (stream_) cudaStreamDestroy(stream_);
        if (host_codes_) cudaFreeHost(host_codes_);
        if (host_norms_) cudaFreeHost(host_norms_);
        if (host_distances_) cudaFreeHost(host_distances_);
        if (host_metadata_) cudaFreeHost(host_metadata_);
        if (host_batch_tiles_) cudaFreeHost(host_batch_tiles_);
        // device_* alias the mapped host allocations above.
        kernel_started_ = nullptr;
        kernel_finished_ = nullptr;
        stream_ = nullptr;
        host_codes_ = nullptr;
        host_norms_ = nullptr;
        host_distances_ = nullptr;
        host_metadata_ = nullptr;
        host_batch_tiles_ = nullptr;
        device_codes_ = nullptr;
        device_norms_ = nullptr;
        device_distances_ = nullptr;
        device_metadata_ = nullptr;
        device_batch_tiles_ = nullptr;
    }

    int device_;
    uint32_t stages_;
    uint32_t lut_stride_;
    float norm_min_;
    float norm_scale_;
    uint32_t worker_count_;
    size_t slot_capacity_;
    size_t tile_capacity_ = 0;
    std::unique_ptr<SlotState[]> states_;
    bool metrics_enabled_ = false;

    cudaStream_t stream_ = nullptr;
    cudaEvent_t kernel_started_ = nullptr;
    cudaEvent_t kernel_finished_ = nullptr;
    uint8_t *host_codes_ = nullptr;
    uint8_t *host_norms_ = nullptr;
    float *host_distances_ = nullptr;
    SlotMetadata *host_metadata_ = nullptr;
    BatchTile *host_batch_tiles_ = nullptr;
    uint8_t *device_codes_ = nullptr;
    uint8_t *device_norms_ = nullptr;
    float *device_distances_ = nullptr;
    SlotMetadata *device_metadata_ = nullptr;
    BatchTile *device_batch_tiles_ = nullptr;

    std::thread gpu_worker_;
    std::atomic<uint64_t> queue_epoch_{0};
    std::atomic<bool> stopping_{false};

    uint64_t batch_count_ = 0;
    uint64_t request_count_ = 0;
    uint64_t vector_count_ = 0;
    uint64_t compact_blocks_ = 0;
    uint64_t legacy_blocks_ = 0;
    uint64_t prepare_ns_ = 0;
    uint64_t submit_wait_ns_ = 0;
    double kernel_ms_ = 0.0;
};

} // namespace

std::unique_ptr<RqGpuDistance> RqGpuDistance::create(int device, uint32_t stages,
                                                      uint32_t lut_stride, float norm_min,
                                                      float norm_max, uint32_t worker_count,
                                                      size_t initial_vectors,
                                                      Implementation implementation)
{
    // At low concurrency a queue hop costs more than it saves. Once enough
    // search workers can overlap, use the slot worker so one launch serves all
    // requests that accumulated during the preceding batch.
    const bool use_direct = implementation == Implementation::direct ||
                            (implementation == Implementation::auto_select && worker_count <= 8);
    if (use_direct)
        return std::make_unique<RqGpuDistanceDirect>(device, stages, lut_stride, norm_min, norm_max,
                                                     worker_count, initial_vectors);
    return std::make_unique<RqGpuDistanceBatched>(device, stages, lut_stride, norm_min, norm_max,
                                                  worker_count, initial_vectors);
}

} // namespace diskann
