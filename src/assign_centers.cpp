#include "assign_centers.h"

#include "faiss_gpu_utils.h"
#include "fbin_file.h"

#include <faiss/gpu/GpuDistance.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace diskann
{
namespace
{
size_t checked_product(size_t a, size_t b, const char *what)
{
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw std::overflow_error(std::string("assign_centers: size overflow for ") + what);
    return a * b;
}
} // namespace

std::string center_assignments_path(const std::string &center_vecs_path)
{
    return center_vecs_path + "_assignments.ibin";
}

cluster_assignment_view::cluster_assignment_view(size_t count, const std::string &tmp_dir)
{
    bytes_ = count * sizeof(uint32_t);
    constexpr size_t memory_threshold = size_t{12} << 30;
    if (bytes_ <= memory_threshold)
    {
        memory_.resize(count);
        data_ = memory_.data();
        return;
    }

    std::filesystem::path dir =
        tmp_dir.empty() ? std::filesystem::temp_directory_path() : std::filesystem::path(tmp_dir);
    std::filesystem::create_directories(dir);
    std::string pattern = (dir / "diskann-point-centers-XXXXXX").string();
    std::vector<char> writable(pattern.begin(), pattern.end());
    writable.push_back('\0');
    fd_ = mkstemp(writable.data());
    if (fd_ < 0)
        throw std::runtime_error("assign_centers: failed to create temporary file");
    path_ = writable.data();
    if (ftruncate(fd_, static_cast<off_t>(bytes_)) != 0)
    {
        cleanup();
        throw std::runtime_error("assign_centers: failed to size temporary file");
    }
    mapping_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (mapping_ == MAP_FAILED)
    {
        mapping_ = nullptr;
        cleanup();
        throw std::runtime_error("assign_centers: failed to mmap temporary file");
    }
    mapped_bytes_ = bytes_;
    data_ = static_cast<uint32_t *>(mapping_);
    diskann::cout << "CenterAssign: mmap temporary assignments: " << path_ << ", bytes=" << bytes_ << std::endl;
}

cluster_assignment_view::cluster_assignment_view(const std::string &path, size_t points, size_t topk)
    : path_(path), persisted_(true)
{
    if (points > std::numeric_limits<uint32_t>::max() || topk > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("assign_centers: persisted assignment shape does not fit bin format");
    const std::string local_path = ensure_local_fbin(path, points);
    fd_ = open(local_path.c_str(), O_RDONLY);
    if (fd_ < 0)
        throw std::runtime_error("assign_centers: assignment file does not exist or cannot be opened: " + path);

    struct stat st{};
    uint32_t shape[2]{};
    if (fstat(fd_, &st) != 0 || pread(fd_, shape, sizeof(shape), 0) != static_cast<ssize_t>(sizeof(shape)))
    {
        cleanup();
        throw std::runtime_error("assign_centers: failed to read assignment file: " + path);
    }
    stored_topk_ = shape[1];
    bytes_ = checked_product(points, static_cast<size_t>(stored_topk_) * sizeof(uint32_t), "assignment bytes");
    const size_t expected_file_bytes = sizeof(shape) + bytes_;
    if (shape[0] != points || stored_topk_ < topk || static_cast<uint64_t>(st.st_size) != expected_file_bytes)
    {
        cleanup();
        throw std::runtime_error("assign_centers: assignment file has wrong shape: " + path);
    }
    mapping_ = mmap(nullptr, expected_file_bytes, PROT_READ, MAP_SHARED, fd_, 0);
    if (mapping_ == MAP_FAILED)
    {
        mapping_ = nullptr;
        cleanup();
        throw std::runtime_error("assign_centers: failed to mmap assignment file: " + path);
    }
    mapped_bytes_ = expected_file_bytes;
    data_ = reinterpret_cast<uint32_t *>(static_cast<char *>(mapping_) + sizeof(shape));
}

cluster_assignment_view::~cluster_assignment_view()
{
    cleanup();
}

cluster_assignment_view::cluster_assignment_view(cluster_assignment_view &&other) noexcept
    : memory_(std::move(other.memory_)), data_(other.data_), mapping_(other.mapping_), mapped_bytes_(other.mapped_bytes_),
      bytes_(other.bytes_), stored_topk_(other.stored_topk_), fd_(other.fd_), path_(std::move(other.path_)),
      persisted_(other.persisted_)
{
    if (!memory_.empty())
        data_ = memory_.data();
    other.data_ = nullptr;
    other.mapping_ = nullptr;
    other.mapped_bytes_ = 0;
    other.bytes_ = 0;
    other.stored_topk_ = 0;
    other.fd_ = -1;
    other.path_.clear();
}

std::span<const uint32_t> cluster_assignment_view::clusters(size_t point, size_t topk) const
{
    if (persisted_ && topk > stored_topk_)
        throw std::invalid_argument("assign_centers: requested cluster topk exceeds persisted assignment topk");
    const size_t stride = persisted_ ? stored_topk_ : topk;
    return {data_ + point * stride, topk};
}

void cluster_assignment_view::save(const std::string &path, size_t points, size_t topk) const
{
    if (points * topk * sizeof(uint32_t) != bytes_)
        throw std::invalid_argument("assign_centers: save shape does not match assignment count");
    diskann::save_bin(path, data_, points, topk);
}

void cluster_assignment_view::cleanup()
{
    data_ = nullptr;
    if (mapping_)
        munmap(mapping_, mapped_bytes_);
    mapping_ = nullptr;
    mapped_bytes_ = 0;
    if (fd_ >= 0)
        close(fd_);
    fd_ = -1;
    if (!path_.empty() && !persisted_)
        unlink(path_.c_str());
    path_.clear();
}

using center_knn_result_t = std::tuple<std::vector<float>, std::vector<int64_t>>;

template <typename T>
center_knn_result_t assign_most_similar_centers_to_vecs(float *center_vecs, size_t centers_num, uint32_t dim,
                                                        size_t k, T *base_vecs, size_t base_num,
                                                        faiss::gpu::StandardGpuResources *gpu_res)
{
    std::vector<float> dist(k * base_num);
    std::vector<int64_t> idxs(k * base_num);

    if (!gpu_res)
    {
        if constexpr (std::is_same_v<T, float>)
            faiss::knn_L2sqr(base_vecs, center_vecs, dim, base_num, centers_num, k, dist.data(), idxs.data());
        else
        {
            auto float_base = std::make_unique<float[]>(base_num * dim);
#pragma omp parallel for
            for (size_t i = 0; i < base_num * dim; ++i)
                float_base[i] = static_cast<float>(base_vecs[i]);
            faiss::knn_L2sqr(float_base.get(), center_vecs, dim, base_num, centers_num, k, dist.data(), idxs.data());
        }
    }
    else
    {
        faiss::gpu::GpuDistanceParams args;
        args.k = k;
        args.dims = dim;
        args.numVectors = centers_num;
        args.numQueries = base_num;
        args.ignoreOutDistances = true;
        args.outDistances = dist.data();
        args.outIndices = idxs.data();
        args.device = faiss::gpu::getCurrentDevice();
        constexpr size_t vec_limit = 2'000'000'000;
        constexpr size_t query_limit = 7'000'000'000;

        if constexpr (std::is_same_v<T, float>)
        {
            args.vectors = center_vecs;
            args.queries = base_vecs;
            args.vectorType = faiss::gpu::DistanceDataType::F32;
            args.queryType = faiss::gpu::DistanceDataType::F32;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        }
        else
        {
            auto fp16_centers = std::make_unique<diskann::float16_t[]>(centers_num * dim);
#pragma omp parallel for
            for (size_t i = 0; i < centers_num * dim; ++i)
                fp16_centers[i] = static_cast<diskann::float16_t>(center_vecs[i]);
            const void *base_ptr;
            std::unique_ptr<diskann::float16_t[]> fp16_base;
            if constexpr (std::is_same_v<T, diskann::float16_t>)
                base_ptr = base_vecs;
            else
            {
                fp16_base = std::make_unique<diskann::float16_t[]>(base_num * dim);
#pragma omp parallel for
                for (size_t i = 0; i < base_num * dim; ++i)
                    fp16_base[i] = static_cast<diskann::float16_t>(base_vecs[i]);
                base_ptr = fp16_base.get();
            }
            args.vectors = fp16_centers.get();
            args.queries = base_ptr;
            args.vectorType = faiss::gpu::DistanceDataType::F16;
            args.queryType = faiss::gpu::DistanceDataType::F16;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        }
    }
    return {std::move(dist), std::move(idxs)};
}

template <typename T>
cluster_assignment_view assign_centers_batched(float *center_vecs, size_t centers_num, uint32_t dim, size_t topk,
                                               T *base_vecs, size_t base_num,
                                               const disk_builder_extra_opts_t &opts,
                                               faiss::gpu::StandardGpuResources *gpu_res)
{
    if (topk == 0 || topk > centers_num)
        throw std::invalid_argument("assign_centers: topk must be in [1, centers_num]");
    cluster_assignment_view result(base_num * topk, opts.local_tmp_dir);
    constexpr size_t max_batch_points = 100'000'000;
    constexpr size_t working_bytes = size_t{6} << 30;
    const size_t per_point = topk * (sizeof(float) + sizeof(int64_t)) +
                             (gpu_res == nullptr && !std::is_same_v<T, float> ? dim * sizeof(float) : 0);
    const size_t batch_capacity =
        std::max<size_t>(1, std::min(max_batch_points, working_bytes / std::max<size_t>(1, per_point)));
    diskann::cout << "CenterAssign: KNN batch_points=" << batch_capacity << std::endl;

    for (size_t begin = 0; begin < base_num; begin += batch_capacity)
    {
        const size_t count = std::min(batch_capacity, base_num - begin);
        auto knn_result = assign_most_similar_centers_to_vecs<T>(
            center_vecs, centers_num, dim, topk, base_vecs + begin * dim, count,
            gpu_res);
        const auto &ids = std::get<1>(knn_result);
        const int64_t *id_data = ids.data();
        const size_t count_ids = count * topk;
        uint32_t *out = result.data() + begin * topk;
#pragma omp parallel for
        for (size_t i = 0; i < count_ids; ++i)
            out[i] = id_data[i] < 0 || static_cast<uint64_t>(id_data[i]) >= centers_num ||
                             static_cast<uint64_t>(id_data[i]) >= std::numeric_limits<uint32_t>::max()
                         ? std::numeric_limits<uint32_t>::max()
                         : static_cast<uint32_t>(id_data[i]);
        if (std::find(out, out + count_ids, std::numeric_limits<uint32_t>::max()) != out + count_ids)
            throw std::runtime_error("assign_centers: FAISS returned an invalid center id");
    }
    return result;
}
template <typename T>
void assign_base_points_to_centers(const fbin_file_t &data_file, const std::string &center_vecs_path,
                                   const std::string &assignments_path, const disk_builder_extra_opts_t &opts)
{
    if (opts.create_base_topk_assignment == 0)
        return;

    float *center_vecs = nullptr;
    size_t centers_num = 0, center_dim = 0;
    diskann::load_bin<float>(center_vecs_path, center_vecs, centers_num, center_dim);
    std::unique_ptr<float[]> center_vecs_guard(center_vecs);
    if (center_dim != data_file.dim)
        throw std::runtime_error("assign_base_points_to_centers: starter and base dimensions do not match");

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
    if (gpu_avail())
        gpu_res = get_faiss_gpu_res();
    auto assignments = assign_centers_batched<T>(
        center_vecs, centers_num, static_cast<uint32_t>(data_file.dim), opts.create_base_topk_assignment,
        mmaped_data_file.buf_as<T>(), data_file.num_points, opts, gpu_res.get());
    assignments.save(assignments_path, data_file.num_points, opts.create_base_topk_assignment);
    diskann::cout << " Written point-to-starter assignments to " << assignments_path << std::endl;
}

#define INSTANTIATE_ASSIGN_CENTERS(T)                                                                                  \
    template void assign_base_points_to_centers<T>(  \
        const fbin_file_t &data_file, const std::string &center_vecs_path, \
        const std::string &assignments_path, const disk_builder_extra_opts_t &opts);\
    template center_knn_result_t assign_most_similar_centers_to_vecs<T>(                                             \
        float *, size_t, uint32_t, size_t, T *, size_t, faiss::gpu::StandardGpuResources *);                          \
    template cluster_assignment_view assign_centers_batched<T>(                                                       \
        float *, size_t, uint32_t, size_t, T *, size_t, const disk_builder_extra_opts_t &,                            \
        faiss::gpu::StandardGpuResources *)

INSTANTIATE_ASSIGN_CENTERS(float);
INSTANTIATE_ASSIGN_CENTERS(int8_t);
INSTANTIATE_ASSIGN_CENTERS(uint8_t);
INSTANTIATE_ASSIGN_CENTERS(diskann::float16_t);
#undef INSTANTIATE_ASSIGN_CENTERS

} // namespace diskann
