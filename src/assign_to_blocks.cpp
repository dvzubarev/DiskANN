#include "assign_to_blocks.h"

#include "utils.h"
#include "timer.h"
#include "distance_dispatch.h"
#include "faiss_gpu_utils.h"
#include "mmaped_graph_store.h"

#include <faiss/utils/distances.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuDistance.h>

#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <filesystem>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace diskann{

namespace
{
size_t checked_product(size_t a, size_t b, const char *what)
{
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw std::overflow_error(std::string("assign_points_to_blocks: size overflow for ") + what);
    return a * b;
}
} // namespace

void blocks_mapping_t::validate() const
{
    std::vector<uint8_t> seen(idx2block_.size(), 0);
    for (size_t block = 0; block < num_blocks(); ++block)
    {
        const size_t target = std::min(points_per_block_, idx2block_.size() - block * points_per_block_);
        for (size_t slot = 0; slot < target; ++slot)
        {
            const uint32_t point = block_point(static_cast<uint32_t>(block), static_cast<uint32_t>(slot));
            if (point == EMPTY || point >= idx2block_.size())
                throw std::logic_error("blocks_mapping_t: empty or out-of-range live output slot");
            if (seen[point]++)
                throw std::logic_error("blocks_mapping_t: duplicate point in block2idx");
            if (idx_block(point) != block)
                throw std::logic_error("blocks_mapping_t: idx2block and block2idx disagree");
        }
    }
    if (std::find(seen.begin(), seen.end(), uint8_t{0}) != seen.end())
        throw std::logic_error("blocks_mapping_t: incomplete point assignment");
}

struct clust_assign_helper_t{
    static constexpr uint32_t NONP = std::numeric_limits<uint32_t>::max();
    //types
    using coocs_t = std::vector<std::pair<uint32_t, uint32_t>>;
    using heap_t = std::vector<coocs_t>;
    using heap_pred_t = std::function<bool(const coocs_t&, const coocs_t&)>;


    clust_assign_helper_t (const std::vector<int64_t>& sim_centers_idxs,
                           size_t topk, size_t vecs_num, size_t centers_num,
                           size_t points_per_block,
                           blocks_mapping_t& blocks_mapping)
    :centrs_assignments_(centers_num), blocks_mapping_(blocks_mapping), topk_(points_per_block)
    {

        heap_pred_ = [](const coocs_t& c1, const coocs_t& c2){return c1.back().second < c2.back().second;};
        init(sim_centers_idxs, topk, vecs_num, centers_num);
    }


    void init(const std::vector<int64_t>& sim_centers_idxs, size_t topk, size_t vecs_num, size_t centers_num){
        for (auto it = centrs_assignments_.begin(); it != centrs_assignments_.end(); ++it)
            it->reserve(10 * vecs_num / centers_num);

        for (uint32_t i=0; i < vecs_num; ++i) {
            const int64_t* point_topk = sim_centers_idxs.data() + i * topk;
            for(uint32_t ci = 0; ci < topk; ++ci){
                uint32_t center_idx = point_topk[ci];
                centrs_assignments_[center_idx].push_back(i);
            }

        }
        size_t post_list_max_sz = 0;
        size_t post_list_min_sz = std::numeric_limits<size_t>::max();
        uint64_t post_list_total_sz = 0;

        for (auto it = centrs_assignments_.begin(); it != centrs_assignments_.end(); ++it){
            post_list_max_sz = std::max(post_list_max_sz, it->size());
            post_list_min_sz = std::min(post_list_min_sz, it->size());
            post_list_total_sz += it->size();
        }
        diskann::cout<<"post_list stat: max_sz="<<post_list_max_sz<<", min_sz="<<post_list_min_sz<<" avg="<<(float)post_list_total_sz / (float)centers_num<<std::endl;
        avg_post_list_sz_ = (float)post_list_total_sz / (float)centers_num;

    }

    void add_new_point(uint32_t idx, std::span<int64_t> point_centers){
        blocks_mapping_.assign(idx, cur_block_idx_, cur_block_sz_);
        ++cur_block_sz_;

        //push new point to the current heap
        std::unordered_map<uint32_t, uint32_t> fast_inter_map(2 * avg_post_list_sz_);
        for (auto ci : point_centers){
            const auto& post_list = centrs_assignments_[ci];

            for (auto oidx : post_list){
                if (blocks_mapping_.is_assigned(oidx))
                    continue;
                fast_inter_map[oidx] += 1;
            }
        }
        if (fast_inter_map.empty()) {
            //TODO add to stat
            return;
        }

        std::vector<std::pair<uint32_t, uint32_t>> sorted_cooccs(fast_inter_map.begin(), fast_inter_map.end());
        auto middle = std::end(sorted_cooccs);
        if (topk_ < sorted_cooccs.size()) {
            middle = std::begin(sorted_cooccs) + topk_;
        }
        std::partial_sort(std::begin(sorted_cooccs), middle, std::end(sorted_cooccs),
                          [](const auto& p1, const auto& p2){return p1.second > p2.second;});
        sorted_cooccs.resize(std::min(topk_, sorted_cooccs.size()));
        //Sort in ascending order, it is more convient to delete elements from the back.
        std::reverse(std::begin(sorted_cooccs), std::end(sorted_cooccs));

        coocs_total_sz_ += sorted_cooccs.size();
        for (const auto& el : sorted_cooccs){
            coocs_val_total_ += el.second;
        }


        heap_.emplace_back(std::move(sorted_cooccs));
        std::push_heap(heap_.begin(), heap_.end(), heap_pred_);
    }

    uint32_t select_next_point(){
        while(!heap_.empty()){
            auto& head = heap_.front();
            auto idx = head.back().first;

            head.pop_back();

            if (head.empty()){
                std::pop_heap(heap_.begin(), heap_.end(), heap_pred_);
                heap_.pop_back();
            }else{
                //adjust heap
                unsigned i = 0;
                auto heap_sz = heap_.size();
                while (true){
                    unsigned c1 = i * 2 + 1;
                    if (c1 >= heap_sz)
                        break;
                    unsigned swap_pos = c1;
                    if (c1 + 1 < heap_sz)
                        swap_pos = heap_pred_(heap_[c1], heap_[c1 + 1]) ? c1 + 1 : c1;

                    if(not heap_pred_(heap_[i], heap_[swap_pos]))
                        break;

                    std::swap(heap_[swap_pos], heap_[i]);
                    i = swap_pos;
                }

            }
            if( blocks_mapping_.is_assigned(idx) )
                continue;

            return idx;
        }
        return NONP;
    }
    void open_new_block(){
        heap_.clear();
        cur_block_idx_ += 1;
        cur_block_sz_ = 0;
    }

    uint32_t block_size(){
        return cur_block_sz_;
    }



    blocks_mapping_t& blocks_mapping_;
    size_t topk_; //take topk from each post-list
    std::vector<std::vector<uint32_t>> centrs_assignments_;
    uint32_t cur_block_idx_ = 0;
    uint32_t cur_block_sz_ = 0;
    float avg_post_list_sz_;
    heap_t heap_;
    heap_pred_t heap_pred_;

    uint64_t coocs_total_sz_ = 0;
    uint64_t coocs_val_total_ = 0;
};


//from starters utils
template <typename T>
auto assign_most_similar_centers_to_vecs(float* center_vecs, size_t centers_num, uint32_t dim,
                                         size_t k,
                                         T* base_vecs, size_t base_num,
                                         faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    std::vector<float> dist(k * base_num);
    std::vector<int64_t> idxs(k * base_num);

    if (not gpu_res){
        // knn_L2sqr only supports float
        if constexpr (std::is_same_v<T, float>) {
            faiss::knn_L2sqr(base_vecs, center_vecs, dim, base_num, centers_num, k, dist.data(), idxs.data());
        } else {
            auto float_base = std::make_unique<float[]>(base_num * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < base_num * dim; i++) {
                float_base[i] = static_cast<float>(base_vecs[i]);
            }
            faiss::knn_L2sqr(float_base.get(), center_vecs, dim, base_num, centers_num, k, dist.data(), idxs.data());
        }
    }else{
        int device = faiss::gpu::getCurrentDevice();

        faiss::gpu::GpuDistanceParams args;
        args.k = k;
        args.dims = dim;
        args.numVectors = centers_num;
        args.numQueries = base_num;
        args.ignoreOutDistances = true;
        args.outDistances = dist.data();
        args.outIndices = idxs.data();
        args.device = device;
        size_t vec_limit = 2'000'000'000;
        size_t query_limit = 7'000'000'000;

        // bfKnn requires vectorType == queryType
        if constexpr (std::is_same_v<T, float>) {
            args.vectors = center_vecs;
            args.queries = base_vecs;
            args.vectorType = faiss::gpu::DistanceDataType::F32;
            args.queryType = faiss::gpu::DistanceDataType::F32;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        } else {
            // Convert centers to fp16 to match base data type
            auto fp16_centers = std::make_unique<diskann::float16_t[]>(centers_num * dim);
            #pragma omp parallel for
            for (size_t i = 0; i < centers_num * dim; i++) {
                fp16_centers[i] = static_cast<diskann::float16_t>(center_vecs[i]);
            }
            const void* base_ptr;
            std::unique_ptr<diskann::float16_t[]> fp16_base;
            if constexpr (std::is_same_v<T, diskann::float16_t>) {
                base_ptr = base_vecs;
            } else {
                // int8/uint8 -> fp16
                fp16_base = std::make_unique<diskann::float16_t[]>(base_num * dim);
                #pragma omp parallel for
                for (size_t i = 0; i < base_num * dim; i++) {
                    fp16_base[i] = static_cast<diskann::float16_t>(base_vecs[i]);
                }
                base_ptr = fp16_base.get();
            }
            args.vectors = fp16_centers.get();
            args.queries = base_ptr;
            args.vectorType = faiss::gpu::DistanceDataType::F16;
            args.queryType = faiss::gpu::DistanceDataType::F16;
            faiss::gpu::bfKnn_tiling(gpu_res, args, vec_limit, query_limit);
        }
    }

    return std::tuple(std::move(dist), std::move(idxs));
}



class cluster_assignment_view
{
  public:
    cluster_assignment_view(size_t count, const std::string &tmp_dir)
    {
        bytes_ = checked_product(count, sizeof(uint32_t), "cluster assignments");
        // Keep assignments up to 12 GiB in RAM. Larger assignments are
        // explicitly mmap-backed instead of relying on allocation failure.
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
        std::string pattern = (dir / "diskann-block-clusters-XXXXXX").string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back('\0');
        fd_ = mkstemp(writable.data());
        if (fd_ < 0)
            throw std::runtime_error("assign_points_to_blocks: failed to create cluster temporary file");
        path_ = writable.data();
        if (ftruncate(fd_, static_cast<off_t>(bytes_)) != 0)
        {
            cleanup();
            throw std::runtime_error("assign_points_to_blocks: failed to size cluster temporary file");
        }
        data_ = static_cast<uint32_t *>(mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (data_ == MAP_FAILED)
        {
            data_ = nullptr;
            cleanup();
            throw std::runtime_error("assign_points_to_blocks: failed to mmap cluster temporary file");
        }
        diskann::cout << "BlocksAssign: mmap cluster assignments: " << path_ << ", bytes=" << bytes_ << std::endl;
    }

    ~cluster_assignment_view() { cleanup(); }
    cluster_assignment_view(const cluster_assignment_view &) = delete;
    cluster_assignment_view &operator=(const cluster_assignment_view &) = delete;
    cluster_assignment_view(cluster_assignment_view &&other) noexcept
        : memory_(std::move(other.memory_)), data_(other.data_), bytes_(other.bytes_), fd_(other.fd_),
          path_(std::move(other.path_))
    {
        if (!memory_.empty())
            data_ = memory_.data();
        other.data_ = nullptr;
        other.bytes_ = 0;
        other.fd_ = -1;
        other.path_.clear();
    }

    uint32_t *data() { return data_; }
    const uint32_t *data() const { return data_; }
    std::span<const uint32_t> clusters(size_t point, size_t topk) const
    {
        return {data_ + checked_product(point, topk, "cluster lookup"), topk};
    }
    size_t temporary_bytes() const { return path_.empty() ? 0 : bytes_; }

  private:
    void cleanup()
    {
        if (data_ && memory_.empty())
            munmap(data_, bytes_);
        data_ = nullptr;
        if (fd_ >= 0)
            close(fd_);
        fd_ = -1;
        if (!path_.empty())
            unlink(path_.c_str());
        path_.clear();
    }

    std::vector<uint32_t> memory_;
    uint32_t *data_ = nullptr;
    size_t bytes_ = 0;
    int fd_ = -1;
    std::string path_;
};

template <typename T>
cluster_assignment_view assign_centers_batched(float *center_vecs, size_t centers_num, uint32_t dim, size_t topk,
                                               T *base_vecs, size_t base_num,
                                               const disk_builder_extra_opts_t &opts,
                                               faiss::gpu::StandardGpuResources *gpu_res)
{
    if (topk == 0 || topk > centers_num)
        throw std::invalid_argument("assign_points_to_blocks: cluster topk must be in [1, centers_num]");
    const size_t result_count = checked_product(base_num, topk, "N * cluster topk");
    cluster_assignment_view result(result_count, opts.local_tmp_dir);

    // Bound the per-batch FAISS outputs and CPU conversion buffer to 6 GiB,
    // while allowing up to 100M points when vectors/results are small. GPU
    // top-k does not use the CPU float conversion buffer.
    constexpr size_t max_batch_points = 100'000'000;
    constexpr size_t working_bytes = size_t{6} << 30;
    const size_t knn_result_bytes = topk * (sizeof(float) + sizeof(int64_t));
    const size_t conversion_bytes = gpu_res == nullptr && !std::is_same_v<T, float> ? dim * sizeof(float) : 0;
    const size_t per_point = knn_result_bytes + conversion_bytes;
    const size_t batch_capacity =
        std::max<size_t>(1, std::min(max_batch_points, working_bytes / std::max<size_t>(1, per_point)));
    diskann::cout << "BlocksAssign: cluster KNN batch_points=" << batch_capacity << std::endl;

    for (size_t begin = 0; begin < base_num; begin += batch_capacity)
    {
        const size_t count = std::min(batch_capacity, base_num - begin);
        auto knn_result = assign_most_similar_centers_to_vecs<T>(
            center_vecs, centers_num, dim, topk, base_vecs + checked_product(begin, dim, "base batch offset"), count,
            gpu_res);
        auto &ids = std::get<1>(knn_result);
        const size_t batch_results = checked_product(count, topk, "batch cluster results");
        uint32_t *out = result.data() + checked_product(begin, topk, "cluster output offset");
        const int64_t *id_data = ids.data();
#pragma omp parallel for
        for (size_t i = 0; i < batch_results; ++i)
        {
            if (id_data[i] < 0 || static_cast<uint64_t>(id_data[i]) >= centers_num ||
                static_cast<uint64_t>(id_data[i]) >= blocks_mapping_t::EMPTY)
                out[i] = blocks_mapping_t::EMPTY;
            else
                out[i] = static_cast<uint32_t>(id_data[i]);
        }
        if (std::find(out, out + batch_results, blocks_mapping_t::EMPTY) != out + batch_results)
            throw std::runtime_error("assign_points_to_blocks: FAISS returned an invalid cluster id");
    }
    return result;
}

template <typename T>
blocks_mapping_t clust_assign_algo(const disk_builder_extra_opts_t& opts,
                                   float* center_vecs, size_t centers_num,
                                   size_t points_per_block,
                                   const fbin_file_t& data_file,
                                   faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    T* base_vecs = mmaped_data_file.buf_as<T>();
    size_t topk = opts.block_assigning_clust_topk;

    T* vecs = base_vecs;
    size_t vecs_num = data_file.num_points;

    Timer timer;
    diskann::cout<<"assign_most_similar_centers_to_vecs: centers_num="<<centers_num<<", vecs_num="<<vecs_num<<", topk="<<topk<<std::endl;
    auto [dist, sim_centers_idxs] = assign_most_similar_centers_to_vecs<T>(center_vecs, centers_num, data_file.dim,
                                                                            topk, vecs, vecs_num, gpu_res);
    dist.resize(0);
    dist.shrink_to_fit();
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: assign centers to points") << std::endl;
    timer.reset();

    blocks_mapping_t blocks_mapping{data_file.num_points, points_per_block};
    clust_assign_helper_t helper (sim_centers_idxs,
                            topk, vecs_num, centers_num,
                            points_per_block,
                            blocks_mapping);
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: init inv indexes") << std::endl;
    timer.reset();

    for (uint32_t i=0; i < data_file.num_points; ++i) {
        if (blocks_mapping.is_assigned(i)) {
            continue;
        }

        helper.add_new_point(i, std::span(sim_centers_idxs.data() + i * topk, topk));

        while(helper.block_size() < points_per_block){

            uint32_t next_idx = helper.select_next_point();

            if (next_idx == clust_assign_helper_t::NONP) {
                break;
            }
            helper.add_new_point(next_idx, std::span(sim_centers_idxs.data() + next_idx * topk, topk));
        }

        if (helper.block_size() >= points_per_block) {
            helper.open_new_block();
        }
    }
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: main loop") << std::endl;
    timer.reset();

    std::cout << "avg coocs size="
              << (vecs_num == 0 ? 0.0 : static_cast<double>(helper.coocs_total_sz_) / vecs_num) << std::endl;
    std::cout << "avg coocs value="
              << (helper.coocs_total_sz_ == 0 ? 0.0
                                              : static_cast<double>(helper.coocs_val_total_) / helper.coocs_total_sz_)
              << std::endl;

    return blocks_mapping;
}

template <typename GraphView>
blocks_mapping_t nns_simple_assign_algo(const disk_builder_extra_opts_t& opts,
                                        const GraphView& graph,
                                        size_t points_per_block,
                                        const fbin_file_t& data_file,
                                        faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    blocks_mapping_t blocks_mapping{data_file.num_points, points_per_block};

    Timer timer;

    uint32_t block_idx = 0, cur_block_size = 0;
    for (uint32_t i=0; i < data_file.num_points; ++i) {
        if (blocks_mapping.is_assigned(i)) {
            continue;
        }
        blocks_mapping.assign(i, block_idx, cur_block_size);
        cur_block_size += 1;
        const auto& nns = graph.get_neighbours(i);
        for (auto nn_idx : nns){
            if (cur_block_size >= points_per_block) {
                break;
            }
            if (blocks_mapping.is_assigned(nn_idx)) {
                continue;
            }
            blocks_mapping.assign(nn_idx, block_idx, cur_block_size);
            cur_block_size += 1;
        }

        if (cur_block_size >= points_per_block) {
            block_idx += 1;
            cur_block_size = 0;
        }
    }
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: main loop") << std::endl;
    return blocks_mapping;
}

struct block_candidate_score_t
{
    uint32_t forward_edges = 0;
    uint32_t geometric_samples = 0;
    double distance_sum = 0;
    double angular_similarity_sum = 0;
};

struct block_score_weights_t
{
    double nns = 1;
    double distance = 0;
    double angle = 0;
};

template <typename T>
float point_distance(const T *data, size_t dim, uint32_t a, uint32_t b)
{
    const T *va = data + static_cast<size_t>(a) * dim;
    const T *vb = data + static_cast<size_t>(b) * dim;
    if constexpr (std::is_same_v<T, int8_t>)
    {
        // distance_dispatch has no signed-byte kernel; widen once and still use
        // the dynamically selected SIMD float kernel rather than a scalar loop.
        std::vector<float> converted_a(dim);
        std::vector<float> converted_b(dim);
        std::transform(va, va + dim, converted_a.begin(), [](int8_t value) { return static_cast<float>(value); });
        std::transform(vb, vb + dim, converted_b.begin(), [](int8_t value) { return static_cast<float>(value); });
        return std::sqrt(l2_float_dispatch(converted_a.data(), converted_b.data(), static_cast<uint32_t>(dim)));
    }
    else
    {
        return std::sqrt(l2_dist(va, vb, static_cast<uint32_t>(dim)));
    }
}

template <typename T>
float point_angular_similarity(const T *data, size_t dim, uint32_t a, uint32_t b)
{
    const T *va = data + static_cast<size_t>(a) * dim;
    const T *vb = data + static_cast<size_t>(b) * dim;
    const float *fa = nullptr;
    const float *fb = nullptr;
    std::vector<float> converted_a;
    std::vector<float> converted_b;
    if constexpr (std::is_same_v<T, float>)
    {
        fa = va;
        fb = vb;
    }
    else
    {
        converted_a.resize(dim);
        converted_b.resize(dim);
        for (size_t i = 0; i < dim; ++i)
        {
            converted_a[i] = static_cast<float>(va[i]);
            converted_b[i] = static_cast<float>(vb[i]);
        }
        fa = converted_a.data();
        fb = converted_b.data();
    }

    const uint32_t length = static_cast<uint32_t>(dim);
    const float norm_a = ip_float_dispatch(fa, fa, length);
    const float norm_b = ip_float_dispatch(fb, fb, length);
    if (norm_a == 0 || norm_b == 0) return 0;
    const float dot = ip_float_dispatch(fa, fb, length);
    const float cosine = std::clamp(dot / std::sqrt(norm_a * norm_b), -1.0f, 1.0f);
    return 1.0f - std::acos(cosine) / static_cast<float>(M_PI);
}

template <typename T, typename GraphView>
blocks_mapping_t parallel_nns_assign_algo(const GraphView &graph, size_t points_per_block,
                                          const fbin_file_t &data_file, const T *data,
                                          block_score_weights_t weights,
                                          const cluster_assignment_view *cluster_mapping = nullptr,
                                          uint32_t cluster_topk = 0)
{
    blocks_mapping_t mapping(data_file.num_points, points_per_block);
    if (data_file.num_points == 0)
        return mapping;
    if (weights.nns < 0 || weights.distance < 0 || weights.angle < 0)
        throw std::invalid_argument("assign_points_to_blocks: score weights must be non-negative");

    std::atomic<size_t> seed_cursor{0};
    std::atomic<uint64_t> contention_losses{0};
    std::atomic<uint64_t> fallback_seeds{0};
    std::atomic<uint64_t> candidate_size_sum{0};
    std::atomic<uint64_t> candidate_size_samples{0};
    std::atomic<bool> builder_failed{false};
    const size_t block_count = mapping.num_blocks();

    // Reserve only the seeds needed by the initially active builders. Without
    // this barrier, those builders can claim adjacent fallback seeds and split
    // the same neighborhood based on OpenMP start-up timing. Later blocks use
    // the shared fallback cursor when a worker becomes available.
    const size_t initial_builder_count =
        std::min(block_count, static_cast<size_t>(std::max(1, omp_get_max_threads())));
    const size_t seed_stride = data_file.num_points / initial_builder_count;
    const size_t extra_seed_spacing = data_file.num_points % initial_builder_count;
    for (size_t block_number = 0; block_number < initial_builder_count; ++block_number)
    {
        // This is block_number * N / initial_builder_count without a
        // potentially overflowing multiplication.
        const size_t seed = block_number * seed_stride + std::min(block_number, extra_seed_spacing);
        if (!mapping.try_claim(static_cast<uint32_t>(seed), static_cast<uint32_t>(block_number), 0))
            throw std::logic_error("BlocksAssign: failed to reserve initial builder seed");
    }

    const size_t max_candidate_reserve =
        checked_product(points_per_block, graph.max_observed_degree(), "candidate reserve");
    const size_t max_block_cluster_reserve =
        cluster_topk == 0 ? 0 : checked_product(points_per_block, cluster_topk, "block cluster reserve");

    Timer timer;
    // Parallel ordering is intentionally nondeterministic: ownership races
    // decide which block wins a candidate. OMP_NUM_THREADS/the process OpenMP
    // setting controls worker count; one-thread execution remains supported.
#pragma omp parallel
    {
        // Each worker reuses its hash-table allocations between blocks. This is
        // especially important when points_per_block is small and the dynamic
        // loop gives a worker many blocks to construct.
        std::unordered_map<uint32_t, block_candidate_score_t> candidates;
        candidates.reserve(std::min(max_candidate_reserve, data_file.num_points));
        std::unordered_set<uint32_t> block_clusters;
        if (cluster_topk != 0)
            block_clusters.reserve(max_block_cluster_reserve);

#pragma omp for schedule(dynamic, 1)
        for (size_t block_number = 0; block_number < block_count; ++block_number)
        {
            candidates.clear();
            block_clusters.clear();
            const uint32_t block = static_cast<uint32_t>(block_number);
            const size_t target = std::min(points_per_block, data_file.num_points - block_number * points_per_block);
            uint32_t block_size = 0;

            auto belongs_to_clusters = [&](uint32_t point) {
                if (cluster_topk == 0 || block_clusters.empty())
                    return true;
                for (uint32_t cluster : cluster_mapping->clusters(point, cluster_topk))
                    if (block_clusters.find(cluster) != block_clusters.end())
                        return true;
                return false;
            };

            auto publish_claimed = [&](uint32_t point) {
                ++block_size;
                if (cluster_topk != 0)
                    for (uint32_t cluster : cluster_mapping->clusters(point, cluster_topk))
                        block_clusters.insert(cluster);
                for (uint32_t neighbor : graph.get_neighbours(point))
                {
                    if (neighbor >= data_file.num_points)
                        continue;
                    if (!mapping.is_assigned(neighbor) && belongs_to_clusters(neighbor))
                    {
                        auto &candidate = candidates[neighbor];
                        ++candidate.forward_edges;
                        if (weights.distance != 0)
                            candidate.distance_sum += point_distance(data, data_file.dim, point, neighbor);
                        if (weights.angle != 0)
                            candidate.angular_similarity_sum +=
                                point_angular_similarity(data, data_file.dim, point, neighbor);
                        if (weights.distance != 0 || weights.angle != 0)
                            ++candidate.geometric_samples;
                    }
                }
                candidate_size_sum.fetch_add(candidates.size(), std::memory_order_relaxed);
                candidate_size_samples.fetch_add(1, std::memory_order_relaxed);
            };

            if (block_number < initial_builder_count)
            {
                const size_t seed = block_number * seed_stride + std::min(block_number, extra_seed_spacing);
                // This seed was claimed before the parallel region; publish it into
                // the corresponding builder's private candidate state now.
                publish_claimed(static_cast<uint32_t>(seed));
            }

            auto claim_fallback = [&]() -> bool {
                for (;;)
                {
                    const size_t seed = seed_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (seed >= data_file.num_points)
                        return false;
                    if (mapping.try_claim(static_cast<uint32_t>(seed), block, block_size))
                    {
                        fallback_seeds.fetch_add(1, std::memory_order_relaxed);
                        publish_claimed(static_cast<uint32_t>(seed));
                        return true;
                    }
                }
            };

            while (block_size < target)
            {
                uint32_t best = blocks_mapping_t::EMPTY;
                double best_score = std::numeric_limits<double>::max();
                for (auto it = candidates.begin(); it != candidates.end();)
                {
                    const uint32_t point = it->first;
                    if (mapping.is_assigned(point) || !belongs_to_clusters(point))
                    {
                        it = candidates.erase(it);
                        continue;
                    }
                    uint32_t reverse_score = 0;
                    for (uint32_t neighbor : graph.get_neighbours(point))
                        reverse_score += neighbor < data_file.num_points && mapping.idx_block(neighbor) == block;
                    const auto &candidate = it->second;
                    const double samples = std::max<uint32_t>(1, candidate.geometric_samples);
                    // Lower is better: graph overlap and angular similarity are benefits,
                    // while physical vector distance is a cost.
                    const double score = -weights.nns * (static_cast<double>(candidate.forward_edges) + reverse_score) +
                                         weights.distance * candidate.distance_sum / samples -
                                         weights.angle * candidate.angular_similarity_sum / samples;
                    if (best == blocks_mapping_t::EMPTY || score < best_score || (score == best_score && point < best))
                    {
                        best = point;
                        best_score = score;
                    }
                    ++it;
                }

                if (best != blocks_mapping_t::EMPTY)
                {
                    candidates.erase(best);
                    if (mapping.try_claim(best, block, block_size))
                    {
                        publish_claimed(best);
                        continue;
                    }
                    contention_losses.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (!claim_fallback())
                {
                    builder_failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }

    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: parallel block construction") << std::endl;
    if (builder_failed.load(std::memory_order_relaxed))
        throw std::logic_error("BlocksAssign: seed cursor exhausted before all block slots were filled");
    const uint64_t samples = candidate_size_samples.load(std::memory_order_relaxed);
    diskann::cout << "BlocksAssign: blocks=" << block_count
                  << ", final_occupancy=" << (data_file.num_points - (block_count - 1) * points_per_block)
                  << ", contention_losses=" << contention_losses.load(std::memory_order_relaxed)
                  << ", fallback_seeds=" << fallback_seeds.load(std::memory_order_relaxed)
                  << ", avg_candidate_set="
                  << (samples == 0 ? 0.0 : static_cast<double>(candidate_size_sum.load(std::memory_order_relaxed)) / samples)
                  << std::endl;

    Timer validation_timer;
    mapping.validate();
    diskann::cout << validation_timer.elapsed_seconds_for_step("BlocksAssign: final validation") << std::endl;
    return mapping;
}

template <typename T>
blocks_mapping_t nns_max_assign_algo(const disk_builder_extra_opts_t &opts, const mmaped_graph_t &graph,
                                     size_t points_per_block, const fbin_file_t &data_file, bool vector_weights,
                                     faiss::gpu::StandardGpuResources * = nullptr)
{
    mmaped_fbin_file_t mapped_data(data_file);
    const block_score_weights_t weights = vector_weights
        ? block_score_weights_t{opts.block_assigning_vector_nns_weight, opts.block_assigning_vector_dist_weight,
                                opts.block_assigning_vector_angle_weight}
        : block_score_weights_t{opts.block_assigning_graph_nns_weight, opts.block_assigning_graph_dist_weight,
                                opts.block_assigning_graph_angle_weight};
    return parallel_nns_assign_algo(graph, points_per_block, data_file, mapped_data.buf_as<T>(), weights);
}

template <typename T>
blocks_mapping_t nns_max_w_clust_assign_algo(const disk_builder_extra_opts_t &opts, float *center_vecs,
                                             size_t centers_num, const mmaped_graph_t &graph,
                                             size_t points_per_block, const fbin_file_t &data_file,
                                             bool vector_weights,
                                             faiss::gpu::StandardGpuResources *gpu_res = nullptr)
{
    const size_t topk = opts.block_assigning_clust_topk;
    if (topk == 0 || topk > 128 || topk > centers_num)
        throw std::invalid_argument("assign_points_to_blocks: nns_max_clust topk must be in [1, min(128, centers_num)]");

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    Timer timer;
    auto assignments = assign_centers_batched<T>(center_vecs, centers_num, data_file.dim, topk,
                                                  mmaped_data_file.buf_as<T>(), data_file.num_points, opts, gpu_res);
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: batched cluster assignment")
                  << ", temporary_file_bytes=" << assignments.temporary_bytes() << std::endl;
    const block_score_weights_t weights = vector_weights
        ? block_score_weights_t{opts.block_assigning_vector_nns_weight, opts.block_assigning_vector_dist_weight,
                                opts.block_assigning_vector_angle_weight}
        : block_score_weights_t{opts.block_assigning_graph_nns_weight, opts.block_assigning_graph_dist_weight,
                                opts.block_assigning_graph_angle_weight};
    return parallel_nns_assign_algo(graph, points_per_block, data_file, mmaped_data_file.buf_as<T>(), weights,
                                    &assignments, static_cast<uint32_t>(topk));
}

template <typename T>
blocks_mapping_t assign_points_to_blocks (const fbin_file_t& data_file,
                                          const std::string &starter_centers_vecs_path,
                                          const std::string& mem_index_file,
                                          const diskann::Metric compareMetric,
                                          size_t points_per_block,
                                          const disk_builder_extra_opts_t& opts,
                                          bool use_gpu, bool use_vector_layout_weights)
{
    if (points_per_block == 0)
        throw std::invalid_argument("assign_points_to_blocks: points_per_block must be non-zero");
    if (data_file.num_points == 0)
        throw std::invalid_argument("assign_points_to_blocks: empty input is not supported");
    if (data_file.num_points > static_cast<size_t>(blocks_mapping_t::EMPTY))
        throw std::overflow_error("assign_points_to_blocks: point ids do not fit in uint32_t");

    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
    if (use_gpu and gpu_avail()){
        gpu_res = get_faiss_gpu_res();
    }else{
        if (use_gpu and not gpu_avail()){
            diskann::cout << "Gpu is not available, so assign_points_to_blocks may take some time."<<std::endl;
        }
    }
    size_t centers_num = 0, center_dim = 0;
    float* center_vecs = nullptr;
    std::unique_ptr<float[]> center_vecs_guard;

    if (opts.block_assigning_algo == "clust" or opts.block_assigning_algo == "nns_max_clust"){
        if (not file_exists(starter_centers_vecs_path)) {
            throw diskann::ANNException("assign_points_to_blocks: starters vecs file does not exist: " + starter_centers_vecs_path,
                                        -1, __FUNCSIG__, __FILE__, __LINE__);
        }
        diskann::load_bin<float>(starter_centers_vecs_path, center_vecs, centers_num, center_dim);
        center_vecs_guard.reset(center_vecs);
        if (center_dim != data_file.dim) {
            throw diskann::ANNException("assign_points_to_blocks: centers dim != vecs dim!",
                                        -1, __FUNCSIG__, __FILE__, __LINE__);
        }
    }

    if (opts.block_assigning_algo == "clust") {
        // The cluster-only algorithm deliberately never opens the graph.
        return clust_assign_algo<T>(opts, center_vecs, centers_num, points_per_block,
                                    data_file, gpu_res.get());

    }else if (opts.block_assigning_algo == "nns_simple" || opts.block_assigning_algo == "nns_max" ||
              opts.block_assigning_algo == "nns_max_clust"){
        Timer graph_timer;
        mmaped_graph_t graph(mem_index_file, data_file.num_points);
        if (graph.num_nodes() != data_file.num_points)
            throw std::runtime_error("assign_points_to_blocks: graph node count does not match data point count");
        diskann::cout << graph_timer.elapsed_seconds_for_step("BlocksAssign: graph mmap/index setup") << std::endl;
        if (opts.block_assigning_algo == "nns_simple")
            return nns_simple_assign_algo(opts, graph, points_per_block, data_file, gpu_res.get());
        if (opts.block_assigning_algo == "nns_max")
            return nns_max_assign_algo<T>(opts, graph, points_per_block, data_file,
                                          use_vector_layout_weights, gpu_res.get());
        return nns_max_w_clust_assign_algo<T>(opts, center_vecs, centers_num, graph, points_per_block,
                                              data_file, use_vector_layout_weights, gpu_res.get());
    }
    else{
        throw diskann::ANNException("assign_points_to_blocks: Unknown assign algo: " + opts.block_assigning_algo,
                                    -1, __FUNCSIG__, __FILE__, __LINE__);

    }
}

// Explicit instantiations
template blocks_mapping_t assign_points_to_blocks<float>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool, bool);
template blocks_mapping_t assign_points_to_blocks<int8_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool, bool);
template blocks_mapping_t assign_points_to_blocks<uint8_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool, bool);
template blocks_mapping_t assign_points_to_blocks<diskann::float16_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool, bool);

}
