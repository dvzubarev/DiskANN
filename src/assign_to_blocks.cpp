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
};

struct ranked_block_candidate_t
{
    uint32_t point = blocks_mapping_t::EMPTY;
    uint64_t graph_score = 0;
    float l2_distance = 0;
};

// Worker-local geometric state. It owns the reusable centroid, conversion
// scratch, and graph shortlist so the assignment loop only handles ownership.
template <typename T>
class block_l2_reranker
{
  public:
    block_l2_reranker(const T *data, size_t dim, uint32_t shortlist_size, size_t candidate_reserve)
        : _data(data), _dim(dim), _shortlist_size(shortlist_size),
          _centroid(enabled() ? dim : 0),
          _candidate_scratch(enabled() && !std::is_same_v<T, float> ? dim : 0)
    {
        if (enabled())
            _ranked_candidates.reserve(candidate_reserve);
    }

    bool enabled() const
    {
        // A one-element shortlist cannot change graph-only selection.
        return _shortlist_size > 1;
    }

    void add_block_point(uint32_t point, uint32_t block_size)
    {
        if (!enabled())
            return;
        const T *vector = _data + static_cast<size_t>(point) * _dim;
        if (block_size == 1)
        {
            for (size_t d = 0; d < _dim; ++d)
                _centroid[d] = static_cast<float>(vector[d]);
            return;
        }
        const float reciprocal_size = 1.0f / static_cast<float>(block_size);
        for (size_t d = 0; d < _dim; ++d)
            _centroid[d] += (static_cast<float>(vector[d]) - _centroid[d]) * reciprocal_size;
    }

    void begin_selection()
    {
        _ranked_candidates.clear();
    }

    void add_candidate(uint32_t point, uint64_t graph_score)
    {
        _ranked_candidates.push_back({point, graph_score, 0});
    }

    bool has_candidates() const
    {
        return !_ranked_candidates.empty();
    }

    std::span<const ranked_block_candidate_t> rerank()
    {
        const size_t finalist_count =
            std::min(static_cast<size_t>(_shortlist_size), _ranked_candidates.size());
        auto graph_better = [](const ranked_block_candidate_t &a, const ranked_block_candidate_t &b) {
            return a.graph_score > b.graph_score ||
                   (a.graph_score == b.graph_score && a.point < b.point);
        };
        std::partial_sort(_ranked_candidates.begin(),
                          _ranked_candidates.begin() + finalist_count,
                          _ranked_candidates.end(), graph_better);

        for (size_t i = 0; i < finalist_count; ++i)
        {
            const T *candidate = _data + static_cast<size_t>(_ranked_candidates[i].point) * _dim;
            const float *float_candidate = nullptr;
            if constexpr (std::is_same_v<T, float>)
            {
                float_candidate = candidate;
            }
            else
            {
                for (size_t d = 0; d < _dim; ++d)
                    _candidate_scratch[d] = static_cast<float>(candidate[d]);
                float_candidate = _candidate_scratch.data();
            }
            _ranked_candidates[i].l2_distance =
                l2_float_dispatch(float_candidate, _centroid.data(), static_cast<uint32_t>(_dim));
        }

        auto geometric_better = [](const ranked_block_candidate_t &a, const ranked_block_candidate_t &b) {
            if (a.l2_distance != b.l2_distance)
                return a.l2_distance < b.l2_distance;
            if (a.graph_score != b.graph_score)
                return a.graph_score > b.graph_score;
            return a.point < b.point;
        };
        std::sort(_ranked_candidates.begin(),
                  _ranked_candidates.begin() + finalist_count,
                  geometric_better);
        return {_ranked_candidates.data(), finalist_count};
    }

  private:
    const T *_data;
    size_t _dim;
    uint32_t _shortlist_size;
    std::vector<float> _centroid;
    std::vector<float> _candidate_scratch;
    std::vector<ranked_block_candidate_t> _ranked_candidates;
};

template <typename T, typename GraphView>
blocks_mapping_t parallel_nns_assign_algo(const GraphView &graph, size_t points_per_block,
                                          const fbin_file_t &data_file, const T *data, uint32_t l2_rerank_k,
                                          const cluster_assignment_view *cluster_mapping = nullptr,
                                          uint32_t cluster_topk = 0)
{
    blocks_mapping_t mapping(data_file.num_points, points_per_block);
    if (data_file.num_points == 0)
        return mapping;

    std::atomic<size_t> seed_cursor{0};
    std::atomic<uint64_t> contention_losses{0};
    std::atomic<uint64_t> fallback_seeds{0};
    std::atomic<uint64_t> candidate_size_sum{0};
    std::atomic<uint64_t> candidate_size_samples{0};
    std::atomic<uint64_t> candidates_scored{0};
    std::atomic<uint64_t> stale_candidates_discarded{0};
    std::atomic<uint64_t> final_point_expansions_skipped{0};
    std::atomic<uint64_t> l2_distance_evaluations{0};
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
    const size_t candidate_reserve = std::min(max_candidate_reserve, data_file.num_points);
    const size_t max_block_cluster_reserve =
        cluster_topk == 0 ? 0 : checked_product(points_per_block, cluster_topk, "block cluster reserve");

    Timer timer;
    // Parallel ordering is intentionally nondeterministic: ownership races
    // decide which block wins a candidate. OMP_NUM_THREADS/the process OpenMP
    // setting controls worker count; one-thread execution remains supported.
#pragma omp parallel
    {
        // Each worker reuses all local allocations between blocks.
        std::unordered_map<uint32_t, block_candidate_score_t> candidates;
        candidates.reserve(candidate_reserve);
        std::unordered_set<uint32_t> block_clusters;
        if (cluster_topk != 0)
            block_clusters.reserve(max_block_cluster_reserve);
        block_l2_reranker<T> reranker(data, data_file.dim, l2_rerank_k, candidate_reserve);

        // Statistics stay worker-local in the hot path and are aggregated once.
        uint64_t local_contention_losses = 0;
        uint64_t local_fallback_seeds = 0;
        uint64_t local_candidate_size_sum = 0;
        uint64_t local_candidate_size_samples = 0;
        uint64_t local_candidates_scored = 0;
        uint64_t local_stale_candidates_discarded = 0;
        uint64_t local_final_point_expansions_skipped = 0;
        uint64_t local_l2_distance_evaluations = 0;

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
                // No later selection can consume centroid, cluster, or candidate
                // updates made by the final member of a block.
                if (block_size == target)
                {
                    ++local_final_point_expansions_skipped;
                    return;
                }
                reranker.add_block_point(point, block_size);
                if (cluster_topk != 0)
                    for (uint32_t cluster : cluster_mapping->clusters(point, cluster_topk))
                        block_clusters.insert(cluster);
                for (uint32_t neighbor : graph.get_neighbours(point))
                {
                    if (neighbor >= data_file.num_points)
                        continue;
                    if (!mapping.is_assigned(neighbor) && belongs_to_clusters(neighbor))
                        ++candidates[neighbor].forward_edges;
                }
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
                        ++local_fallback_seeds;
                        publish_claimed(static_cast<uint32_t>(seed));
                        return true;
                    }
                }
            };

            while (block_size < target)
            {
                uint32_t best = blocks_mapping_t::EMPTY;
                uint64_t best_graph_score = 0;
                size_t eligible_candidates = 0;
                reranker.begin_selection();

                for (auto it = candidates.begin(); it != candidates.end();)
                {
                    const uint32_t point = it->first;
                    if (mapping.is_assigned(point))
                    {
                        ++local_stale_candidates_discarded;
                        it = candidates.erase(it);
                        continue;
                    }
                    if (!belongs_to_clusters(point))
                    {
                        it = candidates.erase(it);
                        continue;
                    }

                    uint32_t reverse_score = 0;
                    for (uint32_t neighbor : graph.get_neighbours(point))
                        reverse_score += neighbor < data_file.num_points && mapping.idx_block(neighbor) == block;
                    const uint64_t graph_score = static_cast<uint64_t>(it->second.forward_edges) + reverse_score;
                    ++eligible_candidates;
                    ++local_candidates_scored;

                    if (reranker.enabled())
                    {
                        reranker.add_candidate(point, graph_score);
                    }
                    else if (best == blocks_mapping_t::EMPTY || graph_score > best_graph_score ||
                             (graph_score == best_graph_score && point < best))
                    {
                        best = point;
                        best_graph_score = graph_score;
                    }
                    ++it;
                }

                ++local_candidate_size_samples;
                local_candidate_size_sum += eligible_candidates;

                if (reranker.has_candidates())
                {
                    const auto finalists = reranker.rerank();
                    local_l2_distance_evaluations += finalists.size();

                    bool claimed = false;
                    for (const ranked_block_candidate_t &finalist : finalists)
                    {
                        const uint32_t point = finalist.point;
                        candidates.erase(point);
                        if (mapping.try_claim(point, block, block_size))
                        {
                            publish_claimed(point);
                            claimed = true;
                            break;
                        }
                        ++local_contention_losses;
                    }
                    if (claimed)
                        continue;
                    // Every finalist became stale. Rescan the remaining set before
                    // falling back so lower-ranked graph candidates get a chance.
                    continue;
                }

                if (best != blocks_mapping_t::EMPTY)
                {
                    candidates.erase(best);
                    if (mapping.try_claim(best, block, block_size))
                    {
                        publish_claimed(best);
                        continue;
                    }
                    ++local_contention_losses;
                    continue;
                }
                if (!claim_fallback())
                {
                    builder_failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }

        contention_losses.fetch_add(local_contention_losses, std::memory_order_relaxed);
        fallback_seeds.fetch_add(local_fallback_seeds, std::memory_order_relaxed);
        candidate_size_sum.fetch_add(local_candidate_size_sum, std::memory_order_relaxed);
        candidate_size_samples.fetch_add(local_candidate_size_samples, std::memory_order_relaxed);
        candidates_scored.fetch_add(local_candidates_scored, std::memory_order_relaxed);
        stale_candidates_discarded.fetch_add(local_stale_candidates_discarded, std::memory_order_relaxed);
        final_point_expansions_skipped.fetch_add(local_final_point_expansions_skipped, std::memory_order_relaxed);
        l2_distance_evaluations.fetch_add(local_l2_distance_evaluations, std::memory_order_relaxed);
    }

    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: parallel block construction") << std::endl;
    if (builder_failed.load(std::memory_order_relaxed))
        throw std::logic_error("BlocksAssign: seed cursor exhausted before all block slots were filled");
    const uint64_t samples = candidate_size_samples.load(std::memory_order_relaxed);
    diskann::cout << "BlocksAssign: blocks=" << block_count
                  << ", final_occupancy=" << (data_file.num_points - (block_count - 1) * points_per_block)
                  << ", contention_losses=" << contention_losses.load(std::memory_order_relaxed)
                  << ", fallback_seeds=" << fallback_seeds.load(std::memory_order_relaxed)
                  << ", candidates_scored=" << candidates_scored.load(std::memory_order_relaxed)
                  << ", stale_candidates_discarded=" << stale_candidates_discarded.load(std::memory_order_relaxed)
                  << ", final_point_expansions_skipped="
                  << final_point_expansions_skipped.load(std::memory_order_relaxed)
                  << ", l2_distance_evaluations=" << l2_distance_evaluations.load(std::memory_order_relaxed)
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
                                     size_t points_per_block, const fbin_file_t &data_file,
                                     bool vector_layout_options,
                                     faiss::gpu::StandardGpuResources * = nullptr)
{
    mmaped_fbin_file_t mapped_data(data_file);
    mapped_data.advise_random_access();
    const uint32_t l2_rerank_k = vector_layout_options
        ? opts.block_assigning_vector_l2_rerank_k
        : opts.block_assigning_graph_l2_rerank_k;
    return parallel_nns_assign_algo(graph, points_per_block, data_file, mapped_data.buf_as<T>(), l2_rerank_k);
}

template <typename T>
blocks_mapping_t nns_max_w_clust_assign_algo(const disk_builder_extra_opts_t &opts, float *center_vecs,
                                             size_t centers_num, const mmaped_graph_t &graph,
                                             size_t points_per_block, const fbin_file_t &data_file,
                                             bool vector_layout_options,
                                             faiss::gpu::StandardGpuResources *gpu_res = nullptr)
{
    const size_t topk = opts.block_assigning_clust_topk;
    if (topk == 0 || topk > 128 || topk > centers_num)
        throw std::invalid_argument("assign_points_to_blocks: nns_max_clust topk must be in [1, min(128, centers_num)]");

    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    mmaped_data_file.advise_random_access();
    Timer timer;
    auto assignments = assign_centers_batched<T>(center_vecs, centers_num, data_file.dim, topk,
                                                  mmaped_data_file.buf_as<T>(), data_file.num_points, opts, gpu_res);
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: batched cluster assignment")
                  << ", temporary_file_bytes=" << assignments.temporary_bytes() << std::endl;
    const uint32_t l2_rerank_k = vector_layout_options
        ? opts.block_assigning_vector_l2_rerank_k
        : opts.block_assigning_graph_l2_rerank_k;
    return parallel_nns_assign_algo(graph, points_per_block, data_file, mmaped_data_file.buf_as<T>(), l2_rerank_k,
                                    &assignments, static_cast<uint32_t>(topk));
}

template <typename T>
blocks_mapping_t assign_points_to_blocks (const fbin_file_t& data_file,
                                          const std::string &starter_centers_vecs_path,
                                          const std::string& mem_index_file,
                                          const diskann::Metric compareMetric,
                                          size_t points_per_block,
                                          const disk_builder_extra_opts_t& opts,
                                          bool use_gpu, bool use_vector_layout_options)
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
                                          use_vector_layout_options, gpu_res.get());
        return nns_max_w_clust_assign_algo<T>(opts, center_vecs, centers_num, graph, points_per_block,
                                              data_file, use_vector_layout_options, gpu_res.get());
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
