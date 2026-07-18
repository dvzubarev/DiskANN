#include "assign_to_blocks.h"

#include "utils.h"
#include "timer.h"
#include "faiss_gpu_utils.h"
#include "in_mem_graph_store.h"


#include <faiss/utils/distances.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuDistance.h>

#include <unordered_map>
#include <unordered_set>

namespace diskann{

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
        sorted_cooccs.resize(topk_);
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

    std::cout<<"avg coocs size="<< (float)helper.coocs_total_sz_ / vecs_num<<std::endl;
    std::cout<<"avg coocs value="<< (float)helper.coocs_val_total_ / helper.coocs_total_sz_<<std::endl;

    return blocks_mapping;
}

blocks_mapping_t nns_simple_assign_algo(const disk_builder_extra_opts_t& opts,
                                        const InMemGraphStore& graph,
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

struct block_member_cand_t{
    uint32_t idx;
    uint32_t nns_inclusion_rating = 0; // how many neighbors of this point are already members of the current block
    uint32_t point_inclusion_rating = 0; //how many members of the current block have this point as a neighbor
};

struct nns_max_helper_t{
    static constexpr uint32_t NONP = std::numeric_limits<uint32_t>::max();
    static constexpr uint32_t MAX_TOPK = 128;

    nns_max_helper_t(const InMemGraphStore& graph,
                     size_t points_per_block,
                     blocks_mapping_t& blocks_mapping,
                     const std::vector<int64_t>& clust_mapping,
                     uint32_t clust_topk = 0)
    :graph_(graph), blocks_mapping_(blocks_mapping),
    clust_mapping_(clust_mapping), clust_topk_(clust_topk)
    {
        candidates_.reserve(points_per_block * 64);
        reset();
    }

    bool point_belongs_to_block_clusters(uint32_t idx){
        if (clust_topk_ == 0)
            return true;

        if(clust_topk_ == 1){
            return cur_block_clusters_[0] == clust_mapping_[idx];
        }else if( clust_topk_ == 2 and cur_block_clusters_sz_ == 2 ){
            const int t = idx * clust_topk_;
            return (
                    cur_block_clusters_[0] == clust_mapping_[t] ||
                    cur_block_clusters_[0] == clust_mapping_[t+1] ||
                    cur_block_clusters_[1] == clust_mapping_[t] ||
                    cur_block_clusters_[1] == clust_mapping_[t+1]
                    );
        }else{
            for (int i = 0; i < cur_block_clusters_sz_; ++i) {
               for (int j =0; j < clust_topk_; ++j) {
                   if (cur_block_clusters_[i] == clust_mapping_[idx * clust_topk_ +j]) {
                       return true;
                   }

               } 
            }
        }
        return false;
    }

    void add_new_point(uint32_t idx){
        blocks_mapping_.assign(idx, cur_block_idx_, cur_block_sz_);
        ++cur_block_sz_;

        if (clust_topk_) {
            if (cur_block_clusters_sz_ == 0){
                //init clusters for the current block
                for ( int i=0; i<clust_topk_; ++i) {
                    cur_block_clusters_[i] = clust_mapping_[idx * clust_topk_ + i];
                    ++cur_block_clusters_sz_;
                }
            }else{
                for ( int i=0; i<clust_topk_ and cur_block_clusters_sz_ < MAX_TOPK-1; ++i) {
                    auto clust = clust_mapping_[idx * clust_topk_ + i];
                    auto end = std::begin(cur_block_clusters_) + cur_block_clusters_sz_;
                    auto pos = std::find(std::begin(cur_block_clusters_),  end, clust);
                    if (pos != end) {
                        cur_block_clusters_[cur_block_clusters_sz_++] = clust;
                    }
                }

            }
        }

        const auto& new_nns = graph_.get_neighbours(idx);
        for (auto new_nn : new_nns){
            if (blocks_mapping_.is_assigned(new_nn) or not point_belongs_to_block_clusters(new_nn)) {
                continue;
            }
            auto& freq = cur_block_nns_freq_[new_nn];
            freq += 1;
            if (freq == 1)
                //push new candidate
                candidates_.push_back({.idx = new_nn});
        }


        //update current candidate ratings
        for (auto& cand : candidates_){
            cand.point_inclusion_rating = cur_block_nns_freq_[cand.idx];

            const auto& cand_nns = graph_.get_neighbours(cand.idx);
            uint32_t nns_inclusion_rating = 0;
            for (auto cand_nn : cand_nns){
                if (blocks_mapping_.idx_block(cand_nn) == cur_block_idx_) {
                    nns_inclusion_rating += 1;
                }
            }
            cand.nns_inclusion_rating = nns_inclusion_rating;
        }

    }

    uint32_t select_next_point(){
        if (candidates_.empty()) {
            reset();
            return NONP;
        }

        auto pos = std::max_element(std::begin(candidates_), std::end(candidates_),
                                    [](const block_member_cand_t& bc1, const block_member_cand_t& bc2){
                                        return bc1.nns_inclusion_rating + bc1.point_inclusion_rating < bc2.nns_inclusion_rating + bc2.point_inclusion_rating;
                                    });
        uint32_t selected_cand = pos->idx;
        candidates_.erase(pos);
        return selected_cand;
    }

    void reset(){
        candidates_.clear();
        cur_block_nns_freq_.clear();
        std::fill(std::begin(cur_block_clusters_), std::end(cur_block_clusters_), NONP);
        cur_block_clusters_sz_ = 0;
    }

    void open_new_block(){
        cur_block_idx_ += 1;
        cur_block_sz_ = 0;
        reset();
    }

    uint32_t block_size(){
        return cur_block_sz_;
    }

    uint32_t cur_block_idx_ = 0;
    uint32_t cur_block_sz_ = 0;

    const InMemGraphStore& graph_;
    blocks_mapping_t& blocks_mapping_;
    std::vector<block_member_cand_t> candidates_;
    //mapping from idx to frequency of being a neighbor in the current block
    std::unordered_map<uint32_t, uint32_t> cur_block_nns_freq_;

    std::array<uint32_t, MAX_TOPK> cur_block_clusters_;
    size_t cur_block_clusters_sz_ = 0;
    const std::vector<int64_t>& clust_mapping_;
    uint32_t clust_topk_;

};

blocks_mapping_t nns_max_assign_algo(const disk_builder_extra_opts_t& opts,
                                     const InMemGraphStore& graph,
                                     size_t points_per_block,
                                     const fbin_file_t& data_file,
                                     faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    blocks_mapping_t blocks_mapping{data_file.num_points, points_per_block};

    Timer timer;
    std::vector<int64_t> dummy_clust;
    nns_max_helper_t helper(graph, points_per_block, blocks_mapping, dummy_clust);

    for (uint32_t i=0; i < data_file.num_points; ++i) {
        if (blocks_mapping.is_assigned(i)) {
            continue;
        }

        helper.add_new_point(i);

        while(helper.block_size() < points_per_block){

            uint32_t next_idx = helper.select_next_point();

            if (next_idx == clust_assign_helper_t::NONP) {
                break;
            }
            helper.add_new_point(next_idx);
        }

        if (helper.block_size() >= points_per_block) {
            helper.open_new_block();
        }
    }

    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: main loop") << std::endl;
    return blocks_mapping;
}

template <typename T>
blocks_mapping_t nns_max_w_clust_assign_algo(const disk_builder_extra_opts_t& opts,
                                             float* center_vecs, size_t centers_num,
                                             const InMemGraphStore& graph,
                                             size_t points_per_block,
                                             const fbin_file_t& data_file,
                                             faiss::gpu::StandardGpuResources* gpu_res = nullptr)
{
    diskann::mmaped_fbin_file_t mmaped_data_file{data_file};
    T* base_vecs = mmaped_data_file.buf_as<T>();
    size_t vecs_num = data_file.num_points;
    size_t topk = opts.block_assigning_clust_topk;
    if (topk > nns_max_helper_t::MAX_TOPK) {
        throw diskann::ANNException("Unsupported topk : " + std::to_string(topk), -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    Timer timer;
    diskann::cout<<"assign_most_similar_centers_to_vecs: centers_num="<<centers_num<<", vecs_num="<<vecs_num<<", topk="<<topk<<std::endl;
    auto [dist, sim_centers_idxs] = assign_most_similar_centers_to_vecs<T>(center_vecs, centers_num, data_file.dim,
                                                                            topk, base_vecs, vecs_num, gpu_res);
    dist.resize(0);
    dist.shrink_to_fit();
    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: assign centers to points") << std::endl;
    timer.reset();

    blocks_mapping_t blocks_mapping{data_file.num_points, points_per_block};

    nns_max_helper_t helper(graph, points_per_block, blocks_mapping, sim_centers_idxs, topk);

    for (uint32_t i=0; i < data_file.num_points; ++i) {
        if (blocks_mapping.is_assigned(i)) {
            continue;
        }

        helper.add_new_point(i);

        while(helper.block_size() < points_per_block){

            uint32_t next_idx = helper.select_next_point();

            if (next_idx == clust_assign_helper_t::NONP) {
                break;
            }
            helper.add_new_point(next_idx);
        }

        if (helper.block_size() >= points_per_block) {
            helper.open_new_block();
        }
    }

    diskann::cout << timer.elapsed_seconds_for_step("BlocksAssign: main loop") << std::endl;

    return blocks_mapping;
}

template <typename T>
blocks_mapping_t assign_points_to_blocks (const fbin_file_t& data_file,
                                          const std::string &starter_centers_vecs_path,
                                          const std::string& mem_index_file,
                                          const diskann::Metric compareMetric,
                                          size_t points_per_block,
                                          const disk_builder_extra_opts_t& opts,
                                          bool use_gpu)
{

    InMemGraphStore graph(data_file.num_points, 0);
    auto [temp_num, medoid_u32, vamana_frozen_num] = graph.load(mem_index_file, data_file.num_points);
    assert (temp_num == data_file.num_points);

    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_res;
    if (use_gpu and gpu_avail()){
        gpu_res = get_faiss_gpu_res();
    }else{
        if (use_gpu and not gpu_avail()){
            diskann::cout << "Gpu is not available, so assign_points_to_blocks may take some time."<<std::endl;
        }
    }
    size_t centers_num, center_dim;
    float* center_vecs;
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
        return clust_assign_algo<T>(opts, center_vecs, centers_num, points_per_block,
                                    data_file, gpu_res.get());

    }else if (opts.block_assigning_algo == "nns_simple"){
        return nns_simple_assign_algo(opts, graph, points_per_block, data_file, gpu_res.get());
    }else if (opts.block_assigning_algo == "nns_max"){
        return nns_max_assign_algo(opts, graph, points_per_block, data_file, gpu_res.get());
    }else if (opts.block_assigning_algo == "nns_max_clust"){
        return nns_max_w_clust_assign_algo<T>(opts, center_vecs, centers_num, graph, points_per_block, data_file);
    }
    else{
        throw diskann::ANNException("assign_points_to_blocks: Unknown assign algo: " + opts.block_assigning_algo,
                                    -1, __FUNCSIG__, __FILE__, __LINE__);

    }
}

// Explicit instantiations
template blocks_mapping_t assign_points_to_blocks<float>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool);
template blocks_mapping_t assign_points_to_blocks<int8_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool);
template blocks_mapping_t assign_points_to_blocks<uint8_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool);
template blocks_mapping_t assign_points_to_blocks<diskann::float16_t>(const fbin_file_t&, const std::string&, const std::string&, const diskann::Metric, size_t, const disk_builder_extra_opts_t&, bool);

}
