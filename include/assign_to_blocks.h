#pragma once

#include <string>
#include <cstdint>

#include "distance.h"
#include "diskann_extra_opts.h"
#include "fbin_file.h"

namespace diskann{

struct blocks_mapping_t{
    static constexpr uint32_t EMPTY = std::numeric_limits<uint32_t>::max();
    blocks_mapping_t(size_t vecs_num, size_t points_per_block)
    :points_per_block_(points_per_block){
        idx2block_.resize(vecs_num, EMPTY);
        auto sz = ROUND_UP(vecs_num, points_per_block);
        diskann::cout<<"block2idx_ sz="<<sz<<", vecs_num="<<vecs_num<<" points_per_block="<<points_per_block<<std::endl;
        block2idx_.resize(sz, EMPTY);
    }
    bool is_assigned(uint32_t idx)const{
        return idx2block_[idx] != EMPTY;
    }
    void assign(uint32_t idx, uint32_t block_idx, uint32_t cur_block_size){
        idx2block_[idx] = block_idx;
        block2idx_[block_idx * points_per_block_ + cur_block_size] = idx;
    }
    uint32_t idx_block(uint32_t idx)const{
        return idx2block_[idx];
    }
    std::span<const uint32_t> block_idxs(uint32_t block_idx)const{
        size_t offs = block_idx * points_per_block_;
        auto span_len = std::min(points_per_block_, idx2block_.size() - offs);
        return std::span(block2idx_.data() + offs, span_len);
    }


    std::vector<uint32_t> idx2block_;
    std::vector<uint32_t> block2idx_;
    size_t points_per_block_;
};

template <typename T>
blocks_mapping_t assign_points_to_blocks (const fbin_file_t& data_file,
                                          const std::string&starter_centers_vecs_path,
                                          const std::string& mem_index_file,
                                          const diskann::Metric compareMetric,
                                          size_t points_per_block,
                                          const disk_builder_extra_opts_t& opts,
                                          bool use_gpu=true);

}
