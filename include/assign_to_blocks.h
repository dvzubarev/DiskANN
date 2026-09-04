#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "abstract_graph_store.h"
#include "distance.h"
#include "diskann_extra_opts.h"
#include "fbin_file.h"

namespace diskann
{

// The persisted representation remains two arrays of uint32_t. During block
// construction atomic_ref is used over idx2block_ to arbitrate ownership.
struct blocks_mapping_t
{
    static constexpr uint32_t EMPTY = GRAPH_NEIGHBOR_SENTINEL;

    blocks_mapping_t(size_t vecs_num, size_t points_per_block) : points_per_block_(points_per_block)
    {
        if (points_per_block == 0)
            throw std::invalid_argument("blocks_mapping_t: points_per_block must be non-zero");
        // EMPTY is reserved, so every live point and block id must be smaller.
        if (vecs_num > static_cast<size_t>(EMPTY))
            throw std::overflow_error("blocks_mapping_t: point ids do not fit in uint32_t");

        const size_t num_blocks = vecs_num == 0 ? 0 : 1 + (vecs_num - 1) / points_per_block;
        if (num_blocks > static_cast<size_t>(EMPTY))
            throw std::overflow_error("blocks_mapping_t: block ids do not fit in uint32_t");
        if (num_blocks != 0 && points_per_block > std::numeric_limits<size_t>::max() / num_blocks)
            throw std::overflow_error("blocks_mapping_t: block mapping size overflow");
        const size_t slots = num_blocks * points_per_block;
        if (vecs_num > std::vector<uint32_t>().max_size() || slots > std::vector<uint32_t>().max_size())
            throw std::length_error("blocks_mapping_t: mapping is too large for this process");

        idx2block_.resize(vecs_num, EMPTY);
        block2idx_.resize(slots, EMPTY);
        diskann::cout << "block2idx_ sz=" << slots << ", vecs_num=" << vecs_num
                      << " points_per_block=" << points_per_block << std::endl;
    }

    bool is_assigned(uint32_t idx) const
    {
        return std::atomic_ref<const uint32_t>(idx2block_.at(idx)).load(std::memory_order_acquire) != EMPTY;
    }

    uint32_t idx_block(uint32_t idx) const
    {
        return std::atomic_ref<const uint32_t>(idx2block_.at(idx)).load(std::memory_order_acquire);
    }

    // Claims a point exactly once. A successful release CAS publishes its
    // ownership. The block has one writer, which then publishes the slot with
    // a release store; block_point() uses the matching acquire load.
    bool try_claim(uint32_t idx, uint32_t block_idx, uint32_t cur_block_size)
    {
        if (idx >= idx2block_.size() || block_idx >= num_blocks() || cur_block_size >= points_per_block_)
            throw std::out_of_range("blocks_mapping_t::try_claim: mapping index out of range");
        uint32_t expected = EMPTY;
        if (!std::atomic_ref<uint32_t>(idx2block_[idx]).compare_exchange_strong(
                expected, block_idx, std::memory_order_acq_rel, std::memory_order_acquire))
            return false;
        const size_t slot = static_cast<size_t>(block_idx) * points_per_block_ + cur_block_size;
        std::atomic_ref<uint32_t>(block2idx_[slot]).store(idx, std::memory_order_release);
        return true;
    }

    // Serial compatibility helper. Parallel builders should handle a failed
    // try_claim instead of calling this method.
    void assign(uint32_t idx, uint32_t block_idx, uint32_t cur_block_size)
    {
        if (!try_claim(idx, block_idx, cur_block_size))
            throw std::logic_error("blocks_mapping_t::assign: point is already assigned");
    }

    uint32_t block_point(uint32_t block_idx, uint32_t slot) const
    {
        if (block_idx >= num_blocks() || slot >= points_per_block_)
            throw std::out_of_range("blocks_mapping_t::block_point: mapping index out of range");
        const size_t offset = static_cast<size_t>(block_idx) * points_per_block_ + slot;
        return std::atomic_ref<const uint32_t>(block2idx_[offset]).load(std::memory_order_acquire);
    }

    // Use only after construction has completed. block_point() is the safe
    // accessor while builders are active.
    std::span<const uint32_t> block_idxs(uint32_t block_idx) const
    {
        if (block_idx >= num_blocks())
            throw std::out_of_range("blocks_mapping_t::block_idxs: block index out of range");
        const size_t offset = static_cast<size_t>(block_idx) * points_per_block_;
        const size_t span_len = std::min(points_per_block_, idx2block_.size() - offset);
        return std::span<const uint32_t>(block2idx_.data() + offset, span_len);
    }

    size_t num_blocks() const
    {
        return idx2block_.empty() ? 0 : 1 + (idx2block_.size() - 1) / points_per_block_;
    }

    // Throws with an actionable message if construction left a hole,
    // duplicate, or disagreement between the two mappings.
    void validate() const;

    std::vector<uint32_t> idx2block_;
    std::vector<uint32_t> block2idx_;
    size_t points_per_block_;
};

template <typename T>
blocks_mapping_t assign_points_to_blocks(const fbin_file_t &data_file, const std::string &starter_centers_vecs_path,
                                         const std::string &mem_index_file, const diskann::Metric compareMetric,
                                         size_t points_per_block, const disk_builder_extra_opts_t &opts,
                                         bool use_gpu = true, bool use_vector_layout_options = false,
                                         const std::string &center_assignments_file = "");

} // namespace diskann
