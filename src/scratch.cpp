// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>
#include <iterator>
#include <vector>
#include <boost/dynamic_bitset.hpp>

#include "scratch.h"
#include "pq_scratch.h"

namespace diskann
{

template <typename T>
cache_t<T>::cache_t(size_t dim, uint32_t degree)
    : max_sz_(0), cached_(0), dim_(dim), degree_(degree)
{}

template <typename T> void cache_t<T>::resize(size_t max_sz, bool cache_coordinates, size_t payload_bytes)
{
    clear();
    max_sz_ = max_sz;
    payload_bytes_ = payload_bytes;
    nhood_cache_buf_.resize(max_sz_ * degree_);
    coord_cache_buf_.resize(cache_coordinates && payload_bytes == 0 ? max_sz_ * dim_ : 0);
    payload_cache_buf_.resize(cache_coordinates && payload_bytes != 0 ? max_sz_ * payload_bytes : 0);
}

template <typename T>
void cache_t<T>::clear(){
    coord_cache_.clear();
    payload_cache_.clear();
    nhood_cache_.clear();
    cached_ = 0;
}
template <typename T>
bool cache_t<T>::insert(uint32_t idx, const T* coord, uint32_t coord_dim, const uint32_t* nns, uint32_t nns_num){
    if (cached_ >= max_sz_ || coord_dim > dim_ || nns_num > degree_ || coord_cache_buf_.empty())
        return false;
    auto fit = coord_cache_.find(idx);
    if (fit != std::end(coord_cache_)) {
        return false;
    }
    //dim_ is aligned_dim
    T* cb = coord_cache_buf_.data() + cached_ * dim_;
    std::memcpy(cb, coord, coord_dim * sizeof(T));
    uint32_t* nb = nhood_cache_buf_.data() + cached_ * degree_;
    std::memcpy(nb, nns, nns_num * sizeof(uint32_t));

    coord_cache_.insert(std::pair(idx, cb));
    nhood_cache_.insert(std::pair(idx, std::pair(nns_num, nb)));
    ++cached_;
    return true;
}
template <typename T>
bool cache_t<T>::insert_payload(uint32_t idx, const uint8_t *payload, size_t payload_bytes,
                                const uint32_t *nns, uint32_t nns_num)
{
    if (cached_ >= max_sz_ || payload_bytes != payload_bytes_ || nns_num > degree_ ||
        payload_cache_buf_.empty() || payload_cache_.find(idx) != payload_cache_.end())
        return false;
    uint8_t *pb = payload_cache_buf_.data() + cached_ * payload_bytes_;
    std::memcpy(pb, payload, payload_bytes_);
    uint32_t *nb = nhood_cache_buf_.data() + cached_ * degree_;
    std::memcpy(nb, nns, nns_num * sizeof(uint32_t));
    payload_cache_.insert(std::pair(idx, pb));
    nhood_cache_.insert(std::pair(idx, std::pair(nns_num, nb)));
    ++cached_;
    return true;
}

template <typename T>
bool cache_t<T>::insert_nhood(uint32_t idx, const uint32_t *nns, uint32_t nns_num)
{
    if (cached_ >= max_sz_ || nhood_cache_.find(idx) != nhood_cache_.end() || nns_num > degree_)
        return false;
    uint32_t *nb = nhood_cache_buf_.data() + cached_ * degree_;
    std::memcpy(nb, nns, nns_num * sizeof(uint32_t));
    nhood_cache_.insert(std::pair(idx, std::pair(nns_num, nb)));
    ++cached_;
    return true;
}
template <typename T>
std::span<const T> cache_t<T>::lookup_coord(uint32_t idx) const{
    auto fit = coord_cache_.find(idx);
    if (fit == coord_cache_.end()) {
        return std::span<const T>();
    }
    return std::span(fit->second, dim_);
}
template <typename T>
std::span<const uint32_t> cache_t<T>::lookup_nns(uint32_t idx) const{
    auto fit = nhood_cache_.find(idx);
    if (fit == nhood_cache_.end()) {
        return std::span<const uint32_t>();
    }
    return std::span(fit->second.second, fit->second.first);
}
//
// Functions to manage scratch space for in-memory index based search
//
template <typename T>
InMemQueryScratch<T>::InMemQueryScratch(uint32_t search_l, uint32_t indexing_l, uint32_t r, uint32_t maxc, size_t dim,
                                        size_t aligned_dim, size_t alignment_factor, bool init_pq_scratch)
    : _L(0), _R(r), _maxc(maxc)
{
    if (search_l == 0 || indexing_l == 0 || r == 0 || dim == 0)
    {
        std::stringstream ss;
        ss << "In InMemQueryScratch, one of search_l = " << search_l << ", indexing_l = " << indexing_l
           << ", dim = " << dim << " or r = " << r << " is zero." << std::endl;
        throw diskann::ANNException(ss.str(), -1);
    }

    alloc_aligned(((void **)&this->_aligned_query_T), aligned_dim * sizeof(T), alignment_factor * sizeof(T));
    memset(this->_aligned_query_T, 0, aligned_dim * sizeof(T));

    if (init_pq_scratch)
        this->_pq_scratch = new PQScratch<T>(defaults::MAX_GRAPH_DEGREE, aligned_dim);
    else
        this->_pq_scratch = nullptr;

    _occlude_factor.reserve(maxc);
    _inserted_into_pool_bs = new boost::dynamic_bitset<>();
    _id_scratch.reserve((size_t)std::ceil(1.5 * defaults::GRAPH_SLACK_FACTOR * _R));
    _dist_scratch.resize((size_t)std::ceil(1.5 * defaults::GRAPH_SLACK_FACTOR * _R));

    resize_for_new_L(std::max(search_l, indexing_l));
}

template <typename T> void InMemQueryScratch<T>::clear()
{
    _pool.clear();
    _best_l_nodes.clear();
    _occlude_factor.clear();

    _inserted_into_pool_rs.clear();
    _inserted_into_pool_bs->reset();

    _id_scratch.clear();

    _expanded_nodes_set.clear();
    _expanded_nghrs_vec.clear();
    _occlude_list_output.clear();
}

template <typename T> void InMemQueryScratch<T>::resize_for_new_L(uint32_t new_l)
{
    if (new_l > _L)
    {
        _L = new_l;
        _pool.reserve(3 * _L + _R);
        _best_l_nodes.reserve(_L);

        _inserted_into_pool_rs.reserve(20 * _L);
    }
}

template <typename T> InMemQueryScratch<T>::~InMemQueryScratch()
{
    if (this->_aligned_query_T != nullptr)
    {
        aligned_free(this->_aligned_query_T);
        this->_aligned_query_T = nullptr;
    }

    delete this->_pq_scratch;
    delete _inserted_into_pool_bs;
}

//
// Functions to manage scratch space for SSD based search
//
template <typename T> void SSDQueryScratch<T>::reset()
{
    sector_idx = 0;
    visited.clear();
    retset.clear();
    full_starters_queue.clear();
    full_retset.clear();
    block_neighbor_ids.clear();
    block_neighbor_distances.clear();
    for (auto &slot : _vector_io_slots)
        slot.in_use = false;
    for (auto &slot : _graph_io_slots)
        slot.in_use = false;

}

template <typename T> SSDQueryScratch<T>::SSDQueryScratch(size_t aligned_dim, size_t visited_reserve)
{
    size_t coord_alloc_size = ROUND_UP(sizeof(T) * aligned_dim, 256);

    diskann::alloc_aligned((void **)&coord_scratch, coord_alloc_size, 256);
    diskann::alloc_aligned((void **)&sector_scratch, defaults::MAX_N_SECTOR_READS * defaults::SECTOR_LEN,
                           defaults::SECTOR_LEN);
    diskann::alloc_aligned((void **)&this->_aligned_query_T, aligned_dim * sizeof(T), 8 * sizeof(T));

    this->_pq_scratch = new PQScratch<T>(defaults::MAX_GRAPH_DEGREE, aligned_dim);

    memset(coord_scratch, 0, coord_alloc_size);
    memset(this->_aligned_query_T, 0, aligned_dim * sizeof(T));

    visited.reserve(visited_reserve);
    full_retset.reserve(visited_reserve);
}

template <typename T> SSDQueryScratch<T>::~SSDQueryScratch()
{
    for (auto &slot : _vector_io_slots)
        if (slot.data != nullptr)
            diskann::aligned_free(slot.data);
    for (auto &slot : _graph_io_slots)
        if (slot.data != nullptr)
            diskann::aligned_free(slot.data);
    diskann::aligned_free((void *)coord_scratch);
    diskann::aligned_free((void *)sector_scratch);
    diskann::aligned_free((void *)this->_aligned_query_T);

    delete this->_pq_scratch;
}

template <typename T>
void SSDQueryScratch<T>::reserve_vector_io_buffers(size_t count, size_t size, size_t alignment)
{
    if (_vector_io_slots.size() < count)
        _vector_io_slots.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        IoSlot &slot = _vector_io_slots[i];
        if (slot.capacity >= size && slot.alignment >= alignment)
            continue;
        if (slot.data != nullptr)
            diskann::aligned_free(slot.data);
        slot.data = nullptr;
        slot.capacity = 0;
        slot.alignment = 0;
        diskann::alloc_aligned(&slot.data, size, alignment);
        slot.capacity = size;
        slot.alignment = alignment;
    }
}

template <typename T> void *SSDQueryScratch<T>::acquire_vector_io_buffer(size_t size, size_t alignment)
{
    auto slot = std::find_if(_vector_io_slots.begin(), _vector_io_slots.end(),
                             [](const IoSlot &candidate) { return !candidate.in_use; });
    if (slot == _vector_io_slots.end())
    {
        _vector_io_slots.emplace_back();
        slot = std::prev(_vector_io_slots.end());
    }
    if (slot->capacity < size || slot->alignment < alignment)
    {
        if (slot->data != nullptr)
            diskann::aligned_free(slot->data);
        slot->data = nullptr;
        slot->capacity = 0;
        slot->alignment = 0;
        diskann::alloc_aligned(&slot->data, size, alignment);
        slot->capacity = size;
        slot->alignment = alignment;
    }
    slot->in_use = true;
    return slot->data;
}

template <typename T> void SSDQueryScratch<T>::release_vector_io_buffer(void *data)
{
    auto slot = std::find_if(_vector_io_slots.begin(), _vector_io_slots.end(),
                             [data](const IoSlot &candidate) { return candidate.data == data; });
    if (slot == _vector_io_slots.end() || !slot->in_use)
        throw std::logic_error("invalid vector I/O buffer release");
    slot->in_use = false;
}

template <typename T>
void SSDQueryScratch<T>::reserve_graph_io_buffers(size_t count, size_t size, size_t alignment)
{
    if (_graph_io_slots.size() < count)
        _graph_io_slots.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        IoSlot &slot = _graph_io_slots[i];
        if (slot.capacity >= size && slot.alignment >= alignment)
            continue;
        if (slot.data != nullptr)
            diskann::aligned_free(slot.data);
        slot.data = nullptr;
        slot.capacity = 0;
        slot.alignment = 0;
        diskann::alloc_aligned(&slot.data, size, alignment);
        slot.capacity = size;
        slot.alignment = alignment;
    }
}

template <typename T>
typename SSDQueryScratch<T>::GraphIoBuffer SSDQueryScratch<T>::acquire_graph_io_buffer(size_t size, size_t alignment)
{
    size_t slot_index = 0;
    while (slot_index < _graph_io_slots.size() && _graph_io_slots[slot_index].in_use)
        ++slot_index;
    if (slot_index == _graph_io_slots.size())
        _graph_io_slots.emplace_back();

    IoSlot &slot = _graph_io_slots[slot_index];
    if (slot.capacity < size || slot.alignment < alignment)
    {
        if (slot.data != nullptr)
            diskann::aligned_free(slot.data);
        slot.data = nullptr;
        slot.capacity = 0;
        slot.alignment = 0;
        diskann::alloc_aligned(&slot.data, size, alignment);
        slot.capacity = size;
        slot.alignment = alignment;
    }
    slot.in_use = true;
    return {slot.data, slot_index};
}

template <typename T> void SSDQueryScratch<T>::release_graph_io_buffer(size_t slot_index)
{
    if (slot_index >= _graph_io_slots.size() || !_graph_io_slots[slot_index].in_use)
        throw std::logic_error("invalid graph I/O buffer release");
    _graph_io_slots[slot_index].in_use = false;
}

template <typename T> BasicScrath<T>::BasicScrath(size_t aligned_dim)
{
    if (aligned_dim) {
        diskann::alloc_aligned((void **)&this->_aligned_query_T,
                               aligned_dim * sizeof(T), 8 * sizeof(T));
        memset(this->_aligned_query_T, 0, aligned_dim * sizeof(T));
    }
}

template <typename T> BasicScrath<T>::~BasicScrath()
{
    if (this->_aligned_query_T) {
        diskann::aligned_free((void *)this->_aligned_query_T);
    }

    delete this->_pq_scratch;
}
template <typename T> void BasicScrath<T>::reset()
{}


template <typename T, typename CT>
SSDThreadData<T, CT>::SSDThreadData(size_t aligned_dim, size_t aligned_compressed_dim,
                                    uint32_t degree,
                                    faiss::IndexFlatCodes* faiss_storage,
                                    size_t visited_reserve) : scratch(aligned_dim, visited_reserve),
                                                              compressed_data_scratch(aligned_compressed_dim),
                                                              cache(aligned_dim, degree)



{
    if (faiss_storage){
        faiss_dist_comp.reset(faiss_storage->get_FlatCodesDistanceComputer());
        if (! faiss_dist_comp) {
            throw diskann::ANNException("Failed to create Faiss distance computer!", -1);
        }

    }
}

template <typename T, typename CT> void SSDThreadData<T, CT>::clear()
{
    scratch.reset();
    cache.clear();
}

template <typename T> PQScratch<T>::PQScratch(size_t graph_degree, size_t aligned_dim)
{
    diskann::alloc_aligned((void **)&aligned_pq_coord_scratch,
                           (size_t)graph_degree * (size_t)MAX_PQ_CHUNKS * sizeof(uint8_t), 256);
    diskann::alloc_aligned((void **)&aligned_pqtable_dist_scratch, 256 * (size_t)MAX_PQ_CHUNKS * sizeof(float), 256);
    diskann::alloc_aligned((void **)&aligned_dist_scratch, (size_t)graph_degree * sizeof(float), 256);
    diskann::alloc_aligned((void **)&aligned_query_float, aligned_dim * sizeof(float), 8 * sizeof(float));
    diskann::alloc_aligned((void **)&rotated_query, aligned_dim * sizeof(float), 8 * sizeof(float));

    memset(aligned_query_float, 0, aligned_dim * sizeof(float));
    memset(rotated_query, 0, aligned_dim * sizeof(float));
}

template <typename T> PQScratch<T>::~PQScratch()
{
    diskann::aligned_free((void *)aligned_pq_coord_scratch);
    diskann::aligned_free((void *)aligned_pqtable_dist_scratch);
    diskann::aligned_free((void *)aligned_dist_scratch);
    diskann::aligned_free((void *)aligned_query_float);
    diskann::aligned_free((void *)rotated_query);
}

template <typename T> void PQScratch<T>::initialize(size_t dim, const T *query, const float norm)
{
    for (size_t d = 0; d < dim; ++d)
    {
        if (norm != 1.0f)
            rotated_query[d] = aligned_query_float[d] = static_cast<float>(query[d]) / norm;
        else
            rotated_query[d] = aligned_query_float[d] = static_cast<float>(query[d]);
    }
}

template DISKANN_DLLEXPORT class InMemQueryScratch<int8_t>;
template DISKANN_DLLEXPORT class InMemQueryScratch<uint8_t>;
template DISKANN_DLLEXPORT class InMemQueryScratch<float>;
template DISKANN_DLLEXPORT class InMemQueryScratch<diskann::float16_t>;

template DISKANN_DLLEXPORT class SSDQueryScratch<int8_t>;
template DISKANN_DLLEXPORT class SSDQueryScratch<uint8_t>;
template DISKANN_DLLEXPORT class SSDQueryScratch<float>;
template DISKANN_DLLEXPORT class SSDQueryScratch<diskann::float16_t>;

template DISKANN_DLLEXPORT class BasicScrath<uint8_t>;
template DISKANN_DLLEXPORT class BasicScrath<int8_t>;
template DISKANN_DLLEXPORT class BasicScrath<float>;
template DISKANN_DLLEXPORT class BasicScrath<diskann::float16_t>;

template DISKANN_DLLEXPORT class PQScratch<int8_t>;
template DISKANN_DLLEXPORT class PQScratch<uint8_t>;
template DISKANN_DLLEXPORT class PQScratch<float>;
template DISKANN_DLLEXPORT class PQScratch<diskann::float16_t>;

template DISKANN_DLLEXPORT class SSDThreadData<int8_t>;
template DISKANN_DLLEXPORT class SSDThreadData<uint8_t>;
template DISKANN_DLLEXPORT class SSDThreadData<float>;
template DISKANN_DLLEXPORT class SSDThreadData<float, uint8_t>;
template DISKANN_DLLEXPORT class SSDThreadData<diskann::float16_t>;

template DISKANN_DLLEXPORT class cache_t<int8_t>;
template DISKANN_DLLEXPORT class cache_t<uint8_t>;
template DISKANN_DLLEXPORT class cache_t<float>;
template DISKANN_DLLEXPORT class cache_t<diskann::float16_t>;
} // namespace diskann
