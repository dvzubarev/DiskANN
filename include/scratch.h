// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <vector>

#include <faiss/IndexFlatCodes.h>
#include <boost/unordered/unordered_flat_set.hpp>
#include "boost_dynamic_bitset_fwd.h"
// #include "boost/dynamic_bitset.hpp"
#include "tsl/robin_set.h"
#include "tsl/robin_map.h"
#include "tsl/sparse_map.h"

#include "aligned_file_reader.h"
#include "abstract_scratch.h"
#include "neighbor.h"
#include "defaults.h"
#include "concurrent_queue.h"
#ifndef _WINDOWS
#include "worker_io_context.h"
#endif

namespace diskann
{
template <typename T> class PQScratch;

template <typename T>
struct cache_t{

    cache_t(size_t dim, uint32_t degree);
    void resize(size_t max_sz, bool cache_coordinates, size_t payload_bytes = 0);

    std::span<const T> lookup_coord(uint32_t idx) const;
    std::span<const uint32_t> lookup_nns(uint32_t idx) const;
    bool insert(uint32_t idx, const T* coord, uint32_t coord_dim, const uint32_t* nns, uint32_t nns_num);
    bool insert_payload(uint32_t idx, const uint8_t *payload, size_t payload_bytes,
                        const uint32_t *nns, uint32_t nns_num);
    bool insert_nhood(uint32_t idx, const uint32_t *nns, uint32_t nns_num);
    void clear();

    // nhood_cache; the uint32_t in nhood_Cache are offsets into nhood_cache_buf
    std::vector<uint32_t> nhood_cache_buf_;
    tsl::robin_map<uint32_t, std::pair<uint32_t, uint32_t *>> nhood_cache_;

    // coord_cache; The T* in coord_cache are offsets into coord_cache_buf
    std::vector<T> coord_cache_buf_;
    tsl::robin_map<uint32_t, T*> coord_cache_;

    // Opaque disk payload storage used by compressed combined layouts. Kept
    // alongside the typed API so existing raw-coordinate users remain source
    // compatible.
    std::vector<uint8_t> payload_cache_buf_;
    tsl::robin_map<uint32_t, uint8_t *> payload_cache_;
    size_t payload_bytes_ = 0;
    size_t max_sz_;
    size_t cached_;

    size_t dim_;
    uint32_t degree_;

};

//
// AbstractScratch space for in-memory index based search
//
template <typename T> class InMemQueryScratch : public AbstractScratch<T>
{
  public:
    ~InMemQueryScratch();
    InMemQueryScratch(uint32_t search_l, uint32_t indexing_l, uint32_t r, uint32_t maxc, size_t dim, size_t aligned_dim,
                      size_t alignment_factor, bool init_pq_scratch = false);
    void resize_for_new_L(uint32_t new_search_l);
    void clear();

    inline uint32_t get_L()
    {
        return _L;
    }
    inline uint32_t get_R()
    {
        return _R;
    }
    inline uint32_t get_maxc()
    {
        return _maxc;
    }
    inline T *aligned_query()
    {
        return this->_aligned_query_T;
    }
    inline PQScratch<T> *pq_scratch()
    {
        return this->_pq_scratch;
    }
    inline std::vector<Neighbor> &pool()
    {
        return _pool;
    }
    inline NeighborPriorityQueue &best_l_nodes()
    {
        return _best_l_nodes;
    }
    inline std::vector<float> &occlude_factor()
    {
        return _occlude_factor;
    }
    inline tsl::robin_set<uint32_t> &inserted_into_pool_rs()
    {
        return _inserted_into_pool_rs;
    }
    inline boost::dynamic_bitset<> &inserted_into_pool_bs()
    {
        return *_inserted_into_pool_bs;
    }
    inline std::vector<uint32_t> &id_scratch()
    {
        return _id_scratch;
    }
    inline std::vector<float> &dist_scratch()
    {
        return _dist_scratch;
    }
    inline tsl::robin_set<uint32_t> &expanded_nodes_set()
    {
        return _expanded_nodes_set;
    }
    inline std::vector<Neighbor> &expanded_nodes_vec()
    {
        return _expanded_nghrs_vec;
    }
    inline std::vector<uint32_t> &occlude_list_output()
    {
        return _occlude_list_output;
    }

  private:
    uint32_t _L;
    uint32_t _R;
    uint32_t _maxc;

    // _pool stores all neighbors explored from best_L_nodes.
    // Usually around L+R, but could be higher.
    // Initialized to 3L+R for some slack, expands as needed.
    std::vector<Neighbor> _pool;

    // _best_l_nodes is reserved for storing best L entries
    // Underlying storage is L+1 to support inserts
    NeighborPriorityQueue _best_l_nodes;

    // _occlude_factor.size() >= pool.size() in occlude_list function
    // _pool is clipped to maxc in occlude_list before affecting _occlude_factor
    // _occlude_factor is initialized to maxc size
    std::vector<float> _occlude_factor;

    // Capacity initialized to 20L
    tsl::robin_set<uint32_t> _inserted_into_pool_rs;

    // Use a pointer here to allow for forward declaration of dynamic_bitset
    // in public headers to avoid making boost a dependency for clients
    // of DiskANN.
    boost::dynamic_bitset<> *_inserted_into_pool_bs;

    // _id_scratch.size() must be > R*GRAPH_SLACK_FACTOR for iterate_to_fp
    std::vector<uint32_t> _id_scratch;

    // _dist_scratch must be > R*GRAPH_SLACK_FACTOR for iterate_to_fp
    // _dist_scratch should be at least the size of id_scratch
    std::vector<float> _dist_scratch;

    //  Buffers used in process delete, capacity increases as needed
    tsl::robin_set<uint32_t> _expanded_nodes_set;
    std::vector<Neighbor> _expanded_nghrs_vec;
    std::vector<uint32_t> _occlude_list_output;
};

//
// AbstractScratch space for SSD index based search
//

template <typename T> class SSDQueryScratch : public AbstractScratch<T>
{
  public:
    T *coord_scratch = nullptr; // MUST BE AT LEAST [sizeof(T) * data_dim]

    char *sector_scratch = nullptr; // MUST BE AT LEAST [MAX_N_SECTOR_READS * SECTOR_LEN]
    size_t sector_idx = 0;          // index of next [SECTOR_LEN] scratch to use

    boost::unordered_flat_set<uint32_t> visited;
    NeighborPriorityQueue retset;
    NeighborPriorityQueue full_starters_queue;
    std::vector<Neighbor> full_retset;

    // Reused by combined-layout block expansion. These can grow to a whole
    // completion batch (and all of its neighbors), so keeping them with the
    // per-thread query scratch avoids repeated hot-path allocations.
    std::vector<uint32_t> block_neighbor_ids;
    std::vector<float> block_neighbor_distances;

    SSDQueryScratch(size_t aligned_dim, size_t visited_reserve);
    ~SSDQueryScratch();

    struct GraphIoBuffer
    {
        void *data = nullptr;
        size_t slot = 0;
    };

    // I/O slots retain their allocations across queries. Completed vector reads
    // can release their slots after exact-distance calculation. A completed graph
    // buffer may be retained while its replacement I/O runs, so graph buffers are
    // bounded by the graph beam width plus one.
    void reserve_vector_io_buffers(size_t count, size_t size, size_t alignment);
    void *acquire_vector_io_buffer(size_t size, size_t alignment);
    void release_vector_io_buffer(void *data);
    void reserve_graph_io_buffers(size_t count, size_t size, size_t alignment);
    GraphIoBuffer acquire_graph_io_buffer(size_t size, size_t alignment);
    void release_graph_io_buffer(size_t slot);
    void reset();

  private:
    struct IoSlot
    {
        void *data = nullptr;
        size_t capacity = 0;
        size_t alignment = 0;
        bool in_use = false;
    };
    std::vector<IoSlot> _vector_io_slots;
    std::vector<IoSlot> _graph_io_slots;
};

template <typename T> class BasicScrath : public AbstractScratch<T>
{
  public:
    BasicScrath(size_t aligned_dim);
    ~BasicScrath();
    void reset();
};


template <typename T, typename CT=T> class SSDThreadData
{
  public:
    SSDQueryScratch<T> scratch;
    BasicScrath<CT> compressed_data_scratch;
    cache_t<T> cache;
    std::unique_ptr<faiss::FlatCodesDistanceComputer> faiss_dist_comp;
    IOContext ctx;
#ifndef _WINDOWS
    WorkerIoContext async_io;
#endif

    SSDThreadData(size_t aligned_dim, size_t aligned_compressed_dim,
                  uint32_t degree,
                  faiss::IndexFlatCodes* faiss_storage, size_t visited_reserve);
    void clear();
};

//
// Class to avoid the hassle of pushing and popping the query scratch.
//
template <typename T> class ScratchStoreManager
{
  public:
    ScratchStoreManager(ConcurrentQueue<T *> &query_scratch) : _scratch_pool(query_scratch)
    {
        _scratch = query_scratch.pop();
        while (_scratch == nullptr)
        {
            query_scratch.wait_for_push_notify();
            _scratch = query_scratch.pop();
        }
    }
    T *scratch_space()
    {
        return _scratch;
    }

    ~ScratchStoreManager()
    {
        _scratch->clear();
        _scratch_pool.push(_scratch);
        _scratch_pool.push_notify_all();
    }

    void destroy()
    {
        while (!_scratch_pool.empty())
        {
            auto scratch = _scratch_pool.pop();
            while (scratch == nullptr)
            {
                _scratch_pool.wait_for_push_notify();
                scratch = _scratch_pool.pop();
            }
            delete scratch;
        }
    }

  private:
    T *_scratch;
    ConcurrentQueue<T *> &_scratch_pool;
    ScratchStoreManager(const ScratchStoreManager<T> &);
    ScratchStoreManager &operator=(const ScratchStoreManager<T> &);
};
} // namespace diskann
