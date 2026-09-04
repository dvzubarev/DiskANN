// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once
#include "common_includes.h"

#include "aligned_file_reader.h"
#include "concurrent_queue.h"
#include "neighbor.h"
#include "parameters.h"
#include "percentile_stats.h"
#include "pq.h"
#include "utils.h"
#include "windows_customizations.h"
#include "scratch.h"
#include "tsl/robin_map.h"
#include "tsl/robin_set.h"
#include "abstract_data_store.h"
#include "in_mem_graph_store.h"
#include "index_artifacts.h"
#include "separate_disk_layout.h"
#include "disk_vector_codec.h"
#include "faiss/IndexFlatCodes.h"

#include <span>

#define FULL_PRECISION_REORDER_MULTIPLIER 3

namespace diskann
{

class RqGpuDistance;

struct search_extra_args{

    std::span<float> LUT;

    // The starter and block-filter spans may be different prefixes of the
    // same nearest-center result row.
    std::span<int64_t> centr_idxs;
    std::span<float> centr_dists;
    std::span<int64_t> block_point_centr_idxs;

    size_t starters_max_degree;

    uint32_t local_cache_max_size;
    bool calc_dist_from_block_points = false;
    bool use_all_cached_orig_vecs=false;
    bool cache_block_points = false;

    // Optional coarse filter for block-point expansion. The first
    // block_point_centers_topk assignments in the point's persisted row are
    // compared with the query centers in block_point_centr_idxs.
    const uint32_t *block_point_centers = nullptr;
    size_t block_point_centers_stride = 0;
    size_t block_point_centers_topk = 0;

    // Optional online filter based on the distance distribution of the current
    // search list. Zero multiplier disables it.
    float block_points_distance_threshold_multiplier = 0.0f;
    float block_points_distance_threshold_quantile = 1.0f;

    bool block_point_matches_query_center(uint32_t id) const
    {
        if (block_point_centers == nullptr || block_point_centers_topk == 0 ||
            block_point_centr_idxs.empty())
            return true;
        const uint32_t *point_centers = block_point_centers +
            static_cast<size_t>(id) * block_point_centers_stride;
        for (size_t i = 0; i < block_point_centers_topk; ++i)
            for (int64_t query_center : block_point_centr_idxs)
                if (query_center >= 0 && point_centers[i] == static_cast<uint64_t>(query_center))
                    return true;
        return false;
    }

    bool block_point_passes_distance_filter(float distance, const NeighborPriorityQueue &retset,
                                            Metric metric) const
    {
        if (block_points_distance_threshold_multiplier == 0.0f || metric != Metric::L2 ||
            retset.size() < retset.capacity() || retset.size() == 0)
            return true;
        const size_t quantile_index = std::min(
            retset.size() - 1,
            std::max<size_t>(1, static_cast<size_t>(block_points_distance_threshold_quantile * retset.size())) - 1);
        return distance <= block_points_distance_threshold_multiplier * retset[quantile_index].distance;
    }

    // Optional GPU path for the large distance batches produced by block-point
    // traversal. The ordinary CPU LUT remains available for small graph
    // neighborhoods where a CUDA launch would cost more than it saves.
    RqGpuDistance *rq_gpu_distance = nullptr;
    const float *rq_device_lut = nullptr;
    float rq_query_norm = 0.0f;

    uint32_t SL;

    std::string async_vector_candidate_policy = "expanded_only";
    uint32_t async_io_queue_depth = 128;
    bool async_use_page_cache = false;
    // Use the io_uring completion-driven traversal for a legacy combined
    // graph/vector disk-index file.
    bool async_monolithic_io = false;
};

template <typename T, typename CT = T, typename LabelT = uint32_t> class PQFlashIndex
{
  public:
    DISKANN_DLLEXPORT PQFlashIndex(std::shared_ptr<AlignedFileReader> &fileReader,
                                   diskann::Metric metric = diskann::Metric::L2);
    DISKANN_DLLEXPORT ~PQFlashIndex();

#ifdef EXEC_ENV_OLS
    DISKANN_DLLEXPORT int load(diskann::MemoryMappedFiles &files, uint32_t num_threads, const char *index_prefix);
#else
    // load compressed data, and obtains the handle to the disk-resident index.
    // `artifacts` routes each logical artifact (codebook, compressed vectors,
    // disk index, medoids, centroids, starters, starters_graph) to its own
    // prefix; in single-prefix mode (no input prefixes set) every file is
    // read from `artifacts.output_prefix`, matching the legacy behaviour.
    // `artifacts.base_path` (if non-empty) is the full-precision base file
    // to mmap for reorder data.
    DISKANN_DLLEXPORT int load(uint32_t num_threads, const index_artifacts_t &artifacts);
#endif

#ifdef EXEC_ENV_OLS
    DISKANN_DLLEXPORT int load_from_separate_paths(diskann::MemoryMappedFiles &files, uint32_t num_threads,
                                                   const char *index_filepath, const char *pivots_filepath,
                                                   const char *compressed_filepath);
#else
    DISKANN_DLLEXPORT int load_from_separate_paths(uint32_t num_threads, const char *index_filepath,
                                                   const char *pivots_filepath, const char *pq_compressed_filepath,
                                                   const char *ext_compressed_filepath);
#endif

    DISKANN_DLLEXPORT void load_cache_list(std::vector<uint32_t> &node_list);

#ifdef EXEC_ENV_OLS
    DISKANN_DLLEXPORT void generate_cache_list_from_sample_queries(MemoryMappedFiles &files, std::string sample_bin,
                                                                   uint64_t l_search, uint64_t beamwidth,
                                                                   uint64_t num_nodes_to_cache, uint32_t nthreads,
                                                                   std::vector<uint32_t> &node_list);
#else
    DISKANN_DLLEXPORT void generate_cache_list_from_sample_queries(std::string sample_bin, uint64_t l_search,
                                                                   uint64_t beamwidth, uint64_t num_nodes_to_cache,
                                                                   uint32_t num_threads,
                                                                   std::vector<uint32_t> &node_list);
#endif

    DISKANN_DLLEXPORT void cache_bfs_levels(uint64_t num_nodes_to_cache, std::vector<uint32_t> &node_list,
                                            const bool shuffle = false);

    DISKANN_DLLEXPORT void cached_beam_search(const T *query, const uint64_t k_search, const uint64_t l_search,
                                              uint64_t *res_ids, float *res_dists, const uint64_t beam_width,
                                              const bool use_reorder_data = false, QueryStats *stats = nullptr);

    DISKANN_DLLEXPORT void cached_beam_search(const T *query, const uint64_t k_search, const uint64_t l_search,
                                              uint64_t *res_ids, float *res_dists, const uint64_t beam_width,
                                              const bool use_filter, const LabelT &filter_label,
                                              const bool use_reorder_data = false, QueryStats *stats = nullptr);

    DISKANN_DLLEXPORT void cached_beam_search(const T *query, const uint64_t k_search, const uint64_t l_search,
                                              uint64_t *res_ids, float *res_dists, const uint64_t beam_width,
                                              const uint32_t io_limit, const bool use_reorder_data = false,
                                              QueryStats *stats = nullptr);
    DISKANN_DLLEXPORT void cached_beam_search(const T *query, const uint64_t k_search, const uint64_t l_search,
                                              uint64_t *res_ids, float *res_dists, const uint64_t beam_width,
                                              const bool use_filter, const LabelT &filter_label,
                                              const uint32_t io_limit, const bool use_reorder_data = false,
                                              QueryStats *stats = nullptr, const search_extra_args& extra_args = search_extra_args());

    DISKANN_DLLEXPORT void cached_beam_search(const T *query1, const CT *compressed_query1, const uint64_t k_search, const uint64_t l_search,
                                              uint64_t *indices, float *distances, const uint64_t beam_width, QueryStats *stats);

    //search with faiss indexes
    DISKANN_DLLEXPORT void faiss_cached_beam_search(const T *query1, const uint64_t k_search,
                                                    const uint64_t l_search,
                                                    uint64_t *indices,
                                                    float *distances,
                                                    const uint64_t beam_width,
                                                    QueryStats *stats,
                                                    const search_extra_args& extra_args);

    DISKANN_DLLEXPORT void cached_beam_search_impl(const T *query1,
                                                   SSDThreadData<T, CT>* req_data,
                                                   const std::function<void(const uint32_t*,
                                                                            const uint64_t,
                                                                            float *)>& compute_dists,
                                                   float query_norm,
                                                   const uint64_t k_search,
                                                   const uint64_t l_search,
                                                   uint64_t *indices, float *distances,
                                                   const uint64_t beam_width,
                                                   const bool use_filter, const LabelT &filter_label,
                                                   const uint32_t io_limit,
                                                   const bool use_reorder_data,
                                                   QueryStats *stats,
                                                   const search_extra_args& extra_args);
    void cached_beam_search_separate_impl(const T *query1, SSDThreadData<T, CT> *req_data,
        const std::function<void(const uint32_t *, const uint64_t, float *)> &compute_dists,
        float query_norm, uint64_t k_search, uint64_t l_search, uint64_t *indices, float *distances,
        uint64_t beam_width, uint32_t io_limit, QueryStats *stats, const search_extra_args &extra_args);
#ifndef _WINDOWS
    void cached_beam_search_monolithic_async_impl(SSDThreadData<T, CT> *req_data,
        const std::function<void(const uint32_t *, const uint64_t, float *)> &compute_dists,
        float query_norm, uint64_t k_search, uint64_t l_search, uint64_t *indices, float *distances,
        uint64_t beam_width, uint32_t io_limit, QueryStats *stats, const search_extra_args &extra_args);
#endif

    DISKANN_DLLEXPORT void init_search_starters(SSDQueryScratch<T>* query_scratch,
                                                const std::function<void(const uint32_t*,
                                                                         const uint64_t,
                                                                         float *)>& compute_dists,
                                                QueryStats *stats,
                                                const bool use_filter, const LabelT &filter_label,
                                                const search_extra_args& extra_args);

    DISKANN_DLLEXPORT LabelT get_converted_label(const std::string &filter_label);

    DISKANN_DLLEXPORT uint32_t range_search(const T *query1, const double range, const uint64_t min_l_search,
                                            const uint64_t max_l_search, std::vector<uint64_t> &indices,
                                            std::vector<float> &distances, const uint64_t min_beam_width,
                                            QueryStats *stats = nullptr);

    DISKANN_DLLEXPORT uint64_t get_data_dim();

    std::shared_ptr<AlignedFileReader> &reader;

    DISKANN_DLLEXPORT diskann::Metric get_metric();
    faiss::IndexFlatCodes* get_faiss_storage(){
        return _faiss_storage.get();
    }
    std::unique_ptr<float[]> get_starter_vecs(size_t& num, size_t& dim);

    void unpack_faiss_codes();
    void set_disk_vector_rabitq_query_bits(uint32_t bits)
    {
        if (_disk_vector_codec)
            _disk_vector_codec->set_rabitq_query_bits(bits);
        else if (bits != 0)
            throw std::invalid_argument("--disk_vector_rabitq_query_bits requires a RaBitQ disk-vector codec");
    }

    //
    // node_ids: input list of node_ids to be read
    // coord_buffers: pointers to pre-allocated buffers that coords need to copied to. If null, dont copy.
    // nbr_buffers: pre-allocated buffers to copy neighbors into
    //
    // returns a vector of bool one for each node_id: true if read is success, else false
    //
    DISKANN_DLLEXPORT std::vector<bool> read_nodes(const std::vector<uint32_t> &node_ids,
                                                   std::vector<T *> &coord_buffers,
                                                   std::vector<std::pair<uint32_t, uint32_t *>> &nbr_buffers);

    DISKANN_DLLEXPORT std::vector<std::uint8_t> get_pq_vector(std::uint64_t vid);
    DISKANN_DLLEXPORT uint64_t get_num_points();

  protected:
    DISKANN_DLLEXPORT void use_medoids_data_as_centroids();
    DISKANN_DLLEXPORT void setup_thread_data(uint64_t nthreads, uint64_t visited_reserve = 4096);

    DISKANN_DLLEXPORT void set_universal_label(const LabelT &label);

  private:
    DISKANN_DLLEXPORT inline bool point_has_label(uint32_t point_id, LabelT label_id);
    std::unordered_map<std::string, LabelT> load_label_map(std::basic_istream<char> &infile);
    DISKANN_DLLEXPORT void parse_label_file(std::basic_istream<char> &infile, size_t &num_pts_labels);
    DISKANN_DLLEXPORT void get_label_file_metadata(const std::string &fileContent, uint32_t &num_pts,
                                                   uint32_t &num_total_labels);
    DISKANN_DLLEXPORT void generate_random_labels(std::vector<LabelT> &labels, const uint32_t num_labels,
                                                  const uint32_t nthreads);
    void reset_stream_for_reading(std::basic_istream<char> &infile);

    // sector # on disk where node_id is present with in the graph part
    DISKANN_DLLEXPORT uint64_t get_node_sector(uint64_t node_id);

    // ptr to start of the node
    DISKANN_DLLEXPORT char *offset_to_node(char *sector_buf, uint64_t node_id);

    // Returns the fixed-width, sentinel-terminated neighbor array.
    DISKANN_DLLEXPORT uint32_t *offset_to_node_nhood(char *node_buf);
    uint32_t node_nhood_size(const uint32_t *neighbors) const;

    // returns the opaque vector payload at the start of `node_buf`
    DISKANN_DLLEXPORT T *offset_to_node_coords(char *node_buf);

    // Compute the reranking distance for one disk payload. Faiss disk codecs
    // use their native external-code distance computer; old layouts contain
    // raw vectors and retain the ordinary distance path.
    float distance_to_disk_payload(const uint8_t *payload, const T *query,
                                   disk_vector_distance_t *codec_distance);

    // index info for multi-node sectors
    // nhood of node `i` is in sector: [i / nnodes_per_sector]
    // offset in sector: [(i % nnodes_per_sector) * max_node_len]
    //
    // index info for multi-sector nodes
    // nhood of node `i` is in sector: [i * DIV_ROUND_UP(_max_node_len, SECTOR_LEN)]
    // offset in sector: [0]
    //
    // Common info
    // coords start at offset
    // neighbors start at offset + disk_bytes_per_point and occupy max_degree
    // uint32_t slots; the first GRAPH_NEIGHBOR_SENTINEL terminates short lists.

    uint64_t _max_node_len = 0;
    uint64_t _nnodes_per_sector = 0; // 0 for multi-sector nodes, >0 for multi-node sectors
    uint64_t _max_degree = 0;

    bool _separate_graph_vectors = false;
    SeparateDiskLayoutMetadata _separate_metadata;
    uint64_t _graph_block_size = 0;
    uint64_t _vector_block_size = 0;
    uint64_t _graph_record_bytes = 0;
    uint64_t _graph_nodes_per_block = 0;
    uint64_t _vector_bytes_per_point = 0;
    std::unique_ptr<uint32_t[]> _position_by_id; // graph position
    std::unique_ptr<uint32_t[]> _id_by_position; // graph id by position
    std::unique_ptr<uint32_t[]> _vector_position_by_id;
    std::unique_ptr<uint32_t[]> _vector_id_by_position;
#ifndef _WINDOWS
    std::string _graph_local_path;
    std::string _vector_local_path;
#endif

    // Data used for searching with re-order vectors
    uint64_t _ndims_reorder_vecs = 0;
    uint64_t _reorder_data_start_sector = 0;
    uint64_t _nvecs_per_sector = 0;

    diskann::Metric metric = diskann::Metric::L2;

    // used only for inner product search to re-scale the result value
    // (due to the pre-processing of base during index build)
    float _max_base_norm = 0.0f;

    // data info
    uint64_t _num_points = 0;
    uint64_t _num_frozen_points = 0;
    uint64_t _frozen_location = 0;
    uint64_t _data_dim = 0;
    uint64_t _aligned_dim = 0;
    uint64_t _disk_bytes_per_point = 0; // Number of opaque payload bytes
    disk_vector_storage_kind _disk_vector_storage = disk_vector_storage_kind::raw;
    std::unique_ptr<disk_vector_codec_t> _disk_vector_codec;

    std::string _disk_index_file;
    // Artifact routing captured at load() time so that medoids / centroids /
    // starters / starters_graph can be resolved independently of the disk
    // index prefix (they may live under different prefixes when produced by
    // separately-cached build steps).
    index_artifacts_t _artifacts;

    std::unique_ptr<uint32_t[]> _idx2block_map;
    std::unique_ptr<uint32_t[]> _block2idx_map;
    std::vector<std::pair<uint32_t, uint32_t>> _node_visit_counter;

    //starters support
    uint64_t _starters_num = 0;
    std::optional<InMemGraphStore> _pstarters_graph;


    // PQ data
    // _n_chunks = # of chunks ndims is split into
    // data: char * _n_chunks
    // chunk_size = chunk size of each dimension chunk
    // pq_tables = float* [[2^8 * [chunk_size]] * _n_chunks]
    uint8_t *data = nullptr;
    uint64_t _n_chunks;
    FixedChunkPQTable _pq_table;

    //faiss quantizers
    std::unique_ptr<faiss::IndexFlatCodes> _faiss_storage;
    // Unpacked aligned codes. Only one buffer is allocated, according to the
    // number of bits used by each additive-quantizer stage.
    std::unique_ptr<std::uint8_t[]> _faiss_codes8;
    std::unique_ptr<std::uint16_t[]> _faiss_codes16;
    // Unpacked norms
    std::unique_ptr<std::uint8_t[]> _faiss_norms;

    //Compressed data
    std::shared_ptr<AbstractDataStore<CT>> _compressed_data;
    uint64_t _compressed_vec_dim = 0;
    uint64_t _aligned_compressed_vec_dim = 0;


    // distance comparator
    std::shared_ptr<Distance<T>> _dist_cmp;
    std::shared_ptr<Distance<float>> _dist_cmp_float;
    std::unique_ptr<Distance<CT>> _compressed_dist_cmp;

    // for very large datasets: we use PQ even for the disk resident index
    // medoid/start info

    // graph has one entry point by default,
    // we can optionally have multiple starting points
    uint32_t *_medoids = nullptr;
    // defaults to 1
    size_t _num_medoids;
    // by default, it is empty. If there are multiple
    // centroids, we pick the medoid corresponding to the
    // closest centroid as the starting point of search
    float *_centroid_data = nullptr;

    // nhood_cache; the uint32_t in nhood_Cache are offsets into nhood_cache_buf
    unsigned *_nhood_cache_buf = nullptr;
    tsl::robin_map<uint32_t, std::pair<uint32_t, uint32_t *>> _nhood_cache;

    // Disk payload cache. Payloads are bytes because compressed Faiss codes
    // must never be interpreted as T coordinates.
    uint8_t *_disk_payload_cache_buf = nullptr;
    tsl::robin_map<uint32_t, uint8_t *> _disk_payload_cache;

    // thread-specific scratch
    ConcurrentQueue<SSDThreadData<T, CT> *> _thread_data;
    uint64_t _max_nthreads;
    bool _load_flag = false;
    bool _count_visited_nodes = false;
    bool _reorder_data_exists = false;
    uint64_t _reoreder_data_offset = 0;

    // filter support
    uint32_t *_pts_to_label_offsets = nullptr;
    uint32_t *_pts_to_label_counts = nullptr;
    LabelT *_pts_to_labels = nullptr;
    std::unordered_map<LabelT, std::vector<uint32_t>> _filter_to_medoid_ids;
    bool _use_universal_label = false;
    LabelT _universal_filter_label;
    tsl::robin_set<uint32_t> _dummy_pts;
    tsl::robin_set<uint32_t> _has_dummy_pts;
    tsl::robin_map<uint32_t, uint32_t> _dummy_to_real_map;
    tsl::robin_map<uint32_t, std::vector<uint32_t>> _real_to_dummy_map;
    std::unordered_map<std::string, LabelT> _label_map;

    std::optional<mmaped_fbin_file_t> _base_file;

#ifdef EXEC_ENV_OLS
    // Set to a larger value than the actual header to accommodate
    // any additions we make to the header. This is an outer limit
    // on how big the header can be.
    static const int HEADER_SIZE = defaults::SECTOR_LEN;
    char *getHeaderBytes();
#endif
};
} // namespace diskann
