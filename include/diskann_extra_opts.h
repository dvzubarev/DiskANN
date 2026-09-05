#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <limits>

#include "defaults.h"

namespace diskann {

enum DiskannBuildWorkMode : uint32_t
{
    WM_NONE = 0,
    WM_TRAIN_CODEC = 1, //train codec
    WM_TRAIN_STARTERS = 2, //train starter centroids
    WM_ENCODE_BASE = 4, //Encode base vectors with trained codec
    WM_BUILD_GRAPH = 8,
    WM_ASSIGN_STARTERS = 16,
    WM_CREATE_DISC_LAYOUT = 32,
    WM_PARTITION_INIT = 64,
    WM_PARTITION_BUILD_INDEX = 128,
    WM_PARTITION_MERGE = 256,
    WM_ASSIGN_POINTS_TO_BLOCKS = 512,
    WM_ASSIGN_BASE_POINTS_TO_CENTERS = 1024,
    WM_TRAIN_DISK_CODEC = 2048,
    WM_ENCODE_DISK_BASE = 4096,
};
inline bool work_mode_contain_training(DiskannBuildWorkMode wm){
    return wm & DiskannBuildWorkMode::WM_TRAIN_CODEC || wm & DiskannBuildWorkMode::WM_TRAIN_STARTERS ||
           wm & DiskannBuildWorkMode::WM_TRAIN_DISK_CODEC;
}
inline bool work_mode_is_partitioned(DiskannBuildWorkMode wm){
    return wm & DiskannBuildWorkMode::WM_PARTITION_INIT ||
           wm & DiskannBuildWorkMode::WM_PARTITION_BUILD_INDEX ||
           wm & DiskannBuildWorkMode::WM_PARTITION_MERGE;
}

enum class partition_shard_data_reader_t : uint8_t
{
    mmap,
    async,
    pread,
};

struct disk_builder_extra_opts_t{

    std::string faiss_index;
    // Independent standalone Faiss codec for disk-resident reranking vectors.
    // Empty keeps the raw-vector layout.
    std::string disk_vector_faiss_index;
    //If 0 use up to MAX_PQ_TRAINING_SET_SIZE points
    size_t trainset_size = 0;
    // Independent sample size for the disk-vector codec. Zero selects up to
    // MAX_PQ_TRAINING_SET_SIZE points.
    size_t disk_vector_trainset_size = 0;
    // ScalarQuantizer range training configuration.
    std::string disk_vector_sq_rangestat = "minmax";
    float disk_vector_sq_rangestat_arg = 0;
    // Maximum temporary typed + float + encoded memory used by disk-vector
    // streaming encoding. Zero selects the conservative 512 MiB default.
    size_t disk_vector_encode_batch_bytes = 2048ULL * 1024 * 1024;
    //clusterize training dataset and store centroids n for using as starters at search time.
    //If create_n_starters is zero do nothing.
    uint32_t create_n_starters = 0;
    // Persist this many nearest starter IDs per base point after training.
    // Zero disables point assignment generation.
    uint32_t create_base_topk_assignment = 0;
    std::string starters_clusterize_algo = "kmeans";
    bool starters_clust_spherical = false;

    std::string starters_assign_algo = "nns-batched"; //nns,nns-batched
    //nns algo parameters
    float starters_nns_prune_alpha = 0.0;
    uint32_t starters_nns_max_cands = 512;
    uint32_t starters_nns_degree = 0;
    bool starters_diversify = false;
    uint32_t starters_occ_limit = 1000;
    uint32_t starters_collect_vec_lvls = 1;
    uint32_t starters_clust_niters = 20;
    uint32_t starters_clust_min_points_per_centroid = 20;
    uint32_t starters_clust_max_points_per_centroid = 1024;

    //batched algo parameters
    uint32_t starters_interim_cnt_factor = 2;
    uint32_t starters_min_assigned_batches = 4;
    uint32_t starters_max_assigned_batches = 20;

    float starters_dist_weight = 0.5;
    float starters_nns_weight = 0.5;
    float starters_angle_weight = 0.0;

    std::string block_assigning_algo = "none";
    uint32_t block_assigning_clust_topk = 1;
    // Number of graph-scored candidates reranked by squared L2 distance to
    // the current block centroid. Zero disables geometric reranking.
    uint32_t block_assigning_graph_l2_rerank_k = 0;
    uint32_t block_assigning_vector_l2_rerank_k = 0;
    uint32_t block_size = 4096;
    uint32_t vector_block_size = 4096;
    bool separate_graph_vector_data = false;

    DiskannBuildWorkMode work_mode = DiskannBuildWorkMode::WM_NONE;

    bool generate_sample_from_base = false;

    size_t base_points_limit = 0;


    //graph options
    std::string graph = "vamana";
    uint32_t graph_max_candidates_size = defaults::MAX_OCCLUSION_SIZE;
    //nsg
    bool graph_nsg_use_gpu = false;
    size_t graph_nsg_query_mem_limit = 0;
    size_t graph_nsg_vec_mem_limit = 0;

    //vamana
    bool graph_vamana_unsaturate = false;
    float graph_vamana_alpha = defaults::ALPHA;



    //cagra
    std::string graph_cagra_build_type = "nndescent";
    bool graph_cagra_ensure_conn = false;
    uint32_t graph_cagra_nndescent_iters = 30;
    uint32_t graph_cagra_intermediate_graph_degree = 0;
    uint32_t graph_cagra_ivfpq_nprobes = 0;
    uint32_t graph_cagra_ivfpq_pq_dim = 0;
    uint32_t graph_cagra_ivfpq_pq_bits = 0;
    uint32_t graph_cagra_ivfpq_nlists = 0;
    // Number of approximate IVF-PQ candidates to exact-refine, relative to
    // intermediate_graph_degree. 1 uses the cuVS default.
    double graph_cagra_ivfpq_refinement_rate = 1.0;
    // 0 uses the cuVS heuristic from ivf_pq_params(dataset_extents).
    double graph_cagra_ivfpq_training_fraction = 0;
    //Multi-GPU currently is not supported.
    // Planning limits supplied by the caller. Every outer shard must fit one
    // GPU. 
    uint32_t graph_cagra_num_devices = 1;
    std::vector<double> graph_cagra_device_memory_gb;
    // Fraction of each configured GPU budget kept free for CUDA/cuVS runtime
    // allocations when pruning/optimization is the estimated peak phase.
    double graph_cagra_optimize_memory_reserve_fraction = 0.05;

    float graph_vamana_gpu_max_fraction = 0.06;

    // Use GPU-backed cuVS balanced k-means for partition centroids and a
    // weighted nearest-centroid assignment to keep the resulting shards even.
    // Centroid fitting falls back to CPU k-means if no GPU is available.
    bool partition_balanced_kmeans = false;
    // Shard number handled by a WM_PARTITION_BUILD_INDEX invocation.
    uint32_t partition_num = 0;
    // Upper bound on the number of shards expected by the caller. Defaults to
    // unlimited for backwards compatibility.
    uint32_t max_partitions_count = std::numeric_limits<uint32_t>::max();
    // Sparse base-vector retrieval while building partition shards. async
    // issues bounded io_uring reads; pread uses bounded synchronous worker
    // threads and coalesces nearby vectors; mmap retains the page-faulting
    // implementation for filesystems where it performs better. Parallelism is
    // the async queue depth or the number of pread/mmap reader threads.
    partition_shard_data_reader_t partition_shard_data_reader = partition_shard_data_reader_t::async;
    uint32_t partition_shard_data_reader_parallelism = 64;
    // The pread reader merges selected vectors separated by no more than this
    // many unselected bytes, up to the maximum read size. These defaults favor
    // fewer, larger NFS requests while bounding read amplification and memory.
    uint64_t partition_shard_data_reader_max_gap_bytes = 64ULL * 1024;
    uint64_t partition_shard_data_reader_max_read_bytes = 1ULL * 1024 * 1024;

    // Storage configuration
    std::vector<std::string> roots;      // mount specs: [^<prefix>=]<uri>, e.g. s3://bucket, ^data/=s3://bucket, ^work_dir/=file:///tmp/work
    std::string s3_endpoint;            // for non-AWS S3-compatible (e.g., MinIO)
    std::string s3_region = "us-east-1";
    std::string s3_access_key;          // empty = use AWS default chain (or anonymous if s3_use_anon_creds)
    std::string s3_secret_key;
    std::string local_cache_dir;        // where ensure_local() stores downloads
    std::string local_tmp_dir;          // where intermediate files go
    long s3_connect_timeout_ms = 10000; // TCP connect timeout
    long s3_request_timeout_ms = 60000; // full request timeout
    int  s3_max_retries = 3;            // retry count for transient errors
    bool s3_use_anon_creds = false;   // true = anonymous (public buckets); false = AWS default chain
};

} // namespace diskann
