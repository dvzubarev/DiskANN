// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// End-to-end tests for the disk index pipeline (build + search) that exercise
/// the storage-backend-aware I/O paths.
///
/// The tests mirror the four `build_disk_index` CLI invocations and the single
/// `search_disk_index` CLI invocation documented in the project notes, but
/// drive them through the internal C++ APIs (`diskann::build_disk_index` and
/// `diskann::PQFlashIndex::cached_beam_search`) instead of spawning the
/// binaries.
///
/// The reusable building blocks live in the `diskann_e2e` namespace below
/// (dataset resolution, individual build steps, the full build pipeline, and
/// the search driver) so that additional test cases exercising subsets of the
/// pipeline can compose them freely.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

#include <boost/test/unit_test.hpp>
#include <boost/test/data/test_case.hpp>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include "storage_backend.h"
#include "utils.h"
#include "defaults.h"
#include "diskann_extra_opts.h"
#include "disk_utils.h"
#include "disk_index_searcher.h"
#include "pq_flash_index.h"

#include <faiss/utils/distances.h>

#ifndef _WINDOWS
#include "linux_aligned_file_reader.h"
#endif

#include "minio_test_fixture.h"

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace data = boost::unit_test::data;
namespace fs = std::filesystem;

// ===========================================================================
// Backend selection
// ===========================================================================
//
// Each test case runs three times:
//   Local — all data and index artifacts on the local filesystem.
//   S3    — all data and index artifacts in an S3 bucket (MinIO).
//   Mixed — input data (base/query/gt) on S3, index artifacts on local FS.
//
// S3 and Mixed require a running MinIO instance (provided by
// GlobalMinioFixture, registered in s3_storage_backend_tests.cpp). When
// MinIO is unavailable they skip gracefully.

enum class BackendKind { Local = 0, S3 = 1, Mixed = 2 };

const char *backend_name(BackendKind k)
{
    switch (k)
    {
    case BackendKind::Local: return "local";
    case BackendKind::S3: return "s3";
    case BackendKind::Mixed: return "mixed";
    }
    return "?";
}

const BackendKind backend_dataset[] = {BackendKind::Local, BackendKind::S3, BackendKind::Mixed};

std::ostream &operator<<(std::ostream &os, BackendKind k) { return os << backend_name(k); }

// ===========================================================================
// Fixture: sets up the mount table and a scratch directory per test
// ===========================================================================

struct DiskIndexE2EFixture
{
    BackendKind kind = BackendKind::Local;
    std::string scratch_dir;  // local filesystem root (Local & Mixed only)
    std::string key_prefix;   // unique S3 key prefix (S3 & Mixed only); "" for Local

    ~DiskIndexE2EFixture()
    {
        diskann::reset_global_storage_backend_for_testing();
        if (!scratch_dir.empty())
        {
            std::error_code ec;
            fs::remove_all(scratch_dir, ec);
        }
        // generate_synthetic_dataset uses fs::create_directories() which
        // always operates on the local filesystem.  For S3/Mixed backends
        // the key_prefix is a relative path (e.g. "e2e_1234_1/") that
        // becomes a local directory tree in the CWD — clean it up.
        if (!key_prefix.empty())
        {
            std::string local_dir = key_prefix;
            if (local_dir.back() == '/')
                local_dir.pop_back();
            std::error_code ec;
            fs::remove_all(local_dir, ec);
        }
    }

    void setup(BackendKind k)
    {
        kind = k;

        if (k == BackendKind::S3 || k == BackendKind::Mixed)
        {
            if (!g_minio_ready)
                return; // will skip
        }

        diskann::reset_global_storage_backend_for_testing();

        // Generate a unique key prefix so that successive test cases (and
        // successive program runs) don't trip over each other's stale S3
        // objects. For Local mode the unique scratch_dir already provides
        // isolation, so no key_prefix is needed.
        if (k == BackendKind::S3 || k == BackendKind::Mixed)
            key_prefix = make_key_prefix();
        else
            key_prefix.clear();

        diskann::StorageConfig cfg;

        if (k == BackendKind::Local)
        {
            scratch_dir = make_scratch_dir();
            cfg.mounts.push_back(diskann::parse_mount_spec("^=file://" + scratch_dir));
        }
        else if (k == BackendKind::S3)
        {
            // Everything goes to S3 via a catch-all mount. The unique
            // key_prefix is baked into the logical paths themselves
            // (e.g. "e2e_42_1/index/...").
            std::string bucket = minio_helpers::get_env("S3_BUCKET", "diskann-test");
            cfg.mounts.push_back(diskann::parse_mount_spec("^=s3://" + bucket));
            add_s3_conn(cfg);
        }
        else // Mixed
        {
            // Input data (<key_prefix>data/...) → S3;
            // everything else (<key_prefix>index/...) → local FS.
            scratch_dir = make_scratch_dir();
            std::string bucket = minio_helpers::get_env("S3_BUCKET", "diskann-test");
            cfg.mounts.push_back(diskann::parse_mount_spec("^" + key_prefix + "data/=s3://" + bucket));
            cfg.mounts.push_back(diskann::parse_mount_spec("^" + key_prefix + "=file://" + scratch_dir));
            add_s3_conn(cfg);
        }

        diskann::init_global_storage_backend(cfg);
    }

    bool should_skip() const
    {
        if (kind == BackendKind::Local)
            return false;
        return !g_minio_ready;
    }

    // Logical index path prefix: relative to the backend's base (local_root /
    // S3 bucket). Each build step writes into its own sub-directory under it
    // (e.g. `<prefix>/train_codec/`), wired together via index_artifacts_t.
    std::string index_path_prefix() const { return key_prefix + "index"; }

    // Logical data directory (base/query/gt files).
    std::string data_dir() const { return key_prefix + "data"; }

private:
    static std::string make_scratch_dir()
    {
        std::string base = "/tmp/diskann_e2e_" + std::to_string(std::rand());
        // The name is deterministic (std::rand() without srand), so a prior
        // crashed run may have left stale files. Clean slate.
        std::error_code ec;
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);
        return base;
    }

    // Unique per-process, per-test-case key prefix for S3 objects.
    // Combines PID (uniqueness across program runs) with a monotonic counter
    // (uniqueness within a single run).
    static std::string make_key_prefix()
    {
        static int counter = 0;
        return "e2e_" + std::to_string(getpid()) + "_" + std::to_string(++counter) + "/";
    }

    static void add_s3_conn(diskann::StorageConfig &cfg)
    {
        cfg.s3_endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);
        cfg.s3_region = "us-east-1";
        cfg.s3_access_key = "minioadmin";
        cfg.s3_secret_key = "minioadmin";
        cfg.local_cache_dir = "/tmp/diskann_e2e_cache";
        cfg.local_tmp_dir = "/tmp";
    }
};

// ===========================================================================
// Reusable building blocks
// ===========================================================================

namespace diskann_e2e {

/// Resolve the sift_uint8 dataset directory. The SIFT e2e test is opt-in:
/// it only runs when DISKANN_SIFT_UINT8_DIR is explicitly set (no probing),
/// so by default the synthetic test is used instead. Returns "" if not set.
std::string resolve_data_dir()
{
    if (const char *env = std::getenv("DISKANN_SIFT_UINT8_DIR"); env && *env)
        return env;
    return "";
}

/// Paths to the four dataset files that make up the sift_uint8 bundle.
struct DatasetPaths
{
    std::string train_file;
    std::string base_file;
    std::string query_file;
    std::string gt_file;
};

/// Resolve the sift_uint8 dataset file paths for the given base point count.
///
/// The repo ships two ground-truth files:
///   - `gt.ibin`        computed over the full 1M-point base
///   - `gt-100k.ibin`   computed over the first 100k points
/// Pick whichever matches `base_limit` (0 == all points -> gt.ibin).
DatasetPaths resolve_dataset(const std::string &data_dir, size_t base_limit = 0)
{
    std::string gt_file = data_dir + "/gt.ibin";
    if (base_limit == 100000 && fs::exists(data_dir + "/gt-100k.ibin"))
        gt_file = data_dir + "/gt-100k.ibin";
    return DatasetPaths{
        data_dir + "/train.u8bin",
        data_dir + "/base.u8bin",
        data_dir + "/test.u8bin",
        gt_file,
    };
}

// ---------------------------------------------------------------------------
// Synthetic dataset generation
// ---------------------------------------------------------------------------
//
// To avoid shipping the SIFT dataset in the repo, the default e2e test
// generates a small synthetic uint8 dataset on the fly with a *fixed* seed so
// that recall numbers are reproducible across runs and machines. The dataset
// is written to a scratch directory in the standard fbin/ibin formats and then
// fed through the exact same build+search pipeline as the SIFT test.

/// Parameters controlling synthetic dataset generation.
///
/// The data is *clustered* (not uniform) so that meaningful nearest-neighbour
/// structure exists for the graph index to exploit: a set of random cluster
/// centers is drawn, then each base/query vector is a center plus Gaussian
/// noise. With a fixed seed this is fully reproducible.
struct SyntheticDatasetConfig
{
    size_t base_num = 100000;     ///< number of base (and train) vectors
    size_t dim = 128;             ///< vector dimensionality
    size_t query_num = 1000;      ///< number of query vectors
    size_t gt_k = 100;            ///< ground-truth neighbours per query
    size_t num_clusters = 1000;   ///< number of cluster centers
    double cluster_sigma = 20.0;  ///< per-dim Gaussian noise std-dev around a center
    uint64_t seed = 0x5EED1234ULL; ///< fixed seed for reproducibility
};

/// Generate a synthetic clustered uint8 dataset into `dir`:
///   - `<dir>/train.u8bin`  (copy of base)
///   - `<dir>/base.u8bin`
///   - `<dir>/test.u8bin`   (queries)
///   - `<dir>/gt.ibin`      (brute-force L2 ground truth, ids only)
///
/// `num_clusters` random centers are drawn uniformly from [0,255]^dim. Each
/// base/query vector is a randomly chosen center plus per-dim Gaussian noise
/// (sigma=`cluster_sigma`), clamped to [0,255]. This yields well-separated
/// clusters so nearest-neighbour recall is meaningful and stable. Ground truth
/// is computed with faiss::knn_L2sqr (which requires float inputs, so the
/// uint8 data is cast on the fly).
void generate_synthetic_dataset(const std::string &dir, const SyntheticDatasetConfig &cfg = {})
{
    // NOTE: no fs::create_directories() here — save_bin() goes through the
    // storage backend which already ensures parent directories exist.  Using
    // fs::create_directories() on a logical path like "e2e_<pid>_N/data"
    // would create an empty local-directory tree in the CWD that is never
    // cleaned up.

    std::mt19937_64 rng(cfg.seed);
    std::uniform_int_distribution<int> byte_dis(0, 255);
    std::uniform_int_distribution<size_t> cluster_dis(0, cfg.num_clusters - 1);
    std::normal_distribution<double> noise_dis(0.0, cfg.cluster_sigma);

    auto gen_vector = [&](uint8_t *out) {
        // Pick a cluster center on the fly from the same RNG stream so the
        // center set is implicit and reproducible without storing it.
        size_t c = cluster_dis(rng);
        // Derive the center deterministically from (seed, c) so base and query
        // share the same center pool.
        std::mt19937_64 center_rng(cfg.seed ^ (0x9E3779B97F4A7C15ULL * (c + 1)));
        std::uniform_int_distribution<int> cdis(0, 255);
        for (size_t d = 0; d < cfg.dim; ++d)
        {
            int v = (int)std::round(cdis(center_rng) + noise_dis(rng));
            out[d] = (uint8_t)std::max(0, std::min(255, v));
        }
    };

    // --- base / train ------------------------------------------------------
    std::vector<uint8_t> base(cfg.base_num * cfg.dim);
    for (size_t i = 0; i < cfg.base_num; ++i)
        gen_vector(base.data() + i * cfg.dim);

    // queries
    std::vector<uint8_t> query(cfg.query_num * cfg.dim);
    for (size_t i = 0; i < cfg.query_num; ++i)
        gen_vector(query.data() + i * cfg.dim);

    // --- ground truth via faiss::knn_L2sqr (float only) -------------------
    auto float_base = std::make_unique<float[]>(cfg.base_num * cfg.dim);
    auto float_query = std::make_unique<float[]>(cfg.query_num * cfg.dim);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)(cfg.base_num * cfg.dim); ++i)
        float_base[i] = static_cast<float>(base[i]);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)(cfg.query_num * cfg.dim); ++i)
        float_query[i] = static_cast<float>(query[i]);

    std::vector<float> dist(cfg.gt_k * cfg.query_num);
    std::vector<int64_t> idxs(cfg.gt_k * cfg.query_num);
    faiss::knn_L2sqr(float_query.get(), float_base.get(), cfg.dim, cfg.query_num, cfg.base_num, cfg.gt_k, dist.data(),
                     idxs.data());

    // faiss returns nearest-first; convert ids to uint32_t for the ibin format.
    std::vector<uint32_t> gt_ids(cfg.gt_k * cfg.query_num);
    for (size_t i = 0; i < gt_ids.size(); ++i)
        gt_ids[i] = (uint32_t)idxs[i];

    // --- write files -------------------------------------------------------
    diskann::save_bin<uint8_t>(dir + "/train.u8bin", base.data(), cfg.base_num, cfg.dim);
    diskann::save_bin<uint8_t>(dir + "/base.u8bin", base.data(), cfg.base_num, cfg.dim);
    diskann::save_bin<uint8_t>(dir + "/test.u8bin", query.data(), cfg.query_num, cfg.dim);
    diskann::save_bin<uint32_t>(dir + "/gt.ibin", gt_ids.data(), cfg.query_num, cfg.gt_k);
}

/// Resolve dataset paths for a synthetic dataset generated into `dir`.
DatasetPaths resolve_synthetic_dataset(const std::string &dir)
{
    return DatasetPaths{
        dir + "/train.u8bin",
        dir + "/base.u8bin",
        dir + "/test.u8bin",
        dir + "/gt.ibin",
    };
}

/// Build the 9-token parameter string consumed by build_disk_index, matching
/// the layout produced by apps/build_disk_index.cpp:
///   R L B M T disk_PQ append_reorder_data build_PQ QD
std::string build_params(uint32_t R, uint32_t L, float B, float M, uint32_t T, uint32_t disk_PQ, bool append_reorder,
                         uint32_t build_PQ, uint32_t QD)
{
    return std::to_string(R) + " " + std::to_string(L) + " " + std::to_string(B) + " " + std::to_string(M) + " " +
           std::to_string(T) + " " + std::to_string(disk_PQ) + " " + (append_reorder ? "1" : "0") + " " +
           std::to_string(build_PQ) + " " + std::to_string(QD);
}

/// Tunables for the build pipeline. Defaults mirror the CLI commands in the
/// project notes (R=64/L=100 for codec training, R=32/L=50 for the graph,
/// R=32/L=100 for the disk layout, QD=16, 100k train sample, 100k base).
struct BuildConfig
{
    float B = 0.003f;
    float M = 540.0f;
    uint32_t T = 4;

    size_t train_limit = 100000; ///< PQ codec training sample size.
    size_t base_limit = 100000;  ///< Number of base points to index (0 = all).

    // codec step params
    uint32_t codec_R = 64;
    uint32_t codec_L = 100;
    uint32_t codec_QD = 16;

    // graph build params
    uint32_t graph_R = 32;
    uint32_t graph_L = 50;

    // disk layout params (R reused from graph_R)
    uint32_t disk_layout_L = 100;

    // starters
    uint32_t create_n_starters = 1500; ///< number of starter centroids to train

    // Optional faiss factory string (e.g. "PQ16x8") for the codec
    // train/encode steps. When non-empty, the codec path uses
    // faiss_generate_mcq_data instead of the built-in PQ trainer.
    std::string faiss_index;

    // When true, build_disk_pipeline replaces the one-shot [4/6] build_graph
    // step with the three-phase partitioned build (WM_PARTITION_INIT ->
    // WM_PARTITION_BUILD_INDEX per shard -> WM_PARTITION_MERGE). Useful when
    // the indexing RAM budget (M) is too small to hold the full graph, and to
    // exercise the partitioned-build path end to end.
    bool partitioned = false;

    // Optional graph-locality block assignment. "none" keeps identity layout.
    std::string block_assigning_algo = "none";
    uint32_t block_assigning_clust_topk = 1;
    uint32_t block_size = 4096;

    // Experimental graph-only + mandatory full-vector file layout.
    bool separate_graph_vector_data = false;
    uint32_t vector_block_size = 4096;

    // Optional independent codec for disk-resident reranking payloads.
    std::string disk_vector_faiss_index;
    size_t disk_vector_trainset_size = 0;
    size_t disk_vector_encode_batch_bytes = 1024 * 1024;

    diskann::partition_shard_data_reader_t partition_shard_data_reader =
        diskann::partition_shard_data_reader_t::async;
    uint32_t partition_shard_data_reader_parallelism = 512;
};

/// Convenience wrapper around diskann::build_disk_index<uint8_t>.
/// `artifacts.base_path` supplies the data file path.
int build_step(const diskann::index_artifacts_t &artifacts, const std::string &params,
               diskann::DiskannBuildWorkMode work_mode, size_t points_limit,
               uint32_t num_threads, uint32_t create_n_starters = 0, const std::string &faiss_index = "",
               uint32_t partition_num = 0, bool separate_graph_vector_data = false,
               uint32_t vector_block_size = 4096, const std::string &block_assigning_algo = "none",
               uint32_t block_assigning_clust_topk = 1, uint32_t create_base_topk_assignment = 0,
               uint32_t block_size = 4096,
               diskann::partition_shard_data_reader_t partition_shard_data_reader =
                   diskann::partition_shard_data_reader_t::async,
               uint32_t partition_shard_data_reader_parallelism = 512,
               const std::string &disk_vector_faiss_index = "",
               size_t disk_vector_trainset_size = 0,
               size_t disk_vector_encode_batch_bytes = 1024 * 1024)
{
    diskann::defaults::init_block_size(block_size);

    diskann::disk_builder_extra_opts_t opts;
    opts.work_mode = work_mode;
    opts.base_points_limit = points_limit;
    opts.create_n_starters = create_n_starters;
    opts.faiss_index = faiss_index;
    opts.partition_num = partition_num;
    opts.separate_graph_vector_data = separate_graph_vector_data;
    opts.vector_block_size = vector_block_size;
    opts.block_assigning_algo = block_assigning_algo;
    opts.block_assigning_clust_topk = block_assigning_clust_topk;
    opts.create_base_topk_assignment = create_base_topk_assignment;
    opts.partition_shard_data_reader = partition_shard_data_reader;
    opts.partition_shard_data_reader_parallelism = partition_shard_data_reader_parallelism;
    opts.disk_vector_faiss_index = disk_vector_faiss_index;
    opts.disk_vector_trainset_size = disk_vector_trainset_size;
    opts.disk_vector_encode_batch_bytes = disk_vector_encode_batch_bytes;

    omp_set_num_threads((int)num_threads);

    return diskann::build_disk_index<uint8_t>(artifacts, params.c_str(), diskann::Metric::L2,
                                              /*use_opq=*/false, /*use_filters=*/false, /*label_file=*/"",
                                              /*universal_label=*/"", /*filter_threshold=*/0, opts, /*Lf=*/0);
}

/// Step 1: train the PQ codec, producing `<out>/..._pq_pivots.bin`.
/// `artifacts.base_path` supplies the training data file.
int run_train_codec(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.codec_R, cfg.codec_L, cfg.B, cfg.M, cfg.T, /*disk_PQ=*/0, false,
                                      /*build_PQ=*/0, cfg.codec_QD);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_TRAIN_CODEC, cfg.train_limit,
                      cfg.T, /*create_n_starters=*/0, cfg.faiss_index);
}

/// Step 2: train starter centroids, producing `<out>/..._starters.bin`.
/// `artifacts.base_path` supplies the training data file.
int run_train_disk_codec(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.graph_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_TRAIN_DISK_CODEC,
                      cfg.base_limit, cfg.T, 0, "", 0, false, 4096, "none", 1, 0,
                      cfg.block_size, cfg.partition_shard_data_reader,
                      cfg.partition_shard_data_reader_parallelism, cfg.disk_vector_faiss_index,
                      cfg.disk_vector_trainset_size, cfg.disk_vector_encode_batch_bytes);
}

int run_train_starters(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    // R/L default to 64/100 (matching the CLI which doesn't pass -R/-L for
    // this mode); they're unused by train_starters but required by the
    // 9-token params string.
    std::string params = build_params(cfg.codec_R, cfg.codec_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_TRAIN_STARTERS, cfg.train_limit,
                      cfg.T, cfg.create_n_starters);
}

/// Step 3: encode `base_path` with the codebook from step 1, producing
/// `<out>/..._pq_compressed.bin`. The codebook is read from
/// `artifacts.resolve(train_codec)` (an earlier train_codec step's output).
int run_encode_base(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.codec_R, cfg.codec_L, cfg.B, cfg.M, cfg.T, 0, false, 0, cfg.codec_QD);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_ENCODE_BASE, cfg.base_limit,
                      cfg.T, /*create_n_starters=*/0, cfg.faiss_index);
}

/// Step 4: build the in-memory Vamana graph, producing `<out>/..._mem.index`
/// (plus medoids/centroids).
int run_build_graph(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.graph_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_BUILD_GRAPH, cfg.base_limit,
                      cfg.T);
}

// ---------------------------------------------------------------------------
// Partitioned build (replaces step 4 when BuildConfig::partitioned is set).
//
// The partitioned path splits the base set into RAM-fitting shards, builds a
// low-degree Vamana graph per shard, then merges them into the same
// `<index_prefix>_mem.index` that the one-shot build would have produced.
// The three sub-steps map to the WM_PARTITION_* work modes (always OR'd with
// WM_BUILD_GRAPH, which is the umbrella flag that routes the call through
// build_merged_vamana_index's partition branch).
//
// The number of shards is decided by partition_with_ram_budget() during INIT
// and re-derived afterwards via diskann::count_partitions() (a backend-aware
// probe of the `<prefix>_subshard-<i>_ids_uint32.bin` files), so the caller
// does not need to know it up front. This is the same helper the production
// build_merged_vamana_index uses internally for BUILD_INDEX and MERGE.
// ---------------------------------------------------------------------------

/// Step 4a: partition the base set, producing shard id-map files and
/// centroids under the build_graph prefix.
int run_partition_init(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.graph_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params,
                      diskann::DiskannBuildWorkMode(diskann::DiskannBuildWorkMode::WM_BUILD_GRAPH |
                                                    diskann::DiskannBuildWorkMode::WM_PARTITION_INIT),
                      cfg.base_limit, cfg.T);
}

/// Step 4b: build the Vamana index for a single shard `partition_num`.
int run_partition_build_index(const diskann::index_artifacts_t &artifacts,
                              const BuildConfig &cfg, uint32_t partition_num)
{
    std::string params = build_params(cfg.graph_R, cfg.graph_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params,
                      diskann::DiskannBuildWorkMode(diskann::DiskannBuildWorkMode::WM_BUILD_GRAPH |
                                                    diskann::DiskannBuildWorkMode::WM_PARTITION_BUILD_INDEX),
                      cfg.base_limit, cfg.T, /*create_n_starters=*/0, /*faiss_index=*/"", partition_num,
                      /*separate_graph_vector_data=*/false, /*vector_block_size=*/4096,
                      /*block_assigning_algo=*/"none", /*block_assigning_clust_topk=*/1,
                      /*create_base_topk_assignment=*/0, /*block_size=*/4096,
                      cfg.partition_shard_data_reader, cfg.partition_shard_data_reader_parallelism);
}

/// Step 4c: merge the per-shard indices, producing `<out>/..._mem.index`.
int run_partition_merge(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.graph_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params,
                      diskann::DiskannBuildWorkMode(diskann::DiskannBuildWorkMode::WM_BUILD_GRAPH |
                                                    diskann::DiskannBuildWorkMode::WM_PARTITION_MERGE),
                      cfg.base_limit, cfg.T);
}

/// Step 5: assign base points to starter centroids, producing the starter
/// graph `<out>/..._starters.bin_graph.bin`. Reads build_graph (from build_graph)
/// and starter vecs (from train_starters).
int run_assign_starters(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    // R must match the graph R so starter graph degree is consistent.
    std::string params = build_params(cfg.graph_R, cfg.codec_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_ASSIGN_STARTERS,
                      cfg.base_limit, cfg.T, cfg.create_n_starters);
}

/// Optional step: assign every base point to its nearest starter centers.
int run_assign_base_points_to_centers(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.disk_layout_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_ASSIGN_BASE_POINTS_TO_CENTERS,
                      cfg.base_limit, cfg.T, /*create_n_starters=*/0, /*faiss_index=*/"", /*partition_num=*/0,
                      /*separate_graph_vector_data=*/false, /*vector_block_size=*/4096,
                      cfg.block_assigning_algo, cfg.block_assigning_clust_topk,
                      cfg.block_assigning_clust_topk + 1, cfg.block_size);
}

/// Optional step: assign points to graph-locality blocks. The generated maps
/// are consumed by both layout creation and search.
int run_assign_points_to_blocks(const diskann::index_artifacts_t &artifacts, const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.disk_layout_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    return build_step(artifacts, params, diskann::DiskannBuildWorkMode::WM_ASSIGN_POINTS_TO_BLOCKS,
                      cfg.base_limit, cfg.T, /*create_n_starters=*/0, /*faiss_index=*/"", /*partition_num=*/0,
                      cfg.separate_graph_vector_data, cfg.vector_block_size, cfg.block_assigning_algo,
                      cfg.block_assigning_clust_topk, /*create_base_topk_assignment=*/0, cfg.block_size,
                      cfg.partition_shard_data_reader, cfg.partition_shard_data_reader_parallelism,
                      cfg.disk_vector_faiss_index, cfg.disk_vector_trainset_size,
                      cfg.disk_vector_encode_batch_bytes);
}

/// Final step: create the on-disk layout, producing `<out>/..._disk.index`.
/// Reads build_graph (from build_graph) and optional block maps.
int run_create_disc_layout(const diskann::index_artifacts_t &artifacts,
                           const BuildConfig &cfg)
{
    std::string params = build_params(cfg.graph_R, cfg.disk_layout_L, cfg.B, cfg.M, cfg.T, 0, false, 0, 0);
    auto mode = diskann::DiskannBuildWorkMode::WM_CREATE_DISC_LAYOUT;
    if (!cfg.disk_vector_faiss_index.empty())
        mode = diskann::DiskannBuildWorkMode(mode | diskann::DiskannBuildWorkMode::WM_ENCODE_DISK_BASE);
    return build_step(artifacts, params, mode, cfg.base_limit, cfg.T,
                      /*create_n_starters=*/0, /*faiss_index=*/"", /*partition_num=*/0,
                      cfg.separate_graph_vector_data, cfg.vector_block_size, cfg.block_assigning_algo,
                      cfg.block_assigning_clust_topk, /*create_base_topk_assignment=*/0, cfg.block_size,
                      cfg.partition_shard_data_reader, cfg.partition_shard_data_reader_parallelism,
                      cfg.disk_vector_faiss_index, cfg.disk_vector_trainset_size,
                      cfg.disk_vector_encode_batch_bytes);
}

/// Run the six required build steps and optional block-assignment step,
/// asserting each succeeds and produces its expected output file. Each step writes into its own sub-directory under
/// `work_prefix` (mirroring the per-step cache dirs of the bash pipeline) and
/// downstream steps wire their inputs to the upstream dirs via
/// index_artifacts_t::set_input — the exact mechanism the S3 backend needs
/// (no symlinks, no co-located files).
void build_disk_pipeline(const DatasetPaths &paths, const std::string &work_prefix, const BuildConfig &cfg)
{
    // Per-step output dirs (relative to the backend's base_location).
    std::string train_codec_dir = work_prefix + "/train_codec";
    std::string train_disk_codec_dir = work_prefix + "/train_disk_codec";
    std::string train_starters_dir = work_prefix + "/train_starters";
    std::string encode_base_dir = work_prefix + "/encode_base";
    std::string build_graph_dir = work_prefix + "/build_graph";
    std::string assign_starters_dir = work_prefix + "/assign_starters";
    std::string assign_base_points_to_centers_dir = work_prefix + "/assign_base_points_to_centers";
    std::string assign_points_to_blocks_dir = work_prefix + "/assign_points_to_blocks";
    std::string create_disc_layout_dir = work_prefix + "/create_disc_layout";
    // Partitioned build: each stage writes to its own directory.
    std::string partition_init_dir = work_prefix + "/partition_init";
    std::string partition_build_index_dir = work_prefix + "/partition_build_index";
    std::string partition_merge_dir = work_prefix + "/partition_merge";

    BOOST_TEST_MESSAGE("[1/6] train_codec");
    {
        diskann::index_artifacts_t a;
        a.output_prefix = train_codec_dir;
        a.base_path = paths.train_file;
        BOOST_TEST(run_train_codec(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(a.resolve(diskann::Artifact::train_codec) + "_pq_pivots.bin"));
    }

    if (!cfg.disk_vector_faiss_index.empty())
    {
        BOOST_TEST_MESSAGE("train_disk_codec");
        diskann::index_artifacts_t a;
        a.output_prefix = train_disk_codec_dir;
        a.base_path = paths.base_file;
        BOOST_TEST(run_train_disk_codec(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(diskann::disk_vector_codec_path(train_disk_codec_dir)));
        BOOST_TEST(diskann::file_exists(diskann::disk_vector_codec_meta_path(train_disk_codec_dir)));
    }

    BOOST_TEST_MESSAGE("[2/6] train_starters");
    {
        diskann::index_artifacts_t a;
        a.output_prefix = train_starters_dir;
        a.base_path = paths.train_file;
        BOOST_TEST(run_train_starters(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(a.resolve(diskann::Artifact::train_starters) + "_starters.bin"));
    }

    BOOST_TEST_MESSAGE("[3/6] encode_base");
    {
        diskann::index_artifacts_t a;
        a.output_prefix = encode_base_dir;
        a.base_path = paths.base_file;
        a.set_input(diskann::Artifact::train_codec, train_codec_dir); // read codebook from step 1
        BOOST_TEST(run_encode_base(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(a.resolve(diskann::Artifact::encode_base) + "_pq_compressed.bin"));
    }

    // The mem index is produced by partition_merge (partitioned) or
    // build_graph (non-partitioned). Use resolve_mem_index() to probe
    // the correct artifact.
    diskann::index_artifacts_t check_graph_a;

    BOOST_TEST_MESSAGE("[4/6] build_graph");
    {
        diskann::index_artifacts_t a;
        a.output_prefix = build_graph_dir;
        a.base_path = paths.base_file;
        if (cfg.partitioned)
        {
            // Partitioned build: INIT -> per-shard BUILD_INDEX -> MERGE.
            // Each stage writes to its own directory resolved via artifacts:
            //
            // INIT reads from train_codec, writes to partition_init.
            // BUILD_INDEX reads shard ids from INIT, writes to partition_build_index.
            // MERGE reads shard indices from BUILD_INDEX and centroids from INIT,
            // writes to partition_merge.

            // Step 4a: INIT
            {
                diskann::index_artifacts_t init_a;
                init_a.output_prefix = partition_init_dir;
                init_a.base_path = paths.base_file;
                init_a.set_input(diskann::Artifact::train_codec, work_prefix + "/train_codec");
                BOOST_TEST(run_partition_init(init_a, cfg) == 0);
            }
            // INIT produces shard data (_subshard-*_ids_uint32.bin) under its own prefix.
            size_t num_parts = diskann::count_partitions(partition_init_dir);
            BOOST_TEST_MESSAGE("    partition_init produced " << num_parts << " shards");
            BOOST_TEST(num_parts > 0);

            // Step 4b: BUILD_INDEX for each shard
            for (size_t p = 0; p < num_parts; ++p)
            {
                BOOST_TEST_MESSAGE("    [4/6] partition_build_index shard " << (p + 1) << "/" << num_parts);
                diskann::index_artifacts_t build_a;
                // Each shard build writes to its own artifact prefix.
                build_a.output_prefix = partition_build_index_dir + std::to_string(p);
                build_a.base_path = paths.base_file;
                // Read shard ids from INIT
                build_a.set_input(diskann::Artifact::partition_init, partition_init_dir);
                BOOST_TEST(run_partition_build_index(build_a, cfg, (uint32_t)p) == 0);
                BOOST_TEST(!diskann::file_exists(partition_build_index_dir + std::to_string(p) + "_subshard-" +
                                                 std::to_string(p) + "_mem.index.data"));
            }

            // Step 4c: MERGE
            {
                diskann::index_artifacts_t merge_a;
                merge_a.output_prefix = partition_merge_dir;
                merge_a.base_path = paths.base_file;
                // Read shard indices from BUILD_INDEX and centroids from INIT
                merge_a.set_input(diskann::Artifact::partition_init, partition_init_dir);
                for (size_t p = 0; p < num_parts; ++p)
                    merge_a.set_input(diskann::Artifact::partition_build_index, p,
                                      partition_build_index_dir + std::to_string(p));
                BOOST_TEST(run_partition_merge(merge_a, cfg) == 0);
                check_graph_a.set_input(diskann::Artifact::partition_merge, partition_merge_dir);
            }

            // After merge, the per-shard temp files should have been deleted.
            // MERGE owns both medoids and centroids: the centroids file moved
            // from INIT to the partition_merge prefix.
            BOOST_TEST(diskann::file_exists(partition_merge_dir + "_medoids.bin"));
            BOOST_TEST(diskann::file_exists(partition_merge_dir + "_centroids.bin"));
            BOOST_TEST(!diskann::file_exists(partition_init_dir + "_centroids.bin"));
            for (size_t p = 0; p < num_parts; ++p)
            {
                BOOST_TEST(!diskann::file_exists(partition_init_dir + "_subshard-" + std::to_string(p) +
                                                 "_ids_uint32.bin"));
                BOOST_TEST(!diskann::file_exists(partition_build_index_dir + std::to_string(p) + "_subshard-" +
                                                 std::to_string(p) + "_mem.index"));
            }
        }
        else
        {
            BOOST_TEST(run_build_graph(a, cfg) == 0);
            check_graph_a.set_input(diskann::Artifact::build_graph, build_graph_dir);
        }
        BOOST_TEST(diskann::file_exists(check_graph_a.resolve_mem_index()));
        BOOST_TEST(!diskann::file_exists(check_graph_a.resolve_mem_index() + ".data"));
    }

    BOOST_TEST_MESSAGE("[5/6] assign_starters");
    {
        diskann::index_artifacts_t a;
        a.output_prefix = assign_starters_dir;
        a.base_path = paths.base_file;
        // The mem index comes from partition_merge (partitioned) or build_graph (non-partitioned).
        if (cfg.partitioned)
            a.set_input(diskann::Artifact::partition_merge, partition_merge_dir);
        else
            a.set_input(diskann::Artifact::build_graph, build_graph_dir);   // read graph from step 4
        a.set_input(diskann::Artifact::train_starters, train_starters_dir); // read starter vecs from step 2
        BOOST_TEST(run_assign_starters(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(a.resolve(diskann::Artifact::assign_starters) + "_starters.bin_graph.bin"));
    }

    const bool needs_center_assignments =
        cfg.block_assigning_algo == "clust" || cfg.block_assigning_algo == "nns_max_clust";
    if (needs_center_assignments)
    {
        BOOST_TEST_MESSAGE("[6/8] assign_base_points_to_centers");
        diskann::index_artifacts_t a;
        a.output_prefix = assign_base_points_to_centers_dir;
        a.base_path = paths.base_file;
        a.set_input(diskann::Artifact::train_starters, train_starters_dir);
        BOOST_TEST(run_assign_base_points_to_centers(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(
            a.resolve(diskann::Artifact::assign_base_points_to_centers) + "_starters.bin_assignments.ibin"));
    }

    if (cfg.block_assigning_algo != "none")
    {
        BOOST_TEST_MESSAGE((needs_center_assignments ? "[7/8] assign_points_to_blocks"
                                                     : "[6/7] assign_points_to_blocks"));
        diskann::index_artifacts_t a;
        a.output_prefix = assign_points_to_blocks_dir;
        a.base_path = paths.base_file;
        if (cfg.partitioned)
            a.set_input(diskann::Artifact::partition_merge, partition_merge_dir);
        else
            a.set_input(diskann::Artifact::build_graph, build_graph_dir);
        a.set_input(diskann::Artifact::train_starters, train_starters_dir);
        if (!cfg.disk_vector_faiss_index.empty())
            a.set_input(diskann::Artifact::train_disk_codec, train_disk_codec_dir);
        if (needs_center_assignments)
            a.set_input(diskann::Artifact::assign_base_points_to_centers, assign_base_points_to_centers_dir);
        BOOST_TEST(run_assign_points_to_blocks(a, cfg) == 0);
        BOOST_TEST(diskann::file_exists(assign_points_to_blocks_dir + "_idx2block_map.ibin"));
        BOOST_TEST(diskann::file_exists(assign_points_to_blocks_dir + "_block2idx_map.ibin"));
    }

    BOOST_TEST_MESSAGE((cfg.block_assigning_algo == "none" ? "[6/6] create_disc_layout"
                        : (needs_center_assignments ? "[8/8] create_disc_layout" : "[7/7] create_disc_layout")));
    {
        diskann::index_artifacts_t a;
        a.output_prefix = create_disc_layout_dir;
        a.base_path = paths.base_file;
        // The mem index comes from partition_merge (partitioned) or build_graph (non-partitioned).
        if (cfg.partitioned)
            a.set_input(diskann::Artifact::partition_merge, partition_merge_dir);
        else
            a.set_input(diskann::Artifact::build_graph, build_graph_dir);   // read graph from step 4
        if (cfg.block_assigning_algo != "none")
            a.set_input(diskann::Artifact::assign_points_to_blocks, assign_points_to_blocks_dir);
        if (!cfg.disk_vector_faiss_index.empty())
            a.set_input(diskann::Artifact::train_disk_codec, train_disk_codec_dir);
        BOOST_TEST(run_create_disc_layout(a, cfg) == 0);
        const std::string disk_index = a.resolve(diskann::Artifact::create_disc_layout) + "_disk.index";
        BOOST_TEST(diskann::file_exists(disk_index));
        if (!cfg.disk_vector_faiss_index.empty())
        {
            BOOST_TEST(diskann::file_exists(diskann::disk_layout_codec_path(create_disc_layout_dir)));
            BOOST_TEST(diskann::file_exists(diskann::disk_layout_codec_meta_path(create_disc_layout_dir)));
        }
        if (cfg.block_assigning_algo != "none" && !cfg.separate_graph_vector_data)
        {
            // These compatibility copies are emitted only by the combined
            // create_disk_layout overload that consumes blocks_mapping_t.
            BOOST_TEST(diskann::file_exists(disk_index + "_idx2block_map.ibin"));
            BOOST_TEST(diskann::file_exists(disk_index + "_block2idx_map.ibin"));
        }
        if (cfg.separate_graph_vector_data)
            BOOST_TEST(diskann::file_exists(diskann::separate_vector_path(disk_index)));

        if (cfg.partitioned)
        {
            // CREATE_DISC_LAYOUT owns medoids and centroids: both copied from
            // partition_merge to the create_disc_layout prefix.
            BOOST_TEST(diskann::file_exists(create_disc_layout_dir + "_medoids.bin"));
            BOOST_TEST(diskann::file_exists(create_disc_layout_dir + "_centroids.bin"));
            BOOST_TEST(diskann::file_exists(partition_merge_dir + "_medoids.bin"));
            BOOST_TEST(diskann::file_exists(partition_merge_dir + "_centroids.bin"));
        }

        // The in-memory graph data sidecar is never created for disk builds;
        // the tags sidecar is removed after create_disc_layout.
        std::string mem_prefix = a.resolve_mem_index();
        // BOOST_TEST(!diskann::file_exists(mem_prefix));
        BOOST_TEST(!diskann::file_exists(mem_prefix + ".data"));
        BOOST_TEST(!diskann::file_exists(mem_prefix + ".tags"));
    }
}

/// Tunables for the search driver.
struct SearchConfig
{
    uint32_t K = 10;
    uint32_t beamwidth = 2;
    uint32_t num_threads = 4;
    std::vector<uint32_t> Lvec = {10, 20, 30, 40, 50};
    uint32_t num_nodes_to_cache = 0; ///< matches --num_nodes_to_cache.
    uint32_t batch_size = 1;        ///< batched search (BatchedSearch path; >1 needs faiss index)
    uint32_t starters_topk = 0;     ///< starter vectors top-k
    std::string async_vector_candidate_policy = "expanded_only";
    uint32_t async_io_queue_depth = 32;
    bool async_monolithic_io = true;
    bool use_all_cached_orig_vecs = false;
};

/// Per-L search measurement.
struct SearchMeasurement
{
    uint32_t L = 0;
    double recall = 0.0;       ///< percentage in [0, 100]
    double qps = 0.0;          ///< queries per second
    double mean_latency_us = 0.0; ///< mean per-query latency in microseconds
    uint32_t max_vector_inflight = 0;
    uint64_t graph_ios = 0;
    uint64_t vector_ios = 0;
    uint64_t graph_hops = 0;
    uint64_t distance_comparisons = 0;
    stage_stats_t stages;
    async_scheduler_stats_t async_scheduler;
    std::vector<uint64_t> ids;
    std::vector<float> dists;
};

/// Result of a search sweep over `Lvec`.
struct SearchResult
{
    std::vector<SearchMeasurement> measurements;
};

/// Build the artifact routing table for the search driver, pointing each
/// logical artifact at the per-step build directory that produced it. Mirrors
/// the wiring a bash pipeline / S3 orchestrator would pass via `--input_prefix`.
/// Also sets the data-artifact paths (query_prefix, gt_path, base_path).
diskann::index_artifacts_t search_artifacts(const std::string &work_prefix, const DatasetPaths &paths)
{
    diskann::index_artifacts_t a;
    a.output_prefix = work_prefix;
    a.set_input(diskann::Artifact::train_codec, work_prefix + "/train_codec");
    a.set_input(diskann::Artifact::train_starters, work_prefix + "/train_starters");
    a.set_input(diskann::Artifact::encode_base, work_prefix + "/encode_base");
    a.set_input(diskann::Artifact::assign_starters, work_prefix + "/assign_starters");
    a.set_input(diskann::Artifact::assign_points_to_blocks, work_prefix + "/assign_points_to_blocks");
    a.set_input(diskann::Artifact::create_disc_layout, work_prefix + "/create_disc_layout");
    a.base_path = paths.base_file;
    a.gt_path = paths.gt_file;
    a.query_path = paths.query_file;
    return a;
}

/// Run the search sweep over `cfg.Lvec`, computing recall against
/// `artifacts.gt_path`. Uses DiskIndexSearcher (the same class the
/// search_disk_index app uses) with batched search + starters enabled.
/// `artifacts` routes each index artifact (train_codec, encode_base, create_disc_layout,
/// train_starters, assign_starters, partition_init, partition_build_index, partition_merge) to the build step that
/// produced it, and carries the query_path / gt_path / base_path data paths.
SearchResult run_search(const diskann::index_artifacts_t &artifacts, const SearchConfig &cfg)
{
    SearchResult result;

    search_disk_extra_opts extra_opts;
    extra_opts.batch_size = cfg.batch_size;
    extra_opts.starters_topk = cfg.starters_topk;
    extra_opts.enable_starters = true;
    extra_opts.async_vector_candidate_policy = cfg.async_vector_candidate_policy;
    extra_opts.async_io_queue_depth = cfg.async_io_queue_depth;
    extra_opts.async_monolithic_io = cfg.async_monolithic_io;
    extra_opts.use_all_cached_orig_vecs = cfg.use_all_cached_orig_vecs;

    using Searcher = DiskIndexSearcher<uint8_t, uint8_t, uint32_t>;
    Searcher searcher(diskann::Metric::L2, artifacts, cfg.num_threads, cfg.num_nodes_to_cache,
                      extra_opts);

    size_t query_num = searcher.query_num();

    BOOST_TEST_MESSAGE("Search results (K=" << cfg.K << ", beamwidth=" << cfg.beamwidth
                                            << ", batch_size=" << cfg.batch_size
                                            << ", starters_topk=" << cfg.starters_topk << "):");
    BOOST_TEST_MESSAGE(std::setw(6) << "L" << std::setw(16) << "Recall@" + std::to_string(cfg.K));

    for (uint32_t L : cfg.Lvec)
    {
        if (L < cfg.K)
            continue;

        std::vector<uint64_t> res_ids_64((size_t)cfg.K * query_num);
        std::vector<float> res_dists((size_t)cfg.K * query_num);
        search_result_t sr =
            searcher.search(cfg.K, L, /*SL=*/0, cfg.beamwidth, /*use_reorder_data=*/false, res_ids_64, res_dists);

        SearchMeasurement m;
        m.L = L;
        m.recall = sr.recall;
        m.qps = sr.qps;
        m.mean_latency_us = sr.mean_latency;
        m.max_vector_inflight = sr.max_vector_inflight;
        m.graph_ios = sr.graph_ios;
        m.vector_ios = sr.vector_ios;
        m.graph_hops = sr.graph_hops;
        m.distance_comparisons = sr.distance_comparisons;
        m.stages = sr.stages;
        m.async_scheduler = sr.async_scheduler;
        m.ids = std::move(res_ids_64);
        m.dists = std::move(res_dists);
        result.measurements.push_back(std::move(m));

        BOOST_TEST_MESSAGE("  " << std::setw(4) << L << std::setw(16) << std::fixed << std::setprecision(2) << sr.recall
                                << "   (qps=" << std::setprecision(1) << sr.qps << ")");
    }

    return result;
}

/// Assert that recall is (weakly) monotonically increasing in L and that the
/// first/last measurements clear the given floors (percentages in [0,100]).
void check_recall(const SearchResult &res, double min_first, double min_last)
{
    BOOST_TEST(!res.measurements.empty(), "no search results were collected");
    if (res.measurements.empty())
        return;

    BOOST_TEST(res.measurements.front().recall >= min_first,
               "recall@L=" << res.measurements.front().L << " too low: " << res.measurements.front().recall << "%");
    BOOST_TEST(res.measurements.back().recall >= min_last,
               "recall@L=" << res.measurements.back().L << " too low: " << res.measurements.back().recall << "%");

    for (size_t i = 1; i < res.measurements.size(); ++i)
    {
        BOOST_TEST(res.measurements[i].recall >= res.measurements[i - 1].recall - 1e-9,
                   "recall decreased from L=" << res.measurements[i - 1].L << " (" << res.measurements[i - 1].recall
                                              << "%) to L=" << res.measurements[i].L << " ("
                                              << res.measurements[i].recall << "%)");
    }
}

} // namespace diskann_e2e

// ===========================================================================
// Test suite
// ===========================================================================

BOOST_AUTO_TEST_SUITE(DiskIndexE2E_tests)

using namespace diskann_e2e;

// ---------------------------------------------------------------------------
// Full build + search pipeline on a synthetic dataset generated on the fly.
//
// This is the default e2e test: it does not require any external data. A small
// uint8 dataset (100k base / 1k queries, 128-dim) is generated with a fixed
// seed into a scratch directory, then run through the full pipeline:
//   1. build_disk_index --work_mode train_codec
//   2. build_disk_index --work_mode train_starters
//   3. build_disk_index --work_mode encode_base
//   4. build_disk_index --work_mode build_graph
//   5. build_disk_index --work_mode assign_starters
//   6. build_disk_index --work_mode create_disc_layout
//   7. search_disk_index -K 10 -L 10 20 30 40 50 -W 2 --batch_size 64 --starters_topk 3
//
// Because the seed is fixed the recall numbers are reproducible; the assertion
// floors are set with margin below the empirically observed values.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(DiskIndexE2EFixture, test_build_and_search_synthetic, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (MinIO not available)"); return; }

    // Generate the synthetic dataset into a sub-directory of the scratch dir.
    std::string data_dir = this->data_dir();
    SyntheticDatasetConfig dcfg;
    BOOST_TEST_MESSAGE("Generating synthetic dataset into " << data_dir << " (base=" << dcfg.base_num
                                                             << ", dim=" << dcfg.dim << ", queries="
                                                             << dcfg.query_num << ", seed=0x" << std::hex
                                                             << dcfg.seed << std::dec << ")");
    generate_synthetic_dataset(data_dir, dcfg);

    auto paths = resolve_synthetic_dataset(data_dir);
    const std::string index_prefix = index_path_prefix();

    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num; // train on the full synthetic base
    BOOST_TEST_MESSAGE("Using scratch dir: " << scratch_dir);

    build_disk_pipeline(paths, index_prefix, bcfg);

    SearchConfig scfg;
    SearchResult res = run_search(search_artifacts(index_prefix, paths), scfg);

    // Floors set just below the empirically observed stable recall values
    // (reproducible thanks to the fixed seed). The dataset is clustered
    // synthetic uint8 data, so absolute recall is lower than SIFT but stable
    // across runs (~13.4%@L=10 .. ~63.3%@L=50, variance <1.5pp); these floors
    // catch regressions without being flaky.
    check_recall(res, /*min_first=*/10.0, /*min_last=*/60.0);
}

// ---------------------------------------------------------------------------
// Build + search with a faiss codec (PQ16x8) and starters enabled at search.
//
// This variant exercises two features that the default synthetic test does
// not:
//   1. disk_builder_extra_opts_t::faiss_index = "PQ16x8"  -> the codec is
//      trained by faiss (faiss_generate_mcq_data) instead of the built-in PQ
//      trainer, and the compressed vectors are produced by faiss too.
//   2. search_disk_extra_opts::starters_topk = 3 with batch_size = 64 -> the
//      batched search path actually consumes starter centroids as entry
//      points (the default synthetic test uses batch_size=1 and no starters).
//
// The dataset is the same fixed-seed synthetic uint8 set, so the recall is
// reproducible. PQ16x8 is a coarser quantizer than the built-in codec (which
// uses QD=16 chunks of 256 centers each, i.e. effectively PQ16x8 too, so the
// recall is comparable). If starters regress the search, this test is the
// place that will surface it; the recall floor is set with margin below the
// empirically observed values.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(DiskIndexE2EFixture, test_build_and_search_synthetic_faiss_pq_and_starters, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (MinIO not available)"); return; }

    std::string data_dir = this->data_dir();
    SyntheticDatasetConfig dcfg;
    BOOST_TEST_MESSAGE("Generating synthetic dataset into " << data_dir << " (base=" << dcfg.base_num
                                                             << ", dim=" << dcfg.dim << ", queries="
                                                             << dcfg.query_num << ", seed=0x" << std::hex
                                                             << dcfg.seed << std::dec << ")");
    generate_synthetic_dataset(data_dir, dcfg);

    auto paths = resolve_synthetic_dataset(data_dir);
    const std::string index_prefix = index_path_prefix();

    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num; // train on the full synthetic base
    bcfg.faiss_index = "PQ16x8";
    BOOST_TEST_MESSAGE("Using scratch dir: " << scratch_dir);
    BOOST_TEST_MESSAGE("Using faiss codec: " << bcfg.faiss_index);

    build_disk_pipeline(paths, index_prefix, bcfg);

    SearchConfig scfg;
    scfg.batch_size = 64;
    scfg.starters_topk = 3;
    SearchResult res = run_search(search_artifacts(index_prefix, paths), scfg);

    // Floors set with margin below the empirically observed stable recall
    // values for the faiss PQ16x8 codec + starters@3/batch=64 search path on
    // CPU (no GPU required: starters are computed with faiss::knn_L2sqr when
    // precompute_on_gpu is false). Observed: ~17.4%@L=10 .. ~65.7%@L=50,
    // reproducible thanks to the fixed seed; see the default synthetic test
    // above for the rationale on the floors.
    check_recall(res, /*min_first=*/14.0, /*min_last=*/62.0);

    // Compare the schedulers using the same small-batch FAISS kernel and
    // synchronous traversal, independent of async I/O completion ordering.
    using Searcher = DiskIndexSearcher<uint8_t, uint8_t, uint32_t>;
    const auto artifacts = search_artifacts(index_prefix, paths);
    const auto L = scfg.Lvec.front();
    search_disk_extra_opts opts;
    opts.batch_size = 3;
    opts.query_num = 37;
    opts.starters_topk = scfg.starters_topk;
    opts.async_monolithic_io = false;
    opts.run_stats_csv = "collect"; // enable per-query distributions
    opts.warmup_seconds = 0;
    opts.warmup_min_queries = 9; // multiple passes with the same slot pool
    std::vector<uint64_t> expected_ids;
    std::vector<float> expected_dists;
    {
        Searcher reference(diskann::Metric::L2, artifacts, scfg.num_threads, 0, opts);
        reference.search(scfg.K, L, 0, scfg.beamwidth, false, expected_ids, expected_dists);
    }

    // Exercise singleton pickup, contention for one buffer and overlapping
    // buffers. Compare by original query ID, not by submission order.
    opts.batch_mode = "adaptive";
    for (auto [workers, slots] : {std::pair{1u, 1u}, std::pair{4u, 1u}, std::pair{4u, 3u}})
    {
        opts.precomp_slots = slots;
        Searcher searcher(diskann::Metric::L2, artifacts, workers, 0, opts);
        searcher.warmup(scfg.K, L, 0, scfg.beamwidth, false, {});
        std::vector<uint64_t> ids;
        std::vector<float> dists;
        auto run = searcher.search(scfg.K, L, 0, scfg.beamwidth, false, ids, dists);
        BOOST_REQUIRE_EQUAL(ids.size(), opts.query_num * scfg.K);
        BOOST_CHECK_EQUAL_COLLECTIONS(ids.begin(), ids.end(), expected_ids.begin(), expected_ids.end());
        BOOST_CHECK_EQUAL_COLLECTIONS(dists.begin(), dists.end(), expected_dists.begin(), expected_dists.end());
        const auto &p = run.pipeline;
        BOOST_TEST(p.queries == opts.query_num);
        BOOST_TEST(p.peak_occupied_slots > 0u);
        BOOST_TEST(p.peak_occupied_slots <= slots);
        BOOST_TEST(p.max_batch_size() <= std::min(workers, opts.batch_size));
        uint64_t batches = 0, queries = 0;
        for (auto [size, count] : p.batch_size_histogram)
        {
            batches += count;
            queries += size * count;
        }
        BOOST_TEST(batches == p.batches);
        BOOST_TEST(queries == p.queries);
        if (workers == 1)
            BOOST_TEST(p.batches == opts.query_num);
        BOOST_TEST(run.per_query.total_latency_us.count == opts.query_num);
        BOOST_TEST(run.per_query.batch_precompute_us.mean > 0);
        BOOST_TEST(run.stages.query_prepare_work_us >= p.batch_latency_us);
        BOOST_TEST(run.mean_latency >= p.per_query(p.slot_wait_us + p.queue_us + p.batch_latency_us));
    }
}

// ---------------------------------------------------------------------------
// Partitioned build + search on the synthetic dataset.
//
// Same dataset as the default synthetic test, but the in-memory graph is
// built with the partitioned pipeline: a tiny indexing RAM budget
// (--build_DRAM_budget / cfg.M = 0.1 GB) forces the base set to be split
// into RAM-fitting shards, a low-degree Vamana graph is built per shard, and
// the shards are merged into the final _mem.index. The build_disk_pipeline
// replaces the one-shot [4/6] build_graph step with:
//   4a. WM_PARTITION_INIT              -> shard id-map files
//   4b. WM_PARTITION_BUILD_INDEX (loop over partition_num=0..N-1)
//   4c. WM_PARTITION_MERGE             -> <prefix>_mem.index
//
// The shard count N is not known up front; it is re-derived after INIT via
// diskann::count_partitions(), a backend-aware probe (file_exists) of the
// `<prefix>_subshard-<i>_ids_uint32.bin` files, so the same logic works over
// the local FS and over S3 — the same helper the production
// build_merged_vamana_index uses for its BUILD_INDEX/MERGE phases.
//
// Recall is expected to be slightly lower than the one-shot build because
// shards are built with reduced degree (2R/3) and then merged, so the floors
// are set a little below the default synthetic test (10/60).
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(DiskIndexE2EFixture, test_build_and_search_synthetic_partitioned, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (MinIO not available)"); return; }

    std::string data_dir = this->data_dir();
    SyntheticDatasetConfig dcfg;
    BOOST_TEST_MESSAGE("Generating synthetic dataset into " << data_dir << " (base=" << dcfg.base_num
                                                             << ", dim=" << dcfg.dim << ", queries="
                                                             << dcfg.query_num << ", seed=0x" << std::hex
                                                             << dcfg.seed << std::dec << ")");
    generate_synthetic_dataset(data_dir, dcfg);

    auto paths = resolve_synthetic_dataset(data_dir);
    const std::string index_prefix = index_path_prefix();

    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num; // train on the full synthetic base
    bcfg.M = 0.1f;        // tiny indexing RAM budget -> partitioned build
    bcfg.partitioned = true;
    // Exercise the threaded pread reader locally and the asynchronous reader
    // against remote-backed inputs in the same end-to-end test.
    if (bk == BackendKind::Local)
    {
        bcfg.partition_shard_data_reader = diskann::partition_shard_data_reader_t::pread;
        bcfg.partition_shard_data_reader_parallelism = 2;
    }
    BOOST_TEST_MESSAGE("Using scratch dir: " << scratch_dir);
    BOOST_TEST_MESSAGE("Partitioned build with indexing RAM budget M=" << bcfg.M << " GB");

    build_disk_pipeline(paths, index_prefix, bcfg);

    SearchConfig scfg;
    SearchResult res = run_search(search_artifacts(index_prefix, paths), scfg);

    // Floors set with margin below the empirically observed stable recall for
    // the partitioned build. Shards are built at reduced degree (2R/3) and
    // merged, so recall is a bit lower than the one-shot synthetic build
    // (~13.4%@L=10 .. ~63.3%@L=50); these floors catch regressions without
    // being flaky. Reproducible thanks to the fixed seed.
    check_recall(res, /*min_first=*/10.0, /*min_last=*/60.0);
}

// ---------------------------------------------------------------------------
// Combined layout with graph-locality block mapping enabled.
//
// This is local-only and intentionally small. It exercises the complete
// WM_ASSIGN_POINTS_TO_BLOCKS -> mapped WM_CREATE_DISC_LAYOUT -> mapped search
// path, including parallel construction of the mapped combined layout.
// ---------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(test_build_and_search_synthetic_blocks_mapping, DiskIndexE2EFixture)
{
    setup(BackendKind::Local);

    std::string data_dir = this->data_dir();
    SyntheticDatasetConfig dcfg;
    dcfg.base_num = 4000;
    dcfg.query_num = 40;
    dcfg.dim = 32;
    dcfg.gt_k = 20;
    dcfg.num_clusters = 100;
    generate_synthetic_dataset(data_dir, dcfg);

    const auto paths = resolve_synthetic_dataset(data_dir);
    const std::string index_prefix = index_path_prefix();
    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num;
    bcfg.graph_R = 16;
    bcfg.graph_L = 32;
    bcfg.disk_layout_L = 32;
    bcfg.create_n_starters = 100;
    bcfg.block_assigning_algo = "nns_max_clust";
    bcfg.block_size = 8192;
    // Force repeated slot completion/refill cycles in the streaming gather.
    bcfg.partition_shard_data_reader_parallelism = 2;

    build_disk_pipeline(paths, index_prefix, bcfg);

    SearchConfig scfg;
    scfg.K = 10;
    scfg.Lvec = {10, 20, 32};
    scfg.beamwidth = 2;
    scfg.num_threads = bcfg.T;
    const SearchResult result = run_search(search_artifacts(index_prefix, paths), scfg);
    check_recall(result, /*min_first=*/80.0, /*min_last=*/99.0);
}

// ---------------------------------------------------------------------------
// Raw combined records that span more than one disk block.
//
// Layout creation is shared with the optional disk-vector encoding path. Keep
// the uncompressed high-dimensional case covered so adding a codec cannot
// regress the established multi-sector record format.
// ---------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(test_build_and_search_raw_vectors_larger_than_block, DiskIndexE2EFixture)
{
    setup(BackendKind::Local);

    SyntheticDatasetConfig dcfg;
    dcfg.base_num = 300;
    dcfg.query_num = 8;
    dcfg.dim = 4200; // A raw uint8 vector alone is larger than the 4 KiB block.
    dcfg.gt_k = 10;
    dcfg.num_clusters = 20;
    generate_synthetic_dataset(data_dir(), dcfg);

    const auto paths = resolve_synthetic_dataset(data_dir());
    const std::string index_prefix = index_path_prefix();
    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num;
    bcfg.T = 2;
    bcfg.graph_R = 8;
    bcfg.graph_L = 16;
    bcfg.disk_layout_L = 16;
    bcfg.block_size = 4096;

    // Only the traversal-codec, graph, and layout stages are relevant here.
    // Omitting starter training also makes the test exercise the medoid entry
    // point used by a minimal production pipeline.
    {
        diskann::index_artifacts_t artifacts;
        artifacts.output_prefix = index_prefix + "/train_codec";
        artifacts.base_path = paths.train_file;
        BOOST_REQUIRE(run_train_codec(artifacts, bcfg) == 0);
    }
    {
        diskann::index_artifacts_t artifacts;
        artifacts.output_prefix = index_prefix + "/encode_base";
        artifacts.base_path = paths.base_file;
        artifacts.set_input(diskann::Artifact::train_codec, index_prefix + "/train_codec");
        BOOST_REQUIRE(run_encode_base(artifacts, bcfg) == 0);
    }
    {
        diskann::index_artifacts_t artifacts;
        artifacts.output_prefix = index_prefix + "/build_graph";
        artifacts.base_path = paths.base_file;
        BOOST_REQUIRE(run_build_graph(artifacts, bcfg) == 0);
    }
    {
        diskann::index_artifacts_t artifacts;
        artifacts.output_prefix = index_prefix + "/create_disc_layout";
        artifacts.base_path = paths.base_file;
        artifacts.set_input(diskann::Artifact::build_graph, index_prefix + "/build_graph");
        BOOST_REQUIRE(run_create_disc_layout(artifacts, bcfg) == 0);
    }

    const std::string disk_index = index_prefix + "/create_disc_layout_disk.index";
    std::unique_ptr<uint64_t[]> metadata;
    size_t metadata_fields = 0;
    size_t metadata_columns = 0;
    diskann::load_bin<uint64_t>(disk_index, metadata, metadata_fields, metadata_columns);
    BOOST_REQUIRE(metadata_fields >= 11u);
    BOOST_REQUIRE_EQUAL(metadata_columns, 1u);
    const uint64_t max_node_len = metadata[4];
    const uint64_t nodes_per_sector = metadata[5];
    BOOST_TEST(max_node_len > bcfg.block_size);
    BOOST_TEST(nodes_per_sector == 0u);
    const uint64_t sectors_per_node = DIV_ROUND_UP(max_node_len, bcfg.block_size);
    BOOST_TEST(get_file_size(disk_index) ==
               (1 + dcfg.base_num * sectors_per_node) * bcfg.block_size);

    SearchConfig scfg;
    scfg.K = 5;
    scfg.Lvec = {16};
    scfg.beamwidth = 2;
    scfg.num_threads = bcfg.T;
    const SearchResult result = run_search(search_artifacts(index_prefix, paths), scfg);
    BOOST_REQUIRE_EQUAL(result.measurements.size(), 1u);
    const SearchMeasurement &measurement = result.measurements.front();
    BOOST_REQUIRE_EQUAL(measurement.ids.size(), dcfg.query_num * scfg.K);
    BOOST_REQUIRE_EQUAL(measurement.dists.size(), measurement.ids.size());

    // Raw disk reranking must still read the complete multi-sector vector and
    // return its exact L2 distance, not bytes from the following record.
    std::unique_ptr<uint8_t[]> base;
    std::unique_ptr<uint8_t[]> queries;
    size_t base_num = 0, base_dim = 0, query_num = 0, query_dim = 0;
    diskann::load_bin<uint8_t>(paths.base_file, base, base_num, base_dim);
    diskann::load_bin<uint8_t>(paths.query_file, queries, query_num, query_dim);
    BOOST_REQUIRE_EQUAL(base_num, dcfg.base_num);
    BOOST_REQUIRE_EQUAL(base_dim, dcfg.dim);
    BOOST_REQUIRE_EQUAL(query_num, dcfg.query_num);
    BOOST_REQUIRE_EQUAL(query_dim, dcfg.dim);
    for (size_t query = 0; query < query_num; ++query)
    {
        for (size_t rank = 0; rank < scfg.K; ++rank)
        {
            const size_t result_offset = query * scfg.K + rank;
            const uint64_t id = measurement.ids[result_offset];
            BOOST_REQUIRE(id < base_num);
            float expected = 0.0f;
            for (size_t dim = 0; dim < base_dim; ++dim)
            {
                const float delta = static_cast<float>(queries[query * query_dim + dim]) -
                                    static_cast<float>(base[id * base_dim + dim]);
                expected += delta * delta;
            }
            BOOST_TEST(measurement.dists[result_offset] == expected,
                       boost::test_tools::tolerance(1e-5f));
        }
    }
}

// ---------------------------------------------------------------------------
// Experimental separate graph/vector layout.
//
// Keep this local-only: the test targets the Linux O_DIRECT/io_uring runtime,
// while S3 materialization is covered by the backend tests. The dimensions
// intentionally pack many vectors into one 4 KiB vector block, exercising
// per-query vector-block coalescing during graph traversal.
// ---------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(test_build_and_search_synthetic_separate_graph_vectors, DiskIndexE2EFixture)
{
#ifdef _WINDOWS
    BOOST_TEST_MESSAGE("skipped (separate graph/vector search requires Linux)");
#else
    setup(BackendKind::Local);

    std::string data_dir = this->data_dir();
    SyntheticDatasetConfig dcfg;
    dcfg.base_num = 4000;
    dcfg.query_num = 40;
    dcfg.dim = 32;
    dcfg.gt_k = 20;
    dcfg.num_clusters = 100;
    generate_synthetic_dataset(data_dir, dcfg);

    const auto paths = resolve_synthetic_dataset(data_dir);
    const std::string index_prefix = index_path_prefix();
    BuildConfig bcfg;
    bcfg.base_limit = dcfg.base_num;
    bcfg.train_limit = dcfg.base_num;
    bcfg.graph_R = 16;
    bcfg.graph_L = 32;
    bcfg.disk_layout_L = 32;
    bcfg.create_n_starters = 100;
    bcfg.separate_graph_vector_data = true;
    bcfg.vector_block_size = 4096;
    // Exercise mapped separate-layout construction, including the bounded
    // streaming gather used instead of random access through an fbin mmap.
    bcfg.block_assigning_algo = "nns_max_clust";

    build_disk_pipeline(paths, index_prefix, bcfg);

    // Exercise the distinct identity-order overload as well. It intentionally
    // keeps sequential mmap access and does not consume position maps.
    BuildConfig identity_bcfg = bcfg;
    identity_bcfg.block_assigning_algo = "none";
    diskann::index_artifacts_t identity_layout;
    identity_layout.output_prefix = index_prefix + "/identity_separate_layout";
    identity_layout.base_path = paths.base_file;
    identity_layout.set_input(diskann::Artifact::build_graph, index_prefix + "/build_graph");
    BOOST_REQUIRE(run_create_disc_layout(identity_layout, identity_bcfg) == 0);
    BOOST_TEST(diskann::file_exists(
        diskann::separate_vector_path(identity_layout.output_prefix + "_disk.index")));

    // Produce a combined layout from the identical graph so expanded-only
    // semantics can be checked across the two asynchronous search paths.
    BuildConfig legacy_bcfg = bcfg;
    legacy_bcfg.separate_graph_vector_data = false;
    legacy_bcfg.block_assigning_algo = "none";
    diskann::index_artifacts_t legacy_layout;
    legacy_layout.output_prefix = index_prefix + "/legacy_layout";
    legacy_layout.base_path = paths.base_file;
    legacy_layout.set_input(diskann::Artifact::build_graph, index_prefix + "/build_graph");
    BOOST_REQUIRE(run_create_disc_layout(legacy_layout, legacy_bcfg) == 0);

    auto artifacts = search_artifacts(index_prefix, paths);
    // base_path is the combined-layout full-vector/reorder source and is
    // intentionally forbidden for the separate layout.
    artifacts.base_path.clear();

    const std::string graph_path = artifacts.resolve(diskann::Artifact::create_disc_layout) + "_disk.index";
    const std::string vector_path = diskann::separate_vector_path(graph_path);
    BOOST_TEST(diskann::file_exists(graph_path));
    BOOST_TEST(diskann::file_exists(vector_path));

    auto graph_resolved = diskann::resolve_storage(graph_path);
    const std::string graph_local = graph_resolved.backend.ensure_local(graph_resolved.path);
    std::ifstream metadata_stream(graph_local, std::ios::binary);
    BOOST_REQUIRE(metadata_stream.good());
    BOOST_TEST(diskann::is_separate_disk_layout(metadata_stream));
    const auto metadata = diskann::read_separate_disk_layout_metadata(metadata_stream);
    BOOST_TEST(metadata.point_count == dcfg.base_num);
    BOOST_TEST(metadata.data_dim == dcfg.dim);
    BOOST_TEST(metadata.vector_block_size == bcfg.vector_block_size);
    BOOST_TEST(metadata.vectors_per_block > 1u);

    SearchConfig scfg;
    scfg.K = 10;
    scfg.Lvec = {10, 20, 32};
    scfg.beamwidth = 2;
    scfg.num_threads = 2;
    scfg.async_io_queue_depth = 16;
    scfg.async_vector_candidate_policy = "expanded_only";

    try
    {
        const SearchResult expanded = run_search(artifacts, scfg);
        check_recall(expanded, /*min_first=*/80.0, /*min_last=*/99.0);
        BOOST_REQUIRE(!expanded.measurements.empty());
        for (const auto &m : expanded.measurements)
        {
            BOOST_TEST(m.max_vector_inflight > 0u);
            BOOST_TEST(m.graph_ios > 0u);
            BOOST_TEST(m.vector_ios > 0u);
            BOOST_TEST(m.async_scheduler.graph_requests == m.graph_ios);
            BOOST_TEST(m.async_scheduler.graph_completions_reaped == m.graph_ios);
            BOOST_TEST(m.async_scheduler.graph_completion_rounds > 0u);
            BOOST_TEST(m.async_scheduler.vector_requests == m.vector_ios);
            BOOST_TEST(m.async_scheduler.graph_service_us_total > 0.0);
            BOOST_TEST(m.async_scheduler.vector_service_us_total > 0.0);
        }
        // graph_block_all adds exact-rerank candidates from fetched graph blocks.
        // Graph and vector reads share a completion-driven I/O queue, so the
        // additional vector reads can change graph completion order. Validate
        // search quality independently: traversal counters are not deterministic
        // across policies (or even across repeated searches).
        SearchConfig all_cfg = scfg;
        all_cfg.async_vector_candidate_policy = "graph_block_all";
        const SearchResult all = run_search(artifacts, all_cfg);
        BOOST_REQUIRE_EQUAL(all.measurements.size(), expanded.measurements.size());
        check_recall(all, /*min_first=*/80.0, /*min_last=*/99.0);
        for (size_t i = 0; i < expanded.measurements.size(); ++i)
        {
            BOOST_TEST(all.measurements[i].L == expanded.measurements[i].L);
            BOOST_TEST(all.measurements[i].graph_hops > 0u);
            BOOST_TEST(all.measurements[i].graph_ios > 0u);
            BOOST_TEST(all.measurements[i].distance_comparisons > 0u);
        }

        // A queue depth of four is intentionally unlike the default. A second
        // index instance proves the normal (batch_size=1) CLI path propagates
        // this setting into each worker I/O context.
        SearchConfig constrained_cfg = scfg;
        constrained_cfg.Lvec = {32};
        constrained_cfg.async_io_queue_depth = 4;
        const SearchResult constrained = run_search(artifacts, constrained_cfg);
        BOOST_REQUIRE_EQUAL(constrained.measurements.size(), 1u);
        BOOST_TEST(constrained.measurements.front().max_vector_inflight > 0u);
        BOOST_TEST(constrained.measurements.front().ids == expanded.measurements.back().ids,
                   "scheduler settings changed exact search results");
        BOOST_REQUIRE_EQUAL(constrained.measurements.front().dists.size(), expanded.measurements.back().dists.size());
        for (size_t i = 0; i < constrained.measurements.front().dists.size(); ++i)
            BOOST_TEST(constrained.measurements.front().dists[i] == expanded.measurements.back().dists[i],
                       boost::test_tools::tolerance(1e-6f));

        SearchConfig all_vectors_cfg = constrained_cfg;
        all_vectors_cfg.use_all_cached_orig_vecs = true;
        const SearchResult all_vectors = run_search(artifacts, all_vectors_cfg);
        BOOST_REQUIRE_EQUAL(all_vectors.measurements.size(), 1u);
        check_recall(all_vectors, /*min_first=*/99.0, /*min_last=*/99.0);

        auto legacy_artifacts = search_artifacts(index_prefix, paths);
        legacy_artifacts.set_input(diskann::Artifact::create_disc_layout, legacy_layout.output_prefix);
        // The comparison layout is identity-ordered and must not inherit the
        // mapped separate layout's position maps from search_artifacts().
        legacy_artifacts.input_prefix[static_cast<size_t>(diskann::Artifact::assign_points_to_blocks)].clear();
        const SearchResult legacy = run_search(legacy_artifacts, constrained_cfg);
        BOOST_REQUIRE_EQUAL(legacy.measurements.size(), 1u);
        BOOST_TEST(legacy.measurements.front().ids == expanded.measurements.back().ids,
                   "expanded_only results differ from combined-layout exact results");
        // Physical graph packing differs, so I/O/cache counters need not be
        // identical; both paths must nevertheless traverse and produce the
        // same exact top-k result.
        BOOST_TEST(legacy.measurements.front().graph_hops > 0u);
        BOOST_TEST(legacy.measurements.front().graph_ios > 0u);
        BOOST_TEST(legacy.measurements.front().distance_comparisons > 0u);
        const auto &async_scheduler = legacy.measurements.front().async_scheduler;
        BOOST_TEST(async_scheduler.graph_completion_rounds > 0u);
        BOOST_TEST(async_scheduler.graph_completions_reaped == async_scheduler.graph_requests);
        BOOST_REQUIRE_EQUAL(legacy.measurements.front().dists.size(), expanded.measurements.back().dists.size());
        for (size_t i = 0; i < legacy.measurements.front().dists.size(); ++i)
            BOOST_TEST(legacy.measurements.front().dists[i] == expanded.measurements.back().dists[i],
                       boost::test_tools::tolerance(1e-6f));
    }
    catch (const std::exception &error)
    {
        // Some CI/container kernels disable io_uring even when liburing is
        // present. Report that explicitly rather than exercising a sync path.
        if (std::string(error.what()).find("io_uring_queue_init") != std::string::npos)
        {
            BOOST_TEST_MESSAGE("skipped (kernel/container disables io_uring): " << error.what());
            return;
        }
        throw;
    }
#endif
}

// ---------------------------------------------------------------------------
// Faiss-compressed disk-vector reranking. This covers codec sidecar loading,
// native query-to-code distances, byte-oriented caches, and both physical
// layouts. Encoding is fused into layout creation.
// ---------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(test_search_faiss_compressed_disk_vectors, DiskIndexE2EFixture)
{
#ifdef _WINDOWS
    BOOST_TEST_MESSAGE("skipped (separate graph/vector search requires Linux)");
#else
    setup(BackendKind::Local);
    SyntheticDatasetConfig dcfg;
    dcfg.base_num = 2000;
    dcfg.query_num = 20;
    dcfg.dim = 24;
    dcfg.gt_k = 10;
    dcfg.num_clusters = 50;
    generate_synthetic_dataset(data_dir(), dcfg);
    const auto paths = resolve_synthetic_dataset(data_dir());

    for (bool separate : {false, true})
    {
        const std::string prefix = index_path_prefix() +
            (separate ? "_compressed_separate" : "_compressed_combined");
        BuildConfig bcfg;
        bcfg.base_limit = dcfg.base_num;
        bcfg.train_limit = dcfg.base_num;
        bcfg.graph_R = 12;
        bcfg.graph_L = 24;
        bcfg.disk_layout_L = 24;
        bcfg.create_n_starters = 50;
        bcfg.disk_vector_faiss_index = "SQ4";
        bcfg.disk_vector_trainset_size = dcfg.base_num;
        // Force multiple fused gather/encode batches so the double-buffered
        // overlap path is covered by the end-to-end output/recall checks.
        bcfg.disk_vector_encode_batch_bytes = 8 * 1024;
        bcfg.separate_graph_vector_data = separate;
        build_disk_pipeline(paths, prefix, bcfg);

        BOOST_TEST(!diskann::file_exists(
            diskann::disk_encoded_vector_path(prefix + "/create_disc_layout")));

        auto artifacts = search_artifacts(prefix, paths);
        if (separate) artifacts.base_path.clear();
        SearchConfig scfg;
        scfg.K = 5;
        scfg.Lvec = {24};
        scfg.beamwidth = 2;
        scfg.num_threads = 2;
        scfg.num_nodes_to_cache = 32;
        scfg.async_io_queue_depth = 16;
        const SearchResult result = run_search(artifacts, scfg);
        BOOST_REQUIRE_EQUAL(result.measurements.size(), 1u);
        BOOST_REQUIRE_EQUAL(result.measurements.front().dists.size(), dcfg.query_num * scfg.K);
        for (float distance : result.measurements.front().dists)
        {
            BOOST_TEST(distance >= 0.0f);
            BOOST_TEST(distance < std::numeric_limits<float>::max());
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Optional build + search pipeline against the real SIFT-UINT8 dataset.
//
// Skipped unless DISKANN_SIFT_UINT8_DIR points at a directory containing
// base.u8bin / train.u8bin / test.u8bin / gt.ibin (and optionally gt-100k.ibin).
// Uses only the first 100k base points so it can run against the 100k ground
// truth shipped alongside the dataset.
//
// Expected recall@10 (CLI baseline, 100k base):
//   L=10 -> 63.27, L=20 -> 80.88, L=30 -> 88.70, L=40 -> 92.67, L=50 -> 95.03
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(DiskIndexE2EFixture, test_build_and_search_sift, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (MinIO not available)"); return; }

    std::string data_dir = resolve_data_dir();
    if (data_dir.empty() || !fs::exists(data_dir + "/base.u8bin"))
    {
        BOOST_TEST_MESSAGE("skipped (set DISKANN_SIFT_UINT8_DIR to enable the SIFT e2e test)");
        return;
    }
    BOOST_TEST_MESSAGE("Using SIFT dataset dir: " << data_dir);
    BOOST_TEST_MESSAGE("Using scratch dir: " << scratch_dir);

    BuildConfig bcfg;
    bcfg.base_limit = 100000; // SIFT test always uses 100k
    BOOST_TEST_MESSAGE("base_points_limit=" << bcfg.base_limit);

    auto paths = resolve_dataset(data_dir, bcfg.base_limit);
    const std::string index_prefix = index_path_prefix();

    build_disk_pipeline(paths, index_prefix, bcfg);

    SearchConfig scfg;
    SearchResult res = run_search(search_artifacts(index_prefix, paths), scfg);

    // Sanity floors (with margin below the measured CLI values: ~63%@L=10 .. ~95%@L=50).
    check_recall(res, /*min_first=*/50.0, /*min_last=*/90.0);
}

BOOST_AUTO_TEST_SUITE_END()
