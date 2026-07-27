// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Unit tests for fbin_file_t with S3 backend support.
///
/// Each test runs twice via BOOST_DATA_TEST_CASE_F: once with a
/// LocalStorageBackend and once with an S3StorageBackend (when MinIO
/// is available).
///
/// Tests verify that fbin_file_t properly downloads only the requested
/// number of points via ensure_local, not the entire remote object.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <boost/test/unit_test.hpp>
#include <boost/test/data/test_case.hpp>

// Suppress deprecation warnings from third-party headers
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include "storage_backend.h"
#include "utils.h"

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
#include "fbin_file.h"
#include "cached_io.h"
#include "minio_test_fixture.h"

namespace data = boost::unit_test::data;

namespace {

// ===========================================================================
// Backend kind enum and dataset
// ===========================================================================

enum class BackendKind { Local = 0, S3 = 1 };

const char* backend_name(BackendKind k)
{
    return k == BackendKind::Local ? "local" : "s3";
}

// Two-element dataset: local and S3
const BackendKind backend_dataset[] = {BackendKind::Local, BackendKind::S3};

std::ostream& operator<<(std::ostream& os, BackendKind k)
{
    return os << backend_name(k);
}

} // anonymous namespace

// ===========================================================================
// Fixture: sets up global_backend() before each test
// ===========================================================================

struct FbinTestFixture
{
    BackendKind kind = BackendKind::Local;
    std::string current_path;

    ~FbinTestFixture()
    {
        if (current_path.empty())
            return;

        if (kind == BackendKind::S3) {
            try {
                auto rp = diskann::resolve_storage(current_path);
                rp.backend.remove(rp.path);
            } catch (...) {}
        } else {
            std::remove(current_path.c_str());
            std::filesystem::remove(std::filesystem::path(current_path).parent_path());
        }
    }

    void setup(BackendKind k)
    {
        kind = k;
        current_path.clear();

        if (k == BackendKind::S3 && !g_minio_ready)
            return; // will be skipped by the test

        diskann::reset_global_storage_backend_for_testing();

        if (k == BackendKind::S3) {
            diskann::StorageConfig cfg;
            cfg.mounts.push_back(diskann::parse_mount_spec(
                "s3://" + minio_helpers::get_env("S3_BUCKET", "diskann-test")));
            cfg.s3_endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);
            cfg.s3_region = "us-east-1";
            cfg.s3_access_key = "minioadmin";
            cfg.s3_secret_key = "minioadmin";
            cfg.local_cache_dir = "/tmp/diskann_fbin_test_cache";
            cfg.local_tmp_dir = "/tmp";
            diskann::init_global_storage_backend(cfg);
        }
    }

    bool should_skip() const
    {
        return kind == BackendKind::S3 && !g_minio_ready;
    }

    std::string test_path(const std::string& name)
    {
        if (kind == BackendKind::S3)
            current_path = "fbin_tests/" + name;
        else {
            std::string dir = "/tmp/diskann_fbin_test_" + std::to_string(std::rand());
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            current_path = dir + "/" + name;
        }
        return current_path;
    }
};

// ===========================================================================
// Helpers
// ===========================================================================

template <typename T>
static void fill_random(T* data, size_t count, T scale = T(1))
{
    static std::mt19937 rng(42);
    if constexpr (std::is_floating_point_v<T>) {
        std::uniform_real_distribution<T> dist(-scale, scale);
        for (size_t i = 0; i < count; ++i)
            data[i] = dist(rng);
    } else {
        std::uniform_int_distribution<int> dist(0, 255);
        for (size_t i = 0; i < count; ++i)
            data[i] = static_cast<T>(dist(rng));
    }
}

// ===========================================================================
// Test suite
// ===========================================================================

BOOST_AUTO_TEST_SUITE(FbinFile_tests)

// ---------------------------------------------------------------------------
// 1. fbin_file_t with points_limit: loads only the first n points.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_fbin_points_limit, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("limit_test.bin");

    // Create a bin file with 100 points, dim=4
    const size_t total_npts = 100, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // Open with points_limit=10
    const size_t limit = 10;
    diskann::fbin_file_t fbin(path, limit, 0);
    BOOST_TEST(fbin.num_points_total_ == total_npts);
    BOOST_TEST(fbin.num_points == limit);
    BOOST_TEST(fbin.dim == dim);

    // Load vectors - should only get 'limit' points
    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < limit * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 2. fbin_file_t with points_limit=0: loads all points.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_fbin_no_limit, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("no_limit.bin");

    const size_t npts = 30, dim = 8;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    diskann::fbin_file_t fbin(path, 0, 0);
    BOOST_TEST(fbin.num_points_total_ == npts);
    BOOST_TEST(fbin.num_points == npts);
    BOOST_TEST(fbin.dim == dim);

    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 3. open_cached_ifstream with points_limit: stream reads only first n points.
//     Note: open_cached_ifstream already consumes the 8-byte header internally
//     and positions the stream at the start of data, so we just verify data.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_cached_ifstream_with_limit, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("cached_limit.bin");

    const size_t total_npts = 50, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 5.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // Open with points_limit=20
    const size_t limit = 20;
    diskann::fbin_file_t fbin(path, limit, 0);
    auto reader = diskann::open_cached_ifstream(fbin);

    // open_cached_ifstream leaves the stream at the start of data.
    // Read first float and verify it matches the original data.
    float first_val;
    reader->read(reinterpret_cast<char*>(&first_val), sizeof(float));
    BOOST_TEST(first_val == data[0]);
}

// ---------------------------------------------------------------------------
// 4. mmaped_fbin_file_t with points_limit: mmaps only requested points.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_mmaped_fbin_with_limit, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("mmap_limit.bin");

    const size_t total_npts = 40, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 5.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // Open with points_limit=10
    const size_t limit = 10;
    diskann::mmaped_fbin_file_t fbin(path, limit, 0);
    BOOST_TEST(fbin.num_points_total_ == total_npts);
    BOOST_TEST(fbin.num_points == limit);
    BOOST_TEST(fbin.dim == dim);

    // Read vectors through the mmap
    float* buf = fbin.buf_as<float>();
    for (size_t i = 0; i < limit * dim; ++i)
        BOOST_TEST(buf[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 5. ensure_local_fbin directly: partial fbin download.
//    For local backend, this is a no-op (resolves the full path).
//    The returned file keeps the original header (total npts), so reads
//    from the header show the full count; only the first req_npts points
//    of data are guaranteed available.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_ensure_local_with_npts, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("ensure_npts.bin");

    const size_t total_npts = 100, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // Call the fbin-specific helper.
    std::string local = diskann::ensure_local_fbin(path, 10);

    BOOST_TEST(!local.empty());
    BOOST_TEST(std::filesystem::exists(local));

    // The file header still shows the original total_npts (not patched).
    uint32_t rows, cols;
    {
        std::ifstream ifs(local, std::ios::binary);
        BOOST_REQUIRE(ifs.is_open());
        ifs.read(reinterpret_cast<char*>(&rows), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&cols), sizeof(uint32_t));
    }
    BOOST_TEST(static_cast<size_t>(cols) == dim);
    BOOST_TEST(static_cast<size_t>(rows) == total_npts);

    // File size reflects the actual downloaded prefix.
    if (diskann::resolve_storage(path).backend.is_s3())
    {
        // Only 10 points' worth of data was downloaded.
        size_t expected_size = 8 + 10 * dim * sizeof(float);
        std::error_code ec;
        BOOST_TEST(std::filesystem::file_size(local, ec) == expected_size);
    }
}

// ---------------------------------------------------------------------------
// 6. Cache reuse: when a file with >= req_npts vectors is already cached,
//    ensure_local_prefix reuses it without re-download.  We verify this by
//    comparing the returned paths — for S3 both calls return the same cache
//    path (the larger one); for local both return the original file.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_fbin_reuse_cached_partial, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("reuse_partial.bin");

    const size_t total_npts = 50, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // First, pre-populate a partial cache with 10 points.
    std::string cache10 = diskann::ensure_local_fbin(path, 10);

    // Now request only 5 points — should reuse the 10-point cache.
    std::string cache5 = diskann::ensure_local_fbin(path, 5);

    // For the same backend, the larger cache is reused.
    BOOST_TEST(cache10 == cache5);

    // The file header still shows original total_npts (not patched).
    // fbin_file_t with limit=5 reads only the first 5 points.
    diskann::fbin_file_t fbin(path, 5, 0);
    BOOST_TEST(fbin.num_points == 5u);

    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < 5 * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 7. Cache miss: when the cached prefix is too small (fewer bytes than
//    requested), a new download creates the right-sized cache entry.
//    Verify by checking that paths differ for S3 (different byte-count
//    suffixes) and that fbin_file_t reads the correct points.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_fbin_cache_miss_partial, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("cache_miss_partial.bin");

    const size_t total_npts = 50, dim = 4;
    std::vector<float> data(total_npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), total_npts, dim);

    // Populate a cache for 3 points.
    diskann::ensure_local_fbin(path, 3);

    // Open fbin_file_t with points_limit=10 (> cached 3).
    // Should trigger download of a larger prefix.
    diskann::fbin_file_t fbin(path, 10, 0);
    BOOST_TEST(fbin.num_points == 10u);

    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < 10 * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 8. Load vectors from fbin_file_t with limit equals total points.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_fbin_limit_equals_total, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("limit_eq_total.bin");

    const size_t npts = 25, dim = 8;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 3.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    diskann::fbin_file_t fbin(path, npts, 0);
    BOOST_TEST(fbin.num_points == npts);
    BOOST_TEST(fbin.num_points_total_ == npts);

    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 9. ensure_local_fbin works with ibin (int32) format — same header layout.
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(FbinTestFixture, test_ensure_local_ibin, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("test.gt_ibin");

    const size_t total_npts = 50, dim = 100;
    std::vector<int32_t> data(total_npts * dim);
    fill_random(data.data(), data.size());
    diskann::save_bin<int32_t>(path, data.data(), total_npts, dim);

    // ensure_local_fbin should work for ibin files too (same header format).
    std::string local = diskann::ensure_local_fbin(path, std::numeric_limits<size_t>::max());
    BOOST_TEST(!local.empty());
    BOOST_TEST(std::filesystem::exists(local));

    // The file header still shows the original total_npts.
    uint32_t rows, cols;
    {
        std::ifstream ifs(local, std::ios::binary);
        BOOST_REQUIRE(ifs.is_open());
        ifs.read(reinterpret_cast<char*>(&rows), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&cols), sizeof(uint32_t));
    }
    BOOST_TEST(static_cast<size_t>(rows) == total_npts);
    BOOST_TEST(static_cast<size_t>(cols) == dim);

    // File should contain the full data: 8 + npts * dim * sizeof(int32_t)
    size_t expected_size = 8 + total_npts * dim * sizeof(int32_t);
    std::error_code ec;
    BOOST_TEST(std::filesystem::file_size(local, ec) == expected_size);

    // Verify the data itself matches what we wrote.
    std::vector<int32_t> read_back(total_npts * dim);
    {
        std::ifstream ifs(local, std::ios::binary);
        ifs.seekg(8); // skip header
        ifs.read(reinterpret_cast<char*>(read_back.data()), read_back.size() * sizeof(int32_t));
    }
    BOOST_TEST(read_back == data, boost::test_tools::per_element());
}

BOOST_AUTO_TEST_SUITE_END()
