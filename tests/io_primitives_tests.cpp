// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Unit tests for the I/O primitives that use global_backend() internally.
///
/// Each test runs twice via BOOST_DATA_TEST_CASE_F: once with a
/// LocalStorageBackend and once with an S3StorageBackend (when MinIO
/// is available).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

// ===========================================================================
// Backend kind enum and dataset
// ===========================================================================

enum class BackendKind { Local = 0, S3 = 1 };

static const char* backend_name(BackendKind k)
{
    return k == BackendKind::Local ? "local" : "s3";
}

// Two-element dataset: local and S3
static const BackendKind backend_dataset[] = {BackendKind::Local, BackendKind::S3};

std::ostream& operator<<(std::ostream& os, BackendKind k)
{
    return os << backend_name(k);
}

// ===========================================================================
// Fixture: sets up global_backend() before each test
// ===========================================================================

struct BackendFixture
{
    BackendKind kind = BackendKind::Local;
    std::string current_path;

    ~BackendFixture()
    {
        if (current_path.empty())
            return;

        if (kind == BackendKind::S3) {
            auto& backend = diskann::global_backend();
            if (backend.is_s3()) {
                try { backend.remove(diskann::StoragePath(current_path)); } catch (...) {}
            }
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

        diskann::reset_global_backend_for_testing();

        if (k == BackendKind::S3) {
            diskann::StorageConfig cfg;
            cfg.s3_bucket = minio_helpers::get_env("S3_BUCKET", "diskann-test");
            cfg.s3_endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);
            cfg.s3_region = "us-east-1";
            cfg.s3_access_key = "minioadmin";
            cfg.s3_secret_key = "minioadmin";
            cfg.local_cache_dir = "/tmp/diskann_io_test_cache";
            cfg.local_tmp_dir = "/tmp";
            diskann::init_global_backend(cfg);
        }
    }

    bool should_skip() const
    {
        return kind == BackendKind::S3 && !g_minio_ready;
    }

    std::string test_path(const std::string& name)
    {
        if (kind == BackendKind::S3)
            current_path = "io_tests/" + name;
        else {
            std::string dir = "/tmp/diskann_io_test_" + std::to_string(std::rand());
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

BOOST_AUTO_TEST_SUITE(IoPrimitives_tests)

// ---------------------------------------------------------------------------
// 1. file_exists
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_file_exists, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("exists.bin");

    BOOST_TEST(!file_exists(path));

    if (kind == BackendKind::S3) {
        diskann::global_backend().put_buffer(
            diskann::StoragePath(path), "hello", 5);
    } else {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write("hello", 5);
    }
    BOOST_TEST(file_exists(path));
}

// ---------------------------------------------------------------------------
// 2. save_bin / load_bin round-trip (float)
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_save_load_float, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("f32.bin");

    const size_t npts = 100, dim = 16;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 100.0f);

    size_t written = diskann::save_bin<float>(path, data.data(), npts, dim);
    BOOST_TEST(written == npts * dim * sizeof(float) + 2 * sizeof(uint32_t));

    float* loaded = nullptr;
    size_t ln, ld;
    diskann::load_bin<float>(path, loaded, ln, ld);
    BOOST_TEST(ln == npts);
    BOOST_TEST(ld == dim);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(loaded[i] == data[i]);

    delete[] loaded;
}

// ---------------------------------------------------------------------------
// 3. save_bin / load_bin round-trip (uint8_t)
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_save_load_uint8, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("u8.bin");

    const size_t npts = 50, dim = 32;
    std::vector<uint8_t> data(npts * dim);
    fill_random(data.data(), data.size());

    diskann::save_bin<uint8_t>(path, data.data(), npts, dim);

    uint8_t* loaded = nullptr;
    size_t ln, ld;
    diskann::load_bin<uint8_t>(path, loaded, ln, ld);
    BOOST_TEST(ln == npts);
    BOOST_TEST(ld == dim);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(loaded[i] == data[i]);

    delete[] loaded;
}

// ---------------------------------------------------------------------------
// 4. load_bin with limit
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_load_with_limit, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("limit.bin");

    const size_t npts = 50, dim = 4;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 10.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    float* loaded = nullptr;
    size_t ln, ld;

    // limit < npts
    diskann::load_bin<float>(path, loaded, ln, ld, 0, 10);
    BOOST_TEST(ln == 10u);
    BOOST_TEST(ld == dim);
    for (size_t i = 0; i < 10 * dim; ++i)
        BOOST_TEST(loaded[i] == data[i]);
    delete[] loaded;

    // limit == npts
    diskann::load_bin<float>(path, loaded, ln, ld, 0, npts);
    BOOST_TEST(ln == npts);
    BOOST_TEST(ld == dim);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(loaded[i] == data[i]);
    delete[] loaded;

    // limit > npts
    diskann::load_bin<float>(path, loaded, ln, ld, 0, npts + 100);
    BOOST_TEST(ln == npts);
    BOOST_TEST(ld == dim);
    delete[] loaded;
}

// ---------------------------------------------------------------------------
// 5. load_bin with offset (byte offset to a section header)
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_load_with_offset, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("offset.bin");

    // Build a multi-section file: two sections back-to-back
    const size_t npts0 = 30, dim0 = 4;
    const size_t npts1 = 20, dim1 = 4;
    std::vector<float> data0(npts0 * dim0), data1(npts1 * dim1);
    fill_random(data0.data(), data0.size(), 5.0f);
    fill_random(data1.data(), data1.size(), 8.0f);

    // Write section 0 at byte 0 via save_bin
    diskann::save_bin<float>(path, data0.data(), npts0, dim0);

    // Section 0 occupies: 8 + npts0*dim0*sizeof(float)
    {
        auto writer = diskann::global_backend().open_write(diskann::StoragePath(path));
        writer->write((char*)&npts0, 4);
        writer->write((char*)&dim0, 4);
        writer->write((char*)data0.data(), npts0 * dim0 * sizeof(float));
        writer->write((char*)&npts1, 4);
        writer->write((char*)&dim1, 4);
        writer->write((char*)data1.data(), npts1 * dim1 * sizeof(float));
    }
    

    float* loaded = nullptr;
    size_t ln, ld;

    size_t section1_byte = 8 + npts0 * dim0 * sizeof(float);
    // Load section 1 at its byte offset
    diskann::load_bin<float>(path, loaded, ln, ld, section1_byte, 0);
    BOOST_TEST(ln == npts1);
    BOOST_TEST(ld == dim1);
    for (size_t i = 0; i < npts1 * dim1; ++i)
        BOOST_TEST(loaded[i] == data1[i]);
    delete[] loaded;

    // Load section 1 with limit
    diskann::load_bin<float>(path, loaded, ln, ld, section1_byte, 5);
    BOOST_TEST(ln == 5u);
    BOOST_TEST(ld == dim1);
    for (size_t i = 0; i < 5 * dim1; ++i)
        BOOST_TEST(loaded[i] == data1[i]);
    delete[] loaded;
}

// ---------------------------------------------------------------------------
// 6. get_bin_metadata
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_get_bin_metadata, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("meta.bin");

    const size_t npts = 123, dim = 7;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 1.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    size_t rows, cols;
    diskann::get_bin_metadata(path, rows, cols);
    BOOST_TEST(rows == npts);
    BOOST_TEST(cols == dim);
}

// ---------------------------------------------------------------------------
// 7. open_cached_ifstream via fbin_file_t
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_open_cached_ifstream, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("cached.bin");

    const size_t npts = 30, dim = 8;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 5.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    diskann::fbin_file_t fbin(path, 0, 0);
    auto reader = diskann::open_cached_ifstream(fbin);

    float first_val;
    reader->read(reinterpret_cast<char*>(&first_val), sizeof(float));
    BOOST_TEST(first_val == data[0]);
}

// ---------------------------------------------------------------------------
// 8. save_data_in_base_dimensions
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_save_data_in_base_dimensions, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("aligned.bin");

    const size_t npts = 20, dim = 7, aligned_dim = 8;
    std::vector<float> data(npts * aligned_dim);
    fill_random(data.data(), npts * dim, 3.0f);
    for (size_t i = 0; i < npts; ++i)
        std::memset(data.data() + i * aligned_dim + dim, 0,
                    (aligned_dim - dim) * sizeof(float));

    diskann::save_data_in_base_dimensions(path, data.data(), npts, dim, aligned_dim);

    size_t rows, cols;
    diskann::get_bin_metadata(path, rows, cols);
    BOOST_TEST(rows == npts);
    BOOST_TEST(cols == dim);
}

// ---------------------------------------------------------------------------
// 9. load_vecs_from_data_file
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_load_vecs_from_data_file, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("vecs.bin");

    const size_t npts = 25, dim = 4;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 1.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    diskann::fbin_file_t fbin(path, 0, 0);
    auto vecs = diskann::load_vecs_from_data_file(fbin);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(vecs[i] == data[i]);
}

// ---------------------------------------------------------------------------
// 10. copy_file
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_copy_file, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string src_path = test_path("copy_src.bin");
    std::string dst_path = (kind == BackendKind::S3)
        ? "io_tests/copy_dst.bin"
        : std::filesystem::path(src_path).parent_path().string() + "/copy_dst.bin";

    const size_t npts = 50, dim = 8;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 10.0f);

    diskann::save_bin<float>(src_path, data.data(), npts, dim);

    // Copy the file
    diskann::copy_file(src_path, dst_path);

    // Verify destination exists and content matches
    BOOST_TEST(file_exists(dst_path));

    float* loaded = nullptr;
    size_t ln, ld;
    diskann::load_bin<float>(dst_path, loaded, ln, ld);
    BOOST_TEST(ln == npts);
    BOOST_TEST(ld == dim);
    for (size_t i = 0; i < npts * dim; ++i)
        BOOST_TEST(loaded[i] == data[i]);
    delete[] loaded;

    // Clean up destination
    if (kind == BackendKind::S3) {
        diskann::global_backend().remove(diskann::StoragePath(dst_path));
    } else {
        std::remove(dst_path.c_str());
    }
}

// ---------------------------------------------------------------------------
// 11. delete_file
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_delete_file, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("to_delete.bin");

    const size_t npts = 10, dim = 4;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 5.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    BOOST_TEST(file_exists(path));

    // Delete and verify gone
    delete_file(path);
    BOOST_TEST(!file_exists(path));

    // Deleting again should be a no-op (no crash)
    delete_file(path);
}

// ---------------------------------------------------------------------------
// 12. get_file_size
// ---------------------------------------------------------------------------
BOOST_DATA_TEST_CASE_F(BackendFixture, test_get_file_size, backend_dataset, bk)
{
    setup(bk);
    if (should_skip()) { BOOST_TEST_MESSAGE("skipped (no MinIO)"); return; }

    std::string path = test_path("sized.bin");

    // Non-existent file returns 0
    BOOST_TEST(get_file_size(path) == 0u);

    const size_t npts = 25, dim = 8;
    std::vector<float> data(npts * dim);
    fill_random(data.data(), data.size(), 3.0f);
    diskann::save_bin<float>(path, data.data(), npts, dim);

    // Expected size: 8-byte header + payload
    size_t expected = 2 * sizeof(uint32_t) + npts * dim * sizeof(float);
    BOOST_TEST(get_file_size(path) == expected);
}

BOOST_AUTO_TEST_SUITE_END()
