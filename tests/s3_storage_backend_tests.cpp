// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Unit tests for S3StorageBackend using a MinIO instance.
///
/// The test suite starts a MinIO process once (via a global fixture) and
/// stops it after all tests complete. Each individual test creates a
/// lightweight MinioFixture that sets up the S3StorageBackend against the
/// running MinIO.
///
/// Environment variables (MinIO defaults):
///   MINIO_ENDPOINT  –  "http://127.0.0.1:<ephemeral-port>"
///   S3_BUCKET       –  "diskann-test"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <boost/test/unit_test.hpp>

#include "minio_test_fixture.h"

namespace utf = boost::unit_test;

using minio_helpers::ensure_bucket;
using minio_helpers::get_env;

// ===========================================================================
// Register the global MinIO fixture (exactly once per binary)
// ===========================================================================
BOOST_TEST_GLOBAL_FIXTURE(GlobalMinioFixture);

// ===========================================================================
// Helpers
// ===========================================================================
static std::string make_random_content(size_t size)
{
    std::vector<char> data(size);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto &b : data)
        b = static_cast<char>(dist(rng));
    return std::string(data.data(), data.size());
}

// ===========================================================================
// Precondition predicate: skip test if MinIO is not available.
// ===========================================================================
struct RequireMinio
{
    boost::test_tools::assertion_result operator()(utf::test_unit_id)
    {
        if (g_minio_ready)
            return true;
        boost::test_tools::assertion_result res(false);
        res.message() << "MinIO not available";
        return res;
    }
};

// ===========================================================================
// Test suite – MinioFixture is applied to every test case automatically.
// ===========================================================================
BOOST_FIXTURE_TEST_SUITE(S3StorageBackend_tests, MinioFixture)

// ---------------------------------------------------------------------------
// 1. exists
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_exists, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    BOOST_TEST(!b.exists(diskann::StoragePath("nonexistent/object.bin")));

    const std::string key = "exists_test.bin";
    b.put_buffer(diskann::StoragePath(key), "hello", 5);
    BOOST_TEST(b.exists(diskann::StoragePath(key)));
}

// ---------------------------------------------------------------------------
// 2. head_object
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_head_object, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "head_test.bin";
    std::string content = "this is a test payload for head_object";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == content.size());
    BOOST_TEST(!info.last_modified.empty());
}

// ---------------------------------------------------------------------------
// 3. put_buffer + open_read  (round-trip)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_put_buffer_and_read, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "roundtrip.bin";
    std::string content = "Round-trip test data!";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);
}

// ---------------------------------------------------------------------------
// 4. open_read_with_range  (byte-range GET)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_open_read_with_range, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "range_test.bin";
    std::string content = "0123456789ABCDEF";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    auto stream = b.open_read_with_range(diskann::StoragePath(key), 4, 9);
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == "456789");
}

// ---------------------------------------------------------------------------
// 5. copy_from_local
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_copy_from_local, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    std::string tmp_path = "/tmp/diskann_test_copy_local.bin";
    std::string content = make_random_content(4096);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    b.copy_from_local(tmp_path, diskann::StoragePath("copied_local.bin"));

    auto info = b.head_object(diskann::StoragePath("copied_local.bin"));
    BOOST_TEST(info.size == content.size());

    auto stream = b.open_read(diskann::StoragePath("copied_local.bin"));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

// ---------------------------------------------------------------------------
// 6. download_to_local
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_download_to_local, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "download_me.bin";
    std::string content = "data to download";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    std::string local_path = "/tmp/diskann_test_downloaded.bin";
    b.download_to_local(diskann::StoragePath(key), local_path);

    std::ifstream ifs(local_path, std::ios::binary);
    std::string read_back((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    std::error_code ec;
    std::filesystem::remove(local_path, ec);
}

// ---------------------------------------------------------------------------
// 7. remove
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_remove, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "delete_me.bin";
    b.put_buffer(diskann::StoragePath(key), "delete me", 9);
    BOOST_TEST(b.exists(diskann::StoragePath(key)));

    b.remove(diskann::StoragePath(key));
    BOOST_TEST(!b.exists(diskann::StoragePath(key)));

    b.remove(diskann::StoragePath("already_gone.bin"));
    BOOST_TEST(true);
}

// ---------------------------------------------------------------------------
// 8. rename  (copy + delete)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_rename, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string src_key = "rename_src.bin";
    const std::string dst_key = "rename_dst.bin";
    std::string content = "rename test content";

    b.put_buffer(diskann::StoragePath(src_key), content.data(), content.size());
    b.rename(diskann::StoragePath(src_key), diskann::StoragePath(dst_key));

    BOOST_TEST(!b.exists(diskann::StoragePath(src_key)));
    BOOST_TEST(b.exists(diskann::StoragePath(dst_key)));

    auto stream = b.open_read(diskann::StoragePath(dst_key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);
}

// ---------------------------------------------------------------------------
// 9. ensure_local  (download to cache + reuse)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_ensure_local, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "cache_me.bin";
    std::string content = "cached content";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    // Clean cache first
    std::error_code ec;
    std::filesystem::remove_all("/tmp/diskann_test_cache", ec);
    std::filesystem::create_directories("/tmp/diskann_test_cache", ec);

    std::string local = b.ensure_local(diskann::StoragePath(key));
    BOOST_TEST(std::filesystem::exists(local, ec));

    std::ifstream ifs(local, std::ios::binary);
    std::string read_back((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    // Second call returns same cached file
    std::string local2 = b.ensure_local(diskann::StoragePath(key));
    BOOST_TEST(local == local2);
}

// ---------------------------------------------------------------------------
// 10. open_write  (temp file + manual upload)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_open_write, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "write_stream.bin";
    std::string content = "streamed content via open_write";

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
        os->flush();
        // S3OutputStream destructor uploads the buffered content to S3.
    }

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);
}

// ---------------------------------------------------------------------------
// 11. cross-backend copy (S3 -> Local)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_copy, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "copy_source.bin";
    std::string content = "copy test content";
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    diskann::StorageConfig local_cfg;
    diskann::LocalStorageBackend local_backend(local_cfg);

    b.copy(diskann::StoragePath(key), local_backend,
           diskann::StoragePath("/tmp/diskann_copy_dest.bin"));

    auto info = local_backend.head_object(
                                          diskann::StoragePath("/tmp/diskann_copy_dest.bin"));
    BOOST_TEST(info.size == content.size());

    std::error_code ec;
    std::filesystem::remove("/tmp/diskann_copy_dest.bin", ec);
}

// ---------------------------------------------------------------------------
// 12. Large object  (10 MiB)
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_large_object, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "large_object.bin";
    const size_t size = 10 * 1024 * 1024;

    std::string content = make_random_content(size);
    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
    BOOST_TEST(read_back[size / 2] == content[size / 2]);
}

// ---------------------------------------------------------------------------
// 13. ensure_local cache staleness: if the S3 object is replaced, a second
//     ensure_local should fetch the new content (not return stale cache).
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_ensure_local_cache_stale, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "stale_test.bin";
    std::string content_v1 = "version one content";
    std::string content_v2 = "version two content -- different";

    // Clean cache first
    std::error_code ec;
    std::filesystem::remove_all("/tmp/diskann_test_cache", ec);
    std::filesystem::create_directories("/tmp/diskann_test_cache", ec);

    // Upload v1, ensure_local to populate cache + meta
    b.put_buffer(diskann::StoragePath(key), content_v1.data(), content_v1.size());
    std::string local = b.ensure_local(diskann::StoragePath(key));
    {
        std::ifstream ifs(local, std::ios::binary);
        std::string read_back((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
        BOOST_TEST(read_back == content_v1);
    }

    // Replace object on S3 with v2 (same key, different content)
    b.put_buffer(diskann::StoragePath(key), content_v2.data(), content_v2.size());

    // Second ensure_local should detect staleness via HEAD and re-download
    std::string local2 = b.ensure_local(diskann::StoragePath(key));
    BOOST_TEST(local == local2); // same cache path

    {
        std::ifstream ifs(local2, std::ios::binary);
        std::string read_back((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
        BOOST_TEST(read_back == content_v2);
    }
}

// ---------------------------------------------------------------------------
// 14. ensure_local cache meta file: verify .cache_meta is created and
//     contains the correct size.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_ensure_local_cache_meta, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "meta_test.bin";
    std::string content = "content for cache meta verification";

    // Clean cache first
    std::error_code ec;
    std::filesystem::remove_all("/tmp/diskann_test_cache", ec);
    std::filesystem::create_directories("/tmp/diskann_test_cache", ec);

    b.put_buffer(diskann::StoragePath(key), content.data(), content.size());
    std::string local = b.ensure_local(diskann::StoragePath(key));

    // .cache_meta file should exist
    std::string meta_path = local + ".cache_meta";
    BOOST_TEST(std::filesystem::exists(meta_path, ec));

    // Read meta: first line is size, second line is last_modified
    std::ifstream meta_ifs(meta_path);
    size_t cached_size = 0;
    std::string cached_mtime;
    BOOST_REQUIRE(meta_ifs >> cached_size);
    BOOST_TEST(cached_size == content.size());
    meta_ifs.ignore();
    BOOST_REQUIRE(std::getline(meta_ifs, cached_mtime));
    BOOST_TEST(!cached_mtime.empty());

    // Cache hit path should also work (meta is present)
    std::string local2 = b.ensure_local(diskann::StoragePath(key));
    BOOST_TEST(local == local2);
}

// ---------------------------------------------------------------------------
// 15. S3→S3 server-side copy (same bucket).  copy() should use
//     CopyObjectRequest when both backends are S3 with the same bucket,
//     avoiding a download-to-temp-then-upload round-trip.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_s3_to_s3_copy, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string src_key = "s3copy_src.bin";
    const std::string dst_key = "s3copy_dst.bin";
    std::string content = "server-side copy test content";

    b.put_buffer(diskann::StoragePath(src_key), content.data(), content.size());

    // Copy to a different key in the same S3 backend
    b.copy(diskann::StoragePath(src_key), b, diskann::StoragePath(dst_key));

    // Destination exists with correct content
    BOOST_TEST(b.exists(diskann::StoragePath(dst_key)));
    auto info = b.head_object(diskann::StoragePath(dst_key));
    BOOST_TEST(info.size == content.size());

    auto stream = b.open_read(diskann::StoragePath(dst_key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    // Source still exists (copy, not rename)
    BOOST_TEST(b.exists(diskann::StoragePath(src_key)));
}

// ---------------------------------------------------------------------------
// 16. Small file upload via put_object (public).  Files smaller than
//     MULTIPART_THRESHOLD (64 MiB) go through a direct PutObject call
//     rather than TransferManager multipart.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_small_file_upload, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    const std::string key = "small_upload.bin";
    std::string content = "small file content for direct put";

    // Write to a temp file, then upload via the public upload_file
    std::string tmp_path = "/tmp/diskann_small_upload.bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    b.upload_file(tmp_path, diskann::StoragePath(key));

    // Verify
    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == content.size());

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

// ---------------------------------------------------------------------------
// 17. S3→S3 copy across backends with different buckets: server-side copy
//     should be used when buckets match; cross-bucket falls back to
//     download-temp-upload.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_s3_to_s3_copy_cross_bucket, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;

    // Create a second backend with a different bucket name
    std::string endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);

    diskann::StorageConfig cfg2;
    cfg2.s3_bucket = "diskann-test-alt";
    cfg2.s3_endpoint = endpoint;
    cfg2.s3_region = "us-east-1";
    cfg2.s3_access_key = "minioadmin";
    cfg2.s3_secret_key = "minioadmin";
    cfg2.local_tmp_dir = "/tmp";

    // Ensure alt bucket exists
    {
        ensure_bucket("diskann-test-alt", endpoint);
    }

    auto b2 = std::make_unique<diskann::S3StorageBackend>(cfg2);

    const std::string src_key = "cross_bucket_src.bin";
    const std::string dst_key = "cross_bucket_dst.bin";
    std::string content = "cross-bucket copy test content";

    b.put_buffer(diskann::StoragePath(src_key), content.data(), content.size());

    // Copy from b (diskann-test) to b2 (diskann-test-alt)
    b.copy(diskann::StoragePath(src_key), *b2, diskann::StoragePath(dst_key));

    // Destination exists in alt bucket with correct content
    BOOST_TEST(b2->exists(diskann::StoragePath(dst_key)));
    auto info = b2->head_object(diskann::StoragePath(dst_key));
    BOOST_TEST(info.size == content.size());

    auto stream = b2->open_read(diskann::StoragePath(dst_key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);

    // Cleanup
    b2->remove(diskann::StoragePath(dst_key));
}

BOOST_AUTO_TEST_SUITE_END()

// ===========================================================================
// Streaming multipart upload tests (S3MultipartOutputStream)
// ===========================================================================
BOOST_FIXTURE_TEST_SUITE(S3MultipartUpload_tests, MinioFixture)

// ---------------------------------------------------------------------------
// 1. Empty stream: open + close without writing anything.
//    No S3 object should be created.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_empty, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_empty.bin";

    {
        auto os = b.open_write(diskann::StoragePath(key));
        // Write nothing.
    }

    // Object should NOT exist (no S3 API calls for empty stream).
    BOOST_TEST(!b.exists(diskann::StoragePath(key)));
}

// ---------------------------------------------------------------------------
// 2. Micro data: just a few bytes (well under 5 MiB).
//    Should use PutObject (not multipart).
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_micro, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_micro.bin";
    std::string content = "hello";

    {
        auto os = b.open_write(diskann::StoragePath(key));
        *os<<content;
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == content.size());

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);
}

// ---------------------------------------------------------------------------
// 3. Single byte write.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_single_byte, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_one_byte.bin";

    {
        auto os = b.open_write(diskann::StoragePath(key));
        char c = 'X';
        os->write(&c, 1);
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == 1u);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == "X");
}

// ---------------------------------------------------------------------------
// 4. Exactly 5 MiB – one full part boundary.
//    Buffer fills exactly, no overflow triggered, finalize uploads as
//    the single (last) part.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_exact_5mib, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_exact_5mib.bin";
    const size_t size = 5ULL * 1024 * 1024; // exactly 5 MiB
    std::string content = make_random_content(size);

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    // Spot-check a few positions.
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
    BOOST_TEST(read_back[size / 2] == content[size / 2]);
}

// ---------------------------------------------------------------------------
// 5. Exactly 5 MiB + 1 byte – triggers one overflow.
//    First 5 MiB uploaded as part 1, remaining 1 byte as final part 2.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_5mib_plus_one, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_5mib_plus1.bin";
    const size_t size = 5ULL * 1024 * 1024 + 1;
    std::string content = make_random_content(size);

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
    BOOST_TEST(read_back[5 * 1024 * 1024] == content[5 * 1024 * 1024]);
}

// ---------------------------------------------------------------------------
// 6. 10 MiB – exactly two full parts.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_exact_10mib, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_exact_10mib.bin";
    const size_t size = 10ULL * 1024 * 1024;
    std::string content = make_random_content(size);

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
    BOOST_TEST(read_back[size / 2] == content[size / 2]);
}

// ---------------------------------------------------------------------------
// 7. 15 MiB – three full parts.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_15mib, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_15mib.bin";
    const size_t size = 15ULL * 1024 * 1024;
    std::string content = make_random_content(size);

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
    BOOST_TEST(read_back[5 * 1024 * 1024] == content[5 * 1024 * 1024]);
    BOOST_TEST(read_back[10 * 1024 * 1024] == content[10 * 1024 * 1024]);
}

// ---------------------------------------------------------------------------
// 8. Multiple small writes that accumulate to under 5 MiB.
//    Should use PutObject (no multipart).
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_many_small_writes, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_many_writes.bin";

    // Build expected content from many small writes.
    std::string expected;
    {
        auto os = b.open_write(diskann::StoragePath(key));
        for (int i = 0; i < 1000; i++)
        {
            std::string chunk = "chunk_" + std::to_string(i) + "|";
            os->write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            expected += chunk;
        }
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == expected.size());

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == expected);
}

// ---------------------------------------------------------------------------
// 9. Multiple small writes that accumulate to > 5 MiB.
//    Triggers multipart upload across multiple small writes.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_small_writes_cross_part_boundary, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_cross_boundary.bin";

    // Write 100 KiB chunks until we exceed 6 MiB.
    const size_t chunk_size = 100 * 1024; // 100 KiB
    const size_t total = 6ULL * 1024 * 1024; // 6 MiB
    std::string chunk = make_random_content(chunk_size);

    std::string expected;
    {
        auto os = b.open_write(diskann::StoragePath(key));
        size_t written = 0;
        while (written < total)
        {
            size_t to_write = std::min(chunk_size, total - written);
            os->write(chunk.data(), static_cast<std::streamsize>(to_write));
            expected.append(chunk.data(), to_write);
            written += to_write;
        }
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == total);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == total);
    BOOST_TEST(read_back == expected);
}

// ---------------------------------------------------------------------------
// 10. Exactly 1 byte under 5 MiB (4 MiB + 1024*1024 - 1).
//     Should use PutObject, not multipart.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_just_under_5mib, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_under_5mib.bin";
    const size_t size = 5ULL * 1024 * 1024 - 1;
    std::string content = make_random_content(size);

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == size);

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == size);
    BOOST_TEST(read_back[0] == content[0]);
    BOOST_TEST(read_back[size - 1] == content[size - 1]);
}

// ---------------------------------------------------------------------------
// 11. Write via putc/sputn (character-level writes).
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_putc, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_putc.bin";

    std::string expected;
    {
        auto os = b.open_write(diskann::StoragePath(key));
        for (char c = 'A'; c <= 'Z'; c++)
        {
            os->put(c);
            expected += c;
        }
    }

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == expected);
}

// ---------------------------------------------------------------------------
// 12. Flush is a no-op (doesn't upload partial parts).
//     Data is still uploaded on destruction.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_flush_noop, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_flush.bin";
    std::string content = "flush test data";

    {
        auto os = b.open_write(diskann::StoragePath(key));
        os->write(content.data(), static_cast<std::streamsize>(content.size()));
        os->flush(); // Should be a no-op
        // Still in scope, destructor hasn't run yet.
    }
    // Now destructor has run, data should be on S3.

    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back == content);
}

// ---------------------------------------------------------------------------
// 13. Large sequential writes (each 1 MiB) totaling 12 MiB.
//     Exercises overflow across multiple write() calls.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_1mib_writes, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_1mib_writes.bin";
    const size_t chunk_size = 1ULL * 1024 * 1024; // 1 MiB
    const int num_chunks = 12;
    const size_t total = chunk_size * num_chunks;

    std::vector<std::string> chunks;
    for (int i = 0; i < num_chunks; i++)
        chunks.push_back(make_random_content(chunk_size));

    {
        auto os = b.open_write(diskann::StoragePath(key));
        for (const auto &chunk : chunks)
            os->write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    }

    auto info = b.head_object(diskann::StoragePath(key));
    BOOST_TEST(info.size == total);

    // Verify content by reading back and comparing chunk by chunk.
    auto stream = b.open_read(diskann::StoragePath(key));
    std::string read_back((std::istreambuf_iterator<char>(*stream)),
                          std::istreambuf_iterator<char>());
    BOOST_TEST(read_back.size() == total);

    size_t offset = 0;
    for (const auto &chunk : chunks)
    {
        BOOST_TEST(read_back.substr(offset, chunk_size) == chunk);
        offset += chunk_size;
    }
}

// ---------------------------------------------------------------------------
// 14. seekp() is not supported and should throw.
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_stream_seekp_throws, * utf::precondition(RequireMinio()))
{
    auto &b = *backend;
    const std::string key = "stream_seekp.bin";

    auto os = b.open_write(diskann::StoragePath(key));
    os->write("data", 4);

    // seekp should throw because S3 write streams are sequential-only.
    BOOST_CHECK_THROW(os->seekp(0), diskann::ANNException);
    BOOST_CHECK_THROW(os->seekp(0, std::ios::beg), diskann::ANNException);
    BOOST_CHECK_THROW(os->seekp(0, std::ios::cur), diskann::ANNException);
    BOOST_CHECK_THROW(os->seekp(0, std::ios::end), diskann::ANNException);
}

BOOST_AUTO_TEST_SUITE_END()
