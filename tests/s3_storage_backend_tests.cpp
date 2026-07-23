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

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <boost/test/unit_test.hpp>

#include <boost/asio/io_context.hpp>
#include <boost/process.hpp>
#include <boost/process/v1/search_path.hpp>

#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/model/CreateBucketRequest.h>

#include "storage_backend.h"

// ===========================================================================
// Helpers
// ===========================================================================
namespace
{

// Set AWS env vars to avoid SDK trying to reach metadata endpoints.
void ensure_aws_sdk_sane()
{
    setenv("AWS_EC2_METADATA_DISABLED", "true", 0);
}

// Find a free TCP port on 127.0.0.1 above 45100.
int find_free_port()
{
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0; // kernel picks

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
    {
        ::close(fd);
        return 0;
    }

    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0)
    {
        ::close(fd);
        return 0;
    }

    int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

// Create the test bucket via the AWS S3 SDK (supports MinIO's SigV4).
// Requires the SDK to be initialised first, which is done by the
// S3StorageBackend constructor (AwsSdkLifecycle refcount).
void ensure_bucket(const std::string &bucket, const std::string &endpoint)
{
    // Create a throw-away S3StorageBackend to initialise the AWS SDK.
    diskann::StorageConfig tmp_cfg;
    tmp_cfg.s3_bucket = bucket;
    tmp_cfg.s3_endpoint = endpoint;
    tmp_cfg.s3_region = "us-east-1";
    tmp_cfg.s3_access_key = "minioadmin";
    tmp_cfg.s3_secret_key = "minioadmin";
    auto tmp = std::make_unique<diskann::S3StorageBackend>(tmp_cfg);

    Aws::S3::S3ClientConfiguration s3cfg;
    s3cfg.region = "us-east-1";
    s3cfg.endpointOverride = endpoint;
    s3cfg.scheme = Aws::Http::Scheme::HTTP;
    s3cfg.verifySSL = false;
    s3cfg.useVirtualAddressing = false;

    auto creds = std::make_shared<Aws::Auth::SimpleAWSCredentialsProvider>(
                                                                           "minioadmin", "minioadmin");
    Aws::S3::S3Client client(creds, nullptr, s3cfg);

    Aws::S3::Model::CreateBucketRequest req;
    req.SetBucket(bucket);
    auto outcome = client.CreateBucket(req);
    if (!outcome.IsSuccess())
    {
        auto err = outcome.GetError();
        // 409 / BucketAlreadyOwnedByYou is OK
        if (err.GetResponseCode() != Aws::Http::HttpResponseCode::CONFLICT)
        {
            std::cout << "CreateBucket warning: " << err.GetMessage() << std::endl;
        }
    }
}

std::string get_env(const char *name, const char *fallback)
{
    const char *v = std::getenv(name);
    return v ? std::string(v) : std::string(fallback);
}

// Check if MinIO endpoint responds with HTTP 2xx.
bool endpoint_ready(const std::string &endpoint, int timeout_sec)
{
    using namespace std::chrono_literals;
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::seconds(timeout_sec);

    std::string health_url = endpoint + "/minio/health/live";
    std::string cmd =
        "unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; "
        "curl -s -o /dev/null -w '%{http_code}' " + health_url +
        " > /tmp/diskann_minio_health.txt 2>/dev/null";

    while (std::chrono::steady_clock::now() < deadline)
    {
        auto ret = std::system(cmd.c_str());
        (void)ret;

        std::ifstream ifs("/tmp/diskann_minio_health.txt");
        std::string code;
        ifs >> code;
        if (!code.empty() && code[0] == '2')
            return true;
        std::this_thread::sleep_for(500ms);
    }
    return false;
}
} // anonymous namespace

// ===========================================================================
// Global MinIO process  —  started once, killed on program exit.
// ===========================================================================
struct MinioProcess
{
    boost::asio::io_context ctx;
    boost::process::process proc;
    int port = 0;
    bool ready = false;

    MinioProcess()
        : proc(ctx.get_executor())
    {
        // Locate minio binary
        auto minio_path = boost::process::v1::search_path("minio");
        if (minio_path.empty())
        {
            std::cout << "WARNING: 'minio' not found in PATH; S3 tests will skip" << std::endl;
            return;
        }

        // Create data directory
        std::error_code ec;
        std::filesystem::create_directories("/tmp/diskann_minio_data", ec);

        // Find a free port above 45100
        port = find_free_port();
        if (port == 0)
        {
            std::cout << "WARNING: could not find free port; S3 tests will skip" << std::endl;
            return;
        }

        std::vector<std::string> args = {
            "server",
            "/tmp/diskann_minio_data",
            "--address", "127.0.0.1:" + std::to_string(port),
            "--console-address", ":0"
        };

        try
        {
            proc = boost::process::process(
                ctx.get_executor(),
                minio_path,
                args,
                boost::process::process_stdio{
                    {},                                         // stdin — inherit
                    boost::filesystem::path{"/tmp/diskann_minio.log"},  // stdout — file
                    boost::filesystem::path{"/tmp/diskann_minio.log"}   // stderr — file
                }
            );

            BOOST_TEST_MESSAGE("MinIO launched (PID " << proc.id()
                                << ") on port " << port
                                << ", waiting for readiness...");

            // Wait for MinIO to respond
            std::string endpoint = "http://127.0.0.1:" + std::to_string(port);
            ready = endpoint_ready(endpoint, 15);

            if (!ready)
            {
                proc = boost::process::process(ctx.get_executor()); // empty handle
                std::cout << "WARNING: MinIO did not become ready; S3 tests will skip" << std::endl;
            }
        }
        catch (const std::exception &e)
        {
            proc = boost::process::process(ctx.get_executor()); // empty handle
            std::cout << "WARNING: Failed to launch MinIO: " << e.what()
                      << "; S3 tests will skip" << std::endl;
        }
    }

    ~MinioProcess()
    {
        if (proc.is_open())
        {
            // process destructor terminates the subprocess if still running.
        }
        std::error_code ec;
        std::filesystem::remove_all("/tmp/diskann_minio_data", ec);
        std::filesystem::remove("/tmp/diskann_minio.log", ec);
        BOOST_TEST_MESSAGE("MinIO stopped");
    }
};

// Global singleton  —  alive for the whole test suite.
bool g_minio_ready = false;
int g_minio_port = 0;
std::unique_ptr<MinioProcess> g_minio;

// ===========================================================================
// Global test suite fixture  —  starts MinIO once for all S3 tests.
// ===========================================================================
struct GlobalMinioFixture
{
    GlobalMinioFixture()
    {
        ensure_aws_sdk_sane();
        g_minio = std::make_unique<MinioProcess>();
        g_minio_ready = g_minio->ready;
        g_minio_port = g_minio->port;

        if (!g_minio_ready)
        {
            g_minio.reset();
            std::cout << "WARNING: MinIO not available; S3 tests will skip" << std::endl;
        }
        else
        {
            std::string endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);
            ensure_bucket(get_env("S3_BUCKET", "diskann-test"), endpoint);
            std::cout << "MinIO is ready, PID=" << g_minio->proc.id()
                      << " port=" << g_minio_port << std::endl;
        }
    }

    ~GlobalMinioFixture()
    {
        g_minio.reset();
    }
};

BOOST_TEST_GLOBAL_FIXTURE(GlobalMinioFixture);

// ===========================================================================
// Per-test fixture: assumes MinIO is already running.
// ===========================================================================
struct MinioFixture
{
    std::unique_ptr<diskann::S3StorageBackend> backend;
    bool skip = false;

    MinioFixture()
    {
        if (!g_minio_ready)
        {
            skip = true;
            return;
        }

        std::string endpoint = "http://127.0.0.1:" + std::to_string(g_minio_port);

        diskann::StorageConfig cfg;
        cfg.s3_bucket = get_env("S3_BUCKET", "diskann-test");
        cfg.s3_endpoint = endpoint;
        cfg.s3_region = "us-east-1";
        cfg.s3_access_key = "minioadmin";
        cfg.s3_secret_key = "minioadmin";
        cfg.local_cache_dir = "/tmp/diskann_test_cache";
        cfg.local_tmp_dir = "/tmp";

        backend = std::make_unique<diskann::S3StorageBackend>(cfg);
    }
};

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

#define CHECK_SKIP()                                                           \
do                                                                         \
{                                                                          \
if (mf.skip)                                                           \
{                                                                      \
BOOST_TEST_MESSAGE("Skipped (MinIO not available)");               \
return;                                                            \
}                                                                      \
} while (0)

// ===========================================================================
// Test suite
// ===========================================================================
BOOST_AUTO_TEST_SUITE(S3StorageBackend_tests)

// ---------------------------------------------------------------------------
// 1. exists
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_exists)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

    BOOST_TEST(!b.exists(diskann::StoragePath("nonexistent/object.bin")));

    const std::string key = "exists_test.bin";
    b.put_buffer(diskann::StoragePath(key), "hello", 5);
    BOOST_TEST(b.exists(diskann::StoragePath(key)));
}

// ---------------------------------------------------------------------------
// 2. head_object
// ---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(test_head_object)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_put_buffer_and_read)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_open_read_with_range)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_copy_from_local)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_download_to_local)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_remove)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_rename)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_ensure_local)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_open_write)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_copy)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_large_object)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_ensure_local_cache_stale)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_ensure_local_cache_meta)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_s3_to_s3_copy)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_small_file_upload)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
BOOST_AUTO_TEST_CASE(test_s3_to_s3_copy_cross_bucket)
{
    MinioFixture mf;
    CHECK_SKIP();
    auto &b = *mf.backend;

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
