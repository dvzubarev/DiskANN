// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

/// @file
/// Shared MinIO test infrastructure for S3-backed unit tests.
///
/// Provides:
///   - MinIO process management (start once per binary)
///   - GlobalMinioFixture  (register via BOOST_TEST_GLOBAL_FIXTURE in ONE .cpp)
///   - MinioFixture        (per-test S3 backend)
///   - g_minio_ready / g_minio_port  (check MinIO availability)
///
/// Cleanup strategy (three layers):
///   1. Normal exit: ~MinioProcess → boost::process destructor → SIGKILL + wait
///   2. Signal (SIGABRT/SIGTERM/SIGINT/SIGHUP): signal handler kills minio
///
/// Usage:
///   1. In exactly ONE .cpp: #include "minio_test_fixture.h"
///      and add: BOOST_TEST_GLOBAL_FIXTURE(GlobalMinioFixture);
///   2. In every other .cpp that needs S3: #include "minio_test_fixture.h"
///      and check g_minio_ready before creating MinioFixture.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <boost/asio/io_context.hpp>
#include <boost/process.hpp>
#include <boost/process/v1/search_path.hpp>

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/model/CreateBucketRequest.h>
#include <aws/s3/model/AbortIncompleteMultipartUpload.h>
#include <aws/s3/model/BucketLifecycleConfiguration.h>
#include <aws/s3/model/LifecycleRule.h>
#include <aws/s3/model/LifecycleRuleFilter.h>
#include <aws/s3/model/PutBucketLifecycleConfigurationRequest.h>

#include "storage_backend.h"

// ===========================================================================
// Signal-safe minio cleanup  —  handles SIGABRT (ASAN), SIGTERM, SIGINT.
// ===========================================================================
inline std::atomic<pid_t> g_minio_child_pid{0};

inline void kill_minio_on_signal()
{
    pid_t pid = g_minio_child_pid.exchange(0);
    if (pid > 0)
    {
        ::kill(pid, SIGKILL);
        // Best-effort reap; don't block in a signal handler too long.
        for (int i = 0; i < 100; ++i)
        {
            if (::waitpid(pid, nullptr, WNOHANG) != 0)
                break;
            usleep(1000); // 1ms
        }
    }
}

inline void minio_signal_handler(int)
{
    kill_minio_on_signal();
    _exit(1);
}

inline void minio_atexit_handler()
{
    kill_minio_on_signal();
}

// ===========================================================================
// Helpers
// ===========================================================================
namespace minio_helpers
{

inline void ensure_aws_sdk_sane()
{
    setenv("AWS_EC2_METADATA_DISABLED", "true", 0);
}

inline int find_free_port()
{
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;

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

inline void ensure_bucket(const std::string &bucket, const std::string &endpoint)
{
    // Use the same lifecycle singleton as S3StorageBackend so that
    // InitAPI/ShutdownAPI are each called exactly once per process.
    diskann::S3StorageBackend::ensure_aws_sdk();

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
        if (err.GetResponseCode() != Aws::Http::HttpResponseCode::CONFLICT)
        {
            std::cout << "CreateBucket warning: " << err.GetMessage() << std::endl;
        }
    }

    // Prevent MinIO from garbage-collecting incomplete multipart uploads
    // during tests.  Set AbortIncompleteMultipartUpload to 100 years so
    // the lifecycle scanner never considers them stale.
    {
        Aws::S3::Model::AbortIncompleteMultipartUpload abortCfg;
        abortCfg.SetDaysAfterInitiation(36500);

        Aws::S3::Model::LifecycleRuleFilter filter;
        filter.SetPrefix("");

        Aws::S3::Model::LifecycleRule rule;
        rule.SetStatus(Aws::S3::Model::ExpirationStatus::Enabled);
        rule.SetFilter(filter);
        rule.SetAbortIncompleteMultipartUpload(abortCfg);

        Aws::S3::Model::BucketLifecycleConfiguration lcConfig;
        lcConfig.AddRules(rule);

        Aws::S3::Model::PutBucketLifecycleConfigurationRequest lcReq;
        lcReq.SetBucket(bucket);
        lcReq.SetLifecycleConfiguration(lcConfig);

        auto lcOutcome = client.PutBucketLifecycleConfiguration(lcReq);
        if (!lcOutcome.IsSuccess())
        {
            std::cout << "PutBucketLifecycleConfiguration warning: "
                      << lcOutcome.GetError().GetMessage() << std::endl;
        }
    }
}

inline std::string get_env(const char *name, const char *fallback)
{
    const char *v = std::getenv(name);
    return v ? std::string(v) : std::string(fallback);
}

inline bool endpoint_ready(const std::string &endpoint, int timeout_sec)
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

} // namespace minio_helpers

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
        auto minio_path = boost::process::v1::search_path("minio");
        if (minio_path.empty())
        {
            std::cout << "WARNING: 'minio' not found in PATH; S3 tests will skip" << std::endl;
            return;
        }

        std::error_code ec;
        std::filesystem::create_directories("/tmp/diskann_minio_data", ec);

        port = minio_helpers::find_free_port();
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
            // Slow down the lifecycle scanner to prevent it from
            // garbage-collecting incomplete multipart uploads mid-test.
            setenv("MINIO_SCANNER_SPEED", "slowest", 1);

            proc = boost::process::process(
                ctx.get_executor(),
                minio_path,
                args,
                boost::process::process_stdio{
                    {},
                    boost::filesystem::path{"/tmp/diskann_minio.log"},
                    boost::filesystem::path{"/tmp/diskann_minio.log"}
                }
            );
            g_minio_child_pid.store(proc.id());

            std::string endpoint = "http://127.0.0.1:" + std::to_string(port);
            ready = minio_helpers::endpoint_ready(endpoint, 15);

            if (!ready)
            {
                g_minio_child_pid.store(0);
                proc = boost::process::process(ctx.get_executor());
                std::cout << "WARNING: MinIO did not become ready; S3 tests will skip" << std::endl;
            }
        }
        catch (const std::exception &e)
        {
            g_minio_child_pid.store(0);
            proc = boost::process::process(ctx.get_executor());
            std::cout << "WARNING: Failed to launch MinIO: " << e.what()
                      << "; S3 tests will skip" << std::endl;
        }
    }

    ~MinioProcess()
    {
        // Clear the signal-handler PID first so it won't race with us.
        g_minio_child_pid.store(0);
        // proc's destructor calls terminate_if_running() → SIGKILL + waitpid.
        std::error_code ec;
        std::filesystem::remove_all("/tmp/diskann_minio_data", ec);
        std::filesystem::remove("/tmp/diskann_minio.log", ec);
    }
};

// ===========================================================================
// Global state  —  accessible from any test .cpp that includes this header.
// ===========================================================================
inline bool g_minio_ready = false;
inline int  g_minio_port  = 0;
inline std::unique_ptr<MinioProcess> g_minio;

// ===========================================================================
// Global test fixture  —  register via BOOST_TEST_GLOBAL_FIXTURE in ONE .cpp
// ===========================================================================
struct GlobalMinioFixture
{
    GlobalMinioFixture()
    {
        // Install signal handlers for ASAN abort, SIGTERM, SIGINT.
        // These ensure minio is killed even when global destructors
        // don't run (e.g. ASAN's abort() sends SIGABRT).
        struct sigaction sa{};
        sa.sa_handler = minio_signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        sigaction(SIGABRT, &sa, nullptr);
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT,  &sa, nullptr);
        sigaction(SIGHUP,  &sa, nullptr);

        // Backup: atexit handler for paths that skip destructors.
        std::atexit(minio_atexit_handler);

        minio_helpers::ensure_aws_sdk_sane();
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
            minio_helpers::ensure_bucket(
                minio_helpers::get_env("S3_BUCKET", "diskann-test"), endpoint);
            std::cout << "MinIO is ready on port " << g_minio_port << std::endl;
        }
    }

    ~GlobalMinioFixture()
    {
        g_minio.reset();
    }
};

// ===========================================================================
// Per-test S3 fixture  —  creates an S3StorageBackend against running MinIO.
// ===========================================================================
struct MinioFixture
{
    std::unique_ptr<diskann::S3StorageBackend> backend;
    std::string bucket = minio_helpers::get_env("S3_BUCKET", "diskann-test");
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
        cfg.s3_endpoint = endpoint;
        cfg.s3_region = "us-east-1";
        cfg.s3_access_key = "minioadmin";
        cfg.s3_secret_key = "minioadmin";
        cfg.s3_part_size = 5ULL * 1024 * 1024; // 5 MiB – matches existing test expectations
        cfg.local_cache_dir = "/tmp/diskann_test_cache";
        cfg.local_tmp_dir = "/tmp";

        backend = std::make_unique<diskann::S3StorageBackend>(cfg);
    }

    // Build an S3 StoragePath (bucket + key) for the default test bucket.
    diskann::StoragePath sp(const std::string &key) const
    {
        return diskann::StoragePath(bucket, key);
    }
};
