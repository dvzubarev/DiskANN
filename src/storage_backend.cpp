// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/utils/stream/PreallocatedStreamBuf.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/model/CopyObjectRequest.h>
#include <aws/s3/model/CreateBucketRequest.h>
#include <aws/s3/model/DeleteObjectRequest.h>
#include <aws/s3/model/GetObjectRequest.h>
#include <aws/s3/model/HeadObjectRequest.h>
#include <aws/s3/model/PutObjectRequest.h>
#include <aws/transfer/TransferManager.h>
#include <aws/core/utils/threading/DefaultExecutor.h>

namespace fs = std::filesystem;

namespace diskann
{

// ============================================================================
// Helper: mangle a logical path into a safe cache key
// ============================================================================
static std::string mangle(const std::string &key)
{
    std::string result;
    result.reserve(key.size());
    for (char c : key)
    {
        if (c == '/' || c == '\\' || c == ':' || c == ' ')
            result += '_';
        else
            result += c;
    }
    return result;
}

// ============================================================================
// StorageConfig::create_backend
// ============================================================================
std::unique_ptr<StorageBackend> StorageConfig::create_backend() const
{
    if (is_s3())
    {
        return std::make_unique<S3StorageBackend>(*this);
    }
    return std::make_unique<LocalStorageBackend>(*this);
}

// ============================================================================
// LocalStorageBackend
// ============================================================================
LocalStorageBackend::LocalStorageBackend(const StorageConfig &cfg)
    : config_(cfg)
{
}

std::string LocalStorageBackend::resolve(const StoragePath &path) const
{
    if (path.logical_path().empty())
        throw diskann::ANNException("StorageBackend: empty logical path", -1);

    // If the path is already absolute, return as-is
    if (fs::path(path.logical_path()).is_absolute())
        return path.logical_path();

    // If local_root is set, resolve relative to it
    if (!config_.local_root.empty())
        return (fs::path(config_.local_root) / path.logical_path()).string();

    // Otherwise, treat as relative to cwd
    return path.logical_path();
}

bool LocalStorageBackend::exists(const StoragePath &path)
{
    std::string local = resolve(path);
    std::error_code ec;
    return fs::exists(local, ec);
}

ObjectInfo LocalStorageBackend::head_object(const StoragePath &path)
{
    std::string local = resolve(path);
    ObjectInfo info;
    std::error_code ec;
    info.size = static_cast<size_t>(fs::file_size(local, ec));
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::head_object failed: " + ec.message(), -1);
    // last_modified is not critical for local; leave empty
    return info;
}

std::string LocalStorageBackend::ensure_local(const StoragePath &path)
{
    return resolve(path);
}

std::unique_ptr<std::istream> LocalStorageBackend::open_read(const StoragePath &path)
{
    std::string local = resolve(path);
    auto stream = std::make_unique<std::ifstream>(local, std::ios::binary);
    if (!stream->is_open())
        throw diskann::ANNException("LocalStorageBackend::open_read: cannot open " + local, -1);
    return stream;
}

std::unique_ptr<std::istream> LocalStorageBackend::open_read_with_range(
    const StoragePath &path, size_t start, size_t end)
{
    std::string local = resolve(path);
    auto stream = std::make_unique<std::ifstream>(local, std::ios::binary);
    if (!stream->is_open())
        throw diskann::ANNException("LocalStorageBackend::open_read_with_range: cannot open " + local, -1);
    stream->seekg(static_cast<std::streamoff>(start));
    // For local backend we don't enforce the end bound; the caller reads what they need.
    return stream;
}

std::unique_ptr<std::ostream> LocalStorageBackend::open_write(const StoragePath &path)
{
    std::string local = resolve(path);
    // Ensure parent directory exists
    auto parent = fs::path(local).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        fs::create_directories(parent, ec);
    }

    auto stream = std::make_unique<std::ofstream>(local, std::ios::binary | std::ios::trunc);
    if (!stream->is_open())
        throw diskann::ANNException("LocalStorageBackend::open_write: cannot open " + local, -1);
    return stream;
}

void LocalStorageBackend::copy_from_local(const std::string &local_path, const StoragePath &dst)
{
    std::string target = resolve(dst);
    std::error_code ec;
    fs::create_directories(fs::path(target).parent_path(), ec);
    fs::copy_file(local_path, target, fs::copy_options::overwrite_existing, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::copy_from_local: " + ec.message(), -1);
}

void LocalStorageBackend::put_buffer(const StoragePath &path, const char *data, size_t len)
{
    std::string local = resolve(path);
    std::error_code ec;
    fs::create_directories(fs::path(local).parent_path(), ec);
    std::ofstream ofs(local, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
        throw diskann::ANNException("LocalStorageBackend::put_buffer: cannot open " + local, -1);
    ofs.write(data, len);
}

void LocalStorageBackend::download_to_local(const StoragePath &src, const std::string &local_path)
{
    std::string source = resolve(src);
    std::error_code ec;
    fs::create_directories(fs::path(local_path).parent_path(), ec);
    fs::copy_file(source, local_path, fs::copy_options::overwrite_existing, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::download_to_local: " + ec.message(), -1);
}

void LocalStorageBackend::remove(const StoragePath &path)
{
    std::string local = resolve(path);
    std::error_code ec;
    fs::remove(local, ec);
    // Ignore "not found" errors
}

void LocalStorageBackend::rename(const StoragePath &from, const StoragePath &to)
{
    std::string src = resolve(from);
    std::string dst = resolve(to);
    std::error_code ec;
    fs::rename(src, dst, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::rename: " + ec.message(), -1);
}

void LocalStorageBackend::copy(const StoragePath &src, StorageBackend &dst_backend,
                               const StoragePath &dst)
{
    std::string local_src = resolve(src);
    dst_backend.copy_from_local(local_src, dst);
}

// ============================================================================
// Global AWS SDK lifecycle  –  exactly one init / one shutdown per process.
// ============================================================================
// We use a process-level singleton so that multiple S3StorageBackend instances
// (or temporary backends used during setup) do not cycle the SDK on/off.
//
namespace
{
    class AwsSdkLifecycle
    {
    public:
        static void ensure_initialized()
        {
            if (!s_initialized_)
            {
                Aws::SDKOptions opts;
                opts.loggingOptions.logLevel = Aws::Utils::Logging::LogLevel::Off;
                Aws::InitAPI(opts);
                s_initialized_ = true;
            }
        }

    private:
        static bool s_initialized_;
    };
    bool AwsSdkLifecycle::s_initialized_ = false;
    // NOTE: We intentionally never call Aws::ShutdownAPI.  Static destruction
    // order between C++ global destructors and internal SDK thread/logger
    // globals causes crashes on exit.  The OS reclaims everything.

    // Extract credentials from config; returns empty shared_ptr if not set.
    std::shared_ptr<Aws::Auth::AWSCredentialsProvider> make_credentials_provider(
        const StorageConfig &cfg)
    {
        if (!cfg.s3_access_key.empty() && !cfg.s3_secret_key.empty())
        {
            return std::make_shared<Aws::Auth::SimpleAWSCredentialsProvider>(
                cfg.s3_access_key, cfg.s3_secret_key);
        }
        // Default credential chain (env, profile, IAM role, etc.)
        return nullptr;
    }

    // Build an S3 client configuration suitable for the given StorageConfig.
    // Handles MinIO endpoints, custom regions, etc.
    Aws::S3::S3ClientConfiguration make_s3_config(const StorageConfig &cfg)
    {
        Aws::S3::S3ClientConfiguration s3cfg;
        s3cfg.region = cfg.s3_region;
        s3cfg.endpointOverride = cfg.s3_endpoint;
        s3cfg.useVirtualAddressing = cfg.s3_endpoint.empty();
        s3cfg.scheme = Aws::Http::Scheme::HTTP;
        s3cfg.verifySSL = false;
        s3cfg.payloadSigningPolicy =
            Aws::Client::AWSAuthV4Signer::PayloadSigningPolicy::Never;
        return s3cfg;
    }

    constexpr size_t MULTIPART_THRESHOLD = 64ULL * 1024 * 1024; // 64 MiB

    // -----------------------------------------------------------------------
    // Cache meta helpers  –  persist {size, last_modified} alongside
    //                        locally cached S3 objects for staleness checks.
    // -----------------------------------------------------------------------
    std::string cache_meta_path(const std::string &local_path)
    {
        return local_path + ".cache_meta";
    }

    void write_cache_meta(const std::string &local_path, size_t size,
                          const std::string &last_modified)
    {
        std::string meta = cache_meta_path(local_path);
        std::ofstream f(meta, std::ios::trunc);
        if (f)
            f << size << '\n' << last_modified << '\n';
        // Silently ignore write failures (non-fatal; worst case re-download)
    }

    std::pair<size_t, std::string> read_cache_meta(const std::string &local_path)
    {
        std::string meta = cache_meta_path(local_path);
        std::ifstream f(meta);
        size_t size = 0;
        std::string mtime;
        if (f >> size)
        {
            f.ignore();          // skip newline after size
            std::getline(f, mtime);
        }
        return {size, mtime};
    }

// ============================================================================
// S3OutputStream: a temp-file-backed output stream that uploads to S3 on
// destruction using TransferManager (streams from disk in parts with bounded
// buffer memory; no whole-file RAM load).
// ============================================================================
// Usage:
//   auto os = backend->open_write(path);
//   os->write(data, size);
//   os->flush();
//   // os destructor uploads the temp file to S3 and cleans up.
//
class S3OutputStream : public std::ostream
{
public:
    S3OutputStream(const StoragePath &path, S3StorageBackend *backend)
        : std::ostream(&buf_), backend_(backend), path_(path)
    {
        // Prepare temp file path in fast local tmp dir.
        std::string tmp_dir = backend_->config().local_tmp_dir;
        if (tmp_dir.empty())
            tmp_dir = "/tmp";
        std::error_code ec;
        std::filesystem::create_directories(tmp_dir, ec);

        tmp_path_ = tmp_dir + "/s3_write_" + mangle(path.logical_path());

        // Open the filebuf in binary write mode.
        // std::filebuf needs the out flag explicitly.
        if (!buf_.open(tmp_path_, std::ios::binary | std::ios::trunc | std::ios::out))
            throw diskann::ANNException(
                "S3OutputStream: cannot create temp file " + tmp_path_, -1);
    }

    ~S3OutputStream() override
    {
        // Close the filebuf first.
        buf_.close();

        if (!backend_)
        {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
            return;
        }

        try
        {
            // Upload the temp file to S3, choosing single PutObject for
            // small files and parallel multipart via TransferManager for
            // large files.  No whole-file RAM load in either path:
            // - PutObject streams from disk via FStream
            // - TransferManager reads in 5 MiB parts.
            backend_->upload_file(tmp_path_, path_);
        }
        catch (const std::exception &e)
        {
            diskann::cerr << "S3OutputStream::~S3OutputStream: upload failed: "
                          << e.what() << std::endl;
        }

        // Always remove the temp file.
        std::error_code ec;
        std::filesystem::remove(tmp_path_, ec);
    }

    // Non-copyable, non-movable
    S3OutputStream(const S3OutputStream &) = delete;
    S3OutputStream &operator=(const S3OutputStream &) = delete;
    S3OutputStream(S3OutputStream &&) = delete;
    S3OutputStream &operator=(S3OutputStream &&) = delete;

private:
    std::filebuf buf_;
    S3StorageBackend *backend_;
    StoragePath path_;
    std::string tmp_path_;
};

} // anonymous namespace

// ============================================================================
// S3StorageBackend
// ============================================================================
struct S3StorageBackend::Impl
{
    std::shared_ptr<Aws::S3::S3Client> client;
    std::string bucket;
};

S3StorageBackend::S3StorageBackend(const StorageConfig &cfg)
    : config_(cfg), impl_(std::make_unique<Impl>())
{
    if (config_.s3_bucket.empty())
        throw diskann::ANNException("S3StorageBackend: s3_bucket is empty", -1);

    AwsSdkLifecycle::ensure_initialized();

    impl_->bucket = config_.s3_bucket;

    auto s3cfg = make_s3_config(cfg);
    auto creds = make_credentials_provider(cfg);

    if (creds)
    {
        impl_->client = std::make_shared<Aws::S3::S3Client>(
            creds, nullptr, s3cfg);
    }
    else
    {
        impl_->client = std::make_shared<Aws::S3::S3Client>(s3cfg);
    }

    diskann::cout << "S3StorageBackend: bucket=" << config_.s3_bucket
                  << " endpoint=" << config_.s3_endpoint
                  << " region=" << config_.s3_region << std::endl;
}

S3StorageBackend::~S3StorageBackend() = default;

// ---------------------------------------------------------------------------
// exists  –  HEAD
// ---------------------------------------------------------------------------
bool S3StorageBackend::exists(const StoragePath &path)
{
    Aws::S3::Model::HeadObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());
    auto outcome = impl_->client->HeadObject(req);
    return outcome.IsSuccess();
}

// ---------------------------------------------------------------------------
// head_object  –  HEAD + metadata
// ---------------------------------------------------------------------------
ObjectInfo S3StorageBackend::head_object(const StoragePath &path)
{
    Aws::S3::Model::HeadObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());
    auto outcome = impl_->client->HeadObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::head_object: " +
                outcome.GetError().GetMessage(),
            -1);
    }
    const auto &result = outcome.GetResult();
    ObjectInfo info;
    info.size = static_cast<size_t>(result.GetContentLength());
    info.last_modified = result.GetLastModified().ToGmtString("%a, %d %b %Y %H:%M:%S GMT");
    return info;
}

// ---------------------------------------------------------------------------
// ensure_local  –  download to local cache directory with HEAD-based
//                  staleness validation and cache-meta tracking.
// ---------------------------------------------------------------------------
std::string S3StorageBackend::ensure_local(const StoragePath &path)
{
    std::string cache_dir = config_.local_cache_dir;
    if (cache_dir.empty())
        cache_dir = "/tmp/diskann_cache";

    std::error_code ec;
    fs::create_directories(cache_dir, ec);

    std::string local_path = cache_dir + "/" + mangle(path.logical_path());
    std::string meta_path = cache_meta_path(local_path);

    // --- Cache hit: validate against S3 HEAD ---
    if (fs::exists(local_path, ec) && fs::exists(meta_path, ec))
    {
        auto [cached_size, cached_mtime] = read_cache_meta(local_path);

        Aws::S3::Model::HeadObjectRequest head_req;
        head_req.SetBucket(impl_->bucket);
        head_req.SetKey(path.logical_path());
        auto head_outcome = impl_->client->HeadObject(head_req);

        if (head_outcome.IsSuccess())
        {
            const auto &head_result = head_outcome.GetResult();
            size_t remote_size = static_cast<size_t>(head_result.GetContentLength());
            std::string remote_mtime = head_result.GetLastModified().ToGmtString(
                "%a, %d %b %Y %H:%M:%S GMT");

            if (remote_size == cached_size && remote_mtime == cached_mtime)
                return local_path; // cache is fresh
        }
        // HEAD failed or cache is stale — fall through to re-download
    }

    // --- Download the object ---
    Aws::S3::Model::GetObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());

    auto outcome = impl_->client->GetObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::ensure_local: " +
                outcome.GetError().GetMessage(),
            -1);
    }

    auto &result = outcome.GetResult();
    auto &body = result.GetBody();

    size_t remote_size = static_cast<size_t>(result.GetContentLength());
    std::string remote_mtime = result.GetLastModified().ToGmtString(
        "%a, %d %b %Y %H:%M:%S GMT");

    std::ofstream ofs(local_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
    {
        throw diskann::ANNException(
            "S3StorageBackend::ensure_local: cannot write " + local_path, -1);
    }
    ofs << body.rdbuf();
    ofs.close();

    // Persist cache meta so future calls can validate freshness via HEAD
    write_cache_meta(local_path, remote_size, remote_mtime);

    return local_path;
}

// ============================================================================
// S3GetObjectStream: an istream that owns a GetObjectResult (keeping its
// socket-backed ResponseStream alive) and exposes it directly.  The entire
// S3 response body is never copied into RAM — data streams from the socket
// on demand.
// ============================================================================
class S3GetObjectStream : public std::istream
{
public:
    explicit S3GetObjectStream(Aws::S3::Model::GetObjectResult result)
        : std::istream(result.GetBody().rdbuf()),
          result_(std::move(result))
    {
    }

    // Non-copyable, non-movable
    S3GetObjectStream(const S3GetObjectStream &) = delete;
    S3GetObjectStream &operator=(const S3GetObjectStream &) = delete;
    S3GetObjectStream(S3GetObjectStream &&) = delete;
    S3GetObjectStream &operator=(S3GetObjectStream &&) = delete;

private:
    Aws::S3::Model::GetObjectResult result_;
};

// ---------------------------------------------------------------------------
// open_read  –  full-object GET, returns a zero-copy streaming istream
// ---------------------------------------------------------------------------
std::unique_ptr<std::istream> S3StorageBackend::open_read(const StoragePath &path)
{
    Aws::S3::Model::GetObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());

    auto outcome = impl_->client->GetObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::open_read: " +
                outcome.GetError().GetMessage(),
            -1);
    }

    // Take ownership of the result; its ResponseStream keeps the socket
    // connection alive.  Data streams directly from the socket — no copy.
    return std::make_unique<S3GetObjectStream>(std::move(outcome).GetResultWithOwnership());
}

// ---------------------------------------------------------------------------
// open_read_with_range  –  byte-range GET, zero-copy streaming
// ---------------------------------------------------------------------------
std::unique_ptr<std::istream> S3StorageBackend::open_read_with_range(
    const StoragePath &path, size_t start, size_t end)
{
    Aws::S3::Model::GetObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());

    std::string range = "bytes=" + std::to_string(start) + "-" + std::to_string(end);
    req.SetRange(range);

    auto outcome = impl_->client->GetObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::open_read_with_range: " +
                outcome.GetError().GetMessage(),
            -1);
    }

    return std::make_unique<S3GetObjectStream>(std::move(outcome).GetResultWithOwnership());
}

// ---------------------------------------------------------------------------
// open_write  –  returns an S3OutputStream that buffers in memory and
//                uploads to S3 on destruction.
// ---------------------------------------------------------------------------
std::unique_ptr<std::ostream> S3StorageBackend::open_write(const StoragePath &path)
{
    return std::make_unique<S3OutputStream>(path, this);
}

// ---------------------------------------------------------------------------
// put_object  –  single-shot PutObject from a local file.
//                Suitable for small objects (< MULTIPART_THRESHOLD).
// ---------------------------------------------------------------------------
void S3StorageBackend::put_object(const std::string &local_path, const StoragePath &path)
{
    auto body = Aws::MakeShared<Aws::FStream>(
        "put_object", local_path, std::ios::in | std::ios::binary);
    if (!body->good())
        throw diskann::ANNException(
            "S3StorageBackend::put_object: cannot open " + local_path, -1);

    Aws::S3::Model::PutObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());
    req.SetBody(body);

    auto outcome = impl_->client->PutObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::put_object: " +
                outcome.GetError().GetMessage(),
            -1);
    }
}

// ---------------------------------------------------------------------------
// upload_file  –  upload a local file to S3, choosing the most efficient
//                 mechanism based on file size:
//
//   < MULTIPART_THRESHOLD (64 MiB) : single PutObject (lower latency)
//   >= MULTIPART_THRESHOLD          : TransferManager parallel multipart
//
// ---------------------------------------------------------------------------
void S3StorageBackend::upload_file(const std::string &local_path, const StoragePath &path)
{
    // Check file size
    std::error_code ec;
    uintmax_t fsize = fs::file_size(local_path, ec);
    if (ec)
        throw diskann::ANNException(
            "S3StorageBackend::upload_file: cannot stat " + local_path, -1);

    if (fsize < MULTIPART_THRESHOLD)
    {
        put_object(local_path, path);
        return;
    }

    // Large file: use TransferManager for parallel multipart upload.
    // Configure TransferManager.
    Aws::Transfer::TransferManagerConfiguration transfer_config(
        nullptr /* no raw executor pointer; use spExecutor below */);
    transfer_config.s3Client = impl_->client;
    transfer_config.spExecutor = std::make_shared<Aws::Utils::Threading::DefaultExecutor>();

    // 10 MB buffer budget, 5 MB part size
    transfer_config.transferBufferMaxHeapSize = 10 * 1024 * 1024;
    transfer_config.bufferSize = 5 * 1024 * 1024;

    auto transfer_mgr = Aws::Transfer::TransferManager::Create(transfer_config);

    auto handle = transfer_mgr->UploadFile(
        local_path,
        impl_->bucket,
        path.logical_path(),
        "application/octet-stream",
        Aws::Map<Aws::String, Aws::String>());

    handle->WaitUntilFinished();

    if (handle->GetStatus() != Aws::Transfer::TransferStatus::COMPLETED)
    {
        auto err = handle->GetLastError();
        throw diskann::ANNException(
            "S3StorageBackend::upload_file: " + err.GetMessage(), -1);
    }
}

// ---------------------------------------------------------------------------
// copy_from_local  –  upload a local file to S3 via TransferManager
// ---------------------------------------------------------------------------
void S3StorageBackend::copy_from_local(const std::string &local_path, const StoragePath &dst)
{
    upload_file(local_path, dst);
}

// ---------------------------------------------------------------------------
// put_buffer  –  upload raw bytes to S3 (zero-copy)
// ---------------------------------------------------------------------------
void S3StorageBackend::put_buffer(const StoragePath &path, const char *data, size_t len)
{
    // Use PreallocatedStreamBuf to wrap the existing buffer without copying.
    // The streambuf does NOT take ownership; caller must ensure buffer outlives
    // the PutObject call (which is synchronous, so this is guaranteed here).
    Aws::Utils::Stream::PreallocatedStreamBuf streambuf(
        reinterpret_cast<unsigned char *>(const_cast<char *>(data)),
        static_cast<uint64_t>(len));

    auto body = Aws::MakeShared<Aws::IOStream>("put_buffer", &streambuf);

    Aws::S3::Model::PutObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());
    req.SetContentLength(static_cast<long long>(len));
    req.SetBody(body);

    auto outcome = impl_->client->PutObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::put_buffer: " +
                outcome.GetError().GetMessage(),
            -1);
    }
}

// ---------------------------------------------------------------------------
// download_to_local  –  download S3 object to a local file
// ---------------------------------------------------------------------------
void S3StorageBackend::download_to_local(const StoragePath &src, const std::string &local_path)
{
    std::error_code ec;
    fs::create_directories(fs::path(local_path).parent_path(), ec);

    Aws::S3::Model::GetObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(src.logical_path());

    auto outcome = impl_->client->GetObject(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::download_to_local: " +
                outcome.GetError().GetMessage(),
            -1);
    }

    auto &result = outcome.GetResult();
    auto &body = result.GetBody();

    std::ofstream ofs(local_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
        throw diskann::ANNException(
            "S3StorageBackend::download_to_local: cannot write " + local_path, -1);
    ofs << body.rdbuf();
    ofs.close();
}

// ---------------------------------------------------------------------------
// remove  –  DELETE
// ---------------------------------------------------------------------------
void S3StorageBackend::remove(const StoragePath &path)
{
    Aws::S3::Model::DeleteObjectRequest req;
    req.SetBucket(impl_->bucket);
    req.SetKey(path.logical_path());

    auto outcome = impl_->client->DeleteObject(req);
    if (!outcome.IsSuccess())
    {
        // Ignore 404 (already deleted)
        if (outcome.GetError().GetResponseCode() != Aws::Http::HttpResponseCode::NOT_FOUND)
        {
            throw diskann::ANNException(
                "S3StorageBackend::remove: " +
                    outcome.GetError().GetMessage(),
                -1);
        }
    }
}

// ---------------------------------------------------------------------------
// rename  –  COPY + DELETE (S3 has no native rename)
// ---------------------------------------------------------------------------
void S3StorageBackend::rename(const StoragePath &from, const StoragePath &to)
{
    // S3 rename = copy + delete.
    Aws::S3::Model::CopyObjectRequest copy_req;
    copy_req.SetBucket(impl_->bucket);
    copy_req.SetKey(to.logical_path());
    copy_req.SetCopySource(impl_->bucket + "/" + from.logical_path());

    auto copy_outcome = impl_->client->CopyObject(copy_req);
    if (!copy_outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3StorageBackend::rename (copy): " +
                copy_outcome.GetError().GetMessage(),
            -1);
    }

    remove(from);
}

// ---------------------------------------------------------------------------
// copy  –  cross-backend copy
//
// Optimization: when both backends are S3 and share the same bucket,
// issue a server-side CopyObjectRequest — no data moves over the wire
// and no local temp files are needed.  Otherwise fall back to
// download-to-temp-then-upload.
// ---------------------------------------------------------------------------
void S3StorageBackend::copy(const StoragePath &src, StorageBackend &dst_backend,
                            const StoragePath &dst)
{
    // S3 → S3 (same bucket): server-side copy, instant and free.
    if (dst_backend.is_s3())
    {
        auto *dst_s3 = static_cast<S3StorageBackend *>(&dst_backend);
        if (dst_s3->impl_->bucket == impl_->bucket)
        {
            Aws::S3::Model::CopyObjectRequest req;
            req.SetBucket(impl_->bucket);
            req.SetKey(dst.logical_path());
            req.SetCopySource(impl_->bucket + "/" + src.logical_path());

            auto outcome = impl_->client->CopyObject(req);
            if (!outcome.IsSuccess())
            {
                throw diskann::ANNException(
                    "S3StorageBackend::copy (S3→S3): " +
                        outcome.GetError().GetMessage(),
                    -1);
            }
            return;
        }
    }

    // Fall back to download-to-temp-then-upload.
    std::string tmp_dir = config_.local_tmp_dir;
    if (tmp_dir.empty())
        tmp_dir = "/tmp";
    std::string tmp_path = tmp_dir + "/s3_copy_" + mangle(src.logical_path());

    download_to_local(src, tmp_path);
    dst_backend.copy_from_local(tmp_path, dst);

    std::error_code ec;
    fs::remove(tmp_path, ec);
}

// ============================================================================
// Global backend singleton
// ============================================================================
namespace
{
    // The backend is stored in a unique_ptr so that init_global_backend can
    // replace the default local-only instance.
    StorageBackend &default_local_backend()
    {
        static StorageConfig default_cfg;
        static LocalStorageBackend backend(default_cfg);
        return backend;
    }

    StorageBackend *&backend_ptr()
    {
        static StorageBackend *ptr = &default_local_backend();
        return ptr;
    }

    bool &backend_initialized_flag()
    {
        static bool flag = false;
        return flag;
    }
} // anonymous namespace

StorageConfig &global_storage_config()
{
    static StorageConfig instance;
    return instance;
}

StorageBackend &global_backend()
{
    return *backend_ptr();
}

void init_global_backend(const StorageConfig &cfg)
{
    if (backend_initialized_flag())
    {
        throw std::runtime_error(
            "init_global_backend called more than once");
    }
    backend_initialized_flag() = true;

    static std::unique_ptr<StorageBackend> configured_backend =
        cfg.create_backend();
    backend_ptr() = configured_backend.get();
}

void reset_global_backend_for_testing()
{
    backend_initialized_flag() = false;
    backend_ptr() = &default_local_backend();
}

} // namespace diskann
