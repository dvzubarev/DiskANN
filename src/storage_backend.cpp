// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/utils/stream/PreallocatedStreamBuf.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/model/AbortMultipartUploadRequest.h>
#include <aws/s3/model/CompleteMultipartUploadRequest.h>
#include <aws/s3/model/CompletedMultipartUpload.h>
#include <aws/s3/model/CompletedPart.h>
#include <aws/s3/model/CopyObjectRequest.h>
#include <aws/s3/model/CreateBucketRequest.h>
#include <aws/s3/model/CreateMultipartUploadRequest.h>
#include <aws/s3/model/DeleteObjectRequest.h>
#include <aws/s3/model/GetObjectRequest.h>
#include <aws/s3/model/HeadObjectRequest.h>
#include <aws/s3/model/PutObjectRequest.h>
#include <aws/s3/model/UploadPartRequest.h>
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

    auto lwt = fs::last_write_time(local, ec);
    if (!ec)
    {
        // C++20: file_clock -> system_clock
        auto sys_time = std::chrono::file_clock::to_sys(lwt);
        auto tt = std::chrono::system_clock::to_time_t(sys_time);
        std::ostringstream oss;
        oss << std::put_time(std::gmtime(&tt), "%a, %d %b %Y %H:%M:%S GMT");
        info.last_modified = oss.str();
    }
    return info;
}

std::string LocalStorageBackend::ensure_local(const StoragePath &path)
{
    return resolve(path);
}

std::string LocalStorageBackend::ensure_local_prefix(
    const StoragePath &path, size_t num_bytes,
    bool force_exact_size)
{
    (void)num_bytes;
    (void)force_exact_size;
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
// ensure_local  –  full download to local cache directory with HEAD-based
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

    // --- Full download ---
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

    write_cache_meta(local_path, remote_size, remote_mtime);
    return local_path;
}

// ---------------------------------------------------------------------------
// ensure_local_prefix  –  cache at least the first `num_bytes` of a remote
//                         object.  Cache filenames use `num_bytes` as tag
//                         (e.g. `<mangled>_328`).  Existing cache files with
//                         a numeric suffix >= num_bytes are scanned and
//                         reused if their remote meta matches (staleness
//                         check against the full S3 object).  When
//                         `force_exact_size` is true, the scan is skipped and
//                         exactly `num_bytes` are fetched.
// ---------------------------------------------------------------------------
std::string S3StorageBackend::ensure_local_prefix(
    const StoragePath &path, size_t num_bytes,
    bool force_exact_size)
{
    std::string cache_dir = config_.local_cache_dir;
    if (cache_dir.empty())
        cache_dir = "/tmp/diskann_cache";

    std::error_code ec;
    fs::create_directories(cache_dir, ec);

    std::string base = cache_dir + "/" + mangle(path.logical_path());

    // --- Scan existing suffix-based cache entries (unless force_exact_size) ---
    if (!force_exact_size)
    {
        std::string best = scan_prefix_cache(base, path, num_bytes);
        if (!best.empty())
            return best;
    }

    // --- Download exactly num_bytes ---
    std::string local_path = base + "_" + std::to_string(num_bytes);
    std::string meta_path = cache_meta_path(local_path);

    // Check if this exact entry is cached and still fresh (avoids a redundant download on a second call).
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
                return local_path;
        }
    }

    // --- Download ---
    size_t range_end = (num_bytes > 0) ? (num_bytes - 1) : 0;
    auto data_stream = open_read_with_range(path, 0, range_end);

    std::ofstream ofs(local_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
    {
        throw diskann::ANNException(
            "S3StorageBackend::ensure_local_prefix: cannot write " + local_path, -1);
    }

    std::vector<char> buf(64 * 1024);
    size_t remaining = num_bytes;
    while (remaining > 0)
    {
        size_t chunk = std::min(remaining, buf.size());
        data_stream->read(buf.data(), static_cast<std::streamsize>(chunk));
        ofs.write(buf.data(), static_cast<std::streamsize>(chunk));
        remaining -= chunk;
    }
    ofs.close();

    auto obj_info = head_object(path);
    write_cache_meta(local_path, obj_info.size, obj_info.last_modified);

    return local_path;
}

// ---------------------------------------------------------------------------
// scan_prefix_cache  –  look for an existing prefix-cache entry for this
//                        remote object with at least num_bytes cached.  Files
//                        named `<base>_<N>` where N is the byte count are
//                        scanned; the smallest N >= num_bytes whose cache
//                        metadata matches the remote HEAD is returned (no
//                        download needed).  Returns empty if no match.
// ---------------------------------------------------------------------------
std::string S3StorageBackend::scan_prefix_cache(
    const std::string &base,
    const StoragePath &path,
    size_t num_bytes)
{
    ObjectInfo remote;
    try { remote = head_object(path); }
    catch (...) { return {}; }

    std::error_code ec;
    std::string best;
    size_t best_n = 0;

    fs::path dir = fs::path(base).parent_path();
    std::string prefix = fs::path(base).filename().string() + "_";

    if (!fs::exists(dir, ec))
        return {};

    for (auto &entry : fs::directory_iterator(dir, ec))
    {
        if (!entry.is_regular_file(ec))
            continue;

        std::string name = entry.path().filename().string();

        // Skip non-matching files (no prefix, no numeric suffix, or cache_meta files).
        if (name.find(prefix) != 0 || name.find(".cache_meta") != std::string::npos)
            continue;

        std::string suffix = name.substr(prefix.size());
        size_t file_bytes = 0;
        try { file_bytes = std::stoul(suffix); }
        catch (...) { continue; }

        if (file_bytes < num_bytes)
            continue;

        // Check that this cache entry is still fresh.
        auto [cached_remote_size, cached_mtime] = read_cache_meta(entry.path().string());
        if (cached_remote_size != remote.size || cached_mtime != remote.last_modified)
            continue;

        // Prefer the smallest file that satisfies our requirement.
        if (best.empty() || file_bytes < best_n)
        {
            best = entry.path().string();
            best_n = file_bytes;
        }
    }

    return best;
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
// S3 multipart upload helpers – used by S3MultipartOutputStream below.
// ---------------------------------------------------------------------------

// S3 minimum part size – lower bound for s3_part_size in StorageConfig.
static constexpr size_t S3_MIN_PART_SIZE = 5ULL * 1024 * 1024; // 5 MiB

// RAII guard that aborts a multipart upload on destruction unless
// explicitly dismissed (i.e., after a successful Complete).
class MultipartUploadGuard
{
public:
    MultipartUploadGuard(std::shared_ptr<Aws::S3::S3Client> client,
                         const std::string &bucket, const std::string &key,
                         std::string upload_id)
        : client_(std::move(client)), bucket_(bucket), key_(key),
          upload_id_(std::move(upload_id)) {}

    ~MultipartUploadGuard()
    {
        if (dismissed_)
            return;
        // Best-effort abort; swallow errors.
        Aws::S3::Model::AbortMultipartUploadRequest req;
        req.SetBucket(bucket_);
        req.SetKey(key_);
        req.SetUploadId(upload_id_);
        client_->AbortMultipartUpload(req);
    }

    void dismiss() { dismissed_ = true; }
    const std::string &upload_id() const { return upload_id_; }

    // Non-copyable, non-movable
    MultipartUploadGuard(const MultipartUploadGuard &) = delete;
    MultipartUploadGuard &operator=(const MultipartUploadGuard &) = delete;

private:
    std::shared_ptr<Aws::S3::S3Client> client_;
    std::string bucket_;
    std::string key_;
    std::string upload_id_;
    bool dismissed_ = false;
};

// Upload a single part (zero-copy via PreallocatedStreamBuf).
// Returns a CompletedPart with part number and ETag.
static Aws::S3::Model::CompletedPart upload_part(
    const std::shared_ptr<Aws::S3::S3Client> &client,
    const std::string &bucket, const std::string &key,
    const std::string &upload_id, int part_number,
    const char *data, size_t len)
{
    Aws::Utils::Stream::PreallocatedStreamBuf streambuf(
        reinterpret_cast<unsigned char *>(const_cast<char *>(data)),
        static_cast<uint64_t>(len));
    auto body = Aws::MakeShared<Aws::IOStream>("upload_part", &streambuf);

    Aws::S3::Model::UploadPartRequest req;
    req.SetBucket(bucket);
    req.SetKey(key);
    req.SetUploadId(upload_id);
    req.SetPartNumber(part_number);
    req.SetContentLength(static_cast<long long>(len));
    req.SetBody(body);

    auto outcome = client->UploadPart(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3MultipartUpload: UploadPart " + std::to_string(part_number) +
                " failed: " + outcome.GetError().GetMessage(),
            -1);
    }

    Aws::S3::Model::CompletedPart cp;
    cp.SetETag(outcome.GetResult().GetETag());
    cp.SetPartNumber(part_number);
    return cp;
}

// Complete a multipart upload.
static void complete_multipart_upload(
    const std::shared_ptr<Aws::S3::S3Client> &client,
    const std::string &bucket, const std::string &key,
    const std::string &upload_id,
    const Aws::Vector<Aws::S3::Model::CompletedPart> &parts)
{
    Aws::S3::Model::CompletedMultipartUpload completed;
    for (const auto &p : parts)
        completed.AddParts(p);

    Aws::S3::Model::CompleteMultipartUploadRequest req;
    req.SetBucket(bucket);
    req.SetKey(key);
    req.SetUploadId(upload_id);
    req.SetMultipartUpload(completed);

    auto outcome = client->CompleteMultipartUpload(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3MultipartUpload: CompleteMultipartUpload failed: " +
                outcome.GetError().GetMessage(),
            -1);
    }
}

// Create a multipart upload and return the upload_id.
static std::string create_multipart_upload(
    const std::shared_ptr<Aws::S3::S3Client> &client,
    const std::string &bucket, const std::string &key)
{
    Aws::S3::Model::CreateMultipartUploadRequest req;
    req.SetBucket(bucket);
    req.SetKey(key);

    auto outcome = client->CreateMultipartUpload(req);
    if (!outcome.IsSuccess())
    {
        throw diskann::ANNException(
            "S3MultipartUpload: CreateMultipartUpload failed: " +
                outcome.GetError().GetMessage(),
            -1);
    }
    return outcome.GetResult().GetUploadId();
}

// ===========================================================================
// S3MultipartStreamBuf: a custom std::streambuf that uploads to S3 using
// multipart upload.  No temp files.  Only one part (5 MiB) in memory at a time.
//
// Design:
//   - Pool of N buffers (default 5) of s3_part_size bytes each
//   - When the active buffer fills → asynchronously upload it as a part
//     (zero-copy via PreallocatedStreamBuf) and switch to another free buffer
//   - If no free buffer is available, overflow blocks until one is recycled
//   - On destruction → upload remaining data as the final part, wait for all
//     in-flight uploads, then complete the multipart upload
//   - Lazy initiation: CreateMultipartUpload is called on first write
//   - If nothing was written, no S3 API calls are made at all
//   - If the total data fits in one part (< 5 MiB), PutObject is used
//
// Thread safety: NOT thread-safe (same as std::ostream).
// ===========================================================================
class S3MultipartStreamBuf : public std::streambuf
{
public:
    S3MultipartStreamBuf(S3StorageBackend *backend, const StoragePath &path)
        : backend_(backend), path_(path),
          part_size_(backend->config().s3_part_size),
          num_buffers_(std::max<size_t>(2, backend->config().s3_multipart_buffers))
    {
        // The active buffer is the put area; the remaining buffers form a
        // free pool used for asynchronous uploads.
        active_buffer_.resize(part_size_);
        for (size_t i = 1; i < num_buffers_; ++i)
            free_buffers_.emplace_back(part_size_);
        setp(active_buffer_.data(), active_buffer_.data() + part_size_);
    }

    ~S3MultipartStreamBuf()
    {
        try
        {
            finalize();
        }
        catch (const std::exception &e)
        {
            diskann::cerr << "S3MultipartStreamBuf::~S3MultipartStreamBuf: "
                          << e.what() << std::endl;
            if (guard_)
                guard_.reset(); // destructor aborts
        }
    }

    // Non-copyable, non-movable
    S3MultipartStreamBuf(const S3MultipartStreamBuf &) = delete;
    S3MultipartStreamBuf &operator=(const S3MultipartStreamBuf &) = delete;

protected:
    // overflow(ch) is called when the put area is full and ch needs to be
    // written.  We asynchronously upload the current buffer as a part, then
    // switch to another free buffer and store ch.
    int_type overflow(int_type ch) override
    {
        if (ch == traits_type::eof())
            return traits_type::eof();

        // Hand the full active buffer off to an async upload task.
        submit_part();

        // Acquire a free buffer (blocks if all buffers are in flight).
        active_buffer_ = acquire_free_buffer();
        setp(active_buffer_.data(), active_buffer_.data() + part_size_);
        *pptr() = static_cast<char>(ch);
        pbump(1);
        return traits_type::to_int_type(ch);
    }

    // sync() is called on flush().  We cannot upload a partial part
    // (S3 requires >= 5 MiB except for the last part), so we just
    // ensure the stream state is clean.  The data will be uploaded
    // when the buffer fills or on destruction.
    int sync() override
    {
        return 0; // success
    }

    // S3 multipart uploads are write-only and sequential.
    // Seeking is not supported.
    pos_type seekoff(off_type off, std::ios_base::seekdir dir,
                     std::ios_base::openmode which) override
    {
        throw diskann::ANNException(
            "S3MultipartStreamBuf: seekp() is not supported on S3 write streams", -1);
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override
    {
        throw diskann::ANNException(
            "S3MultipartStreamBuf: seekp() is not supported on S3 write streams", -1);
    }

private:
    // Ensure multipart upload is initiated (lazy).
    void ensure_initiated()
    {
        if (guard_)
            return;
        auto &impl = backend_->impl();
        std::string upload_id = create_multipart_upload(
            impl.client, impl.bucket, path_.logical_path());
        guard_ = std::make_unique<MultipartUploadGuard>(
            impl.client, impl.bucket, path_.logical_path(), upload_id);
    }

    // Acquire a free buffer from the pool, waiting for an in-flight upload
    // to finish (and recycling its buffer) if none is currently available.
    std::vector<char> acquire_free_buffer()
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !free_buffers_.empty(); });
        auto buf = std::move(free_buffers_.back());
        free_buffers_.pop_back();
        return buf;
    }

    // Recycle a buffer back into the free pool and notify waiters.
    void release_buffer(std::vector<char> buf)
    {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            free_buffers_.push_back(std::move(buf));
        }
        cv_.notify_one();
    }

    // Submit the current active buffer for asynchronous upload as a part.
    // Ownership of the buffer is transferred to the worker task; the task
    // recycles the buffer back into the pool once the upload completes.
    void submit_part()
    {
        size_t len = static_cast<size_t>(pptr() - pbase());
        if (len == 0)
            return;

        ensure_initiated();

        auto &impl = backend_->impl();
        auto client = impl.client;
        const std::string bucket = impl.bucket;
        const std::string key = path_.logical_path();
        const std::string upload_id = guard_->upload_id();
        part_number_++;
        const int pn = part_number_;

        // Move the active buffer into the task; it owns the data until the
        // upload completes, then returns the buffer to the free pool.
        std::vector<char> buf = std::move(active_buffer_);

        auto fut = std::async(std::launch::async,
            [this, client, bucket, key, upload_id, pn, len,
             buf = std::move(buf)]() mutable
             -> Aws::S3::Model::CompletedPart {
                auto cp = upload_part(client, bucket, key, upload_id, pn,
                                      buf.data(), len);
                this->release_buffer(std::move(buf));
                return cp;
            });

        std::lock_guard<std::mutex> lock(mtx_);
        pending_.push_back(PendingPart{pn, std::move(fut)});
    }

    // Wait for all in-flight uploads, appending their CompletedParts.
    // Throws (from future.get()) if any upload failed.
    void drain_pending()
    {
        std::vector<PendingPart> local;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            local = std::move(pending_);
            pending_.clear();
        }
        for (auto &p : local)
            parts_.push_back(p.future.get());
    }

    // Finalize: upload remaining data + complete multipart upload.
    // If nothing was written, this is a no-op.
    // If data fits in one part (< 5 MiB), uses PutObject for efficiency.
    void finalize()
    {
        if (!guard_)
        {
            // Nothing was ever written or data fits in one part.
            size_t len = static_cast<size_t>(pptr() - pbase());
            if (len == 0)
                return;
            // Entire object fits in one part. Use put_buffer.
            backend_->put_buffer(path_, active_buffer_.data(), len);
            return;
        }

        // Upload remaining data as the final part (synchronous; it is the
        // last part and keeps ordering simple).
        size_t remaining = static_cast<size_t>(pptr() - pbase());
        if (remaining > 0)
        {
            auto &impl = backend_->impl();
            part_number_++;
            auto cp = upload_part(
                impl.client, impl.bucket, path_.logical_path(),
                guard_->upload_id(), part_number_, active_buffer_.data(), remaining);
            parts_.push_back(std::move(cp));
        }

        // Wait for all async uploads to finish.
        drain_pending();

        // S3 requires parts ordered by part number in CompleteMultipartUpload.
        std::sort(parts_.begin(), parts_.end(),
            [](const Aws::S3::Model::CompletedPart &a,
               const Aws::S3::Model::CompletedPart &b) {
                return a.GetPartNumber() < b.GetPartNumber();
            });

        auto &impl = backend_->impl();
        complete_multipart_upload(
            impl.client, impl.bucket, path_.logical_path(),
            guard_->upload_id(), parts_);

        guard_->dismiss(); // success – prevent abort in guard destructor
    }

    // An in-flight (or completed) async upload.
    struct PendingPart
    {
        int part_number;
        std::future<Aws::S3::Model::CompletedPart> future;
    };

    S3StorageBackend *backend_;
    StoragePath path_;
    size_t part_size_;
    size_t num_buffers_;
    std::vector<char> active_buffer_;
    int part_number_ = 0;
    Aws::Vector<Aws::S3::Model::CompletedPart> parts_;
    std::unique_ptr<MultipartUploadGuard> guard_;

    // Buffer pool + async-upload bookkeeping (shared with worker threads).
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<std::vector<char>> free_buffers_;
    std::vector<PendingPart> pending_;
};

// ===========================================================================
// S3MultipartOutputStream: a thin std::ostream wrapper around
// S3MultipartStreamBuf.  No temp files.  No full-content buffering.
// ===========================================================================
class S3MultipartOutputStream : public std::ostream
{
public:
    S3MultipartOutputStream(const StoragePath &path, S3StorageBackend *backend)
        : std::ostream(&buf_), buf_(backend, path) {}

    // Non-copyable, non-movable
    S3MultipartOutputStream(const S3MultipartOutputStream &) = delete;
    S3MultipartOutputStream &operator=(const S3MultipartOutputStream &) = delete;

private:
    S3MultipartStreamBuf buf_;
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
// open_write  –  returns a streaming output stream (no temp files, no
//                full-content buffering).  Uses multipart upload under the
//                hood: 5 MiB buffer, uploaded as parts, completed on close.
// ---------------------------------------------------------------------------
std::unique_ptr<std::ostream> S3StorageBackend::open_write(const StoragePath &path)
{
    return std::make_unique<S3MultipartOutputStream>(path, this);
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

StorageBackend &global_storage_backend()
{
    return *backend_ptr();
}

void init_global_storage_backend(const StorageConfig &cfg)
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

void reset_global_storage_backend_for_testing()
{
    backend_initialized_flag() = false;
    backend_ptr() = &default_local_backend();
}

} // namespace diskann
