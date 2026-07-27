// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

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
#include <boost/circular_buffer.hpp>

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
// LocalStorageBackend
// ============================================================================
LocalStorageBackend::LocalStorageBackend(const StorageConfig &cfg)
    : config_(cfg)
{
}

bool LocalStorageBackend::exists(const StoragePath &path)
{
    std::string local = path.local_path();
    std::error_code ec;
    return fs::exists(local, ec);
}

ObjectInfo LocalStorageBackend::head_object(const StoragePath &path)
{
    std::string local = path.local_path();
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
    return path.local_path();
}

std::string LocalStorageBackend::ensure_local_prefix(
    const StoragePath &path, size_t num_bytes,
    bool force_exact_size)
{
    (void)num_bytes;
    (void)force_exact_size;
    return path.local_path();
}

std::unique_ptr<std::istream> LocalStorageBackend::open_read(const StoragePath &path)
{
    std::string local = path.local_path();
    auto stream = std::make_unique<std::ifstream>(local, std::ios::binary);
    if (!stream->is_open())
        throw diskann::ANNException("LocalStorageBackend::open_read: cannot open " + local, -1);
    return stream;
}

std::unique_ptr<std::istream> LocalStorageBackend::open_read_with_range(
    const StoragePath &path, size_t start, size_t end)
{
    std::string local = path.local_path();
    auto stream = std::make_unique<std::ifstream>(local, std::ios::binary);
    if (!stream->is_open())
        throw diskann::ANNException("LocalStorageBackend::open_read_with_range: cannot open " + local, -1);
    stream->seekg(static_cast<std::streamoff>(start));
    // For local backend we don't enforce the end bound; the caller reads what they need.
    return stream;
}

std::unique_ptr<std::ostream> LocalStorageBackend::open_write(const StoragePath &path)
{
    std::string local = path.local_path();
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
    std::string target = dst.local_path();
    std::error_code ec;
    fs::create_directories(fs::path(target).parent_path(), ec);
    fs::copy_file(local_path, target, fs::copy_options::overwrite_existing, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::copy_from_local: " + ec.message(), -1);
}

void LocalStorageBackend::put_buffer(const StoragePath &path, const char *data, size_t len)
{
    std::string local = path.local_path();
    std::error_code ec;
    fs::create_directories(fs::path(local).parent_path(), ec);
    std::ofstream ofs(local, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
        throw diskann::ANNException("LocalStorageBackend::put_buffer: cannot open " + local, -1);
    ofs.write(data, len);
}

void LocalStorageBackend::download_to_local(const StoragePath &src, const std::string &local_path)
{
    std::string source = src.local_path();
    std::error_code ec;
    fs::create_directories(fs::path(local_path).parent_path(), ec);
    fs::copy_file(source, local_path, fs::copy_options::overwrite_existing, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::download_to_local: " + ec.message(), -1);
}

void LocalStorageBackend::remove(const StoragePath &path)
{
    std::string local = path.local_path();
    std::error_code ec;
    fs::remove(local, ec);
    // Ignore "not found" errors
}

void LocalStorageBackend::rename(const StoragePath &from, const StoragePath &to)
{
    std::string src = from.local_path();
    std::string dst = to.local_path();
    std::error_code ec;
    fs::rename(src, dst, ec);
    if (ec)
        throw diskann::ANNException("LocalStorageBackend::rename: " + ec.message(), -1);
}

void LocalStorageBackend::copy(const StoragePath &src, StorageBackend &dst_backend,
                               const StoragePath &dst)
{
    std::string local_src = src.local_path();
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

// =======================================================================
// StorageProgress: throttled progress reporter for large S3 transfers.
//
//   - On a TTY: redraws a single-line progress bar with \r (every 200 ms).
//   - Off a TTY (pipe/file/log): emits a newline-terminated line at most
//     every 5 s, so logs stay readable.
//
// Small transfers (< 1 MiB) that finish within the first throttle window
// print nothing at all, keeping small-object I/O quiet.
//
// Thread-safe: AWS SDK fires DataReceived/DataSent events from its HTTP
// worker thread, so add() must be safe to call concurrently.
// =======================================================================
class StorageProgress
{
    public:
    explicit StorageProgress(std::string label)
        : label_(std::move(label)),
            tty_(::isatty(::fileno(stdout))),
            last_report_(Clock::now())
    {
    }

    StorageProgress(std::string label, size_t total)
        : label_(std::move(label)), total_(total),
            tty_(::isatty(::fileno(stdout))),
            last_report_(Clock::now())
    {
    }

    // Total may be unknown for streaming writes (e.g. multipart upload
    // fed by an ostream the caller writes to incrementally).  When unset,
    // the reporter shows transferred bytes instead of a percentage.
    void set_total(size_t total) { total_ = total; }

    void add(size_t delta)
    {
        size_t cur =
            done_.fetch_add(delta, std::memory_order_relaxed) + delta;
        maybe_report(cur);
    }

    void finish()
    {
        size_t cur = done_.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mtx_);
        if (ever_printed_ || cur >= kMinBytes)
        {
            // Avoid reprinting if the last intermediate draw already
            // showed this exact byte count (e.g. a fast transfer whose
            // final chunk landed on a throttle tick).
            if (!(ever_printed_ && last_printed_bytes_ == cur))
                print_locked(cur);
            if (tty_)
                diskann::cout << "\n" << std::flush;
        }
    }

    private:
    using Clock = std::chrono::steady_clock;

    void maybe_report(size_t bytes)
    {
        auto t = Clock::now();
        std::lock_guard<std::mutex> lk(mtx_);
        auto interval = tty_ ? kTtyInterval : kLogInterval;
        if (t - last_report_ < interval)
            return;
        last_report_ = t;
        print_locked(bytes);
        ever_printed_ = true;
    }

    static std::string human(uint64_t b)
    {
        char buf[32];
        if (b >= (1ULL << 30))
            std::snprintf(buf, sizeof(buf), "%.2f GiB",
                            b / static_cast<double>(1ULL << 30));
        else if (b >= (1ULL << 20))
            std::snprintf(buf, sizeof(buf), "%.2f MiB",
                            b / static_cast<double>(1ULL << 20));
        else if (b >= (1ULL << 10))
            std::snprintf(buf, sizeof(buf), "%.2f KiB",
                            b / static_cast<double>(1ULL << 10));
        else
            std::snprintf(buf, sizeof(buf), "%llu B",
                            static_cast<unsigned long long>(b));
        return buf;
    }

    void print_locked(size_t bytes)
    {
        std::ostringstream os;
        if (tty_)
            os << "\r";
        os << label_ << " ";
        if (total_)
        {
            double pct =
                *total_ ? static_cast<double>(bytes) /
                                static_cast<double>(*total_)
                        : 1.0;
            if (pct > 1.0)
                pct = 1.0;
            os << static_cast<int>(pct * 100) << "% (" << human(bytes)
                << "/" << human(*total_) << ")";
        }
        else
        {
            os << human(bytes);
        }
        if (!tty_)
            os << "\n";
        diskann::cout << os.str() << std::flush;
        last_printed_bytes_ = bytes;
    }

    std::string label_;
    std::optional<size_t> total_;
    std::atomic<size_t> done_{0};
    std::mutex mtx_;
    Clock::time_point last_report_;
    bool ever_printed_ = false;
    bool tty_;
    size_t last_printed_bytes_ = 0;
    static constexpr auto kTtyInterval = std::chrono::milliseconds(200);
    static constexpr auto kLogInterval = std::chrono::seconds(5);
    static constexpr size_t kMinBytes = 1ULL << 20; // 1 MiB
};

// =======================================================================
// s3_get_to_file: streaming GET that writes the response body directly to
// `local_path` via an Aws::FStream.
//
// This is the critical fix for large-object downloads: by installing a
// custom ResponseStreamFactory we override the SDK default (which buffers
// the entire body into an in-memory Aws::StringBuf).  Socket data is
// written straight to disk; only a small SDK-internal read buffer is in
// RAM at any time.
//
// `range` (e.g. "bytes=0-1048575") restricts the byte range; empty means
// the full object.  `progress` (optional) receives incremental byte
// counts via the SDK's DataReceivedEventHandler.
//
// The GetObject outcome is destroyed before this function returns, which
// closes/flushes the underlying FStream, so the file is complete on disk
// when the call returns.
// =======================================================================
struct GetToFileResult
{
    bool success = false;
    std::string error;
    long long content_length = 0;
    std::string last_modified; // GMT string, RFC 1123
};

GetToFileResult s3_get_to_file(
    const std::shared_ptr<Aws::S3::S3Client> &client,
    const StoragePath &path, const std::string &local_path,
    const std::string &range, StorageProgress *progress)
{
    Aws::S3::Model::GetObjectRequest req;
    req.SetBucket(path.bucket());
    req.SetKey(path.key());
    if (!range.empty())
        req.SetRange(range);

    // Stream the response body straight to disk — never buffered in RAM.
    // The factory is invoked synchronously inside client->GetObject(),
    // so capturing local_path by reference is safe.
    req.SetResponseStreamFactory([&local_path]() {
        return Aws::New<Aws::FStream>(
            "s3_get_to_file", local_path.c_str(),
            std::ios::binary | std::ios::out | std::ios::trunc);
    });

    if (progress)
    {
        req.SetDataReceivedEventHandler(
            [progress](const Aws::Http::HttpRequest *,
                        Aws::Http::HttpResponse *, long long bytes) {
                progress->add(static_cast<size_t>(bytes));
            });
    }

    auto outcome = client->GetObject(req);
    if (progress)
        progress->finish();

    GetToFileResult r;
    if (!outcome.IsSuccess())
    {
        r.error = outcome.GetError().GetMessage();
        return r; // outcome destroyed here -> FStream closed/flushed
    }
    auto &res = outcome.GetResult();
    r.success = true;
    r.content_length = res.GetContentLength();
    r.last_modified =
        res.GetLastModified().ToGmtString("%a, %d %b %Y %H:%M:%S GMT");
    return r; // outcome destroyed -> file flushed & closed
}

} // anonymous namespace

// ============================================================================
// S3StorageBackend
// ============================================================================
struct S3StorageBackend::Impl
{
    std::shared_ptr<Aws::S3::S3Client> client;
};

S3StorageBackend::S3StorageBackend(const StorageConfig &cfg)
    : config_(cfg), impl_(std::make_unique<Impl>())
{
    AwsSdkLifecycle::ensure_initialized();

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

    diskann::cout << "S3StorageBackend: endpoint=" << config_.s3_endpoint
                  << " region=" << config_.s3_region << std::endl;
}

S3StorageBackend::~S3StorageBackend() = default;

// ---------------------------------------------------------------------------
// exists  –  HEAD
// ---------------------------------------------------------------------------
bool S3StorageBackend::exists(const StoragePath &path)
{
    Aws::S3::Model::HeadObjectRequest req;
    req.SetBucket(path.bucket());
    req.SetKey(path.key());
    auto outcome = impl_->client->HeadObject(req);
    return outcome.IsSuccess();
}

// ---------------------------------------------------------------------------
// head_object  –  HEAD + metadata
// ---------------------------------------------------------------------------
ObjectInfo S3StorageBackend::head_object(const StoragePath &path)
{
    Aws::S3::Model::HeadObjectRequest req;
    req.SetBucket(path.bucket());
    req.SetKey(path.key());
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

    std::string local_path = cache_dir + "/" + mangle(path.key());
    std::string meta_path = cache_meta_path(local_path);

    // --- Cache hit: validate against S3 HEAD ---
    if (fs::exists(local_path, ec) && fs::exists(meta_path, ec))
    {
        auto [cached_size, cached_mtime] = read_cache_meta(local_path);

        Aws::S3::Model::HeadObjectRequest head_req;
        head_req.SetBucket(path.bucket());
        head_req.SetKey(path.key());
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

    // --- Full download (streamed straight to disk — no full-body buffering) ---
    //
    // We install a custom ResponseStreamFactory that returns an Aws::FStream
    // on `local_path`, so the SDK writes socket data directly to disk.  The
    // previous implementation did `ofs << body.rdbuf()` on the *default*
    // response stream, which the SDK backs with an in-memory Aws::StringBuf —
    // i.e. the entire object was resident in RAM before being copied to disk.
    StorageProgress progress("S3 download " + path.key());
    auto res = s3_get_to_file(impl_->client, path, local_path,
                              /*range=*/"", &progress);
    if (!res.success)
    {
        throw diskann::ANNException(
            "S3StorageBackend::ensure_local: " + res.error, -1);
    }

    size_t remote_size = static_cast<size_t>(res.content_length);
    const std::string &remote_mtime = res.last_modified;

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

    std::string base = cache_dir + "/" + mangle(path.key());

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
        head_req.SetBucket(path.bucket());
        head_req.SetKey(path.key());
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

    // --- Download (streamed straight to disk — no full-body buffering) ---
    //
    // The previous implementation used open_read_with_range() + a 64 KiB
    // chunk loop.  That did NOT avoid the in-memory copy: open_read_with_range
    // calls GetObject with the SDK default response-stream factory, which
    // buffers the *entire* requested range into an in-memory Aws::StringBuf
    // before the chunk loop runs.  We now install a custom ResponseStreamFactory
    // that writes the byte range directly to `local_path`.
    size_t range_end = (num_bytes > 0) ? (num_bytes - 1) : 0;
    std::string range =
        "bytes=0-" + std::to_string(range_end);

    StorageProgress progress("S3 prefix-download " + path.key(),
                             num_bytes);
    auto res = s3_get_to_file(impl_->client, path, local_path,
                              range, &progress);
    if (!res.success)
    {
        throw diskann::ANNException(
            "S3StorageBackend::ensure_local_prefix: " + res.error, -1);
    }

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
// True streaming S3 reader.
//
// Problem: client->GetObject(req) is synchronous — curl_easy_perform() blocks
// until the *entire* response body has been downloaded, feeding chunks to the
// WriteData callback which writes them into the response body stream.  With the
// SDK default response-stream factory that stream is an in-memory StringBuf, so
// the whole object is resident in RAM before GetObject returns.  Even handing
// the caller result.GetBody() afterwards only lets them read from that buffer —
// it is not streaming from the socket.
//
// Solution: run GetObject on a worker thread and install a custom
// ResponseStreamFactory whose stream blocks when its buffer is full.  curl's
// WriteData callback then blocks too (it calls stream.write() on the same
// thread), pausing the socket read — natural backpressure.  The caller reads
// from the consumer side of the same shared ring buffer on the foreground
// thread, so only a bounded amount of data (S3_STREAM_RING_CAP) is ever in
// RAM at once, regardless of object size.
//
// Error handling: a HeadersReceivedEventHandler records whether the HTTP status
// is 2xx.  When it is not, the producer silently discards subsequent body bytes
// (the error XML) so the caller never sees them; the worker then closes the
// ring with the GetObject outcome's error message, and the consumer throws an
// ANNException on the next read.  This mirrors the old throw-on-failure
// behaviour of open_read.
//
// Cancellation: if the caller destroys the istream before draining it, the ring
// is cancelled — the producer's next write returns false, WriteData reports 0
// to curl (aborting the transfer), GetObject returns, and the worker joins.
//
// Seeking is meaningless on a live socket stream, so the reader streambuf does
// NOT override seekoff/seekpos; the std::streambuf defaults return -1 and set
// failbit, which is the correct signal.
// ============================================================================

// Bounded shared ring buffer (single producer = curl worker thread,
// single consumer = caller thread).  Uses boost::circular_buffer for the
// fixed-capacity circular storage (no manual head/tail/wrap arithmetic, one
// allocation for the ring's lifetime).  boost::circular_buffer is NOT
// thread-safe and its default behavior when full is to *overwrite* the front
// (the opposite of backpressure), so push() gates insertion on reserve() and
// blocks via condition variables instead.
constexpr size_t S3_STREAM_RING_CAP = 4ULL * 1024 * 1024; // 4 MiB in flight

struct S3StreamRing
{
    boost::circular_buffer<char> cb;
    bool closed = false;         // producer finished (see `error`)
    bool cancelled = false;      // consumer gave up — abort producer
    bool error = false;         // closed due to failure
    std::string error_msg;
    // Status known after headers (set by HeadersReceivedEventHandler on the
    // worker thread).  When the response is not 2xx the producer discards body
    // bytes so the error XML is never delivered to the caller.
    bool status_known = false;
    bool status_ok = false;
    mutable std::mutex mtx;
    std::condition_variable not_full;
    std::condition_variable not_empty;

    explicit S3StreamRing(size_t cap) : cb(cap) {}

    // Producer: push n bytes.  Blocks while the ring is full.  Returns false
    // if the ring was cancelled or closed (caller should abort the transfer).
    bool push(const char *data, size_t n)
    {
        std::unique_lock<std::mutex> lk(mtx);
        // For non-2xx responses, silently drop the (error) body — the worker
        // will report the failure via close().
        if (status_known && !status_ok)
            return true;
        size_t pushed = 0;
        while (pushed < n)
        {
            not_full.wait(lk, [this] {
                return cb.reserve() > 0 || cancelled || closed;
            });
            if (cancelled || closed)
                return false;
            // Re-check status in case headers arrived while we were waiting.
            if (status_known && !status_ok)
                return true;
            // insert(end, first, last) is safe: we never insert more than
            // reserve(), so the overwrite-when-full path cannot trigger.
            size_t to_insert = std::min(n - pushed, cb.reserve());
            cb.insert(cb.end(), data + pushed, data + pushed + to_insert);
            pushed += to_insert;
            not_empty.notify_one();
        }
        return true;
    }

    // Consumer: read up to n bytes into dst.  Blocks until at least one byte is
    // available or the ring is closed.  Returns bytes read; 0 means EOF.
    size_t pop(char *dst, size_t n)
    {
        std::unique_lock<std::mutex> lk(mtx);
        not_empty.wait(lk, [this] {
            return !cb.empty() || closed;
        });
        if (cb.empty())
            return 0; // closed and empty -> EOF (or error; checked by caller)
        size_t to_read = std::min(n, cb.size());
        // array_one()/array_two() expose the two contiguous segments so we
        // can memcpy directly — no iterator overhead.
        auto ar1 = cb.array_one();
        size_t from1 = std::min(to_read, ar1.second);
        std::memcpy(dst, ar1.first, from1);
        if (to_read > from1)
        {
            auto ar2 = cb.array_two();
            std::memcpy(dst + from1, ar2.first, to_read - from1);
        }
        cb.erase_begin(to_read); // O(1) for scalar types (pointer bump)
        not_full.notify_one();
        return to_read;
    }

    // Producer: signal completion.  If !ok, discards any buffered error body
    // so the caller never observes it.
    void close(bool ok, std::string msg)
    {
        {
            std::lock_guard<std::mutex> lk(mtx);
            closed = true;
            if (!ok)
            {
                error = true;
                error_msg = std::move(msg);
                cb.clear();
            }
        }
        not_empty.notify_all();
        not_full.notify_all();
    }

    // Consumer: give up — wake the producer so it can abort.
    void cancel()
    {
        {
            std::lock_guard<std::mutex> lk(mtx);
            cancelled = true;
        }
        not_full.notify_all();
    }

    bool has_error() const
    {
        std::lock_guard<std::mutex> lk(mtx);
        return error;
    }
    std::string error_message() const
    {
        std::lock_guard<std::mutex> lk(mtx);
        return error_msg;
    }
};

// Producer-side streambuf installed via SetResponseStreamFactory.  curl's
// WriteData callback writes to this stream (sputn -> xsputn) and queries tellp
// before each write, so seekoff(0, cur, out) must return a valid position.
class S3ProducerStreamBuf : public std::streambuf
{
  public:
    explicit S3ProducerStreamBuf(std::shared_ptr<S3StreamRing> ring)
        : ring_(std::move(ring)) {}

  protected:
    std::streamsize xsputn(const char *s, std::streamsize n) override
    {
        if (n <= 0)
            return 0;
        if (!ring_->push(s, static_cast<size_t>(n)))
            return 0; // cancelled/closed -> sputn returns < n -> stream failbit
        pos_ += n;
        return n;
    }

    int_type overflow(int_type ch) override
    {
        if (traits_type::eq_int_type(ch, traits_type::eof()))
            return traits_type::eof();
        char c = static_cast<char>(ch);
        if (!ring_->push(&c, 1))
            return traits_type::eof();
        pos_ += 1;
        return ch;
    }

    // tellp() support: the curl write callback calls tellp() before every
    // write and aborts if it returns -1.  We report a monotonic byte counter.
    pos_type seekoff(off_type off, std::ios_base::seekdir dir,
                     std::ios_base::openmode which) override
    {
        if ((which & std::ios_base::out) &&
            dir == std::ios_base::cur && off == 0)
            return pos_;
        return pos_type(off_type(-1));
    }

    pos_type seekpos(pos_type, std::ios_base::openmode) override
    {
        return pos_type(off_type(-1));
    }

    int sync() override { return 0; }

  private:
    std::shared_ptr<S3StreamRing> ring_;
    pos_type pos_ = 0;
};

// Consumer-side streambuf returned to the caller of open_read().
class S3StreamingReadBuf : public std::streambuf
{
  public:
    explicit S3StreamingReadBuf(std::shared_ptr<S3StreamRing> ring)
        : ring_(std::move(ring))
    {
        buf_.resize(64 * 1024);
    }

    ~S3StreamingReadBuf() override { ring_->cancel(); }

  protected:
    int_type underflow() override
    {
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        size_t got = ring_->pop(buf_.data(), buf_.size());
        if (got == 0)
        {
            if (ring_->has_error())
            {
                error_msg_ = ring_->error_message();
                throw diskann::ANNException(
                    "S3 streaming read failed: " + error_msg_, -1);
            }
            return traits_type::eof();
        }
        setg(buf_.data(), buf_.data(), buf_.data() + got);
        return traits_type::to_int_type(*gptr());
    }

    // No seekoff/seekpos override: seeking a live socket stream is meaningless;
    // the std::streambuf defaults return -1 and set failbit.

  private:
    std::shared_ptr<S3StreamRing> ring_;
    std::vector<char> buf_;
    std::string error_msg_;
};

// istream wrapper that owns the ring, the read buf, and the worker future.
class S3StreamingIstream : public std::istream
{
  public:
    S3StreamingIstream(std::shared_ptr<Aws::S3::S3Client> client,
                       const StoragePath &path,
                       const std::string &range)
        : std::istream(nullptr),
          ring_(std::make_shared<S3StreamRing>(S3_STREAM_RING_CAP)),
          readbuf_(ring_)
    {
        this->rdbuf(&readbuf_);

        Aws::S3::Model::GetObjectRequest req;
        req.SetBucket(path.bucket());
        req.SetKey(path.key());
        if (!range.empty())
            req.SetRange(range);

        auto ring = ring_;
        req.SetResponseStreamFactory([ring]() {
            auto pb = Aws::MakeUnique<S3ProducerStreamBuf>(
                "S3ProducerStreamBuf", ring);
            return Aws::New<Aws::Utils::Stream::DefaultUnderlyingStream>(
                "S3ProducerStreamBuf", std::move(pb));
        });

        // Record HTTP status as soon as headers arrive so the producer can
        // discard error-response bodies before they reach the caller.
        req.SetHeadersReceivedEventHandler(
            [ring](const Aws::Http::HttpRequest *, Aws::Http::HttpResponse *resp) {
                bool ok = resp &&
                          static_cast<int>(resp->GetResponseCode()) / 100 == 2;
                std::lock_guard<std::mutex> lk(ring->mtx);
                ring->status_known = true;
                ring->status_ok = ok;
            });

        // Run the (synchronous, blocking) GetObject on a worker thread; curl
        // streams chunks into the ring via the producer streambuf.
        fut_ = std::async(std::launch::async,
            [client, req, ring]() mutable {
                auto outcome = client->GetObject(req);
                bool ok = outcome.IsSuccess();
                std::string err = ok ? std::string()
                                     : outcome.GetError().GetMessage();
                ring->close(ok, std::move(err));
                // outcome destroyed here -> ResponseStream -> DefaultUnderlyingStream
                // -> S3ProducerStreamBuf freed (data already copied into ring).
            });
    }

    ~S3StreamingIstream() override
    {
        // If the caller did not drain the stream, cancel so the worker's
        // producer unblocks and GetObject aborts; then join the worker.
        ring_->cancel();
        try { if (fut_.valid()) fut_.wait(); } catch (...) {}
    }

    S3StreamingIstream(const S3StreamingIstream &) = delete;
    S3StreamingIstream &operator=(const S3StreamingIstream &) = delete;

  private:
    std::shared_ptr<S3StreamRing> ring_;
    S3StreamingReadBuf readbuf_;
    std::future<void> fut_;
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
          num_buffers_(std::max<size_t>(2, backend->config().s3_multipart_buffers)),
          progress_("S3 multipart upload " + path.key())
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
            impl.client, path_.bucket(), path_.key());
        guard_ = std::make_unique<MultipartUploadGuard>(
            impl.client, path_.bucket(), path_.key(), upload_id);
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
        const std::string bucket = path_.bucket();
        const std::string key = path_.key();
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
                this->progress_.add(len); // bytes actually uploaded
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
            progress_.add(len);
            progress_.finish();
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
                impl.client, path_.bucket(), path_.key(),
                guard_->upload_id(), part_number_, active_buffer_.data(), remaining);
            parts_.push_back(std::move(cp));
            progress_.add(remaining);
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
            impl.client, path_.bucket(), path_.key(),
            guard_->upload_id(), parts_);

        guard_->dismiss(); // success – prevent abort in guard destructor
        progress_.finish();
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
    StorageProgress progress_;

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
// open_read  –  full-object GET.  Returns a truly streaming istream: GetObject
//               runs on a worker thread and curl's body callback feeds a bounded
//               ring buffer; the caller reads from it with full backpressure.
//               The entire object is never held in RAM.
// ---------------------------------------------------------------------------
std::unique_ptr<std::istream> S3StorageBackend::open_read(const StoragePath &path)
{
    return std::make_unique<S3StreamingIstream>(
        impl_->client, path, /*range=*/"");
}

// ---------------------------------------------------------------------------
// open_read_with_range  –  byte-range GET, truly streaming (see open_read).
// ---------------------------------------------------------------------------
std::unique_ptr<std::istream> S3StorageBackend::open_read_with_range(
    const StoragePath &path, size_t start, size_t end)
{
    std::string range =
        "bytes=" + std::to_string(start) + "-" + std::to_string(end);
    return std::make_unique<S3StreamingIstream>(
        impl_->client, path, range);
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
    req.SetBucket(path.bucket());
    req.SetKey(path.key());
    req.SetBody(body);

    // Progress reporting (throttled; quiet for small files).
    size_t total = 0;
    {
        std::error_code sec;
        auto sz = fs::file_size(local_path, sec);
        if (!sec)
            total = static_cast<size_t>(sz);
    }
    StorageProgress progress("S3 upload " + path.key(), total);
    req.SetDataSentEventHandler(
        [&progress](const Aws::Http::HttpRequest *, long long bytes) {
            progress.add(static_cast<size_t>(bytes));
        });

    auto outcome = impl_->client->PutObject(req);
    progress.finish();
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
        path.bucket(),
        path.key(),
        "application/octet-stream",
        Aws::Map<Aws::String, Aws::String>());

    // Poll the handle for progress until the transfer finishes.
    // (TransferHandle has no per-chunk callback; polling GetBytesTransferred()
    //  is the supported way to report progress from TransferManager.)
    {
        const size_t total = static_cast<size_t>(fsize);
        StorageProgress progress("S3 upload " + path.key(), total);
        constexpr auto kPollInterval = std::chrono::milliseconds(250);
        uint64_t last = 0;
        for (;;)
        {
            uint64_t cur = handle->GetBytesTransferred();
            if (cur > last)
            {
                progress.add(static_cast<size_t>(cur - last));
                last = cur;
            }
            auto status = handle->GetStatus();
            if (status == Aws::Transfer::TransferStatus::COMPLETED ||
                status == Aws::Transfer::TransferStatus::FAILED ||
                status == Aws::Transfer::TransferStatus::ABORTED ||
                status == Aws::Transfer::TransferStatus::CANCELED)
                break;
            std::this_thread::sleep_for(kPollInterval);
        }
        progress.finish();
    }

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
    req.SetBucket(path.bucket());
    req.SetKey(path.key());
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
//
// Streams the response body straight to disk via a custom ResponseStreamFactory
// (Aws::FStream).  The entire object is never held in RAM — the previous
// `ofs << body.rdbuf()` implementation relied on the SDK default response
// stream, which buffers the full body into an in-memory Aws::StringBuf.
// ---------------------------------------------------------------------------
void S3StorageBackend::download_to_local(const StoragePath &src, const std::string &local_path)
{
    std::error_code ec;
    fs::create_directories(fs::path(local_path).parent_path(), ec);

    StorageProgress progress("S3 download " + src.key());
    auto res = s3_get_to_file(impl_->client, src, local_path,
                              /*range=*/"", &progress);
    if (!res.success)
    {
        throw diskann::ANNException(
            "S3StorageBackend::download_to_local: " + res.error, -1);
    }
}

// ---------------------------------------------------------------------------
// remove  –  DELETE
// ---------------------------------------------------------------------------
void S3StorageBackend::remove(const StoragePath &path)
{
    Aws::S3::Model::DeleteObjectRequest req;
    req.SetBucket(path.bucket());
    req.SetKey(path.key());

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
    copy_req.SetBucket(to.bucket());
    copy_req.SetKey(to.key());
    copy_req.SetCopySource(from.bucket() + "/" + from.key());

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
        if (src.bucket() == dst.bucket())
        {
            Aws::S3::Model::CopyObjectRequest req;
            req.SetBucket(dst.bucket());
            req.SetKey(dst.key());
            req.SetCopySource(src.bucket() + "/" + src.key());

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
        tmp_dir = std::filesystem::temp_directory_path().string();
    std::string tmp_path = tmp_dir + "/s3_copy_" + mangle(src.key());

    download_to_local(src, tmp_path);
    dst_backend.copy_from_local(tmp_path, dst);

    std::error_code ec;
    fs::remove(tmp_path, ec);
}

// ============================================================================
// Global storage state: mount table + Local/S3 backend singletons
// ============================================================================
namespace {
struct GlobalStorageState {
    StorageConfig config;
    std::vector<Mount> mounts; // includes auto tmp mount
    std::unique_ptr<LocalStorageBackend> local;
    std::unique_ptr<S3StorageBackend> s3; // null if no S3 mounts
    bool initialized = false;
};

GlobalStorageState &global_state()
{
    static GlobalStorageState state;
    return state;
}

// The default (pre-init) state: no mounts, local-only.  We still need a
// LocalStorageBackend instance so resolve_storage() works before init.
LocalStorageBackend &default_local_backend()
{
    static StorageConfig empty_cfg;
    static LocalStorageBackend backend(empty_cfg);
    return backend;
}

// Canonicalise a directory path to a lexically-normal absolute path
// without a trailing slash, so prefix comparisons are well-defined.
std::string canonicalise_dir(const std::string &d)
{
    std::string result = d.empty() ? std::filesystem::temp_directory_path().string() : d;
    if (!result.empty() && result.back() == '/')
        result.pop_back();
    return result;
}
} // anonymous namespace

bool StorageConfig::has_s3() const
{
    for (const auto &m : mounts)
        if (m.kind == Mount::Kind::S3)
            return true;
    return !s3_endpoint.empty();
}

const StorageConfig &global_storage_config()
{
    return global_state().config;
}

void init_global_storage_backend(const StorageConfig &cfg)
{
    auto &s = global_state();
    if (s.initialized)
        throw std::runtime_error("init_global_storage_backend called more than once");

    s.config = cfg;
    s.mounts = cfg.mounts;

    // Default the tmp directory to the system temp dir if not provided.
    // This ensures local_tmp_dir is never empty downstream.
    if (s.config.local_tmp_dir.empty())
        s.config.local_tmp_dir = std::filesystem::temp_directory_path().string();

    // Auto-register the tmp directory as an implicit Local mount so that
    // temp files written by raw ofstream are always served locally.
    // The tmp dir is canonicalised to an absolute path; it matches any
    // logical path that starts with it (i.e. absolute temp file paths).
    std::string tmp = canonicalise_dir(s.config.local_tmp_dir);
    if (!tmp.empty())
    {
        Mount tmp_mount;
        tmp_mount.kind = Mount::Kind::Local;
        tmp_mount.logical_prefix = tmp;
        tmp_mount.local_root = ""; // absolute paths pass through as-is
        s.mounts.push_back(std::move(tmp_mount));
    }

    // Create the Local backend (always).
    s.local = std::make_unique<LocalStorageBackend>(cfg);

    // Create the S3 backend only if there's at least one S3 mount.
    bool need_s3 = false;
    for (const auto &m : s.mounts)
        if (m.kind == Mount::Kind::S3)
        {
            need_s3 = true;
            break;
        }
    if (need_s3)
        s.s3 = std::make_unique<S3StorageBackend>(cfg);
    else
        s.s3.reset();

    s.initialized = true;
}

void reset_global_storage_backend_for_testing()
{
    auto &s = global_state();
    s.initialized = false;
    s.config = StorageConfig{};
    s.mounts.clear();
    s.local.reset();
    s.s3.reset();
}

std::string effective_local_tmp_dir()
{
    return canonicalise_dir(global_storage_config().local_tmp_dir);
}

ResolvedPath resolve_storage(const std::string &logical_path)
{
    auto &s = global_state();

    // Pre-init fallback: no mounts -> use the default local backend.
    if (!s.initialized)
    {
        StoragePath sp(logical_path);
        return {default_local_backend(), std::move(sp)};
    }

    // Longest-prefix match against the mount table.
    const Mount *best = nullptr;
    size_t best_len = 0;
    for (const auto &m : s.mounts)
    {
        const std::string &pfx = m.logical_prefix;
        if (pfx.size() >= best_len &&
            logical_path.size() >= pfx.size() &&
            logical_path.compare(0, pfx.size(), pfx) == 0)
        {
            best = &m;
            best_len = pfx.size();
        }
    }

    if (best)
    {
        if (best->kind == Mount::Kind::Local)
        {
            std::string local = (fs::path(best->local_root) / logical_path).string();
            return {*s.local, StoragePath(std::move(local))};
        }
        else
        {
            return {*s.s3, StoragePath(best->bucket, logical_path)};
        }
    }

    // No mount matched: absolute paths fall back to LocalStorageBackend.
    if (fs::path(logical_path).is_absolute())
    {
        return {*s.local, StoragePath(logical_path)};
    }

    throw diskann::ANNException(
        "resolve_storage: no mount matches relative path '" + logical_path +
            "' and no catch-all mount is registered",
        -1);
}

TempFile::TempFile(std::string filename)
{
    path_ = effective_local_tmp_dir() + '/' + filename;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), ec);
}

// ---------------------------------------------------------------------------
// parse_mount_spec: parse a --roots entry into a Mount.
// Format: [^<prefix>=]<uri>
//   ^<prefix>=  -> logical_prefix = <prefix> (stripped of leading ^)
//   no ^...=    -> catch-all (logical_prefix = "")
// URI:
//   s3://<bucket>   -> S3 mount (bucket name only, no key prefix)
//   file://<dir>    -> Local mount, local_root = <dir>
//   <dir>           -> Local mount, local_root = <dir> (shorthand)
// ---------------------------------------------------------------------------
Mount parse_mount_spec(const std::string &spec)
{
    Mount m;
    std::string uri = spec;

    // Optional ^<prefix>= prefix
    if (!spec.empty() && spec[0] == '^')
    {
        auto eq = spec.find('=');
        if (eq == std::string::npos)
            throw diskann::ANNException(
                "parse_mount_spec: missing '=' in '" + spec + "'", -1);
        m.logical_prefix = spec.substr(1, eq - 1);
        uri = spec.substr(eq + 1);
        if (uri.empty())
            throw diskann::ANNException(
                "parse_mount_spec: empty URI in '" + spec + "'", -1);
    }

    // Parse URI scheme
    if (uri.compare(0, 5, "s3://") == 0)
    {
        m.kind = Mount::Kind::S3;
        m.bucket = uri.substr(5);
        if (m.bucket.empty())
            throw diskann::ANNException(
                "parse_mount_spec: empty bucket in '" + spec + "'", -1);
        // Reject bucket names containing '/' (no key prefixes).
        if (m.bucket.find('/') != std::string::npos)
            throw diskann::ANNException(
                "parse_mount_spec: bucket name must not contain '/' in '" + spec + "'", -1);
    }
    else if (uri.compare(0, 7, "file://") == 0)
    {
        m.kind = Mount::Kind::Local;
        m.local_root = uri.substr(7);
        if (m.local_root.empty())
            throw diskann::ANNException(
                "parse_mount_spec: empty local_root in '" + spec + "'", -1);
    }
    else
    {
        // Shorthand: treat as a local directory.
        m.kind = Mount::Kind::Local;
        m.local_root = uri;
    }

    return m;
}


} // namespace diskann
