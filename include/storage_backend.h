// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "logger.h"
#include "ann_exception.h"

namespace diskann
{

// ---------------------------------------------------------------------------
// ObjectInfo: metadata about a storage object
// ---------------------------------------------------------------------------
struct ObjectInfo
{
    size_t size = 0;
    std::string last_modified; // RFC 7231 IMF-fixdate (HTTP-date, always GMT)
    // S3 ETag. For single-part, unencrypted uploads this is usually the MD5
    // digest (quoted); for multipart or some encrypted uploads it is an
    // opaque validator and must not be interpreted as a whole-object MD5.
    std::string md5sum;
};

// ---------------------------------------------------------------------------
// ListEntry: a single entry returned by StorageBackend::list()
// ---------------------------------------------------------------------------
struct ListEntry
{
    std::string key;      // full object key (or local path)
    size_t size = 0;      // 0 for directories (local)
    bool is_dir = false;  // true for directory prefixes (local or S3 delimiter)
};

// ---------------------------------------------------------------------------
// TempFile: RAII guard for temporary local files used during S3 I/O
// ---------------------------------------------------------------------------
// Usage:
//   TempFile tmp("pq_pivots_" + sp.key());
//   // ... write to tmp.path() ...
//   backend.copy_from_local(tmp.path(), sp);
//   // tmp automatically removed on scope exit (even on exception)
//
class TempFile
{
public:
    explicit TempFile(std::string filename);

    ~TempFile() {cleanup();}

    // Non-copyable, movable
    TempFile(const TempFile &) = delete;
    TempFile &operator=(const TempFile &) = delete;
    TempFile(TempFile &&o) noexcept : path_(std::move(o.path_)) { o.path_.clear(); }
    TempFile &operator=(TempFile &&o) noexcept
    {
        if (this != &o)
        {
            cleanup();
            path_ = std::move(o.path_);
            o.path_.clear();
        }
        return *this;
    }

    const std::string &path() const { return path_; }
    const char *c_str() const { return path_.c_str(); }
    // Implicit conversion so a TempFile flows into existing `const std::string&`
    // and `const char*` parameters without overloads.
    operator const std::string &() const { return path_; }

private:
    void cleanup()
    {
        if (!path_.empty())
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }

    std::string path_;
};

// ---------------------------------------------------------------------------
// Mount: a row in the mount table that routes logical paths starting with
// `logical_prefix` to a backend. An empty `logical_prefix` is the catch-all
// (matches every path). At most one catch-all should be registered.
//
// For Local mounts, `local_root` is prepended to the (full) logical path to
// form the filesystem path — so a catch-all `^=file:///scratch` turns logical
// `index/foo` into `/scratch/index/foo`, reproducing the old `local_root`
// behaviour. Absolute logical paths are returned as-is (C++ filesystem
// semantics: `fs::path(root) / "/abs"` == `/abs`).
//
// For S3 mounts, `bucket` is the S3 bucket name; the S3 object key is the
// logical path verbatim (no prefix stripping).
//
// The tmp directory (local_tmp_dir) is auto-registered as an implicit Local
// mount during init so that temp files written by raw ofstream are always
// served locally.
// ---------------------------------------------------------------------------
struct Mount
{
    enum class Kind { Local, S3 } kind = Kind::Local;
    std::string logical_prefix; // "" = catch-all
    std::string bucket;         // S3 only
    std::string local_root;     // Local only
};

// ---------------------------------------------------------------------------
// StorageConfig: all knobs needed to construct the global backends + mounts.
// ---------------------------------------------------------------------------
struct StorageConfig
{
    // Mount table (parsed from --roots). The tmp-dir mount is auto-appended
    // during init, so callers don't need to add it here.
    std::vector<Mount> mounts;

    // S3 connection (shared by all S3 mounts — one AWS client)
    std::string s3_endpoint;   // for non-AWS S3-compatible (e.g. MinIO)
    std::string s3_region = "us-east-1";
    std::string s3_access_key; // empty = use default credentials chain
    std::string s3_secret_key;

    // S3 tuning
    // Preferred/minimum multipart part size. Writers with a known large
    // expected size increase it automatically to stay within S3's 10,000-part limit.
    size_t s3_part_size = 20ULL * 1024 * 1024; // 20 MiB
    size_t s3_multipart_buffers = 5;          // number of async upload buffers

    // S3 logging
    std::string s3_log_level = "Off";  // AWS SDK log level: Off,Fatal,Error,Warn,Info,Debug,Trace
    bool s3_log_stderr = false;         // true = log to stderr; false = log to file (default)

    // S3 timeouts (milliseconds).  0 = use SDK default.
    long s3_connect_timeout_ms = 10000;  // TCP connect timeout (10 s)
    long s3_request_timeout_ms = 60000;  // full request timeout (60 s)
    int  s3_max_retries = 3;             // retry count for transient errors

    // When true and no s3_access_key is set, use anonymous access
    // (for public buckets).  When false (the default), the AWS default
    // credential chain is used (AWS_ACCESS_KEY_ID, profile, IMDS, etc.).
    bool s3_use_anon_creds = false;

    // Cache / tmp
    std::string local_cache_dir; // where ensure_local() stores downloads
    std::string local_tmp_dir;   // where intermediate files go (auto-mounted)

    bool has_s3() const;
};

// ---------------------------------------------------------------------------
// StoragePath: a fully-resolved locator built by resolve_storage().
//
// For Local paths, `local_path()` is the absolute filesystem path ready to
// stat/open. For S3 paths, `bucket()` + `key()` identify the object.
//
// Production code must obtain StoragePath instances from resolve_storage()
// (which also selects the backend). The public constructors exist for unit
// tests that exercise a backend in isolation.
// ---------------------------------------------------------------------------
class StoragePath
{
public:
    enum class Kind { Local, S3 };

    StoragePath() = default;

    // Local: absolute fs path.
    explicit StoragePath(std::string local_path)
        : kind_(Kind::Local), local_path_(std::move(local_path)) {}

    // S3: bucket + object key.
    StoragePath(std::string bucket, std::string key)
        : kind_(Kind::S3), bucket_(std::move(bucket)), key_(std::move(key)) {}

    Kind kind() const { return kind_; }
    bool is_local() const { return kind_ == Kind::Local; }
    bool is_s3() const { return kind_ == Kind::S3; }

    const std::string &local_path() const { return local_path_; }
    const std::string &bucket() const { return bucket_; }
    const std::string &key() const { return key_; }

private:
    Kind kind_ = Kind::Local;
    std::string local_path_;
    std::string bucket_;
    std::string key_;
};

// ---------------------------------------------------------------------------
// StorageBackend: pure virtual interface
// ---------------------------------------------------------------------------
class StorageBackend
{
public:
    virtual ~StorageBackend() = default;

    // check
    virtual bool is_s3() const = 0;
    virtual const StorageConfig &config() const = 0;

    // --- Existence / metadata ---
    virtual bool exists(const StoragePath &path) = 0;
    virtual ObjectInfo head_object(const StoragePath &path) = 0;

    // --- Local resolution ---
    // For local backends, returns the resolved local path.
    // For S3, downloads to cache and returns the local cache path.
    virtual std::string ensure_local(const StoragePath &path) = 0;

    // Ensure at least the first `num_bytes` bytes of a remote object are
    // cached locally.  Cache filenames insert the byte count before the
    // file extension, so different prefix lengths coexist without collision
    // (e.g. `<stem>_328.ext`, `<stem>_808.ext`).
    //
    // Before downloading, existing suffixes for the same base are scanned — if
    // a cached file with >= `num_bytes` bytes and matching remote metadata
    // exists, it is reused without any download.  The returned file path MAY
    // therefore be larger than `num_bytes`; callers must not assume exact size.
    //
    // When `force_exact_size` is true, the scan is skipped and exactly
    // `num_bytes` are fetched, guaranteeing an exact-size cache entry.
    virtual std::string ensure_local_prefix(
        const StoragePath &path, size_t num_bytes,
        bool force_exact_size = false) = 0;

    // --- Streaming I/O ---
    virtual std::unique_ptr<std::istream> open_read(const StoragePath &path) = 0;
    // Open a stream that reads a specific byte range [start, end] (inclusive).
    // This enables efficient metadata reads over S3 without downloading the
    // entire object.
    virtual std::unique_ptr<std::istream> open_read_with_range(
        const StoragePath &path, size_t start, size_t end) = 0;
    virtual std::unique_ptr<std::ostream> open_write(const StoragePath &path, size_t expected_size = 0) = 0;
    // Explicitly finish a write and propagate errors that cannot safely be
    // thrown from a stream destructor (for example S3 multipart completion).
    virtual void finalize_write(std::ostream &stream) = 0;

    // --- Bulk operations ---
    // Copy a local file into this backend at `dst`.
    virtual void copy_from_local(const std::string &local_path, const StoragePath &dst) = 0;
    // Upload a buffer.
    virtual void put_buffer(const StoragePath &path, const char *data, size_t len) = 0;
    // Download to a local file.
    virtual void download_to_local(const StoragePath &src, const std::string &local_path) = 0;

    // --- Delete / rename ---
    virtual void remove(const StoragePath &path) = 0;
    virtual void rename(const StoragePath &from, const StoragePath &to) = 0;

    // --- Cross-backend copy (src and dst may be different backends) ---
    virtual void copy(const StoragePath &src, StorageBackend &dst_backend,
                      const StoragePath &dst) = 0;

    // --- Listing ---
    // List entries under the given prefix/directory.
    // For local backends, lists directory contents.
    // For S3, lists objects with the given prefix.
    virtual std::vector<ListEntry> list(const StoragePath &path) = 0;
};

// ---------------------------------------------------------------------------
// LocalStorageBackend: delegates to stat/ifstream/ofstream
// ---------------------------------------------------------------------------
class LocalStorageBackend : public StorageBackend
{
public:
    explicit LocalStorageBackend(const StorageConfig &cfg);

    bool is_s3() const override { return false; }
    const StorageConfig &config() const override { return config_; }

    bool exists(const StoragePath &path) override;
    ObjectInfo head_object(const StoragePath &path) override;

    std::string ensure_local(const StoragePath &path) override;
    std::string ensure_local_prefix(
        const StoragePath &path, size_t num_bytes,
        bool force_exact_size = false) override;

    std::unique_ptr<std::istream> open_read(const StoragePath &path) override;
    std::unique_ptr<std::istream> open_read_with_range(
        const StoragePath &path, size_t start, size_t end) override;
    std::unique_ptr<std::ostream> open_write(const StoragePath &path, size_t expected_size = 0) override;
    void finalize_write(std::ostream &stream) override;

    void copy_from_local(const std::string &local_path, const StoragePath &dst) override;
    void put_buffer(const StoragePath &path, const char *data, size_t len) override;
    void download_to_local(const StoragePath &src, const std::string &local_path) override;

    void remove(const StoragePath &path) override;
    void rename(const StoragePath &from, const StoragePath &to) override;

    void copy(const StoragePath &src, StorageBackend &dst_backend,
              const StoragePath &dst) override;

    std::vector<ListEntry> list(const StoragePath &path) override;

private:
    StorageConfig config_;
};

// ---------------------------------------------------------------------------
// S3StorageBackend: uses AWS SDK + local cache
// ---------------------------------------------------------------------------
class S3StorageBackend : public StorageBackend
{
public:
    explicit S3StorageBackend(const StorageConfig &cfg);
    ~S3StorageBackend() override;

    bool is_s3() const override { return true; }
    const StorageConfig &config() const override { return config_; }

    bool exists(const StoragePath &path) override;
    ObjectInfo head_object(const StoragePath &path) override;

    std::string ensure_local(const StoragePath &path) override;
    std::string ensure_local_prefix(
        const StoragePath &path, size_t num_bytes,
        bool force_exact_size = false) override;

    std::unique_ptr<std::istream> open_read(const StoragePath &path) override;
    std::unique_ptr<std::istream> open_read_with_range(
        const StoragePath &path, size_t start, size_t end) override;
    std::unique_ptr<std::ostream> open_write(const StoragePath &path, size_t expected_size = 0) override;
    void finalize_write(std::ostream &stream) override;

    void copy_from_local(const std::string &local_path, const StoragePath &dst) override;
    void put_buffer(const StoragePath &path, const char *data, size_t len) override;
    void download_to_local(const StoragePath &src, const std::string &local_path) override;

    void remove(const StoragePath &path) override;
    void rename(const StoragePath &from, const StoragePath &to) override;

    void copy(const StoragePath &src, StorageBackend &dst_backend,
              const StoragePath &dst) override;

    std::vector<ListEntry> list(const StoragePath &path) override;

    // Upload a local file to S3, choosing the most efficient mechanism
    // based on file size:
    //   < MULTIPART_THRESHOLD (64 MiB) : single PutObject (lower latency)
    //   >= MULTIPART_THRESHOLD          : TransferManager parallel multipart
    void upload_file(const std::string &local_path, const StoragePath &path);

    // Ensure the AWS SDK is initialized.  Safe to call multiple times and
    // from multiple threads.  Shutdown happens automatically via a Meyer's
    // singleton destructor during static destruction.
    static void ensure_aws_sdk();


    // Accessors for streaming upload classes (S3MultipartOutputStream).
    struct Impl;
    Impl &impl() { return *impl_; }
    const Impl &impl() const { return *impl_; }

private:
    // Single-shot PutObject from a local file
    void put_object(const std::string &local_path, const StoragePath &path);

    // Scan existing prefix-cache entries for this remote object.  Looks for
    // files named `<stem>_<N><ext>` (e.g. `data_bigann_base_12800008.u8bin`)
    // with N >= num_bytes whose cache metadata matches the remote HEAD.
    // Returns the path of the best match (smallest N >= num_bytes), or
    // empty if no hit.
    std::string scan_prefix_cache(const std::string &cache_dir,
                                  const std::string &stem,
                                  const std::string &ext,
                                  const StoragePath &path,
                                  size_t num_bytes);

    std::unique_ptr<Impl> impl_;
    StorageConfig config_;
};

// ---------------------------------------------------------------------------
// Global storage state (initialized once at program start)
// ---------------------------------------------------------------------------

// The global config (set by init_global_storage_backend). Before init, a
// default local-only config is in effect.
const StorageConfig &global_storage_config();

// One-shot initialiser. Builds the mount table (auto-appending a tmp-dir
// mount), creates the Local and (if any S3 mount exists) S3 backends.
// Throws if called twice.
void init_global_storage_backend(const StorageConfig &cfg);

// Reset to the default local-only state (no mounts, S3 disabled).
// Intended for unit tests that need to switch configs between test cases.
void reset_global_storage_backend_for_testing();

// Resolve a logical path to (backend, StoragePath).
//
// Routing:
//   1. Longest-prefix match against explicit mounts (non-empty
//      logical_prefix), including the auto tmp mount.
//   2. No explicit mount match and the path is absolute ->
//      LocalStorageBackend with local_path = logical (the absolute-path
//      fallback).  Catch-all mounts do not swallow absolute paths.
//   3. No explicit mount match and the path is relative -> use the
//      catch-all mount (empty logical_prefix), if one exists.
//   4. No match at all -> throw.
//
// All path-taking free functions in utils.h (file_exists, get_bin_metadata,
// load_bin, ...) route through this.
struct ResolvedPath
{
    StorageBackend &backend;
    StoragePath path;
};
ResolvedPath resolve_storage(const std::string &logical_path);

// Convenience: resolve a logical path and download it to a local path via
// the backend's ensure_local(). For local paths, returns the path as-is.
// Use this for APIs that require a raw filesystem path (e.g. cached_ifstream,
// mmap, std::ifstream).
inline std::string ensure_local_path(const std::string &logical_path)
{
    auto rp = resolve_storage(logical_path);
    return rp.backend.ensure_local(rp.path);
}

// Parse a --roots spec "[^<prefix>=]<uri>" into a Mount.
// URI schemes: s3://<bucket> (S3 mount, bucket name only),
//              file://<dir> or <dir> (local mount, local_root = <dir>).
// Throws on malformed input.
Mount parse_mount_spec(const std::string &spec);

} // namespace diskann
