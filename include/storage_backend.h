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
    std::string last_modified; // RFC 822 format from S3
};

// ---------------------------------------------------------------------------
// TempFile: RAII guard for temporary local files used during S3 I/O
// ---------------------------------------------------------------------------
// Usage:
//   TempFile tmp(backend.config().local_tmp_dir, "pq_pivots_" + sp.logical_path());
//   // ... write to tmp.path() ...
//   backend.copy_from_local(tmp.path(), sp);
//   // tmp automatically removed on scope exit (even on exception)
//
class TempFile
{
public:
    explicit TempFile(const std::string &dir, const std::string &name)
        : path_(dir + "/" + name)
    {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), ec);
    }

    ~TempFile()
    {
        std::error_code ec;
        std::filesystem::remove(path_, ec); // ignore errors (file may not exist)
    }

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
// StorageConfig: all knobs needed to construct a backend
// ---------------------------------------------------------------------------
struct StorageConfig
{
    // Local
    std::string local_root; // base directory for local paths ("" = cwd-relative)

    // S3
    std::string s3_bucket;     // empty = local-only
    std::string s3_endpoint;   // for non-AWS S3-compatible (e.g. MinIO)
    std::string s3_region = "us-east-1";
    std::string s3_access_key; // empty = use default credentials chain
    std::string s3_secret_key;

    // S3 tuning
    size_t s3_part_size = 20ULL * 1024 * 1024; // 20 MiB default part size for multipart uploads
    size_t s3_multipart_buffers = 5;          // number of async upload buffers

    // Cache / tmp
    std::string local_cache_dir; // where ensure_local() stores downloads
    std::string local_tmp_dir;   // where intermediate files go

    bool is_s3() const { return !s3_bucket.empty(); }

    // Factory: returns the appropriate backend
    std::unique_ptr<class StorageBackend> create_backend() const;
};

// ---------------------------------------------------------------------------
// StoragePath: a logical path with optional force-local flag
// ---------------------------------------------------------------------------
class StoragePath
{
public:
    StoragePath() = default;
    StoragePath(const std::string &logical)
        : logical_path_(logical) {}

    // Static helpers
    static StoragePath from_string(const std::string &s)
    {
        return StoragePath(s);
    }

    const std::string &logical_path() const { return logical_path_; }
    std::string &mutable_logical_path() { return logical_path_; }

    bool force_local() const { return force_local_; }
    void set_force_local(bool v) { force_local_ = v; }

private:
    std::string logical_path_;
    bool force_local_ = false;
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
    // cached locally.  Cache filenames encode the byte count, so different
    // prefix lengths coexist without collision (e.g. `<mangled>_328`, `<mangled>_808`).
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
    virtual std::unique_ptr<std::ostream> open_write(const StoragePath &path) = 0;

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
    std::unique_ptr<std::ostream> open_write(const StoragePath &path) override;

    void copy_from_local(const std::string &local_path, const StoragePath &dst) override;
    void put_buffer(const StoragePath &path, const char *data, size_t len) override;
    void download_to_local(const StoragePath &src, const std::string &local_path) override;

    void remove(const StoragePath &path) override;
    void rename(const StoragePath &from, const StoragePath &to) override;

    void copy(const StoragePath &src, StorageBackend &dst_backend,
              const StoragePath &dst) override;

    // Resolve a logical path to an absolute local path.
    std::string resolve(const StoragePath &path) const;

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
    std::unique_ptr<std::ostream> open_write(const StoragePath &path) override;

    void copy_from_local(const std::string &local_path, const StoragePath &dst) override;
    void put_buffer(const StoragePath &path, const char *data, size_t len) override;
    void download_to_local(const StoragePath &src, const std::string &local_path) override;

    void remove(const StoragePath &path) override;
    void rename(const StoragePath &from, const StoragePath &to) override;

    void copy(const StoragePath &src, StorageBackend &dst_backend,
              const StoragePath &dst) override;

    // Upload a local file to S3, choosing the most efficient mechanism
    // based on file size:
    //   < MULTIPART_THRESHOLD (64 MiB) : single PutObject (lower latency)
    //   >= MULTIPART_THRESHOLD          : TransferManager parallel multipart
    void upload_file(const std::string &local_path, const StoragePath &path);


    // Accessors for streaming upload classes (S3MultipartOutputStream).
    struct Impl;
    Impl &impl() { return *impl_; }
    const Impl &impl() const { return *impl_; }

private:
    // Single-shot PutObject from a local file
    void put_object(const std::string &local_path, const StoragePath &path);

    // Scan existing prefix-cache entries for this remote object.  Looks for
    // files named `<base>_<N>` with N >= num_bytes whose cache metadata
    // matches the remote HEAD.  Returns the path of the best match (largest
    // N <= some cap, or smallest N >= num_bytes), or empty if no hit.
    std::string scan_prefix_cache(const std::string &base,
                                  const StoragePath &path,
                                  size_t num_bytes);

    std::unique_ptr<Impl> impl_;
    StorageConfig config_;
};

// ---------------------------------------------------------------------------
// Global storage config singleton (initialized once at program start)
// ---------------------------------------------------------------------------
StorageConfig &global_storage_config();

// Convenience accessor: returns the backend created from global_storage_config().
// Must only be called after init_global_backend() (or never, in which case a
// default LocalStorageBackend is lazily initialised on first call).
StorageBackend &global_storage_backend();

// One-shot initialiser. Called once at program start (typically in
// build_disk_index.cpp main()) when S3 is configured. It replaces the
// default local-only backend with the configured one. Throws if called twice.
void init_global_storage_backend(const StorageConfig &cfg);

// Reset global_backend() to the default local-only backend.
// Intended for unit tests that need to switch backends between test cases.
void reset_global_storage_backend_for_testing();

} // namespace diskann
