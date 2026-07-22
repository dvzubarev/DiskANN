// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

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
// S3StorageBackend (stub – will be fleshed out in Phase 2)
// ============================================================================
struct S3StorageBackend::Impl
{
    // AWS SDK objects will be placed here in Phase 2
};

S3StorageBackend::S3StorageBackend(const StorageConfig &cfg)
    : config_(cfg), impl_(std::make_unique<Impl>())
{
    if (config_.s3_bucket.empty())
        throw diskann::ANNException("S3StorageBackend: s3_bucket is empty", -1);
    diskann::cout << "S3StorageBackend: bucket=" << config_.s3_bucket
                  << " endpoint=" << config_.s3_endpoint
                  << " region=" << config_.s3_region << std::endl;
}

S3StorageBackend::~S3StorageBackend() = default;

bool S3StorageBackend::exists(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::exists not yet implemented");
}

ObjectInfo S3StorageBackend::head_object(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::head_object not yet implemented");
}

std::string S3StorageBackend::ensure_local(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::ensure_local not yet implemented");
}

std::unique_ptr<std::istream> S3StorageBackend::open_read(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::open_read not yet implemented");
}

std::unique_ptr<std::ostream> S3StorageBackend::open_write(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::open_write not yet implemented");
}

void S3StorageBackend::copy_from_local(const std::string &local_path, const StoragePath &dst)
{
    throw std::runtime_error("S3StorageBackend::copy_from_local not yet implemented");
}

void S3StorageBackend::put_buffer(const StoragePath &path, const char *data, size_t len)
{
    throw std::runtime_error("S3StorageBackend::put_buffer not yet implemented");
}

void S3StorageBackend::download_to_local(const StoragePath &src, const std::string &local_path)
{
    throw std::runtime_error("S3StorageBackend::download_to_local not yet implemented");
}

void S3StorageBackend::remove(const StoragePath &path)
{
    throw std::runtime_error("S3StorageBackend::remove not yet implemented");
}

void S3StorageBackend::rename(const StoragePath &from, const StoragePath &to)
{
    throw std::runtime_error("S3StorageBackend::rename not yet implemented");
}

void S3StorageBackend::copy(const StoragePath &src, StorageBackend &dst_backend,
                            const StoragePath &dst)
{
    throw std::runtime_error("S3StorageBackend::copy not yet implemented");
}

// ============================================================================
// Global singleton
// ============================================================================
StorageConfig &global_storage_config()
{
    static StorageConfig instance;
    return instance;
}

} // namespace diskann
