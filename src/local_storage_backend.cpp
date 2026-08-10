// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace diskann
{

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

std::unique_ptr<std::ostream> LocalStorageBackend::open_write(const StoragePath &path, size_t expected_size)
{
    (void)expected_size;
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

void LocalStorageBackend::finalize_write(std::ostream &stream)
{
    stream.flush();
    if (!stream)
        throw diskann::ANNException("LocalStorageBackend::finalize_write: failed to flush output stream", -1);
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

std::vector<ListEntry> LocalStorageBackend::list(const StoragePath &path)
{
    std::vector<ListEntry> result;
    fs::path dir(path.local_path());

    if (!fs::exists(dir))
        throw diskann::ANNException(
            "LocalStorageBackend::list: path does not exist: " + dir.string(), -1);

    if (fs::is_regular_file(dir))
    {
        result.push_back({dir.string(), fs::file_size(dir), false});
        return result;
    }

    if (!fs::is_directory(dir))
        throw diskann::ANNException(
            "LocalStorageBackend::list: not a file or directory: " + dir.string(), -1);

    for (const auto &entry : fs::directory_iterator(dir))
    {
        ListEntry le;
        le.key = entry.path().string();
        if (entry.is_directory())
        {
            le.is_dir = true;
            le.size = 0;
        }
        else if (entry.is_regular_file())
        {
            le.size = entry.file_size();
        }
        result.push_back(std::move(le));
    }
    return result;
}

} // namespace diskann
