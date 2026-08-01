// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "storage_backend.h"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace diskann
{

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
    // Absolute paths skip catch-all mounts (empty logical_prefix) so they
    // only match mounts with a specific prefix.  If none matches, the
    // absolute-path fallback below returns a local backend.
    const bool path_is_abs = fs::path(logical_path).is_absolute();
    const Mount *best = nullptr;
    size_t best_len = 0;
    for (const auto &m : s.mounts)
    {
        const std::string &pfx = m.logical_prefix;
        if (path_is_abs && pfx.empty())
            continue; // skip catch-all for absolute paths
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
