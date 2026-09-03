// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// Logical artifact routing for the disk-index build/search pipeline.
///
/// Historically every build step and the search driver derived *all* artifact
/// locations from a single `index_path_prefix` string, assuming every file
/// (`_pq_pivots.bin`, `_mem.index`, `_disk.index`, `_medoids.bin`,
/// `_starters.bin`, ...) lived under that one prefix. That assumption breaks
/// once artifacts are produced by independent, separately-cached pipeline
/// steps (each writing to its own directory / S3 key prefix) — exactly the
/// scenario the S3 backend needs to support.
///
/// `index_artifacts_t` replaces the single prefix with a small routing table:
/// one *output* prefix (where the current step writes its products) and an
/// optional per-artifact *input* prefix (where to read a given artifact from
/// when it was produced by an earlier step). `resolve(artifact)` returns the
/// prefix to use for that artifact — the input prefix if set, otherwise the
/// output prefix. The caller still appends the well-known filename suffix
/// (e.g. `"_pq_pivots.bin"`), exactly as before; the resolver only routes the
/// *prefix*, it does not know filenames.
///
/// In single-prefix mode (no input prefixes set) `resolve(...)` always
/// returns `output_prefix`, so every existing invocation keeps behaving
/// identically.

#pragma once

#include <cstdint>
#include <limits>
#include <array>
#include <string>
#include <string_view>
#include <unordered_map>

namespace diskann
{

/// Logical artifact kinds produced/consumed by the disk-index pipeline.
///
/// Each maps to a well-known filename suffix (appended by the caller):
///   train_codec           -> "_pq_pivots.bin" (+ ".meta")  [WM_TRAIN_CODEC]
///   encode_base           -> "_pq_compressed.bin"          [WM_ENCODE_BASE]
///   train_disk_codec      -> "_disk_vector_codec.faiss" (+ metadata) [WM_TRAIN_DISK_CODEC]
///   encode_disk_base      -> "_disk_encoded_vectors.bin" (+ metadata) [WM_ENCODE_DISK_BASE]
///   build_graph           -> "_mem.index"                   [WM_BUILD_GRAPH]
///   create_disc_layout    -> "_disk.index", "_medoids.bin", "_centroids.bin" [WM_CREATE_DISC_LAYOUT]
///   assign_points_to_blocks -> "_idx2block_map.ibin", "_block2idx_map.ibin" [WM_ASSIGN_POINTS_TO_BLOCKS]
///   assign_base_points_to_centers -> "_starters.bin_assignments.ibin" [WM_ASSIGN_BASE_POINTS_TO_CENTERS]
///   train_starters        -> "_starters.bin"                [WM_TRAIN_STARTERS]
///   assign_starters       -> "_starters.bin_graph.bin"      [WM_ASSIGN_STARTERS]
///   partition_init        -> "_tempFiles_centroids.bin"     [WM_PARTITION_INIT]
///   partition_build_index -> "_tempFiles"                   [WM_PARTITION_BUILD_INDEX]
///   partition_merge       -> "_merged_mem.index", "_medoids.bin", "_centroids.bin" [WM_PARTITION_MERGE]
enum class Artifact : uint8_t
{
    train_codec = 0,
    encode_base,
    train_disk_codec,
    encode_disk_base,
    build_graph,
    create_disc_layout,
    assign_points_to_blocks,
    assign_base_points_to_centers,
    train_starters,
    assign_starters,
    partition_init,
    partition_build_index,
    partition_merge,
    encode_ext,
    kCount
};

inline constexpr size_t kArtifactCount = static_cast<size_t>(Artifact::kCount);

/// Parse an artifact name (as used on the CLI `--input_prefix name=prefix`)
/// into an `Artifact` enum value, or return `kCount` on unknown name.
inline constexpr Artifact artifact_from_name(std::string_view name) noexcept
{
    if (name == "train_codec")
        return Artifact::train_codec;
    if (name == "encode_base")
        return Artifact::encode_base;
    if (name == "train_disk_codec")
        return Artifact::train_disk_codec;
    if (name == "encode_disk_base")
        return Artifact::encode_disk_base;
    if (name == "build_graph")
        return Artifact::build_graph;
    if (name == "create_disc_layout")
        return Artifact::create_disc_layout;
    if (name == "assign_points_to_blocks")
        return Artifact::assign_points_to_blocks;
    if (name == "assign_base_points_to_centers")
        return Artifact::assign_base_points_to_centers;
    if (name == "train_starters")
        return Artifact::train_starters;
    if (name == "assign_starters")
        return Artifact::assign_starters;
    if (name == "partition_init")
        return Artifact::partition_init;
    if (name == "partition_build_index")
        return Artifact::partition_build_index;
    if (name == "partition_merge")
        return Artifact::partition_merge;
    if (name == "encode_ext")
        return Artifact::encode_ext;
    return Artifact::kCount;
}

inline constexpr std::string_view artifact_name(Artifact a) noexcept;

/// Parse a dynamically named partition-build artifact
/// (`partition_build_index<p>`). Returns false for all other names.
inline bool partition_build_index_from_name(std::string_view name, size_t &partition) noexcept
{
    constexpr std::string_view base = "partition_build_index";
    if (!name.starts_with(base) || name.size() == base.size())
        return false;

    size_t value = 0;
    for (char c : name.substr(base.size()))
    {
        if (c < '0' || c > '9' || value > (std::numeric_limits<size_t>::max() - (c - '0')) / 10)
            return false;
        value = value * 10 + static_cast<size_t>(c - '0');
    }
    partition = value;
    return true;
}

inline constexpr std::string_view artifact_name(Artifact a) noexcept
{
    switch (a)
    {
    case Artifact::train_codec:
        return "train_codec";
    case Artifact::encode_base:
        return "encode_base";
    case Artifact::train_disk_codec:
        return "train_disk_codec";
    case Artifact::encode_disk_base:
        return "encode_disk_base";
    case Artifact::build_graph:
        return "build_graph";
    case Artifact::create_disc_layout:
        return "create_disc_layout";
    case Artifact::assign_points_to_blocks:
        return "assign_points_to_blocks";
    case Artifact::assign_base_points_to_centers:
        return "assign_base_points_to_centers";
    case Artifact::train_starters:
        return "train_starters";
    case Artifact::assign_starters:
        return "assign_starters";
    case Artifact::partition_init:
        return "partition_init";
    case Artifact::partition_build_index:
        return "partition_build_index";
    case Artifact::partition_merge:
        return "partition_merge";
    case Artifact::encode_ext:
        return "encode_ext";
    default:
        return "<unknown>";
    }
}

/// Routing table for pipeline artifact locations.
///
/// `output_prefix` is where the current step writes its products. `input_prefix`
/// optionally overrides the prefix used to *read* a specific artifact produced
/// by an earlier step. `resolve(a)` returns the input prefix if set, otherwise
/// `output_prefix`. Callers append the well-known filename suffix to the
/// returned prefix; the resolver never touches filenames.
///
/// Three data artifacts — `base_path`, `query_path`, `gt_path` — are
/// paths (not prefix+suffix), so they live as dedicated fields rather than
/// entries in the `Artifact` enum:
///   - `base_path`     full path to the base/training data file (build input)
///   - `query_path`    full path to the query file
///   - `gt_path`       full path to the ground-truth file ("null" = none)
struct index_artifacts_t
{
    std::string output_prefix;
    std::array<std::string, kArtifactCount> input_prefix{};
    // Prefix overrides for dynamically named artifacts, such as
    // partition_build_index0, partition_build_index1, ... .
    std::unordered_map<std::string, std::string> named_input_prefix;

    /// Data-artifact paths (full paths, not prefix+suffix).
    std::string base_path;    // base/training data file
    std::string query_path;   // full path to query file
    std::string gt_path;      // ground-truth file ("null" = no GT)

    /// Prefix for artifact `a`: its input prefix if set, else `output_prefix`.
    std::string resolve(Artifact a) const
    {
        const auto &p = input_prefix[static_cast<size_t>(a)];
        return p.empty() ? output_prefix : p;
    }

    /// Prefix for a dynamically named instance of an artifact.  This is used
    /// for independently stored partition-build shard indices: instance p is
    /// named `partition_build_index<p>`.
    std::string resolve(Artifact a, size_t p) const
    {
        std::string name = std::string(artifact_name(a)) + std::to_string(p);
        const auto it = named_input_prefix.find(name);
        return it == named_input_prefix.end() ? resolve(a) : it->second;
    }

    /// Set the input prefix for artifact `a` (builder style).
    index_artifacts_t &set_input(Artifact a, std::string prefix)
    {
        input_prefix[static_cast<size_t>(a)] = std::move(prefix);
        return *this;
    }

    /// Set an override for a dynamically named artifact instance.
    index_artifacts_t &set_input(Artifact a, size_t p, std::string prefix)
    {
        named_input_prefix[std::string(artifact_name(a)) + std::to_string(p)] = std::move(prefix);
        return *this;
    }

    /// Set a parsed dynamic artifact name (for example,
    /// `partition_build_index3`).
    index_artifacts_t &set_named_input(std::string name, std::string prefix)
    {
        named_input_prefix[std::move(name)] = std::move(prefix);
        return *this;
    }

    /// Whether an input prefix was explicitly set for artifact `a`.
    bool has_input(Artifact a) const { return !input_prefix[static_cast<size_t>(a)].empty(); }

    /// Resolve the artifact that produces the in-memory Vamana index.
    ///
    /// In partitioned builds, `partition_merge` produces the merged mem index.
    /// In non-partitioned builds, `build_graph` produces it.
    /// This helper probes `partition_merge` first, falling back to `build_graph`.
    Artifact mem_index_artifact() const
    {
        return has_input(Artifact::partition_merge) ? Artifact::partition_merge : Artifact::build_graph;
    }

    /// Resolve the full path (prefix + suffix) for the in-memory Vamana index.
    std::string resolve_mem_index() const
    {
        return resolve(mem_index_artifact()) + "_mem.index";
    }
};

void log_artifacts(const index_artifacts_t &artifacts);

} // namespace diskann
