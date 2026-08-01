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
#include <array>
#include <string>
#include <string_view>

namespace diskann
{

/// Logical artifact kinds produced/consumed by the disk-index pipeline.
///
/// Each maps to a well-known filename suffix (appended by the caller):
///   train_codec           -> "_pq_pivots.bin" (+ ".meta")  [WM_TRAIN_CODEC]
///   encode_base           -> "_pq_compressed.bin"          [WM_ENCODE_BASE]
///   build_graph           -> "_mem.index"                   [WM_BUILD_GRAPH]
///   create_disc_layout    -> "_disk.index", "_medoids.bin", "_centroids.bin" [WM_CREATE_DISC_LAYOUT]
///   train_starters        -> "_starters.bin"                [WM_TRAIN_STARTERS]
///   assign_starters       -> "_starters.bin_graph.bin"      [WM_ASSIGN_STARTERS]
///   partition_init        -> "_tempFiles_centroids.bin"     [WM_PARTITION_INIT]
///   partition_build_index -> "_tempFiles"                   [WM_PARTITION_BUILD_INDEX]
///   partition_merge       -> "_merged_mem.index", "_medoids.bin", "_centroids.bin" [WM_PARTITION_MERGE]
enum class Artifact : uint8_t
{
    train_codec = 0,
    encode_base,
    build_graph,
    create_disc_layout,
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
    if (name == "build_graph")
        return Artifact::build_graph;
    if (name == "create_disc_layout")
        return Artifact::create_disc_layout;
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

inline constexpr std::string_view artifact_name(Artifact a) noexcept
{
    switch (a)
    {
    case Artifact::train_codec:
        return "train_codec";
    case Artifact::encode_base:
        return "encode_base";
    case Artifact::build_graph:
        return "build_graph";
    case Artifact::create_disc_layout:
        return "create_disc_layout";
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

    /// Set the input prefix for artifact `a` (builder style).
    index_artifacts_t &set_input(Artifact a, std::string prefix)
    {
        input_prefix[static_cast<size_t>(a)] = std::move(prefix);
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
