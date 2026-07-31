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
///   codebook        -> "_pq_pivots.bin" (+ ".meta")  [train_codec]
///   compressed      -> "_pq_compressed.bin"          [encode_base]
///   mem_index       -> "_mem.index"                   [build_graph]
///   disk_index      -> "_disk.index"                  [create_disc_layout]
///   medoids         -> "_medoids.bin"                 [build_graph]
///   centroids       -> "_centroids.bin"               [build_graph]
///   starters        -> "_starters.bin"                [train_starters]
///   starters_graph  -> "_starters.bin_graph.bin"      [assign_starters]
enum class Artifact : uint8_t
{
    codebook = 0,
    compressed,
    mem_index,
    disk_index,
    medoids,
    centroids,
    starters,
    starters_graph,
    kCount
};

inline constexpr size_t kArtifactCount = static_cast<size_t>(Artifact::kCount);

/// Parse an artifact name (as used on the CLI `--input_prefix name=prefix`)
/// into an `Artifact` enum value, or return `kCount` on unknown name.
inline constexpr Artifact artifact_from_name(std::string_view name) noexcept
{
    if (name == "codebook")
        return Artifact::codebook;
    if (name == "compressed")
        return Artifact::compressed;
    if (name == "mem_index")
        return Artifact::mem_index;
    if (name == "disk_index")
        return Artifact::disk_index;
    if (name == "medoids")
        return Artifact::medoids;
    if (name == "centroids")
        return Artifact::centroids;
    if (name == "starters")
        return Artifact::starters;
    if (name == "starters_graph")
        return Artifact::starters_graph;
    return Artifact::kCount;
}

inline constexpr std::string_view artifact_name(Artifact a) noexcept
{
    switch (a)
    {
    case Artifact::codebook:
        return "codebook";
    case Artifact::compressed:
        return "compressed";
    case Artifact::mem_index:
        return "mem_index";
    case Artifact::disk_index:
        return "disk_index";
    case Artifact::medoids:
        return "medoids";
    case Artifact::centroids:
        return "centroids";
    case Artifact::starters:
        return "starters";
    case Artifact::starters_graph:
        return "starters_graph";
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
/// Three data artifacts — `base_path`, `query_prefix`, `gt_path` — are
/// paths (not prefix+suffix), so they live as dedicated fields rather than
/// entries in the `Artifact` enum:
///   - `base_path`     full path to the base/training data file (build input)
///   - `query_prefix`  query file prefix; the caller appends the type extension
///   - `gt_path`       full path to the ground-truth file ("null" = none)
struct index_artifacts_t
{
    std::string output_prefix;
    std::array<std::string, kArtifactCount> input_prefix{};

    /// Data-artifact paths (full paths, not prefix+suffix).
    std::string base_path;    // base/training data file
    std::string query_prefix; // query file prefix (extension appended by caller)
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
};

} // namespace diskann
