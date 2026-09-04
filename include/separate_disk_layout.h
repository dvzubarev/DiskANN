// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>

namespace diskann
{
inline constexpr char SEPARATE_VECTOR_FILE_SUFFIX[] = ".vectors";
inline constexpr char SEPARATE_POSITION_MAP_SUFFIX[] = ".position_by_id.ibin";
inline constexpr char SEPARATE_ID_MAP_SUFFIX[] = ".id_by_position.ibin";
inline constexpr char SEPARATE_VECTOR_POSITION_MAP_SUFFIX[] = ".vector_position_by_id.ibin";
inline constexpr char SEPARATE_VECTOR_ID_MAP_SUFFIX[] = ".vector_id_by_position.ibin";

inline constexpr uint64_t SEPARATE_DISK_LAYOUT_MAGIC = 0x53475644414E4E31ULL; // "SGVDANN1"
inline constexpr uint64_t SEPARATE_DISK_LAYOUT_VERSION = 3;

enum class SeparateElementType : uint64_t
{
    int8 = 1,
    uint8 = 2,
    float32 = 3,
    float16 = 4
};

enum class SeparateVectorStorage : uint64_t
{
    raw = 0,
    faiss_flat_code = 1
};

enum class SeparatePhysicalOrder : uint64_t
{
    identity = 0,
    position_maps = 1,          // version-1 layout: one permutation shared by both files
    separate_position_maps = 2 // independent graph and vector permutations
};

struct SeparateDiskLayoutMetadata
{
    uint64_t magic = SEPARATE_DISK_LAYOUT_MAGIC;
    uint64_t version = SEPARATE_DISK_LAYOUT_VERSION;
    uint64_t layout_kind = 1; // separate_graph_vectors
    uint64_t build_id = 0;
    uint64_t graph_block_size = 0;
    uint64_t vector_block_size = 0;
    uint64_t point_count = 0;
    uint64_t data_dim = 0;
    uint64_t element_type = 0;
    uint64_t element_width = 0;
    uint64_t medoid = 0;
    uint64_t frozen_point_count = 0;
    uint64_t frozen_location = 0;
    uint64_t graph_record_bytes = 0;
    uint64_t max_degree = 0;
    uint64_t graph_nodes_per_block = 0;
    uint64_t vector_bytes = 0;
    uint64_t vectors_per_block = 0;
    uint64_t blocks_per_vector = 0;
    uint64_t physical_order = 0;
    uint64_t mapping_version = 1;
    uint64_t graph_file_size = 0;
    uint64_t vector_file_size = 0;
    uint64_t external_reorder_data = 0;
    // Version 2 fields, retained in version 3. Version 3 changes graph records
    // from [degree][neighbors...] to sentinel-terminated [neighbors...].
    uint64_t vector_storage = static_cast<uint64_t>(SeparateVectorStorage::raw);
    uint64_t codec_identity = 0;
};

bool is_separate_disk_layout(std::istream &reader);
SeparateDiskLayoutMetadata read_separate_disk_layout_metadata(std::istream &reader);
void write_separate_disk_layout_metadata(std::ostream &writer, const SeparateDiskLayoutMetadata &metadata);
void validate_separate_disk_layout_metadata(const SeparateDiskLayoutMetadata &metadata, uint64_t actual_graph_size,
                                            uint64_t actual_vector_size, uint64_t expected_points,
                                            uint64_t expected_dim, uint64_t expected_element_width);

std::string separate_vector_path(const std::string &graph_path);
std::string separate_position_map_path(const std::string &graph_path);
std::string separate_id_map_path(const std::string &graph_path);
std::string separate_vector_position_map_path(const std::string &graph_path);
std::string separate_vector_id_map_path(const std::string &graph_path);
} // namespace diskann
