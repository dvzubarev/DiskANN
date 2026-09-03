// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "separate_disk_layout.h"

#include <array>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace diskann
{
namespace
{
constexpr size_t VERSION_1_FIELD_COUNT = 25;
constexpr size_t VERSION_2_FIELD_COUNT = 27;

std::vector<uint64_t> fields(const SeparateDiskLayoutMetadata &m)
{
    std::vector<uint64_t> values = {
        m.magic, m.version, m.layout_kind, m.build_id, m.graph_block_size, m.vector_block_size, m.point_count,
        m.data_dim, m.element_type, m.element_width, m.medoid, m.frozen_point_count, m.frozen_location,
        m.graph_record_bytes, m.max_degree, m.graph_nodes_per_block, m.vector_bytes, m.vectors_per_block,
        m.blocks_per_vector, m.physical_order, m.mapping_version, m.graph_file_size, m.vector_file_size,
        m.external_reorder_data, 0};
    if (m.version >= 2)
    {
        values.push_back(m.vector_storage);
        values.push_back(m.codec_identity);
    }
    return values;
}

bool power_of_two(uint64_t n) { return n != 0 && (n & (n - 1)) == 0; }

[[noreturn]] void invalid(const std::string &message)
{
    throw std::runtime_error("Invalid separate graph/vector index metadata: " + message);
}
} // namespace

std::string separate_vector_path(const std::string &graph_path) { return graph_path + SEPARATE_VECTOR_FILE_SUFFIX; }
std::string separate_position_map_path(const std::string &graph_path)
{
    return graph_path + SEPARATE_POSITION_MAP_SUFFIX;
}
std::string separate_id_map_path(const std::string &graph_path) { return graph_path + SEPARATE_ID_MAP_SUFFIX; }
std::string separate_vector_position_map_path(const std::string &graph_path)
{
    return graph_path + SEPARATE_VECTOR_POSITION_MAP_SUFFIX;
}
std::string separate_vector_id_map_path(const std::string &graph_path)
{
    return graph_path + SEPARATE_VECTOR_ID_MAP_SUFFIX;
}

bool is_separate_disk_layout(std::istream &reader)
{
    const auto position = reader.tellg();
    uint64_t magic = 0;
    reader.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    reader.clear();
    reader.seekg(position);
    return magic == SEPARATE_DISK_LAYOUT_MAGIC;
}

void write_separate_disk_layout_metadata(std::ostream &writer, const SeparateDiskLayoutMetadata &metadata)
{
    if (metadata.version != 1 && metadata.version != SEPARATE_DISK_LAYOUT_VERSION)
        invalid("cannot write unsupported version");
    const auto values = fields(metadata);
    writer.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(uint64_t));
    if (!writer)
        throw std::runtime_error("Failed to write separate graph/vector metadata");
}

SeparateDiskLayoutMetadata read_separate_disk_layout_metadata(std::istream &reader)
{
    std::array<uint64_t, 2> prefix{};
    reader.read(reinterpret_cast<char *>(prefix.data()), prefix.size() * sizeof(uint64_t));
    if (!reader)
        invalid("truncated metadata");
    if (prefix[0] != SEPARATE_DISK_LAYOUT_MAGIC || (prefix[1] != 1 && prefix[1] != SEPARATE_DISK_LAYOUT_VERSION))
        invalid("unsupported magic or version");

    const size_t field_count = prefix[1] == 1 ? VERSION_1_FIELD_COUNT : VERSION_2_FIELD_COUNT;
    std::vector<uint64_t> v(field_count);
    v[0] = prefix[0];
    v[1] = prefix[1];
    reader.read(reinterpret_cast<char *>(v.data() + 2), (field_count - 2) * sizeof(uint64_t));
    if (!reader)
        invalid("truncated metadata");

    SeparateDiskLayoutMetadata m;
    size_t i = 0;
    m.magic = v[i++]; m.version = v[i++]; m.layout_kind = v[i++]; m.build_id = v[i++];
    m.graph_block_size = v[i++]; m.vector_block_size = v[i++]; m.point_count = v[i++]; m.data_dim = v[i++];
    m.element_type = v[i++]; m.element_width = v[i++]; m.medoid = v[i++]; m.frozen_point_count = v[i++];
    m.frozen_location = v[i++]; m.graph_record_bytes = v[i++]; m.max_degree = v[i++];
    m.graph_nodes_per_block = v[i++]; m.vector_bytes = v[i++]; m.vectors_per_block = v[i++];
    m.blocks_per_vector = v[i++]; m.physical_order = v[i++]; m.mapping_version = v[i++];
    m.graph_file_size = v[i++]; m.vector_file_size = v[i++]; m.external_reorder_data = v[i++];
    ++i; // reserved
    if (m.version >= 2)
    {
        m.vector_storage = v[i++];
        m.codec_identity = v[i++];
    }
    else
    {
        m.vector_storage = static_cast<uint64_t>(SeparateVectorStorage::raw);
    }
    return m;
}

void validate_separate_disk_layout_metadata(const SeparateDiskLayoutMetadata &m, uint64_t actual_graph_size,
                                            uint64_t actual_vector_size, uint64_t expected_points,
                                            uint64_t expected_dim, uint64_t expected_element_width)
{
    if (m.magic != SEPARATE_DISK_LAYOUT_MAGIC || (m.version != 1 && m.version != SEPARATE_DISK_LAYOUT_VERSION) ||
        m.layout_kind != 1)
        invalid("unsupported magic, version, or layout kind");
    if (!power_of_two(m.graph_block_size) || !power_of_two(m.vector_block_size) || m.graph_block_size < 4096 ||
        m.vector_block_size < 4096)
        invalid("block sizes must be powers of two and at least 4096 bytes");
    if (m.point_count != expected_points || m.data_dim != expected_dim || m.element_width != expected_element_width)
        invalid("point count, dimension, or element width does not match compressed index");
    if (m.external_reorder_data != 0)
        invalid("external reorder data is unsupported");
    if (m.graph_record_bytes != (m.max_degree + 1) * sizeof(uint32_t) || m.graph_record_bytes == 0 ||
        m.graph_record_bytes > m.graph_block_size || m.graph_nodes_per_block != m.graph_block_size / m.graph_record_bytes)
        invalid("inconsistent graph packing");
    if (m.vector_bytes == 0)
        invalid("zero vector payload length");
    const auto storage = static_cast<SeparateVectorStorage>(m.vector_storage);
    if (storage != SeparateVectorStorage::raw && storage != SeparateVectorStorage::faiss_flat_code)
        invalid("unknown vector storage kind");
    if (storage == SeparateVectorStorage::raw &&
        (m.element_width == 0 || m.data_dim > std::numeric_limits<uint64_t>::max() / m.element_width ||
         m.vector_bytes != m.data_dim * m.element_width))
        invalid("inconsistent raw vector byte length");
    if ((m.vector_bytes <= m.vector_block_size &&
         (m.vectors_per_block != m.vector_block_size / m.vector_bytes || m.blocks_per_vector != 0)) ||
        (m.vector_bytes > m.vector_block_size &&
         (m.vectors_per_block != 0 || m.blocks_per_vector != (m.vector_bytes + m.vector_block_size - 1) / m.vector_block_size)))
        invalid("inconsistent vector packing");
    if (m.physical_order > static_cast<uint64_t>(SeparatePhysicalOrder::separate_position_maps))
        invalid("unknown physical ordering");
    if (m.graph_file_size != actual_graph_size || m.vector_file_size != actual_vector_size)
        invalid("recorded and physical file sizes differ");
}
} // namespace diskann
