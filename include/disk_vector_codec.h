// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>

#include "fbin_file.h"
#include "types.h"

namespace diskann
{

inline constexpr char DISK_VECTOR_CODEC_SUFFIX[] = "_disk_vector_codec.faiss";
inline constexpr char DISK_VECTOR_CODEC_META_SUFFIX[] = "_disk_vector_codec.meta";
inline constexpr char DISK_ENCODED_VECTOR_SUFFIX[] = "_disk_encoded_vectors.bin";
inline constexpr char DISK_ENCODED_VECTOR_META_SUFFIX[] = "_disk_encoded_vectors.meta";
inline constexpr char DISK_LAYOUT_CODEC_SUFFIX[] = "_disk.index.vector_codec.faiss";
inline constexpr char DISK_LAYOUT_CODEC_META_SUFFIX[] = "_disk.index.vector_codec.meta";
inline constexpr char DISK_VECTOR_MAPPING_META_SUFFIX[] = "_disk_vector_mapping.meta";
inline constexpr uint64_t DISK_VECTOR_LAYOUT_EXTENSION_MAGIC = 0x4456434C41594F31ULL; // "DVCLAYO1"
inline constexpr uint64_t DISK_VECTOR_LAYOUT_EXTENSION_VERSION = 1;

inline std::string disk_vector_codec_path(const std::string &prefix) { return prefix + DISK_VECTOR_CODEC_SUFFIX; }
inline std::string disk_vector_codec_meta_path(const std::string &prefix) { return prefix + DISK_VECTOR_CODEC_META_SUFFIX; }
inline std::string disk_encoded_vector_path(const std::string &prefix) { return prefix + DISK_ENCODED_VECTOR_SUFFIX; }
inline std::string disk_encoded_vector_meta_path(const std::string &prefix)
{
    return prefix + DISK_ENCODED_VECTOR_META_SUFFIX;
}
inline std::string disk_layout_codec_path(const std::string &prefix) { return prefix + DISK_LAYOUT_CODEC_SUFFIX; }
inline std::string disk_layout_codec_meta_path(const std::string &prefix)
{
    return prefix + DISK_LAYOUT_CODEC_META_SUFFIX;
}
inline std::string disk_vector_mapping_meta_path(const std::string &prefix)
{
    return prefix + DISK_VECTOR_MAPPING_META_SUFFIX;
}

enum class disk_vector_storage_kind : uint64_t
{
    raw = 0,
    faiss_flat_code = 1
};

enum class disk_vector_codec_family : uint32_t
{
    scalar_quantizer = 1,
    rabitq = 2,
    eden = 3
};

enum class disk_vector_element_type : uint32_t
{
    int8 = 1,
    uint8 = 2,
    float32 = 3,
    float16 = 4
};

enum class disk_vector_metadata_kind : uint32_t
{
    trained_codec = 1,
    encoded_base = 2,
    layout_codec = 3,
    block_mapping = 4
};

using disk_vector_identity_t = uint64_t;

struct disk_vector_codec_metadata_t
{
    static constexpr uint64_t MAGIC = 0x4456434D45544131ULL; // "DVCMETA1"
    static constexpr uint32_t VERSION = 2;

    disk_vector_metadata_kind kind = disk_vector_metadata_kind::trained_codec;
    disk_vector_codec_family family = disk_vector_codec_family::scalar_quantizer;
    uint32_t metric = 0;
    uint64_t source_point_count = 0;
    uint64_t original_dim = 0;
    disk_vector_element_type element_type = disk_vector_element_type::float32;
    uint32_t element_width = 0;
    uint64_t code_size = 0;
    double actual_bits_per_dimension = 0;
    double actual_compression_factor = 0;
    uint64_t training_sample_count = 0;
    disk_vector_identity_t codec_identity{};
    disk_vector_identity_t base_identity{};
    uint64_t build_id = 0;
    float sq_rangestat_arg = 0;
    std::string factory;
    std::string sq_rangestat = "minmax";
    std::string faiss_version;
    std::string source_path;
};

struct disk_encoded_vector_header_t
{
    static constexpr uint64_t MAGIC = 0x4456454E434F4431ULL; // "DVENCOD1"
    static constexpr uint32_t VERSION = 1;
    static constexpr uint32_t SIZE = 40;

    uint64_t point_count = 0;
    uint64_t code_size = 0;
    disk_vector_identity_t codec_identity{};
};

class disk_vector_distance_t
{
  public:
    virtual ~disk_vector_distance_t() = default;
    virtual void set_query(const float *query) = 0;
    virtual float distance_to_code(const uint8_t *code) const = 0;
};

struct disk_vector_codec_options_t
{
    std::string sq_rangestat = "minmax";
    float sq_rangestat_arg = 0;
};

class disk_vector_codec_t
{
  public:
    ~disk_vector_codec_t();
    disk_vector_codec_t(disk_vector_codec_t &&) noexcept;
    disk_vector_codec_t &operator=(disk_vector_codec_t &&) noexcept;
    disk_vector_codec_t(const disk_vector_codec_t &) = delete;
    disk_vector_codec_t &operator=(const disk_vector_codec_t &) = delete;

    static disk_vector_codec_t create(size_t original_dim, const std::string &factory,
                                      const disk_vector_codec_options_t &options = {});
    static disk_vector_codec_t train(size_t original_dim, const std::string &factory,
                                     size_t count, const float *vectors,
                                     const disk_vector_codec_options_t &options = {});
    static disk_vector_codec_t load(const std::string &path);

    void save(const std::string &path) const;
    void train(size_t count, const float *vectors);

    size_t original_dim() const;
    size_t code_size() const;
    disk_vector_codec_family family() const;
    bool is_trained() const;
    uint64_t stored_point_count() const;
    uint32_t rabitq_query_bits() const;
    void set_rabitq_query_bits(uint32_t bits);
    std::string sq_rangestat() const;
    float sq_rangestat_arg() const;

    void encode(size_t count, const float *vectors, uint8_t *codes) const;
    void decode(size_t count, const uint8_t *codes, float *vectors) const;
    std::unique_ptr<disk_vector_distance_t> make_distance_computer() const;

    disk_vector_identity_t identity() const;

  private:
    struct impl_t;
    explicit disk_vector_codec_t(std::unique_ptr<impl_t> impl);
    std::unique_ptr<impl_t> impl_;
};

std::string disk_vector_identity_hex(const disk_vector_identity_t &identity);
disk_vector_identity_t disk_vector_base_identity(const fbin_file_t &data_file,
                                                  disk_vector_element_type element_type,
                                                  uint32_t element_width);

void write_disk_vector_metadata(const std::string &path, const disk_vector_codec_metadata_t &metadata);
disk_vector_codec_metadata_t read_disk_vector_metadata(const std::string &path);
void validate_disk_vector_codec_metadata(const disk_vector_codec_metadata_t &metadata,
                                         const disk_vector_codec_t &codec,
                                         disk_vector_metadata_kind expected_kind);

void write_disk_encoded_vector_header(std::ostream &writer, const disk_encoded_vector_header_t &header);
disk_encoded_vector_header_t read_disk_encoded_vector_header(std::istream &reader);
void validate_disk_encoded_vectors(const std::string &data_path, const std::string &metadata_path,
                                   const disk_vector_codec_t &codec, const fbin_file_t &base_file,
                                   disk_vector_element_type element_type, uint32_t element_width);

template <typename T> constexpr disk_vector_element_type disk_vector_element_type_for()
{
    if constexpr (std::is_same_v<T, int8_t>)
        return disk_vector_element_type::int8;
    else if constexpr (std::is_same_v<T, uint8_t>)
        return disk_vector_element_type::uint8;
    else if constexpr (std::is_same_v<T, float>)
        return disk_vector_element_type::float32;
    else if constexpr (std::is_same_v<T, diskann::float16_t>)
        return disk_vector_element_type::float16;
    else
        static_assert(!sizeof(T), "Unsupported disk vector element type");
}

template <typename T>
disk_vector_codec_metadata_t train_disk_vector_codec(const fbin_file_t &data_file,
                                                      const std::string &factory,
                                                      size_t requested_training_count,
                                                      const disk_vector_codec_options_t &options,
                                                      const std::string &codec_path,
                                                      const std::string &metadata_path,
                                                      const std::string &source_identity_path = {});

template <typename T>
disk_vector_codec_metadata_t encode_disk_vector_base(const fbin_file_t &data_file,
                                                      const disk_vector_codec_t &codec,
                                                      const disk_vector_codec_metadata_t &codec_metadata,
                                                      size_t working_set_bytes,
                                                      const std::string &encoded_path,
                                                      const std::string &metadata_path,
                                                      const fbin_file_t *identity_file = nullptr);

} // namespace diskann
