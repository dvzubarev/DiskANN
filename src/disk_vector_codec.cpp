// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "disk_vector_codec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <vector>

#include <boost/container_hash/hash.hpp>

#include <faiss/IndexEDEN.h>
#include <faiss/IndexFlatCodes.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexRaBitQ.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/io.h>
#include <faiss/index_factory.h>
#include <faiss/index_io.h>

#include "faiss_io.h"
#include "partition.h"
#include "utils.h"

namespace diskann
{
namespace
{
constexpr uint64_t ENCODED_RESERVED = 0;

template <typename T> void append(std::vector<uint8_t> &bytes, const T &value)
{
    const auto *p = reinterpret_cast<const uint8_t *>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(T));
}

void append_string(std::vector<uint8_t> &bytes, const std::string &value)
{
    if (value.size() > std::numeric_limits<uint32_t>::max())
        throw std::length_error("disk-vector metadata string is too long");
    const uint32_t size = static_cast<uint32_t>(value.size());
    append(bytes, size);
    bytes.insert(bytes.end(), value.begin(), value.end());
}

template <typename T> T take(const std::vector<uint8_t> &bytes, size_t &offset)
{
    if (offset > bytes.size() || sizeof(T) > bytes.size() - offset)
        throw std::runtime_error("Truncated disk-vector metadata");
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    offset += sizeof(T);
    return value;
}

std::string take_string(const std::vector<uint8_t> &bytes, size_t &offset)
{
    const uint32_t size = take<uint32_t>(bytes, offset);
    if (offset > bytes.size() || size > bytes.size() - offset)
        throw std::runtime_error("Truncated disk-vector metadata string");
    std::string value(reinterpret_cast<const char *>(bytes.data() + offset), size);
    offset += size;
    return value;
}

std::vector<uint8_t> serialize_index(const faiss::Index *index)
{
    faiss::VectorIOWriter writer;
    faiss::write_index(index, &writer);
    return std::move(writer.data);
}

faiss::IndexFlatCodes *flat_codec(faiss::Index *index)
{
    if (auto *pre = dynamic_cast<faiss::IndexPreTransform *>(index))
        index = pre->index;
    return dynamic_cast<faiss::IndexFlatCodes *>(index);
}

const faiss::IndexFlatCodes *flat_codec(const faiss::Index *index)
{
    return flat_codec(const_cast<faiss::Index *>(index));
}

disk_vector_codec_family validate_index(faiss::Index *index)
{
    if (index == nullptr)
        throw std::invalid_argument("Faiss disk-vector factory returned null");
    if (index->metric_type != faiss::METRIC_L2)
        throw std::invalid_argument("Disk-vector codecs must use METRIC_L2");

    if (auto *pre = dynamic_cast<faiss::IndexPreTransform *>(index))
    {
        if (pre->chain.empty() || dynamic_cast<faiss::IndexPreTransform *>(pre->index) != nullptr)
            throw std::invalid_argument("Disk-vector codec supports one Faiss pre-transform chain");
        for (const auto *transform : pre->chain)
            if (dynamic_cast<const faiss::HadamardRotation *>(transform) == nullptr &&
                dynamic_cast<const faiss::RandomRotationMatrix *>(transform) == nullptr)
                throw std::invalid_argument("Disk-vector codecs only support HR and RR pre-transforms");
        index = pre->index;
    }
    if (typeid(*index) == typeid(faiss::IndexScalarQuantizer))
        return disk_vector_codec_family::scalar_quantizer;
    if (typeid(*index) == typeid(faiss::IndexRaBitQ))
        return disk_vector_codec_family::rabitq;
    if (typeid(*index) == typeid(faiss::IndexEDEN))
        return disk_vector_codec_family::eden;
    throw std::invalid_argument(
        "Unsupported --disk_vector_faiss_index: expected SQ, RaBitQ, or EDEN, optionally preceded by HR/RR");
}

faiss::ScalarQuantizer::RangeStat parse_sq_rangestat(const std::string &value)
{
    if (value == "minmax") return faiss::ScalarQuantizer::RS_minmax;
    if (value == "quantiles") return faiss::ScalarQuantizer::RS_quantiles;
    if (value == "meanstd") return faiss::ScalarQuantizer::RS_meanstd;
    if (value == "optim") return faiss::ScalarQuantizer::RS_optim;
    throw std::invalid_argument("--disk_vector_sq_rangestat must be minmax, quantiles, meanstd, or optim");
}

std::string sq_rangestat_name(faiss::ScalarQuantizer::RangeStat value)
{
    switch (value)
    {
    case faiss::ScalarQuantizer::RS_minmax: return "minmax";
    case faiss::ScalarQuantizer::RS_quantiles: return "quantiles";
    case faiss::ScalarQuantizer::RS_meanstd: return "meanstd";
    case faiss::ScalarQuantizer::RS_optim: return "optim";
    }
    throw std::runtime_error("Loaded SQ codec has an unknown range statistic");
}

void inverse_hadamard_rotation(const faiss::HadamardRotation &rotation, const float *input, float *output)
{
    const size_t p = static_cast<size_t>(rotation.d_out);
    std::vector<float> work(input, input + p);
    auto fwht = [p](float *values)
    {
        for (size_t length = 1; length < p; length *= 2)
            for (size_t first = 0; first < p; first += 2 * length)
                for (size_t j = 0; j < length; ++j)
                {
                    const float a = values[first + j];
                    const float b = values[first + j + length];
                    values[first + j] = a + b;
                    values[first + j + length] = a - b;
                }
    };

    fwht(work.data());
    for (size_t j = 0; j < p; ++j) work[j] *= rotation.signs3[j];
    fwht(work.data());
    for (size_t j = 0; j < p; ++j) work[j] *= rotation.signs2[j];
    fwht(work.data());
    const float scale = 1.0f / (p * std::sqrt(static_cast<float>(p)));
    for (size_t j = 0; j < static_cast<size_t>(rotation.d_in); ++j)
        output[j] = work[j] * rotation.signs1[j] * scale;
}

void configure_index(faiss::Index *index, const disk_vector_codec_options_t &options)
{
    auto *flat = flat_codec(index);
    // Query precision is a search-time choice, not part of training.
    if (auto *rabitq = dynamic_cast<faiss::IndexRaBitQ *>(flat))
        rabitq->qb = 0;
    if (auto *sq = dynamic_cast<faiss::IndexScalarQuantizer *>(flat))
    {
        if (!std::isfinite(options.sq_rangestat_arg))
            throw std::invalid_argument("--disk_vector_sq_rangestat_arg must be finite");
        sq->sq.rangestat = parse_sq_rangestat(options.sq_rangestat);
        sq->sq.rangestat_arg = options.sq_rangestat_arg;
    }
}

void publish_bytes(const std::string &path, const std::vector<uint8_t> &bytes)
{
    try
    {
        auto writer = open_writer(path, bytes.size());
        writer->write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!*writer)
            throw std::runtime_error("Failed writing " + path);
        finalize_writer(path, writer);
    }
    catch (...)
    {
        delete_file(path);
        throw;
    }
}

std::vector<uint8_t> metadata_bytes(const disk_vector_codec_metadata_t &m)
{
    std::vector<uint8_t> bytes;
    bytes.reserve(256 + m.factory.size() + m.faiss_version.size() + m.source_path.size());
    append(bytes, disk_vector_codec_metadata_t::MAGIC);
    append(bytes, disk_vector_codec_metadata_t::VERSION);
    append(bytes, static_cast<uint32_t>(m.kind));
    append(bytes, static_cast<uint32_t>(m.family));
    append(bytes, m.metric);
    append(bytes, m.source_point_count);
    append(bytes, m.original_dim);
    append(bytes, static_cast<uint32_t>(m.element_type));
    append(bytes, m.element_width);
    append(bytes, m.code_size);
    append(bytes, m.actual_bits_per_dimension);
    append(bytes, m.actual_compression_factor);
    append(bytes, m.training_sample_count);
    append(bytes, m.codec_identity);
    append(bytes, m.base_identity);
    append(bytes, m.build_id);
    append(bytes, m.sq_rangestat_arg);
    append_string(bytes, m.factory);
    append_string(bytes, m.sq_rangestat);
    append_string(bytes, m.faiss_version);
    append_string(bytes, m.source_path);
    return bytes;
}

void require_same_identity(const disk_vector_identity_t &left, const disk_vector_identity_t &right,
                           const char *what)
{
    if (left != right)
        throw std::runtime_error(std::string("Disk-vector ") + what + " identity mismatch");
}

class faiss_disk_vector_distance_t final : public disk_vector_distance_t
{
  public:
    explicit faiss_disk_vector_distance_t(const faiss::Index &index)
        : pretransform_(dynamic_cast<const faiss::IndexPreTransform *>(&index)),
          computer_(flat_codec(&index)->get_FlatCodesDistanceComputer())
    {
        if (!computer_)
            throw std::runtime_error("Faiss codec did not provide a distance computer");
        if (pretransform_)
            transformed_query_.resize(static_cast<size_t>(pretransform_->index->d));
    }

    void set_query(const float *query) override
    {
        if (!pretransform_)
        {
            computer_->set_query(query);
            return;
        }
        const float *transformed = pretransform_->apply_chain(1, query);
        std::copy(transformed, transformed + transformed_query_.size(), transformed_query_.begin());
        if (transformed != query)
            delete[] transformed;
        computer_->set_query(transformed_query_.data());
    }
    float distance_to_code(const uint8_t *code) const override { return computer_->distance_to_code(code); }

  private:
    const faiss::IndexPreTransform *pretransform_;
    std::vector<float> transformed_query_;
    mutable std::unique_ptr<faiss::FlatCodesDistanceComputer> computer_;
};
} // namespace

struct disk_vector_codec_t::impl_t
{
    std::unique_ptr<faiss::Index> index;
    disk_vector_codec_family family;
};

disk_vector_codec_t::disk_vector_codec_t(std::unique_ptr<impl_t> impl) : impl_(std::move(impl)) {}
disk_vector_codec_t::~disk_vector_codec_t() = default;
disk_vector_codec_t::disk_vector_codec_t(disk_vector_codec_t &&) noexcept = default;
disk_vector_codec_t &disk_vector_codec_t::operator=(disk_vector_codec_t &&) noexcept = default;

disk_vector_codec_t disk_vector_codec_t::create(size_t original_dim, const std::string &factory,
                                                const disk_vector_codec_options_t &options)
{
    if (factory.empty())
        throw std::invalid_argument("Disk-vector Faiss factory string must not be empty");
    if (original_dim == 0 || original_dim > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Disk-vector dimension is invalid");

    std::unique_ptr<faiss::Index> candidate(
        faiss::index_factory(static_cast<int>(original_dim), factory.c_str(), faiss::METRIC_L2));
    const auto family = validate_index(candidate.get());
    if (candidate->sa_code_size() == 0 || flat_codec(candidate.get()) == nullptr)
        throw std::invalid_argument("Disk-vector codec has zero or unavailable standalone code size");
    configure_index(candidate.get(), options);
    return disk_vector_codec_t(std::make_unique<impl_t>(impl_t{std::move(candidate), family}));
}

disk_vector_codec_t disk_vector_codec_t::train(size_t original_dim, const std::string &factory,
                                                size_t count, const float *vectors,
                                                const disk_vector_codec_options_t &options)
{
    auto codec = create(original_dim, factory, options);
    codec.train(count, vectors);
    return codec;
}

disk_vector_codec_t disk_vector_codec_t::load(const std::string &path)
{
    FaissBackendIOReader reader(path);
    std::unique_ptr<faiss::Index> candidate(faiss::read_index(&reader));
    const auto family = validate_index(candidate.get());
    auto *flat = flat_codec(candidate.get());
    if (!flat || !candidate->is_trained || candidate->sa_code_size() == 0 || candidate->ntotal != 0 ||
        flat->ntotal != 0 || flat->codes.size() != 0)
        throw std::runtime_error("Invalid trained disk-vector codec: codec must be trained, empty, and have a code size");
    return disk_vector_codec_t(std::make_unique<impl_t>(impl_t{std::move(candidate), family}));
}

void disk_vector_codec_t::save(const std::string &path) const
{
    if (!is_trained() || stored_point_count() != 0)
        throw std::runtime_error("Only an empty trained disk-vector codec can be saved");
    publish_bytes(path, serialize_index(impl_->index.get()));
}

void disk_vector_codec_t::train(size_t count, const float *vectors)
{
    if (count == 0 || vectors == nullptr)
        throw std::invalid_argument("Disk-vector codec training requires at least one vector");
    impl_->index->train(static_cast<faiss::idx_t>(count), vectors);
    if (!impl_->index->is_trained || impl_->index->d <= 0 || impl_->index->metric_type != faiss::METRIC_L2 ||
        impl_->index->sa_code_size() == 0 || impl_->index->ntotal != 0)
        throw std::runtime_error("Faiss disk-vector codec training did not produce a valid empty codec");
}

size_t disk_vector_codec_t::original_dim() const { return static_cast<size_t>(impl_->index->d); }
size_t disk_vector_codec_t::code_size() const { return impl_->index->sa_code_size(); }
disk_vector_codec_family disk_vector_codec_t::family() const { return impl_->family; }
bool disk_vector_codec_t::is_trained() const { return impl_->index->is_trained; }
uint64_t disk_vector_codec_t::stored_point_count() const { return static_cast<uint64_t>(impl_->index->ntotal); }
uint32_t disk_vector_codec_t::rabitq_query_bits() const
{
    if (const auto *rabitq = dynamic_cast<const faiss::IndexRaBitQ *>(flat_codec(impl_->index.get())))
        return rabitq->qb;
    return 0;
}
void disk_vector_codec_t::set_rabitq_query_bits(uint32_t bits)
{
    if (bits > 8)
        throw std::invalid_argument("--disk_vector_rabitq_query_bits must be between 0 and 8");
    if (auto *rabitq = dynamic_cast<faiss::IndexRaBitQ *>(flat_codec(impl_->index.get())))
    {
        if (bits != 0 && rabitq->rabitq.nb_bits > 1)
            throw std::invalid_argument(
                "Faiss ignores query quantization for full multi-bit RaBitQ distances; use 0 for RaBitQ2+");
        rabitq->qb = static_cast<uint8_t>(bits);
    }
    else if (bits != 0)
        throw std::invalid_argument("--disk_vector_rabitq_query_bits requires a RaBitQ disk-vector codec");
}
std::string disk_vector_codec_t::sq_rangestat() const
{
    if (const auto *sq = dynamic_cast<const faiss::IndexScalarQuantizer *>(flat_codec(impl_->index.get())))
        return sq_rangestat_name(sq->sq.rangestat);
    return "minmax";
}
float disk_vector_codec_t::sq_rangestat_arg() const
{
    if (const auto *sq = dynamic_cast<const faiss::IndexScalarQuantizer *>(flat_codec(impl_->index.get())))
        return sq->sq.rangestat_arg;
    return 0;
}

void disk_vector_codec_t::encode(size_t count, const float *vectors, uint8_t *codes) const
{
    if (!is_trained() || (count != 0 && (!vectors || !codes)))
        throw std::invalid_argument("Invalid disk-vector encode request");
    impl_->index->sa_encode(static_cast<faiss::idx_t>(count), vectors, codes);
}

void disk_vector_codec_t::decode(size_t count, const uint8_t *codes, float *vectors) const
{
    if (!is_trained() || (count != 0 && (!vectors || !codes)))
        throw std::invalid_argument("Invalid disk-vector decode request");
    const auto *pre = dynamic_cast<const faiss::IndexPreTransform *>(impl_->index.get());
    if (!pre)
    {
        impl_->index->sa_decode(static_cast<faiss::idx_t>(count), codes, vectors);
        return;
    }

    std::vector<float> current(count * static_cast<size_t>(pre->index->d));
    pre->index->sa_decode(static_cast<faiss::idx_t>(count), codes, current.data());
    for (auto transform = pre->chain.rbegin(); transform != pre->chain.rend(); ++transform)
    {
        std::vector<float> previous(count * static_cast<size_t>((*transform)->d_in));
        if (const auto *hr = dynamic_cast<const faiss::HadamardRotation *>(*transform))
            for (size_t row = 0; row < count; ++row)
                inverse_hadamard_rotation(*hr, current.data() + row * hr->d_out,
                                          previous.data() + row * hr->d_in);
        else
            (*transform)->reverse_transform(static_cast<faiss::idx_t>(count), current.data(), previous.data());
        current.swap(previous);
    }
    std::copy(current.begin(), current.end(), vectors);
}

std::unique_ptr<disk_vector_distance_t> disk_vector_codec_t::make_distance_computer() const
{
    if (!is_trained())
        throw std::runtime_error("Cannot make a distance computer from an untrained codec");
    return std::make_unique<faiss_disk_vector_distance_t>(*impl_->index);
}

disk_vector_identity_t disk_vector_codec_t::identity() const
{
    auto bytes = serialize_index(impl_->index.get());
    append(bytes, static_cast<uint64_t>(original_dim()));
    append(bytes, static_cast<uint64_t>(code_size()));
    append(bytes, static_cast<uint32_t>(family()));
    return static_cast<uint64_t>(boost::hash_range(bytes.begin(), bytes.end()));
}

std::string disk_vector_identity_hex(const disk_vector_identity_t &identity)
{
    std::ostringstream result;
    result << std::hex << identity;
    return result.str();
}

disk_vector_identity_t disk_vector_base_identity(const fbin_file_t &data_file,
                                                  disk_vector_element_type element_type,
                                                  uint32_t element_width)
{
    std::vector<uint8_t> bytes(data_file.path.begin(), data_file.path.end());
    append(bytes, static_cast<uint64_t>(data_file.num_points));
    append(bytes, static_cast<uint64_t>(data_file.dim));
    append(bytes, static_cast<uint64_t>(element_type));
    append(bytes, element_width);
    append(bytes, static_cast<uint64_t>(get_file_size(data_file.path)));
    return static_cast<uint64_t>(boost::hash_range(bytes.begin(), bytes.end()));
}

void write_disk_vector_metadata(const std::string &path, const disk_vector_codec_metadata_t &metadata)
{
    publish_bytes(path, metadata_bytes(metadata));
}

disk_vector_codec_metadata_t read_disk_vector_metadata(const std::string &path)
{
    auto rp = resolve_storage(path);
    const size_t size = rp.backend.head_object(rp.path).size;
    auto reader = rp.backend.open_read(rp.path);
    std::vector<uint8_t> bytes(size);
    reader->read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<size_t>(reader->gcount()) != bytes.size())
        throw std::runtime_error("Failed to read disk-vector metadata: " + path);

    size_t offset = 0;
    const auto magic = take<uint64_t>(bytes, offset);
    const auto version = take<uint32_t>(bytes, offset);
    if (magic != disk_vector_codec_metadata_t::MAGIC || version != disk_vector_codec_metadata_t::VERSION)
        throw std::runtime_error("Unsupported disk-vector metadata magic or version: " + path);

    disk_vector_codec_metadata_t m;
    m.kind = static_cast<disk_vector_metadata_kind>(take<uint32_t>(bytes, offset));
    m.family = static_cast<disk_vector_codec_family>(take<uint32_t>(bytes, offset));
    m.metric = take<uint32_t>(bytes, offset);
    m.source_point_count = take<uint64_t>(bytes, offset);
    m.original_dim = take<uint64_t>(bytes, offset);
    m.element_type = static_cast<disk_vector_element_type>(take<uint32_t>(bytes, offset));
    m.element_width = take<uint32_t>(bytes, offset);
    m.code_size = take<uint64_t>(bytes, offset);
    m.actual_bits_per_dimension = take<double>(bytes, offset);
    m.actual_compression_factor = take<double>(bytes, offset);
    m.training_sample_count = take<uint64_t>(bytes, offset);
    m.codec_identity = take<disk_vector_identity_t>(bytes, offset);
    m.base_identity = take<disk_vector_identity_t>(bytes, offset);
    m.build_id = take<uint64_t>(bytes, offset);
    m.sq_rangestat_arg = take<float>(bytes, offset);
    m.factory = take_string(bytes, offset);
    m.sq_rangestat = take_string(bytes, offset);
    m.faiss_version = take_string(bytes, offset);
    m.source_path = take_string(bytes, offset);
    if (offset != bytes.size())
        throw std::runtime_error("Unexpected trailing bytes in disk-vector metadata");
    return m;
}

void validate_disk_vector_codec_metadata(const disk_vector_codec_metadata_t &m,
                                         const disk_vector_codec_t &codec,
                                         disk_vector_metadata_kind expected_kind)
{
    if (m.kind != expected_kind || m.metric != static_cast<uint32_t>(faiss::METRIC_L2) ||
        m.original_dim != codec.original_dim() || m.code_size != codec.code_size() ||
        m.family != codec.family() || m.element_width == 0 || m.factory.empty() ||
        m.sq_rangestat != codec.sq_rangestat() ||
        m.sq_rangestat_arg != codec.sq_rangestat_arg())
        throw std::runtime_error("Disk-vector codec metadata is incompatible with the loaded codec");
    const double expected_bits = 8.0 * codec.code_size() / codec.original_dim();
    const double expected_factor = static_cast<double>(codec.original_dim()) * m.element_width / codec.code_size();
    if (!std::isfinite(m.actual_bits_per_dimension) || !std::isfinite(m.actual_compression_factor) ||
        std::abs(m.actual_bits_per_dimension - expected_bits) > 1e-12 ||
        std::abs(m.actual_compression_factor - expected_factor) > 1e-12)
        throw std::runtime_error("Disk-vector codec metadata has inconsistent rate diagnostics");
    require_same_identity(m.codec_identity, codec.identity(), "codec");
}

void write_disk_encoded_vector_header(std::ostream &writer, const disk_encoded_vector_header_t &header)
{
    std::array<uint8_t, disk_encoded_vector_header_t::SIZE> bytes{};
    size_t offset = 0;
    auto put = [&](const auto &value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
        offset += sizeof(value);
    };
    const uint64_t magic = disk_encoded_vector_header_t::MAGIC;
    const uint32_t version = disk_encoded_vector_header_t::VERSION;
    const uint32_t header_size = disk_encoded_vector_header_t::SIZE;
    put(magic); put(version); put(header_size); put(header.point_count); put(header.code_size);
    put(header.codec_identity);
    writer.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
}

disk_encoded_vector_header_t read_disk_encoded_vector_header(std::istream &reader)
{
    std::array<uint8_t, disk_encoded_vector_header_t::SIZE> bytes{};
    reader.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
    if (!reader)
        throw std::runtime_error("Truncated encoded disk-vector header");
    size_t offset = 0;
    auto get = [&](auto &value) {
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        offset += sizeof(value);
    };
    uint64_t magic = 0;
    uint32_t version = 0, header_size = 0;
    disk_encoded_vector_header_t header;
    get(magic); get(version); get(header_size); get(header.point_count); get(header.code_size);
    get(header.codec_identity);
    if (magic != disk_encoded_vector_header_t::MAGIC || version != disk_encoded_vector_header_t::VERSION ||
        header_size != disk_encoded_vector_header_t::SIZE)
        throw std::runtime_error("Unsupported encoded disk-vector header");
    return header;
}

void validate_disk_encoded_vectors(const std::string &data_path, const std::string &metadata_path,
                                   const disk_vector_codec_t &codec, const fbin_file_t &base_file,
                                   disk_vector_element_type element_type, uint32_t element_width)
{
    const auto metadata = read_disk_vector_metadata(metadata_path);
    validate_disk_vector_codec_metadata(metadata, codec, disk_vector_metadata_kind::encoded_base);
    if (metadata.source_point_count != base_file.num_points || metadata.element_type != element_type ||
        metadata.element_width != element_width)
        throw std::runtime_error("Encoded disk-vector artifact has the wrong source shape or type");
    require_same_identity(metadata.base_identity,
                          disk_vector_base_identity(base_file, element_type, element_width), "base");

    auto rp = resolve_storage(data_path);
    auto reader = rp.backend.open_read_with_range(rp.path, 0, disk_encoded_vector_header_t::SIZE - 1);
    const auto header = read_disk_encoded_vector_header(*reader);
    require_same_identity(header.codec_identity, codec.identity(), "encoded-header codec");
    if (header.point_count != base_file.num_points || header.code_size != codec.code_size())
        throw std::runtime_error("Encoded disk-vector header has the wrong shape");
    if (header.point_count > (std::numeric_limits<uint64_t>::max() - disk_encoded_vector_header_t::SIZE) /
                                 header.code_size)
        throw std::overflow_error("Encoded disk-vector file size overflow");
    const uint64_t expected = disk_encoded_vector_header_t::SIZE + header.point_count * header.code_size;
    if (rp.backend.head_object(rp.path).size != expected)
        throw std::runtime_error("Encoded disk-vector physical size is inconsistent with its header");
}

template <typename T>
disk_vector_codec_metadata_t train_disk_vector_codec(const fbin_file_t &data_file,
                                                     const std::string &factory,
                                                     size_t requested_training_count,
                                                     const disk_vector_codec_options_t &options,
                                                     const std::string &codec_path,
                                                     const std::string &metadata_path,
                                                     const std::string &source_identity_path)
{
    const size_t requested = (std::min)(data_file.num_points,
                                        requested_training_count == 0 ? static_cast<size_t>(MAX_PQ_TRAINING_SET_SIZE)
                                        : (std::min)(requested_training_count,
                                                     static_cast<size_t>(MAX_PQ_TRAINING_SET_SIZE)));
    if (requested == 0)
        throw std::invalid_argument("Cannot train a disk-vector codec on an empty dataset");
    const double probability = static_cast<double>(requested) / data_file.num_points;
    float *sample = nullptr;
    size_t sample_count = 0, sample_dim = 0;
    gen_random_slice<T>(data_file, probability, sample, sample_count, sample_dim);
    std::unique_ptr<float[]> sample_guard(sample);
    if (sample_dim != data_file.dim || sample_count == 0)
        throw std::runtime_error("Disk-vector training sampler returned an invalid sample");
    sample_count = (std::min)(sample_count, requested);

    auto codec = disk_vector_codec_t::train(data_file.dim, factory, sample_count, sample, options);
    disk_vector_codec_metadata_t metadata;
    metadata.kind = disk_vector_metadata_kind::trained_codec;
    metadata.family = codec.family();
    metadata.metric = static_cast<uint32_t>(faiss::METRIC_L2);
    metadata.original_dim = data_file.dim;
    metadata.element_type = disk_vector_element_type_for<T>();
    metadata.element_width = sizeof(T);
    metadata.code_size = codec.code_size();
    metadata.actual_bits_per_dimension = 8.0 * codec.code_size() / data_file.dim;
    metadata.actual_compression_factor = static_cast<double>(data_file.dim) * sizeof(T) / codec.code_size();
    metadata.training_sample_count = sample_count;
    metadata.codec_identity = codec.identity();
    metadata.sq_rangestat = codec.sq_rangestat();
    metadata.sq_rangestat_arg = codec.sq_rangestat_arg();
    metadata.factory = factory;
    metadata.faiss_version = VERSION_STRING;
    metadata.source_path = source_identity_path.empty() ? data_file.path : source_identity_path;

    // The metadata is the publication marker: publish the codec first.
    codec.save(codec_path);
    try{
        write_disk_vector_metadata(metadata_path, metadata);
    }
    catch (...){
        delete_file(codec_path);
        throw;
    }
    diskann::cout << "Disk-vector codec " << factory << ": " << codec.code_size()
    << " bytes/vector, " << metadata.actual_bits_per_dimension << " bits/dimension, compression x"
    << metadata.actual_compression_factor << std::endl;
    return metadata;
}

template <typename T>
disk_vector_codec_metadata_t encode_disk_vector_base(const fbin_file_t &data_file,
                                                     const disk_vector_codec_t &codec,
                                                     const disk_vector_codec_metadata_t &codec_metadata,
                                                     size_t working_set_bytes,
                                                     const std::string &encoded_path,
                                                     const std::string &metadata_path,
                                                     const fbin_file_t *identity_file)
{
    validate_disk_vector_codec_metadata(codec_metadata, codec, disk_vector_metadata_kind::trained_codec);
    if (codec_metadata.original_dim != data_file.dim ||
        codec_metadata.element_type != disk_vector_element_type_for<T>() || codec_metadata.element_width != sizeof(T))
        throw std::runtime_error("Trained disk-vector codec does not match the base dataset type or dimension");

    const uint64_t per_row = static_cast<uint64_t>(data_file.dim) * (sizeof(T) + sizeof(float)) + codec.code_size();
    if (per_row == 0)
        throw std::overflow_error("Invalid disk-vector encoding row size");
    if (working_set_bytes == 0)
        working_set_bytes = 512ULL * 1024 * 1024;
    const size_t batch = static_cast<size_t>((std::max)(uint64_t{1}, working_set_bytes / per_row));
    const size_t bounded_batch = (std::min)(batch, data_file.num_points);

    auto input = open_cached_ifstream(data_file);
    std::vector<T> typed(bounded_batch * data_file.dim);
    std::vector<float> converted(bounded_batch * data_file.dim);
    std::vector<uint8_t> codes(bounded_batch * codec.code_size());

    try
        {
            const uint64_t expected = disk_encoded_vector_header_t::SIZE +
                                      static_cast<uint64_t>(data_file.num_points) * codec.code_size();
            auto writer = open_writer(encoded_path, expected);
            write_disk_encoded_vector_header(*writer, {data_file.num_points, codec.code_size(), codec.identity()});
            for (size_t first = 0; first < data_file.num_points; first += bounded_batch)
            {
                const size_t count = (std::min)(bounded_batch, data_file.num_points - first);
                input->read(reinterpret_cast<char *>(typed.data()), count * data_file.dim * sizeof(T));
                convert_types<T, float>(typed.data(), converted.data(), count, data_file.dim);
                codec.encode(count, converted.data(), codes.data());
                writer->write(reinterpret_cast<const char *>(codes.data()), count * codec.code_size());
                if (!*writer)
                    throw std::runtime_error("Failed writing encoded disk-vector base");
            }
            finalize_writer(encoded_path, writer);
        }
    catch (...)
        {
            delete_file(encoded_path);
            throw;
        }

    disk_vector_codec_metadata_t metadata = codec_metadata;
    metadata.kind = disk_vector_metadata_kind::encoded_base;
    metadata.source_point_count = data_file.num_points;
    const fbin_file_t &identity_source = identity_file ? *identity_file : data_file;
    metadata.base_identity = disk_vector_base_identity(identity_source, disk_vector_element_type_for<T>(), sizeof(T));
    metadata.source_path = identity_source.path;
    try {
        write_disk_vector_metadata(metadata_path, metadata);
    }
    catch (...){
        delete_file(encoded_path);
        throw;
    }
    return metadata;
}

#define INSTANTIATE_DISK_VECTOR_STAGES(T) \
    template disk_vector_codec_metadata_t train_disk_vector_codec<T>( \
        const fbin_file_t &, const std::string &, size_t, const disk_vector_codec_options_t &, \
        const std::string &, const std::string &, const std::string &); \
    template disk_vector_codec_metadata_t encode_disk_vector_base<T>( \
        const fbin_file_t &, const disk_vector_codec_t &, const disk_vector_codec_metadata_t &, size_t, \
        const std::string &, const std::string &, const fbin_file_t *)

INSTANTIATE_DISK_VECTOR_STAGES(float);
INSTANTIATE_DISK_VECTOR_STAGES(float16_t);
INSTANTIATE_DISK_VECTOR_STAGES(int8_t);
INSTANTIATE_DISK_VECTOR_STAGES(uint8_t);

} // namespace diskann
