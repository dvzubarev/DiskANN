// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <boost/test/unit_test.hpp>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

#include <faiss/IndexFlatCodes.h>
#include <faiss/index_io.h>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "disk_vector_codec.h"
#include "faiss_io.h"
#include "separate_disk_layout.h"
#include "utils.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace
{
struct temp_directory_t
{
    temp_directory_t()
    {
        static std::atomic<uint64_t> serial{0};
        path = std::filesystem::temp_directory_path() /
               ("diskann_disk_vector_codec_" + std::to_string(serial.fetch_add(1)));
        std::filesystem::create_directories(path);
    }
    ~temp_directory_t() { std::filesystem::remove_all(path); }
    std::filesystem::path path;
};

std::vector<float> make_vectors(size_t count, size_t dim)
{
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    std::vector<float> result(count * dim);
    for (float &value : result)
        value = distribution(generator);
    return result;
}
} // namespace

BOOST_AUTO_TEST_SUITE(disk_vector_codec)

BOOST_AUTO_TEST_CASE(factory_validation_and_code_sizes)
{
    constexpr size_t dim = 17;
    const std::vector<std::pair<std::string, size_t>> accepted = {
        {"SQ4", 9}, {"SQ6", 13}, {"SQ8", 17}, {"SQtq4", 20},
        {"RaBitQ", 11}, {"RaBitQ2", 26}, {"RaBitQ4", 30}, {"RaBitQ8", 38},
        {"EDEN2", 13}, {"EDEN4", 17}, {"EDEN4BIASED", 17}, {"EDEN8", 25}};
    for (const auto &[factory, expected_size] : accepted)
    {
        const auto codec = diskann::disk_vector_codec_t::create(dim, factory);
        BOOST_TEST(codec.original_dim() == dim);
        BOOST_TEST(codec.code_size() == expected_size, factory);
    }

    for (const std::string factory : {"Flat", "PQ4", "IVF4,Flat", "PCA8,SQ4", "RQ2x4", "RaBitQ4fs"})
        BOOST_CHECK_THROW(diskann::disk_vector_codec_t::create(dim, factory), std::exception);

    for (const std::string factory : {"HR,RaBitQ4", "RR,RaBitQ4", "HR,EDEN4BIASED"})
    {
        const auto codec = diskann::disk_vector_codec_t::create(32, factory);
        BOOST_TEST(codec.original_dim() == 32);
        BOOST_TEST(codec.code_size() > 0);
    }
}

BOOST_AUTO_TEST_CASE(codec_training_options)
{
    constexpr size_t dim = 32;
    constexpr size_t count = 128;
    const auto vectors = make_vectors(count, dim);

    diskann::disk_vector_codec_options_t options;
    auto rabitq = diskann::disk_vector_codec_t::train(dim, "HR,RaBitQ4", count, vectors.data(), options);
    BOOST_TEST(rabitq.rabitq_query_bits() == 0);
    std::vector<uint8_t> codes(count * rabitq.code_size());
    rabitq.encode(count, vectors.data(), codes.data());
    auto distance = rabitq.make_distance_computer();
    distance->set_query(vectors.data());
    BOOST_TEST(std::isfinite(distance->distance_to_code(codes.data())));

    temp_directory_t temp;
    const std::string path = (temp.path / "hr-rabitq.faiss").string();
    rabitq.save(path);
    auto loaded = diskann::disk_vector_codec_t::load(path);
    auto loaded_distance = loaded.make_distance_computer();
    loaded_distance->set_query(vectors.data());
    BOOST_TEST(distance->distance_to_code(codes.data()) == loaded_distance->distance_to_code(codes.data()),
               boost::test_tools::tolerance(1e-6f));
    std::vector<float> decoded(count * dim);
    BOOST_CHECK_NO_THROW(loaded.decode(count, codes.data(), decoded.data()));
    for (float value : decoded) BOOST_TEST(std::isfinite(value));

    BOOST_CHECK_THROW(loaded.set_rabitq_query_bits(1), std::exception);
    BOOST_CHECK_THROW(loaded.set_rabitq_query_bits(9), std::exception);

    auto one_bit_rabitq = diskann::disk_vector_codec_t::train(dim, "RaBitQ", count, vectors.data());
    std::vector<uint8_t> one_bit_codes(count * one_bit_rabitq.code_size());
    one_bit_rabitq.encode(count, vectors.data(), one_bit_codes.data());
    one_bit_rabitq.set_rabitq_query_bits(1);
    auto one_bit_distance = one_bit_rabitq.make_distance_computer();
    one_bit_distance->set_query(vectors.data() + dim);
    const float qb1 = one_bit_distance->distance_to_code(one_bit_codes.data() + 7 * one_bit_rabitq.code_size());
    one_bit_rabitq.set_rabitq_query_bits(4);
    auto four_bit_distance = one_bit_rabitq.make_distance_computer();
    four_bit_distance->set_query(vectors.data() + dim);
    const float qb4 = four_bit_distance->distance_to_code(one_bit_codes.data() + 7 * one_bit_rabitq.code_size());
    BOOST_TEST(qb1 != qb4);

    options.sq_rangestat = "meanstd";
    options.sq_rangestat_arg = 2.5f;
    auto sq = diskann::disk_vector_codec_t::train(dim, "SQ4", count, vectors.data(), options);
    BOOST_TEST(sq.sq_rangestat() == "meanstd");
    BOOST_TEST(sq.sq_rangestat_arg() == 2.5f);

    options.sq_rangestat = "invalid";
    BOOST_CHECK_THROW(diskann::disk_vector_codec_t::create(dim, "SQ4", options), std::exception);
}

BOOST_AUTO_TEST_CASE(roundtrip_encoding_and_external_code_distance)
{
    constexpr size_t dim = 18;
    constexpr size_t count = 128;
    const auto vectors = make_vectors(count, dim);
    const auto query = make_vectors(1, dim);
    temp_directory_t temp;

    for (const std::string factory : {"SQ4", "SQ6", "SQ8", "RaBitQ", "RaBitQ2", "RaBitQ4",
                                      "RaBitQ8", "EDEN2", "EDEN4", "EDEN4BIASED", "EDEN8"})
    {
        auto codec = diskann::disk_vector_codec_t::train(dim, factory, count, vectors.data());
        std::vector<uint8_t> before(count * codec.code_size());
        codec.encode(count, vectors.data(), before.data());

        const std::string path = (temp.path / (factory + ".faiss")).string();
        codec.save(path);
        auto loaded = diskann::disk_vector_codec_t::load(path);
        std::vector<uint8_t> after(before.size());
        loaded.encode(count, vectors.data(), after.data());
        BOOST_TEST(before == after, boost::test_tools::per_element());
        BOOST_TEST(codec.identity() == loaded.identity());

        auto external = loaded.make_distance_computer();
        external->set_query(query.data());
        const float actual = external->distance_to_code(after.data() + 7 * loaded.code_size());

        diskann::FaissBackendIOReader reader(path);
        std::unique_ptr<faiss::Index> native_index(faiss::read_index(&reader));
        auto *flat = dynamic_cast<faiss::IndexFlatCodes *>(native_index.get());
        BOOST_REQUIRE(flat != nullptr);
        std::unique_ptr<faiss::FlatCodesDistanceComputer> native(flat->get_FlatCodesDistanceComputer());
        native->set_query(query.data());
        const float expected = native->distance_to_code(after.data() + 7 * loaded.code_size());
        BOOST_TEST(actual == expected, boost::test_tools::tolerance(1e-6f));
    }
}

BOOST_AUTO_TEST_CASE(metadata_and_streaming_encoded_base_roundtrip)
{
    constexpr uint32_t count = 31;
    constexpr uint32_t dim = 17;
    const auto vectors = make_vectors(count, dim);
    temp_directory_t temp;
    const std::string base = (temp.path / "base.bin").string();
    {
        std::ofstream writer(base, std::ios::binary);
        writer.write(reinterpret_cast<const char *>(&count), sizeof(count));
        writer.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
        writer.write(reinterpret_cast<const char *>(vectors.data()), vectors.size() * sizeof(float));
    }
    diskann::fbin_file_t data_file(base);
    const std::string codec_path = (temp.path / "codec.faiss").string();
    const std::string codec_meta = (temp.path / "codec.meta").string();
    const auto trained_meta = diskann::train_disk_vector_codec<float>(
        data_file, "SQ4", 19, {}, codec_path, codec_meta);
    auto codec = diskann::disk_vector_codec_t::load(codec_path);
    diskann::validate_disk_vector_codec_metadata(
        diskann::read_disk_vector_metadata(codec_meta), codec,
        diskann::disk_vector_metadata_kind::trained_codec);

    const std::string encoded = (temp.path / "encoded.bin").string();
    const std::string encoded_meta = (temp.path / "encoded.meta").string();
    diskann::encode_disk_vector_base<float>(data_file, codec, trained_meta, 1024, encoded, encoded_meta);
    BOOST_CHECK_NO_THROW(diskann::validate_disk_encoded_vectors(
        encoded, encoded_meta, codec, data_file, diskann::disk_vector_element_type::float32, sizeof(float)));
    BOOST_TEST(get_file_size(encoded) ==
               diskann::disk_encoded_vector_header_t::SIZE + count * codec.code_size());

    auto bad = diskann::read_disk_vector_metadata(encoded_meta);
    bad.codec_identity ^= 1;
    diskann::write_disk_vector_metadata(encoded_meta, bad);
    BOOST_CHECK_THROW(diskann::validate_disk_encoded_vectors(
        encoded, encoded_meta, codec, data_file, diskann::disk_vector_element_type::float32, sizeof(float)),
        std::exception);
}

BOOST_AUTO_TEST_CASE(obsolete_separate_graph_layout_is_rejected)
{
    const uint64_t prefix[] = {diskann::SEPARATE_DISK_LAYOUT_MAGIC, 2};
    std::string bytes(reinterpret_cast<const char *>(prefix), sizeof(prefix));
    std::istringstream reader(bytes, std::ios::binary);
    BOOST_CHECK_EXCEPTION(
        diskann::read_separate_disk_layout_metadata(reader), std::runtime_error,
        [](const std::runtime_error &error) {
            return std::string(error.what()).find("obsolete graph record format") != std::string::npos;
        });
}

BOOST_AUTO_TEST_SUITE_END()
