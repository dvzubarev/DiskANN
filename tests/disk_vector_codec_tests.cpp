// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <boost/test/unit_test.hpp>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#include <faiss/IndexFlatCodes.h>
#include <faiss/index_io.h>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "disk_vector_codec.h"
#include "faiss_io.h"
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
        data_file, "SQ4", 19, codec_path, codec_meta);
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

BOOST_AUTO_TEST_SUITE_END()
