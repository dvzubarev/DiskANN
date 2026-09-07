// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <boost/unordered/unordered_flat_set.hpp>
#include "tsl/robin_set.h"

namespace
{
volatile size_t result_sink = 0;

struct Options
{
    size_t insertions = 100000;
    size_t iterations = 200;
    size_t samples = 7;
    size_t l_search = 100;
    size_t max_degree = 64;
    unsigned duplicate_percent = 0;
};

struct Block
{
    uint32_t id;
    size_t neighbor_offset;
    size_t neighbor_count;
};

struct Workload
{
    std::vector<Block> blocks;
    std::vector<uint32_t> neighbors;
};

[[noreturn]] void usage(const char *program, const char *message = nullptr)
{
    if (message != nullptr) std::cerr << "error: " << message << '\n';
    std::cerr << "Usage: " << program
              << " [--insertions N] [--iterations N] [--samples N] [--l-search N] [--max-degree N]"
                 " [--duplicate-percent 0..100]\n\n"
                 "Runs the visited.insert(id); for (nhood) visited.insert(nhood[i]) loop on one thread.\n"
                 "--insertions counts every insert call, including the block-point insert.\n";
    std::exit(message == nullptr ? EXIT_SUCCESS : EXIT_FAILURE);
}

size_t parse_size(std::string_view value, const char *option)
{
    size_t result = 0;
    if (value.empty()) usage(option, "missing value");
    for (char c : value)
    {
        if (c < '0' || c > '9' || result > (std::numeric_limits<size_t>::max() - (c - '0')) / 10)
            usage(option, "expected a non-negative integer");
        result = result * 10 + static_cast<size_t>(c - '0');
    }
    return result;
}

Options parse_options(int argc, char **argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view option(argv[i]);
        if (option == "--help" || option == "-h") usage(argv[0]);
        if (++i == argc) usage(argv[0], "missing option value");
        const size_t value = parse_size(argv[i], argv[i - 1]);
        if (option == "--insertions") options.insertions = value;
        else if (option == "--iterations") options.iterations = value;
        else if (option == "--samples") options.samples = value;
        else if (option == "--l-search") options.l_search = value;
        else if (option == "--max-degree") options.max_degree = value;
        else if (option == "--duplicate-percent") options.duplicate_percent = static_cast<unsigned>(value);
        else usage(argv[0], "unknown option");
    }
    if (options.insertions == 0 || options.iterations == 0 || options.samples == 0 || options.max_degree == 0)
        usage(argv[0], "insertions, iterations, samples, and max-degree must be non-zero");
    if (options.duplicate_percent > 100) usage(argv[0], "duplicate-percent must be at most 100");
    if (options.l_search > std::numeric_limits<size_t>::max() / (5 * options.max_degree))
        usage(argv[0], "l-search * max-degree overflows size_t");
    return options;
}

uint32_t next_random(uint64_t &state)
{
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t value = state;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>(value ^ (value >> 31));
}

Workload make_workload(const Options &options)
{
    Workload workload;
    workload.blocks.reserve((options.insertions + options.max_degree) / (options.max_degree + 1));
    workload.neighbors.reserve(options.insertions);

    std::vector<uint32_t> prior_ids;
    prior_ids.reserve(options.insertions);
    std::unordered_set<uint32_t> unique_ids;
    unique_ids.reserve(options.insertions);
    uint64_t id_state = 0x9e3779b97f4a7c15ULL;
    uint64_t duplicate_state = 0xd1b54a32d192ed03ULL;
    size_t insertions = 0;
    auto next_id = [&]()
    {
        const bool duplicate = !prior_ids.empty() && next_random(duplicate_state) % 100 < options.duplicate_percent;
        uint32_t id;
        if (duplicate)
            id = prior_ids[next_random(duplicate_state) % prior_ids.size()];
        else
        {
            // Graph ids are effectively unordered. Generate random ids, but
            // eliminate accidental collisions outside the timed loop.
            do
                id = next_random(id_state);
            while (!unique_ids.insert(id).second);
        }
        prior_ids.push_back(id);
        return id;
    };

    while (insertions < options.insertions)
    {
        const uint32_t id = next_id();
        ++insertions;
        const size_t neighbor_offset = workload.neighbors.size();
        const size_t neighbor_count = std::min(options.max_degree, options.insertions - insertions);
        for (size_t i = 0; i < neighbor_count; ++i)
        {
            workload.neighbors.push_back(next_id());
            ++insertions;
        }
        workload.blocks.push_back({id, neighbor_offset, neighbor_count});
    }
    return workload;
}

template <typename Set> double run(const Workload &workload, const Options &options, size_t reserve)
{
    Set visited;
    // SSDQueryScratch owns the set across queries. This first reserve and the
    // first possible growth are deliberately outside the timed steady state.
    visited.reserve(reserve);

    size_t new_neighbors = 0;
    const auto start = std::chrono::steady_clock::now();
    for (size_t iteration = 0; iteration < options.iterations; ++iteration)
    {
        visited.clear();
        // This is the reserve in cached_beam_search_monolithic_async_impl.
        visited.reserve(reserve);
        for (const Block &block : workload.blocks)
        {
            visited.insert(block.id);
            for (size_t i = 0; i < block.neighbor_count; ++i)
                new_neighbors += visited.insert(workload.neighbors[block.neighbor_offset + i]).second;
        }
    }
    const auto finish = std::chrono::steady_clock::now();

    // Keep the result observable; the boolean result is consumed in the real
    // search path too, when deciding whether to enqueue a block neighbor.
    result_sink = new_neighbors;
    return std::chrono::duration<double>(finish - start).count();
}

struct Statistics
{
    double minimum;
    double median;
    double maximum;
};

template <typename Set> Statistics benchmark(const Workload &workload, const Options &options, size_t reserve)
{
    std::vector<double> seconds;
    seconds.reserve(options.samples);
    for (size_t sample = 0; sample < options.samples; ++sample)
        seconds.push_back(run<Set>(workload, options, reserve));
    std::sort(seconds.begin(), seconds.end());
    return {seconds.front(), seconds[seconds.size() / 2], seconds.back()};
}

void print_result(std::string_view name, const Statistics &statistics, const Options &options)
{
    const double calls = static_cast<double>(options.insertions) * options.iterations;
    const auto ns_per_insert = [calls](double seconds) { return seconds * 1e9 / calls; };
    std::cout << std::left << std::setw(28) << name << std::right << std::fixed << std::setprecision(2)
              << std::setw(12) << ns_per_insert(statistics.median) << std::setw(14)
              << calls / statistics.median / 1e6 << std::setw(14) << ns_per_insert(statistics.minimum)
              << std::setw(14) << ns_per_insert(statistics.maximum) << '\n';
}
} // namespace

int main(int argc, char **argv)
{
    const Options options = parse_options(argc, argv);
    const size_t reserve = 5 * options.l_search * options.max_degree;
    const Workload workload = make_workload(options);

    std::cout << "One-thread visited-set insertion benchmark\n"
              << "insertions=" << options.insertions << ", iterations=" << options.iterations
              << ", samples=" << options.samples << ", l_search=" << options.l_search
              << ", max_degree=" << options.max_degree << ", reserve=" << reserve
              << ", duplicate_percent=" << options.duplicate_percent << "\n\n"
              << std::left << std::setw(28) << "implementation" << std::right << std::setw(12) << "median ns/op"
              << std::setw(14) << "median Mops/s" << std::setw(14) << "best ns/op" << std::setw(14)
              << "worst ns/op" << '\n';

    print_result("tsl::robin_set<uint32_t>", benchmark<tsl::robin_set<uint32_t>>(workload, options, reserve),
                 options);
    print_result("boost::unordered_flat_set<uint32_t>",
                 benchmark<boost::unordered_flat_set<uint32_t>>(workload, options, reserve), options);
}
