// Standalone AVX2 L2 alignment microbenchmark.
//
// Build without configuring DiskANN:
//   g++ -Ofast -funroll-loops -DNDEBUG -std=c++17 -mavx2 -mfma \
//       benchmarks/l2_alignment_avx2_microbenchmark.cpp -o l2_alignment_avx2_microbenchmark
// Run on one physical core (and preferably fix the CPU frequency governor):
//   taskset -c 0 ./l2_alignment_avx2_microbenchmark
//
// The benchmark compares aligned loads, unaligned loads from an aligned address,
// and unaligned loads at every four-byte offset within a 32-byte AVX vector.
// Random vector selection and the default working set make the result resemble
// disk reranking after blocks have arrived rather than a tiny L1-cache loop.

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define DISKANN_NOINLINE __attribute__((noinline))
#else
#define DISKANN_NOINLINE
#endif

namespace
{
volatile float result_sink = 0.0f;

struct Options
{
    std::vector<uint32_t> dimensions = {201, 768};
    size_t vector_count = size_t{1} << 15;
    size_t distance_count = size_t{1} << 20;
    size_t repeats = 1;
    size_t samples = 11;
    uint32_t seed = 12345;
    bool sequential = false;
};

constexpr std::array<uint32_t, 8> offsets = {0, 4, 8, 12, 16, 20, 24, 28};
constexpr size_t method_count = 1 + offsets.size();

[[noreturn]] void usage(const char *program, const char *error = nullptr)
{
    if (error != nullptr)
        std::cerr << "error: " << error << '\n';
    std::cerr
        << "Usage: " << program
        << " [--dims 201,768] [--vectors N] [--distances N] [--repeats N]"
           " [--samples N] [--seed N] [--sequential]\n\n"
           "Methods are aligned _mm256_load_ps, _mm256_loadu_ps at an aligned"
           " address, and loadu at offsets 4 through 28 bytes. All dimensions,"
           " counts, repeats, and samples must be non-zero.\n";
    std::exit(error == nullptr ? EXIT_SUCCESS : EXIT_FAILURE);
}

size_t parse_size(std::string_view text, const char *option)
{
    if (text.empty())
        usage(option, "missing integer");
    size_t value = 0;
    for (char c : text)
    {
        if (c < '0' || c > '9' || value > (std::numeric_limits<size_t>::max() - size_t(c - '0')) / 10)
            usage(option, "expected a non-negative integer");
        value = value * 10 + size_t(c - '0');
    }
    return value;
}

std::vector<uint32_t> parse_dimensions(std::string_view text)
{
    std::vector<uint32_t> result;
    while (!text.empty())
    {
        const size_t separator = text.find(',');
        const size_t value = parse_size(text.substr(0, separator), "--dims");
        if (value == 0 || value > std::numeric_limits<uint32_t>::max())
            usage("--dims", "dimensions must fit in uint32_t and be non-zero");
        result.push_back(static_cast<uint32_t>(value));
        if (separator == std::string_view::npos)
            break;
        text.remove_prefix(separator + 1);
    }
    return result;
}

Options parse_options(int argc, char **argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view option(argv[i]);
        if (option == "--help" || option == "-h")
            usage(argv[0]);
        if (option == "--sequential")
        {
            options.sequential = true;
            continue;
        }
        if (++i == argc)
            usage(argv[0], "missing option value");
        if (option == "--dims")
            options.dimensions = parse_dimensions(argv[i]);
        else if (option == "--vectors")
            options.vector_count = parse_size(argv[i], argv[i - 1]);
        else if (option == "--distances")
            options.distance_count = parse_size(argv[i], argv[i - 1]);
        else if (option == "--repeats")
            options.repeats = parse_size(argv[i], argv[i - 1]);
        else if (option == "--samples")
            options.samples = parse_size(argv[i], argv[i - 1]);
        else if (option == "--seed")
        {
            const size_t seed = parse_size(argv[i], argv[i - 1]);
            if (seed > std::numeric_limits<uint32_t>::max())
                usage(argv[0], "seed must fit in uint32_t");
            options.seed = static_cast<uint32_t>(seed);
        }
        else
            usage(argv[0], "unknown option");
    }
    if (options.dimensions.empty() || options.vector_count == 0 || options.distance_count == 0 ||
        options.repeats == 0 || options.samples == 0)
        usage(argv[0], "dimensions, counts, repeats, and samples must be non-zero");
    if (options.vector_count > std::numeric_limits<uint32_t>::max())
        usage(argv[0], "vector count must fit in uint32_t");
    return options;
}

struct AlignedFree
{
    void operator()(float *pointer) const { std::free(pointer); }
};
using AlignedFloats = std::unique_ptr<float, AlignedFree>;

AlignedFloats allocate_floats(size_t count)
{
    if (count > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::overflow_error("allocation size overflow");
    void *pointer = nullptr;
#if defined(_MSC_VER)
#error This standalone benchmark currently targets the Linux AVX2 deployment.
#else
    if (posix_memalign(&pointer, 64, count * sizeof(float)) != 0)
        throw std::bad_alloc();
#endif
    return AlignedFloats(static_cast<float *>(pointer));
}

inline float reduce_add(__m256 value)
{
    const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

DISKANN_NOINLINE float l2_aligned(const float *query, const float *vector, uint32_t dim)
{
    __m256 sum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8)
    {
        const __m256 difference = _mm256_sub_ps(_mm256_load_ps(query + i), _mm256_load_ps(vector + i));
        sum = _mm256_fmadd_ps(difference, difference, sum);
    }
    float result = reduce_add(sum);
    for (; i < dim; ++i)
    {
        const float difference = query[i] - vector[i];
        result += difference * difference;
    }
    return result;
}

DISKANN_NOINLINE float l2_unaligned(const float *query, const float *vector, uint32_t dim)
{
    __m256 sum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8)
    {
        const __m256 difference = _mm256_sub_ps(_mm256_loadu_ps(query + i), _mm256_loadu_ps(vector + i));
        sum = _mm256_fmadd_ps(difference, difference, sum);
    }
    float result = reduce_add(sum);
    for (; i < dim; ++i)
    {
        const float difference = query[i] - vector[i];
        result += difference * difference;
    }
    return result;
}

struct Workload
{
    uint32_t dim;
    size_t stride_floats;
    AlignedFloats query;
    AlignedFloats vectors;
    std::vector<uint32_t> ids;
};

Workload make_workload(uint32_t dim, const Options &options)
{
    // Every vector has a 32-byte-aligned stride and 28 bytes of offset room.
    const size_t stride_floats = (static_cast<size_t>(dim) + 7 + 7) & ~size_t{7};
    if (stride_floats > std::numeric_limits<size_t>::max() / options.vector_count)
        throw std::overflow_error("vector allocation size overflow");
    Workload workload{dim, stride_floats, allocate_floats((dim + 7) & ~size_t{7}),
                      allocate_floats(stride_floats * options.vector_count),
                      std::vector<uint32_t>(options.distance_count)};

    std::mt19937 random(options.seed + dim);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    for (size_t i = 0; i < ((dim + 7) & ~size_t{7}); ++i)
        workload.query.get()[i] = i < dim ? values(random) : 0.0f;
    for (size_t i = 0; i < stride_floats * options.vector_count; ++i)
        workload.vectors.get()[i] = values(random);
    for (size_t i = 0; i < options.distance_count; ++i)
        workload.ids[i] = options.sequential ? static_cast<uint32_t>(i % options.vector_count)
                                             : static_cast<uint32_t>(random() % options.vector_count);
    return workload;
}

std::string method_name(size_t method)
{
    if (method == 0)
        return "load/aligned";
    return "loadu/+" + std::to_string(offsets[method - 1]) + "B";
}

void run_method(size_t method, const Workload &workload, size_t repeats, std::vector<float> &output)
{
    const uint32_t offset_floats = method == 0 ? 0 : offsets[method - 1] / sizeof(float);
    const bool use_aligned_load = method == 0;
    for (size_t repeat = 0; repeat < repeats; ++repeat)
        for (size_t i = 0; i < workload.ids.size(); ++i)
        {
            const float *vector = workload.vectors.get() +
                                  static_cast<size_t>(workload.ids[i]) * workload.stride_floats + offset_floats;
            output[i] = use_aligned_load ? l2_aligned(workload.query.get(), vector, workload.dim)
                                         : l2_unaligned(workload.query.get(), vector, workload.dim);
        }
}

struct Statistics
{
    double minimum;
    double median;
    double maximum;
};

Statistics summarize(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    const double median = values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) * 0.5 : values[middle];
    return {values.front(), median, values.back()};
}

double timed_run(size_t method, const Workload &workload, const Options &options, std::vector<float> &output)
{
    const auto start = std::chrono::steady_clock::now();
    run_method(method, workload, options.repeats, output);
    const auto finish = std::chrono::steady_clock::now();
    result_sink = std::accumulate(output.begin(), output.end(), 0.0f);
    const double distances = static_cast<double>(workload.ids.size()) * options.repeats;
    return std::chrono::duration<double, std::nano>(finish - start).count() / distances;
}

void benchmark(uint32_t dim, const Options &options)
{
    Workload workload = make_workload(dim, options);
    std::vector<float> output(options.distance_count);
    std::array<std::vector<double>, method_count> timings;

    for (size_t method = 0; method < method_count; ++method)
        run_method(method, workload, 1, output);

    // Rotate method order to reduce frequency, cache, and thermal-order bias.
    for (size_t sample = 0; sample < options.samples; ++sample)
        for (size_t position = 0; position < method_count; ++position)
        {
            const size_t method = (sample + position) % method_count;
            timings[method].push_back(timed_run(method, workload, options, output));
        }

    std::array<Statistics, method_count> stats;
    for (size_t method = 0; method < method_count; ++method)
        stats[method] = summarize(std::move(timings[method]));

    const double working_set_mib = static_cast<double>(workload.stride_floats * options.vector_count * sizeof(float)) /
                                   (1024.0 * 1024.0);
    const double baseline = stats[1].median; // loadu from an aligned address
    std::cout << "\ndim=" << dim << ", vector stride=" << workload.stride_floats * sizeof(float)
              << " B, working set=" << std::fixed << std::setprecision(1) << working_set_mib << " MiB\n"
              << std::left << std::setw(18) << "method" << std::right << std::setw(16) << "median ns/dist"
              << std::setw(15) << "vs loadu/+0" << std::setw(14) << "best" << std::setw(14) << "worst" << '\n';
    for (size_t method = 0; method < method_count; ++method)
    {
        std::cout << std::left << std::setw(18) << method_name(method) << std::right << std::fixed
                  << std::setprecision(2) << std::setw(16) << stats[method].median << std::setw(14)
                  << stats[method].median / baseline << "x" << std::setw(14) << stats[method].minimum
                  << std::setw(14) << stats[method].maximum << '\n';
    }
}

std::string cpu_model()
{
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line))
    {
        constexpr std::string_view prefix = "model name\t: ";
        if (line.rfind(prefix, 0) == 0)
            return line.substr(prefix.size());
    }
    return "unknown";
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
#if defined(__GNUC__) || defined(__clang__)
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
            throw std::runtime_error("this benchmark requires AVX2 and FMA");
#endif
        const Options options = parse_options(argc, argv);
        std::cout << "AVX2 fp32 L2 alignment benchmark\nCPU: " << cpu_model()
                  << "\nvectors=" << options.vector_count << ", distances=" << options.distance_count
                  << ", repeats=" << options.repeats << ", samples=" << options.samples
                  << ", order=" << (options.sequential ? "sequential" : "random") << '\n';
        for (uint32_t dim : options.dimensions)
            benchmark(dim, options);
        std::cout << "\nresult sink: " << result_sink << '\n';
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
