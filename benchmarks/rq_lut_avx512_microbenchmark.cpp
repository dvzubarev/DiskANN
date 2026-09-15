// Standalone AVX512 RQ LUT microbenchmark.
//
// Build without configuring DiskANN:
//   g++ -Ofast -funroll-loops -DNDEBUG -std=c++17 \
//     -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw \
//     benchmarks/rq_lut_avx512_microbenchmark.cpp -o rq_lut_avx512_microbenchmark
// Run on one physical core:
//   taskset -c 0 ./rq_lut_avx512_microbenchmark
//
// The default 1M-code working set is 63--64 MiB and intentionally exceeds
// typical private caches.

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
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
    std::vector<uint32_t> stages = {63, 64};
    size_t code_count = size_t{1} << 20;
    size_t distance_count = size_t{1} << 20;
    size_t repeats = 1;
    size_t samples = 11;
    uint32_t seed = 12345;
};

enum class Method : size_t
{
    batch4,
    batch8,
    batch16,
    count
};

constexpr std::array<const char *, static_cast<size_t>(Method::count)> method_names = {"4 x batch-4", "2 x batch-8",
                                                                                       "batch-16"};

[[noreturn]] void usage(const char *program, const char *error = nullptr)
{
    if (error != nullptr)
        std::cerr << "error: " << error << '\n';
    std::cerr << "Usage: " << program
              << " [--stages 63,64] [--codes N] [--distances N] [--repeats N]"
                 " [--samples N] [--seed N]\n\n"
                 "Compares the current AVX512 four-code RQ LUT kernel with\n"
                 "experimental kernels vectorized across eight and sixteen codes. Counts\n"
                 "must be non-zero; distances must be divisible by sixteen.\n"
                 "Use taskset to pin the run.\n";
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

std::vector<uint32_t> parse_stages(std::string_view text)
{
    std::vector<uint32_t> result;
    while (!text.empty())
    {
        const size_t separator = text.find(',');
        const size_t value = parse_size(text.substr(0, separator), "--stages");
        if (value == 0 || value > std::numeric_limits<uint32_t>::max())
            usage("--stages", "stage counts must fit in uint32_t and be non-zero");
        result.push_back(static_cast<uint32_t>(value));
        if (separator == std::string_view::npos)
            break;
        text.remove_prefix(separator + 1);
    }
    if (result.empty())
        usage("--stages", "at least one stage count is required");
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
        if (++i == argc)
            usage(argv[0], "missing option value");
        if (option == "--stages")
            options.stages = parse_stages(argv[i]);
        else if (option == "--codes")
            options.code_count = parse_size(argv[i], argv[i - 1]);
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
    if (options.code_count == 0 || options.distance_count == 0 || options.repeats == 0 || options.samples == 0)
        usage(argv[0], "codes, distances, repeats, and samples must be non-zero");
    if (options.code_count > std::numeric_limits<uint32_t>::max())
        usage(argv[0], "code count must fit in uint32_t");
    if (options.distance_count % 16 != 0)
        usage(argv[0], "distance count must be divisible by sixteen");
    return options;
}

// This is the AVX2 four-code implementation used for the <16-stage case and
// for the tail of the current AVX512 implementation.
inline void distances_4_avx2(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2, const uint8_t *code3,
                             const float *lut, uint32_t M, uint32_t lut_stride, float *results)
{
    const uint8_t *codes[4] = {code0, code1, code2, code3};
    __m128 partial_sums[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
    uint32_t m = 0;
    for (; m + 4 <= M; m += 4)
    {
        for (uint32_t stage = 0; stage < 4; ++stage)
        {
            const __m128i indices =
                _mm_setr_epi32(codes[0][m + stage], codes[1][m + stage], codes[2][m + stage], codes[3][m + stage]);
            partial_sums[stage] =
                _mm_add_ps(partial_sums[stage],
                           _mm_i32gather_ps(lut + static_cast<size_t>(stage) * lut_stride, indices, sizeof(float)));
        }
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        const __m128i indices = _mm_setr_epi32(codes[0][m], codes[1][m], codes[2][m], codes[3][m]);
        partial_sums[0] = _mm_add_ps(partial_sums[0], _mm_i32gather_ps(lut, indices, sizeof(float)));
        lut += lut_stride;
    }
    _mm_storeu_ps(results, _mm_add_ps(_mm_add_ps(partial_sums[0], partial_sums[1]),
                                      _mm_add_ps(partial_sums[2], partial_sums[3])));
}

// This mirrors rq_lut_distances_4_uint8_avx512, the kernel currently reached
// by dist_from_LUT_4 on AVX512 machines. Each vector gathers sixteen stages for
// one code, so four independent horizontal vectors are kept in flight.
DISKANN_NOINLINE void distances_4_avx512(const uint8_t *code0, const uint8_t *code1, const uint8_t *code2,
                                         const uint8_t *code3, const float *lut, uint32_t M, uint32_t lut_stride,
                                         float *results)
{
    if (M < 16)
    {
        distances_4_avx2(code0, code1, code2, code3, lut, M, lut_stride, results);
        return;
    }

    const uint8_t *codes[4] = {code0, code1, code2, code3};
    const int stride = static_cast<int>(lut_stride);
    const __m512i offsets =
        _mm512_setr_epi32(0, stride, 2 * stride, 3 * stride, 4 * stride, 5 * stride, 6 * stride, 7 * stride, 8 * stride,
                          9 * stride, 10 * stride, 11 * stride, 12 * stride, 13 * stride, 14 * stride, 15 * stride);
    __m512 partial_sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    uint32_t m = 0;
    for (; m + 16 <= M; m += 16)
    {
        for (uint32_t j = 0; j < 4; ++j)
        {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes[j] + m));
            const __m512i indices = _mm512_add_epi32(_mm512_cvtepu8_epi32(packed), offsets);
            partial_sums[j] = _mm512_add_ps(partial_sums[j], _mm512_i32gather_ps(indices, lut, sizeof(float)));
        }
        lut += static_cast<size_t>(16) * lut_stride;
    }
    for (uint32_t j = 0; j < 4; ++j)
        results[j] = _mm512_reduce_add_ps(partial_sums[j]);

    if (m < M)
    {
        float tails[4];
        distances_4_avx2(code0 + m, code1 + m, code2 + m, code3 + m, lut, M - m, lut_stride, tails);
        for (uint32_t j = 0; j < 4; ++j)
            results[j] += tails[j];
    }
}

// Experimental eight-code implementation from rq_lut_avx2_microbenchmark.cpp.
// Each 256-bit gather reads one LUT stage for eight codes.
DISKANN_NOINLINE void distances_8(const uint8_t *const *codes, const float *lut, uint32_t M, uint32_t lut_stride,
                                  float *results)
{
    __m256 partial_sums[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    uint32_t m = 0;
    for (; m + 4 <= M; m += 4)
    {
        for (uint32_t stage = 0; stage < 4; ++stage)
        {
            const __m256i indices =
                _mm256_setr_epi32(codes[0][m + stage], codes[1][m + stage], codes[2][m + stage], codes[3][m + stage],
                                  codes[4][m + stage], codes[5][m + stage], codes[6][m + stage], codes[7][m + stage]);
            partial_sums[stage] =
                _mm256_add_ps(partial_sums[stage], _mm256_i32gather_ps(lut + static_cast<size_t>(stage) * lut_stride,
                                                                       indices, sizeof(float)));
        }
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        const __m256i indices = _mm256_setr_epi32(codes[0][m], codes[1][m], codes[2][m], codes[3][m], codes[4][m],
                                                  codes[5][m], codes[6][m], codes[7][m]);
        partial_sums[0] = _mm256_add_ps(partial_sums[0], _mm256_i32gather_ps(lut, indices, sizeof(float)));
        lut += lut_stride;
    }
    _mm256_storeu_ps(results, _mm256_add_ps(_mm256_add_ps(partial_sums[0], partial_sums[1]),
                                            _mm256_add_ps(partial_sums[2], partial_sums[3])));
}

// Experimental implementation: each gather reads one LUT stage for sixteen
// codes. Four stage accumulators avoid a single long gather/add dependency
// chain, and no horizontal reduction is required.
DISKANN_NOINLINE void distances_16_avx512(const std::array<const uint8_t *, 16> &codes, const float *lut, uint32_t M,
                                          uint32_t lut_stride, float *results)
{
    __m512 partial_sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    uint32_t m = 0;
    for (; m + 4 <= M; m += 4)
    {
        for (uint32_t stage = 0; stage < 4; ++stage)
        {
            const __m512i indices = _mm512_setr_epi32(
                codes[0][m + stage], codes[1][m + stage], codes[2][m + stage], codes[3][m + stage], codes[4][m + stage],
                codes[5][m + stage], codes[6][m + stage], codes[7][m + stage], codes[8][m + stage], codes[9][m + stage],
                codes[10][m + stage], codes[11][m + stage], codes[12][m + stage], codes[13][m + stage],
                codes[14][m + stage], codes[15][m + stage]);
            partial_sums[stage] = _mm512_add_ps(
                partial_sums[stage],
                _mm512_i32gather_ps(indices, lut + static_cast<size_t>(stage) * lut_stride, sizeof(float)));
        }
        lut += static_cast<size_t>(4) * lut_stride;
    }
    for (; m < M; ++m)
    {
        const __m512i indices =
            _mm512_setr_epi32(codes[0][m], codes[1][m], codes[2][m], codes[3][m], codes[4][m], codes[5][m], codes[6][m],
                              codes[7][m], codes[8][m], codes[9][m], codes[10][m], codes[11][m], codes[12][m],
                              codes[13][m], codes[14][m], codes[15][m]);
        partial_sums[0] = _mm512_add_ps(partial_sums[0], _mm512_i32gather_ps(indices, lut, sizeof(float)));
        lut += lut_stride;
    }
    _mm512_storeu_ps(results, _mm512_add_ps(_mm512_add_ps(partial_sums[0], partial_sums[1]),
                                            _mm512_add_ps(partial_sums[2], partial_sums[3])));
}

struct Workload
{
    uint32_t M;
    static constexpr uint32_t lut_stride = 256;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> norms;
    std::vector<float> lut;
    std::vector<uint32_t> ids;
};

Workload make_workload(uint32_t M, const Options &options)
{
    if (M > std::numeric_limits<size_t>::max() / options.code_count)
        throw std::overflow_error("code allocation size overflow");
    Workload workload{M, {}, {}, {}, {}};
    workload.codes.resize(options.code_count * M);
    workload.norms.resize(options.code_count);
    workload.lut.resize(static_cast<size_t>(M) * Workload::lut_stride);
    workload.ids.resize(options.distance_count);

    std::mt19937 random(options.seed + M);
    for (uint8_t &value : workload.codes)
        value = static_cast<uint8_t>(random());
    for (uint8_t &value : workload.norms)
        value = static_cast<uint8_t>(random());
    for (float &value : workload.lut)
        value = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 1000.0f;
    for (uint32_t &id : workload.ids)
        id = static_cast<uint32_t>(random() % options.code_count);
    return workload;
}

void finish_distances(const Workload &workload, size_t begin, size_t count, float *output)
{
    constexpr float query_norm = 42.0f;
    constexpr float norm_min = 10.0f;
    constexpr float norm_scale = 0.25f;
    for (size_t j = 0; j < count; ++j)
    {
        const uint32_t id = workload.ids[begin + j];
        output[j] =
            query_norm + norm_min + (static_cast<float>(workload.norms[id]) + 0.5f) * norm_scale - 2.0f * output[j];
    }
}

void run_method(Method method, const Workload &workload, size_t repeats, std::vector<float> &output)
{
    const uint32_t M = workload.M;
    const float *lut = workload.lut.data();
    const size_t count = workload.ids.size();
    for (size_t repeat = 0; repeat < repeats; ++repeat)
    {
        for (size_t i = 0; i < count; i += 16)
        {
            std::array<const uint8_t *, 16> codes;
            for (size_t j = 0; j < codes.size(); ++j)
                codes[j] = workload.codes.data() + static_cast<size_t>(workload.ids[i + j]) * M;

            if (method == Method::batch4)
            {
                for (size_t j = 0; j < 16; j += 4)
                    distances_4_avx512(codes[j], codes[j + 1], codes[j + 2], codes[j + 3], lut, M, Workload::lut_stride,
                                       output.data() + i + j);
            }
            else if (method == Method::batch8)
            {
                for (size_t j = 0; j < 16; j += 8)
                    distances_8(codes.data() + j, lut, M, Workload::lut_stride, output.data() + i + j);
            }
            else
                distances_16_avx512(codes, lut, M, Workload::lut_stride, output.data() + i);
            finish_distances(workload, i, 16, output.data() + i);
        }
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

double timed_run(Method method, const Workload &workload, const Options &options, std::vector<float> &output)
{
    const auto start = std::chrono::steady_clock::now();
    run_method(method, workload, options.repeats, output);
    const auto finish = std::chrono::steady_clock::now();
    result_sink = std::accumulate(output.begin(), output.end(), 0.0f);
    const double operations = static_cast<double>(workload.ids.size()) * options.repeats;
    return std::chrono::duration<double, std::nano>(finish - start).count() / operations;
}

void benchmark(uint32_t M, const Options &options)
{
    Workload workload = make_workload(M, options);
    constexpr size_t method_count = static_cast<size_t>(Method::count);
    std::array<std::vector<float>, method_count> outputs;
    std::array<std::vector<double>, method_count> timings;
    for (auto &output : outputs)
        output.resize(options.distance_count);

    for (size_t method = 0; method < method_count; ++method)
        run_method(static_cast<Method>(method), workload, 1, outputs[method]);
    std::array<float, method_count> max_errors{};
    for (size_t method = 1; method < method_count; ++method)
    {
        for (size_t i = 0; i < options.distance_count; ++i)
            max_errors[method] = std::max(max_errors[method], std::abs(outputs[0][i] - outputs[method][i]));
        if (max_errors[method] > 1e-3f)
            throw std::runtime_error(std::string(method_names[method]) + " failed correctness check");
    }

    // Alternate method order to reduce frequency/thermal-order bias.
    for (size_t sample = 0; sample < options.samples; ++sample)
        for (size_t position = 0; position < method_count; ++position)
        {
            const size_t method = (sample + position) % method_count;
            timings[method].push_back(timed_run(static_cast<Method>(method), workload, options, outputs[method]));
        }

    std::array<Statistics, method_count> stats;
    for (size_t method = 0; method < method_count; ++method)
        stats[method] = summarize(std::move(timings[method]));

    std::cout << "\nM=" << M << ", LUT=" << (static_cast<size_t>(M) * Workload::lut_stride * sizeof(float) / 1024)
              << " KiB, codes=" << (workload.codes.size() / (1024.0 * 1024.0)) << " MiB\n"
              << std::left << std::setw(18) << "method" << std::right << std::setw(16) << "median ns/code"
              << std::setw(14) << "vs batch-4" << std::setw(14) << "best" << std::setw(14) << "worst" << '\n';
    for (size_t method = 0; method < method_count; ++method)
    {
        const double speed = stats[static_cast<size_t>(Method::batch4)].median / stats[method].median;
        std::cout << std::left << std::setw(18) << method_names[method] << std::right << std::fixed
                  << std::setprecision(2) << std::setw(16) << stats[method].median << std::setw(13) << speed << "x"
                  << std::setw(14) << stats[method].minimum << std::setw(14) << stats[method].maximum << '\n';
    }
    std::cout << std::scientific << std::setprecision(3) << "max abs difference from batch-4: batch-8=" << max_errors[1]
              << ", batch-16=" << max_errors[2] << std::defaultfloat << '\n';
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
#if defined(__GNUC__) || defined(__clang__)
        if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512cd") ||
            !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq") ||
            !__builtin_cpu_supports("avx512bw"))
            throw std::runtime_error("this benchmark requires AVX512F, CD, VL, DQ, and BW");
#endif
        const Options options = parse_options(argc, argv);
        std::cout << "AVX512 RQ LUT benchmark (uint8 codes, stride 256)\n"
                  << "codes=" << options.code_count << ", distances=" << options.distance_count
                  << ", repeats=" << options.repeats << ", samples=" << options.samples << '\n';
        for (uint32_t M : options.stages)
            benchmark(M, options);
        std::cout << "\nresult sink: " << result_sink << '\n';
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
