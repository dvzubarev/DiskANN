# Testing

The test suite is built with the [Boost.Test] framework and lives under
[`tests/`](tests/). The single binary `diskann_unit_tests` contains every test
case; individual suites and cases are selected with Boost.Test's `--run_test`
filter.

[Boost.Test]: https://www.boost.org/doc/libs/release/libs/test/doc/html/index.html

## Build

```bash
# from the repo root
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target diskann_unit_tests -j"$(nproc)"
```

The binary is `build/tests/diskann_unit_tests`.

> ASan/Debug builds: if you configure with `-DCMAKE_BUILD_TYPE=Debug` and the
> compiler links libasan, preload it before running so the runtime initialises
> correctly:
> ```bash
> export LD_PRELOAD="$(ldd build/tests/diskann_unit_tests | grep libasan | awk '{print $3}')"
> export ASAN_OPTIONS=detect_leaks=0   # leak reports from transitive libs are noisy
> ```

## Listing available tests

```bash
./diskann_unit_tests --list_content
```

The disk-index end-to-end tests live in the `DiskIndexE2E_tests` suite:

```
DiskIndexE2E_tests*
    test_build_and_search_synthetic*   # always runs; generates data on the fly
    test_build_and_search_sift*        # opt-in; needs the SIFT dataset (see below)
```

## Running the e2e tests only

Use the `--run_test` filter with the suite name (the trailing `/*` selects all
cases inside the suite):

```bash
# both e2e cases
./diskann_unit_tests --run_test='DiskIndexE2E_tests/*'

# just the synthetic case (no external data required)
./diskann_unit_tests --run_test='DiskIndexE2E_tests/test_build_and_search_synthetic/*'

# just the SIFT case
./diskann_unit_tests --run_test='DiskIndexE2E_tests/test_build_and_search_sift/*'
```

> Quote the filter (`'...'`) so the shell does not glob the `*`.

## Seeing `BOOST_TEST_MESSAGE` output

By default Boost.Test only prints errors/warnings. The e2e tests emit progress
(`[1/4] train_codec`, per-`L` recall tables, dataset paths, …) via
`BOOST_TEST_MESSAGE`, which only appears at log level `message` or higher:

```bash
./diskann_unit_tests --run_test='DiskIndexE2E_tests/*' --log_level=message
```

`--log_level=test_suite` is slightly quieter (prints suite enter/leave + all
messages) and is a good default for the e2e tests:

```bash
./diskann_unit_tests --run_test='DiskIndexE2E_tests/*' --log_level=test_suite
```

Available levels (most to least verbose):
`all`, `success`, `test_suite`, `message`, `warning`, `error`, `cpp_exception`,
`system_error`, `fatal_error`, `nothing`.

## Skipping the e2e tests

Boost.Test supports negated filters with a leading `!`. To run **everything
except** the disk-index e2e suite:

```bash
./diskann_unit_tests --run_test='!DiskIndexE2E_tests'
```

The suite is reported as `skipped because disabled` and the remaining suites
run normally. This is useful in CI or for a fast feedback loop, since the e2e
tests build a full disk index and take ~10–20 s each.

You can also exclude a single case:

```bash
./diskann_unit_tests --run_test='!DiskIndexE2E_tests/test_build_and_search_sift'
```

## Running on the real SIFT-UINT8 dataset

The `test_build_and_search_sift` case is **skipped by default** — it only runs
when the `DISKANN_SIFT_UINT8_DIR` environment variable points at a directory
containing the standard SIFT-UINT8 files:

```
base.u8bin   train.u8bin   test.u8bin   gt.ibin   (optionally gt-100k.ibin)
```

```bash
export DISKANN_SIFT_UINT8_DIR=/path/to/sift_uint8
./diskann_unit_tests --run_test='DiskIndexE2E_tests/test_build_and_search_sift/*' --log_level=test_suite
```

The SIFT test always uses the first **100 000** base points. If
`gt-100k.ibin` is present (ground truth over the 100 k subset) it is preferred;
otherwise `gt.ibin` is used (ground truth over the full 1 M set, which caps
recall at ~10 % — so prefer the 100 k variant).

Without the env var set the case prints
`skipped (set DISKANN_SIFT_UINT8_DIR to enable the SIFT e2e test)` and exits
successfully.

## Synthetic dataset (default)

`test_build_and_search_synthetic` needs no external data. It generates a small
**clustered** uint8 dataset on the fly with a **fixed seed**, so recall numbers
are reproducible across runs and machines:

| L  | recall@10 (stable) |
|----|---------------------|
| 10 | ~13 %               |
| 20 | ~27 %               |
| 30 | ~40 %               |
| 40 | ~52 %               |
| 50 | ~64 %               |

Absolute recall is lower than SIFT (the synthetic data is harder for PQ
ranking) but stable within ~1.5 pp. The assertions check floors well below
these values (10 % @ L=10, 58 % @ L=50) plus monotonic increase in `L`, so
they catch real regressions without being flaky.

The dataset is written to a temporary scratch directory (`/tmp/diskann_e2e_*`)
which is cleaned up automatically when the test finishes.

## Via CTest

The `diskann_unit_tests` target is also registered with CTest:

```bash
cd build && ctest -R diskann_unit_tests --verbose
```

CTest runs the binary with no filters, so it executes the full suite including
the synthetic e2e test. To pass extra args (e.g. a log level) through CTest:

```bash
ctest -R diskann_unit_tests --verbose --output-on-failure
# or run the binary directly for finer control (as shown above)
```
