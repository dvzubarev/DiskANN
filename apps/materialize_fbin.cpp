// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// materialize_fbin — download a .fbin / .ibin (e.g. gt.ibin) file from S3
/// (or any remote storage supported by the mount table) to the local cache
/// and print the resulting local path to stdout.
///
/// Returns 0 on success, non-zero on failure (file not found, invalid header,
/// network error, etc.).

#include <iostream>
#include <limits>
#include <string>

#include <boost/program_options.hpp>

#include "program_options_utils.hpp"
#include "storage_backend.h"
#include "fbin_file.h"

namespace po = boost::program_options;

int main(int argc, char **argv)
{
    std::string file_path;
    size_t npts = std::numeric_limits<size_t>::max();
    program_options_utils::s3_options_t s3_opts;

    po::options_description desc{program_options_utils::make_program_description(
        "materialize_fbin",
        "Download a .fbin/.ibin file from S3 (or other remote storage) to the "
        "local cache and print the local path.")};

    try
    {
        desc.add_options()("help,h", "Print information on arguments");

        po::options_description required_configs("Required");
        required_configs.add_options()("file_path", po::value<std::string>(&file_path)->required(),
                                       "Path to the .fbin or .ibin file (may be an S3 key or mount-resolved path)");

        po::options_description optional_configs("Optional");
        optional_configs.add_options()(
            "npts", po::value<size_t>(&npts)->default_value(npts),
            "Number of points to materialize (default: all points)");
        program_options_utils::add_s3_options(optional_configs, s3_opts);

        desc.add(required_configs).add(optional_configs);

        po::positional_options_description pos;
        pos.add("file_path", 1);

        po::variables_map vm;
        po::store(po::command_line_parser(argc, argv).options(desc).positional(pos).run(), vm);
        if (vm.count("help"))
        {
            std::cout << desc << std::endl;
            return 0;
        }
        po::notify(vm);
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }

    // --- Initialize storage backend if S3 options are provided -----------
    if (!s3_opts.roots.empty() || !s3_opts.s3_endpoint.empty() ||
        !s3_opts.local_tmp_dir.empty() || !s3_opts.local_cache_dir.empty())
    {
        diskann::StorageConfig cfg;
        for (const auto &spec : s3_opts.roots)
            cfg.mounts.push_back(diskann::parse_mount_spec(spec));
        cfg.s3_endpoint = s3_opts.s3_endpoint;
        cfg.s3_region = s3_opts.s3_region;
        cfg.s3_access_key = s3_opts.s3_access_key;
        cfg.s3_secret_key = s3_opts.s3_secret_key;
        cfg.s3_connect_timeout_ms = s3_opts.s3_connect_timeout_ms;
        cfg.s3_request_timeout_ms = s3_opts.s3_request_timeout_ms;
        cfg.s3_max_retries = s3_opts.s3_max_retries;
        cfg.s3_use_anon_creds = s3_opts.s3_use_anon_creds;
        cfg.local_cache_dir = s3_opts.local_cache_dir;
        cfg.local_tmp_dir = s3_opts.local_tmp_dir;
        diskann::init_global_storage_backend(cfg);
    }

    // --- Materialize -----------------------------------------------------
    try
    {
        // ensure_local_fbin reads the header, validates it, and downloads the
        // file to the local cache.  Works for any bin format (.fbin,
        // .ibin, gt.ibin, etc.) since it infers element size from the header.
        // When --npts is not provided, SIZE_MAX downloads all points (req_npts
        // is clamped to the actual point count inside ensure_local_fbin).
        std::string local_path = diskann::ensure_local_fbin(file_path, npts);
        std::cout << local_path << std::endl;
        return 0;
    }
    catch (const diskann::ANNException &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
