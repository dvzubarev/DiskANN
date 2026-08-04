// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

/// @file
/// diskann_storage_cli -- command-line interface to the DiskANN storage backends.
///
/// Supports all StorageBackend operations via subcommands, with path
/// resolution handled by diskann::resolve_storage.
///
/// Usage:
///   diskann_storage_cli <command> --roots <mount> [OPTIONS]
///
/// Commands:
///   exists        Check if a path exists (exit 0 if yes, 1 if no)
///   head          Print object metadata (size, last-modified)
///   list          List entries under a prefix/directory
///   download      Download a file to local cache, print local path
///   download-fbin Download a .fbin/.ibin file with optional point limit
///   remove        Delete a remote object
///   rename        Rename/move a remote object
///   copy          Copy a file between backends
///   put           Upload a local file to the backend
///
/// Examples:
///   diskann_storage_cli exists --roots s3://ann-data --path data/sift/base.u8bin
///   diskann_storage_cli head   --roots s3://ann-data --path data/sift/base.u8bin
///   diskann_storage_cli list   --roots s3://ann-data --path data/sift/
///   diskann_storage_cli download-fbin --roots s3://ann-data --path data/sift/base.u8bin --npts 10000
///   diskann_storage_cli download --roots s3://ann-data --path data/config.json
///   diskann_storage_cli remove --roots s3://ann-data --path data/old.bin
///   diskann_storage_cli rename --roots s3://ann-data --path data/old.bin --dest data/new.bin
///   diskann_storage_cli copy   --roots s3://ann-data --path data/src.bin --dest data/dst.bin
///   diskann_storage_cli put    --roots s3://ann-data --path remote/key.bin --local /tmp/local.bin

#include <iostream>
#include <limits>
#include <string>

#include <boost/program_options.hpp>

#include "program_options_utils.hpp"
#include "storage_backend.h"
#include "fbin_file.h"

namespace po = boost::program_options;

static void print_usage(const po::options_description &desc)
{
    std::cout << "\ndiskann_storage_cli -- DiskANN storage backend CLI\n"
              << "\nUsage:\n"
              << "  diskann_storage_cli <command> [OPTIONS]\n"
              << "\nCommands:\n"
              << "  exists          Check if a path exists\n"
              << "  head            Print object metadata (size, last-modified)\n"
              << "  list            List entries under a prefix/directory\n"
              << "  download        Download a file to local cache\n"
              << "  download-fbin   Download a .fbin/.ibin file with optional point limit\n"
              << "  remove          Delete a remote object\n"
              << "  rename          Rename/move a remote object (requires --dest)\n"
              << "  copy            Copy a file between paths (requires --dest)\n"
              << "  put             Upload a local file to the backend (requires --local)\n"
              << std::endl;
    std::cout << desc << std::endl;
}

int main(int argc, char **argv)
{
    std::string command;
    std::string path;
    std::string dest;
    std::string local_path;
    size_t npts = std::numeric_limits<size_t>::max();
    program_options_utils::s3_options_t s3_opts;

    po::options_description desc{program_options_utils::make_program_description(
        "diskann_storage_cli",
        "DiskANN storage backend CLI -- all StorageBackend operations via subcommands.")};

    try
    {
        desc.add_options()("help,h", "Print information on arguments");

        po::options_description required_configs("Required");
        required_configs.add_options()
            ("path", po::value<std::string>(&path)->required(),
             "Primary path / object key");

        po::options_description optional_configs("Optional");
        optional_configs.add_options()
            ("dest", po::value<std::string>(&dest),
             "Destination path for rename/copy")
            ("local", po::value<std::string>(&local_path),
             "Local file path for put/upload")
            ("npts", po::value<size_t>(&npts)->default_value(npts),
             "Number of points for download-fbin mode (default: all)");
        program_options_utils::add_s3_options(optional_configs, s3_opts);

        desc.add(required_configs);
        desc.add(optional_configs);

        po::positional_options_description pos;
        pos.add("command", 1);

        po::options_description hidden;
        hidden.add_options()
            ("command", po::value<std::string>(&command)->required(), "Command");

        po::options_description all;
        all.add(desc).add(hidden);

        po::variables_map vm;
        po::store(po::command_line_parser(argc, argv).options(all).positional(pos).run(), vm);

        if (vm.count("help"))
        {
            print_usage(desc);
            return 0;
        }
        po::notify(vm);
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error: " << ex.what() << '\n';
        print_usage(desc);
        return 1;
    }

    // --- Initialize storage backend --------------------------------------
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
        cfg.s3_log_level = s3_opts.s3_log_level;
        cfg.s3_log_stderr = s3_opts.s3_log_stderr;
        cfg.local_cache_dir = s3_opts.local_cache_dir;
        cfg.local_tmp_dir = s3_opts.local_tmp_dir;
        diskann::init_global_storage_backend(cfg);
    }

    // --- Resolve and execute ---------------------------------------------
    try
    {
        auto rp = diskann::resolve_storage(path);
        auto &backend = rp.backend;
        auto &sp = rp.path;

        if (command == "exists")
        {
            bool result = backend.exists(sp);
            std::cout << (result ? "true" : "false") << std::endl;
            return result ? 0 : 1;
        }
        else if (command == "head")
        {
            auto info = backend.head_object(sp);
            std::cout << "size:            " << info.size << std::endl;
            if (!info.last_modified.empty())
                std::cout << "last_modified:   " << info.last_modified << std::endl;
            if (!info.md5sum.empty())
                std::cout << "md5sum:   " << info.md5sum << std::endl;
            return 0;
        }
        else if (command == "list")
        {
            auto entries = backend.list(sp);
            for (const auto &entry : entries)
            {
                if (entry.is_dir)
                    std::cout << entry.key << "/" << std::endl;
                else
                    std::cout << entry.key << "\t" << entry.size << std::endl;
            }
            return 0;
        }
        else if (command == "download")
        {
            std::string local = backend.ensure_local(sp);
            std::cout << local << std::endl;
            return 0;
        }
        else if (command == "download-fbin")
        {
            std::string local = diskann::ensure_local_fbin(path, npts);
            std::cout << local << std::endl;
            return 0;
        }
        else if (command == "remove")
        {
            backend.remove(sp);
            std::cout << "removed: " << path << std::endl;
            return 0;
        }
        else if (command == "rename")
        {
            if (dest.empty())
            {
                std::cerr << "Error: rename requires --dest (destination)" << std::endl;
                return 1;
            }
            auto rp2 = diskann::resolve_storage(dest);
            // rename requires same backend
            if (&backend != &rp2.backend)
            {
                std::cerr << "Error: rename requires source and destination on the same backend" << std::endl;
                return 1;
            }
            backend.rename(sp, rp2.path);
            std::cout << "renamed: " << path << " -> " << dest << std::endl;
            return 0;
        }
        else if (command == "copy")
        {
            if (dest.empty())
            {
                std::cerr << "Error: copy requires --dest (destination)" << std::endl;
                return 1;
            }
            auto rp2 = diskann::resolve_storage(dest);
            backend.copy(sp, rp2.backend, rp2.path);
            std::cout << "copied: " << path << " -> " << dest << std::endl;
            return 0;
        }
        else if (command == "put")
        {
            if (local_path.empty())
            {
                std::cerr << "Error: put requires --local (source local file)" << std::endl;
                return 1;
            }
            backend.copy_from_local(local_path, sp);
            std::cout << "uploaded: " << local_path << " -> " << sp.bucket() <<'/'<< sp.key() << std::endl;
            return 0;
        }
        else
        {
            std::cerr << "Error: unknown command '" << command << "'" << std::endl;
            print_usage(desc);
            return 1;
        }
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
