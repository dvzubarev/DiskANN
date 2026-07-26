// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "common_includes.h"
#include <boost/program_options.hpp>

#include "disk_index_searcher.h"
#include "program_options_utils.hpp"

namespace po = boost::program_options;

// ===========================================================================
// search_disk_index — thin wrapper around DiskIndexSearcher.
//
// The two outer loops (over runs_cnt and Lvec) plus aggregation, printing and
// result saving live here. All the heavy lifting (query / GT / index loading,
// node caching, starter vectors, batched search) is handled by
// DiskIndexSearcher (see include/disk_index_searcher.h).
// ===========================================================================

template <typename T, typename CT = T, typename LabelT = uint32_t>
int search_disk_index(diskann::Metric &metric, const diskann::index_artifacts_t &artifacts,
                      const std::string &result_output_prefix, const std::string &query_file_prefix,
                      std::string &gt_file, const uint32_t num_threads, const uint32_t recall_at,
                      const uint32_t beamwidth, const uint32_t num_nodes_to_cache,
                      const uint32_t search_io_limit, const std::vector<uint32_t> &Lvec,
                      const float fail_if_recall_below, const std::vector<std::string> &query_filters,
                      const bool use_reorder_data = false, const bool print_io_time = false,
                      const search_disk_extra_opts &extra_opts = search_disk_extra_opts())
{
    (void)search_io_limit; // unused — kept for API compatibility

    diskann::cout << "Search parameters: #threads: " << num_threads << ", ";
    if (beamwidth <= 0)
        diskann::cout << "beamwidth to be optimized for each L value" << std::endl;
    else
        diskann::cout << " beamwidth: " << beamwidth << std::endl;

    // --- construct the searcher (loads query, GT, index, starters) --------
    DiskIndexSearcher<T, CT, LabelT> searcher(metric, artifacts, query_file_prefix, gt_file, num_threads,
                                               num_nodes_to_cache, extra_opts);

    size_t query_num = searcher.query_num();

    // result storage (per L test_id) — last run's results are saved
    std::vector<std::vector<uint32_t>> query_result_ids(Lvec.size());
    std::vector<std::vector<float>> query_result_dists(Lvec.size());

    uint32_t optimized_beamwidth = beamwidth > 0 ? beamwidth : 2;
    double best_recall = 0.0;
    double starters_diversification = -1;

    std::vector<std::vector<search_result_t>> all_results;
    for (int run_num = 0; run_num < extra_opts.runs_cnt; ++run_num)
    {
        std::vector<search_result_t> run_results;
        for (uint32_t test_id = 0; test_id < Lvec.size(); test_id++)
        {
            prepare_index_page_cache(artifacts.resolve(diskann::Artifact::disk_index) + "_disk.index", extra_opts);

            uint32_t L = Lvec[test_id];
            uint32_t SL = 0;
            if (not extra_opts.SLvec.empty())
                SL = extra_opts.SLvec[test_id];

            if (L + SL < recall_at)
            {
                diskann::cout << "Ignoring search with L:" << L + SL << " since it's smaller than K:" << recall_at
                              << std::endl;
                continue;
            }

            query_result_ids[test_id].resize(recall_at * query_num);
            query_result_dists[test_id].resize(recall_at * query_num);

            std::vector<uint64_t> result_ids_64(recall_at * query_num);
            search_result_t result =
                searcher.search(recall_at, L, SL, optimized_beamwidth, use_reorder_data, query_filters, result_ids_64,
                                query_result_dists[test_id]);

            diskann::convert_types<uint64_t, uint32_t>(result_ids_64.data(), query_result_ids[test_id].data(),
                                                       query_num, recall_at);

            best_recall = std::max(result.recall, best_recall);
            if (starters_diversification == -1)
                starters_diversification = result.starters_diversification;
            run_results.push_back(result);
        }
        all_results.push_back(run_results);
    }

    // --- print aggregated table -------------------------------------------
    diskann::cout.setf(std::ios_base::fixed, std::ios_base::floatfield);
    diskann::cout.precision(2);

    std::string recall_string = "Recall@" + std::to_string(recall_at);
    diskann::cout << std::setw(6) << "L" << std::setw(12) << "Cache hits" << std::setw(16) << "QPS" << std::setw(19)
                  << "Mean Latency (μs)" << std::setw(16) << "Mean IOs" << std::setw(20) << "Precompute (μs)"
                  << std::setw(16) << "CPU (μs)";
    if (print_io_time)
    {
        diskann::cout << std::setw(16) << "IO (μs)" << std::setw(20) << "Precomp wait (μs)" << std::setw(20)
                      << "Search wait (μs)";
    }
    if (searcher.has_ground_truth())
    {
        diskann::cout << std::setw(16) << recall_string;
    }
    diskann::cout << std::endl;

    diskann::cout << "==================================================================================================="
                     "============================"
                  << std::endl;

    for (int level = 0; level < Lvec.size(); ++level)
    {
        std::list<search_result_t> level_results;
        for (const auto &run_results : all_results)
        {
            if (level < (int)run_results.size())
                level_results.push_back(run_results[level]);
        }
        if (level_results.empty())
            continue;
        auto ar = aggregate_run_results(extra_opts.runs_aggregate_strategy, level_results);
        diskann::cout << std::setw(6) << Lvec[level] << std::setw(12) << ar.mean_cache_hits << std::setw(16) << ar.qps
                      << std::setw(16) << ar.mean_latency << std::setw(16) << ar.mean_ios << std::setw(20)
                      << ar.mean_precompute_cpu_us << std::setw(16) << ar.mean_cpu_us;
        if (print_io_time)
        {
            diskann::cout << std::setw(16) << ar.mean_io_us << std::setw(20) << ar.mean_precompute_wait_us
                          << std::setw(20) << ar.mean_search_wait_us;
        }
        if (searcher.has_ground_truth())
        {
            diskann::cout << std::setw(16) << ar.recall;
        }
        diskann::cout << std::endl;
    }

    diskann::cout << "Starters diversification across all queries: " << starters_diversification << std::endl;

    // --- save results -----------------------------------------------------
    diskann::cout << "Done searching. Now saving results " << std::endl;
    uint64_t test_id = 0;
    for (auto L : Lvec)
    {
        if (L < recall_at)
            continue;

        std::string cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_idx_uint32.bin";
        diskann::save_bin<uint32_t>(cur_result_path, query_result_ids[test_id].data(), query_num, recall_at);

        cur_result_path = result_output_prefix + "_" + std::to_string(L) + "_dists_float.bin";
        diskann::save_bin<float>(cur_result_path, query_result_dists[test_id++].data(), query_num, recall_at);
    }

    return best_recall >= fail_if_recall_below ? 0 : -1;
}

int main(int argc, char **argv)
{
    std::string data_type, comp_data_type, dist_fn, index_path_prefix, result_path_prefix, query_file, gt_file, filter_label,
        label_type, query_filters_file;
    uint32_t num_threads, K, W, num_nodes_to_cache, search_io_limit;
    std::vector<uint32_t> Lvec, SLvec;
    bool use_reorder_data = false, print_io_time = false;
    float fail_if_recall_below = 0.0f;
    search_disk_extra_opts extra_opts;
    std::string base_path;
    std::vector<std::string> input_prefix_args;

    po::options_description desc{
        program_options_utils::make_program_description("search_disk_index", "Searches on-disk DiskANN indexes")};
    try
    {
        desc.add_options()("help,h", "Print information on arguments");

        // Required parameters
        po::options_description required_configs("Required");
        required_configs.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                                       program_options_utils::DATA_TYPE_DESCRIPTION);
        required_configs.add_options()("comp_data_type", po::value<std::string>(&comp_data_type)->default_value("float"),
                                       program_options_utils::DATA_TYPE_DESCRIPTION);
        required_configs.add_options()("dist_fn", po::value<std::string>(&dist_fn)->required(),
                                       program_options_utils::DISTANCE_FUNCTION_DESCRIPTION);
        required_configs.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(),
                                       program_options_utils::INDEX_PATH_PREFIX_DESCRIPTION);
        required_configs.add_options()("input_prefix", po::value<std::vector<std::string>>(&input_prefix_args)->multitoken(),
                                       "Override the prefix used to read a specific artifact produced by an "
                                       "earlier build step. Repeatable, format: <artifact=prefix>. "
                                       "Artifacts: codebook, compressed, mem_index, disk_index, medoids, "
                                       "centroids, starters, starters_graph. "
                                       "When omitted, the artifact is read from --index_path_prefix.");
        required_configs.add_options()("result_path", po::value<std::string>(&result_path_prefix)->required(),
                                       program_options_utils::RESULT_PATH_DESCRIPTION);
        required_configs.add_options()("query_file", po::value<std::string>(&query_file)->required(),
                                       program_options_utils::QUERY_FILE_DESCRIPTION);
        required_configs.add_options()("recall_at,K", po::value<uint32_t>(&K)->required(),
                                       program_options_utils::NUMBER_OF_RESULTS_DESCRIPTION);
        required_configs.add_options()("search_list,L",
                                       po::value<std::vector<uint32_t>>(&Lvec)->multitoken()->required(),
                                       program_options_utils::SEARCH_LIST_DESCRIPTION);


        // Optional parameters
        po::options_description optional_configs("Optional");

        optional_configs.add_options()("full_starters_list",
                                       po::value<std::vector<uint32_t>>(&extra_opts.SLvec)->multitoken(),
                                       "Size of starters queue to use.");
        optional_configs.add_options()("base_path", po::value<std::string>(&extra_opts.base_path)->default_value(std::string()),
                                       "temp");
        optional_configs.add_options()("roots",
                                       po::value<std::vector<std::string>>(&extra_opts.roots)->multitoken(),
                                       "Mount table entries, format: [^<prefix>=]<uri>. "
                                       "Repeatable. See build_disk_index --help for details.");
        optional_configs.add_options()("s3_endpoint",
                                       po::value<std::string>(&extra_opts.s3_endpoint)->default_value(extra_opts.s3_endpoint),
                                       "S3-compatible endpoint URL (e.g., http://localhost:9000 for MinIO)");
        optional_configs.add_options()("s3_region",
                                       po::value<std::string>(&extra_opts.s3_region)->default_value(extra_opts.s3_region),
                                       "S3 region (default: us-east-1)");
        optional_configs.add_options()("s3_access_key",
                                       po::value<std::string>(&extra_opts.s3_access_key)->default_value(extra_opts.s3_access_key),
                                       "S3 access key (empty = use default credentials chain)");
        optional_configs.add_options()("s3_secret_key",
                                       po::value<std::string>(&extra_opts.s3_secret_key)->default_value(extra_opts.s3_secret_key),
                                       "S3 secret key (empty = use default credentials chain)");
        optional_configs.add_options()("local_cache_dir",
                                       po::value<std::string>(&extra_opts.local_cache_dir)->default_value(extra_opts.local_cache_dir),
                                       "Directory for S3 object cache (default: system temp)");
        optional_configs.add_options()("local_tmp_dir",
                                       po::value<std::string>(&extra_opts.local_tmp_dir)->default_value(extra_opts.local_tmp_dir),
                                       "Directory for temporary files (default: system temp)");
        optional_configs.add_options()("gt_file", po::value<std::string>(&gt_file)->default_value(std::string("null")),
                                       program_options_utils::GROUND_TRUTH_FILE_DESCRIPTION);
        optional_configs.add_options()("beamwidth,W", po::value<uint32_t>(&W)->default_value(2),
                                       program_options_utils::BEAMWIDTH);
        optional_configs.add_options()("num_nodes_to_cache", po::value<uint32_t>(&num_nodes_to_cache)->default_value(0),
                                       program_options_utils::NUMBER_OF_NODES_TO_CACHE);
        optional_configs.add_options()("local_cache_max_size", po::value<uint32_t>(&extra_opts.local_cache_max_size)->default_value(extra_opts.local_cache_max_size),
                                       program_options_utils::NUMBER_OF_NODES_TO_CACHE);
        optional_configs.add_options()("runs_cnt", po::value<uint32_t>(&extra_opts.runs_cnt)->default_value(extra_opts.runs_cnt),
                                       "If runs_cnt > 1 launch specified number of runs and aggregate results according to --runs_aggregate_strategy.");
        optional_configs.add_options()("runs_aggregate_strategy", po::value<std::string>(&extra_opts.runs_aggregate_strategy)->default_value(extra_opts.runs_aggregate_strategy),
                                       "Runs aggregation strategy (avg by default)."
                                       "Possible values: avg - average all metrics; drop_minmax_avg_rest - drop runs with min/max QPS and average the rest;"
                                       " min - select the run with minimal QPS.");

        optional_configs.add_options()("batch_size", po::value<uint32_t>(&extra_opts.batch_size)->default_value(extra_opts.batch_size),
                                       "Process queries in batches. It has effect only when using with faiss indices.");
        optional_configs.add_options()("precompute_on_gpu", po::bool_switch()->default_value(false),
                                       "Precompute distance for batched queries on gpu (for batch_size > 1).");
        optional_configs.add_options()("unpack_faiss_codes", po::bool_switch()->default_value(false),
                                       "Unpack compressed vectors to uint16_t codes to speed up search.");

        optional_configs.add_options()("disable_starters", po::bool_switch()->default_value(false),
                                       "Do not use starters even if they are stored along with index.");
        optional_configs.add_options()("starters_topk", po::value<uint32_t>(&extra_opts.starters_topk)->default_value(extra_opts.starters_topk),
                                       "For each query vector perform knn on starters and select k most similar of them to start search from their neighbors.");
        optional_configs.add_options()("starters_degree", po::value<uint32_t>(&extra_opts.starters_degree)->default_value(extra_opts.starters_degree),
                                       "Limit max number of neighbors for a starter to this number. "
                                       "If 0 use all neighbours.");

        optional_configs.add_options()("calc_dist_from_block_points", po::bool_switch()->default_value(false),
                                       "Add all points and their neighbour from the block to the search queue.");
        optional_configs.add_options()("use_all_cached_orig_vecs", po::bool_switch()->default_value(false),
                                       "Add all original vectors from the loaded blocks to the final neighbors list(full_retset).");

        optional_configs.add_options()("use_os_page_cache", po::bool_switch()->default_value(false),
                                       "When set to true do not pass O_DIRECT when opening index file.");

        optional_configs.add_options()("os_page_cache_loading_rate", po::value<double>(&extra_opts.os_page_cache_loading_rate)->default_value(extra_opts.os_page_cache_loading_rate),
                                       "When use_os_page_cache is true, preload a portion of pages before search."
                                       "When this value is 0, drop cache for all pages, when 1 load all pages sequentially.");
        optional_configs.add_options()("faiss_gpu_pinned_mem_gb", po::value<uint32_t>(&extra_opts.faiss_gpu_pinned_mem_gb)->default_value(extra_opts.faiss_gpu_pinned_mem_gb),
                                       "Propagated to faiss::gpu::StandardGpuResources::setPinnedMemory()");
        optional_configs.add_options()("faiss_gpu_temp_mem_gb", po::value<uint32_t>(&extra_opts.faiss_gpu_temp_mem_gb)->default_value(extra_opts.faiss_gpu_temp_mem_gb),
                                       "Propagated to faiss::gpu::StandardGpuResources::setTempMemory()");



        optional_configs.add_options()(
            "search_io_limit",
            po::value<uint32_t>(&search_io_limit)->default_value(std::numeric_limits<uint32_t>::max()),
            "Max #IOs for search.  Default value: uint32::max()");
        optional_configs.add_options()("num_threads,T",
                                       po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                                       program_options_utils::NUMBER_THREADS_DESCRIPTION);
        optional_configs.add_options()("use_reorder_data", po::bool_switch()->default_value(false),
                                       "Include full precision data in the index. Use only in "
                                       "conjuction with compressed data on SSD.  Default value: false");
        optional_configs.add_options()("filter_label",
                                       po::value<std::string>(&filter_label)->default_value(std::string("")),
                                       program_options_utils::FILTER_LABEL_DESCRIPTION);
        optional_configs.add_options()("query_filters_file",
                                       po::value<std::string>(&query_filters_file)->default_value(std::string("")),
                                       program_options_utils::FILTERS_FILE_DESCRIPTION);
        optional_configs.add_options()("label_type", po::value<std::string>(&label_type)->default_value("uint"),
                                       program_options_utils::LABEL_TYPE_DESCRIPTION);
        optional_configs.add_options()("fail_if_recall_below",
                                       po::value<float>(&fail_if_recall_below)->default_value(0.0f),
                                       program_options_utils::FAIL_IF_RECALL_BELOW);
        optional_configs.add_options()("print_io_time", po::bool_switch()->default_value(false),
                                       "Print time spent in IO");


        // Merge required and optional parameters
        desc.add(required_configs).add(optional_configs);

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help"))
        {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
        if (vm["use_reorder_data"].as<bool>())
            use_reorder_data = true;
        if (vm["print_io_time"].as<bool>())
            print_io_time = true;
        if (vm["precompute_on_gpu"].as<bool>())
            extra_opts.precompute_on_gpu = true;
        if (vm["unpack_faiss_codes"].as<bool>())
            extra_opts.unpack_faiss_codes = true;
        if (vm["disable_starters"].as<bool>())
            extra_opts.enable_starters = false;
        if (vm["calc_dist_from_block_points"].as<bool>())
            extra_opts.calc_dist_from_block_points = true;
        if (vm["use_all_cached_orig_vecs"].as<bool>())
            extra_opts.use_all_cached_orig_vecs = true;
        if (vm["use_os_page_cache"].as<bool>())
            extra_opts.use_os_page_cache = true;

    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    diskann::Metric metric;
    if (dist_fn == std::string("mips"))
    {
        metric = diskann::Metric::INNER_PRODUCT;
    }
    else if (dist_fn == std::string("l2"))
    {
        metric = diskann::Metric::L2;
    }
    else if (dist_fn == std::string("cosine"))
    {
        metric = diskann::Metric::COSINE;
    }
    else
    {
        std::cout << "Unsupported distance function. Currently only L2/ Inner "
                     "Product/Cosine are supported."
                  << std::endl;
        return -1;
    }

    if ((data_type != std::string("float")) && (metric == diskann::Metric::INNER_PRODUCT))
    {
        std::cout << "Currently support only floating point data for Inner Product." << std::endl;
        return -1;
    }

    if (use_reorder_data && data_type != std::string("float"))
    {
        std::cout << "Error: Reorder data for reordering currently only "
                     "supported for float data type."
                  << std::endl;
        return -1;
    }

    if (filter_label != "" && query_filters_file != "")
    {
        std::cerr << "Only one of filter_label and query_filters_file should be provided" << std::endl;
        return -1;
    }

    if(not extra_opts.SLvec.empty() and extra_opts.SLvec.size() != Lvec.size()){
        std::cerr << "SLvec should have the same number of values as Lvec" << std::endl;
        return -1;
    }

    std::vector<std::string> query_filters;
    if (filter_label != "")
    {
        query_filters.push_back(filter_label);
    }
    else if (query_filters_file != "")
    {
        query_filters = read_file_to_vector_of_strings(query_filters_file);
    }

    // --- storage backend + artifact routing -----------------------------
    if (!extra_opts.roots.empty() || !extra_opts.s3_endpoint.empty() ||
        !extra_opts.local_tmp_dir.empty() || !extra_opts.local_cache_dir.empty())
    {
        diskann::StorageConfig cfg;
        for (const auto &spec : extra_opts.roots)
            cfg.mounts.push_back(diskann::parse_mount_spec(spec));
        cfg.s3_endpoint = extra_opts.s3_endpoint;
        cfg.s3_region = extra_opts.s3_region;
        cfg.s3_access_key = extra_opts.s3_access_key;
        cfg.s3_secret_key = extra_opts.s3_secret_key;
        cfg.local_cache_dir = extra_opts.local_cache_dir;
        cfg.local_tmp_dir = extra_opts.local_tmp_dir;
        diskann::init_global_storage_backend(cfg);
    }

    diskann::index_artifacts_t artifacts;
    artifacts.output_prefix = index_path_prefix;
    for (const auto &spec : input_prefix_args)
    {
        auto eq = spec.find('=');
        if (eq == std::string::npos)
        {
            std::cerr << "Invalid --input_prefix '" << spec << "' (expected <artifact=prefix>)" << std::endl;
            return -1;
        }
        std::string name = spec.substr(0, eq), prefix = spec.substr(eq + 1);
        auto a = diskann::artifact_from_name(name);
        if (a == diskann::Artifact::kCount)
        {
            std::cerr << "Unknown artifact name in --input_prefix: '" << name << "'" << std::endl;
            return -1;
        }
        artifacts.set_input(a, prefix);
    }

    try
    {
        if (!query_filters.empty() && label_type == "ushort")
        {
            if (data_type == std::string("float"))
                return search_disk_index<float, float, uint16_t>(
                    metric, artifacts, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t, diskann::float16_t, uint16_t>(
                    metric, artifacts, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t, int8_t, uint16_t>(
                    metric, artifacts, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t, uint8_t, uint16_t>(
                    metric, artifacts, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);
            else
            {
                std::cerr << "Unsupported data type. Use float or int8 or uint8" << std::endl;
                return -1;
            }
        }
        else {
            if (data_type == std::string("float"))
                if (comp_data_type == std::string("float"))
                    return search_disk_index<float, float>(metric, artifacts,
                                                           result_path_prefix, query_file, gt_file,
                                                           num_threads, K, W, num_nodes_to_cache,
                                                           search_io_limit, Lvec,
                                                           fail_if_recall_below, query_filters,
                                                           use_reorder_data, print_io_time, extra_opts);
                else if (comp_data_type == std::string("uint8"))
                    return search_disk_index<float, uint8_t>(metric, artifacts,
                                                             result_path_prefix, query_file, gt_file,
                                                             num_threads, K, W, num_nodes_to_cache,
                                                             search_io_limit, Lvec,
                                                             fail_if_recall_below, query_filters,
                                                             use_reorder_data, print_io_time, extra_opts);
                else {
                    std::cerr << "Unsupported comp data type. Use float or uint8" << std::endl;
                    return -1;
                }

            else if (data_type == std::string("float16"))
                return search_disk_index<diskann::float16_t>(
                    metric, artifacts, result_path_prefix, query_file, gt_file, num_threads, K, W,
                    num_nodes_to_cache, search_io_limit, Lvec, fail_if_recall_below, query_filters,
                    use_reorder_data, print_io_time, extra_opts);

            else if (data_type == std::string("int8"))
                return search_disk_index<int8_t>(metric, artifacts, result_path_prefix, query_file, gt_file,
                                                 num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                 fail_if_recall_below, query_filters, use_reorder_data,
                                                 print_io_time, extra_opts);
            else if (data_type == std::string("uint8"))
                return search_disk_index<uint8_t>(metric, artifacts, result_path_prefix, query_file, gt_file,
                                                  num_threads, K, W, num_nodes_to_cache, search_io_limit, Lvec,
                                                  fail_if_recall_below, query_filters, use_reorder_data,
                                                  print_io_time, extra_opts);
            else {
                std::cerr << "Unsupported data type. Use float or int8 or uint8" << std::endl;
                return -1;
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cout << std::string(e.what()) << std::endl;
        diskann::cerr << "Index search failed." << std::endl;
        return -1;
    }
}
