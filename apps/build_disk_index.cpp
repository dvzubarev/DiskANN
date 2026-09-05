// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <omp.h>
#include <boost/program_options.hpp>

#include "utils.h"
#include "disk_utils.h"
#include "math_utils.h"
#include "index.h"
#include "partition.h"
#include "program_options_utils.hpp"
#include "diskann_extra_opts.h"
#include "faiss_gpu_utils.h"

#include <algorithm>
#include <ranges>

namespace po = boost::program_options;

int main(int argc, char **argv)
{
    std::string data_type, dist_fn, data_path, index_path_prefix, label_file, universal_label,
        label_type;
    std::string work_mode_str;
    std::string partition_shard_data_reader = "async";
    std::vector<std::string> input_prefix_args;

    uint32_t num_threads, R, L, disk_PQ, build_PQ, QD, Lf, filter_threshold;
    float B, M;
    bool append_reorder_data = false;
    bool use_opq = false;

    diskann::disk_builder_extra_opts_t extra_opts;
    program_options_utils::s3_options_t s3_opts;

    po::options_description desc{
        program_options_utils::make_program_description("build_disk_index", "Build a disk-based index.")};
    try
    {
        desc.add_options()("help,h", "Print information on arguments");

        // Required parameters
        po::options_description required_configs("Required");
        required_configs.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                                       program_options_utils::DATA_TYPE_DESCRIPTION);
        required_configs.add_options()("dist_fn", po::value<std::string>(&dist_fn)->required(),
                                       program_options_utils::DISTANCE_FUNCTION_DESCRIPTION);
        required_configs.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(),
                                       program_options_utils::INDEX_PATH_PREFIX_DESCRIPTION);
        required_configs.add_options()("input_prefix", po::value<std::vector<std::string>>(&input_prefix_args)->multitoken(),
                                       "Override the prefix used to read a specific artifact produced by an "
                                       "earlier build step. Repeatable, format: <artifact=prefix>. "
                                       "Artifacts: train_codec, encode_base, train_disk_codec, encode_disk_base, build_graph, create_disc_layout, "
                                       "assign_points_to_blocks, assign_base_points_to_centers, train_starters, "
                                       "assign_starters, partition_init, partition_build_index, partition_merge. "
                                       "Use partition_build_index<N> to route an individual shard index. "
                                       "When omitted, the artifact is read from --index_path_prefix.");
        required_configs.add_options()("data_path", po::value<std::string>(&data_path)->required(),
                                       program_options_utils::INPUT_DATA_PATH);
        required_configs.add_options()("search_DRAM_budget,B", po::value<float>(&B)->required(),
                                       "DRAM budget in GB for searching the index to set the "
                                       "compressed level for data while search happens");
        required_configs.add_options()("build_DRAM_budget,M", po::value<float>(&M)->required(),
                                       "DRAM budget in GB for building the index");

        // Optional parameters
        po::options_description optional_configs("Optional");
        optional_configs.add_options()("faiss_index",
                                       po::value<std::string>(&extra_opts.faiss_index),
                                       "Faiss index factory string");
        optional_configs.add_options()("disk_vector_faiss_index",
                                       po::value<std::string>(&extra_opts.disk_vector_faiss_index)
                                           ->default_value(extra_opts.disk_vector_faiss_index),
                                       "Standalone Faiss factory for compressed disk reranking vectors (SQ, RaBitQ, or EDEN)");
        optional_configs.add_options()("disk_vector_trainset_size",
                                       po::value<size_t>(&extra_opts.disk_vector_trainset_size)
                                           ->default_value(extra_opts.disk_vector_trainset_size),
                                       "Independent training sample count for the disk-vector codec; zero selects up to the project limit");
        optional_configs.add_options()("disk_vector_sq_rangestat",
                                       po::value<std::string>(&extra_opts.disk_vector_sq_rangestat)
                                           ->default_value(extra_opts.disk_vector_sq_rangestat),
                                       "SQ range statistic: minmax, quantiles, meanstd, or optim");
        optional_configs.add_options()("disk_vector_sq_rangestat_arg",
                                       po::value<float>(&extra_opts.disk_vector_sq_rangestat_arg)
                                           ->default_value(extra_opts.disk_vector_sq_rangestat_arg),
                                       "Argument supplied to the selected SQ range statistic");
        optional_configs.add_options()("disk_vector_encode_batch_bytes",
                                       po::value<size_t>(&extra_opts.disk_vector_encode_batch_bytes)
                                           ->default_value(extra_opts.disk_vector_encode_batch_bytes),
                                       "Maximum temporary bytes used by disk-vector encoding batches");
        optional_configs.add_options()("trainset_size",
                                       po::value<size_t>(&extra_opts.trainset_size)->default_value(extra_opts.trainset_size),
                                       "Use this number of points when training PQ/RQ quantization."
                                       "Actual trainset_size is min(trainset_size, num_points)."
                                       "If this value is zero use all points.");
        optional_configs.add_options()("graph",
                                       po::value<std::string>(&extra_opts.graph),
                                       "Build this type of graph, supported: vamana, vamana_gpu,"
                                       " hnsw (only 0layer is used), nsg, cagra. By default: vamana.");
        optional_configs.add_options()("graph_nsg_use_gpu",
                                       po::bool_switch()->default_value(false),
                                       "Speed up some building steps using gpu. ");
        optional_configs.add_options()("graph_max_candidates_size",
                                       po::value<uint32_t>(&extra_opts.graph_max_candidates_size)->default_value(extra_opts.graph_max_candidates_size),
                                       "For vamana/hnsw it is max_occlusion_size.");
        optional_configs.add_options()("graph_nsg_query_mem_limit",
                                       po::value<size_t>(&extra_opts.graph_nsg_query_mem_limit)->default_value(extra_opts.graph_nsg_query_mem_limit),
                                       "When graph_nsg_use_gpu is true, set limit to the memory usage by query vectors.");
        optional_configs.add_options()("graph_nsg_vec_mem_limit",
                                       po::value<size_t>(&extra_opts.graph_nsg_vec_mem_limit)->default_value(extra_opts.graph_nsg_vec_mem_limit),
                                       "When graph_nsg_use_gpu is true, set limit to the memory usage by database vectors.");
        optional_configs.add_options()("graph_vamana_unsaturate",
                                       po::bool_switch()->default_value(false),
                                       "Do not saturate vamana graph at build time.");
        optional_configs.add_options()("graph_vamana_alpha",
                                       po::value<float>(&extra_opts.graph_vamana_alpha)->default_value(extra_opts.graph_vamana_alpha),
                                       "Pruning parameter alpha.");
        optional_configs.add_options()("graph_cagra_build_type",
                                       po::value<std::string>(&extra_opts.graph_cagra_build_type)->default_value(extra_opts.graph_cagra_build_type),
                                       "Cagra knn graph build type. Supported values: nndescent, ivfpq.");
        optional_configs.add_options()("graph_cagra_ensure_conn", po::bool_switch()->default_value(false),
                                       "Propagated to cagra::index_params.guarantee_connectivity");
        optional_configs.add_options()("graph_cagra_ivfpq_nprobes",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_ivfpq_nprobes)->default_value(extra_opts.graph_cagra_ivfpq_nprobes),
                                       "This flag has effect when cagra build type == ivfpq. It is nprobe of the IVF method.");
        optional_configs.add_options()("graph_cagra_ivfpq_pq_dim",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_ivfpq_pq_dim)->default_value(extra_opts.graph_cagra_ivfpq_pq_dim),
                                       "This flag has effect when cagra build type == ivfpq. It is PQ dim in IVF-PQ method.");
        optional_configs.add_options()("graph_cagra_ivfpq_pq_bits",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_ivfpq_pq_bits)->default_value(extra_opts.graph_cagra_ivfpq_pq_bits),
                                       "This flag has effect when cagra build type == ivfpq. It is PQ nbits in IVF-PQ method.");
        optional_configs.add_options()("graph_cagra_ivfpq_nlists",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_ivfpq_nlists)->default_value(extra_opts.graph_cagra_ivfpq_nlists),
                                       "This flag has effect when cagra build type == ivfpq. It is number of centroids in IVF indexing method. "
                                       "By default it will be determined based on the dataset size.");
        optional_configs.add_options()("graph_cagra_ivfpq_refinement_rate",
                                       po::value<double>(&extra_opts.graph_cagra_ivfpq_refinement_rate)->default_value(extra_opts.graph_cagra_ivfpq_refinement_rate),
                                       "IVF-PQ candidates to exact-refine relative to intermediate_graph_degree. Values above 1 improve graph quality at additional build cost.");
        optional_configs.add_options()("graph_cagra_ivfpq_training_fraction",
                                       po::value<double>(&extra_opts.graph_cagra_ivfpq_training_fraction)->default_value(extra_opts.graph_cagra_ivfpq_training_fraction),
                                       "Fraction of rows used to train IVF-PQ. 0 uses the cuVS dataset-size heuristic.");
        optional_configs.add_options()("graph_cagra_nndescent_iters",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_nndescent_iters)->default_value(extra_opts.graph_cagra_nndescent_iters),
                                       "This flag has effect when cagra build type == nndescent. Number of iterations of nndescent method."),
        optional_configs.add_options()("graph_cagra_intermediate_graph_degree",
                                       po::value<uint32_t>(&extra_opts.graph_cagra_intermediate_graph_degree)->default_value(extra_opts.graph_cagra_intermediate_graph_degree),
                                       "Overrides CAGRA intermediate_graph_degree. If 0 (default), use max(128, ceil(1.5*R))."),
        optional_configs.add_options()("graph_cagra_device_memory_gb",
                                       po::value<std::vector<double>>(&extra_opts.graph_cagra_device_memory_gb)->multitoken(),
                                       "Total memory budget in GiB for each CAGRA GPU. Partition planning may reserve graph_cagra_optimize_memory_reserve_fraction from this value."),
        optional_configs.add_options()("graph_cagra_optimize_memory_reserve_fraction",
                                       po::value<double>(&extra_opts.graph_cagra_optimize_memory_reserve_fraction)->default_value(extra_opts.graph_cagra_optimize_memory_reserve_fraction),
                                       "Fraction of each configured CAGRA GPU budget reserved when pruning/optimization is the peak phase."),
        optional_configs.add_options()("graph_vamana_gpu_max_fraction",
                                       po::value<float>(&extra_opts.graph_vamana_gpu_max_fraction)->default_value(extra_opts.graph_vamana_gpu_max_fraction),
                                       "Maximum fraction of dataset inserted per batch.");

        //partitioned builds
        optional_configs.add_options()("partition_balanced_kmeans",
                                       po::bool_switch(&extra_opts.partition_balanced_kmeans)->default_value(false),
                                       "Use balanced k-means centroids and weighted assignment to produce even "
                                       "partition sizes. Centroid fitting falls back to CPU k-means when no GPU "
                                       "is available.");
        optional_configs.add_options()("partition_num",
                                       po::value<uint32_t>(&extra_opts.partition_num),
                                       "Shard number handled by a WM_PARTITION_BUILD_INDEX invocation");
        optional_configs.add_options()("max_partitions_count",
                                       po::value<uint32_t>(&extra_opts.max_partitions_count)->default_value(extra_opts.max_partitions_count),
                                       "Upper bound on the number of shards expected by the caller.");

        //starters
        optional_configs.add_options()("create_n_starters",
                                       po::value<uint32_t>(&extra_opts.create_n_starters)->default_value(extra_opts.create_n_starters),
                                       "Clusterize training dataset and store centroids n for using as starters at search time."
                                       " If create_n_starters is zero do nothing.");
        optional_configs.add_options()("create_base_topk_assignment",
                                       po::value<uint32_t>(&extra_opts.create_base_topk_assignment)->default_value(extra_opts.create_base_topk_assignment),
                                       "Persist the top-k nearest starter IDs for every base point after training; zero disables assignment generation.");
        optional_configs.add_options()("starters_clusterize_algo",
                                       po::value<std::string>(&extra_opts.starters_clusterize_algo)->default_value(extra_opts.starters_clusterize_algo),
                                       "Clustering algorithm: kmeans (default), kmeans++, bal-kmeans (balanced K-means).");
        optional_configs.add_options()("starters_clust_niters",
                                       po::value<uint32_t>(&extra_opts.starters_clust_niters)->default_value(extra_opts.starters_clust_niters),
                                       "Number of iterations of kmeans algo ");
        optional_configs.add_options()("starters_clust_min_points_per_centroid",
                                       po::value<uint32_t>(&extra_opts.starters_clust_min_points_per_centroid)->default_value(extra_opts.starters_clust_min_points_per_centroid),
                                       "Propagated to faiss::ClusteringParameters");
        optional_configs.add_options()("starters_clust_max_points_per_centroid",
                                       po::value<uint32_t>(&extra_opts.starters_clust_max_points_per_centroid)->default_value(extra_opts.starters_clust_max_points_per_centroid),
                                       "Propagated to faiss::ClusteringParameters");

        optional_configs.add_options()("starters_assign_algo",
                                       po::value<std::string>(&extra_opts.starters_assign_algo)->default_value(extra_opts.starters_assign_algo),
                                       "Assign algorithm: nns, nns-batched (default).");
        //assign nns options
        optional_configs.add_options()("starters_nns_prune_alpha",
                                       po::value<float>(&extra_opts.starters_nns_prune_alpha)->default_value(extra_opts.starters_nns_prune_alpha),
                                       "Pruning parameter alpha. Pruning is used when assigning nearest neighbors to each starter."
                                       "If 0 - do not do any pruning.");
        optional_configs.add_options()("starters_nns_max_cands",
                                       po::value<uint32_t>(&extra_opts.starters_nns_max_cands)->default_value(extra_opts.starters_nns_max_cands),
                                       "It defines the number of candidates for each starter. From those candidates R neighbors is chosen.");
        optional_configs.add_options()("starters_nns_degree",
                                       po::value<uint32_t>(&extra_opts.starters_nns_degree)->default_value(extra_opts.starters_nns_degree),
                                       "It defines the number of neighbors that is selected for each starter."
                                       "If it is 0, then use value of max_degree (R) option.");
        optional_configs.add_options()("starters_occ_limit",
                                       po::value<uint32_t>(&extra_opts.starters_occ_limit)->default_value(extra_opts.starters_occ_limit),
                                       "One starter may appear only in up to <starters_occ_limit> clusters.");
        optional_configs.add_options()("starters_clust_spherical", po::bool_switch()->default_value(false),
                                       "Propagated to faiss::ClusteringParameters.");
        optional_configs.add_options()("starters_diversify", po::bool_switch()->default_value(false),
                                       "Make each cluster more unique.");
        optional_configs.add_options()("starters_collect_vec_lvls",
                                       po::value<uint32_t>(&extra_opts.starters_collect_vec_lvls)->default_value(extra_opts.starters_collect_vec_lvls),
                                       "When == 1, then assign most similar vectors to each clusters."
                                       "Similar vector will selected from C=starters_nns_max_cands."
                                       "When > 1 assign to the cluster vectors with different level of similarity."
                                       "With each level vectors become less similar to the centroid of the cluster."
                                       "First level will have R1=3*R/2 vectors, other (R - R1)/(starters_collect_vec_lvls - 1)."
                                       "For each level starting from 2 C is decreased as follows: C=C/2.");

        //assign nns-batched options
        optional_configs.add_options()("starters_interim_cnt_factor",
                                       po::value<uint32_t>(&extra_opts.starters_interim_cnt_factor)->default_value(extra_opts.starters_interim_cnt_factor),
                                       "Select starters_nns_degree * starters_interim_cnt_factor candidates from each batch.");
        optional_configs.add_options()("starters_min_assigned_batches",
                                       po::value<uint32_t>(&extra_opts.starters_min_assigned_batches)->default_value(extra_opts.starters_min_assigned_batches),
                                       "Mininmum number of batches from which select candidates.");
        optional_configs.add_options()("starters_max_assigned_batches",
                                       po::value<uint32_t>(&extra_opts.starters_max_assigned_batches)->default_value(extra_opts.starters_max_assigned_batches),
                                       "Maximum number of batches from which select candidates.");

        optional_configs.add_options()("starters_dist_weight",
                                       po::value<float>(&extra_opts.starters_dist_weight)->default_value(extra_opts.starters_dist_weight),
                                       "Score of the candidate in assignment algo:"
                                       " starters_dist_weight * dist + starters_nns_weight * <common_nns_ratio> + "
                                       "starters_angle_weight * <avg pairwise angular similarity of nns>."
                                       "The less the score the better.");
        optional_configs.add_options()("starters_nns_weight",
                                       po::value<float>(&extra_opts.starters_nns_weight)->default_value(extra_opts.starters_nns_weight),
                                       "See starters_dist_weight.");
        optional_configs.add_options()("starters_angle_weight",
                                       po::value<float>(&extra_opts.starters_angle_weight)->default_value(extra_opts.starters_angle_weight),
                                       "See starters_dist_weight.");

        optional_configs.add_options()("block_assigning_algo", po::value<std::string>(&extra_opts.block_assigning_algo)->default_value(extra_opts.block_assigning_algo),
                                       "Specify algorithm for creating blocks of points that similar to each other."
                                       "It may help to improve search performance by increasing locality of similar points stored on disk."
                                       "Possible values: none, nns, clust."
                                       "none - do not group points into blocks."
                                       "nns_simple - put neighbors of a points into blocks."
                                       "nns_max - maximize mutual neighborhoods of nodes."
                                       "nns_max_clust - maximize mutual neighborhoods of nodes among nodes from the same clusters."
                                       "clust - create blocks based on clusters.");
        optional_configs.add_options()("block_assigning_clust_topk",
                                       po::value<uint32_t>(&extra_opts.block_assigning_clust_topk)->default_value(extra_opts.block_assigning_clust_topk),
                                       "Assign each point to k cluters.");
        optional_configs.add_options()("block_assigning_graph_l2_rerank_k",
                                       po::value<uint32_t>(&extra_opts.block_assigning_graph_l2_rerank_k)->default_value(extra_opts.block_assigning_graph_l2_rerank_k),
                                       "Number of graph-layout candidates reranked by squared L2 distance to the block centroid; 0 disables reranking.")
                                      ("block_assigning_vector_l2_rerank_k",
                                       po::value<uint32_t>(&extra_opts.block_assigning_vector_l2_rerank_k)->default_value(extra_opts.block_assigning_vector_l2_rerank_k),
                                       "Number of vector-layout candidates reranked by squared L2 distance to the block centroid; 0 disables reranking.");
        optional_configs.add_options()("block_size",
                                       po::value<uint32_t>(&extra_opts.block_size)->default_value(extra_opts.block_size),
                                       "Graph block size. In legacy mode it contains vectors and neighbors.");
        optional_configs.add_options()("vector_block_size",
                                       po::value<uint32_t>(&extra_opts.vector_block_size)->default_value(extra_opts.vector_block_size),
                                       "Vector block size for --separate_graph_vector_data.");
        optional_configs.add_options()("separate_graph_vector_data",
                                       po::bool_switch(&extra_opts.separate_graph_vector_data)->default_value(false),
                                       "Experimental graph-only _disk.index plus mandatory .vectors file.");
        optional_configs.add_options()("partition_shard_data_reader",
                                       po::value<std::string>(&partition_shard_data_reader)->default_value("pread"),
                                       "Partition-shard base-vector reader: async (io_uring), pread, or mmap.")
                                      ("partition_shard_data_reader_parallelism",
                                       po::value<uint32_t>(&extra_opts.partition_shard_data_reader_parallelism)
                                           ->default_value(extra_opts.partition_shard_data_reader_parallelism),
                                       "Maximum in-flight async reads, or pread/mmap thread count.")
                                      ("partition_shard_data_reader_max_gap_bytes",
                                       po::value<uint64_t>(&extra_opts.partition_shard_data_reader_max_gap_bytes)
                                           ->default_value(extra_opts.partition_shard_data_reader_max_gap_bytes),
                                       "Largest unselected gap merged into a partition-shard pread.")
                                      ("partition_shard_data_reader_max_read_bytes",
                                       po::value<uint64_t>(&extra_opts.partition_shard_data_reader_max_read_bytes)
                                           ->default_value(extra_opts.partition_shard_data_reader_max_read_bytes),
                                       "Maximum coalesced partition-shard pread size.");

        // Storage configuration (shared S3 options with env-var fallback)
        program_options_utils::add_s3_options(optional_configs, s3_opts);

        optional_configs.add_options()("work_mode", po::value<std::string>(&work_mode_str)->default_value("train_codec,train_disk_codec,train_starters,assign_base_points_to_centers,encode_base,encode_disk_base,build_graph,assign_starters,assign_points_to_blocks,create_disc_layout"),
                                       "Comma separated list of modes (train_codec,train_disk_codec,train_starters,assign_base_points_to_centers,encode_base,encode_disk_base,build_graph,assign_starters,assign_points_to_blocks,create_disc_layout)");
        optional_configs.add_options()("generate_sample_from_base", po::bool_switch()->default_value(false),
                                       "One use of a sample is to warmup caches at the search time.");

        optional_configs.add_options()("base_points_limit",
                                       po::value<size_t>(&extra_opts.base_points_limit)->default_value(extra_opts.base_points_limit),
                                       "Load only base_points_limit from base data. If 0 load all data.");


        optional_configs.add_options()("num_threads,T",
                                       po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                                       program_options_utils::NUMBER_THREADS_DESCRIPTION);
        optional_configs.add_options()("max_degree,R", po::value<uint32_t>(&R)->default_value(64),
                                       program_options_utils::MAX_BUILD_DEGREE);
        optional_configs.add_options()("Lbuild,L", po::value<uint32_t>(&L)->default_value(100),
                                       program_options_utils::GRAPH_BUILD_COMPLEXITY);
        optional_configs.add_options()("QD", po::value<uint32_t>(&QD)->default_value(0),
                                       " Quantized Dimension for compression");
        optional_configs.add_options()("PQ_disk_bytes", po::value<uint32_t>(&disk_PQ)->default_value(0),
                                       "Number of bytes to which vectors should be compressed "
                                       "on SSD; 0 for no compression");
        optional_configs.add_options()("append_reorder_data", po::bool_switch()->default_value(false),
                                       "Include full precision data in the index. Use only in "
                                       "conjuction with compressed data on SSD.");
        optional_configs.add_options()("build_PQ_bytes", po::value<uint32_t>(&build_PQ)->default_value(0),
                                       program_options_utils::BUIlD_GRAPH_PQ_BYTES);
        optional_configs.add_options()("use_opq", po::bool_switch()->default_value(false),
                                       program_options_utils::USE_OPQ);
        optional_configs.add_options()("label_file", po::value<std::string>(&label_file)->default_value(""),
                                       program_options_utils::LABEL_FILE);
        optional_configs.add_options()("universal_label", po::value<std::string>(&universal_label)->default_value(""),
                                       program_options_utils::UNIVERSAL_LABEL);
        optional_configs.add_options()("FilteredLbuild", po::value<uint32_t>(&Lf)->default_value(0),
                                       program_options_utils::FILTERED_LBUILD);
        optional_configs.add_options()("filter_threshold,F", po::value<uint32_t>(&filter_threshold)->default_value(0),
                                       "Threshold to break up the existing nodes to generate new graph "
                                       "internally where each node has a maximum F labels.");
        optional_configs.add_options()("label_type", po::value<std::string>(&label_type)->default_value("uint"),
                                       program_options_utils::LABEL_TYPE_DESCRIPTION);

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
        if (partition_shard_data_reader == "async")
            extra_opts.partition_shard_data_reader = diskann::partition_shard_data_reader_t::async;
        else if (partition_shard_data_reader == "pread")
            extra_opts.partition_shard_data_reader = diskann::partition_shard_data_reader_t::pread;
        else if (partition_shard_data_reader == "mmap")
            extra_opts.partition_shard_data_reader = diskann::partition_shard_data_reader_t::mmap;
        else
            throw std::runtime_error("--partition_shard_data_reader must be async, pread, or mmap");
        if (extra_opts.partition_shard_data_reader_parallelism == 0 ||
            extra_opts.partition_shard_data_reader_parallelism > std::numeric_limits<uint16_t>::max())
            throw std::runtime_error("--partition_shard_data_reader_parallelism must be in [1, 65535]");
        if (extra_opts.partition_shard_data_reader_max_read_bytes == 0)
            throw std::runtime_error("--partition_shard_data_reader_max_read_bytes must be positive");
        if (extra_opts.graph == "cagra")
        {
            if (extra_opts.graph_cagra_num_devices == 0)
                throw std::runtime_error("--graph_cagra_num_devices must be positive when --graph=cagra");
            if (extra_opts.graph_cagra_device_memory_gb.size() != extra_opts.graph_cagra_num_devices)
                throw std::runtime_error("--graph_cagra_device_memory_gb must contain exactly one value per CAGRA device");
            if (std::any_of(extra_opts.graph_cagra_device_memory_gb.begin(),
                            extra_opts.graph_cagra_device_memory_gb.end(),
                            [](double gb) { return gb <= 0; }))
                throw std::runtime_error("all --graph_cagra_device_memory_gb values must be positive");
            if (extra_opts.graph_cagra_optimize_memory_reserve_fraction < 0 ||
                extra_opts.graph_cagra_optimize_memory_reserve_fraction >= 1)
                throw std::runtime_error("--graph_cagra_optimize_memory_reserve_fraction must be in [0, 1)");
            if (extra_opts.graph_cagra_ivfpq_refinement_rate < 1)
                throw std::runtime_error("--graph_cagra_ivfpq_refinement_rate must be at least 1");
            if (extra_opts.graph_cagra_ivfpq_training_fraction < 0 ||
                extra_opts.graph_cagra_ivfpq_training_fraction > 1)
                throw std::runtime_error("--graph_cagra_ivfpq_training_fraction must be in [0, 1]");
        }
        if (vm["append_reorder_data"].as<bool>())
            append_reorder_data = true;
        if (vm["use_opq"].as<bool>())
            use_opq = true;
        if (vm["generate_sample_from_base"].as<bool>())
            extra_opts.generate_sample_from_base = true;
        if (vm["graph_nsg_use_gpu"].as<bool>())
            extra_opts.graph_nsg_use_gpu = true;
        if (vm["graph_vamana_unsaturate"].as<bool>())
            extra_opts.graph_vamana_unsaturate = true;
        if (vm["graph_cagra_ensure_conn"].as<bool>())
            extra_opts.graph_cagra_ensure_conn = true;
        if (vm["starters_clust_spherical"].as<bool>())
            extra_opts.starters_clust_spherical = true;
        if (vm["starters_diversify"].as<bool>())
            extra_opts.starters_diversify = true;

        // Parse the independently routable build stages.
        using std::operator""sv;
        using wm_t = diskann::DiskannBuildWorkMode;
        for(auto m : std::views::split(work_mode_str, ',')){
            if(std::string_view(m) == "train_codec"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_TRAIN_CODEC);
            else if(std::string_view(m) == "train_starters"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_TRAIN_STARTERS);
            else if(std::string_view(m) == "encode_base"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_ENCODE_BASE);
            else if(std::string_view(m) == "train_disk_codec"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_TRAIN_DISK_CODEC);
            else if(std::string_view(m) == "encode_disk_base"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_ENCODE_DISK_BASE);
            else if(std::string_view(m) == "build_graph"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_BUILD_GRAPH);
            else if(std::string_view(m) == "assign_starters"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_ASSIGN_STARTERS);
            else if(std::string_view(m) == "create_disc_layout"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_CREATE_DISC_LAYOUT);
            else if(std::string_view(m) == "assign_points_to_blocks"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_ASSIGN_POINTS_TO_BLOCKS);
            else if(std::string_view(m) == "assign_base_points_to_centers"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_ASSIGN_BASE_POINTS_TO_CENTERS);
            else if(std::string_view(m) == "partition_init"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_PARTITION_INIT);
            else if(std::string_view(m) == "partition_build_index"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_PARTITION_BUILD_INDEX);
            else if(std::string_view(m) == "partition_merge"sv)
                extra_opts.work_mode = wm_t(extra_opts.work_mode | wm_t::WM_PARTITION_MERGE);
            else
                throw std::runtime_error("Unknown work mode: " + std::string(m.data()));
        }

    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    bool use_filters = (label_file != "") ? true : false;
    diskann::Metric metric;
    if (dist_fn == std::string("l2"))
        metric = diskann::Metric::L2;
    else if (dist_fn == std::string("mips"))
        metric = diskann::Metric::INNER_PRODUCT;
    else if (dist_fn == std::string("cosine"))
        metric = diskann::Metric::COSINE;
    else
    {
        std::cout << "Error. Only l2 and mips distance functions are supported" << std::endl;
        return -1;
    }

    if (disk_PQ != 0)
    {
        std::cerr << "PQ_disk_bytes is no longer supported for new index construction; use --disk_vector_faiss_index" << std::endl;
        return -1;
    }
    if (append_reorder_data)
    {
        std::cerr << "--append_reorder_data belongs to the removed disk-PQ build path; use --disk_vector_faiss_index without reorder data" << std::endl;
        return -1;
    }

    if (extra_opts.separate_graph_vector_data && use_filters)
    {
        std::cerr << "--separate_graph_vector_data requires unfiltered search" << std::endl;
        return -1;
    }

    diskann::defaults::init_block_size(extra_opts.block_size);
    diskann::cout<<"Block size is set to "<<diskann::defaults::SECTOR_LEN<<std::endl;

    // Copy S3 options back to extra_opts for downstream consumers.
    extra_opts.roots = s3_opts.roots;
    extra_opts.s3_endpoint = s3_opts.s3_endpoint;
    extra_opts.s3_region = s3_opts.s3_region;
    extra_opts.s3_access_key = s3_opts.s3_access_key;
    extra_opts.s3_secret_key = s3_opts.s3_secret_key;
    extra_opts.local_cache_dir = s3_opts.local_cache_dir;
    extra_opts.local_tmp_dir = s3_opts.local_tmp_dir;

    // --- storage backend + artifact routing -----------------------------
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

    diskann::index_artifacts_t artifacts;
    artifacts.output_prefix = index_path_prefix;
    artifacts.base_path = data_path;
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
        if (a != diskann::Artifact::kCount)
        {
            artifacts.set_input(a, prefix);
            continue;
        }
        size_t partition = 0;
        if (diskann::partition_build_index_from_name(name, partition))
        {
            artifacts.set_input(diskann::Artifact::partition_build_index, partition, prefix);
            continue;
        }
        std::cerr << "Unknown artifact name in --input_prefix: '" << name << "'" << std::endl;
        return -1;
    }

    std::string params = std::string(std::to_string(R)) + " " + std::string(std::to_string(L)) + " " +
                         std::string(std::to_string(B)) + " " + std::string(std::to_string(M)) + " " +
                         std::string(std::to_string(num_threads)) + " " + std::string(std::to_string(disk_PQ)) + " " +
                         std::string(std::to_string(append_reorder_data)) + " " +
                         std::string(std::to_string(build_PQ)) + " " + std::string(std::to_string(QD));

    try
    {
        if (label_file != "" && label_type == "ushort")
        {
            if (data_type == std::string("int8"))
                return diskann::build_disk_index<int8_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("uint8"))
                return diskann::build_disk_index<uint8_t, uint16_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("float16"))
                return diskann::build_disk_index<diskann::float16_t, uint16_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("float"))
                return diskann::build_disk_index<float, uint16_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else
            {
                diskann::cerr << "Error. Unsupported data type" << std::endl;
                return -1;
            }
        }
        else
        {
            if (data_type == std::string("int8"))
                return diskann::build_disk_index<int8_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("uint8"))
                return diskann::build_disk_index<uint8_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("float16"))
                return diskann::build_disk_index<diskann::float16_t>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else if (data_type == std::string("float"))
                return diskann::build_disk_index<float>(artifacts, params.c_str(), metric, use_opq, use_filters, label_file, universal_label, filter_threshold, extra_opts, Lf);
            else
            {
                diskann::cerr << "Error. Unsupported data type" << std::endl;
                return -1;
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cout << std::string(e.what()) << std::endl;
        diskann::cerr << "Index build failed." << std::endl;
        return -1;
    }
}
