#include "faiss_mcq.h"

#include <faiss/IndexAdditiveQuantizer.h>
#include <faiss/IndexPQ.h>
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/index_factory.h>


#include "timer.h"
#include "pq_common.h"
#include "utils.h"
#include "partition.h"

#define BLOCK_SIZE 50000

namespace diskann{

// --------------------------------------------------------------------------
// BackendIOWriter: faiss IOWriter that writes through a StorageBackend.
// This avoids creating temp files or temp buffers when writing faiss
// indexes to S3 or other backends.
// --------------------------------------------------------------------------
class BackendIOWriter : public faiss::IOWriter {
    std::unique_ptr<std::ostream> stream_;

public:
    explicit BackendIOWriter(const std::string& outpath)
        : stream_(diskann::global_storage_backend().open_write(outpath)) {
        this->name = "BackendIOWriter";
    }

    size_t operator()(const void* ptr, size_t size, size_t nitems) override {
        if (size == 0 || nitems == 0) return 0;
        auto& s = *stream_;
        s.write(static_cast<const char*>(ptr), size * nitems);
        if (s.fail()) return 0;
        return nitems;
    }
};

class BackendIOReader : public faiss::IOReader {
    std::unique_ptr<std::istream> stream_;

public:
    explicit BackendIOReader(const std::string& inpath)
        : stream_(diskann::global_storage_backend().open_read(inpath)) {
        this->name = "BackendIOReader";
    }
    // Returns number of items read or 0 in case of EOF.
    size_t operator()(void* ptr, size_t size, size_t nitems) override {
        if(stream_->fail()) return 0;
        stream_->read(static_cast<char*>(ptr), size * nitems);
        return stream_->gcount()/size;
    }
};



void center_vecs(size_t num_train, uint32_t dim, float* train_data, std::vector<float>& centroid){


    // If we use L2 distance, there is an option to
    // translate all vectors to make them centered and
    // then compute PQ. This needs to be set to false
    // when using PQ for MIPS as such translations dont
    // preserve inner products.
    for (uint64_t d = 0; d < dim; d++)
    {
        for (uint64_t p = 0; p < num_train; p++)
        {
            centroid[d] += train_data[p * dim + d];
        }
        centroid[d] /= num_train;
    }

    for (uint64_t d = 0; d < dim; d++)
    {
        for (uint64_t p = 0; p < num_train; p++)
        {
            train_data[p * dim + d] -= centroid[d];
        }
    }
}




void set_index_opts(faiss::IndexFlatCodes* index){
    index->verbose = true;
    if (faiss::IndexPQ* pq_index = dynamic_cast<faiss::IndexPQ*>(index)){
        pq_index->pq.verbose = true;
        //diskann samples points for training (see MAX_PQ_TRAINING_SET_SIZE == 256k).
        //Set setting so all this points are used and not sampled again inside faiss.

        auto faiss_sampled = pq_index->pq.ksub * pq_index->pq.cp.max_points_per_centroid;
        if (faiss_sampled < MAX_PQ_TRAINING_SET_SIZE){
            pq_index->pq.cp.max_points_per_centroid = MAX_PQ_TRAINING_SET_SIZE / pq_index->pq.ksub + 1;
        }
    }else if (auto* aq_index = dynamic_cast<faiss::IndexAdditiveQuantizer*>(index)){
        aq_index->aq->verbose = true;
    }

}

int train_mcq(float* train_data,
              size_t num_train, uint32_t dim,
              const std::string& faiss_factory_str,
              std::string mcq_path,
              bool make_zero_mean)
{
    std::vector<float> centroid(dim);
    std::fill(std::begin(centroid), std::end(centroid), 0);

    if (make_zero_mean) {
        center_vecs(num_train, dim, train_data, centroid);
    }

    auto index = faiss::index_factory(dim, faiss_factory_str.c_str(), faiss::MetricType::METRIC_L2);
    std::unique_ptr<faiss::IndexFlatCodes> storage;
    if (faiss::IndexFlatCodes* flat_codes_index = dynamic_cast<faiss::IndexFlatCodes*>(index)) {
        storage.reset(flat_codes_index);
    } else {
        delete index;
        throw diskann::ANNException("Faiss index should be subclass of IndexFlatCodes", -1);
    }
    set_index_opts(storage.get());

    Timer timer;
    storage->train(num_train, train_data);
    diskann::cout << timer.elapsed_seconds_for_step("training_faiss_index") << std::endl;

    size_t compressed_vec_bytes = storage->code_size;

    {
        BackendIOWriter io_writer(mcq_path); 
        faiss::write_index(storage.get(), &io_writer);
    }
    
    // save meta file with all required information. The layout is consumed by
    // the readers in encode_vecs_with_mcq() and PQFlashIndex::load_*() via
    //   get_bin_metadata(meta_path, compressed_vec_size, dim)   // first 8 bytes
    //   load_bin<float>(meta_path, centroid, npts, dim, /*offset=*/8) // expects a
    //                                                            // bin section at 8
    // so the centroid must be written as a proper bin section (header
    // npts=1, dim=dim followed by `dim` floats), NOT as raw floats.
    auto mcq_meta_path = mcq_path + ".meta";
    auto writer = open_writer(mcq_meta_path);
    writer->write((char *)&compressed_vec_bytes, sizeof(uint32_t));
    writer->write((char *)&dim, sizeof(uint32_t));
    uint32_t centroid_npts = 1;
    writer->write((char *)&centroid_npts, sizeof(uint32_t));
    writer->write((char *)&dim, sizeof(uint32_t));
    writer->write((char *)centroid.data(), dim * sizeof(float));
    diskann::cout << "Saved mcq data to " << mcq_path << std::endl;

    return 0;
}

template<class T>
int encode_vecs_with_mcq(const fbin_file_t& data_file,
                         const std::string &mcq_path,
                         const std::string &mcq_compressed_vectors_path,
                         const std::string& faiss_factory_str)
{

    auto preader = open_cached_ifstream(data_file);

    std::string mcq_meta_path = mcq_path + ".meta";

    if (!file_exists(mcq_path) or !file_exists(mcq_meta_path)){
        diskann::cerr << "ERROR: faiss MCQ file not found" << std::endl;
        throw diskann::ANNException("faiss MCQ file not found", -1);
    }
    size_t temp, mcq_dim, compressed_vec_size;

    get_bin_metadata(mcq_meta_path, compressed_vec_size, mcq_dim);

    if (mcq_dim != data_file.dim) {
        diskann::cerr << "Error reading mcq meta file " << mcq_path
        << ", file_dim = " << mcq_dim << " but expecting " << data_file.dim
        << " dimensions.";
        throw diskann::ANNException("Error reading mcq meta file.", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    std::unique_ptr<float[]> centroid;
    float* cd;
    diskann::load_bin<float>(mcq_meta_path, cd, temp, mcq_dim, 8);
    centroid.reset(cd);

    if ((mcq_dim != data_file.dim) || (temp != 1)){
        diskann::cerr << "Error reading mcq meta file " << mcq_path << ". file_dim  = " << mcq_dim
        << ", file_cols = " << temp << " but expecting " << data_file.dim << " entries in 1 dimension.";
        throw diskann::ANNException("Error reading mcq meta file.", -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    std::unique_ptr<faiss::Index> index;
    BackendIOReader reader(mcq_path);
    index.reset(faiss::read_index(&reader));
    index->verbose = true;

    diskann::cout << "Loaded mcq meta information" << std::endl;

    size_t block_size = data_file.num_points <= BLOCK_SIZE ? data_file.num_points : BLOCK_SIZE;
    if (faiss_factory_str == "qinco"){
        block_size = 10000;
    }

    std::unique_ptr<T[]> block_data_T = std::make_unique<T[]>(block_size * data_file.dim);
    std::unique_ptr<float[]> block_data_float = std::make_unique<float[]>(block_size * data_file.dim);


    size_t num_blocks = DIV_ROUND_UP(data_file.num_points, block_size);

    Timer timer;
    for (size_t block = 0; block < num_blocks; block++){
        size_t start_id = block * block_size;
        size_t end_id = (std::min)((block + 1) * block_size, data_file.num_points);
        size_t cur_blk_size = end_id - start_id;

        preader->read((char *)(block_data_T.get()), sizeof(T) * (cur_blk_size * data_file.dim));
        diskann::convert_types<T, float>(block_data_T.get(), block_data_float.get(), cur_blk_size, data_file.dim);

        diskann::cout << "Processing points  [" << start_id << ", " << end_id << ").." << std::flush;

        for (size_t p = 0; p < cur_blk_size; p++) {
            for (uint64_t d = 0; d < data_file.dim; d++) {
                block_data_float[p * data_file.dim + d] -= centroid[d];
            }
        }
        index->add(cur_blk_size, block_data_float.get());

        diskann::cout << ".done." << std::endl;
    }
    diskann::cout << timer.elapsed_seconds_for_step("encoding_vectors") << std::endl;
    BackendIOWriter io_writer(mcq_compressed_vectors_path); 
    faiss::write_index(index.get(), &io_writer);
    return 0;

}



template <typename T>
void faiss_generate_mcq_data(const disk_builder_extra_opts_t& opts,
                             const fbin_file_t& data_file,
                             const std::string &mcq_path,
                             const std::string &mcq_compressed_vectors_path,
                             const diskann::Metric compareMetric,
                             const std::string& faiss_factory_str,
                             DiskannBuildWorkMode work_mode)
{

    size_t train_size, train_dim;
    float *train_data;

    if (work_mode & WM_TRAIN_CODEC and !file_exists(mcq_path)) {
        const fbin_file_t* pd(&data_file);

        std::unique_ptr<fbin_file_t> data_file_guard;
        if (not opts.faiss_index_train_file.empty()) {
            diskann::cout<<"Use "<<opts.faiss_index_train_file<<" for training "<<opts.faiss_index<<std::endl;
            data_file_guard.reset(new fbin_file_t { create_data_file(opts.faiss_index_train_file, opts) });
            pd = data_file_guard.get();
        }

        size_t requested_train_size = opts.faiss_index_trainset_size;
        if (requested_train_size == 0)
            requested_train_size = pd->num_points;
        double p_val = (double)requested_train_size / (double)pd->num_points_total_;
        // instantiates train_data with random sample updates train_size
        gen_random_slice<T>(pd->path.c_str(), p_val, train_data, train_size, train_dim);
        std::unique_ptr<float[]> train_data_guard;
        train_data_guard.reset(train_data);

        diskann::cout << "Training Faisss quantizer with " << train_size << " samples loaded." << std::endl;

        bool make_zero_mean = false;
        std::string factory_str = faiss_factory_str;
        if (faiss_factory_str.size() > 1 && faiss_factory_str[0]== 'z' && faiss_factory_str[1] == 'm'){
            make_zero_mean = true;
            factory_str = faiss_factory_str.substr(2);
        }
        if (compareMetric == diskann::Metric::INNER_PRODUCT)
            make_zero_mean = false;


        //TODO pass metric to faiss?
        train_mcq(train_data, train_size, (uint32_t)train_dim,
                  factory_str, mcq_path, make_zero_mean);
    }
    else
    {
        diskann::cout << "Skip Training with predefined pivots in: " << mcq_path << std::endl;
    }
    if (work_mode & WM_ENCODE_BASE) {
        encode_vecs_with_mcq<T>(data_file, mcq_path, mcq_compressed_vectors_path, faiss_factory_str);
    }



}


template void faiss_generate_mcq_data<float>(const disk_builder_extra_opts_t& opts,
                                             const fbin_file_t& data_file,
                                             const std::string &mcq_pivots_path,
                                             const std::string &mcq_compressed_vectors_path,
                                             const diskann::Metric compareMetric,
                                             const std::string& faiss_factory_str,
                                             DiskannBuildWorkMode work_mode);

template void faiss_generate_mcq_data<uint8_t>(const disk_builder_extra_opts_t& opts,
                                               const fbin_file_t& data_file,
                                               const std::string &mcq_pivots_path,
                                               const std::string &mcq_compressed_vectors_path,
                                               const diskann::Metric compareMetric,
                                               const std::string& faiss_factory_str,
                                               DiskannBuildWorkMode work_mode);
template void faiss_generate_mcq_data<int8_t>(const disk_builder_extra_opts_t& opts,
                                              const fbin_file_t& data_file,
                                              const std::string &mcq_pivots_path,
                                              const std::string &mcq_compressed_vectors_path,
                                              const diskann::Metric compareMetric,
                                              const std::string& faiss_factory_str,
                                              DiskannBuildWorkMode work_mode);

template void faiss_generate_mcq_data<diskann::float16_t>(const disk_builder_extra_opts_t& opts,
                                              const fbin_file_t& data_file,
                                              const std::string &mcq_pivots_path,
                                              const std::string &mcq_compressed_vectors_path,
                                              const diskann::Metric compareMetric,
                                              const std::string& faiss_factory_str,
                                              DiskannBuildWorkMode work_mode);

}
