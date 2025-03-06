#include "fbin_file.h"

namespace diskann{

fbin_file_t::fbin_file_t(const std::string& path, const size_t points_limit, const size_t hard_limit, bool own_file)
:path(path), points_limit_(points_limit), own_file_(own_file)
{
    if(points_limit and hard_limit)
        points_limit_ = std::min(points_limit, hard_limit);
    else if (hard_limit)
        points_limit_ = hard_limit;


    get_bin_metadata(path, num_points_total_, dim);

    num_points = num_points_total_;
    if (points_limit_ and num_points_total_ > points_limit_){
        diskann::cout << "Fbin file has "<<num_points_total_<<" points; encode first "<<points_limit_ << " of them." << std::endl;
        num_points = points_limit_;

    }

}
fbin_file_t::~fbin_file_t()
{
    if (own_file_) {
        std::remove(path.c_str());
    }
}


std::unique_ptr<cached_ifstream> open_cached_ifstream(const fbin_file_t& data_file, size_t read_blk_size)
{

    auto preader = std::make_unique<cached_ifstream>(data_file.path, read_blk_size);

    uint32_t npts32;
    uint32_t basedim32;
    //read meta and put reader at the beginning of data.
    preader->read((char *)&npts32, sizeof(uint32_t));
    preader->read((char *)&basedim32, sizeof(uint32_t));
    return preader;
}

std::unique_ptr<float[]> load_vecs_from_data_file(const fbin_file_t& data_file)
{
    size_t num, dim;
    float* vecs;
    std::unique_ptr<float[]> vecs_guard;
    diskann::load_bin<float>(data_file.path, vecs, num, dim, 0, data_file.num_points);
    vecs_guard.reset(vecs);
    assert (dim == data_file.dim);

    return vecs_guard;
}

fbin_file_t maybe_create_temp_compact_file(const fbin_file_t& data_file, const std::string& new_file_path)
{
    if (data_file.num_points == data_file.num_points_total_){
        return data_file;
    }

    constexpr size_t read_blk_size = 64 * 1024 * 1024;
    auto preader = open_cached_ifstream(data_file, read_blk_size);

    diskann::cout<<"Create temp file: "<< new_file_path<<" with "<< data_file.num_points <<" from "<<data_file.num_points_total_<<std::endl;
    cached_ofstream base_writer(new_file_path, read_blk_size);

    base_writer.write((char*)&data_file.num_points, sizeof(uint32_t));
    base_writer.write((char*)&data_file.dim, sizeof(uint32_t));

    size_t fsize = data_file.num_points * data_file.dim * sizeof(float);

    size_t num_blocks = DIV_ROUND_UP(fsize, read_blk_size);
    std::unique_ptr<char[]> pdump(new char[read_blk_size]);

    for (uint64_t i = 0; i < num_blocks; i++)
    {
        size_t cur_block_size =
            read_blk_size > fsize - (i * read_blk_size) ? fsize - (i * read_blk_size) : read_blk_size;
        preader->read(pdump.get(), cur_block_size);
        base_writer.write(pdump.get(), cur_block_size);
    }
    base_writer.close();

    return fbin_file_t{new_file_path, 0, 0, true};
}

}
