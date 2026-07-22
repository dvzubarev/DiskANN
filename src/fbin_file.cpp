#include "fbin_file.h"

#include <sys/mman.h>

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

fbin_file_t::fbin_file_t(const fbin_file_t& f){
    this->operator=(f);
}

fbin_file_t::fbin_file_t(fbin_file_t&& f){
    this->operator=(std::move(f));
}

fbin_file_t::~fbin_file_t()
{
    if (own_file_) {
        std::remove(path.c_str());
    }
}

fbin_file_t& fbin_file_t::operator=(const fbin_file_t& f){
    if (f.own_file_) {
        throw std::runtime_error("fbin_file_t: Copy is unsupported when own_file == true");
    }
    assign(f);
    return *this;
}
fbin_file_t& fbin_file_t::operator=(fbin_file_t&& f){
    own_file_ = f.own_file_;
    f.own_file_ = false;
    assign(f);
    return *this;
}

void fbin_file_t::assign(const fbin_file_t& f){
    path = f.path;
    points_limit_ = f.points_limit_;
    num_points_total_ = f.num_points_total_;
    dim = f.dim;
    num_points = f.num_points;
}



mmaped_fbin_file_t::mmaped_fbin_file_t(const std::string& path, const size_t points_limit,
                                       const size_t hard_limit, bool own_file)
:fbin_file_t(path, points_limit, hard_limit, own_file)
{
    init_buf();
}

mmaped_fbin_file_t::mmaped_fbin_file_t(fbin_file_t&& f):fbin_file_t(std::move(f)){
        init_buf();
}
mmaped_fbin_file_t::mmaped_fbin_file_t(const fbin_file_t& f):fbin_file_t(f){
        init_buf();
}

mmaped_fbin_file_t::~mmaped_fbin_file_t(){
    if (buf_) {
        munmap(buf_, fileSize_);
    }
}

mmaped_fbin_file_t::mmaped_fbin_file_t(mmaped_fbin_file_t&& f):fbin_file_t(std::move(f)){
    this->operator=(std::move(f));
}

mmaped_fbin_file_t& mmaped_fbin_file_t::operator=(mmaped_fbin_file_t&& f){
    std::swap(this->buf_, f.buf_);
    std::swap(this->fileSize_, f.fileSize_);
    return *this;
}


void mmaped_fbin_file_t::init_buf(){
    std::string local_path = path;
    if (global_backend().is_s3()) {
        local_path = global_backend().ensure_local(StoragePath(path));
    }

    int fd = open(local_path.c_str(), O_RDONLY);
    if (fd <= 0)
    {
        std::cerr << "Failed to open: "<< local_path << std::endl;
        return;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0)
    {
        std::cerr << "Failed to fstat: "<<local_path << std::endl;
        close(fd);
        return;
    }
    fileSize_ = sb.st_size;
    buf_ = (char *)mmap(NULL, fileSize_, PROT_READ, MAP_PRIVATE, fd, 0);

    close(fd);


}


std::unique_ptr<cached_ifstream> open_cached_ifstream(const fbin_file_t& data_file, size_t read_blk_size)
{
    std::string local_path = data_file.path;
    if (global_backend().is_s3()) {
        local_path = global_backend().ensure_local(StoragePath(data_file.path));
    }

    auto preader = std::make_unique<cached_ifstream>(local_path, read_blk_size);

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
    std::string load_path = data_file.path;
    if (global_backend().is_s3()) {
        load_path = global_backend().ensure_local(StoragePath(data_file.path));
    }
    diskann::load_bin<float>(load_path, vecs, num, dim, 0, data_file.num_points);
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
