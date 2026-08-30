#include "fbin_file.h"

#include <sys/mman.h>
#include <fstream>

namespace diskann{

// ---------------------------------------------------------------------------
// Helper: ensure a local copy of the first req_npts vectors of an fbin file.
// Uses the backend's generic prefix-caching infrastructure.
//
// The returned file path MAY have more data than requested (if a larger
// prefix was already cached), but contains at least the first req_npts
// vectors.  The file's 8-byte header still shows the original total npts;
// callers already know the correct count from the fbin_file_t struct,
// so header patching is unnecessary.
//
// This keeps all fbin-format knowledge inside fbin_file.cpp instead of
// leaking it into the storage backend.
// ---------------------------------------------------------------------------
std::string ensure_local_fbin(const std::string &path, size_t req_npts)
{
    auto rp = diskann::resolve_storage(path);
    auto &backend = rp.backend;
    auto &sp = rp.path;
    if (rp.path.is_local()){
        return rp.path.local_path();
    }

    // Read the remote header (npts + dim).
    auto header_stream = backend.open_read_with_range(sp, 0, 7);
    uint32_t npts32 = 0, dim32 = 0;
    header_stream->read(reinterpret_cast<char*>(&npts32), 4);
    header_stream->read(reinterpret_cast<char*>(&dim32), 4);

    if (!*header_stream)
        throw ANNException("ensure_local_fbin: failed to read header from " + path +
                           " (S3 error or object not found)", -1);
    if (npts32 == 0 || dim32 == 0)
        throw ANNException("ensure_local_fbin: invalid header (npts=0 or dim=0) in " + path, -1);

    // Get the total remote size to infer bytes per element.
    auto obj_info = backend.head_object(sp);
    size_t total_size = obj_info.size;

    if (total_size <= 8)
        throw ANNException("ensure_local_fbin: remote file too small for a valid bin", -1);

    size_t data_bytes_total = total_size - 8;
    size_t elem_size = data_bytes_total / npts32 / dim32;
    size_t npts = npts32, dim = dim32;
    if (elem_size == 0 || (data_bytes_total % (npts * dim) != 0))
        throw ANNException("ensure_local_fbin: cannot infer element size", -1);

    // Clamp requested npts to the actual number of points.
    if (req_npts == 0)
        req_npts = npts32;
    else
        req_npts = std::min(req_npts, static_cast<size_t>(npts32));
    size_t num_bytes = 8 + req_npts * dim * elem_size;

    // Cache through the format-agnostic backend API.
    // The returned path may have >= num_bytes (reused from a larger cache).
    return backend.ensure_local_prefix(sp, num_bytes);
}


fbin_file_t::fbin_file_t(const std::string& path, const size_t points_limit, bool own_file)
:path(path), own_file_(own_file)
{
    get_bin_metadata(path, num_points_total_, dim);

    num_points = num_points_total_;
    if (points_limit and num_points_total_ > points_limit){
        diskann::cout << "Fbin file has "<<num_points_total_<<" points; limit="<<points_limit << std::endl;
        num_points = points_limit;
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
        delete_file(path);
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
    num_points_total_ = f.num_points_total_;
    dim = f.dim;
    num_points = f.num_points;
}



mmaped_fbin_file_t::mmaped_fbin_file_t(const std::string& path, const size_t points_limit,
                                       bool own_file)
:fbin_file_t(path, points_limit, own_file)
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

void mmaped_fbin_file_t::advise_random_access() const
{
    const int ret = posix_madvise(buf_, fileSize_, POSIX_MADV_RANDOM);
    if (ret != 0)
        diskann::cerr << "posix_madvise(POSIX_MADV_RANDOM) failed with code " << ret << std::endl;
}

void mmaped_fbin_file_t::init_buf(){
    auto local_path = ensure_local_fbin(path, num_points);

    int fd = open(local_path.c_str(), O_RDONLY);
    if (fd < 0)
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
    if (fileSize_ < 8)
    {
        std::cerr << "File is too small to be an fbin file: " << local_path << std::endl;
        fileSize_ = 0;
        close(fd);
        return;
    }
    buf_ = static_cast<char *>(mmap(nullptr, fileSize_, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (buf_ == MAP_FAILED)
    {
        std::cerr << "Failed to mmap: " << local_path << std::endl;
        buf_ = nullptr;
        fileSize_ = 0;
    }


}


std::unique_ptr<cached_ifstream> open_cached_ifstream(const fbin_file_t& data_file, size_t read_blk_size)
{
    std::string local_path = data_file.path;
    if (data_file.num_points < data_file.num_points_total_) {
        local_path = ensure_local_fbin(data_file.path, data_file.num_points);
    } else {
        auto rp = diskann::resolve_storage(data_file.path);
        local_path = rp.backend.ensure_local(rp.path);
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

    return fbin_file_t{new_file_path, 0, true};
}

}
