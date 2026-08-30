#pragma once

#include <string>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "utils.h"
#include "pq_common.h"
#include "diskann_extra_opts.h"
#include "cached_io.h"

namespace diskann{

struct fbin_file_t{
    fbin_file_t(const std::string& path, const size_t points_limit = 0, bool own_file=false);
    fbin_file_t(const fbin_file_t& f);
    fbin_file_t(fbin_file_t&& f);
    ~fbin_file_t();

    fbin_file_t& operator=(const fbin_file_t& f);
    fbin_file_t& operator=(fbin_file_t&& f);


    std::string path;
    size_t num_points;
    size_t dim;

    size_t num_points_total_;
    bool own_file_ = false;

private:
    void assign(const fbin_file_t& f);
};

struct mmaped_fbin_file_t: fbin_file_t{
    mmaped_fbin_file_t(const std::string& path, const size_t points_limit = 0, bool own_file=false);
    mmaped_fbin_file_t(const fbin_file_t& f);
    mmaped_fbin_file_t(fbin_file_t&& f);
    ~mmaped_fbin_file_t();

    mmaped_fbin_file_t(const mmaped_fbin_file_t& f)=delete;
    mmaped_fbin_file_t(mmaped_fbin_file_t&& f);
    mmaped_fbin_file_t& operator=(const mmaped_fbin_file_t& f)=delete;
    mmaped_fbin_file_t& operator=(mmaped_fbin_file_t&& f);


    // Disable kernel read-ahead for sparse/random access patterns. This is an
    // advisory hint; failure is logged and does not invalidate the mapping.
    void advise_random_access() const;

    template <typename T>
    T* buf_as() const {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                      std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> ||
                      std::is_same_v<T, diskann::float16_t>,
                      "Unsupported data type for buf_as<T>()");
        if (buf_ == nullptr)
            throw std::runtime_error("mmaped_fbin_file_t: file is not mapped: " + path);
        if (fileSize_ < 8 || dim == 0 ||
            num_points > (fileSize_ - 8) / dim / sizeof(T))
            throw std::runtime_error("mmaped_fbin_file_t: file is truncated for the requested data type: " + path);
        return reinterpret_cast<T*>(buf_ + 8);
    }
private:
    void init_buf();
    char * buf_ = nullptr;
    size_t fileSize_ = 0;


};


inline fbin_file_t create_data_file(const std::string& path, const disk_builder_extra_opts_t& opts){

    size_t points_limit = opts.base_points_limit;

    return fbin_file_t {path, points_limit};
}


// Ensure a local copy of at least the first req_npts vectors of an fbin file
// is available in the local cache.  Uses the backend's generic prefix-caching
// API.  The returned file path MAY contain more data than requested (if a
// larger prefix was already cached), but contains at least req_npts vectors.
// Returns the local file path.
std::string ensure_local_fbin(const std::string &path, size_t req_npts);

std::unique_ptr<cached_ifstream> open_cached_ifstream(const fbin_file_t& data_file,
                                                      size_t read_blk_size = 64 * 1024 * 1024);

std::unique_ptr<float[]> load_vecs_from_data_file(const fbin_file_t& data_file);

//if data_file.num_points < data_file.num_points_total_ then create new file and copy first num_points to it.
//Return path and object new file.
//Created file is temporarily and will be removed at the destruction time of newly created object.
//Otherwise return data_file.
fbin_file_t maybe_create_temp_compact_file(const fbin_file_t& data_file, const std::string& new_file_path);

}
