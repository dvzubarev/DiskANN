#include "mem_utils.h"
#include "storage_backend.h"

#include <cerrno>
#include <cstring>
#include <iostream>
#include <random>
#include <memory>

#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace diskann{


float cached_pages_percentage(const std::string& path){
    int fd = open(path.c_str(), O_RDONLY);
    if (fd <= 0)
    {
        std::cerr << "Failed to open: "<< path << std::endl;
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0)
    {
        std::cerr << "Failed to fstat: "<<path << std::endl;
        close(fd);
        return -1;
    }
    size_t fileSize = sb.st_size;
    void* buf = mmap(NULL, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);

    close(fd);

    auto page_size = sysconf(_SC_PAGESIZE);

    auto page_num = (fileSize+page_size-1)  / page_size;

    std::unique_ptr<unsigned char[]> page_resid(new unsigned char[page_num]);
    auto ret = mincore(buf, fileSize, page_resid.get());
    munmap(buf, fileSize);

    if (ret != 0) {
        std::cerr<<"Failed to mincore, errno="<<std::to_string(errno)<<std::endl;
        return -1;
    }

    int inmem = 0;
    for (int i=0; i < page_num; ++i) {
        if (page_resid[i] & 1) {
            ++inmem;
        }
    }
    std::cerr <<"PAGE SIZE "<< page_size<<", page_num="<<page_num<<", inmem="<<inmem<<", ratio="<<inmem/(float)page_num<<std::endl;
    return (float)inmem/(float)page_num;

}

void drop_page_cache(const std::string& path){
    // File readers operate on the backend-resolved local path. Use that same
    // path here instead of passing a possibly logical/relative path to open(2).
    const std::string local_path = ensure_local_path(path);
    int fd = open(local_path.c_str(), O_RDONLY);
    if (fd == -1) {
        const int error = errno;
        std::cerr << "Failed to open " << local_path << ": " << std::strerror(error)
                  << " (errno=" << error << ")" << std::endl;
        return;
    }

    // Dirty pages are not guaranteed to be discarded by POSIX_FADV_DONTNEED.
    if (fdatasync(fd) == -1) {
        const int error = errno;
        std::cerr << "Failed to fdatasync " << local_path << ": " << std::strerror(error)
                  << " (errno=" << error << ")" << std::endl;
        close(fd);
        return;
    }

    // A zero length applies the advice from offset zero through end-of-file.
    const int ret = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (ret != 0) {
        std::cerr << "Failed to posix_fadvise " << local_path << ": " << std::strerror(ret)
                  << " (code=" << ret << ")" << std::endl;
    }

    close(fd);
}
void load_pages(const std::string& path, double sampling_rate){
    int fd = open(path.c_str(), O_RDONLY);
    if (fd <= 0)
    {
        std::cerr << "Failed to open: "<< path << std::endl;
        return;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0)
    {
        std::cerr << "Failed to fstat: "<<path << std::endl;
        close(fd);
        return;
    }
    size_t fileSize = sb.st_size;
    char* buf = (char*)mmap(NULL, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    //turn off read-ahead
    auto ret = posix_madvise(buf, fileSize, POSIX_MADV_RANDOM);
    if (ret) {
        std::cerr<<"Failed to posix_madvise, code="<<ret<<std::endl;
        munmap(buf, fileSize);
        return;
    }

    std::mt19937 generator(42u);
    std::uniform_real_distribution<float> distribution(0, 1);


    auto page_size = sysconf(_SC_PAGESIZE);
    auto page_num = (fileSize+page_size-1)  / page_size;


    for (int i=0; i < page_num; ++i) {
        float sample = distribution(generator);
        if (sample < sampling_rate) {
            volatile auto c = *(buf + i * page_size);
        }
    }
    munmap(buf, fileSize);
}

}
