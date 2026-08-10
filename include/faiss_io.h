#ifndef FAISS_IO_H_
#define FAISS_IO_H_

#include <memory>

#include <faiss/impl/io.h>

#include "storage_backend.h"

namespace diskann
{
    
// --------------------------------------------------------------------------
// BackendIOWriter: faiss IOWriter that writes through a StorageBackend.
// This avoids creating temp files or temp buffers when writing faiss
// indexes to S3 or other backends.
// --------------------------------------------------------------------------
class FaissBackendIOWriter : public faiss::IOWriter {
    StorageBackend *backend_;
    StoragePath path_;
    std::unique_ptr<std::ostream> stream_;

    explicit FaissBackendIOWriter(ResolvedPath rp)
        : backend_(&rp.backend), path_(std::move(rp.path)), stream_(backend_->open_write(path_))
    {
        this->name = "BackendIOWriter";
    }

public:
    explicit FaissBackendIOWriter(const std::string& outpath)
        : FaissBackendIOWriter(diskann::resolve_storage(outpath)) {}

    void close()
    {
        backend_->finalize_write(*stream_);
        stream_.reset();
    }

    size_t operator()(const void* ptr, size_t size, size_t nitems) override {
        if (size == 0 || nitems == 0) return 0;
        auto& s = *stream_;
        s.write(static_cast<const char*>(ptr), size * nitems);
        if (s.fail()) return 0;
        return nitems;
    }
};

class FaissBackendIOReader : public faiss::IOReader {
    std::unique_ptr<std::istream> stream_;

public:
    explicit FaissBackendIOReader(const std::string& inpath)
        : stream_([&] {
              auto rp = diskann::resolve_storage(inpath);
              return rp.backend.open_read(rp.path);
          }()) {
        this->name = "BackendIOReader";
    }
    // Returns number of items read or 0 in case of EOF.
    size_t operator()(void* ptr, size_t size, size_t nitems) override {
        if(stream_->fail()) return 0;
        stream_->read(static_cast<char*>(ptr), size * nitems);
        return stream_->gcount()/size;
    }
};

}//diskann

#endif // FAISS_IO_H_
