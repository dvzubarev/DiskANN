// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "mmaped_graph_store.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "utils.h"

namespace diskann
{

mmaped_graph_t::mmaped_graph_t(const std::string &filename, size_t expected_num_points)
{
    try
    {
        init(filename, expected_num_points);
    }
    catch (...)
    {
        if (buf_)
        {
            munmap(buf_, fileSize_);
            buf_ = nullptr;
            fileSize_ = 0;
        }
        throw;
    }
}

mmaped_graph_t::~mmaped_graph_t()
{
    if (buf_)
    {
        munmap(buf_, fileSize_);
    }
}

mmaped_graph_t::mmaped_graph_t(mmaped_graph_t &&o) noexcept
{
    *this = std::move(o);
}

mmaped_graph_t &mmaped_graph_t::operator=(mmaped_graph_t &&o) noexcept
{
    if (this != &o)
    {
        if (buf_)
            munmap(buf_, fileSize_);
        buf_ = o.buf_;
        fileSize_ = o.fileSize_;
        node_offsets_ = std::move(o.node_offsets_);
        max_observed_degree_ = o.max_observed_degree_;
        start_ = o.start_;
        file_frozen_pts_ = o.file_frozen_pts_;
        max_range_of_graph_ = o.max_range_of_graph_;
        nodes_read_ = o.nodes_read_;
        fixed_degree_ = o.fixed_degree_;
        o.buf_ = nullptr;
        o.fileSize_ = 0;
    }
    return *this;
}

void mmaped_graph_t::init(const std::string &filename, size_t expected_num_points)
{
    auto rp = diskann::resolve_storage(filename);
    auto local_path = rp.backend.ensure_local(rp.path);

    int fd = ::open(local_path.c_str(), O_RDONLY);
    if (fd < 0)
    {
        std::cerr << "mmaped_graph_t: failed to open: " << filename << std::endl;
        throw std::runtime_error("mmaped_graph_t: open failed");
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0)
    {
        std::cerr << "mmaped_graph_t: fstat failed: " << filename << std::endl;
        ::close(fd);
        throw std::runtime_error("mmaped_graph_t: fstat failed");
    }
    if (sb.st_size < 0 || static_cast<uint64_t>(sb.st_size) < kHeaderSize)
    {
        ::close(fd);
        throw std::runtime_error("mmaped_graph_t: graph file is smaller than its header");
    }
    fileSize_ = static_cast<size_t>(sb.st_size);
    buf_ = (char *)mmap(NULL, fileSize_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (buf_ == MAP_FAILED)
    {
        buf_ = nullptr;
        std::cerr << "mmaped_graph_t: mmap failed: " << filename << std::endl;
        throw std::runtime_error("mmaped_graph_t: mmap failed");
    }

    const char *p = buf_;
    // First header field (expected_file_size) is always 0 in new files and
    // must not be relied upon; skip it. The actual mmap size (fileSize_) is
    // used to bound the body instead.
    p += sizeof(size_t);
    max_observed_degree_ = *(const uint32_t *)p;
    p += sizeof(uint32_t);
    start_ = *(const uint32_t *)p;
    p += sizeof(uint32_t);
    file_frozen_pts_ = *(const size_t *)p;
    p += sizeof(size_t);

    diskann::cout << "From graph header, _max_observed_degree: " << max_observed_degree_ << ", _start: " << start_
                  << ", file_frozen_pts: " << file_frozen_pts_ << std::endl;
    diskann::cout << "Mmaping vamana graph " << filename << "..." << std::flush;

    const size_t body_size = fileSize_ - kHeaderSize;

    // Fixed-degree fast path: if the body size matches N nodes of exactly
    // (D+1) uint32_t each (k field + D neighbour ids), then every node must
    // have exactly D neighbours (sum(k_i) == N*D with k_i <= D  =>  all k_i == D).
    // No per-node index is needed in that case; offsets are computed arithmetically.
    if (expected_num_points > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("mmaped_graph_t: node ids do not fit in uint32_t");
    if (max_observed_degree_ == std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("mmaped_graph_t: invalid maximum degree");
    const size_t fixed_stride = sizeof(uint32_t) * (static_cast<size_t>(max_observed_degree_) + 1);
    const bool fixed_size_fits = expected_num_points <= std::numeric_limits<size_t>::max() / fixed_stride;
    if (max_observed_degree_ > 0 && expected_num_points > 0 && fixed_size_fits &&
        body_size == expected_num_points * fixed_stride)
    {
        fixed_degree_ = max_observed_degree_;
        nodes_read_ = (uint32_t)expected_num_points;
        max_range_of_graph_ = fixed_degree_;
        diskann::cout << "done. Index has " << nodes_read_ << " nodes (fixed degree " << fixed_degree_
                      << "), _start is set to " << start_ << std::endl;
        return;
    }

    // Variable-length records: walk once to build a per-node pointer index.
    fixed_degree_ = 0;
    node_offsets_.reserve(expected_num_points);
    size_t bytes_read = kHeaderSize;
    while (bytes_read < fileSize_)
    {
        if (fileSize_ - bytes_read < sizeof(uint32_t))
            throw std::runtime_error("mmaped_graph_t: truncated node degree");
        const uint32_t *kp = (const uint32_t *)(buf_ + bytes_read);
        uint32_t k = *kp;
        const size_t record_words = static_cast<size_t>(k) + 1;
        if (record_words > (fileSize_ - bytes_read) / sizeof(uint32_t))
            throw std::runtime_error("mmaped_graph_t: truncated neighbor list");
        if (node_offsets_.size() == std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("mmaped_graph_t: node ids do not fit in uint32_t");
        node_offsets_.push_back(kp);
        bytes_read += sizeof(uint32_t) * record_words;
        if (k > max_range_of_graph_)
            max_range_of_graph_ = k;
    }
    nodes_read_ = (uint32_t)node_offsets_.size();

    diskann::cout << "done. Index has " << nodes_read_ << " nodes (variable degree), _start is set to " << start_
                  << std::endl;
}

std::span<const location_t> mmaped_graph_t::get_neighbours(location_t i) const
{
    if (i >= nodes_read_)
        throw std::out_of_range("mmaped_graph_t::get_neighbours: node id out of range");
    if (fixed_degree_ != 0)
    {
        const uint32_t *neighbors =
            (const uint32_t *)(buf_ + kHeaderSize + (i * (fixed_degree_ + 1) + 1) * sizeof(uint32_t));
        return std::span<const location_t>(neighbors, fixed_degree_);
    }
    const uint32_t *kp = node_offsets_[i];
    uint32_t k = *kp;
    return std::span<const location_t>(kp + 1, k);
}

void mmaped_graph_t::advise_random_access() const
{
    if (buf_ != nullptr && fileSize_ != 0 && ::madvise(buf_, fileSize_, MADV_RANDOM) != 0)
        throw std::system_error(errno, std::generic_category(), "madvise(MADV_RANDOM) graph");
}

} // namespace diskann
