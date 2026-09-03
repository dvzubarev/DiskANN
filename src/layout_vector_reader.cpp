// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef _WINDOWS

#include "layout_vector_reader.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unistd.h>
#include <vector>

#include <liburing.h>

namespace diskann
{
namespace
{
struct layout_page_scatter_t
{
    uint16_t page_offset;
    uint16_t length;
    uint32_t destination;
};

struct free_deleter_t
{
    void operator()(void *pointer) const
    {
        std::free(pointer);
    }
};
} // namespace

struct layout_vector_reader_t::impl_t
{
    impl_t(const std::string &path, uint64_t file_size, uint32_t queue_depth)
        : path(path), file_size(file_size), queue_depth(queue_depth)
    {
        if (queue_depth == 0 || queue_depth > std::numeric_limits<uint16_t>::max())
            throw std::invalid_argument("layout vector queue depth must be in [1, 65535]");

        void *aligned_pages = nullptr;
        if (posix_memalign(&aligned_pages, read_alignment, static_cast<size_t>(queue_depth) * read_alignment) != 0)
            throw std::bad_alloc();
        pages.reset(aligned_pages);

        buffered_fd = ::open(path.c_str(), O_RDONLY | O_LARGEFILE);
        if (buffered_fd < 0)
            throw std::system_error(errno, std::generic_category(), "open " + path);
        (void)::posix_fadvise(buffered_fd, 0, 0, POSIX_FADV_RANDOM);

        // Some network filesystems do not implement O_DIRECT. Buffered
        // io_uring still provides explicit queue depth there, while avoiding
        // the synchronous page-fault behavior of sparse mmap access.
        direct_fd = ::open(path.c_str(), O_RDONLY | O_LARGEFILE | O_DIRECT);
        const int result = io_uring_queue_init(queue_depth, &ring, 0);
        if (result < 0)
        {
            ::close(buffered_fd);
            ::close(direct_fd);
            buffered_fd = direct_fd = -1;
            throw std::system_error(-result, std::generic_category(), "io_uring_queue_init");
        }
        ring_initialized = true;
    }

    ~impl_t()
    {
        if (ring_initialized)
            io_uring_queue_exit(&ring);
        if (buffered_fd >= 0)
            ::close(buffered_fd);
        if (direct_fd >= 0)
            ::close(direct_fd);
    }

    void read_final_page(uint64_t offset, char *page)
    {
        const size_t wanted = static_cast<size_t>(file_size - offset);
        size_t done = 0;
        while (done < wanted)
        {
            const ssize_t result = ::pread(buffered_fd, page + done, wanted - done, offset + done);
            if (result < 0 && errno == EINTR)
                continue;
            if (result <= 0)
                throw std::system_error(result < 0 ? errno : EIO, std::generic_category(),
                                        "pread final page from " + path);
            done += static_cast<size_t>(result);
        }
    }

    size_t consume_completion(io_uring_cqe *cqe)
    {
        const int read_result = cqe->res;
        const size_t slot = static_cast<size_t>(io_uring_cqe_get_data64(cqe));
        io_uring_cqe_seen(&ring, cqe);
        if (read_result < 0)
            throw std::system_error(-read_result, std::generic_category(), "asynchronous layout vector read");
        if (read_result != static_cast<int>(read_alignment))
            throw std::runtime_error("short asynchronous layout vector read from " + path);
        return slot;
    }

    std::string path;
    uint64_t file_size;
    uint32_t queue_depth;
    int direct_fd = -1;
    int buffered_fd = -1;
    io_uring ring{};
    bool ring_initialized = false;
    size_t queued_pages = 0;
    std::unique_ptr<void, free_deleter_t> pages;
};

layout_vector_reader_t::layout_vector_reader_t(const std::string &path, uint64_t file_size, uint32_t queue_depth)
    : impl_(std::make_unique<impl_t>(path, file_size, queue_depth))
{
}

layout_vector_reader_t::~layout_vector_reader_t() = default;
layout_vector_reader_t::layout_vector_reader_t(layout_vector_reader_t &&) noexcept = default;
layout_vector_reader_t &layout_vector_reader_t::operator=(layout_vector_reader_t &&) noexcept = default;

char *layout_vector_reader_t::pages() const
{
    return static_cast<char *>(impl_->pages.get());
}

size_t layout_vector_reader_t::queue_depth() const
{
    return impl_->queue_depth;
}

bool layout_vector_reader_t::queue_page(size_t slot, uint64_t offset)
{
    if (slot >= queue_depth() || offset % read_alignment != 0 || offset >= impl_->file_size)
        throw std::invalid_argument("layout vector page slot or offset is invalid");

    char *page = pages() + slot * read_alignment;
    if (offset + read_alignment > impl_->file_size)
    {
        impl_->read_final_page(offset, page);
        return false;
    }

    io_uring_sqe *sqe = io_uring_get_sqe(&impl_->ring);
    if (sqe == nullptr)
        throw std::runtime_error("layout vector io_uring submission queue is unexpectedly full");
    const int read_fd = impl_->direct_fd >= 0 ? impl_->direct_fd : impl_->buffered_fd;
    io_uring_prep_read(sqe, read_fd, page, read_alignment, offset);
    io_uring_sqe_set_data64(sqe, slot);
    ++impl_->queued_pages;
    return true;
}

void layout_vector_reader_t::submit_queued_pages()
{
    while (impl_->queued_pages != 0)
    {
        const int result = io_uring_submit(&impl_->ring);
        if (result < 0)
            throw std::system_error(-result, std::generic_category(), "io_uring_submit layout vector reads");
        if (result == 0)
            throw std::runtime_error("io_uring_submit made no progress for layout vector reads");
        impl_->queued_pages -= static_cast<size_t>(result);
    }
}

size_t layout_vector_reader_t::wait_for_completed_page()
{
    io_uring_cqe *cqe = nullptr;
    const int result = io_uring_wait_cqe(&impl_->ring, &cqe);
    if (result < 0)
        throw std::system_error(-result, std::generic_category(), "io_uring_wait_cqe layout vector reads");
    return impl_->consume_completion(cqe);
}

bool layout_vector_reader_t::try_get_completed_page(size_t &slot)
{
    io_uring_cqe *cqe = nullptr;
    const int result = io_uring_peek_cqe(&impl_->ring, &cqe);
    if (result == -EAGAIN)
        return false;
    if (result < 0)
        throw std::system_error(-result, std::generic_category(), "io_uring_peek_cqe layout vector reads");
    slot = impl_->consume_completion(cqe);
    return true;
}

void layout_vector_reader_t::read_pages(std::span<const uint64_t> offsets)
{
    if (offsets.size() > queue_depth())
        throw std::invalid_argument("layout vector page batch exceeds queue depth");

    size_t submitted = 0;
    for (size_t slot = 0; slot < offsets.size(); ++slot)
        submitted += queue_page(slot, offsets[slot]) ? 1 : 0;
    submit_queued_pages();
    for (size_t completed = 0; completed < submitted; ++completed)
        (void)wait_for_completed_page();
}

void gather_layout_vectors(layout_vector_reader_t &reader, uint64_t vector_bytes,
                           std::span<const layout_node_task_t> tasks, char *chunk,
                           uint64_t source_data_offset)
{
    if (vector_bytes == 0 || chunk == nullptr)
        throw std::invalid_argument("gather_layout_vectors requires non-empty vectors and an output chunk");
    for (size_t task = 1; task < tasks.size(); ++task)
        if (tasks[task].id < tasks[task - 1].id)
            throw std::invalid_argument("gather_layout_vectors tasks must be sorted by id");
    if (tasks.empty())
        return;

    std::vector<std::vector<layout_page_scatter_t>> slot_scatters(reader.queue_depth());
    size_t task_index = 0;
    uint64_t source = source_data_offset + static_cast<uint64_t>(tasks.front().id) * vector_bytes;
    uint64_t remaining = vector_bytes;
    uint64_t destination = tasks.front().destination;

    // Returns 0 at end of input, 1 for a synchronous final-page read, and 2
    // for an io_uring request. Source pages are generated lazily so memory use
    // remains proportional to queue depth rather than to the 4 GiB chunk.
    auto queue_next_page = [&](size_t slot) {
        if (task_index == tasks.size())
            return 0;

        auto &scatters = slot_scatters[slot];
        scatters.clear();
        const uint64_t page = source & ~(static_cast<uint64_t>(layout_vector_reader_t::read_alignment) - 1);
        while (task_index != tasks.size() &&
               (source & ~(static_cast<uint64_t>(layout_vector_reader_t::read_alignment) - 1)) == page)
        {
            const uint16_t page_offset = static_cast<uint16_t>(source - page);
            const uint16_t length = static_cast<uint16_t>((std::min)(
                remaining, static_cast<uint64_t>(layout_vector_reader_t::read_alignment - page_offset)));
            scatters.push_back({page_offset, length, static_cast<uint32_t>(destination)});
            source += length;
            remaining -= length;
            destination += length;

            if (remaining == 0)
            {
                ++task_index;
                if (task_index == tasks.size())
                    break;
                source = source_data_offset + static_cast<uint64_t>(tasks[task_index].id) * vector_bytes;
                remaining = vector_bytes;
                destination = tasks[task_index].destination;
            }
        }
        return reader.queue_page(slot, page) ? 2 : 1;
    };

    auto scatter_page = [&](size_t slot) {
        const char *page = reader.pages() + slot * layout_vector_reader_t::read_alignment;
        for (const auto &scatter : slot_scatters[slot])
            std::memcpy(chunk + scatter.destination, page + scatter.page_offset, scatter.length);
    };

    // Reuse a completed slot immediately. The only synchronous request is the
    // final partial file page; continue through it without consuming ring
    // capacity in case duplicate ids cause another page to follow.
    auto refill_slot = [&](size_t slot) {
        for (;;)
        {
            const int status = queue_next_page(slot);
            if (status == 0)
                return false;
            if (status == 2)
                return true;
            scatter_page(slot);
        }
    };

    size_t in_flight = 0;
    for (size_t slot = 0; slot < reader.queue_depth(); ++slot)
        if (refill_slot(slot))
            ++in_flight;
        else
            break;
    reader.submit_queued_pages();

    // Drain only a small group of ready completions before refilling their
    // slots. This amortizes submit/peek syscalls while keeping almost the full
    // configured queue depth continuously in flight.
    constexpr size_t completion_batch = 32;
    std::array<size_t, completion_batch> completed_slots{};
    while (in_flight != 0)
    {
        size_t completed = 1;
        completed_slots[0] = reader.wait_for_completed_page();
        --in_flight;
        while (completed != completion_batch && reader.try_get_completed_page(completed_slots[completed]))
        {
            ++completed;
            --in_flight;
        }

        for (size_t index = 0; index < completed; ++index)
        {
            const size_t slot = completed_slots[index];
            scatter_page(slot);
            if (refill_slot(slot))
                ++in_flight;
        }
        reader.submit_queued_pages();
    }
}

} // namespace diskann

#endif // !_WINDOWS
