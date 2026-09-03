// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace diskann
{

// A fixed-size record to gather from an fbin file into an output chunk.
// destination is chunk-relative and intentionally uint32_t: layout chunks are
// capped at 4 GiB, keeping task metadata compact for very large builds.
struct layout_node_task_t
{
    uint32_t id;
    uint32_t destination;
};

#ifndef _WINDOWS

// Bounded, batched reader for sparse accesses to files much larger than the
// page cache. It uses direct I/O when the filesystem supports it and buffered
// asynchronous I/O otherwise. read_pages() accepts sorted, unique 4 KiB page
// offsets and stores each page in the corresponding slot returned by pages().
class layout_vector_reader_t
{
  public:
    static constexpr size_t read_alignment = 4096;
    static constexpr uint32_t default_queue_depth = 512;

    layout_vector_reader_t(const std::string &path, uint64_t file_size,
                           uint32_t queue_depth = default_queue_depth);
    ~layout_vector_reader_t();

    layout_vector_reader_t(const layout_vector_reader_t &) = delete;
    layout_vector_reader_t &operator=(const layout_vector_reader_t &) = delete;
    layout_vector_reader_t(layout_vector_reader_t &&) noexcept;
    layout_vector_reader_t &operator=(layout_vector_reader_t &&) noexcept;

    char *pages() const;
    size_t queue_depth() const;
    void read_pages(std::span<const uint64_t> offsets);

  private:
    // queue_page() returns false when the final partial page was read
    // synchronously and is already available in its slot.
    bool queue_page(size_t slot, uint64_t offset);
    void submit_queued_pages();
    size_t wait_for_completed_page();
    bool try_get_completed_page(size_t &slot);

    friend void gather_layout_vectors(layout_vector_reader_t &reader, uint64_t vector_bytes,
                                      std::span<const layout_node_task_t> tasks, char *chunk,
                                      uint64_t source_data_offset);

    struct impl_t;
    std::unique_ptr<impl_t> impl_;
};

// Tasks must be sorted by id. Reads each source page at most once for this task
// batch and scatters the fixed-size fbin vectors into their final destinations.
void gather_layout_vectors(layout_vector_reader_t &reader, uint64_t vector_bytes,
                           std::span<const layout_node_task_t> tasks, char *chunk,
                           uint64_t source_data_offset = 8);

#endif // !_WINDOWS

} // namespace diskann
