// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#ifndef _WINDOWS

#include "defaults.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace diskann
{
// A direct io_uring context owned by one exclusively leased SSDThreadData.
// It has no worker thread or shared scheduler: the query thread prepares SQEs,
// submits them in batches, and consumes its own CQEs.
class WorkerIoContext
{
  public:
    struct Options
    {
        uint32_t queue_depth = 128;
        bool use_page_cache = false;
        size_t graph_read_alignment = defaults::SECTOR_LEN;
        size_t vector_read_alignment = defaults::SECTOR_LEN;
    };

    enum class FileClass : uint8_t
    {
        graph,
        vector
    };

    class Request
    {
      public:
        Request() = default;
        Request(const Request &) = delete;
        Request &operator=(const Request &) = delete;
        Request(Request &&) = delete;
        Request &operator=(Request &&) = delete;

        bool ready() const noexcept { return _complete; }
        const std::byte *data() const;
        size_t size() const noexcept { return _length; }
        uint64_t service_us() const;
        bool overlapped(std::chrono::steady_clock::time_point begin,
                        std::chrono::steady_clock::time_point end) const noexcept;

      private:
        friend class WorkerIoContext;
        WorkerIoContext *_owner = nullptr;
        FileClass _file_class = FileClass::graph;
        size_t _length = 0;
        void *_buffer = nullptr;
        bool _submitted = false;
        bool _complete = false;
        int _result = 0;
        std::chrono::steady_clock::time_point _issued_at{};
        std::chrono::steady_clock::time_point _completed_at{};
    };

    // Drains every request submitted during the query on destruction. Request
    // objects and their buffers must therefore be declared before this guard.
    class Query
    {
      public:
        Query() = default;
        Query(Query &&other) noexcept;
        Query &operator=(Query &&other) noexcept;
        Query(const Query &) = delete;
        Query &operator=(const Query &) = delete;
        ~Query();

        uint32_t max_vector_inflight() const noexcept;

      private:
        friend class WorkerIoContext;
        explicit Query(WorkerIoContext *context) : _context(context) {}
        void drain_noexcept() noexcept;
        WorkerIoContext *_context = nullptr;
    };

    WorkerIoContext();
    ~WorkerIoContext();
    WorkerIoContext(const WorkerIoContext &) = delete;
    WorkerIoContext &operator=(const WorkerIoContext &) = delete;

    // Initialization is lazy because SSDThreadData is created independently of
    // disk-layout paths. Repeating it with identical arguments is inexpensive.
    void initialize(const std::string &graph_path, const std::string &vector_path, const Options &options);
    Query begin_query();

    // The caller owns the aligned buffer and Request until completion.
    void submit(Request &request, FileClass file_class, uint64_t offset, size_t size, void *buffer);
    void flush();
    size_t wait_any(std::span<Request *const> requests);
    void wait_all(std::span<Request *const> requests);
    void drain();

  private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};
} // namespace diskann

#endif
