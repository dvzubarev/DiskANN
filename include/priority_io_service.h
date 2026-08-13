// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#ifndef _WINDOWS

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "defaults.h"

namespace diskann
{

class PriorityIoService
{
  public:
    // Internal state types are exposed only so the implementation can use
    // non-member allocation helpers; their definitions remain private to the
    // translation unit.
    struct Request;
    struct QueryState;

  private:
    struct Impl;

  public:
    struct Options
    {
        uint32_t queue_depth = 128;
        uint32_t low_vector_max_inflight = 8;
        bool use_page_cache = false;
        // Deterministic scheduler tests may queue work before starting I/O.
        bool start_paused = false;
        // Logical read alignment for each file. Graph defaults to DiskANN's
        // runtime-configurable block size; vector layouts may use another size.
        size_t graph_read_alignment = defaults::SECTOR_LEN;
        size_t vector_read_alignment = defaults::SECTOR_LEN;
    };

    struct SchedulerStats
    {
        uint32_t max_inflight = 0;
        uint32_t max_low_vector_inflight = 0;
        uint32_t max_vector_inflight = 0;
    };

    enum class FileClass : uint8_t
    {
        graph,
        vector
    };

    class RequestHandle
    {
      public:
        RequestHandle() = default;
        void wait() const;
        bool ready() const;
        const std::byte *data() const;
        size_t size() const;
        uint64_t queue_delay_us() const;
        uint64_t service_us() const;
        uint64_t issue_sequence() const;
        bool issued_as_low_priority() const;
        bool overlapped(std::chrono::steady_clock::time_point begin,
                        std::chrono::steady_clock::time_point end) const;
        explicit operator bool() const noexcept { return static_cast<bool>(_request); }

      private:
        friend class PriorityIoService;
        explicit RequestHandle(std::shared_ptr<Request> request) : _request(std::move(request)) {}
        std::shared_ptr<Request> _request;
    };

    class RequestGroup
    {
      public:
        RequestGroup() = default;
        void wait() const;
        const std::vector<RequestHandle> &requests() const noexcept { return _requests; }

      private:
        friend class PriorityIoService;
        std::vector<RequestHandle> _requests;
    };

    // Query owns the lifetime fence for all vector requests submitted through
    // it. Destruction promotes and drains outstanding requests without throwing.
    class Query
    {
      public:
        Query() = default;
        Query(Query &&) noexcept;
        Query &operator=(Query &&) noexcept;
        Query(const Query &) = delete;
        Query &operator=(const Query &) = delete;
        ~Query();

        uint64_t generation() const noexcept;
        uint32_t max_inflight() const noexcept;
        bool has_outstanding() const noexcept;

      private:
        friend class PriorityIoService;
        Query(PriorityIoService *service, std::shared_ptr<QueryState> state)
            : _service(service), _state(std::move(state)) {}
        void drain_noexcept() noexcept;
        PriorityIoService *_service = nullptr;
        std::shared_ptr<QueryState> _state;
    };

    PriorityIoService(std::string graph_path, std::string vector_path);
    PriorityIoService(std::string graph_path, std::string vector_path, Options options);
    ~PriorityIoService();
    PriorityIoService(const PriorityIoService &) = delete;
    PriorityIoService &operator=(const PriorityIoService &) = delete;

    Query begin_query();
    RequestGroup submit_graph(const std::vector<std::pair<uint64_t, size_t>> &reads);
    RequestHandle submit_vector(Query &query, uint64_t offset, size_t size);
    void promote_query_vectors(Query &query);
    void wait_query_vectors(Query &query);
    void resume();
    SchedulerStats scheduler_stats() const;

  private:
    std::unique_ptr<Impl> _impl;
};

} // namespace diskann
#endif
