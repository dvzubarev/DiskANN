// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef _WINDOWS

#include "priority_io_service.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unistd.h>

namespace diskann
{
namespace
{
using clock_type = std::chrono::steady_clock;
uint64_t micros(clock_type::duration duration)
{
    return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

std::runtime_error system_failure(const std::string &operation, int error)
{
    return std::runtime_error(operation + ": " + std::strerror(error));
}
} // namespace

struct PriorityIoService::QueryState
{
    explicit QueryState(uint64_t token) : generation(token) {}
    const uint64_t generation;
    mutable std::mutex mutex;
    std::condition_variable completion;
    size_t outstanding = 0;
    uint32_t inflight = 0;
    uint32_t max_inflight = 0;
    std::exception_ptr error;
};

struct PriorityIoService::Request
{
    enum class Priority : uint8_t { high, normal, low };
    FileClass file_class;
    Priority priority;
    uint64_t offset;
    size_t length;
    void *buffer = nullptr;
    std::shared_ptr<QueryState> query;
    mutable std::mutex mutex;
    std::condition_variable completion;
    bool complete = false;
    bool issued_as_low = false;
    uint64_t issue_sequence = 0;
    std::exception_ptr error;
    clock_type::time_point submitted_at = clock_type::now();
    clock_type::time_point issued_at{};
    clock_type::time_point completed_at{};

    ~Request() { std::free(buffer); }
};

struct PriorityIoService::Impl
{
    Impl(const std::string &graph_path, const std::string &vector_path, Options opts) : options(opts)
    {
        const auto valid_alignment = [](size_t alignment)
        { return alignment >= sizeof(void *) && (alignment & (alignment - 1)) == 0; };

        if (!valid_alignment(options.graph_read_alignment) || !valid_alignment(options.vector_read_alignment))
            throw std::invalid_argument("PriorityIoService read alignment must be a non-zero power of two");
        if (options.queue_depth < 2)
            throw std::invalid_argument("PriorityIoService queue_depth must be at least 2");
        if (options.low_vector_max_inflight >= options.queue_depth)
            throw std::invalid_argument("PriorityIoService must reserve queue capacity for graph reads");
        const int flags = O_RDONLY | (options.use_page_cache ? 0 : O_DIRECT);
        graph_fd = ::open(graph_path.c_str(), flags);
        if (graph_fd < 0) throw system_failure("open graph file " + graph_path, errno);
        vector_fd = ::open(vector_path.c_str(), flags);
        if (vector_fd < 0)
        {
            const int error = errno;
            ::close(graph_fd);
            throw system_failure("open vector file " + vector_path, error);
        }
        const int result = io_uring_queue_init(options.queue_depth, &ring, 0);
        if (result < 0)
        {
            ::close(vector_fd); ::close(graph_fd);
            throw system_failure("io_uring_queue_init", -result);
        }
        worker = std::thread([this] { run(); });
    }

    ~Impl()
    {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            paused = false;
        }
        wake.notify_all();
        if (worker.joinable()) worker.join();
        io_uring_queue_exit(&ring);
        ::close(vector_fd); ::close(graph_fd);
    }

    void enqueue(const std::shared_ptr<Request> &request)
    {
        std::lock_guard lock(mutex);
        if (stopping) throw std::runtime_error("PriorityIoService is shutting down");
        queue(request->priority).push_back(request);
        wake.notify_one();
    }

    void resume()
    {
        std::lock_guard lock(mutex);
        paused = false;
        wake.notify_one();
    }

    std::deque<std::shared_ptr<Request>> &queue(Request::Priority priority)
    {
        if (priority == Request::Priority::high) return high;
        if (priority == Request::Priority::normal) return normal;
        return low;
    }

    void promote(const std::shared_ptr<QueryState> &query_state)
    {
        std::lock_guard lock(mutex);
        for (auto it = low.begin(); it != low.end();)
        {
            if ((*it)->query == query_state)
            {
                (*it)->priority = Request::Priority::normal;
                normal.push_back(*it);
                it = low.erase(it);
            }
            else ++it;
        }
        wake.notify_one();
    }

    bool can_issue_low() const
    {
        return low_inflight < options.low_vector_max_inflight && inflight < options.queue_depth - 1;
    }

    std::shared_ptr<Request> next_request()
    {
        const uint32_t vector_limit = std::max<uint32_t>(1, options.queue_depth / 4);
        // Bounded graph preference: after a graph burst, allow one promoted
        // request so normal work cannot starve under constant graph traffic.
        if (!normal.empty() && graph_burst >= 8 && vector_inflight < vector_limit)
        {
            graph_burst = 0; auto r = normal.front(); normal.pop_front(); return r;
        }
        if (!high.empty()) { auto r = high.front(); high.pop_front(); return r; }
        if (!normal.empty() && vector_inflight < vector_limit)
        { auto r = normal.front(); normal.pop_front(); return r; }
        if (!low.empty() && can_issue_low() && vector_inflight < vector_limit)
        { auto r = low.front(); low.pop_front(); return r; }
        return {};
    }

    void issue(const std::shared_ptr<Request> &request)
    {
        io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        if (!sqe) return;
        request->issued_at = clock_type::now();
        const int fd = request->file_class == FileClass::graph ? graph_fd : vector_fd;
        io_uring_prep_read(sqe, fd, request->buffer, request->length, request->offset);
        if (request->file_class == FileClass::graph)
            sqe->ioprio = static_cast<unsigned short>((2 << 13) | 0); // best-effort, highest level
        else
            sqe->ioprio = static_cast<unsigned short>(3 << 13); // idle hint
        io_uring_sqe_set_data(sqe, request.get());
        active.emplace(request.get(), request);
        ++inflight;
        request->issue_sequence = next_issue_sequence++;
        request->issued_as_low = request->priority == Request::Priority::low;
        if (request->issued_as_low) ++low_inflight;
        if (request->file_class == FileClass::vector) ++vector_inflight;
        max_inflight = std::max(max_inflight, inflight);
        max_low_inflight = std::max(max_low_inflight, low_inflight);
        max_vector_inflight = std::max(max_vector_inflight, vector_inflight);
        if (request->file_class == FileClass::graph) ++graph_burst;
        if (request->query)
        {
            std::lock_guard query_lock(request->query->mutex);
            ++request->query->inflight;
            request->query->max_inflight = std::max(request->query->max_inflight, request->query->inflight);
        }
    }

    void finish(Request *raw, int result)
    {
        auto found = active.find(raw);
        if (found == active.end()) return;
        auto request = std::move(found->second);
        active.erase(found);
        --inflight;
        if (request->issued_as_low) --low_inflight;
        if (request->file_class == FileClass::vector) --vector_inflight;
        std::exception_ptr error;
        if (result < 0) error = std::make_exception_ptr(system_failure("io_uring read", -result));
        else if (static_cast<size_t>(result) != request->length)
            error = std::make_exception_ptr(std::runtime_error("io_uring short read: expected " +
                std::to_string(request->length) + ", received " + std::to_string(result)));
        {
            std::lock_guard request_lock(request->mutex);
            request->completed_at = clock_type::now();
            request->error = error;
            request->complete = true;
        }
        request->completion.notify_all();
        if (request->query)
        {
            std::lock_guard query_lock(request->query->mutex);
            --request->query->inflight;
            --request->query->outstanding;
            if (error && !request->query->error) request->query->error = error;
            request->query->completion.notify_all();
        }
    }

    void run()
    {
        for (;;)
        {
            {
                std::unique_lock lock(mutex);
                wake.wait_for(lock, std::chrono::milliseconds(1), [this] {
                    return stopping || (!paused && (!high.empty() || !normal.empty() || (!low.empty() && can_issue_low())));
                });
                while (!paused && inflight < options.queue_depth)
                {
                    auto request = next_request();
                    if (!request) break;
                    issue(request);
                }
                if (inflight) io_uring_submit(&ring);
                if (stopping && high.empty() && normal.empty() && low.empty() && inflight == 0) break;
            }
            io_uring_cqe *cqe = nullptr;
            while (io_uring_peek_cqe(&ring, &cqe) == 0)
            {
                std::lock_guard lock(mutex);
                finish(static_cast<Request *>(io_uring_cqe_get_data(cqe)), cqe->res);
                io_uring_cqe_seen(&ring, cqe);
                wake.notify_one();
            }
        }
    }

    Options options;
    int graph_fd = -1, vector_fd = -1;
    io_uring ring{};
    std::thread worker;
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    bool paused = options.start_paused;
    uint32_t inflight = 0, low_inflight = 0, vector_inflight = 0, graph_burst = 0;
    uint32_t max_inflight = 0, max_low_inflight = 0, max_vector_inflight = 0;
    uint64_t next_issue_sequence = 1;
    std::deque<std::shared_ptr<Request>> high, normal, low;
    std::unordered_map<Request *, std::shared_ptr<Request>> active;
    std::atomic<uint64_t> next_generation{1};
};

namespace
{
std::shared_ptr<PriorityIoService::Request> make_request(PriorityIoService::FileClass file_class,
    PriorityIoService::Request::Priority priority, uint64_t offset, size_t size, size_t alignment,
    const std::shared_ptr<PriorityIoService::QueryState> &query)
{
    if (size == 0 || offset % alignment != 0 || size % alignment != 0)
        throw std::invalid_argument("PriorityIoService direct reads require non-zero offsets and sizes aligned to " +
                                    std::to_string(alignment) + " bytes");
    auto request = std::make_shared<PriorityIoService::Request>();
    request->file_class = file_class;
    request->priority = priority;
    request->offset = offset;
    request->length = size;
    request->query = query;
    if (posix_memalign(&request->buffer, alignment, size) != 0)
        throw std::bad_alloc();
    return request;
}
} // namespace

PriorityIoService::PriorityIoService(std::string graph, std::string vector)
    : PriorityIoService(std::move(graph), std::move(vector), Options{}) {}
PriorityIoService::PriorityIoService(std::string graph, std::string vector, Options options)
    : _impl(std::make_unique<Impl>(graph, vector, options)) {}
PriorityIoService::~PriorityIoService() = default;

PriorityIoService::Query PriorityIoService::begin_query()
{
    return Query(this, std::make_shared<QueryState>(_impl->next_generation.fetch_add(1)));
}
PriorityIoService::RequestGroup PriorityIoService::submit_graph(const std::vector<std::pair<uint64_t, size_t>> &reads)
{
    RequestGroup group; group._requests.reserve(reads.size());
    for (auto [offset, size] : reads)
    {
        auto request = make_request(FileClass::graph, Request::Priority::high, offset, size,
                                    _impl->options.graph_read_alignment, nullptr);
        _impl->enqueue(request); group._requests.push_back(RequestHandle(request));
    }
    return group;
}
PriorityIoService::RequestHandle PriorityIoService::submit_vector(Query &query, uint64_t offset, size_t size)
{
    if (query._service != this || !query._state) throw std::invalid_argument("Query belongs to another I/O service");
    auto request = make_request(FileClass::vector, Request::Priority::low, offset, size,
                                _impl->options.vector_read_alignment, query._state);
    {
        std::lock_guard lock(query._state->mutex); ++query._state->outstanding;
    }
    try { _impl->enqueue(request); }
    catch (...) { std::lock_guard lock(query._state->mutex); --query._state->outstanding; throw; }
    return RequestHandle(request);
}
void PriorityIoService::promote_query_vectors(Query &query)
{
    if (query._service != this || !query._state) throw std::invalid_argument("Query belongs to another I/O service");
    _impl->promote(query._state);
}
void PriorityIoService::wait_query_vectors(Query &query)
{
    promote_query_vectors(query);
    std::unique_lock lock(query._state->mutex);
    query._state->completion.wait(lock, [&] { return query._state->outstanding == 0; });
    if (query._state->error) std::rethrow_exception(query._state->error);
}
void PriorityIoService::resume() { _impl->resume(); }
PriorityIoService::SchedulerStats PriorityIoService::scheduler_stats() const
{
    std::lock_guard lock(_impl->mutex);
    return {_impl->max_inflight, _impl->max_low_inflight, _impl->max_vector_inflight};
}

void PriorityIoService::RequestHandle::wait() const
{
    if (!_request) return;
    std::unique_lock lock(_request->mutex);
    _request->completion.wait(lock, [&] { return _request->complete; });
    if (_request->error) std::rethrow_exception(_request->error);
}
bool PriorityIoService::RequestHandle::ready() const
{
    if (!_request)
        return true;
    std::lock_guard lock(_request->mutex);
    return _request->complete;
}
const std::byte *PriorityIoService::RequestHandle::data() const { wait(); return static_cast<std::byte *>(_request->buffer); }
size_t PriorityIoService::RequestHandle::size() const { return _request ? _request->length : 0; }
uint64_t PriorityIoService::RequestHandle::queue_delay_us() const { wait(); return micros(_request->issued_at - _request->submitted_at); }
uint64_t PriorityIoService::RequestHandle::service_us() const { wait(); return micros(_request->completed_at - _request->issued_at); }
uint64_t PriorityIoService::RequestHandle::issue_sequence() const
{
    wait(); return _request->issue_sequence;
}
bool PriorityIoService::RequestHandle::issued_as_low_priority() const
{
    wait(); return _request && _request->issued_as_low;
}
bool PriorityIoService::RequestHandle::overlapped(clock_type::time_point begin, clock_type::time_point end) const
{
    if (!_request) return false;
    std::lock_guard lock(_request->mutex);
    if (_request->issued_at == clock_type::time_point{} || _request->issued_at >= end) return false;
    return !_request->complete || _request->completed_at > begin;
}
void PriorityIoService::RequestGroup::wait() const { for (const auto &request : _requests) request.wait(); }

PriorityIoService::Query::Query(Query &&other) noexcept { *this = std::move(other); }
PriorityIoService::Query &PriorityIoService::Query::operator=(Query &&other) noexcept
{
    if (this != &other) { drain_noexcept(); _service = other._service; _state = std::move(other._state); other._service = nullptr; }
    return *this;
}
PriorityIoService::Query::~Query() { drain_noexcept(); }
void PriorityIoService::Query::drain_noexcept() noexcept
{
    if (_service && _state) { try { _service->wait_query_vectors(*this); } catch (...) {} }
    _service = nullptr; _state.reset();
}
uint64_t PriorityIoService::Query::generation() const noexcept { return _state ? _state->generation : 0; }
uint32_t PriorityIoService::Query::max_inflight() const noexcept {
    if (!_state) return 0;
    std::lock_guard lock(_state->mutex);
    return _state->max_inflight;
}
bool PriorityIoService::Query::has_outstanding() const noexcept {
    if (!_state) return false;
    std::lock_guard lock(_state->mutex);
    return _state->outstanding != 0;
}
} // namespace diskann
#endif
