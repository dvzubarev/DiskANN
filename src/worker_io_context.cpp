// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef _WINDOWS

#include "worker_io_context.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <stdexcept>
#include <unistd.h>

namespace diskann
{
namespace
{
using clock_type = std::chrono::steady_clock;

uint64_t micros(clock_type::duration duration)
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(duration).count());
}

std::runtime_error system_failure(const std::string &operation, int error)
{
    return std::runtime_error(operation + ": " + std::strerror(error));
}

bool valid_alignment(size_t alignment)
{
    return alignment >= sizeof(void *) && (alignment & (alignment - 1)) == 0;
}
} // namespace

struct WorkerIoContext::Impl
{
    ~Impl()
    {
        if (!initialized)
            return;
        // Query guards normally drain first. Keep destruction safe for callers
        // that tear down an index after an exception.
        while (outstanding != 0)
        {
            io_uring_cqe *cqe = nullptr;
            if (io_uring_wait_cqe(&ring, &cqe) < 0)
                break;
            complete(cqe);
        }
        io_uring_queue_exit(&ring);
        ::close(vector_fd);
        ::close(graph_fd);
    }

    void complete(io_uring_cqe *cqe)
    {
        auto *request = static_cast<Request *>(io_uring_cqe_get_data(cqe));
        request->_result = cqe->res;
        request->_completed_at = clock_type::now();
        request->_complete = true;
        if (request->_file_class == FileClass::vector)
            --vector_inflight;
        --outstanding;
        io_uring_cqe_seen(&ring, cqe);
    }

    void reap_available()
    {
        io_uring_cqe *cqe = nullptr;
        while (io_uring_peek_cqe(&ring, &cqe) == 0)
            complete(cqe);
    }

    void wait_one()
    {
        io_uring_cqe *cqe = nullptr;
        const int result = io_uring_wait_cqe(&ring, &cqe);
        if (result < 0)
            throw system_failure("io_uring_wait_cqe", -result);
        complete(cqe);
        reap_available();
    }

    void check_request(const Request &request) const
    {
        if (request._owner != owner || !request._submitted)
            throw std::invalid_argument("request does not belong to this worker I/O context");
    }

    WorkerIoContext *owner = nullptr;
    bool initialized = false;
    std::string graph_path;
    std::string vector_path;
    Options options;
    int graph_fd = -1;
    int vector_fd = -1;
    io_uring ring{};
    uint32_t outstanding = 0;
    uint32_t vector_inflight = 0;
    uint32_t max_vector_inflight = 0;
};

WorkerIoContext::WorkerIoContext() : _impl(std::make_unique<Impl>())
{
    _impl->owner = this;
}
WorkerIoContext::~WorkerIoContext() = default;

void WorkerIoContext::initialize(const std::string &graph_path, const std::string &vector_path,
                                 const Options &options)
{
    if (_impl->initialized)
    {
        if (_impl->graph_path != graph_path || _impl->vector_path != vector_path ||
            _impl->options.queue_depth != options.queue_depth ||
            _impl->options.use_page_cache != options.use_page_cache ||
            _impl->options.graph_read_alignment != options.graph_read_alignment ||
            _impl->options.vector_read_alignment != options.vector_read_alignment)
            throw std::invalid_argument("worker I/O context options cannot change after initialization");
        return;
    }
    if (options.queue_depth < 2)
        throw std::invalid_argument("worker I/O queue depth must be at least 2");
    if (!valid_alignment(options.graph_read_alignment) || !valid_alignment(options.vector_read_alignment))
        throw std::invalid_argument("worker I/O read alignment must be a non-zero power of two");

    const int flags = O_RDONLY | (options.use_page_cache ? 0 : O_DIRECT);
    const int graph_fd = ::open(graph_path.c_str(), flags);
    if (graph_fd < 0)
        throw system_failure("open graph file " + graph_path, errno);
    const int vector_fd = ::open(vector_path.c_str(), flags);
    if (vector_fd < 0)
    {
        const int error = errno;
        ::close(graph_fd);
        throw system_failure("open vector file " + vector_path, error);
    }
    const int result = io_uring_queue_init(options.queue_depth, &_impl->ring, 0);
    if (result < 0)
    {
        ::close(vector_fd);
        ::close(graph_fd);
        throw system_failure("io_uring_queue_init", -result);
    }

    _impl->graph_path = graph_path;
    _impl->vector_path = vector_path;
    _impl->options = options;
    _impl->graph_fd = graph_fd;
    _impl->vector_fd = vector_fd;
    _impl->initialized = true;
}

WorkerIoContext::Query WorkerIoContext::begin_query()
{
    if (!_impl->initialized)
        throw std::logic_error("worker I/O context is not initialized");
    if (_impl->outstanding != 0)
        throw std::logic_error("previous worker I/O query still has outstanding requests");
    _impl->max_vector_inflight = 0;
    return Query(this);
}

void WorkerIoContext::submit(Request &request, FileClass file_class, uint64_t offset, size_t size, void *buffer)
{
    if (!_impl->initialized)
        throw std::logic_error("worker I/O context is not initialized");
    const size_t alignment = file_class == FileClass::graph ? _impl->options.graph_read_alignment
                                                            : _impl->options.vector_read_alignment;
    if (size == 0 || buffer == nullptr || offset % alignment != 0 || size % alignment != 0 ||
        reinterpret_cast<uintptr_t>(buffer) % alignment != 0)
        throw std::invalid_argument("worker direct reads require non-zero offsets, sizes, and buffers aligned to " +
                                    std::to_string(alignment) + " bytes");
    if (request._submitted && !request._complete)
        throw std::logic_error("request is already in flight");

    io_uring_sqe *sqe = io_uring_get_sqe(&_impl->ring);
    if (sqe == nullptr)
    {
        flush();
        sqe = io_uring_get_sqe(&_impl->ring);
        if (sqe == nullptr)
            throw std::runtime_error("io_uring submission queue remained full after submit");
    }

    request._owner = this;
    request._file_class = file_class;
    request._length = size;
    request._buffer = buffer;
    request._submitted = true;
    request._complete = false;
    request._result = 0;
    request._issued_at = clock_type::now();
    request._completed_at = {};

    const int fd = file_class == FileClass::graph ? _impl->graph_fd : _impl->vector_fd;
    io_uring_prep_read(sqe, fd, buffer, size, offset);
    sqe->ioprio = file_class == FileClass::graph
                      ? static_cast<unsigned short>((2 << 13) | 0)
                      : static_cast<unsigned short>((2 << 13) | 4);
    io_uring_sqe_set_data(sqe, &request);
    ++_impl->outstanding;
    if (file_class == FileClass::vector)
    {
        ++_impl->vector_inflight;
        _impl->max_vector_inflight = std::max(_impl->max_vector_inflight, _impl->vector_inflight);
    }
}

void WorkerIoContext::flush()
{
    if (!_impl->initialized)
        throw std::logic_error("worker I/O context is not initialized");
    while (io_uring_sq_ready(&_impl->ring) != 0)
    {
        const int result = io_uring_submit(&_impl->ring);
        if (result < 0)
            throw system_failure("io_uring_submit", -result);
        if (result == 0)
            throw std::runtime_error("io_uring_submit made no progress");
    }
}

size_t WorkerIoContext::wait_any(std::span<Request *const> requests)
{
    if (requests.empty())
        throw std::invalid_argument("wait_any requires at least one request");
    for (Request *request : requests)
        _impl->check_request(*request);

    flush();
    for (;;)
    {
        _impl->reap_available();
        for (size_t i = 0; i < requests.size(); ++i)
            if (requests[i]->_complete)
                return i;
        _impl->wait_one();
    }
}

void WorkerIoContext::wait_all(std::span<Request *const> requests)
{
    for (Request *request : requests)
        _impl->check_request(*request);
    flush();
    for (;;)
    {
        _impl->reap_available();
        const bool complete = std::all_of(requests.begin(), requests.end(), [](const Request *request) {
            return request->_complete;
        });
        if (complete)
            return;
        _impl->wait_one();
    }
}

void WorkerIoContext::drain()
{
    flush();
    _impl->reap_available();
    while (_impl->outstanding != 0)
        _impl->wait_one();
}

const std::byte *WorkerIoContext::Request::data() const
{
    if (!_complete)
        throw std::logic_error("I/O request is not complete");
    if (_result < 0)
        throw system_failure("io_uring read", -_result);
    if (static_cast<size_t>(_result) != _length)
        throw std::runtime_error("io_uring short read: expected " + std::to_string(_length) + ", received " +
                                 std::to_string(_result));
    return static_cast<const std::byte *>(_buffer);
}

uint64_t WorkerIoContext::Request::service_us() const
{
    if (!_complete)
        throw std::logic_error("I/O request is not complete");
    return micros(_completed_at - _issued_at);
}

bool WorkerIoContext::Request::overlapped(clock_type::time_point begin, clock_type::time_point end) const noexcept
{
    if (!_submitted || _issued_at >= end)
        return false;
    return !_complete || _completed_at > begin;
}

WorkerIoContext::Query::Query(Query &&other) noexcept : _context(other._context)
{
    other._context = nullptr;
}
WorkerIoContext::Query &WorkerIoContext::Query::operator=(Query &&other) noexcept
{
    if (this != &other)
    {
        drain_noexcept();
        _context = other._context;
        other._context = nullptr;
    }
    return *this;
}
WorkerIoContext::Query::~Query()
{
    drain_noexcept();
}
void WorkerIoContext::Query::drain_noexcept() noexcept
{
    if (_context != nullptr)
    {
        try
        {
            _context->drain();
        }
        catch (...)
        {
        }
        _context = nullptr;
    }
}
uint32_t WorkerIoContext::Query::max_vector_inflight() const noexcept
{
    return _context == nullptr ? 0 : _context->_impl->max_vector_inflight;
}
} // namespace diskann

#endif
