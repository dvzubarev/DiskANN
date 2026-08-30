#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "diskann_extra_opts.h"
#include "utils.h"
#include "fbin_file.h"

namespace faiss::gpu
{
class StandardGpuResources;
}

namespace diskann
{

// Path of the point-to-centroid assignments associated with a centroid file.
std::string center_assignments_path(const std::string &center_vecs_path);

class cluster_assignment_view
{
  public:
    cluster_assignment_view(size_t count, const std::string &tmp_dir);
    // Opens a persisted uint32 bin matrix with `points` rows and at least `topk` columns.
    cluster_assignment_view(const std::string &path, size_t points, size_t topk);
    ~cluster_assignment_view();

    cluster_assignment_view(const cluster_assignment_view &) = delete;
    cluster_assignment_view &operator=(const cluster_assignment_view &) = delete;
    cluster_assignment_view(cluster_assignment_view &&other) noexcept;
    cluster_assignment_view &operator=(cluster_assignment_view &&) = delete;

    uint32_t *data() { return data_; }
    const uint32_t *data() const { return data_; }
    std::span<const uint32_t> clusters(size_t point, size_t topk) const;
    size_t stored_topk() const { return stored_topk_; }
    size_t temporary_bytes() const { return path_.empty() || persisted_ ? 0 : bytes_; }
    void save(const std::string &path, size_t points, size_t topk) const;

  private:
    void cleanup();

    std::vector<uint32_t> memory_;
    uint32_t *data_ = nullptr;
    void *mapping_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t bytes_ = 0;
    size_t stored_topk_ = 0;
    int fd_ = -1;
    std::string path_;
    bool persisted_ = false;
};

// Assign every point in data_file to its nearest starter centers and persist
// the top-k center IDs to assignments_path.
template <typename T>
void assign_base_points_to_centers(const fbin_file_t &data_file, const std::string &starters_vecs_path,
                                   const std::string &assignments_path,
                                   const disk_builder_extra_opts_t &opts);


} // namespace diskann
