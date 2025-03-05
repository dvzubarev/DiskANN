#pragma once

#include <string>
#include <cstdint>

#include "distance.h"
#include "diskann_extra_opts.h"
#include "parameters.h"
#include "fbin_file.h"

namespace diskann{


void dispatch_index_building (const disk_builder_extra_opts_t& opts,
                              const fbin_file_t& data_file,
                              const Metric compareMetric,
                              const IndexWriteParameters& params,
                              const std::string& index_out_path);
}
