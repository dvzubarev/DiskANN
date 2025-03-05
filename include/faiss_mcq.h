#ifndef FAISS_MCQ_H_
#define FAISS_MCQ_H_

#include <string>
#include <cstdint>

#include "distance.h"
#include "fbin_file.h"

namespace diskann {

template <typename T>
void faiss_generate_mcq_data(const fbin_file_t& data_file,
                             const std::string &mcq_pivots_path,
                             const std::string &mcq_compressed_vectors_path,
                             const diskann::Metric compareMetric,
                             const std::string& faiss_factory_str,
                             bool skip_encoding=false);


}


#endif // FAISS_MCQ_H_
