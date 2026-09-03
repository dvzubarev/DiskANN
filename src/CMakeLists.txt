#Copyright(c) Microsoft Corporation.All rights reserved.
#Licensed under the MIT                        license.

# set(CMAKE_CXX_STANDARD 17)
set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)


if(MSVC)
    add_subdirectory(dll)
else()
    #file(GLOB CPP_SOURCES *.cpp)
    set(CPP_SOURCES abstract_data_store.cpp ann_exception.cpp disk_utils.cpp 
        distance.cpp index.cpp in_mem_graph_store.cpp in_mem_data_store.cpp
        linux_aligned_file_reader.cpp math_utils.cpp natural_number_map.cpp
        in_mem_data_store.cpp in_mem_graph_store.cpp mmaped_graph_store.cpp
        natural_number_set.cpp memory_mapper.cpp partition.cpp pq.cpp
        pq_flash_index.cpp scratch.cpp logger.cpp utils.cpp filter_utils.cpp index_factory.cpp abstract_index.cpp pq_l2_distance.cpp pq_data_store.cpp
        defaults.cpp mem_utils.cpp
        local_storage_backend.cpp s3_storage_backend.cpp storage_backend_common.cpp
        fbin_file.cpp faiss_mcq.cpp disk_vector_codec.cpp starters_utils.cpp faiss_graph_builders.cpp faiss_gpu_utils.cpp assign_centers.cpp assign_to_blocks.cpp
        disk_index_searcher.cpp index_artifacts.cpp separate_disk_layout.cpp
        layout_vector_reader.cpp worker_io_context.cpp rq_gpu_distance.cu)

    # Per-ISA float distance kernels. Compiled with their own -m flags (set
    # below) on top of the AVX2 baseline. Common code (incl. distance.cpp)
    # stays at AVX2 so the binary runs on any AVX2+ CPU; runtime dispatch
    # selects the highest available kernel. Stubs for now — filled in later.
    set(DISKANN_SIMD_AVX512_SRC     distance_avx512.cpp)
    set(DISKANN_SIMD_AVX512_SPR_SRC distance_avx512_spr.cpp)
    list(APPEND CPP_SOURCES ${DISKANN_SIMD_AVX512_SRC} ${DISKANN_SIMD_AVX512_SPR_SRC})

    if (RESTAPI)
        list(APPEND CPP_SOURCES restapi/search_wrapper.cpp restapi/server.cpp)
    endif()
    add_library(${PROJECT_NAME} ${CPP_SOURCES})
    # add_library(${PROJECT_NAME}_s STATIC ${CPP_SOURCES})
    target_link_libraries(${PROJECT_NAME} faiss faiss_gpu_objs cuvs::cuvs CUDA::cudart Boost::headers PkgConfig::LIBURING ${AWSSDK_LINK_LIBRARIES})
    target_include_directories(${PROJECT_NAME} PRIVATE ${LIBAIO_INCLUDE_DIR} ${AWSSDK_INCLUDE_DIRS})

    # Per-file ISA flags for the SIMD-specialized distance kernels.
    # AVX512 baseline (Skylake-X / Zen 4): F + CD + VL + DQ + BW.
    set_source_files_properties(${DISKANN_SIMD_AVX512_SRC}
        PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512cd;-mavx512vl;-mavx512dq;-mavx512bw"
            COMPILE_DEFINITIONS USE_AVX512)
    # AVX512_SPR (Sapphire Rapids / Zen 5): above + native FP16 arithmetic.
    set_source_files_properties(${DISKANN_SIMD_AVX512_SPR_SRC}
        PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512cd;-mavx512vl;-mavx512dq;-mavx512bw;-mavx512fp16"
            COMPILE_DEFINITIONS "USE_AVX512;USE_AVX512_SPR")
endif()

if (NOT MSVC)
    install(TARGETS ${PROJECT_NAME} LIBRARY)
endif()
