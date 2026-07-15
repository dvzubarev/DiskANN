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
        in_mem_data_store.cpp in_mem_graph_store.cpp
        natural_number_set.cpp memory_mapper.cpp partition.cpp pq.cpp
        pq_flash_index.cpp scratch.cpp logger.cpp utils.cpp filter_utils.cpp index_factory.cpp abstract_index.cpp pq_l2_distance.cpp pq_data_store.cpp
        defaults.cpp mem_utils.cpp
        fbin_file.cpp faiss_mcq.cpp starters_utils.cpp faiss_graph_builders.cpp faiss_gpu_utils.cpp assign_to_blocks.cpp)
    if (RESTAPI)
        list(APPEND CPP_SOURCES restapi/search_wrapper.cpp restapi/server.cpp)
    endif()
    add_library(${PROJECT_NAME} ${CPP_SOURCES})
    # add_library(${PROJECT_NAME}_s STATIC ${CPP_SOURCES})
    target_link_libraries(${PROJECT_NAME} faiss faiss_gpu_objs cuvs::cuvs)
    target_include_directories(${PROJECT_NAME} PRIVATE ${LIBAIO_INCLUDE_DIR})
endif()

if (NOT MSVC)
    install(TARGETS ${PROJECT_NAME} LIBRARY)
endif()
