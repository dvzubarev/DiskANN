# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT license.

if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
endif()

find_package(Boost COMPONENTS unit_test_framework process)

# For Windows, fall back to nuget version if find_package didn't find it.
if (MSVC AND NOT Boost_FOUND)
    set(DISKANN_BOOST_INCLUDE "${DISKANN_MSVC_PACKAGES}/boost/lib/native/include")
    # Multi-threaded static library.
    set(UNIT_TEST_FRAMEWORK_LIB_PATTERN "${DISKANN_MSVC_PACKAGES}/boost_unit_test_framework-vc${MSVC_TOOLSET_VERSION}/lib/native/libboost_unit_test_framework-vc${MSVC_TOOLSET_VERSION}-mt-x64-*.lib")
    file(GLOB DISKANN_BOOST_UNIT_TEST_FRAMEWORK_LIB ${UNIT_TEST_FRAMEWORK_LIB_PATTERN})

    set(UNIT_TEST_FRAMEWORK_DLIB_PATTERN "${DISKANN_MSVC_PACKAGES}/boost_unit_test_framework-vc${MSVC_TOOLSET_VERSION}/lib/native/libboost_unit_test_framework-vc${MSVC_TOOLSET_VERSION}-mt-gd-x64-*.lib")
    file(GLOB DISKANN_BOOST_UNIT_TEST_FRAMEWORK_DLIB ${UNIT_TEST_FRAMEWORK_DLIB_PATTERN})

    if (EXISTS ${DISKANN_BOOST_INCLUDE} AND EXISTS ${DISKANN_BOOST_UNIT_TEST_FRAMEWORK_LIB} AND EXISTS ${DISKANN_BOOST_UNIT_TEST_FRAMEWORK_DLIB})
        set(Boost_FOUND ON)
        set(Boost_INCLUDE_DIR ${DISKANN_BOOST_INCLUDE})
        add_library(Boost::unit_test_framework STATIC IMPORTED)
        set_target_properties(Boost::unit_test_framework PROPERTIES IMPORTED_LOCATION_RELEASE "${DISKANN_BOOST_UNIT_TEST_FRAMEWORK_LIB}")
        set_target_properties(Boost::unit_test_framework PROPERTIES IMPORTED_LOCATION_DEBUG "${DISKANN_BOOST_UNIT_TEST_FRAMEWORK_DLIB}")
        message(STATUS "Falling back to using Boost from the nuget package")
    else()
        message(WARNING "Couldn't find Boost. Was looking for ${DISKANN_BOOST_INCLUDE} and ${UNIT_TEST_FRAMEWORK_LIB_PATTERN}")
    endif()
endif()

if (NOT Boost_FOUND)
    message(FATAL_ERROR "Couldn't find Boost dependency")
endif()


set(DISKANN_UNIT_TEST_SOURCES main.cpp distance_tests.cpp disk_vector_codec_tests.cpp index_write_parameters_builder_tests.cpp io_primitives_tests.cpp fbin_file_tests.cpp scratch_tests.cpp disk_index_e2e_tests.cpp assign_to_blocks_tests.cpp in_mem_graph_store_tests.cpp worker_io_context_tests.cpp)

# S3/MinIO tests.  Only built when curl is available (needed to verify MinIO
# readiness) and when the test source file is present.
find_program(CURL_EXECUTABLE curl)
if (CURL_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/s3_storage_backend_tests.cpp")
    list(APPEND DISKANN_UNIT_TEST_SOURCES s3_storage_backend_tests.cpp)
    message(STATUS "S3/MinIO unit tests enabled")
else()
    message(STATUS "S3/MinIO unit tests disabled (curl not found or source missing)")
endif()

add_executable(${PROJECT_NAME}_unit_tests ${DISKANN_SOURCES} ${DISKANN_UNIT_TEST_SOURCES})
target_link_libraries(${PROJECT_NAME}_unit_tests ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::unit_test_framework Boost::process faiss faiss_gpu_objs)

add_test(NAME ${PROJECT_NAME}_unit_tests COMMAND ${PROJECT_NAME}_unit_tests)

