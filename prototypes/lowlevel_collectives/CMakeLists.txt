# Copyright (c) 2026 Anshuman Agrawal
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

cmake_minimum_required(VERSION 3.20)
project(hpx_collectives_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(HPX REQUIRED)
find_package(MPI COMPONENTS CXX)

add_executable(lowlevel_bench bench/lowlevel_bench.cpp)
target_include_directories(lowlevel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lowlevel_bench PRIVATE HPX::hpx HPX::wrap_main)

if(MPI_CXX_FOUND)
    target_link_libraries(lowlevel_bench PRIVATE MPI::MPI_CXX)
    target_compile_definitions(lowlevel_bench PRIVATE LOWLEVEL_HAVE_MPI=1)

    add_executable(mpi_floor bench/mpi_floor.cpp)
    target_link_libraries(mpi_floor PRIVATE MPI::MPI_CXX)
endif()
