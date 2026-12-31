# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors

cmake_minimum_required(VERSION 3.20)
project(annul VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ANNUL_BACKEND_HIP "Build native Annul ROCm/HIP backend (AMD gfx1151+)" OFF)
option(ANNUL_BACKEND_MLX "Enable Apple Silicon MLX serving integration tests" OFF)
option(ANNUL_BACKEND_VULKAN "Build native Annul Vulkan compute backend" OFF)
option(ANNUL_BUILD_CATALYST "Build optional Catalyst Vulkan observation layer" OFF)
option(ANNUL_ENABLE_CACHE_AUTH "Enable optional OpenSSL 3.0+ HMAC cache-namespace auth" OFF)

if(ANNUL_ENABLE_CACHE_AUTH)
  find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)
endif()

enable_testing()

set(ANNUL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulVellum.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulVellum.cmake")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulGemma4.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulGemma4.cmake")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulEncoder.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulEncoder.cmake")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulDory2.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulDory2.cmake")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulBiweave.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulBiweave.cmake")
endif()

if(ANNUL_BACKEND_MLX AND APPLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/mlx/test_annul_vellum_mlx_tape.py")
    add_test(
      NAME annul_catalyst_mlx_tape
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/mlx/test_annul_vellum_mlx_tape.py")
  endif()
endif()

if(ANNUL_BUILD_CATALYST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/vulkan/CMakeLists.txt")
  add_subdirectory(catalyst/vulkan)
endif()
