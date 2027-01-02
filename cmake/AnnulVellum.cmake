# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Standalone clean-room Apache-2.0 CMake module for the Annul Vellum stack:
#   - annul_keel_vellum      : Native GGUF BPE v2 tokenizer + clean-room Keel headers
#   - annul_serve_vellum_http: Native HttpEdge + optional OpenSSL 3.0+ VellumHopVerifier
#   - annul_vellum_peer      : Clean-room frontend peer (tokenizer + prompt + parser +
#                              Inkling tool FSM + Apache-2.0 sampler + HttpEdge)
#   - annul_vellum_executor  : Clean-room VellumHipBackend executor (optional ROCm/HIP gfx1151)
#   - CTest targets          : All clean-room Wave 1..4 unit and integration suites
#
# Usage from a top-level CMakeLists.txt:
#   set(ANNUL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
#   include(cmake/AnnulVellum.cmake)

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

option(ANNUL_BACKEND_HIP "Enable ROCm/HIP gfx1151 device compilation for Vellum kernels" OFF)
option(ANNUL_BACKEND_CATALYST_AQL "Enable clean-room Catalyst-AQL direct /dev/kfd backend (zero HIP/HSA)" OFF)
option(ANNUL_BACKEND_CATALYST_CUDA "Enable clean-room Catalyst-CUDA direct libcuda.so.1 backend (zero cudart/cublas)" OFF)
option(ANNUL_BACKEND_CATALYST_ZE "Enable clean-room Catalyst-ZE direct libze_loader.so.1 backend (Intel Xe2 Battlemage)" OFF)
option(ANNUL_CUDA_KV_VMM "Enable CUDA driver virtual-memory backing for elastic global KV" OFF)
if(ANNUL_CUDA_KV_VMM)
  if(NOT ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_AQL)
    message(FATAL_ERROR "CUDA KV VMM requires the Catalyst-CUDA backend alone")
  endif()
  find_path(ANNUL_CUDA_DRIVER_INCLUDE cuda.h HINTS "$ENV{CUDA_HOME}/include" /usr/local/cuda/include REQUIRED)
endif()
option(ANNUL_BACKEND_CATALYST_METAL "Build clean-room Apple Silicon Catalyst-Metal backend" OFF)
option(ANNUL_ENABLE_CACHE_AUTH "Enable optional OpenSSL 3.0+ HMAC cache-namespace auth" OFF)
option(ANNUL_BUILD_VELLUM_PEER "Build annul_vellum_peer frontend executable when sources exist" ON)
option(ANNUL_BUILD_VELLUM_EXECUTOR "Build annul_vellum_executor backend executable when sources exist" ON)
option(ANNUL_BUILD_VELLUM_SERVE "Build annul_vellum_serve unified single-process Vellum/Inkwell server when sources exist" ON)
option(ANNUL_BUILD_HEARTH_SERVE "Build annul_hearth_serve unified Hearth server when sources exist" ON)
option(ANNUL_BUILD_NEMOCHONK_SERVE "Build annul_nemochonk_serve unified Mistral 5 Nano/Flash server when sources exist" ON)
option(ANNUL_BUILD_MUSE_SERVE "Build annul_muse_serve clean-room Muse Glimmer 1.5 server when sources exist" ON)
option(ANNUL_BUILD_TESTS "Build and register Annul Vellum CTest targets" ON)
option(ANNUL_ENABLE_SANITIZERS "Build Annul Vellum targets with ASan + UBSan" OFF)

set(ANNUL_HIP_ARCH "gfx1151" CACHE STRING "Target AMD GPU architecture for HIP builds")
set(ANNUL_WIDE_HEADERS_DIR
    "${ANNUL_REPO_ROOT}/serve/include/kps/serve/wide"
    CACHE PATH "Directory containing promoted Annul wide IPC/session headers")

find_package(Threads REQUIRED)

# Locate PCRE2 (8-bit library, BSD-3-Clause) via pkg-config or standard prefix search.
if(NOT TARGET PCRE2::8BIT)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(ANNUL_PCRE2 QUIET IMPORTED_TARGET libpcre2-8)
  endif()
  if(TARGET PkgConfig::ANNUL_PCRE2)
    add_library(PCRE2::8BIT ALIAS PkgConfig::ANNUL_PCRE2)
  else()
    find_path(ANNUL_PCRE2_INCLUDE_DIR NAMES pcre2.h)
    find_library(ANNUL_PCRE2_LIBRARY NAMES pcre2-8)
    if(NOT ANNUL_PCRE2_INCLUDE_DIR OR NOT ANNUL_PCRE2_LIBRARY)
      message(FATAL_ERROR "AnnulVellum requires the PCRE2 headers (pcre2.h and libpcre2-8). "
                          "Install them with: pcre2-devel on Fedora, libpcre2-dev on Debian and "
                          "Ubuntu, pcre2 in Homebrew. If PCRE2 lives somewhere else, point "
                          "CMAKE_PREFIX_PATH at it, or set ANNUL_PCRE2_INCLUDE_DIR and "
                          "ANNUL_PCRE2_LIBRARY directly.")
    endif()
    add_library(PCRE2::8BIT UNKNOWN IMPORTED)
    set_target_properties(PCRE2::8BIT PROPERTIES
      IMPORTED_LOCATION "${ANNUL_PCRE2_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${ANNUL_PCRE2_INCLUDE_DIR}")
  endif()
endif()

if(ANNUL_ENABLE_CACHE_AUTH)
  find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)
endif()

if(ANNUL_BACKEND_HIP AND NOT ANNUL_BACKEND_CATALYST_AQL)
  find_package(hip CONFIG QUIET)
endif()

if(ANNUL_BACKEND_CATALYST_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "ANNUL_BACKEND_CATALYST_METAL requires macOS / Apple Silicon")
  endif()
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  find_library(ANNUL_METAL_FRAMEWORK Metal REQUIRED)
  find_library(ANNUL_FOUNDATION_FRAMEWORK Foundation REQUIRED)
endif()

function(annul_apply_common_flags target_name)
  target_compile_features(${target_name} PUBLIC cxx_std_20)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${target_name} PRIVATE -Wall -Wextra)
    if(ANNUL_ENABLE_SANITIZERS)
      target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
    endif()
  endif()
endfunction()

# ---------------------------------------------------------------------------
# 0. Which commit this build is, asked anew at every build
# ---------------------------------------------------------------------------
if(NOT TARGET annul_commit)
  set(_annul_commit_cpp "${CMAKE_BINARY_DIR}/generated/annul_commit.cpp")
  add_custom_target(annul_commit_now
    COMMAND "${CMAKE_COMMAND}" "-DSRC=${ANNUL_REPO_ROOT}" "-DOUT=${_annul_commit_cpp}"
            -P "${ANNUL_REPO_ROOT}/cmake/AnnulCommit.cmake"
    BYPRODUCTS "${_annul_commit_cpp}"
    VERBATIM)
  add_library(annul_commit STATIC "${_annul_commit_cpp}")
  add_dependencies(annul_commit annul_commit_now)
  target_compile_features(annul_commit PUBLIC cxx_std_20)
  target_include_directories(annul_commit PUBLIC "${ANNUL_REPO_ROOT}/keel/include")
endif()

# ---------------------------------------------------------------------------
# 1. Core Clean-Room Keel Vellum Library (Tokenizer + Headers)
# ---------------------------------------------------------------------------
if(NOT TARGET annul_keel_vellum)
  set(_annul_keel_srcs "${ANNUL_REPO_ROOT}/keel/src/tokenizer.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL)
    list(APPEND _annul_keel_srcs "${ANNUL_REPO_ROOT}/keel/src/catalyst_metal_runtime.mm")
    set_source_files_properties(
      "${ANNUL_REPO_ROOT}/keel/src/catalyst_metal_runtime.mm"
      PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  endif()
  add_library(annul_keel_vellum STATIC ${_annul_keel_srcs})
  target_include_directories(annul_keel_vellum
    PUBLIC  "${ANNUL_REPO_ROOT}/keel/include"
    PRIVATE "${ANNUL_REPO_ROOT}/keel/src")
  target_link_libraries(annul_keel_vellum
    PUBLIC  annul_commit Threads::Threads
    PRIVATE PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_keel_vellum
      PUBLIC
        ANNUL_HAS_CATALYST_METAL=1
      PRIVATE
        ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
    target_link_libraries(annul_keel_vellum
      PUBLIC
        "${ANNUL_METAL_FRAMEWORK}"
        "${ANNUL_FOUNDATION_FRAMEWORK}")
  endif()
  annul_apply_common_flags(annul_keel_vellum)
endif()

# ---------------------------------------------------------------------------
# 2. Native Serve HTTP Edge + Optional OpenSSL 3.0+ Cache Auth
# ---------------------------------------------------------------------------
if(NOT TARGET annul_serve_vellum_http AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/http_edge.cpp")
  set(_annul_http_srcs "${ANNUL_REPO_ROOT}/serve/src/http_edge.cpp")
  foreach(_extra_src serve_slots.cpp edge_workers.cpp batch_pack.cpp)
    if(EXISTS "${ANNUL_REPO_ROOT}/serve/src/${_extra_src}")
      list(APPEND _annul_http_srcs "${ANNUL_REPO_ROOT}/serve/src/${_extra_src}")
    endif()
  endforeach()
  if(ANNUL_ENABLE_CACHE_AUTH)
    list(APPEND _annul_http_srcs "${ANNUL_REPO_ROOT}/serve/src/vellum_hop_identity.cpp")
  endif()
  add_library(annul_serve_vellum_http STATIC ${_annul_http_srcs})
  target_include_directories(annul_serve_vellum_http
    PUBLIC
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_serve_vellum_http
    PUBLIC annul_keel_vellum Threads::Threads)
  if(ANNUL_ENABLE_CACHE_AUTH)
    target_link_libraries(annul_serve_vellum_http PUBLIC OpenSSL::Crypto)
    target_compile_definitions(annul_serve_vellum_http PUBLIC ANNUL_WIDE_SIGNED_SCOPE=1)
  endif()
  annul_apply_common_flags(annul_serve_vellum_http)
endif()

# ---------------------------------------------------------------------------
# 3. Clean-Room Vellum Frontend Peer (annul_vellum_peer)
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_VELLUM_PEER
   AND NOT TARGET annul_vellum_peer
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_peer.cpp"
   AND EXISTS "${ANNUL_WIDE_HEADERS_DIR}/mini_wide_http_once.hpp")
  add_executable(annul_vellum_peer
    "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_peer.cpp"
    "${ANNUL_WIDE_HEADERS_DIR}/mini_wide_http_once.cpp")
  target_include_directories(annul_vellum_peer
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_WIDE_HEADERS_DIR}")
  target_link_libraries(annul_vellum_peer
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  annul_apply_common_flags(annul_vellum_peer)
endif()

# ---------------------------------------------------------------------------
# 4. Clean-Room Vellum Backend Executor (annul_vellum_executor)
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_VELLUM_EXECUTOR
   AND NOT TARGET annul_vellum_executor
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_executor.cpp")
  add_executable(annul_vellum_executor
    "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_executor.cpp")
  target_include_directories(annul_vellum_executor
    PRIVATE "${ANNUL_REPO_ROOT}/serve/include")
  if(EXISTS "${ANNUL_WIDE_HEADERS_DIR}")
    target_include_directories(annul_vellum_executor PRIVATE "${ANNUL_WIDE_HEADERS_DIR}")
  endif()
  target_link_libraries(annul_vellum_executor
    PRIVATE annul_keel_vellum Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_vellum_executor PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_vellum_executor PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_vellum_executor PRIVATE ANNUL_HAS_CATALYST_ZE=1)
    target_link_libraries(annul_vellum_executor PRIVATE ${CMAKE_DL_LIBS})
    if(ANNUL_CUDA_KV_VMM)
      target_include_directories(annul_vellum_executor PRIVATE ${ANNUL_CUDA_DRIVER_INCLUDE})
      target_compile_definitions(annul_vellum_executor PRIVATE ANNUL_CUDA_KV_VMM=1)
    endif()
    target_link_libraries(annul_vellum_executor PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_vellum_executor PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  elseif(ANNUL_BACKEND_HIP AND TARGET hip::host)
    target_link_libraries(annul_vellum_executor PRIVATE hip::host)
    target_compile_definitions(annul_vellum_executor PRIVATE __HIP_PLATFORM_AMD__=1)
    set_property(TARGET annul_vellum_executor PROPERTY HIP_ARCHITECTURES "${ANNUL_HIP_ARCH}")
  endif()
  annul_apply_common_flags(annul_vellum_executor)
endif()

# ---------------------------------------------------------------------------
# 4A. Clean-Room Unified Single-Process Vellum/Inkwell Server (annul_vellum_serve)
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_VELLUM_SERVE
   AND NOT TARGET annul_vellum_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_serve.cpp")
  add_executable(annul_vellum_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_vellum_serve.cpp")
  target_include_directories(annul_vellum_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_vellum_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_vellum_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_vellum_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_vellum_serve PRIVATE ANNUL_HAS_CATALYST_ZE=1)
    target_link_libraries(annul_vellum_serve PRIVATE ${CMAKE_DL_LIBS})
    if(ANNUL_CUDA_KV_VMM)
      target_include_directories(annul_vellum_serve PRIVATE ${ANNUL_CUDA_DRIVER_INCLUDE})
      target_compile_definitions(annul_vellum_serve PRIVATE ANNUL_CUDA_KV_VMM=1)
    endif()
    target_link_libraries(annul_vellum_serve PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_vellum_serve PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  elseif(ANNUL_BACKEND_HIP AND TARGET hip::host)
    target_link_libraries(annul_vellum_serve PRIVATE hip::host)
    target_compile_definitions(annul_vellum_serve PRIVATE __HIP_PLATFORM_AMD__=1)
    set_property(TARGET annul_vellum_serve PROPERTY HIP_ARCHITECTURES "${ANNUL_HIP_ARCH}")
  endif()
  annul_apply_common_flags(annul_vellum_serve)
endif()

# ---------------------------------------------------------------------------
# 4B. Clean-Room Unified Hearth Server (annul_hearth_serve)
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_HEARTH_SERVE
   AND NOT TARGET annul_hearth_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_hearth_serve.cpp")
  add_executable(annul_hearth_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_hearth_serve.cpp")
  target_include_directories(annul_hearth_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_hearth_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_hearth_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_hearth_serve PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_apply_common_flags(annul_hearth_serve)
endif()

# ---------------------------------------------------------------------------
# 4C. Clean-Room Unified Mistral 5 Nano/Flash ("NemoChonk") Server
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_NEMOCHONK_SERVE
   AND NOT TARGET annul_nemochonk_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_nemochonk_serve.cpp")
  add_executable(annul_nemochonk_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_nemochonk_serve.cpp")
  target_include_directories(annul_nemochonk_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_nemochonk_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_nemochonk_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_nemochonk_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_nemochonk_serve PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_nemochonk_serve PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_apply_common_flags(annul_nemochonk_serve)
endif()

if(ANNUL_BUILD_NEMOCHONK_SERVE
   AND NOT TARGET annul_nemochonk_mtp_cache
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_nemochonk_mtp_cache.cpp")
  add_executable(annul_nemochonk_mtp_cache
    "${ANNUL_REPO_ROOT}/serve/src/annul_nemochonk_mtp_cache.cpp")
  target_include_directories(annul_nemochonk_mtp_cache
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_nemochonk_mtp_cache
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_nemochonk_mtp_cache PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_nemochonk_mtp_cache PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_nemochonk_mtp_cache PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_nemochonk_mtp_cache PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_apply_common_flags(annul_nemochonk_mtp_cache)
endif()

# ---------------------------------------------------------------------------
# 4D. Clean-Room Unified Muse Glimmer 1.5 Server
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_MUSE_SERVE
   AND NOT TARGET annul_muse_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_muse_serve.cpp")
  add_executable(annul_muse_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_muse_serve.cpp")
  target_include_directories(annul_muse_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_muse_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_muse_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_muse_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_muse_serve PRIVATE ANNUL_HAS_CATALYST_ZE=1)
    target_link_libraries(annul_muse_serve PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_muse_serve PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_apply_common_flags(annul_muse_serve)
endif()

if(ANNUL_BUILD_MUSE_SERVE
   AND (ANNUL_BACKEND_CATALYST_AQL OR ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_ZE OR ANNUL_BACKEND_CATALYST_METAL)
   AND NOT TARGET annul_muse_solospec_cache
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_muse_solospec_cache.cpp")
  add_executable(annul_muse_solospec_cache
    "${ANNUL_REPO_ROOT}/serve/src/annul_muse_solospec_cache.cpp")
  target_include_directories(annul_muse_solospec_cache
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_muse_solospec_cache
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_muse_solospec_cache PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_muse_solospec_cache PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_muse_solospec_cache PRIVATE ANNUL_HAS_CATALYST_ZE=1)
    target_link_libraries(annul_muse_solospec_cache PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_muse_solospec_cache PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_apply_common_flags(annul_muse_solospec_cache)
endif()

if(ANNUL_BUILD_MUSE_SERVE
   AND NOT TARGET annul_ferry_hub
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_ferry_hub.cpp")
  add_executable(annul_ferry_hub
    "${ANNUL_REPO_ROOT}/serve/src/annul_ferry_hub.cpp")
  target_include_directories(annul_ferry_hub
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_ferry_hub
    PRIVATE
      Threads::Threads)
  annul_apply_common_flags(annul_ferry_hub)
endif()

# ---------------------------------------------------------------------------
# 5. Clean-Room Wave 1..4 CTest Unit & Integration Suites
# ---------------------------------------------------------------------------
function(annul_add_vellum_test test_name src_rel)
  set(_src "${ANNUL_REPO_ROOT}/${src_rel}")
  if(NOT EXISTS "${_src}" OR TARGET ${test_name})
    return()
  endif()
  add_executable(${test_name} "${_src}")
  target_include_directories(${test_name}
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(${test_name}
    PRIVATE annul_keel_vellum Threads::Threads)
  if(ARGN)
    target_link_libraries(${test_name} PRIVATE ${ARGN})
  endif()
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_ZE=1)
    target_link_libraries(${test_name} PRIVATE ${CMAKE_DL_LIBS})
    target_link_libraries(${test_name} PRIVATE ${CMAKE_DL_LIBS})
  endif()
  annul_apply_common_flags(${test_name})
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # Keep assert() live in test executables regardless of Release/RelWithDebInfo -DNDEBUG.
    target_compile_options(${test_name} PRIVATE -UNDEBUG)
  endif()
  add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

if(ANNUL_BUILD_TESTS)
  enable_testing()

  # Wave 1A: Deterministic Serve Vellum prompt renderer & O(N) streaming parser
  add_test(NAME annul_commit_test
    COMMAND "${CMAKE_COMMAND}" "-DDIR=${CMAKE_BINARY_DIR}/annul_commit_test" -P "${ANNUL_REPO_ROOT}/cmake/AnnulCommitTest.cmake")

  annul_add_vellum_test(annul_vellum_prompt_parser_test
    "serve/tests/vellum_prompt_parser_test.cpp")

  # Wave 1B: Keel BPE v2 (Inkling2) + Inkling Tool FSM + Clean-Room Apache-2.0 Sampler
  annul_add_vellum_test(annul_tokenizer_inkling2_test
    "keel/tests/tokenizer_inkling2_test.cpp")
  annul_add_vellum_test(annul_native_vellum_sampler_test
    "keel/tests/native_vellum_sampler_test.cpp")
  annul_add_vellum_test(annul_native_tool_grammar_test
    "keel/tests/native_tool_grammar_test.cpp")

  # Wave 1C: Algorithmic E8 lattice quantization & VellumHipBackend ABI
  annul_add_vellum_test(annul_e8_lattice_quant_test
    "keel/tests/e8_lattice_quant_test.cpp")

  # Clean-room zero-upcode FWHT-TurboQuant 4-bit & 8-bit KV compression
  annul_add_vellum_test(annul_turboquant_kv_test
    "keel/tests/turboquant_kv_test.cpp")

  # Wave 2B: Coherent UMA slab arena, 64-tok FP16 paged KV, ShortConv pool & graph cache
  annul_add_vellum_test(annul_vellum_hip_arena_test
    "keel/tests/vellum_hip_arena_test.cpp")

  # Wave 2C: Dense BF16/Q8_0 linear, co-issued K/V, Top-8 router & Mix-a IQ2_S/IQ3_S/MXFP4 MoE
  annul_add_vellum_test(annul_vellum_hip_gemm_moe_test
    "keel/tests/vellum_hip_gemm_moe_test.cpp")

  # Wave 11: Zero-overhead 16B-aligned SOA repack & fdot2 parity for Inkwell IQ2_XXS/IQ2_S MoE
  annul_add_vellum_test(annul_inkwell_moe_soa_fdot2_test
    "keel/tests/inkwell_moe_soa_fdot2_test.cpp")

  # Wave 12: Raw inline Q8_0 hardware sdot4 + exact-BF16 fused W_o+ShortConv4 decode kernels
  annul_add_vellum_test(annul_inkwell_q8_raw_fast_test
    "keel/tests/inkwell_q8_raw_fast_test.cpp")

  # Wave 3A: Inkling-2-Mini loop controller, AttnRes, ShortConv4, QRKV & softcap unembed
  annul_add_vellum_test(annul_vellum_hip_ops_test
    "keel/tests/vellum_hip_ops_test.cpp")

  # Wave 3B: Self-contained Wave32 WMMA SWA + Global Split-KV RelPos FlashAttn-2
  annul_add_vellum_test(annul_vellum_hip_attention_test
    "keel/tests/vellum_hip_attention_test.cpp")

  # Wave 3C: Clean-room batched multi-owner DSpark Block-8 Markov drafter
  annul_add_vellum_test(annul_vellum_hip_dspark_test
    "keel/tests/vellum_hip_dspark_test.cpp")

  # Clean-room SoloSpec speculative decoding (LoRA adapter, block-shared MoE, carry, LiteTree, tree verify)
  annul_add_vellum_test(annul_vellum_solospec_test
    "keel/tests/vellum_solospec_test.cpp")

  # Wave 4A: Clean-room GGUF v3 mmap reader & Mix-a / DSpark weight binder
  annul_add_vellum_test(annul_vellum_gguf_loader_test
    "keel/tests/vellum_gguf_loader_test.cpp")

  # Catalyst-AQL clean-room KFD UAPI, ELF64/MsgPack loader, and pre-baked ring tests
  annul_add_vellum_test(annul_catalyst_aql_runtime_test
    "keel/tests/catalyst_aql_runtime_test.cpp")
  annul_add_vellum_test(annul_catalyst_cuda_wsl2_test
    "keel/tests/catalyst_cuda_wsl2_test.cpp")
  target_link_libraries(annul_catalyst_cuda_wsl2_test PRIVATE ${CMAKE_DL_LIBS})
  annul_add_vellum_test(annul_catalyst_ze_runtime_test
    "keel/tests/catalyst_ze_runtime_test.cpp")
  target_link_libraries(annul_catalyst_ze_runtime_test PRIVATE ${CMAKE_DL_LIBS})

  # Catalyst-Metal clean-room Apple Silicon runtime, UMA slab, burst & simdgroup tests
  if(ANNUL_BACKEND_CATALYST_METAL)
    annul_add_vellum_test(annul_catalyst_metal_runtime_test
      "keel/tests/catalyst_metal_runtime_test.cpp")
  endif()

  # Wave 4B: Concrete VellumHipEngine end-to-end test (auto-enabled when present)
  annul_add_vellum_test(annul_vellum_hip_engine_test
    "keel/tests/vellum_hip_engine_test.cpp")

  # Hearth (gpt-oss-120b) clean-room Catalyst-AQL + TQ4 + Harmony server suites
  annul_add_vellum_test(annul_hearth_gguf_loader_test
    "keel/tests/hearth_gguf_loader_test.cpp")
  annul_add_vellum_test(annul_hearth_aql_engine_test
    "keel/tests/hearth_aql_engine_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_hearth_aql_engine_test)
    target_compile_definitions(annul_hearth_aql_engine_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  # NemoChonk (Mistral 5 Nano / Flash) clean-room hybrid GDP + DSA + MXFP4 MoE + MTP test
  annul_add_vellum_test(annul_nemochonk_engine_test
    "keel/tests/nemochonk_engine_test.cpp")
  if(ANNUL_BACKEND_CATALYST_CUDA AND TARGET annul_nemochonk_engine_test)
    target_compile_definitions(annul_nemochonk_engine_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_nemochonk_engine_test PRIVATE ${CMAKE_DL_LIBS})
  elseif(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_nemochonk_engine_test)
    target_compile_definitions(annul_nemochonk_engine_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  # Muse Glimmer 1.5 clean-room SWA+Full GQA-16 + MXFP4 + Elastic Multi-Slot test
  annul_add_vellum_test(annul_muse_engine_test
    "keel/tests/muse_engine_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_engine_test)
    target_compile_definitions(annul_muse_engine_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_add_vellum_test(annul_muse_offload_test
    "keel/tests/muse_offload_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_offload_test)
    target_compile_definitions(annul_muse_offload_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_add_vellum_test(annul_muse_blendq_test
    "keel/tests/muse_blendq_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_blendq_test)
    target_compile_definitions(annul_muse_blendq_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_add_vellum_test(annul_muse_loop_early_exit_test
    "keel/tests/muse_loop_early_exit_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_loop_early_exit_test)
    target_compile_definitions(annul_muse_loop_early_exit_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  # The pipeline coordinator is compiled with any GPU backend; the rehearsal itself never opens a GPU.
  if(ANNUL_BACKEND_CATALYST_METAL OR ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_ZE)
    annul_add_vellum_test(annul_muse_pp_ring_test
      "keel/tests/muse_pp_ring_test.cpp")
    if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_pp_ring_test)
      target_compile_definitions(annul_muse_pp_ring_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
    endif()
  endif()
  annul_add_vellum_test(annul_muse_fitq2_test
    "keel/tests/muse_fitq2_test.cpp")
  annul_add_vellum_test(annul_muse_pp_plan_test
    "keel/tests/muse_pp_plan_test.cpp")
  annul_add_vellum_test(annul_kernel_bench_plan_test
    "tools/kernel_bench/plan_test.cpp")
  annul_add_vellum_test(annul_muse_pp_ipc_test
    "keel/tests/muse_pp_ipc_test.cpp")
  annul_add_vellum_test(annul_muse_ferry_test
    "keel/tests/muse_ferry_test.cpp")
  annul_add_vellum_test(annul_muse_drafter_lag_test
    "keel/tests/muse_drafter_lag_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_drafter_lag_test)
    target_compile_definitions(annul_muse_drafter_lag_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  annul_add_vellum_test(annul_muse_soft_draft_cpu_test
    "keel/tests/muse_soft_draft_cpu_test.cpp")
  annul_add_vellum_test(annul_muse_lm_head_shortlist_test
    "keel/tests/muse_lm_head_shortlist_test.cpp")
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_lm_head_shortlist_test)
    target_compile_definitions(annul_muse_lm_head_shortlist_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  if(TARGET annul_serve_vellum_http)
    # What a message says is only ever words: one test, built over each serve's own renderer
    foreach(_mind muse nano vellum)
      set(_test annul_text_stays_text_${_mind}_test)
      annul_add_vellum_test(${_test}
        "serve/tests/text_stays_text_test.cpp"
        annul_serve_vellum_http PCRE2::8BIT)
      string(TOUPPER ${_mind} _mind_upper)
      target_compile_definitions(${_test} PRIVATE TEXT_STAYS_TEXT_${_mind_upper}=1)
      if(ANNUL_BACKEND_CATALYST_METAL)
        target_compile_definitions(${_test} PRIVATE ANNUL_HAS_CATALYST_METAL=1)
      endif()
    endforeach()
    annul_add_vellum_test(annul_hearth_server_test
      "serve/tests/hearth_server_test.cpp"
      annul_serve_vellum_http)
    annul_add_vellum_test(annul_vellum_server_test
      "serve/tests/vellum_server_test.cpp"
      annul_serve_vellum_http)
    # Full HTTP server / thread-pool tests contend on loopback sockets and CPU
    # timers under parallel CTest (-j4) on small CI runners; serialize them.
    set_tests_properties(annul_hearth_server_test annul_vellum_server_test
      PROPERTIES RUN_SERIAL TRUE)
    annul_add_vellum_test(annul_wide_admission_test
      "serve/tests/wide_admission_test.cpp"
      annul_serve_vellum_http)
    if(ANNUL_ENABLE_CACHE_AUTH)
      annul_add_vellum_test(annul_vellum_hop_identity_test
        "serve/tests/vellum_hop_identity_test.cpp"
        annul_serve_vellum_http)
    endif()
    annul_add_vellum_test(annul_peer_reset_watch_test
      "serve/tests/peer_reset_watch_test.cpp"
      annul_serve_vellum_http)
    # What Muse writes to a tool is what reaches it: the parser alone, no model and no card
    annul_add_vellum_test(annul_muse_calls_test
      "serve/tests/muse_calls_test.cpp"
      annul_serve_vellum_http)
    # The page Muse reads: her maker's form to the letter, the welcome, a file there and back, the day a page keeps
    annul_add_vellum_test(annul_muse_frame_test
      "serve/tests/muse_frame_test.cpp"
      annul_serve_vellum_http)
    if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_frame_test)
      target_compile_definitions(annul_muse_frame_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
    endif()
    annul_add_vellum_test(annul_muse_tools_draft_test
      "serve/tests/muse_tools_draft_test.cpp"
      annul_serve_vellum_http)
    if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_tools_draft_test)
      target_compile_definitions(annul_muse_tools_draft_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
    endif()
    # The Nano serve's own scheduler over the engine test's tiny model
    annul_add_vellum_test(annul_nemochonk_serve_test
      "serve/tests/nemochonk_serve_test.cpp"
      annul_serve_vellum_http PCRE2::8BIT)
    if(ANNUL_BACKEND_CATALYST_CUDA AND TARGET annul_nemochonk_serve_test)
      target_compile_definitions(annul_nemochonk_serve_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
      target_link_libraries(annul_nemochonk_serve_test PRIVATE ${CMAKE_DL_LIBS})
    elseif(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_nemochonk_serve_test)
      target_compile_definitions(annul_nemochonk_serve_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
    endif()
    annul_add_vellum_test(annul_muse_serve_test
      "serve/tests/muse_serve_test.cpp"
      annul_serve_vellum_http PCRE2::8BIT)
    if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_muse_serve_test)
      target_compile_definitions(annul_muse_serve_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
    endif()
    # These need a loaded GPU seat, so build them only when a Catalyst GPU backend is enabled.
    if(ANNUL_BACKEND_CATALYST_AQL OR ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_ZE OR ANNUL_BACKEND_CATALYST_METAL)
      foreach(_seat_tool twin_walk visit_curve)
        add_executable(annul_muse_${_seat_tool} "${ANNUL_REPO_ROOT}/serve/tests/muse_${_seat_tool}.cpp")
        target_link_libraries(annul_muse_${_seat_tool} PRIVATE annul_serve_vellum_http PCRE2::8BIT)
        foreach(_backend AQL CUDA ZE METAL)
          if(ANNUL_BACKEND_CATALYST_${_backend})
            target_compile_definitions(annul_muse_${_seat_tool} PRIVATE ANNUL_HAS_CATALYST_${_backend}=1)
          endif()
        endforeach()
      endforeach()
    endif()
  endif()

  # Wave 2A & 4C: Frontend peer smoke + full-stack loopback tests (when wide headers present)
  if(EXISTS "${ANNUL_WIDE_HEADERS_DIR}/mini_wide_http_once.hpp")
    if(EXISTS "${ANNUL_REPO_ROOT}/serve/tests/annul_vellum_peer_smoke_test.cpp"
       AND NOT TARGET annul_vellum_peer_smoke_test)
      add_executable(annul_vellum_peer_smoke_test
        "${ANNUL_REPO_ROOT}/serve/tests/annul_vellum_peer_smoke_test.cpp"
        "${ANNUL_WIDE_HEADERS_DIR}/mini_wide_http_once.cpp")
      target_include_directories(annul_vellum_peer_smoke_test
        PRIVATE
          "${ANNUL_REPO_ROOT}/serve/include"
          "${ANNUL_WIDE_HEADERS_DIR}")
      target_link_libraries(annul_vellum_peer_smoke_test
        PRIVATE annul_serve_vellum_http annul_keel_vellum Threads::Threads)
      annul_apply_common_flags(annul_vellum_peer_smoke_test)
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(annul_vellum_peer_smoke_test PRIVATE -UNDEBUG)
      endif()
      add_test(NAME annul_vellum_peer_smoke_test COMMAND annul_vellum_peer_smoke_test)
    endif()
    if(EXISTS "${ANNUL_REPO_ROOT}/serve/tests/annul_vellum_fullstack_test.cpp"
       AND NOT TARGET annul_vellum_fullstack_test)
      add_executable(annul_vellum_fullstack_test
        "${ANNUL_REPO_ROOT}/serve/tests/annul_vellum_fullstack_test.cpp")
      target_include_directories(annul_vellum_fullstack_test
        PRIVATE
          "${ANNUL_REPO_ROOT}/serve/include"
          "${ANNUL_WIDE_HEADERS_DIR}")
      target_link_libraries(annul_vellum_fullstack_test
        PRIVATE annul_keel_vellum Threads::Threads)
      annul_apply_common_flags(annul_vellum_fullstack_test)
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(annul_vellum_fullstack_test PRIVATE -UNDEBUG)
      endif()
      add_test(NAME annul_vellum_fullstack_test COMMAND annul_vellum_fullstack_test)
      set_tests_properties(annul_vellum_fullstack_test PROPERTIES RUN_SERIAL TRUE)
    endif()
  endif()
endif()
