# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Dory 2.0 native bring-up (Tetractys track) & clean-room Catalyst server:
#   - annul_dory2_native_test : Host-only arch / GDP / ELR-loop oracle tests
#   - annul_dory2_serve       : Clean-room Catalyst-AQL (AMD /dev/kfd gfx1151) or
#                               Catalyst-CUDA (libcuda.so.1 via dlopen)
#                               Dory 2.0 BF16 + Q8_0 + FITQ2 inference engine &
#                               HTTP server. Links only Threads::Threads, dl, PCRE2
#                               (ZERO ROCm/HIP libs, ZERO libcudart, ZERO libcublas).

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

option(ANNUL_BUILD_DORY2_TESTS "Build Dory 2.0 native bring-up tests" ON)
option(ANNUL_BUILD_DORY2_SERVE "Build annul_dory2_serve clean-room Dory 2.0 server" OFF)

find_package(Threads REQUIRED)

if(ANNUL_BUILD_DORY2_TESTS AND NOT TARGET annul_dory2_native_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/dory2_native_test.cpp")
  add_executable(annul_dory2_native_test
    "${ANNUL_REPO_ROOT}/keel/tests/dory2_native_test.cpp")
  target_include_directories(annul_dory2_native_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_dory2_native_test PRIVATE Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_dory2_native_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_dory2_native_test COMMAND annul_dory2_native_test)
endif()

if(ANNUL_BUILD_DORY2_TESTS AND NOT TARGET annul_dory2_fitq2_codec_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/dory2_fitq2_codec_test.cpp")
  add_executable(annul_dory2_fitq2_codec_test
    "${ANNUL_REPO_ROOT}/keel/tests/dory2_fitq2_codec_test.cpp")
  target_include_directories(annul_dory2_fitq2_codec_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_dory2_fitq2_codec_test PRIVATE Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_dory2_fitq2_codec_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_dory2_fitq2_codec_test COMMAND annul_dory2_fitq2_codec_test)
endif()

if(ANNUL_BUILD_DORY2_TESTS AND NOT TARGET annul_dory2_natural_forms_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/dory2_natural_forms_test.cpp")
  add_executable(annul_dory2_natural_forms_test
    "${ANNUL_REPO_ROOT}/keel/tests/dory2_natural_forms_test.cpp")
  target_include_directories(annul_dory2_natural_forms_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_dory2_natural_forms_test PRIVATE Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_dory2_natural_forms_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_dory2_natural_forms_test COMMAND annul_dory2_natural_forms_test)
endif()

if(ANNUL_BUILD_DORY2_TESTS AND NOT TARGET annul_dory2_prefix_batch_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/dory2_prefix_batch_test.cpp")
  add_executable(annul_dory2_prefix_batch_test
    "${ANNUL_REPO_ROOT}/keel/tests/dory2_prefix_batch_test.cpp")
  target_include_directories(annul_dory2_prefix_batch_test
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_dory2_prefix_batch_test PRIVATE Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_dory2_prefix_batch_test PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  endif()
  add_test(NAME annul_dory2_prefix_batch_test COMMAND annul_dory2_prefix_batch_test)
endif()

if((ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_AQL OR ANNUL_BACKEND_CATALYST_ZE OR ANNUL_BUILD_DORY2_SERVE)
   AND NOT TARGET annul_dory2_serve
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_dory2_serve.cpp")
  add_executable(annul_dory2_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_dory2_serve.cpp")
  target_include_directories(annul_dory2_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  if(ANNUL_BACKEND_CATALYST_ZE AND NOT ANNUL_BACKEND_CATALYST_CUDA AND NOT ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_ZE=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL AND NOT ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  else()
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  endif()
  if(TARGET annul_serve_vellum_http AND TARGET annul_keel_vellum)
    target_link_libraries(annul_dory2_serve
      PRIVATE
        annul_serve_vellum_http
        annul_keel_vellum
        Threads::Threads
        ${CMAKE_DL_LIBS}
        PCRE2::8BIT)
  else()
    target_link_libraries(annul_dory2_serve
      PRIVATE
        Threads::Threads
        ${CMAKE_DL_LIBS})
  endif()
  if(TARGET annul_commit)
    target_link_libraries(annul_dory2_serve PRIVATE annul_commit)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_dory2_serve)
  endif()
endif()
