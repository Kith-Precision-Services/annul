# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Dory 2.0 native bring-up (Tetractys track) & clean-room multimodal Catalyst server:
#   - annul_dory2_native_test        : Host-only arch / GDP / ELR-loop oracle tests
#   - annul_dory2_fitq2_codec_test   : FITQ2 (incl. T5p5) / Q8_0 / Q6_K codec & planner tests
#   - annul_dory2_natural_forms_test : Higher-Chain Natural-Form FITQ2 (Chlorophyll / Helix / CA)
#   - annul_dory2_media_ingest_test  : Multimodal ingest, PDF/FFmpeg & delimiter tests
#   - annul_dory2_mm_cache_test      : Epoch-fenced multimodal prefix cache tests
#   - annul_dory2_mm_encoder_test    : Pixtral / Gemma-4 / AST encoder & H=3072 tests
#   - annul_dory2_mm_server_test     : Dory 2.0 multimodal HTTP serving tests
#   - annul_dory2_serve              : Clean-room Catalyst-AQL (AMD /dev/kfd gfx1151/gfx1201),
#                                      Catalyst-CUDA (libcuda.so.1 via dlopen),
#                                      Catalyst-ZE (Intel Xe2 bmg-g31 via dlopen),
#                                      Catalyst-Metal (Apple Silicon Metal 3.1 UMA), or CPU
#                                      Dory 2.0 BF16 + Q8_0 + FITQ2 inference & multimodal HTTP server.

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

option(ANNUL_BUILD_DORY2_TESTS "Build Dory 2.0 native bring-up and multimodal tests" ON)
option(ANNUL_BUILD_DORY2_SERVE "Build annul_dory2_serve clean-room Dory 2.0 server" OFF)

find_package(Threads REQUIRED)

function(annul_add_dory2_test test_name src_rel)
  set(_src "${ANNUL_REPO_ROOT}/${src_rel}")
  if(NOT ANNUL_BUILD_DORY2_TESTS OR NOT EXISTS "${_src}" OR TARGET ${test_name})
    return()
  endif()
  add_executable(${test_name} "${_src}")
  target_include_directories(${test_name}
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(${test_name} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(TARGET annul_keel_gemma4)
    target_link_libraries(${test_name} PRIVATE annul_keel_gemma4)
  elseif(TARGET annul_keel_vellum)
    target_link_libraries(${test_name} PRIVATE annul_keel_vellum)
  endif()
  if(ARGN)
    target_link_libraries(${test_name} PRIVATE ${ARGN})
  endif()
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_CATALYST_ZE=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(${test_name} PRIVATE
      ANNUL_HAS_CATALYST_METAL=1
      ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
    if(TARGET annul_keel_vellum)
      target_link_libraries(${test_name} PRIVATE annul_keel_vellum)
    endif()
  endif()
  if(APPLE)
    find_library(ANNUL_DORY2_ACCELERATE Accelerate QUIET)
    if(ANNUL_DORY2_ACCELERATE)
      target_compile_definitions(${test_name} PRIVATE ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(${test_name} PRIVATE "${ANNUL_DORY2_ACCELERATE}")
    endif()
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(${test_name})
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${test_name} PRIVATE -UNDEBUG)
  endif()
  add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

annul_add_dory2_test(annul_dory2_native_test "keel/tests/dory2_native_test.cpp")
annul_add_dory2_test(annul_dory2_fitq2_codec_test "keel/tests/dory2_fitq2_codec_test.cpp")
annul_add_dory2_test(annul_dory2_natural_forms_test "keel/tests/dory2_natural_forms_test.cpp")
annul_add_dory2_test(annul_dory2_media_ingest_test "keel/tests/dory2_media_ingest_test.cpp")
annul_add_dory2_test(annul_dory2_mm_cache_test "keel/tests/dory2_mm_cache_test.cpp")
if(ANNUL_BUILD_DORY2_TESTS AND TARGET annul_dory2_mm_cache_test)
  set_tests_properties(annul_dory2_mm_cache_test PROPERTIES RUN_SERIAL TRUE)
endif()
annul_add_dory2_test(annul_dory2_mm_encoder_test "keel/tests/dory2_mm_encoder_test.cpp")
annul_add_dory2_test(annul_dory2_zero_token_determinists_test
  "serve/tests/dory2_zero_token_determinists_test.cpp")
annul_add_dory2_test(annul_dory2_unknown_trade_graph_test
  "serve/tests/dory2_unknown_trade_graph_test.cpp")
if(TARGET annul_serve_vellum_http)
  annul_add_dory2_test(annul_dory2_wave2_roofline_test
    "serve/tests/dory2_wave2_roofline_test.cpp"
    annul_serve_vellum_http)
  annul_add_dory2_test(annul_dory2_mm_server_test
    "serve/tests/dory2_mm_server_test.cpp"
    annul_serve_vellum_http)
  if(ANNUL_BUILD_DORY2_TESTS AND TARGET annul_dory2_wave2_roofline_test AND TARGET annul_dory2_mm_server_test)
    set_tests_properties(annul_dory2_wave2_roofline_test
      PROPERTIES RUN_SERIAL TRUE)
    # Split annul_dory2_mm_server_test across five serial CTest invocations so each slice stays
    # well under the 900s CPU-only runner timeout while exercising 100% of assertions.
    set_tests_properties(annul_dory2_mm_server_test PROPERTIES DISABLED TRUE)
    add_test(NAME annul_dory2_mm_server_test_core
      COMMAND annul_dory2_mm_server_test --filter core)
    add_test(NAME annul_dory2_mm_server_test_prefix_cache
      COMMAND annul_dory2_mm_server_test --filter prefix_cache)
    add_test(NAME annul_dory2_mm_server_test_organs
      COMMAND annul_dory2_mm_server_test --filter organs)
    add_test(NAME annul_dory2_mm_server_test_v3_a
      COMMAND annul_dory2_mm_server_test --filter v3_a)
    add_test(NAME annul_dory2_mm_server_test_v3_b
      COMMAND annul_dory2_mm_server_test --filter v3_b)
    set_tests_properties(
      annul_dory2_mm_server_test_core
      annul_dory2_mm_server_test_prefix_cache
      annul_dory2_mm_server_test_organs
      annul_dory2_mm_server_test_v3_a
      annul_dory2_mm_server_test_v3_b
      PROPERTIES RUN_SERIAL TRUE)
  endif()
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

if(ANNUL_BACKEND_CATALYST_METAL)
  annul_add_dory2_test(annul_dory2_metal_test "keel/tests/dory2_metal_test.cpp")
endif()

if((ANNUL_BACKEND_CATALYST_CUDA OR ANNUL_BACKEND_CATALYST_AQL OR ANNUL_BACKEND_CATALYST_ZE OR ANNUL_BACKEND_CATALYST_METAL OR ANNUL_BUILD_DORY2_SERVE)
   AND NOT TARGET annul_dory2_serve
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_dory2_serve.cpp")
  add_executable(annul_dory2_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_dory2_serve.cpp")
  target_include_directories(annul_dory2_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_CATALYST_ZE=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_dory2_serve PRIVATE
      ANNUL_HAS_CATALYST_METAL=1
      ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
  endif()
  target_link_libraries(annul_dory2_serve PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(TARGET annul_serve_vellum_http)
    target_link_libraries(annul_dory2_serve PRIVATE annul_serve_vellum_http)
  endif()
  if(TARGET annul_keel_gemma4)
    target_link_libraries(annul_dory2_serve PRIVATE annul_keel_gemma4)
  endif()
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_dory2_serve PRIVATE annul_keel_vellum)
  endif()
  if(TARGET PCRE2::8BIT)
    target_link_libraries(annul_dory2_serve PRIVATE PCRE2::8BIT)
  endif()
  if(TARGET annul_commit)
    target_link_libraries(annul_dory2_serve PRIVATE annul_commit)
  endif()
  if(APPLE)
    find_library(ANNUL_DORY2_ACCELERATE Accelerate QUIET)
    if(ANNUL_DORY2_ACCELERATE)
      target_compile_definitions(annul_dory2_serve PRIVATE ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(annul_dory2_serve PRIVATE "${ANNUL_DORY2_ACCELERATE}")
    endif()
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_dory2_serve)
  endif()
endif()
