# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Clean-room Apache-2.0 CMake module for the unified bidirectional encoder stack:
#   - annul_encoder_serve       : /v1/embeddings (dense + SPLADE) & /v1/rerank HTTP server
#   - annul_encoder_parity_test : Synthetic BERT/SPLADE/ModernBERT + optional live CPU-vs-AQL parity

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

option(ANNUL_BUILD_ENCODER_SERVE "Build annul_encoder_serve unified encoder server" ON)

if(ANNUL_BUILD_ENCODER_SERVE
   AND NOT TARGET annul_encoder_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_encoder_serve.cpp")
  add_executable(annul_encoder_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_encoder_serve.cpp")
  target_include_directories(annul_encoder_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_encoder_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_vellum
      Threads::Threads
      PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_encoder_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_encoder_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_encoder_serve PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_encoder_serve)
  endif()
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_encoder_parity_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/encoder_parity_test.cpp")
  add_executable(annul_encoder_parity_test
    "${ANNUL_REPO_ROOT}/keel/tests/encoder_parity_test.cpp")
  target_include_directories(annul_encoder_parity_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include" "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(annul_encoder_parity_test
    PRIVATE annul_keel_vellum annul_serve_vellum_http Threads::Threads PCRE2::8BIT)
  if(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_encoder_parity_test PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_encoder_parity_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_encoder_parity_test PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_encoder_parity_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_encoder_parity_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_encoder_parity_test COMMAND annul_encoder_parity_test)
endif()
