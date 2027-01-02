# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Clean-room Apache-2.0 CMake module for Biweave v0.2.0 Shared Multimodal Trunk tests.

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_qwen4_vision_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_qwen4_vision_test.cpp")
  add_executable(annul_biweave_qwen4_vision_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_qwen4_vision_test.cpp")
  target_include_directories(annul_biweave_qwen4_vision_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_qwen4_vision_test
    PRIVATE Threads::Threads)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_qwen4_vision_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_qwen4_vision_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_qwen4_vision_test COMMAND annul_biweave_qwen4_vision_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_media_ingest_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_media_ingest_test.cpp")
  add_executable(annul_biweave_media_ingest_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_media_ingest_test.cpp")
  target_include_directories(annul_biweave_media_ingest_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_media_ingest_test
    PRIVATE Threads::Threads)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_media_ingest_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_media_ingest_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_media_ingest_test COMMAND annul_biweave_media_ingest_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_engine_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_engine_wiring_test.cpp")
  add_executable(annul_biweave_engine_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_engine_wiring_test.cpp")
  target_include_directories(annul_biweave_engine_wiring_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include" "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(annul_biweave_engine_wiring_test
    PRIVATE Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_engine_wiring_test PRIVATE annul_keel_vellum)
    target_compile_definitions(annul_biweave_engine_wiring_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_engine_wiring_test PRIVATE annul_keel_vellum ${CMAKE_DL_LIBS})
    target_compile_definitions(annul_biweave_engine_wiring_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_engine_wiring_test PRIVATE annul_keel_vellum ${CMAKE_DL_LIBS})
    target_compile_definitions(annul_biweave_engine_wiring_test PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_engine_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_engine_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_engine_wiring_test COMMAND annul_biweave_engine_wiring_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_qwen3_audio_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_qwen3_audio_test.cpp")
  add_executable(annul_biweave_qwen3_audio_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_qwen3_audio_test.cpp")
  target_include_directories(annul_biweave_qwen3_audio_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_qwen3_audio_test
    PRIVATE Threads::Threads)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_qwen3_audio_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_qwen3_audio_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_qwen3_audio_test COMMAND annul_biweave_qwen3_audio_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_audio_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_audio_wiring_test.cpp")
  add_executable(annul_biweave_audio_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_audio_wiring_test.cpp")
  target_include_directories(annul_biweave_audio_wiring_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include" "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(annul_biweave_audio_wiring_test
    PRIVATE Threads::Threads)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_audio_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_audio_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_audio_wiring_test COMMAND annul_biweave_audio_wiring_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_dory2_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_dory2_wiring_test.cpp")
  add_executable(annul_biweave_dory2_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_dory2_wiring_test.cpp")
  target_include_directories(annul_biweave_dory2_wiring_test
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_dory2_wiring_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_dory2_wiring_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_biweave_dory2_wiring_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_dory2_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_dory2_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_dory2_wiring_test COMMAND annul_biweave_dory2_wiring_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_tetractys_determinists_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_tetractys_determinists_test.cpp")
  add_executable(annul_biweave_tetractys_determinists_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_tetractys_determinists_test.cpp")
  target_include_directories(annul_biweave_tetractys_determinists_test
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_tetractys_determinists_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_tetractys_determinists_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_tetractys_determinists_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_tetractys_determinists_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_tetractys_determinists_test COMMAND annul_biweave_tetractys_determinists_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_tts_sidecar_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_tts_sidecar_test.cpp")
  add_executable(annul_biweave_tts_sidecar_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_tts_sidecar_test.cpp")
  target_include_directories(annul_biweave_tts_sidecar_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_tts_sidecar_test
    PRIVATE Threads::Threads)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_tts_sidecar_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_tts_sidecar_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_tts_sidecar_test COMMAND annul_biweave_tts_sidecar_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_hearth_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_hearth_wiring_test.cpp")
  add_executable(annul_biweave_hearth_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_hearth_wiring_test.cpp")
  target_include_directories(annul_biweave_hearth_wiring_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include" "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_hearth_wiring_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_hearth_wiring_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_hearth_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_hearth_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_hearth_wiring_test COMMAND annul_biweave_hearth_wiring_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_nemochonk_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_nemochonk_wiring_test.cpp")
  add_executable(annul_biweave_nemochonk_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_nemochonk_wiring_test.cpp")
  target_include_directories(annul_biweave_nemochonk_wiring_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include" "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_nemochonk_wiring_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_nemochonk_wiring_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_nemochonk_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_nemochonk_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_nemochonk_wiring_test COMMAND annul_biweave_nemochonk_wiring_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_q8_runtime_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_q8_runtime_test.cpp")
  add_executable(annul_biweave_q8_runtime_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_q8_runtime_test.cpp")
  target_include_directories(annul_biweave_q8_runtime_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_q8_runtime_test
    PRIVATE Threads::Threads)
  if(APPLE)
    find_library(ANNUL_BIWEAVE_ACCELERATE Accelerate QUIET)
    if(ANNUL_BIWEAVE_ACCELERATE)
      target_compile_definitions(annul_biweave_q8_runtime_test PRIVATE ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(annul_biweave_q8_runtime_test PRIVATE "${ANNUL_BIWEAVE_ACCELERATE}")
    endif()
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_q8_runtime_test PRIVATE annul_keel_vellum)
    target_compile_definitions(annul_biweave_q8_runtime_test
      PRIVATE
        ANNUL_HAS_CATALYST_METAL=1
        ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_q8_runtime_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_q8_runtime_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_q8_runtime_test COMMAND annul_biweave_q8_runtime_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_zero_cpu_gpu_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_zero_cpu_gpu_test.cpp")
  add_executable(annul_biweave_zero_cpu_gpu_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_zero_cpu_gpu_test.cpp")
  target_include_directories(annul_biweave_zero_cpu_gpu_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_biweave_zero_cpu_gpu_test
    PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(APPLE)
    find_library(ANNUL_BIWEAVE_ACCELERATE Accelerate QUIET)
    if(ANNUL_BIWEAVE_ACCELERATE)
      target_compile_definitions(annul_biweave_zero_cpu_gpu_test PRIVATE ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(annul_biweave_zero_cpu_gpu_test PRIVATE "${ANNUL_BIWEAVE_ACCELERATE}")
    endif()
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_zero_cpu_gpu_test PRIVATE annul_keel_vellum)
    target_compile_definitions(annul_biweave_zero_cpu_gpu_test
      PRIVATE
        ANNUL_HAS_CATALYST_METAL=1
        ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
  elseif(ANNUL_BACKEND_CATALYST_CUDA AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_zero_cpu_gpu_test PRIVATE annul_keel_vellum)
    target_compile_definitions(annul_biweave_zero_cpu_gpu_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_zero_cpu_gpu_test PRIVATE annul_keel_vellum)
    target_compile_definitions(annul_biweave_zero_cpu_gpu_test PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_zero_cpu_gpu_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_zero_cpu_gpu_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_zero_cpu_gpu_test COMMAND annul_biweave_zero_cpu_gpu_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_dory2_voice_loop_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_dory2_voice_loop_test.cpp")
  add_executable(annul_biweave_dory2_voice_loop_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_dory2_voice_loop_test.cpp")
  target_include_directories(annul_biweave_dory2_voice_loop_test
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_serve_vellum_http AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_dory2_voice_loop_test
      PRIVATE annul_serve_vellum_http annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  elseif(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_dory2_voice_loop_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_dory2_voice_loop_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_dory2_voice_loop_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_dory2_voice_loop_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_dory2_voice_loop_test COMMAND annul_biweave_dory2_voice_loop_test)
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_house_wiring_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_house_wiring_test.cpp")
  add_executable(annul_biweave_house_wiring_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_house_wiring_test.cpp")
  target_include_directories(annul_biweave_house_wiring_test
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  if(TARGET annul_serve_vellum_http AND TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_house_wiring_test
      PRIVATE annul_serve_vellum_http annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  elseif(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_house_wiring_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_house_wiring_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(ANNUL_BACKEND_CATALYST_METAL AND TARGET annul_keel_vellum)
    target_compile_definitions(annul_biweave_house_wiring_test PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  elseif(ANNUL_BACKEND_CATALYST_CUDA AND TARGET annul_keel_vellum)
    target_compile_definitions(annul_biweave_house_wiring_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL AND TARGET annul_keel_vellum)
    target_compile_definitions(annul_biweave_house_wiring_test PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_house_wiring_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_house_wiring_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_house_wiring_test COMMAND annul_biweave_house_wiring_test)
endif()

# Shared BLAS / threading link helper for Biweave Q8/FITQ2 packers & tests
function(_annul_biweave_link_blas target_name)
  target_link_libraries(${target_name} PRIVATE Threads::Threads)
  if(APPLE)
    find_library(ANNUL_BIWEAVE_ACCELERATE Accelerate QUIET)
    if(ANNUL_BIWEAVE_ACCELERATE)
      target_compile_definitions(${target_name} PRIVATE ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(${target_name} PRIVATE "${ANNUL_BIWEAVE_ACCELERATE}")
    endif()
  else()
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
endfunction()

if(NOT TARGET annul_biweave_tts_fitq2_pack
   AND EXISTS "${ANNUL_REPO_ROOT}/tools/biweave_tts_fitq2_pack.cpp")
  add_executable(annul_biweave_tts_fitq2_pack
    "${ANNUL_REPO_ROOT}/tools/biweave_tts_fitq2_pack.cpp")
  target_include_directories(annul_biweave_tts_fitq2_pack
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  _annul_biweave_link_blas(annul_biweave_tts_fitq2_pack)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_tts_fitq2_pack)
  endif()
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_tts_pack_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_tts_pack_test.cpp")
  add_executable(annul_biweave_tts_pack_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_tts_pack_test.cpp")
  target_include_directories(annul_biweave_tts_pack_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  _annul_biweave_link_blas(annul_biweave_tts_pack_test)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_tts_pack_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_tts_pack_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_tts_pack_test COMMAND annul_biweave_tts_pack_test)
endif()

if(NOT TARGET annul_biweave_fitq2_pack
   AND EXISTS "${ANNUL_REPO_ROOT}/tools/biweave_fitq2_pack.cpp")
  add_executable(annul_biweave_fitq2_pack
    "${ANNUL_REPO_ROOT}/tools/biweave_fitq2_pack.cpp")
  target_include_directories(annul_biweave_fitq2_pack
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  _annul_biweave_link_blas(annul_biweave_fitq2_pack)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_fitq2_pack)
  endif()
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_fitq2_pack_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_fitq2_pack_test.cpp")
  add_executable(annul_biweave_fitq2_pack_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_fitq2_pack_test.cpp")
  target_include_directories(annul_biweave_fitq2_pack_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  _annul_biweave_link_blas(annul_biweave_fitq2_pack_test)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_fitq2_pack_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_fitq2_pack_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_fitq2_pack_test COMMAND annul_biweave_fitq2_pack_test)
endif()

if(NOT TARGET annul_biweave_serve
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_biweave_serve.cpp"
   AND TARGET annul_serve_vellum_http
   AND TARGET annul_keel_vellum)
  add_executable(annul_biweave_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_biweave_serve.cpp")
  target_include_directories(annul_biweave_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/keel/include"
      "${ANNUL_REPO_ROOT}/serve/include")
  target_link_libraries(annul_biweave_serve
    PRIVATE annul_serve_vellum_http annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_biweave_serve
      PRIVATE
        ANNUL_HAS_CATALYST_METAL=1
        ANNUL_CATALYST_METAL_DEFAULT_DIR="${ANNUL_REPO_ROOT}/keel/src/metal")
  elseif(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_biweave_serve PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_biweave_serve PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_biweave_serve PRIVATE ANNUL_HAS_CATALYST_ZE=1)
  endif()
  _annul_biweave_link_blas(annul_biweave_serve)
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_serve)
  endif()
endif()

if(ANNUL_BUILD_TESTS
   AND NOT TARGET annul_biweave_voice_gpu_test
   AND EXISTS "${ANNUL_REPO_ROOT}/keel/tests/biweave_voice_gpu_test.cpp")
  add_executable(annul_biweave_voice_gpu_test
    "${ANNUL_REPO_ROOT}/keel/tests/biweave_voice_gpu_test.cpp")
  target_include_directories(annul_biweave_voice_gpu_test
    PRIVATE "${ANNUL_REPO_ROOT}/keel/include")
  if(TARGET annul_keel_vellum)
    target_link_libraries(annul_biweave_voice_gpu_test
      PRIVATE annul_keel_vellum Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(annul_biweave_voice_gpu_test
      PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  if(ANNUL_BACKEND_CATALYST_CUDA)
    target_compile_definitions(annul_biweave_voice_gpu_test PRIVATE ANNUL_HAS_CATALYST_CUDA=1)
  elseif(ANNUL_BACKEND_CATALYST_AQL)
    target_compile_definitions(annul_biweave_voice_gpu_test PRIVATE ANNUL_HAS_CATALYST_AQL=1)
  elseif(ANNUL_BACKEND_CATALYST_ZE)
    target_compile_definitions(annul_biweave_voice_gpu_test PRIVATE ANNUL_HAS_CATALYST_ZE=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_biweave_voice_gpu_test)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(annul_biweave_voice_gpu_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME annul_biweave_voice_gpu_test COMMAND annul_biweave_voice_gpu_test)
endif()
