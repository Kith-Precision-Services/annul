# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Clean-room Apache-2.0 CMake module for the Annul Gemma-4 Multimodal & Text stack:
#   - annul_keel_gemma4              : Core Gemma-4 headers + optional Vulkan/CUDA backend objects
#   - annul_gemma4_text_parity_test  : M2 text trunk, dual loader, multi-block TQ KV & parity suite
#   - annul_gemma4_mm_encoder_test   : M3 vision/audio encoder & preprocessor tests (EXISTS-guarded)
#   - annul_gemma4_mm_cache_test     : M3 multimodal prefix cache & cancel/rollback tests (EXISTS-guarded)
#   - annul_nano_serve               : M4 multimodal /decide & /advise HTTP server (EXISTS-guarded)
#   - annul_nano_mm_server_test      : M4 server end-to-end tests (EXISTS-guarded)

include_guard(GLOBAL)

if(NOT DEFINED ANNUL_REPO_ROOT)
  get_filename_component(ANNUL_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
endif()

option(ANNUL_BUILD_GEMMA4_SERVE "Build annul_nano_serve multimodal server when sources exist" ON)

# ---------------------------------------------------------------------------
# 1. Core Gemma-4 Library Target (annul_keel_gemma4)
# ---------------------------------------------------------------------------
if(NOT TARGET annul_keel_gemma4)
  set(_annul_gemma4_srcs "")
  set(_annul_gemma4_gen_inc_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan")

  # Optional Vulkan compute backend (RDNA4 / cross-vendor GPU) when provided by M4.
  if(ANNUL_BACKEND_VULKAN AND EXISTS "${ANNUL_REPO_ROOT}/keel/src/vulkan/gemma4_vulkan.cpp")
    list(APPEND _annul_gemma4_srcs "${ANNUL_REPO_ROOT}/keel/src/vulkan/gemma4_vulkan.cpp")
    file(GLOB _gemma4_comp_shaders CONFIGURE_DEPENDS
         "${ANNUL_REPO_ROOT}/keel/src/vulkan/*.comp")
    file(GLOB _gemma4_comp_includes CONFIGURE_DEPENDS
         "${ANNUL_REPO_ROOT}/keel/src/vulkan/*.glsl")
    if(_gemma4_comp_shaders)
      find_program(ANNUL_GLSLANG_VALIDATOR glslangValidator REQUIRED)
      find_package(Python3 REQUIRED COMPONENTS Interpreter)
      file(MAKE_DIRECTORY "${_annul_gemma4_gen_inc_dir}")
      set(_gemma4_generated_incs "")
      foreach(_comp IN LISTS _gemma4_comp_shaders)
        get_filename_component(_cname "${_comp}" NAME_WE)
        set(_spv_tmp "${_annul_gemma4_gen_inc_dir}/${_cname}.spv")
        set(_inc_out "${_annul_gemma4_gen_inc_dir}/${_cname}.inc")
        add_custom_command(
          OUTPUT "${_inc_out}"
          COMMAND "${ANNUL_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 "${_comp}" -o "${_spv_tmp}"
          COMMAND "${Python3_EXECUTABLE}" -c
                  "import pathlib, struct, sys; data = pathlib.Path(sys.argv[1]).read_bytes(); words = struct.unpack(f'<{len(data)//4}I', data); lines = ['// SPDX-License-Identifier: Apache-2.0', f'static const uint32_t kGemma4Spv_{sys.argv[3]}[] = {{'] + [', '.join(f'0x{w:08x}u' for w in words[i:i+8]) + ',' for i in range(0, len(words), 8)] + ['};']; pathlib.Path(sys.argv[2]).write_text('\\n'.join(lines) + '\\n'); pathlib.Path(sys.argv[1]).unlink(missing_ok=True)"
                  "${_spv_tmp}" "${_inc_out}" "${_cname}"
          DEPENDS "${_comp}" ${_gemma4_comp_includes}
          COMMENT "Compiling Gemma-4 Vulkan compute shader ${_cname}.comp -> ${_cname}.inc"
          VERBATIM)
        list(APPEND _gemma4_generated_incs "${_inc_out}")
      endforeach()
      add_custom_target(annul_gemma4_vulkan_shaders DEPENDS ${_gemma4_generated_incs})
    endif()
  endif()

  if(_annul_gemma4_srcs)
    add_library(annul_keel_gemma4 STATIC ${_annul_gemma4_srcs})
    target_include_directories(annul_keel_gemma4
      PUBLIC
        "${ANNUL_REPO_ROOT}/keel/include"
        "${_annul_gemma4_gen_inc_dir}")
    target_link_libraries(annul_keel_gemma4
      PUBLIC annul_keel_vellum Threads::Threads)
    if(ANNUL_BACKEND_VULKAN)
      target_compile_definitions(annul_keel_gemma4 PUBLIC ANNUL_HAS_GEMMA4_VULKAN=1)
      find_package(Vulkan QUIET)
      if(TARGET Vulkan::Vulkan)
        target_link_libraries(annul_keel_gemma4 PUBLIC Vulkan::Vulkan)
      endif()
      if(TARGET annul_gemma4_vulkan_shaders)
        add_dependencies(annul_keel_gemma4 annul_gemma4_vulkan_shaders)
      endif()
    endif()
    if(COMMAND annul_apply_common_flags)
      annul_apply_common_flags(annul_keel_gemma4)
    endif()
    set(_annul_gemma4_cuda_vis PUBLIC)
  else()
    add_library(annul_keel_gemma4 INTERFACE)
    target_include_directories(annul_keel_gemma4
      INTERFACE "${ANNUL_REPO_ROOT}/keel/include")
    target_link_libraries(annul_keel_gemma4
      INTERFACE annul_keel_vellum Threads::Threads)
    set(_annul_gemma4_cuda_vis INTERFACE)
  endif()

  if(ANNUL_BACKEND_CATALYST_CUDA AND EXISTS "${ANNUL_REPO_ROOT}/keel/src/catalyst_gemma4_kernels.cu")
    target_compile_definitions(annul_keel_gemma4 ${_annul_gemma4_cuda_vis} ANNUL_HAS_CATALYST_CUDA=1)
    target_link_libraries(annul_keel_gemma4 ${_annul_gemma4_cuda_vis} ${CMAKE_DL_LIBS})
  endif()

  if(APPLE)
    find_library(ANNUL_ACCELERATE_FRAMEWORK Accelerate QUIET)
    if(ANNUL_ACCELERATE_FRAMEWORK)
      target_compile_definitions(annul_keel_gemma4 ${_annul_gemma4_cuda_vis} ANNUL_HAS_ACCELERATE=1)
      target_link_libraries(annul_keel_gemma4 ${_annul_gemma4_cuda_vis} "${ANNUL_ACCELERATE_FRAMEWORK}")
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# 2. Clean-Room Multimodal Server (annul_nano_serve, M4 EXISTS-guarded)
# ---------------------------------------------------------------------------
if(ANNUL_BUILD_GEMMA4_SERVE
   AND NOT TARGET annul_nano_serve
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_nano_serve.cpp")
  add_executable(annul_nano_serve
    "${ANNUL_REPO_ROOT}/serve/src/annul_nano_serve.cpp")
  target_include_directories(annul_nano_serve
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_nano_serve
    PRIVATE
      annul_serve_vellum_http
      annul_keel_gemma4
      annul_keel_vellum
      Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_nano_serve PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_nano_serve)
  endif()
endif()
# Offline MLP calibration capture tool (EXISTS-guarded, not installed)
if(ANNUL_BUILD_GEMMA4_SERVE
   AND NOT TARGET annul_nano_mlp_capture
   AND TARGET annul_serve_vellum_http
   AND EXISTS "${ANNUL_REPO_ROOT}/serve/src/annul_nano_mlp_capture.cpp")
  add_executable(annul_nano_mlp_capture
    "${ANNUL_REPO_ROOT}/serve/src/annul_nano_mlp_capture.cpp")
  target_include_directories(annul_nano_mlp_capture
    PRIVATE
      "${ANNUL_REPO_ROOT}/serve/include"
      "${ANNUL_REPO_ROOT}/keel/include")
  target_link_libraries(annul_nano_mlp_capture
    PRIVATE
      annul_serve_vellum_http
      annul_keel_gemma4
      annul_keel_vellum
      Threads::Threads)
  if(ANNUL_BACKEND_CATALYST_METAL)
    target_compile_definitions(annul_nano_mlp_capture PRIVATE ANNUL_HAS_CATALYST_METAL=1)
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(annul_nano_mlp_capture)
  endif()
endif()

# ---------------------------------------------------------------------------
# 3. Gemma-4 CTest Targets (M2, M3, M4 EXISTS-guarded)
# ---------------------------------------------------------------------------
function(annul_add_gemma4_test test_name src_rel)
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
    PRIVATE
      annul_keel_gemma4
      annul_keel_vellum
      Threads::Threads)
  if(ARGN)
    target_link_libraries(${test_name} PRIVATE ${ARGN})
  endif()
  if(COMMAND annul_apply_common_flags)
    annul_apply_common_flags(${test_name})
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${test_name} PRIVATE -UNDEBUG)
  endif()
  add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

if(ANNUL_BUILD_TESTS)
  enable_testing()

  # M2: Gemma-4 arch config, dual loader, multi-block TQ KV & text trunk parity
  annul_add_gemma4_test(annul_gemma4_text_parity_test
    "keel/tests/gemma4_text_parity_test.cpp")
  if(TARGET annul_gemma4_text_parity_test)
    add_test(NAME annul_gemma4_live_model_parity_test
             COMMAND annul_gemma4_text_parity_test --live-only)
    set_tests_properties(annul_gemma4_live_model_parity_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  # Prompts of waiting callers in one pass: bounds and gathering
  annul_add_gemma4_test(annul_gemma4_packed_pass_test
    "keel/tests/gemma4_packed_pass_test.cpp")

  # M3: Clean-room Vision & Audio encoders + preprocessor tests
  annul_add_gemma4_test(annul_gemma4_mm_encoder_test
    "keel/tests/gemma4_mm_encoder_test.cpp")

  # M3: Multimodal prefix cache & cancel/rollback tests
  annul_add_gemma4_test(annul_gemma4_mm_cache_test
    "keel/tests/gemma4_mm_cache_test.cpp")

  # M3+: Multimodal media ingest (Image, Audio, Video+Audio, PDF) & planner tests
  annul_add_gemma4_test(annul_gemma4_media_ingest_test
    "keel/tests/gemma4_media_ingest_test.cpp")

  # Pure C++20 AST audio-event tagger sidecar tests
  annul_add_gemma4_test(annul_ast_audio_tagger_test
    "serve/tests/ast_audio_tagger_test.cpp")

  # M4: Multimodal /decide & /advise HTTP server tests
  if(TARGET annul_serve_vellum_http)
    annul_add_gemma4_test(annul_nano_mm_server_test
      "serve/tests/nano_mm_server_test.cpp"
      annul_serve_vellum_http)
  endif()
endif()
