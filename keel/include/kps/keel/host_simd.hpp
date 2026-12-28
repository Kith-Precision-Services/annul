// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Which vector instructions the host code of a translation unit was compiled for. The fast host
// kernels are chosen when they are compiled, so a build without the flags silently runs the slow
// ones; saying it in /health makes that visible.
#pragma once

#include <string_view>

namespace kps::keel {

// Per translation unit on purpose: a library may have been built with other flags than its user.
namespace {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
constexpr std::string_view kHostSimd = "avx512";
#elif defined(__AVX2__) && defined(__FMA__)
constexpr std::string_view kHostSimd = "avx2";
#elif defined(__ARM_NEON) || defined(__aarch64__)
constexpr std::string_view kHostSimd = "neon";
#else
constexpr std::string_view kHostSimd = "baseline";
#endif
}  // namespace

// What `keel` itself was built for (defined in the runtime's own source).
[[nodiscard]] std::string_view keel_host_simd() noexcept;

// False when this build needs instructions that the processor does not have.
[[nodiscard]] inline bool host_simd_supported() noexcept {
#if defined(__x86_64__) && defined(__GNUC__)
#if defined(__AVX512F__)
  if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl")) return false;
#endif
#if defined(__AVX2__)
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return false;
#endif
#endif
  return true;
}

}  // namespace kps::keel
