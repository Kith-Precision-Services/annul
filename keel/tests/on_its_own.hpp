// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Tests that open a card, each in a process of its own.
#pragma once

#include <cassert>
#include <cstdio>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace kps::keel::muse_test {

// A process may open an AMD card once, so there each engine runs in a child of its own.
template <typename Fn>
void run_isolated(Fn&& fn) {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
  fn();
#endif
}

// The same for a whole test, where a red one does not keep the next from running: it is counted, and all_tests_ran() says so.
inline int g_red_tests = 0;
template <typename Fn>
void on_its_own(Fn&& fn) {
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // what passed before a red line is still said
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return;
  ++g_red_tests;
  std::printf("[RED] the test above did not end well (status %d)\n", status);
#else
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  fn();
#endif
}
[[nodiscard]] inline int all_tests_ran() {
  if (g_red_tests > 0) std::printf("%d RED\n", g_red_tests);
  return g_red_tests > 0 ? 1 : 0;
}

}  // namespace kps::keel::muse_test
