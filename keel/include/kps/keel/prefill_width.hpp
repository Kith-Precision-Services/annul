// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// How wide a prefill bite is: every Annul serve's one rule, and the two widths a serve carries.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kps::keel {

// A bite is 512 rows wherever memory is a card's own and elastic KV wants every spare byte.
inline constexpr int32_t kDefaultMaxBatch = 512;
// On a large unified-memory host the weights are already in host memory, so a wider bite costs
// scratch and nothing else, and it hands the MoE GEMM enough rows per expert to fill its tiles.
inline constexpr int32_t kAutoUmaMaxBatch = 2048;
// "Large" is read live from the host's own available memory, before any weights are loaded.
inline constexpr size_t kAutoUmaMinHostAvailBytes = 40ull << 30;

// The engine's bite. A discrete card keeps 512 however big its host: its VRAM is not the host's
// memory, and the rows above 512 would come out of the elastic KV band instead of out of RAM.
// Only ever raises what was asked for, so an explicit --max-batch always stands.
[[nodiscard]] constexpr int32_t resolve_auto_max_batch(
    int32_t requested_max_batch,
    bool auto_uma,
    bool is_discrete_gpu,
    size_t host_avail_ram_bytes) noexcept {
  if (auto_uma && !is_discrete_gpu && host_avail_ram_bytes >= kAutoUmaMinHostAvailBytes) {
    return std::max<int32_t>(requested_max_batch, kAutoUmaMaxBatch);
  }
  return requested_max_batch;
}

// A serve that takes its prompt in bites of its own carries a second width beside the engine's, and
// that second one is what the scheduler actually hands the engine. Raising only the engine's bite
// leaves such a serve reading at its old width, so the one rule has to reach both: a width nobody
// asked for follows the engine's, and a width a caller asked for stands, each held to what the
// engine can take in one pass.
[[nodiscard]] constexpr int32_t resolve_prefill_chunk(
    int32_t requested_chunk,
    bool chunk_set,
    int32_t resolved_max_batch) noexcept {
  const int32_t wanted = chunk_set ? requested_chunk : std::max(requested_chunk, resolved_max_batch);
  return std::min(wanted, resolved_max_batch);
}

}  // namespace kps::keel
