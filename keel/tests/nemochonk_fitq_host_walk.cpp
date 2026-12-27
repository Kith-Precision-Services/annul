// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The CPU reference engine for nemochonk_fitq_folder_test: the same class built without a backend,
// under its own name so both can live in one program.
#undef ANNUL_HAS_CATALYST_METAL
#undef ANNUL_HAS_CATALYST_AQL
#define NemoChonkAqlEngine NemoChonkHostReferenceEngine
#include "kps/keel/nemochonk_aql_engine.hpp"

#include "nemochonk_fitq_walk.hpp"

namespace kps::keel::nemochonk_test {

std::vector<WalkStep> host_walk(const std::string& folder, std::string& err) {
  NemoChonkInitOptions opts{};
  opts.max_ctx = 512;
  opts.max_batch = 128;
  opts.max_slots = 3;
  opts.kv_quant = tq_kv::VellumKvQuantMode::FP16;
  return walk<NemoChonkHostReferenceEngine>(folder, opts, err);
}

}  // namespace kps::keel::nemochonk_test
