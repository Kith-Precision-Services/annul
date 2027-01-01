// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Muse Glimmer 1.5 CLI, Benchmark & OpenAI HTTP Server.
// Supports Catalyst-AQL (AMD direct /dev/kfd), Catalyst-CUDA (NVIDIA direct libcuda.so.1),
// Catalyst-Metal (Apple Silicon MSL 3.1), DFlash-2 speculative decoding, real incremental
// SSE streaming, tool calling, elastic demand-backed 1M-context KV bands, and SWA-safe prefix reuse.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/muse_glimmer_engine.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/dory2_voice_http.hpp"
#include "kps/serve/muse_word_check.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/idle_reclaim.hpp"
#include "kps/serve/muse_frame.hpp"
#include "kps/serve/inkwell_prompt_index.hpp"
#include "kps/serve/ngram_map_pool.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/read_share_ledger.hpp"
#include "kps/serve/slot_choice.hpp"
#include "kps/serve/spelled_call.hpp"
#include "kps/serve/suffix_automaton.hpp"
#include "kps/serve/thinking_answer_room.hpp"
#include "kps/serve/tool_name_trie.hpp"
#include "kps/serve/tool_value.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

using kps::keel::muse_kv::is_oom_error;

[[nodiscard]] inline auto lanes_before(const kps::keel::MuseGlimmerEngine& engine, std::vector<int32_t> lanes) {
  return kps::keel::muse_kv::LanesBefore([&engine](int32_t lane) { return engine.slot_pos(lane); }, std::move(lanes));
}

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_stop_requested{false};
std::atomic<uint64_t> g_completion_seq{1};

void on_signal(int) noexcept {
  g_stop_requested.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

// How long a match must be before its words go ahead of the drafter's. On AMD a short copy step costs as much as a
// drafted one, so only long matches pay; on Intel it costs less (47 against 58 ms) and 32 was slower. CUDA: not measured.
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
inline constexpr int32_t kLeastMatchWords = 32;
#else
inline constexpr int32_t kLeastMatchWords = 3;
#endif

struct CliOptions {
  std::string model_dir;
  std::string assistant_dir;
  std::string vision_model_path;
  std::string biweave_vision_trunk_path;
  std::string biweave_vision_proj_path;
  std::string biweave_audio_trunk_path;
  std::string biweave_audio_proj_path;
  std::string ast_model_dir;
  bool disable_ast_auto_discover{false};
  bool grounded_vision_facts{false};
  bool grounded_audio_facts{false};
  bool user_set_grounded_vis{false};
  bool user_set_grounded_aud{false};
  std::string biweave_tts_url;
  kps::keel::biweave_tts::BiweaveTtsBackend biweave_tts_backend{
      kps::keel::biweave_tts::BiweaveTtsBackend::Qwen3Tts12Hz};
  int32_t biweave_tts_timeout_ms{15000};
  std::string biweave_tts_default_voice;
  std::string biweave_hidden_to_talker_path;
  std::string media_root;
  int32_t vision_max_tokens{1024};
  bool vision_offload_host{false};
  std::string solospec_adapter_path;
  std::string solospec_litetree_path;
  int32_t solospec_block{0};
  int32_t solospec_verify{0};
  int32_t solospec_max_batch{32};
  bool solospec_tree{true};
  int32_t solospec_carry{-1};  // -1 = auto (on for full 52L adapter), 0 = off, 1 = on
  int32_t solospec_carry_budget{0};  // 0 = auto (16 when V_nodes <= 4, else 32)
  bool ink_tree_mass{true};
  bool ink_prompt_reuse{false};
  int32_t ink_prompt_max_verify{kps::serve::InkwellPromptIndex::kMaxLinearWidth};
  int32_t ngram_map_k_mode{-1};  // -1 = auto (on when --ink-prompt-reuse), 0 = off, 1 = on
  int32_t ngram_min_words{kLeastMatchWords};
  int32_t ink_min_words{kLeastMatchWords};
  int32_t stream_alive_s{0};          // a comment line in a stream that has said nothing for so long, 0: none
  kps::serve::ReadOrder read_order{kps::serve::ReadOrder::turns};
  bool solospec_entropy_gate{false};
  bool solospec_adaptive_b4{false};
  bool use_graphs{true};
  bool bench_profile{false};
  std::string pack_mxfp4_dir;
  std::string pack_had128s4_dir;
  int32_t dflash_draft{15};
  static constexpr int32_t kDFlashTreeNodesAuto = -1;
  int32_t dflash_tree_nodes{64};
  [[nodiscard]] bool dflash_tree_auto() const noexcept { return dflash_tree_nodes == kDFlashTreeNodesAuto; }
  [[nodiscard]] int32_t dflash_tree_max_nodes() const noexcept {
    return dflash_tree_auto() ? 32 : dflash_tree_nodes;
  }
  bool dflash_sam_hybrid{true};
  int32_t dflash_swa_window{0};
  int32_t dflash_draft_block{0};
  kps::keel::tq_kv::VellumKvQuantMode dflash_kv_quant{kps::keel::tq_kv::VellumKvQuantMode::FP16};
  std::string assistant_fitq2_gguf_path;
  int32_t solospec_tree_nodes{64};
  bool coupled_gumbel{true};
  bool mixed_tree = false;
  int32_t verify_bucket{0};
  int32_t spec_min_verify_nodes{0};  // 0 = auto (2); 2..64 explicit floor
  int32_t pp_spec_max_conc{-1};      // -1 = auto (0 / uncapped on PP); 1..128 explicit cap
  std::string hsaco_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8146};
  std::string alias{"muse-glimmer-1.5"};
  int32_t ctx{131072};
  int32_t max_batch{512};
  bool max_batch_set{false};
  int32_t slots{4};
  bool slots_set{false};
  int32_t slot_idle_ttl_s{kps::keel::kDefaultSlotIdleTtlS};
  int32_t slot_idle_default_s{0};  // the time of a call that names none, 0: all of slot_idle_ttl_s
  int32_t swa_ring_cap{0};
  int64_t kv_pool_tokens{0};
  bool kv_pool_tokens_set{false};
  int32_t min_free_ram_mib{8192};
  int32_t max_active_decode{0};
  int32_t min_active_decode{1};
  double min_slot_tps{10.0};
  double read_floor_tps{-1.0};  // <0: follow min_slot_tps when >0, else 10.0 tok/s promise; 0: uncapped (0.90)
  int32_t prefill_layer_groups{1};  // 1 = monolithic (default); 2..52 = resumable layer-group yield slices (non-PP)
  // Measuring only: run the old step-counted read brake so both arms can be walked on one
  // binary in one sitting. Not a second path we keep — delete with the old brake.
  bool ration_legacy_steps{false};
  std::string keep_bf16_o_proj;
  std::vector<kps::keel::MuseRuntimeLoraSpec> runtime_loras;
  int32_t device_ordinal{0};
  std::string ze_pci_bdf;
  std::vector<std::string> pp_devices;
  std::vector<int32_t> pp_layers;
  bool pp_chain_step{true};
  bool pp_ride_reads{true};
  int32_t pp_ring_read_words{2048};
  bool pp_ring_guests{false};
  bool pp_ring_travel{false};
  bool pp_ring_overtake{false};
  int32_t pp_mark_spare_mib{0};
  int32_t pp_ring_piece_rows{0};
  int32_t pp_ring_read_share{0};
  int32_t pp_ring_groups{0};
  int32_t pp_ring_reads{kps::keel::muse_pp::kPpRingReadsPerTree};
  int32_t pp_turn_marks{0};
  int32_t pp_short_reads{-1};
  std::string pp_worker_shm;
  int32_t pp_worker_stage{-1};
  bool elastic_kv{true};
  kps::keel::MuseWeightMode weight_mode{kps::keel::MuseWeightMode::Mxfp4};
  std::string mixa_gguf_path;
  bool exl3_fp16{false};
  std::string loop_sidecar_path;
  int32_t loop_passes{0};
  double loop_exit_eps{0.0};
  bool loop_exit_eps_set{false};
  int32_t loop_min_passes{2};
  bool loop_tree_root_only{true};
  bool loop_prefill_compact{true};
  int32_t gpu_layers{-1};      // -1 = auto
  int32_t prefetch_layers{3};  // 1..4 (default 3)
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::TQ4};
  std::string kv_blendq{"off"};
  kps::keel::MuseLmHeadShortlistMode lm_head_shortlist_mode{kps::keel::MuseLmHeadShortlistMode::Auto};
  int32_t lm_head_shortlist_k{kps::keel::kLmHeadDefaultShortlistK};
  int32_t dflash_draft_shortlist_k{0};
  double lm_head_shortlist_margin{0.0};
  double mlp_sparse_keep{1.0};
  double solospec_sparse_draft{1.0};
  int32_t solospec_refine_passes{0};
  int32_t solospec_refine_carry_k{16};
  int32_t tree_spine_depth{0};
  double tree_spine_min_prob{0.0};
  double dflash_tree_sigma{1.0};
  double dflash_tree_top_p{-1.0};
  double dflash_tree_min_p{-1.0};
  kps::keel::MusePrefillQuantMode prefill_mode{kps::keel::MusePrefillQuantMode::Exact};
  kps::keel::MusePrefillShadowMode prefill_shadow{kps::keel::MusePrefillShadowMode::Auto};
  kps::keel::MuseEmbedOffloadMode embed_offload{kps::keel::MuseEmbedOffloadMode::Auto};
  double prefill_iu4_clip{0.90};
  bool prefill_iu4_q8_oproj{false};
  bool q8_tiles{true};
  bool wide_lookback{false};
  int32_t prefix_snapshots{0};
  int32_t kv_standby_idle_s{-1};
  int32_t kv_standby_from_pct{kps::keel::muse_kv::kStandbyFromPct};
  int32_t kv_standby_ram_mib{0};
  std::string ferry_vault_endpoint;
  std::string ferry_tenant_salt;
  bool ferry_tenant_salt_set{false};
  std::string ferry_auth_key;
  int32_t ferry_split_kv_min_tok{0};
  int32_t ferry_split_kv_tail_tok{2048};
  int32_t prefill_sparse_pages{0};
  bool dflash_live_tail{false};
  bool dflash_resume_sampled{false};
  bool draft_with_tools{false};
  std::string prompt;
  std::string reasoning_effort{"low"};
  int32_t thinking_answer_room{0};
  kps::serve::MuseFrame frame{kps::serve::MuseFrame::Today};
  int32_t max_tokens{8192};
  bool bench{false};
  bool bench_prefill_only{false};
  bool serve{false};
  bool self_test{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <Muse-Glimmer-1.5-30B-dir> [options]\n"
      << "Options:\n"
      << "  --model <dir>          Directory with config.json, tokenizer.json, and Safetensors\n"
      << "  --assistant <dir>      Optional DFlash-2 assistant directory for speculative decoding\n"
      << "  --vision-model <path>  Optional Muse Glimmer 1.5 BF16 vision safetensors (or model dir)\n"
      << "  --biweave-vision-trunk <p> Optional Biweave Qwen4-35B-A3B shared ViT trunk safetensors\n"
      << "  --biweave-vision-proj <p>  Optional Biweave Muse vision_proj safetensors\n"
      << "  --biweave-audio-trunk <p>  Optional Biweave Qwen3-ASR-1.7B shared AuT audio trunk safetensors\n"
      << "  --biweave-audio-proj <p>   Optional Biweave Muse audio_proj safetensors\n"
      << "  --biweave-tts-url <url>    Loopback-only Track-3 TTS sidecar URL (127.0.0.1 / localhost / [::1])\n"
      << "  --biweave-tts-backend <n>  Track-3 TTS backend profile: qwen3_tts | voxcpm2 (default: qwen3_tts)\n"
      << "  --biweave-tts-timeout-ms <N> Track-3 TTS sidecar HTTP timeout in ms (500..120000, default: 15000)\n"
      << "  --biweave-tts-default-voice <n> Default voice identifier for Track-3 TTS synthesis\n"
      << "  --biweave-hidden-to-talker <p> Optional Phase-2 Muse hidden_to_talker safetensors projector\n"
      << "  --media-root <dir>         Optional root dir permitting local audio/video file ingest (O_NOFOLLOW jailed)\n"
      << "  --vision-max-tokens <N> Max merged image tokens per image (64..4096, default: 1024)\n"
      << "  --vision-offload <gpu|host> Vision weight placement: gpu (VRAM, default) or host (0 MiB idle VRAM, layer-streamed)\n"
      << "  --solospec-adapter <p> Path to SoloSpec LoRA adapter dir or GGUF sidecar ('off' clears)\n"
      << "  --solospec-litetree <p> Optional path to SoloSpec LiteTree head safetensors\n"
      << "  --solospec-block <N>   SoloSpec draft block width 2..32 (default: 0 = adapter config)\n"
      << "  --solospec-verify <N>  SoloSpec verify tree/chain width 2..16 (default: 0 = adapter config)\n"
      << "  --solospec-max-batch <K> Max concurrent decode lanes using SoloSpec (1..64, default: 32)\n"
      << "  --solospec-chain       Force linear chain verify\n"
      << "  --solospec-tree        Use best-first tree verify (default: on)\n"
      << "  --solospec-carry       Enable carried draft rows inside tree verify (default: auto 52L)\n"
      << "  --no-solospec-carry    Disable carried draft rows inside tree verify\n"
      << "  --solospec-carry-budget <N> Max verify+carry graph rows 0..32 (default: 0 = auto 16/32)\n"
      << "  --ink-tree-mass        Preserve draft shortlist mass in sampled trees (default: on)\n"
      << "  --no-ink-tree-mass     Renormalize top-K draft shortlist mass to 1.0\n"
      << "  --ink-prompt-reuse     Verify matched Inkwell prompt spans before neural drafting\n"
      << "  --no-ink-prompt-reuse  Disable Inkwell prompt span reuse\n"
      << "  --ink-prompt-max-verify <N> Max linear verify width for Inkwell reuse (4..128, default: 128)\n"
      << "  --ngram-map-k          Enable Tier-0 cross-session ngram suffix pool (default: auto w/ --ink-prompt-reuse)\n"
      << "  --no-ngram-map-k       Disable Tier-0 cross-session ngram suffix pool\n"
      << "  --ngram-min-words <N>  Words that must match before the n-gram map goes ahead of the drafter, 3..256 (default 32 on AMD, 3 elsewhere)\n"
      << "  --ink-min-words <N>    The same for words copied from the prompt (default 32 on AMD, 3 elsewhere)\n"
      << "  --warm-reads <turns|arrival|shortest> Who is read next: callers with up to 2,048 new words take turns, a pass each, before anyone with more; or whoever came first is read to the end, up to 8,192; or whoever has the least left to read (default turns)\n"
      << "  --solospec-entropy-gate Enable per-step draft confidence/entropy verify width gating\n"
      << "  --no-solospec-entropy-gate Disable per-step draft confidence/entropy gating (default)\n"
      << "  --solospec-adaptive-b4 Measure plain decode, adapt verify width (up to 16), retire losing drafts\n"
      << "  --no-graphs            Disable CUDA Graph / Pre-baked AQL Ring replay (default: graphs on)\n"
      << "  --bench-profile        Enable per-phase GPU timings (attn/mlp/lm_head) in --bench\n"
      << "  --pack-mxfp4 <dir>     Pack BF16 Safetensors offline on CPU into ~15.1 GiB .amuse v1 cache\n"
      << "  --pack-had128s4 <dir>  Pack BF16 Safetensors offline on CPU into ~14.75 GiB AMUSE001 v2 cache\n"
      << "  --dflash-draft <N>     DFlash-2 draft tokens per step (1..15, default: 15)\n"
      << "  --dflash-tree-nodes <auto|0|2..64> DFlash-2 GPU tree verify budget (0=linear legacy, auto=32<->16 dense hysteresis, default: 64)\n"
      << "  --dflash-sam-hybrid    Enable GPU seed_spine per-slot SAM + tool-trie seeding into DFlash-2 trees (default: on)\n"
      << "  --no-dflash-sam-hybrid Disable GPU seed_spine per-slot SAM + tool-trie seeding\n"
      << "  --dflash-swa-window <W> DFlash-2 SWA context window (alias: --dflash-swa-cap; 0=cfg default)\n"
      << "  --dflash-draft-block <N> Compact DFlash-2 draft block for C>=2 with V_b<16 (0=full block_size, 2..16; wide buckets ignore it)\n"
      << "  --dflash-kv-quant <m>  DFlash-2 context KV format: fp16|tq4 (default: fp16)\n"
      << "  --assistant-fitq2-gguf <p> Optional companion FTQ2 GGUF overlay for DFlash-2 weights\n"
      << "  --solospec-tree-nodes <N> SoloSpec GPU tree verify budget 0..64 (0=legacy V<=16, default: 64)\n"
      << "  --solospec-refine-passes <N> In-block soft-embedding refine passes 0..4 (default: 0)\n"
      << "  --solospec-refine-carry-k <K> Top-K soft-carry tokens per refine pass 1..32 (default: 16)\n"
      << "  --tree-spine-depth <N> GPU tree spine cap -1..15 (0=default heuristic, -1=off/best-first; alias: --solospec-spine-cap)\n"
      << "  --tree-spine-min-prob <f> GPU tree spine cum-prob gate 0..1 (0=off, (0,1]=stop spine below prob)\n"
      << "  --dflash-tree-sigma <f> softens the draft tree's edges, 0.1..10 (default 1; above 1 = wider tree)\n"
      << "  --dflash-tree-top-p <f> cut on the draft tree's candidates, 0..1 (default the request's top_p; 1 = none)\n"
      << "  --dflash-tree-min-p <f> floor on the draft tree's candidates, 0..1 (default the request's min_p, or 0.01)\n"
      << "  --coupled-gumbel       Use Coupled Gumbel-Max tree speculation & verify (default: on)\n"
      << "  --no-coupled-gumbel    Disable Coupled Gumbel-Max (use legacy CDF verify)\n"
      << "  --mixed-tree           Opt in to experimental mixed tree / exact peer scheduling\n"
      << "  --no-mixed-tree        Whole-wave fallback for mixed batches (default)\n"
      << "  --verify-bucket <N>    Flat verify bucket 0|16|32|64|128|256 (default: 0 = auto)\n"
      << "  --spec-min-verify-nodes <N>  Min per-stream tree nodes before batched-AR crossover (0=auto: 2; 2..64)\n"
      << "  --pp-spec-max-conc <C>       Max active PP decode streams for DFlash-2 tree spec (-1=auto: 0/uncapped; 1..128)\n"
      << "  --hsaco <path>         Path to Catalyst-AQL .hsaco, Catalyst-CUDA .cubin, or Metal .metallib/dir\n"
      << "  --cubin <path>         Alias for --hsaco (Catalyst-CUDA .cubin module)\n"
      << "  --metallib <path>      Alias for --hsaco (Catalyst-Metal .metallib or shader directory)\n"
      << "  --zebin <path>         Alias for --hsaco (Catalyst-ZE .zebin module)\n"
      << "  --ze-pci-bdf <bdf>     Select Catalyst-ZE Intel GPU by PCI BDF (e.g. 05:00.0 or 86:00.0)\n"
      << "  --pp-devices <a,b,c>   Asymmetric pipeline-parallel devices (PCI BDFs on ZE; ordinals or PCI BDFs on CUDA)\n"
      << "  --pp-chain-step <on|off> Post a lone caller's step to every PP stage at once (default: on)\n"
      << "  --pp-ride-reads <on|off> Short reads travel in the decode ring instead of stopping writers (default: on)\n"
      << "  --pp-ring-read-words <N> The longest read that travels in the decode ring (default 2048)\n"
      << "  --pp-ring-read-share <N> Tokens of reading that may pass each writing visit in the decode ring, 0 to count pieces (default 0)\n"
      << "  --pp-ring-piece-rows <N> Words of a read that travel in the decode ring as one piece, 0 for as many as a tree has (default 0)\n"
      << "  --pp-mark-spare-mib <N> Host memory that turn marks leave to other services (default 1024)\n"
      << "  --pp-ring-overtake <on|off> In the decode ring a tree goes before the read pieces that wait at a card (default off)\n"
      << "  --pp-ring-travel <on|off> In the decode ring rows travel between cards while these compute (NVIDIA; default off)\n"
      << "  --pp-ring-guests <on|off> The decode ring takes in callers while it runs, and does not empty for them (default off)\n"
      << "  --pp-ring-groups <stages|fit|N> Split serve: one decode group a card and one more, as many as do not stand in line, or N (default stages)\n"
      << "  --pp-ring-reads <N>    Split serve: how many pieces of a read may pass each waiting group, 1..64 (default 16)\n"
      << "  --pp-turn-marks <off|card|host> Split serve: keep the ring rows where each prompt ended, so a turn that leaves out her thinking finds its walk (default off)\n"
      << "  --pp-short-reads <on|off> Split serve: reads of 5 to 64 words take the tree's look-back\n"
      << "  --pp-layers <n0,n1,..> Layer counts per PP stage or 'auto' (sum must equal n_layers)\n"
      << "  --weights <mxfp4|had128s4|mixa|bf16> Weight format (alias: --weight-format, default: mxfp4)\n"
      << "  --mixa-gguf <path>     Path to padded Mix-A GGUF (EXL3T16 + Q8_0/Q6_K + padkeep)\n"
      << "  --exl3-fp16            Force legacy FP16 WMMA / fdot2 on EXL3T16 (default: cb12_i8 IU8 WMMA + dot4_i8)\n"
      << "  --exl3-i8              Use zero-recut cb12_i8 IU8 WMMA + dot4_i8 on EXL3T16 (default)\n"
      << "  --loop-sidecar <path>  Path to Gated Loop Transformer sidecar GGUF (e.g. r22-loop-20-32.gguf)\n"
      << "  --loop-passes <N>      Override loop pass count 1..16 (default: 0 = sidecar loop.count)\n"
      << "  --loop-exit-eps <F>    Adaptive early-exit angular delta threshold (0 = off, default: 0.0)\n"
      << "  --loop-min-passes <N>  Minimum loop passes before early exit 1..16 (default: 2, clamped to [1, loop_passes])\n"
      << "  --[no-]loop-prefill-compact Per-token selective loop early-exit compaction in prefill M>=64 (default: on)\n"
      << "  --gpu-layers <N|auto>  CUDA resident layer prefix (default: auto; all on UMA or when VRAM fits)\n"
      << "  --prefetch-layers <K>  CUDA async lookahead staging ring slots for offloaded layers 1..4 (default: 3)\n"
      << "  --keep-bf16-o-proj <s> Keep target o_proj in BF16 for layer spec (e.g. 48-51)\n"
      << "  --lora <path>[:scale]  Runtime FP32 LoRA overlay (repeatable; adapter dir or safetensors, default scale 1.0)\n"
      << "  --kv-quant <tq4|fp16>  KV cache quantization mode (default: tq4, House TurboQuant FWHT-128)\n"
      << "  --no-q8-tiles          AMD, Level Zero: keep Q8 layer weights row-major and k/v unsplit (default: tiled when kernels and shapes allow)\n"
      << "  --wide-lookback        Level Zero: 32 tokens a softmax step while writing. Rounds in its own order, and its words are not checked yet (default: off)\n"
      << "  --kv-blendq <spec>     Selective KV promotion: off|swa-f16|global-early|balanced|full-k=tq8|full:<list> (default: off)\n"
      << "  --no-lm-head-shortlist Disable 2-bit split bit-plane lm_head shortlist\n"
      << "  --lm-head-shortlist-k <K> Shortlist candidate count K2 (default: 1024)\n"
      << "  --dflash-draft-shortlist-k <K> Exact-rescore only K candidates per draft row (0=full shortlist; output is unaffected)\n"
      << "  --lm-head-shortlist-mode <m> auto|1b2b|2b|off (default: auto)\n"
      << "  --lm-head-shortlist-margin <F> Optional 2b margin fallback threshold (default: 0.0)\n"
      << "  --mlp-sparse-keep <F>  Opt-in exact-gate sparse MLP keep fraction for B=1 decode (0.1..1.0, default: 1.0 = off)\n"
      << "  --solospec-sparse-draft <F> Opt-in block-shared sparse MLP keep fraction for SoloSpecDraft only (0.1..1.0, default: 1.0 = off; verify stays exact dense)\n"
      << "  --prefill-mode <m>     AMD gfx1151 / CUDA sm_80+ prefill engine: exact|iu8|iu4 (default: exact)\n"
      << "  --prefill-shadow <m>   Prefill weight buffer mode: auto|persistent|stream (default: auto)\n"
      << "  --embed-offload <m>    token_embd placement: auto|gpu|host (default: auto = host/GTT on discrete AQL/ZE)\n"
      << "  --prefill-iu4          Alias for --prefill-mode iu4 (Had128+g128 INT4, opt-in turbo)\n"
      << "  --no-prefill-iu4       Alias for --prefill-mode exact\n"
      << "  --prefill-iu4-clip <F> Clip fraction for Had128+g128 INT4 prefill quant (default: 0.90)\n"
      << "  --[no-]prefill-iu4-q8-oproj Opt-in Had128+g128 INT4 prefill shadow for interior Q8_0 o_proj (default: off)\n"
      << "  --prefix-snapshots <N> Keep copies of up to N read prompts, 0..8, dropped before any slot's page (default: 0)\n"
      << "  --kv-standby-idle-s <S|auto> Move a slot's page to host memory once it has idled S seconds, and back when its\n"
      << "                         caller returns; 0 = off (default: auto = " << kps::keel::muse_kv::kStandbyIdleS
      << " where the card has memory of its own)\n"
      << "  --kv-standby-from <P>  But only once P of 100 parts of the card's room for pages are in use (default: "
      << kps::keel::muse_kv::kStandbyFromPct << ";\n"
      << "                         0 = by the clock alone)\n"
      << "  --kv-standby-ram-mib <N> Most host memory for those pages; the oldest make way (default: 0 = three eighths).\n"
      << "                         An eighth of the host, or --min-free-ram-mib if more, always stays free\n"
      << "  --ferry-vault <ep>     Connect to Annul Ferry USB4/TCP Hub (host:port or [ipv6%iface]:port) for L2 BlendQ KV Vault\n"
      << "  --ferry-tenant-salt <s> HMAC-SHA256 tenant isolation salt for Annul Ferry (required with --ferry-vault)\n"
      << "  --ferry-auth-key <k>   HMAC-SHA256 peer auth key for Annul Ferry Hub (required for non-loopback --ferry-vault)\n"
      << "  --ferry-auth-key-file <p> Read HMAC-SHA256 peer auth key for Annul Ferry Hub from file\n"
      << "  --ferry-split-kv-min-tok <N> Mount frozen [0, T_cut) of 13 NoPE full layers on Ferry Hub once pos >= N (0=off)\n"
      << "  --ferry-split-kv-tail-tok <N> Local full-KV tail tokens retained on spoke under Ferry Split-KV (default: 2048)\n"
      << "  --prefill-sparse-pages <K> Opt-in NoPE 64-tok page-centroid top-K sparse full-attn prefill (default: 0 = dense)\n"
      << "  --dflash-live-tail     Skip overwritten DFlash-2 prefill chunks only (opt-in)\n"
      << "  --dflash-resume-sampled Keep DFlash-2 synced through sampled batch fallback (opt-in)\n"
      << "  --draft-with-tools     Draft for requests that offer tools too, each word judged by the tool rule (opt-in)\n"
      << "  --ctx <N>              Max context length per slot (default: 131072, up to 1048576)\n"
      << "  --max-batch <N>        Max prefill chunk rows (default: 512, auto 2048 on >=40 GiB AQL)\n"
      << "  --slots <N>            Concurrent elastic KV slots (1..128, default: 4, bench: >=32)\n"
      << "  --slot-idle-ttl-s <S>  Idle slot reclaim TTL in seconds (default: "
      << kps::keel::kDefaultSlotIdleTtlS << ";\n"
      << "                         0 = keep nothing once an answer has ended; never = no page goes for its age)\n"
      << "                         A request may ask for less for its own page: \"cache_ttl_s\": <seconds>. Pages it only\n"
      << "                         starts from keep their time. But where no page can move to host memory (several cards,\n"
      << "                         or standby off) and memory cannot hold both, the page it goes on from makes way.\n"
      << "  --slot-idle-default-s <S>\n"
      << "                         The time of a request that names none (default: all of --slot-idle-ttl-s). When memory\n"
      << "                         is short, the page whose time ends first goes first\n"
      << "  --stream-alive-s <S>   In a stream that has said nothing for S seconds, a comment line with how much of the\n"
      << "                         prompt is read (\": reading 3072 of 15021 tokens\"); clients pass over it (default: 0, off)\n"
      << "  --min-free-ram-mib <N> Host free RAM floor MiB for auto pool & reclaim (default: 8192, 0=off)\n"
      << "  --kv-pool-tokens <N>   Shared Full-KV token budget across slots (default: 0 = auto)\n"
      << "  --max-active-decode <K> Max concurrent active decode callers 0..64 (default: 0 = auto)\n"
      << "  --min-active-decode <K> Hard floor for governor active decode callers 1..64 (default: 1)\n"
      << "  --min-slot-tps <F>     Min per-slot tok/s floor for active concurrency (default: 10.0, 0=off)\n"
      << "  --read-floor-tps <F>   Writer tok/s promise for ReadShareLedger (default: min_slot_tps if >0 else 10.0; 0=max 90% read)\n"
      << "  --prefill-layer-groups <1..52> Layer-group yield slices per prefill chunk on non-PP seats (default: 1 = monolithic; try 8 on UMA)\n"
      << "  --ration-legacy-steps  MEASURING ONLY: the old step-counted read brake (4 decode steps on one\n"
      << "                         card, 16 on a pipeline) instead of the promise-paid ledger. For walking\n"
      << "                         both arms on one binary; it goes away with the old brake.\n"
      << "  --swa-ring-cap <N>     SWA KV ring capacity per slot (0 = auto 4096)\n"
      << "  --elastic-kv           Demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-kv        Eagerly allocate full --ctx KV upfront\n"
      << "  --device <ordinal>     GPU device ordinal (default: 0)\n"
      << "  --prompt <text>        Run greedy generation on prompt text\n"
      << "  --reasoning-effort <l> low|medium|high|xhigh, or a whole number from 1 to 512 (default: low)\n"
      << "  --thinking-answer-room <N> Reserve up to N final tokens (capped at max_tokens/2) by closing to=self into to=user (default: 0 = off)\n"
      << "  --frame <name>         The page she reads: today (default: this serve's first), welcome (her maker's form,\n"
      << "                         under a welcome) or maker (her maker's page, whole). A request may name its own as\n"
      << "                         chat_template_kwargs.frame\n"
      << "  --max-tokens <N>       Default max completion tokens (default: 8192)\n"
      << "  --bench                Run pp128/pp512/pp2048/pp32k + tg64 + M=16 verify + SoloSpec + batched B=2..32\n"
      << "  --bench-prefill-only    Implies --bench; run only cold pp128/pp512/pp2048/pp32k + clone\n"
      << "  --serve                Start OpenAI-compatible HTTP server\n"
      << "  --self-test            Run lightweight offline unit self-checks (no model required)\n"
      << "  --host <ip>            Server listen IP (default: 127.0.0.1)\n"
      << "  --port <port>          Server listen port (default: 8146)\n"
      << "  --alias <name>         Served model id (default: muse-glimmer-1.5)\n"
      << "  --version              Say which commit this is, and stop\n"
      << "  -h, --help             Show this message\n";
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_f64(std::string_view s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtod(tmp.c_str(), &end);
  return end != nullptr && *end == '\0' && std::isfinite(out);
}

bool parse_runtime_lora_arg(
    std::string_view raw,
    kps::keel::MuseRuntimeLoraSpec& out,
    std::string& err) {
  if (raw.empty()) {
    err = "--lora path cannot be empty";
    return false;
  }
  const size_t last_slash = raw.rfind('/');
  const size_t colon = raw.rfind(':');
  std::string_view path_part = raw;
  double scale = 1.0;
  if (colon != std::string_view::npos &&
      (last_slash == std::string_view::npos || colon > last_slash)) {
    path_part = raw.substr(0, colon);
    const std::string_view scale_part = raw.substr(colon + 1);
    if (path_part.empty()) {
      err = "invalid --lora argument (empty path): " + std::string(raw);
      return false;
    }
    if (!parse_f64(scale_part, scale)) {
      err = "invalid --lora scale (expected finite number after ':'): " + std::string(raw);
      return false;
    }
  }
  out.path = std::string(path_part);
  out.scale = static_cast<float>(scale);
  return true;
}

// How hard she thinks: her maker's four names, or the number itself. Her maker never set one above 512.
constexpr std::array<std::pair<const char*, int32_t>, 4> kStrengths{{{"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512}}};
constexpr int32_t kTopStrength = 512;

std::optional<int32_t> effort_to_strength(std::string_view effort) {
  for (const auto& [name, strength] : kStrengths) {
    if (effort == name) return strength;
  }
  int32_t strength = 0;
  const auto [end, err] = std::from_chars(effort.data(), effort.data() + effort.size(), strength);
  if (err != std::errc{} || end != effort.data() + effort.size() || strength < 1 || strength > kTopStrength) return std::nullopt;
  return strength;
}

std::string strengths_json() {
  std::string out = "{";
  for (const auto& [name, strength] : kStrengths) out += "\"" + std::string(name) + "\":" + std::to_string(strength) + ",";
  return out + "\"number\":[1," + std::to_string(kTopStrength) + "]}";
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  err.clear();
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need_val = [&](std::string_view flag) -> std::string_view {
      if (i + 1 >= argc) { err = "missing value for " + std::string(flag); return {}; }
      return std::string_view(argv[++i]);
    };
    if (arg == "-h" || arg == "--help") { opts.show_help = true; return true; }
    else if (arg == "--model") opts.model_dir = std::string(need_val(arg));
    else if (arg == "--assistant") opts.assistant_dir = std::string(need_val(arg));
    else if (arg == "--solospec-adapter") {
      auto v = need_val(arg);
      if (err.empty()) opts.solospec_adapter_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--solospec-litetree") {
      auto v = need_val(arg);
      if (err.empty()) opts.solospec_litetree_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--solospec-block") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 2 || n > kps::keel::solospec::kMaxBlockSize) {
        err = "invalid --solospec-block (expected 2.." + std::to_string(kps::keel::solospec::kMaxBlockSize) + ")";
        return false;
      }
      opts.solospec_block = static_cast<int32_t>(n);
    } else if (arg == "--solospec-verify") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 2 || n > kps::keel::solospec::kMaxTreeNodes) {
        err = "invalid --solospec-verify (expected 2.." + std::to_string(kps::keel::solospec::kMaxTreeNodes) + ")";
        return false;
      }
      opts.solospec_verify = static_cast<int32_t>(n);
    } else if (arg == "--solospec-max-batch") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 64) {
        err = "invalid --solospec-max-batch (expected 1..64)";
        return false;
      }
      opts.solospec_max_batch = static_cast<int32_t>(n);
    } else if (arg == "--solospec-chain") opts.solospec_tree = false;
    else if (arg == "--solospec-tree") opts.solospec_tree = true;
    else if (arg == "--solospec-carry") opts.solospec_carry = 1;
    else if (arg == "--no-solospec-carry") opts.solospec_carry = 0;
    else if (arg == "--solospec-carry-budget") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > kps::keel::MuseGlimmerEngine::kMaxGraphTokens) {
        err = "invalid --solospec-carry-budget (expected 0.." +
              std::to_string(kps::keel::MuseGlimmerEngine::kMaxGraphTokens) + ")";
        return false;
      }
      opts.solospec_carry_budget = static_cast<int32_t>(n);
    }
    else if (arg == "--ink-tree-mass") opts.ink_tree_mass = true;
    else if (arg == "--no-ink-tree-mass") opts.ink_tree_mass = false;
    else if (arg == "--ink-prompt-reuse") opts.ink_prompt_reuse = true;
    else if (arg == "--no-ink-prompt-reuse") opts.ink_prompt_reuse = false;
    else if (arg == "--ink-prompt-max-verify") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 4 || n > kps::serve::InkwellPromptIndex::kMaxLinearWidth) {
        err = "invalid --ink-prompt-max-verify (expected 4.." +
              std::to_string(kps::serve::InkwellPromptIndex::kMaxLinearWidth) + ")";
        return false;
      }
      opts.ink_prompt_max_verify = static_cast<int32_t>(n);
    }
    else if (arg == "--ngram-map-k") opts.ngram_map_k_mode = 1;
    else if (arg == "--no-ngram-map-k") opts.ngram_map_k_mode = 0;
    else if (arg == "--ngram-min-words" || arg == "--ink-min-words") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 3 || n > 256) { err = "invalid " + std::string(arg) + " (3..256)"; return false; }
      (arg == "--ink-min-words" ? opts.ink_min_words : opts.ngram_min_words) = static_cast<int32_t>(n);
    }
    else if (arg == "--solospec-entropy-gate") opts.solospec_entropy_gate = true;
    else if (arg == "--no-solospec-entropy-gate") opts.solospec_entropy_gate = false;
    else if (arg == "--solospec-adaptive-b4") opts.solospec_adaptive_b4 = true;
    else if (arg == "--no-graphs") opts.use_graphs = false;
    else if (arg == "--graphs") opts.use_graphs = true;
    else if (arg == "--bench-profile") opts.bench_profile = true;
    else if (arg == "--pack-mxfp4") opts.pack_mxfp4_dir = std::string(need_val(arg));
    else if (arg == "--pack-had128s4") opts.pack_had128s4_dir = std::string(need_val(arg));
    else if (arg == "--dflash-draft") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 15) { err = "invalid --dflash-draft"; return false; }
      opts.dflash_draft = static_cast<int32_t>(n);
    }
    else if (arg == "--dflash-tree-nodes") {
      const auto v = need_val(arg);
      if (v == "auto") {
        opts.dflash_tree_nodes = CliOptions::kDFlashTreeNodesAuto;
      } else {
        int64_t n = 0;
        if (!parse_i64(v, n) || (n != 0 && (n < 2 || n > 64))) {
          err = "invalid --dflash-tree-nodes (expected auto, 0, or 2..64)";
          return false;
        }
        opts.dflash_tree_nodes = static_cast<int32_t>(n);
      }
    }
    else if (arg == "--dflash-sam-hybrid") opts.dflash_sam_hybrid = true;
    else if (arg == "--no-dflash-sam-hybrid") opts.dflash_sam_hybrid = false; else if (arg == "--dflash-swa-window" || arg == "--dflash-swa-cap") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 65536) { err = "invalid --dflash-swa-window/--dflash-swa-cap (0..65536)"; return false; }
      opts.dflash_swa_window = static_cast<int32_t>(n);
    } else if (arg == "--dflash-draft-block") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || (n != 0 && (n < 2 || n > 16))) { err = "invalid --dflash-draft-block (0 or 2..16)"; return false; }
      opts.dflash_draft_block = static_cast<int32_t>(n);
    } else if (arg == "--dflash-kv-quant") {
      auto v = need_val(arg);
      if (v == "fp16") opts.dflash_kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
      else if (v == "tq4") opts.dflash_kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
      else { err = "invalid --dflash-kv-quant (expected fp16 or tq4)"; return false; }
    } else if (arg == "--assistant-fitq2-gguf") {
      opts.assistant_fitq2_gguf_path = std::string(need_val(arg));
    } else if (arg == "--vision-model") {
      opts.vision_model_path = std::string(need_val(arg));
    } else if (arg == "--biweave-vision-trunk") {
      opts.biweave_vision_trunk_path = std::string(need_val(arg));
    } else if (arg == "--biweave-vision-proj") {
      opts.biweave_vision_proj_path = std::string(need_val(arg));
    } else if (arg == "--biweave-audio-trunk") {
      opts.biweave_audio_trunk_path = std::string(need_val(arg));
    } else if (arg == "--biweave-audio-proj") {
      opts.biweave_audio_proj_path = std::string(need_val(arg));
    } else if (arg == "--ast-model") {
      opts.ast_model_dir = std::string(need_val(arg));
      opts.disable_ast_auto_discover = false;
    } else if (arg == "--no-ast-model") {
      opts.ast_model_dir.clear();
      opts.disable_ast_auto_discover = true;
    } else if (arg == "--grounded-vision-facts" || arg == "--grounded-visual-facts") {
      opts.grounded_vision_facts = true;
      opts.user_set_grounded_vis = true;
    } else if (arg == "--no-grounded-vision-facts" || arg == "--no-grounded-visual-facts") {
      opts.grounded_vision_facts = false;
      opts.user_set_grounded_vis = true;
    } else if (arg == "--grounded-audio-facts") {
      opts.grounded_audio_facts = true;
      opts.user_set_grounded_aud = true;
    } else if (arg == "--no-grounded-audio-facts") {
      opts.grounded_audio_facts = false;
      opts.user_set_grounded_aud = true;
    } else if (arg == "--biweave-tts-url") {
      opts.biweave_tts_url = std::string(need_val(arg));
    } else if (arg == "--biweave-tts-backend") {
      const auto b = need_val(arg);
      if (!err.empty()) return false;
      if (!kps::keel::biweave_tts::parse_biweave_tts_backend(b, opts.biweave_tts_backend)) {
        err = "invalid --biweave-tts-backend (expected qwen3_tts or voxcpm2)";
        return false;
      }
    } else if (arg == "--biweave-tts-timeout-ms") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 500 || n > 120000) {
        err = "invalid --biweave-tts-timeout-ms (expected 500..120000)";
        return false;
      }
      opts.biweave_tts_timeout_ms = static_cast<int32_t>(n);
    } else if (arg == "--biweave-tts-default-voice") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v.empty() || v.size() > 128u || kps::serve::dory2::voice_detail::has_ascii_ctl(v)) {
        err = "invalid --biweave-tts-default-voice (expected 1..128 printable bytes)";
        return false;
      }
      opts.biweave_tts_default_voice = std::string(v);
    } else if (arg == "--biweave-hidden-to-talker") {
      opts.biweave_hidden_to_talker_path = std::string(need_val(arg));
    } else if (arg == "--media-root") {
      opts.media_root = std::string(need_val(arg));
    } else if (arg == "--vision-max-tokens") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 4096) {
        err = "invalid --vision-max-tokens (expected 64..4096)";
        return false;
      }
      opts.vision_max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--vision-offload") {
      auto v = need_val(arg);
      if (v == "gpu") opts.vision_offload_host = false;
      else if (v == "host") opts.vision_offload_host = true;
      else { err = "invalid --vision-offload (expected gpu or host)"; return false; }
    }
    else if (arg == "--solospec-tree-nodes") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 64) { err = "invalid --solospec-tree-nodes (0..64)"; return false; }
      opts.solospec_tree_nodes = static_cast<int32_t>(n);
    }
    else if (arg == "--solospec-refine-passes") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 4) { err = "invalid --solospec-refine-passes (0..4)"; return false; }
      opts.solospec_refine_passes = static_cast<int32_t>(n);
    }
    else if (arg == "--solospec-refine-carry-k") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > kps::keel::solospec::kMaxCarryTopK) { err = "invalid --solospec-refine-carry-k (1..32)"; return false; }
      opts.solospec_refine_carry_k = static_cast<int32_t>(n);
    }
    else if (arg == "--tree-spine-depth" || arg == "--solospec-spine-cap") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < -1 || n > kps::keel::muse_tree::kMuseMaxDFlashDraftSteps) { err = "invalid --tree-spine-depth (-1..15)"; return false; }
      opts.tree_spine_depth = static_cast<int32_t>(n);
    }
    else if (arg == "--tree-spine-min-prob") {
      double v = 0.0; if (!parse_f64(need_val(arg), v) || v < 0.0 || v > 1.0) { err = "invalid --tree-spine-min-prob (0..1)"; return false; }
      opts.tree_spine_min_prob = v;
    }
    else if (arg == "--dflash-tree-sigma") {
      if (!parse_f64(need_val(arg), opts.dflash_tree_sigma)) { err = "invalid --dflash-tree-sigma (0.1..10)"; return false; }
    }
    else if (arg == "--dflash-tree-top-p") {
      if (!parse_f64(need_val(arg), opts.dflash_tree_top_p) || opts.dflash_tree_top_p <= 0.0) { err = "invalid --dflash-tree-top-p (0..1)"; return false; }
    }
    else if (arg == "--dflash-tree-min-p") {
      if (!parse_f64(need_val(arg), opts.dflash_tree_min_p) || opts.dflash_tree_min_p < 0.0) { err = "invalid --dflash-tree-min-p (0..1)"; return false; }
    }
    else if (arg == "--coupled-gumbel") opts.coupled_gumbel = true;
    else if (arg == "--no-coupled-gumbel") opts.coupled_gumbel = false;
    else if (arg == "--mixed-tree") opts.mixed_tree = true;
    else if (arg == "--no-mixed-tree") opts.mixed_tree = false;
    else if (arg == "--verify-bucket") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || (n != 0 && n != 16 && n != 32 && n != 64 && n != 128 && n != 256)) { err = "invalid --verify-bucket (0|16|32|64|128|256)"; return false; }
      opts.verify_bucket = static_cast<int32_t>(n);
    }
    else if (arg == "--spec-min-verify-nodes") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || (n != 0 && (n < 2 || n > 64))) { err = "invalid --spec-min-verify-nodes (0=auto or 2..64)"; return false; }
      opts.spec_min_verify_nodes = static_cast<int32_t>(n);
    }
    else if (arg == "--pp-spec-max-conc") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < -1 || n > 128) { err = "invalid --pp-spec-max-conc (-1=auto, 0=uncapped, or 1..128)"; return false; }
      opts.pp_spec_max_conc = static_cast<int32_t>(n);
    }
    else if (arg == "--hsaco" || arg == "--cubin" || arg == "--metallib" || arg == "--zebin") opts.hsaco_path = std::string(need_val(arg));
    else if (arg == "--ze-pci-bdf") opts.ze_pci_bdf = std::string(need_val(arg));
    else if (arg == "--pp-devices") {
      if (!kps::keel::muse_pp::parse_pp_devices(need_val(arg), opts.pp_devices, err)) return false;
    } else if (arg == "--pp-chain-step") {
      const auto v = need_val(arg);
      if (v != "on" && v != "off") { err = "invalid --pp-chain-step (on|off)"; return false; }
      opts.pp_chain_step = (v == "on");
    } else if (arg == "--pp-ride-reads") {
      const auto v = need_val(arg);
      if (v != "on" && v != "off") { err = "invalid --pp-ride-reads (on|off)"; return false; }
      opts.pp_ride_reads = (v == "on");
    } else if (arg == "--pp-ring-overtake") {
      const std::string v(need_val(arg));
      if (v != "on" && v != "off") { err = "invalid --pp-ring-overtake (on|off)"; return false; }
      opts.pp_ring_overtake = (v == "on");
    } else if (arg == "--pp-ring-travel") {
      const std::string v(need_val(arg));
      if (v != "on" && v != "off") { err = "invalid --pp-ring-travel (on|off)"; return false; }
      opts.pp_ring_travel = (v == "on");
    } else if (arg == "--pp-mark-spare-mib") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > (1 << 20)) { err = "invalid --pp-mark-spare-mib"; return false; }
      opts.pp_mark_spare_mib = static_cast<int32_t>(n);
    } else if (arg == "--pp-ring-guests") {
      const std::string v(need_val(arg));
      if (v != "on" && v != "off") { err = "invalid --pp-ring-guests (on|off)"; return false; }
      opts.pp_ring_guests = (v == "on");
    } else if (arg == "--pp-ring-read-share") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 4096) { err = "invalid --pp-ring-read-share (expected 0..4096)"; return false; }
      opts.pp_ring_read_share = static_cast<int32_t>(n);
    } else if (arg == "--pp-ring-piece-rows") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 512) { err = "invalid --pp-ring-piece-rows (expected 0..512)"; return false; }
      opts.pp_ring_piece_rows = static_cast<int32_t>(n);
    } else if (arg == "--pp-ring-read-words") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > (1 << 30)) { err = "invalid --pp-ring-read-words (expected 1 or more)"; return false; }
      opts.pp_ring_read_words = static_cast<int32_t>(n);
    } else if (arg == "--pp-ring-groups") {
      const std::string v(need_val(arg));
      int64_t n = 0;
      if (v == "fit") n = kps::keel::muse_pp::kPpRingGroupsFit;
      else if (v != "stages" && (!parse_i64(v, n) || n < 1 || n > kps::keel::muse_pp::kMaxPpTreeCohorts)) {
        err = "invalid --pp-ring-groups (expected stages, fit or a number)";
        return false;
      }
      opts.pp_ring_groups = static_cast<int32_t>(n);
    } else if (arg == "--pp-ring-reads") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 64) {
        err = "invalid --pp-ring-reads (expected 1..64)";
        return false;
      }
      opts.pp_ring_reads = static_cast<int32_t>(n);
    } else if (arg == "--pp-turn-marks") {
      const std::string v(need_val(arg));
      if (v != "off" && v != "card" && v != "host") {
        err = "invalid --pp-turn-marks (expected off, card or host)";
        return false;
      }
      opts.pp_turn_marks = v == "card" ? 1 : v == "host" ? 2 : 0;
    } else if (arg == "--pp-short-reads") {
      const std::string v(need_val(arg));
      if (v != "on" && v != "off") {
        err = "invalid --pp-short-reads (expected on or off)";
        return false;
      }
      opts.pp_short_reads = v == "on" ? 1 : 0;
    } else if (arg == "--pp-layers") {
      const auto v = need_val(arg);
      if (v == "auto") {
        opts.pp_layers.clear();
      } else if (!kps::keel::muse_pp::parse_pp_layers(v, opts.pp_layers, err)) {
        return false;
      }
    } else if (arg == "--pp-worker-shm") {
      opts.pp_worker_shm = std::string(need_val(arg));
    } else if (arg == "--pp-worker-stage") {
      int64_t s = -1;
      if (!parse_i64(need_val(arg), s) || s < 0 || s >= 32) {
        err = "invalid --pp-worker-stage";
        return false;
      }
      opts.pp_worker_stage = static_cast<int32_t>(s);
    }
    else if (arg == "--host") opts.host = std::string(need_val(arg));
    else if (arg == "--alias") opts.alias = std::string(need_val(arg));
    else if (arg == "--prompt") opts.prompt = std::string(need_val(arg));
    else if (arg == "--reasoning-effort") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!effort_to_strength(v)) {
        err = "invalid --reasoning-effort (expected low, medium, high, xhigh, or 1.." + std::to_string(kTopStrength) + ")";
        return false;
      }
      opts.reasoning_effort = std::string(v);
    }
    else if (arg == "--thinking-answer-room") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 65536) {
        err = "invalid --thinking-answer-room (expected 0..65536): " + std::string(v);
        return false;
      }
      opts.thinking_answer_room = static_cast<int32_t>(n);
    }
    else if (arg == "--frame") {
      const auto frame = kps::serve::muse_frame_named(need_val(arg));
      if (!frame) { err = "invalid --frame (expected today, welcome or maker)"; return false; }
      opts.frame = *frame;
    }
    else if (arg == "--weights" || arg == "--weight-format") {
      auto v = need_val(arg);
      if (v == "mxfp4") opts.weight_mode = kps::keel::MuseWeightMode::Mxfp4;
      else if (v == "had128s4") opts.weight_mode = kps::keel::MuseWeightMode::Had128S4;
      else if (v == "mixa" || v == "fitq2") opts.weight_mode = kps::keel::MuseWeightMode::MixA;
      else if (v == "bf16") opts.weight_mode = kps::keel::MuseWeightMode::Bf16;
      else { err = "invalid --weights/--weight-format (expected mxfp4, had128s4, mixa, fitq2, or bf16)"; return false; }
    } else if (arg == "--mixa-gguf" || arg == "--fitq2-gguf" || arg == "--gguf") {
      auto v = need_val(arg);
      if (err.empty()) {
        opts.mixa_gguf_path = std::string(v);
        opts.weight_mode = kps::keel::MuseWeightMode::MixA;
      }
    } else if (arg == "--exl3-fp16") {
      opts.exl3_fp16 = true;
    } else if (arg == "--exl3-i8") {
      opts.exl3_fp16 = false;
    } else if (arg == "--loop-sidecar") {
      auto v = need_val(arg);
      if (err.empty()) opts.loop_sidecar_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--loop-passes") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 16) {
        err = "invalid --loop-passes (expected 0..16)";
        return false;
      }
      opts.loop_passes = static_cast<int32_t>(n);
    } else if (arg == "--loop-exit-eps") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || !std::isfinite(f) || f < 0.0) {
        err = "invalid --loop-exit-eps (expected finite >= 0.0)";
        return false;
      }
      opts.loop_exit_eps = f;
      opts.loop_exit_eps_set = true;
    } else if (arg == "--loop-min-passes") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 16) {
        err = "invalid --loop-min-passes (expected 1..16)";
        return false;
      }
      opts.loop_min_passes = static_cast<int32_t>(n);
    } else if (arg == "--loop-tree-all-rows") {
      opts.loop_tree_root_only = false;
    } else if (arg == "--loop-prefill-compact") {
      opts.loop_prefill_compact = true;
    } else if (arg == "--no-loop-prefill-compact") {
      opts.loop_prefill_compact = false;
    } else if (arg == "--gpu-layers") {
      auto v = need_val(arg);
      if (err.empty()) {
        if (v == "auto") {
          opts.gpu_layers = -1;
        } else {
          int64_t n = 0;
          if (!parse_i64(v, n) || n < 0 || n > 4096) {
            err = "invalid --gpu-layers (expected auto or 0..4096)";
            return false;
          }
          opts.gpu_layers = static_cast<int32_t>(n);
        }
      }
    } else if (arg == "--prefetch-layers") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 4) {
        err = "invalid --prefetch-layers (expected 1..4)";
        return false;
      }
      opts.prefetch_layers = static_cast<int32_t>(n);
    } else if (arg == "--keep-bf16-o-proj") {
      auto v = need_val(arg);
      if (err.empty()) opts.keep_bf16_o_proj = std::string(v);
    } else if (arg == "--lora") {
      auto v = need_val(arg);
      if (err.empty()) {
        kps::keel::MuseRuntimeLoraSpec spec{};
        if (!parse_runtime_lora_arg(v, spec, err)) return false;
        opts.runtime_loras.push_back(std::move(spec));
      }
    } else if (arg == "--kv-quant") {
      auto v = need_val(arg);
      if (v == "tq4") opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
      else if (v == "fp16") opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
      else { err = "invalid --kv-quant (expected tq4 or fp16)"; return false; }
    } else if (arg == "--kv-blendq") {
      auto v = need_val(arg);
      if (!err.empty()) return false;
      bool dummy_swa = false;
      std::vector<uint8_t> dummy_hi;
      if (!kps::keel::MuseGlimmerEngine::parse_kv_blendq_spec(v, -1, dummy_swa, dummy_hi, err)) {
        return false;
      }
      opts.kv_blendq = std::string(v);
    } else if (arg == "--no-lm-head-shortlist") {
      opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
    } else if (arg == "--lm-head-shortlist-k") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 16384) {
        err = "invalid --lm-head-shortlist-k (expected 64..16384)";
        return false;
      }
      opts.lm_head_shortlist_k = static_cast<int32_t>(n);
    } else if (arg == "--dflash-draft-shortlist-k") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || (n != 0 && (n < 64 || n > 16384))) { err = "invalid --dflash-draft-shortlist-k (0 or 64..16384)"; return false; }
      opts.dflash_draft_shortlist_k = static_cast<int32_t>(n);
    } else if (arg == "--lm-head-shortlist-mode") {
      auto v = need_val(arg);
      if (v == "auto") opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Auto;
      else if (v == "1b2b") opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::OneTwoBit;
      else if (v == "2b") opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::TwoBit;
      else if (v == "off") opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
      else { err = "invalid --lm-head-shortlist-mode (expected auto, 1b2b, 2b, or off)"; return false; }
    } else if (arg == "--lm-head-shortlist-margin") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || f < 0.0) {
        err = "invalid --lm-head-shortlist-margin (expected >= 0.0)";
        return false;
      }
      opts.lm_head_shortlist_margin = f;
    } else if (arg == "--mlp-sparse-keep") {
      double f = 1.0;
      if (!parse_f64(need_val(arg), f) || !std::isfinite(f) || f < 0.1 || f > 1.0) {
        err = "invalid --mlp-sparse-keep (expected 0.1..1.0)";
        return false;
      }
      opts.mlp_sparse_keep = f;
    } else if (arg == "--solospec-sparse-draft") {
      double f = 1.0;
      if (!parse_f64(need_val(arg), f) || !std::isfinite(f) || f < 0.1 || f > 1.0) {
        err = "invalid --solospec-sparse-draft (expected 0.1..1.0)";
        return false;
      }
      opts.solospec_sparse_draft = f;
    } else if (arg == "--prefill-mode") {
      auto v = need_val(arg);
      if (v == "exact") opts.prefill_mode = kps::keel::MusePrefillQuantMode::Exact;
      else if (v == "iu8" || v == "iu8_g256") opts.prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu8G256;
      else if (v == "iu4") opts.prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu4G128;
      else { err = "invalid --prefill-mode (expected exact, iu8, or iu4)"; return false; }
    } else if (arg == "--prefill-iu4") {
      opts.prefill_mode = kps::keel::MusePrefillQuantMode::Had128Iu4G128;
    } else if (arg == "--prefill-shadow") {
      auto v = need_val(arg);
      if (v == "auto") opts.prefill_shadow = kps::keel::MusePrefillShadowMode::Auto;
      else if (v == "persistent") opts.prefill_shadow = kps::keel::MusePrefillShadowMode::Persistent;
      else if (v == "stream") opts.prefill_shadow = kps::keel::MusePrefillShadowMode::Stream;
      else { err = "invalid --prefill-shadow (expected auto, persistent, or stream)"; return false; }
    } else if (arg == "--embed-offload") {
      auto v = need_val(arg);
      if (v == "auto") opts.embed_offload = kps::keel::MuseEmbedOffloadMode::Auto;
      else if (v == "gpu") opts.embed_offload = kps::keel::MuseEmbedOffloadMode::Gpu;
      else if (v == "host") opts.embed_offload = kps::keel::MuseEmbedOffloadMode::Host;
      else { err = "invalid --embed-offload (expected auto, gpu, or host)"; return false; }
    } else if (arg == "--no-prefill-iu4") {
      opts.prefill_mode = kps::keel::MusePrefillQuantMode::Exact;
    } else if (arg == "--prefill-iu4-clip") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || f < 0.1 || f > 1.0) {
        err = "invalid --prefill-iu4-clip (expected 0.1..1.0)";
        return false;
      }
      opts.prefill_iu4_clip = f;
    } else if (arg == "--q8-tiles") {
      opts.q8_tiles = true;
    } else if (arg == "--no-q8-tiles") {
      opts.q8_tiles = false;
    } else if (arg == "--stream-alive-s") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 3600) { err = "invalid --stream-alive-s (seconds, 0 = off)"; return false; }
      opts.stream_alive_s = static_cast<int32_t>(n);
    } else if (arg == "--warm-reads") {
      const auto v = need_val(arg);
      if (!kps::serve::parse_read_order(v, opts.read_order)) { err = "invalid --warm-reads (turns|arrival|shortest)"; return false; }
    } else if (arg == "--wide-lookback") {
      opts.wide_lookback = true;
    } else if (arg == "--no-wide-lookback") {
      opts.wide_lookback = false;
    } else if (arg == "--prefill-iu4-q8-oproj") {
      opts.prefill_iu4_q8_oproj = true;
    } else if (arg == "--no-prefill-iu4-q8-oproj") {
      opts.prefill_iu4_q8_oproj = false;
    } else if (arg == "--prefix-snapshots") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 8) {
        err = "invalid --prefix-snapshots (expected 0..8)";
        return false;
      }
      opts.prefix_snapshots = static_cast<int32_t>(n);
    } else if (arg == "--kv-standby-idle-s") {
      const auto v = need_val(arg);
      int64_t n = -1;
      if (v != "auto" && (!parse_i64(v, n) || n < 0 || n > kps::keel::kMaxSlotIdleTtlS)) {
        err = "invalid --kv-standby-idle-s (expected auto, or seconds with 0 = off)";
        return false;
      }
      opts.kv_standby_idle_s = static_cast<int32_t>(n);
    } else if (arg == "--kv-standby-from") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 100) { err = "invalid --kv-standby-from (0..100)"; return false; }
      opts.kv_standby_from_pct = static_cast<int32_t>(n);
    } else if (arg == "--kv-standby-ram-mib") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > (int64_t{1} << 24)) {
        err = "invalid --kv-standby-ram-mib";
        return false;
      }
      opts.kv_standby_ram_mib = static_cast<int32_t>(n);
    } else if (arg == "--ferry-vault") {
      opts.ferry_vault_endpoint = std::string(need_val(arg));
    } else if (arg == "--ferry-tenant-salt") {
      opts.ferry_tenant_salt = std::string(need_val(arg));
      opts.ferry_tenant_salt_set = true;
    } else if (arg == "--ferry-auth-key") {
      opts.ferry_auth_key = std::string(need_val(arg));
      if (opts.ferry_auth_key.empty()) {
        err = "--ferry-auth-key cannot be empty";
        return false;
      }
    } else if (arg == "--ferry-auth-key-file") {
      if (!kps::keel::muse_ferry::ferry_read_auth_key_file(need_val(arg), opts.ferry_auth_key, err)) {
        return false;
      }
    } else if (arg == "--ferry-split-kv-min-tok") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 1048576) {
        err = "invalid --ferry-split-kv-min-tok";
        return false;
      }
      opts.ferry_split_kv_min_tok = static_cast<int32_t>(n);
    } else if (arg == "--ferry-split-kv-tail-tok") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 1048576) {
        err = "invalid --ferry-split-kv-tail-tok (expected >= 64)";
        return false;
      }
      opts.ferry_split_kv_tail_tok = static_cast<int32_t>(n);
    } else if (arg == "--prefill-sparse-pages") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 140) {
        err = "invalid --prefill-sparse-pages (expected 0..140)";
        return false;
      }
      opts.prefill_sparse_pages = static_cast<int32_t>(n);
    } else if (arg == "--dflash-live-tail") {
      opts.dflash_live_tail = true;
    } else if (arg == "--dflash-resume-sampled") {
      opts.dflash_resume_sampled = true;
    } else if (arg == "--draft-with-tools") {
      opts.draft_with_tools = true;
    } else if (arg == "--port") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(n);
    } else if (arg == "--ctx") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 64 || n > 1048576) { err = "invalid --ctx"; return false; }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--max-batch") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 4096) { err = "invalid --max-batch"; return false; }
      opts.max_batch = static_cast<int32_t>(n);
      opts.max_batch_set = true;
    } else if (arg == "--slots") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 128) { err = "invalid --slots (1..128)"; return false; }
      opts.slots = static_cast<int32_t>(n);
      opts.slots_set = true;
    } else if (arg == "--slot-idle-ttl-s") {
      if (!kps::keel::parse_slot_idle_ttl(need_val(arg), opts.slot_idle_ttl_s)) { err = "invalid --slot-idle-ttl-s (seconds, 0 or never)"; return false; }
    } else if (arg == "--slot-idle-default-s") {
      if (!kps::keel::parse_slot_idle_default(need_val(arg), opts.slot_idle_default_s)) { err = "invalid --slot-idle-default-s (seconds, 1 or more)"; return false; }
    } else if (arg == "--min-free-ram-mib") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --min-free-ram-mib"; return false; }
      opts.min_free_ram_mib = static_cast<int32_t>(n);
    } else if (arg == "--kv-pool-tokens") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --kv-pool-tokens"; return false; }
      opts.kv_pool_tokens = n;
      opts.kv_pool_tokens_set = true;
    } else if (arg == "--max-active-decode") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 128) { err = "invalid --max-active-decode (0..128)"; return false; }
      opts.max_active_decode = static_cast<int32_t>(n);
    } else if (arg == "--min-active-decode") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 128) { err = "invalid --min-active-decode (1..128)"; return false; }
      opts.min_active_decode = static_cast<int32_t>(n);
    } else if (arg == "--ration-legacy-steps") {
      opts.ration_legacy_steps = true;
    } else if (arg == "--no-ration-legacy-steps") {
      opts.ration_legacy_steps = false;
    } else if (arg == "--min-slot-tps") {
      double d = 0.0; if (!parse_f64(need_val(arg), d) || d < 0.0 || d > 100000.0) { err = "invalid --min-slot-tps"; return false; }
      opts.min_slot_tps = d;
    } else if (arg == "--read-floor-tps") {
      double d = 0.0; if (!parse_f64(need_val(arg), d) || d < -1.0 || d > 100000.0) { err = "invalid --read-floor-tps"; return false; }
      opts.read_floor_tps = d;
    } else if (arg == "--prefill-layer-groups") {
      int64_t n = 0;
      const auto v = need_val(arg);
      if (!parse_i64(v, n) || n < 1 || n > 52) {
        err = "invalid --prefill-layer-groups (expected 1..52): " + std::string(v);
        return false;
      }
      opts.prefill_layer_groups = static_cast<int32_t>(n);
    } else if (arg == "--swa-ring-cap") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 65536) { err = "invalid --swa-ring-cap"; return false; }
      opts.swa_ring_cap = static_cast<int32_t>(n);
    } else if (arg == "--device") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --device"; return false; }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--max-tokens") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 131072) { err = "invalid --max-tokens"; return false; }
      opts.max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--elastic-kv") opts.elastic_kv = true;
    else if (arg == "--no-elastic-kv") opts.elastic_kv = false;
    else if (arg == "--bench") opts.bench = true;
    else if (arg == "--bench-prefill-only") { opts.bench_prefill_only = true; opts.bench = true; }
    else if (arg == "--serve") opts.serve = true;
    else if (arg == "--self-test") opts.self_test = true;
    else { err = "unknown argument: " + std::string(arg); return false; }
    if (!err.empty()) return false;
  }
  if (!opts.assistant_dir.empty() && !opts.solospec_adapter_path.empty()) {
    err = "--assistant and --solospec-adapter cannot be used simultaneously";
    return false;
  }
  if (opts.dflash_resume_sampled &&
      (opts.assistant_dir.empty() || opts.mixed_tree || !opts.coupled_gumbel || opts.dflash_tree_max_nodes() < 8)) {
    err = "--dflash-resume-sampled requires --assistant, coupled trees with >=8 nodes and no mixed split";
    return false;
  }
  if (!opts.kv_pool_tokens_set) {
    if (const char* kp = std::getenv("ANNUL_TOTAL_GLOB_KV_TOKENS"); kp && *kp) {
      int64_t n = 0;
      if (!parse_i64(kp, n) || n < 0) {
        err = "invalid ANNUL_TOTAL_GLOB_KV_TOKENS: " + std::string(kp);
        return false;
      }
      opts.kv_pool_tokens = n;
    }
  }
  if (opts.bench && !opts.slots_set && opts.slots < 32) {
    opts.slots = 32;
  }
  if (opts.bench && !opts.loop_exit_eps_set && !opts.loop_sidecar_path.empty()) {
    // Bench must measure the loop the way it is served, with 0.05.
    // An explicit --loop-exit-eps (even 0) still wins, and serving is unchanged.
    opts.loop_exit_eps = 0.05;
  }
  if (!opts.ferry_vault_endpoint.empty()) {
    if (!opts.ferry_tenant_salt_set || opts.ferry_tenant_salt.empty() ||
        opts.ferry_tenant_salt == "annul-ferry-v1") {
      err = "--ferry-vault requires an explicit non-default --ferry-tenant-salt";
      return false;
    }
#if ANNUL_FERRY_HAS_POSIX_SOCKETS
    if (!kps::keel::muse_ferry::ferry_is_loopback_endpoint(opts.ferry_vault_endpoint) &&
        opts.ferry_auth_key.empty()) {
      err = "non-loopback --ferry-vault requires --ferry-auth-key or --ferry-auth-key-file";
      return false;
    }
#endif
  }
  if (!opts.biweave_vision_trunk_path.empty() && !opts.biweave_vision_proj_path.empty() &&
      !opts.user_set_grounded_vis) {
    opts.grounded_vision_facts = true;
  }
  if (!opts.biweave_audio_trunk_path.empty() && !opts.biweave_audio_proj_path.empty()) {
    if (!opts.user_set_grounded_aud) opts.grounded_audio_facts = true;
    if (opts.ast_model_dir.empty() && !opts.disable_ast_auto_discover) {
      opts.ast_model_dir = kps::serve::discover_sibling_ced_tiny(opts.biweave_audio_trunk_path);
    }
  }
  if (!opts.biweave_tts_url.empty()) {
    kps::keel::biweave_tts::ParsedLoopbackUrl parsed_tts{};
    if (!kps::keel::biweave_tts::parse_and_validate_loopback_tts_url(
            opts.biweave_tts_url, parsed_tts, err)) {
      return false;
    }
  }
  if (opts.model_dir.empty() && !opts.self_test) { err = "--model is required"; return false; }
  return true;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 16);
  const auto is_cont = [](unsigned char b) noexcept { return (b & 0xC0u) == 0x80u; };
  constexpr const char* kReplacementUtf8 = "\xEF\xBF\xBD";  // U+FFFD
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80u) {
      switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
      ++i;
      continue;
    }
    // Validate UTF-8 multi-byte sequence (RFC 8259 / Unicode 3.9); replace ill-formed bytes with U+FFFD.
    if (c >= 0xC2u && c <= 0xDFu && i + 1 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if (is_cont(b1)) {
        out.append(s.data() + i, 2);
        i += 2;
        continue;
      }
    } else if (c >= 0xE0u && c <= 0xEFu && i + 2 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const bool valid_b1 = (c == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                          : (c == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)  // reject UTF-16 surrogates
                                         : is_cont(b1);
      if (valid_b1 && is_cont(b2)) {
        out.append(s.data() + i, 3);
        i += 3;
        continue;
      }
    } else if (c >= 0xF0u && c <= 0xF4u && i + 3 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      const bool valid_b1 = (c == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                          : (c == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)  // reject > U+10FFFF
                                         : is_cont(b1);
      if (valid_b1 && is_cont(b2) && is_cont(b3)) {
        out.append(s.data() + i, 4);
        i += 4;
        continue;
      }
    }
    out += kReplacementUtf8;
    ++i;
  }
  return out;
}

const std::string& process_boot_nonce() {
  static const std::string kNonce = []() {
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    const uint64_t pid = static_cast<uint64_t>(::getpid());
    const uint64_t mix = ns ^ (pid * 0x9e3779b97f4a7c15ULL);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llx", static_cast<unsigned long long>(mix));
    return std::string(buf);
  }();
  return kNonce;
}

std::string format_muse_tool_call_id(uint64_t req_seq, size_t idx) {
  return "call_muse_" + process_boot_nonce() + "_" +
         std::to_string(req_seq) + "_" + std::to_string(idx);
}

std::string format_muse_tool_call_json(
    uint64_t req_seq,
    size_t idx,
    std::string_view name,
    std::string_view arguments,
    bool include_index) {
  std::ostringstream oss;
  oss << "{";
  if (include_index) oss << "\"index\":" << idx << ",";
  oss << "\"id\":\"" << format_muse_tool_call_id(req_seq, idx)
      << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(name)
      << "\",\"arguments\":\"" << json_escape(arguments) << "\"}}";
  return oss.str();
}

// Makers' card defaults for Muse Glimmer 1.5: temperature=1.0, top_p=0.95, top_k=64.
struct SamplingConfig {
  double temperature = 1.0;
  double top_p = 0.95;
  double min_p = 0.0;
  int32_t top_k = 64;
  uint64_t seed = 0u;
  bool seeded = false;
};

// Applies top_k -> min_p -> top_p truncation over descending (prob, token_id) pairs.
size_t nucleus_keep_count(
    const std::vector<std::pair<float, int32_t>>& probs,
    const SamplingConfig& cfg) noexcept {
  size_t keep = probs.size();
  if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < keep) {
    keep = static_cast<size_t>(cfg.top_k);
  }
  if (cfg.min_p > 0.0 && keep > 1) {
    const float thresh = static_cast<float>(cfg.min_p) * probs[0].first;
    size_t mp_keep = 1;
    while (mp_keep < keep && probs[mp_keep].first >= thresh) ++mp_keep;
    keep = mp_keep;
  }
  if (cfg.top_p > 0.0 && cfg.top_p < 1.0 && keep > 1) {
    double ktot = 0.0;
    for (size_t i = 0; i < keep; ++i) ktot += probs[i].first;
    double cum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      cum += probs[i].first / std::max(1e-30, ktot);
      if (cum >= cfg.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  return keep;
}

int32_t sample_from_sorted_probs(
    std::vector<std::pair<float, int32_t>>& probs,
    double sum,
    int32_t best,
    const SamplingConfig& cfg,
    std::mt19937_64& rng) {
  if (probs.empty() || sum <= 0.0 || !std::isfinite(sum)) return best;
  const size_t keep = nucleus_keep_count(probs, cfg);
  double ksum = 0.0;
  for (size_t i = 0; i < keep; ++i) ksum += probs[i].first;
  std::uniform_real_distribution<double> u(0.0, ksum);
  double r = u(rng);
  for (size_t i = 0; i < keep; ++i) {
    r -= probs[i].first;
    if (r <= 0.0) return probs[i].second;
  }
  return probs[keep - 1].second;
}

template <typename IdAtFn>
int32_t sample_logits_indexed(
    int32_t count,
    std::span<const float> logits,
    IdAtFn&& id_at,
    const SamplingConfig& cfg,
    std::mt19937_64& rng) {
  if (count <= 0) return 0;
  auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  };
  if (cfg.temperature <= 1e-6) {
    int32_t best = 0;
    bool have = false;
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < count; ++i) {
      const float v = logits[static_cast<size_t>(i)];
      const int32_t tok = id_at(i);
      if (std::isfinite(v) && (!have || v > max_l || (v == max_l && tok < best))) {
        max_l = v;
        best = tok;
        have = true;
      }
    }
    return best;
  }

  const float inv_t = static_cast<float>(1.0 / cfg.temperature);
  std::vector<std::pair<float, int32_t>> probs;
  int32_t best = 0;
  double sum = 0.0;

  if (cfg.top_k > 0 && cfg.top_k < count) {
    const size_t K = static_cast<size_t>(cfg.top_k);
    probs.reserve(K);
    for (int32_t i = 0; i < count; ++i) {
      const float v = logits[static_cast<size_t>(i)];
      if (probs.size() < K) {
        if (!std::isfinite(v)) continue;
        probs.emplace_back(v, id_at(i));
        if (probs.size() == K) std::make_heap(probs.begin(), probs.end(), better);
      } else {
        if (!(v >= probs.front().first) || !std::isfinite(v)) continue;
        const std::pair<float, int32_t> cand{v, id_at(i)};
        if (better(cand, probs.front())) {
          std::pop_heap(probs.begin(), probs.end(), better);
          probs.back() = cand;
          std::push_heap(probs.begin(), probs.end(), better);
        }
      }
    }
    if (probs.empty()) return 0;
    std::sort(probs.begin(), probs.end(), better);
    const float max_l = probs[0].first;
    best = probs[0].second;
    size_t write = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
      const float z = (probs[i].first - max_l) * inv_t;
      if (z > -20.0f) {
        const float p = std::exp(z);
        probs[write++] = {p, probs[i].second};
        sum += p;
      }
    }
    probs.resize(write);
  } else {
    bool have = false;
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < count; ++i) {
      const float v = logits[static_cast<size_t>(i)];
      if (std::isfinite(v) && (!have || v > max_l)) {
        max_l = v;
        best = id_at(i);
        have = true;
      }
    }
    if (!have) return 0;
    probs.reserve(static_cast<size_t>(std::min(256, count)));
    const float logit_floor = max_l - 20.0f * static_cast<float>(cfg.temperature);
    for (int32_t i = 0; i < count; ++i) {
      const float v = logits[static_cast<size_t>(i)];
      if (!(v > logit_floor) || !std::isfinite(v)) continue;
      const float p = std::exp((v - max_l) * inv_t);
      probs.emplace_back(p, id_at(i));
      sum += p;
    }
    std::sort(probs.begin(), probs.end(), better);
  }
  return sample_from_sorted_probs(probs, sum, best, cfg, rng);
}

int32_t sample_logits_span(
    std::span<const float> logits,
    const SamplingConfig& cfg,
    std::mt19937_64& rng) {
  return sample_logits_indexed(
      static_cast<int32_t>(logits.size()), logits, [](int32_t i) { return i; }, cfg, rng);
}

int32_t sample_shortlist_span(
    std::span<const int32_t> ids,
    std::span<const float> logits,
    const SamplingConfig& cfg,
    std::mt19937_64& rng) {
  const int32_t count = static_cast<int32_t>(std::min(ids.size(), logits.size()));
  return sample_logits_indexed(
      count, logits, [&](int32_t i) { return ids[static_cast<size_t>(i)]; }, cfg, rng);
}

uint64_t make_unseeded_rng_seed() {
  static std::atomic<uint64_t> seq{1};
  uint64_t x = static_cast<uint64_t>(std::random_device{}());
  x ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  x ^= seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull;
  // SplitMix64 finalizer so simultaneous unseeded callers get independent streams.
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// What one token writes in an answer. Only a control token ends a message or opens a header: where she spells one letter
// by letter, as in a file about this form, each `<` carries a byte no text can hold until her words are handed over.
constexpr char kSpelled = '\xFF';

std::string muse_answer_piece(const kps::keel::TokenizerTable& tok, uint64_t id) {
  std::string piece = kps::keel::detokenize_ids(tok, {id});
  if (kps::keel::is_control_token(tok, id)) return piece;
  for (size_t p = 0; (p = piece.find('<', p)) != std::string::npos; p += 2) piece.insert(p + 1, 1, kSpelled);
  return piece;
}

std::string muse_answer_text(const kps::keel::TokenizerTable& tok, const std::vector<uint64_t>& ids) {
  std::string raw;
  for (const auto id : ids) raw += muse_answer_piece(tok, id);
  return raw;
}

std::string her_words(std::string_view text) {
  std::string out(text);
  out.erase(std::remove(out.begin(), out.end(), kSpelled), out.end());
  return out;
}

// Parse Muse Glimmer 1.5 recipient channel output:
//   to=self<|message|>...<|eom|>
//   to=user<|message|>...<|eot|>
//   to=<tool_name><|message|>{...}<|eom|>/<|eot|>
struct MuseParsedOutput {
  std::string reasoning;
  std::string content;
  struct ToolCall { std::string name; std::string arguments; };
  std::vector<ToolCall> tool_calls;
};
using MuseToolSchemas = std::map<std::string, std::string>;  // each offered tool's parameters, by its name

// Extract attribute value for `name="..."` (quoted) or `name=...` (unquoted, delimited by ws/>/") inside [pos, limit).
std::string parse_xml_name_attr(std::string_view body, size_t pos, size_t limit) {
  size_t search = pos;
  size_t np = std::string_view::npos;
  while (search < limit) {
    const size_t hit = body.find("name=", search);
    if (hit == std::string_view::npos || hit >= limit) break;
    if (hit == pos ||
        body[hit - 1] == ' ' || body[hit - 1] == '\t' || body[hit - 1] == '\n' ||
        body[hit - 1] == '\r' || body[hit - 1] == '<') {
      np = hit;
      break;
    }
    search = hit + 5;
  }
  if (np == std::string_view::npos) return {};
  size_t vs = np + 5;
  if (vs >= limit) return {};
  if (body[vs] == '"') {
    ++vs;
    const size_t nq = body.find('"', vs);
    if (nq != std::string_view::npos && nq < limit) return std::string(body.substr(vs, nq - vs));
    return {};
  }
  size_t ve = vs;
  while (ve < limit && body[ve] != ' ' && body[ve] != '\t' && body[ve] != '\r' &&
         body[ve] != '\n' && body[ve] != '>' && body[ve] != '"' && body[ve] != '/') {
    ++ve;
  }
  return (ve > vs) ? std::string(body.substr(vs, ve - vs)) : std::string{};
}

size_t find_invoke_open(std::string_view body, size_t from) {
  size_t best = std::string_view::npos;
  const size_t ai = body.find("<atem:invoke", from);
  if (ai != std::string_view::npos) best = ai;
  size_t search = from;
  while (search < body.size()) {
    const size_t fi = body.find("<function", search);
    if (fi == std::string_view::npos || fi >= best) break;
    const size_t after = fi + 9;
    if (after < body.size() &&
        (body[after] == ' ' || body[after] == '\t' || body[after] == '\n' ||
         body[after] == '\r' || body[after] == '>')) {
      best = fi;
      break;
    }
    search = after;
  }
  return best;
}

size_t find_invoke_close(std::string_view body, size_t from, size_t* out_len) {
  const size_t c1 = body.find("</atem:invoke>", from);
  const size_t c2 = body.find("</function>", from);
  if (c1 == std::string_view::npos && c2 == std::string_view::npos) {
    *out_len = 0;
    return std::string_view::npos;
  }
  if (c1 <= c2) {
    *out_len = 14;
    return c1;
  }
  *out_len = 11;
  return c2;
}

// A value's text as the JSON its tool's schema means.
std::string muse_value_json(std::string_view schema, const std::string& name, std::string_view text) {
  const auto json = kps::serve::tool_value_as_json(schema, name, text);
  return json ? *json : "\"" + json_escape(text) + "\"";
}

// The fields of a call as one JSON object, left open when the call was cut.
std::string muse_arguments_json(const std::vector<std::pair<std::string, std::string>>& values, bool whole) {
  std::string args = "{";
  for (const auto& [name, value] : values) {
    if (args.size() > 1) args += ',';
    args += "\"" + json_escape(name) + "\":" + value;
  }
  return whole ? args + "}" : args;
}

bool takes_one_value(std::string_view schema) {
  try {
    const auto properties = kps::serve::tool_value_detail::field(schema, "properties");
    return properties && kps::serve::native_json_wire::object(*properties).size() == 1;
  } catch (const std::exception&) {
    return false;
  }
}

// The frame a call stands in. Between a closed call and the next, these tags are neither's words.
constexpr std::string_view kCallFrames[] = {"<atem:function_calls>", "</atem:function_calls>"};

// Words may stand before a call or between two. A tag there that frames no call is another form's, or a value's outside any
// block, and what follows it may be inside that value.
bool only_frames(std::string_view between) {
  for (size_t at = between.find('<'); at != std::string_view::npos; at = between.find('<', at + 1)) {
    const auto tag = between.substr(at);
    const auto is = [&](std::string_view frame) { return tag.starts_with(frame); };
    if (std::none_of(std::begin(kCallFrames), std::end(kCallFrames), is) && !is("</atem:invoke>") && !is("</function>")) return false;
  }
  return true;
}

// Whether `s` is only what may close a call after its last value; when the limit cut her there, a beginning of it.
bool only_closes_call(std::string_view s, bool cut) {
  const auto skip = [&] { s.remove_prefix(std::min(s.find_first_not_of(" \n\r\t"), s.size())); };
  bool left = false;
  const auto take = [&](std::string_view tag) {
    skip();
    if (s.starts_with(tag)) s.remove_prefix(tag.size());
    else if (cut && !s.empty() && tag.starts_with(s)) left = true;
    else return false;
    return true;
  };
  (void)(take("</atem:invoke>") || take("</function>"));
  if (!left) (void)take("</atem:function_calls>");
  skip();
  return left || s.empty();
}

// Where the value that starts at `from` ends. Its text may spell the closing tag too, as a file about this form does, so
// a closer counts where the form goes on behind it: to the call's end, or to another value. Our hands take one value and
// no other, so theirs runs to the call's end. Where no closer stands so, the first one is it, or none is when the limit
// cut her: the value was still being written.
// This rule and MuseToolConstraint::value_ended must agree; test_the_rule_and_the_parser_agree holds them together.
size_t atem_value_end(std::string_view body, size_t from, bool only_value, bool cut) {
  constexpr std::string_view kOpen = "<atem:parameter", kClose = "</atem:parameter>";
  const auto skip = [](std::string_view& s) { s.remove_prefix(std::min(s.find_first_not_of(" \n\r\t"), s.size())); };
  const size_t first = body.find(kClose, from);
  for (size_t at = first; at != std::string_view::npos; at = body.find(kClose, at + kClose.size())) {
    auto behind = body.substr(at + kClose.size());
    if (only_closes_call(behind, cut)) return at;
    if (only_value) continue;
    skip(behind);
    if (behind.starts_with(kOpen) || find_invoke_open(behind, 0) == 0 || (cut && kOpen.starts_with(behind))) return at;
    size_t close_len = 0;
    if (find_invoke_close(behind, 0, &close_len) != 0) continue;
    behind.remove_prefix(close_len);
    skip(behind);
    const auto frame = [&] {
      return std::find_if(std::begin(kCallFrames), std::end(kCallFrames), [&](auto tag) { return behind.starts_with(tag); });
    };
    for (auto tag = frame(); tag != std::end(kCallFrames); tag = frame()) {
      behind.remove_prefix(tag->size());
      skip(behind);
    }
    if (find_invoke_open(behind, 0) == 0) return at;
  }
  return cut ? std::string_view::npos : first;
}

// The arguments of one <atem:invoke> (or <function>) block, read value by value from `pos`, so that nothing written
// inside a value is taken for the form around it. The tool's own schema says what each value is. `pos` ends past the block.
// `unread`: the block holds words this form has no place for, a tag spelled another way or a body with no values at all.
std::string read_atem_arguments(std::string_view body, size_t& pos, std::string_view schema, bool cut, bool& unread) {
  constexpr std::string_view kOpen = "<atem:parameter", kClose = "</atem:parameter>";
  std::vector<std::pair<std::string, std::string>> values;
  std::string beside;  // what stands between the values
  bool whole = !cut;
  const bool only_value = takes_one_value(schema);
  while (true) {
    size_t close_len = 0;
    const size_t close = find_invoke_close(body, pos, &close_len);
    const size_t next = find_invoke_open(body, pos);
    const size_t param = body.find(kOpen, pos);
    if (param == std::string_view::npos || std::min(close, next) < param) {  // its close, or the next call begins
      const bool ends = std::min(close, next) != std::string_view::npos;
      whole = whole || ends;
      unread = !ends && values.empty();  // opened, and no more
      beside += body.substr(pos, std::min({close, next, body.find("</atem:function_calls>", pos), body.size()}) - pos);
      pos = close < next ? close + close_len : std::min(next, body.size());
      break;
    }
    const size_t tag_end = body.find('>', param);
    if (tag_end == std::string_view::npos) {  // a tag left unfinished
      beside += body.substr(pos);
      pos = body.size();
      break;
    }
    const std::string name = parse_xml_name_attr(body, param, tag_end);
    beside += body.substr(pos, param - pos);
    const size_t from = tag_end + 1;
    size_t to = atem_value_end(body, from, only_value, cut);
    const bool closed = to != std::string_view::npos;
    const bool cut_here = !closed && cut;
    pos = closed ? to + kClose.size() : body.size();
    if (!closed) {
      to = body.size();
      if (!cut) {  // she closed the call around it: the value ends there, and the newline before that is the form's
        to = std::min({to, find_invoke_close(body, from, &close_len), body.find("</atem:function_calls>", from)});
        pos = to;
        if (to < body.size() && to > from && body[to - 1] == '\n') --to;
      }
    }
    if (name.empty()) {
      beside += '<';
      continue;
    }
    const std::string_view text = body.substr(from, to - from);
    std::string value = cut_here ? "\"" + json_escape(text) : muse_value_json(schema, name, text);
    const auto said = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == name; });
    if (said != values.end()) said->second = std::move(value);  // said twice, the last stands, and a key is written once
    else values.emplace_back(name, std::move(value));
  }
  unread = unread || beside.find('<') != std::string::npos ||
           (values.empty() && beside.find_first_not_of(" \n\r\t") != std::string::npos);
  return muse_arguments_json(values, whole);
}

// One message to a tool, as OpenAI tool calls: Muse's own <atem:function_calls> block (its <function name=...> and bare
// <atem:parameter> spellings too), a JSON object as she wrote it, another form's tags where they are plainly this call, or
// one raw text. A body not read whole goes on as the text it is, for the reader to see, never with something missing. `cut`: the token limit fell inside the
// message. Its arguments are then left open where she stopped, so no reader takes them for a whole call.
void append_muse_tool_calls(
    const std::string& recipient,
    const std::string& body,
    const MuseToolSchemas& tools,
    bool cut,
    std::vector<MuseParsedOutput::ToolCall>& dst) {
  const auto schema_of = [&](const std::string& name) -> std::string_view {
    const auto it = tools.find(name);
    return it == tools.end() ? std::string_view{} : std::string_view(it->second);
  };
  const size_t start = std::min(body.find_first_not_of(" \n\r\t"), body.size());
  if (body.compare(start, 1, "{") == 0) {
    dst.push_back({recipient, body.substr(start)});
    return;
  }
  // A raw text opens with its own `*** ` line, and a tag inside it is a line of some file.
  if (body.compare(start, 4, "*** ") != 0) {
    const size_t before = dst.size();
    size_t pos = find_invoke_open(body, start);
    bool unread = pos != std::string::npos && !only_frames(std::string_view(body).substr(start, pos - start));
    if (pos == std::string::npos && (pos = body.find("<atem:parameter")) != std::string::npos) {
      std::string args = read_atem_arguments(body, pos, schema_of(recipient), cut, unread);
      dst.push_back({recipient, std::move(args)});
      pos = std::string::npos;
    }
    while (pos != std::string::npos && !unread) {
      const size_t tag_end = body.find('>', pos);
      if (tag_end == std::string::npos) break;
      std::string name = parse_xml_name_attr(body, pos, tag_end);
      if (name.empty()) name = recipient;
      if (name != recipient && !tools.empty() && tools.count(name) == 0) unread = true;  // no such tool was offered
      if (unread) break;
      pos = tag_end + 1;
      std::string args = read_atem_arguments(body, pos, schema_of(name), cut, unread);
      dst.push_back({std::move(name), std::move(args)});
      const size_t next = find_invoke_open(body, pos);
      unread = unread || (next != std::string::npos && !only_frames(std::string_view(body).substr(pos, next - pos)));
      pos = next;
    }
    if (dst.size() > before && !unread) return;
    dst.resize(before);
    if (const auto call = cut ? std::nullopt : kps::serve::read_spelled_call(body, recipient, schema_of(recipient))) {
      std::vector<std::pair<std::string, std::string>> values;
      for (const auto& [name, text] : call->fields) values.emplace_back(name, muse_value_json(schema_of(recipient), name, text));
      dst.push_back({recipient, call->object.empty() ? muse_arguments_json(values, /*whole=*/true) : call->object});
      return;
    }
  }
  dst.push_back({recipient, "{\"input\":\"" + json_escape(body) + (cut ? "" : "\"}")});
}

// A header still being written, whatever the length of the tool's name: never words for the reader.
bool muse_header_open(std::string_view s) {
  return std::string_view("to=").starts_with(s.substr(0, 3)) && s.find_first_of(" \n\r\t") == std::string_view::npos;
}

// `cut`: the token limit ended the answer, so a message still open at its end was cut there.
MuseParsedOutput parse_muse_channels(
    const std::string& raw,
    std::string_view initial_recipient = {},
    const MuseToolSchemas& tools = {},
    bool cut = false) {
  MuseParsedOutput out{};
  size_t pos = 0;
  bool use_initial = !initial_recipient.empty();
  while (pos < raw.size()) {
    std::string recipient = "user";
    if (use_initial) {
      recipient = std::string(initial_recipient);
      use_initial = false;
    } else {
      while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\n' || raw[pos] == '\r')) ++pos;
      if (raw.compare(pos, 9, "<|start|>") == 0) pos += 9;
      if (raw.compare(pos, 9, "assistant") == 0) pos += 9;
      while (pos < raw.size() && raw[pos] == ' ') ++pos;

      const size_t msg_tag = raw.find("<|message|>", pos);
      if (msg_tag == std::string::npos) {
        if (muse_header_open(std::string_view(raw).substr(pos))) break;
      } else if (raw.compare(pos, 3, "to=") == 0) {
        recipient = raw.substr(pos + 3, msg_tag - pos - 3);
        pos = msg_tag + 11;
      } else if (msg_tag - pos < 64) {
        pos = msg_tag + 11;
      }
    }

    size_t end_eom = raw.find("<|eom|>", pos);
    size_t end_eot = raw.find("<|eot|>", pos);
    size_t end_pos = std::min(end_eom, end_eot);
    const std::string body = her_words(std::string_view(raw).substr(pos, end_pos == std::string::npos ? end_pos : end_pos - pos));

    if (recipient == "self") {
      if (!out.reasoning.empty()) out.reasoning += "\n";
      out.reasoning += body;
    } else if (recipient == "user" || recipient == "commentary") {
      if (!out.content.empty() && !body.empty()) out.content += "\n";
      out.content += body;
    } else if (end_pos != std::string::npos || !body.empty()) {
      append_muse_tool_calls(recipient, body, tools, cut && end_pos == std::string::npos, out.tool_calls);
    }

    if (end_pos == std::string::npos) break;
    pos = end_pos + 7;  // len("<|eom|>") == len("<|eot|>") == 7
  }
  return out;
}

// What an answer says it ended by, streamed or not. Calls name it only when the mind itself stopped: at the token limit
// the last of them may be cut, and `length` is how the reader knows.
std::string finish_of(bool has_calls, const std::string& reason) {
  return has_calls && reason == "stop" ? "tool_calls" : reason;
}

// Incremental O(N) streaming parser for Muse Glimmer 1.5 channels.
// Emits live deltas for `reasoning` (to=self), `content` (to=user), and complete `tool_calls`.
class MuseStreamChannelParser {
 public:
  struct Delta {
    std::string reasoning;
    std::string content;
    std::vector<MuseParsedOutput::ToolCall> tool_calls;
  };

  void start_with_recipient(std::string recipient) {
    recipient_ = std::move(recipient);
    state_ = State::Body;
    tool_acc_.clear();
  }

  // The tools the request offers; they outlive the parser.
  void offer(const MuseToolSchemas& tools) { tools_ = &tools; }

  Delta feed(std::string_view chunk) {
    const bool was_self = (state_ == State::Body && recipient_ == "self");
    Delta out{};
    buf_.append(chunk.data(), chunk.size());
    process(out, /*eof=*/false);
    const bool now_self = (state_ == State::Body && recipient_ == "self");
    if ((!chunk.empty() && was_self && now_self) || (!was_self && !out.reasoning.empty())) {
      ++reasoning_tokens_;
    }
    return out;
  }

  // `cut`: the token limit ended the answer.
  Delta finish(bool cut = false) {
    const bool was_self = (state_ == State::Body && recipient_ == "self");
    cut_ = cut;
    Delta out{};
    process(out, /*eof=*/true);
    if (!was_self && !out.reasoning.empty()) {
      ++reasoning_tokens_;
    }
    return out;
  }

  [[nodiscard]] int32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }
  [[nodiscard]] bool in_self_body() const noexcept { return state_ == State::Body && recipient_ == "self"; }
  [[nodiscard]] bool in_structured_body() const noexcept { return state_ == State::Body && recipient_ != "self"; }

 private:
  enum class State { Header, Body };
  State state_ = State::Header;
  std::string recipient_ = "user";
  std::string buf_;
  std::string tool_acc_;
  inline static const MuseToolSchemas kNoTools{};
  const MuseToolSchemas* tools_ = &kNoTools;
  bool cut_ = false;
  int32_t reasoning_tokens_ = 0;

  void emit_body(std::string_view as_written, Delta& out) {
    const std::string text = her_words(as_written);
    if (recipient_ == "self") {
      out.reasoning += text;
    } else if (recipient_ == "user" || recipient_ == "commentary") {
      out.content += text;
    } else {
      tool_acc_ += text;
    }
  }

  void flush_tool(Delta& out, bool cut) {
    if (recipient_ != "self" && recipient_ != "user" && recipient_ != "commentary") {
      append_muse_tool_calls(recipient_, tool_acc_, *tools_, cut, out.tool_calls);
      tool_acc_.clear();
    }
  }

  void process(Delta& out, bool eof) {
    while (!buf_.empty()) {
      if (state_ == State::Header) {
        size_t pos = 0;
        while (pos < buf_.size() && (buf_[pos] == ' ' || buf_[pos] == '\n' || buf_[pos] == '\r')) ++pos;
        if (pos > 0) buf_.erase(0, pos);
        if (buf_.empty()) break;
        if (buf_.compare(0, 9, "<|start|>") == 0) { buf_.erase(0, 9); continue; }
        if (buf_.compare(0, 9, "assistant") == 0) { buf_.erase(0, 9); continue; }

        const size_t msg_tag = buf_.find("<|message|>");
        if (msg_tag != std::string::npos) {
          std::string hdr = buf_.substr(0, msg_tag);
          if (hdr.compare(0, 3, "to=") == 0) {
            recipient_ = hdr.substr(3);
          } else {
            recipient_ = "user";
          }
          buf_.erase(0, msg_tag + 11);
          tool_acc_.clear();
          state_ = State::Body;
          continue;
        }
        // Wait for header tag unless clearly plain text or EOF.
        const bool header_open = muse_header_open(buf_);
        const bool maybe_hdr =
            (buf_.size() < 48) &&
            (buf_[0] == '<' || buf_[0] == 'a' || buf_[0] == 't');
        if (!eof && (header_open || maybe_hdr)) break;
        if (header_open) {
          buf_.clear();
          break;
        }
        recipient_ = "user";
        state_ = State::Body;
        continue;
      }

      // State::Body — scan for <|eom|> or <|eot|>.
      const size_t end_eom = buf_.find("<|eom|>");
      const size_t end_eot = buf_.find("<|eot|>");
      const size_t end_pos = std::min(end_eom, end_eot);
      if (end_pos != std::string::npos) {
        emit_body(std::string_view(buf_).substr(0, end_pos), out);
        flush_tool(out, /*cut=*/false);
        buf_.erase(0, end_pos + 7);
        state_ = State::Header;
        continue;
      }

      if (eof) {
        emit_body(buf_, out);
        flush_tool(out, cut_);
        buf_.clear();
        break;
      }

      // Keep up to 7 trailing bytes in case a partial <|eom|> or <|eot|> spans chunks,
      // and avoid splitting a multi-byte UTF-8 sequence.
      constexpr size_t kGuard = 7u;
      if (buf_.size() <= kGuard) break;
      const size_t raw_safe = buf_.size() - kGuard;
      const size_t utf8_safe = kps::serve::native_json_wire::utf8_complete_prefix(
          std::string_view(buf_).substr(0, raw_safe));
      if (utf8_safe == 0) break;
      emit_body(std::string_view(buf_).substr(0, utf8_safe), out);
      buf_.erase(0, utf8_safe);
      break;
    }
  }
};

using kps::serve::ToolChoiceMode;

// A day as year, month and day in one number, by the clock of the box.
int32_t muse_day_number(std::time_t at) {
  std::tm local{};
  localtime_r(&at, &local);
  return (local.tm_year + 1900) * 10000 + (local.tm_mon + 1) * 100 + local.tm_mday;
}

std::string muse_day_words(kps::serve::MuseFrame frame, int32_t day) {
  std::tm tm{};
  tm.tm_year = day / 10000 - 1900;
  tm.tm_mon = day / 100 % 100 - 1;
  tm.tm_mday = day % 100;
  (void)timegm(&tm);  // names the weekday
  return kps::serve::muse_day(frame, tm);
}

struct ParsedChatRequest {
  kps::serve::MusePage page;
  kps::serve::MuseFrame frame = kps::serve::MuseFrame::Today;
  std::string effort;
  int32_t thinking_answer_room = -1;  // -1 = use server --thinking-answer-room; 0 = off; >0 = reserve post-reasoning tokens
  int32_t max_tokens = 8192;
  SamplingConfig sampling{};
  bool stream = false;
  bool include_usage = false;
  bool exclude_reasoning = false;
  bool parallel_tool_calls = true;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;
  std::vector<std::string> offered_tool_names;
  MuseToolSchemas tool_schemas;
  std::vector<std::string> stop_seqs;
  std::vector<kps::keel::muse_vision::PreprocessedMuseImage> images;
  std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip> biweave_clips;
  std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord> biweave_audio_chunks;
  std::vector<kps::serve::MuseMediaOrderItem> media_order;
  kps::serve::dory2::Dory2ChatAudioOutputSpec audio_out{};
  uint64_t vision_sig = 0u;
  [[nodiscard]] bool has_images() const noexcept { return !images.empty() || !biweave_clips.empty(); }
  [[nodiscard]] bool has_audio() const noexcept { return !biweave_audio_chunks.empty(); }
  [[nodiscard]] bool has_multimodal() const noexcept { return has_images() || has_audio(); }
  std::string scope_key;     // whose call it is; what is kept of it meets only calls of the same owner. Empty: the shared one
  bool cache_prompt = true;  // false: nothing kept is read for it, and nothing of it is kept
  int32_t cache_ttl_s = 0;   // how long what is kept of it may stay idle; 0: as long as the serve allows

  bool tool_constraint_active() const noexcept {
    return tool_choice != ToolChoiceMode::Auto || !offered_tool_names.empty();
  }
};

struct MuseSpecialTokens {
  int32_t start_id{-1};
  int32_t message_id{-1};
  int32_t eom_id{-1};
  int32_t eot_id{-1};
  int32_t eos_id{-1};

  static int32_t find_id(const kps::keel::TokenizerTable& tok, std::string_view piece) {
    if (!tok.loaded) return -1;
    if (auto it = tok.piece_to_id.find(std::string(piece)); it != tok.piece_to_id.end()) {
      return static_cast<int32_t>(it->second);
    }
    return -1;
  }

  static MuseSpecialTokens resolve(
      const kps::keel::TokenizerTable& tok,
      const kps::keel::MuseGlimmerArchConfig& arch) {
    MuseSpecialTokens s{};
    s.start_id = find_id(tok, "<|start|>");
    s.message_id = find_id(tok, "<|message|>");
    s.eom_id = find_id(tok, "<|eom|>");
    s.eot_id = (arch.eot_token_id >= 0) ? arch.eot_token_id : find_id(tok, "<|eot|>");
    s.eos_id = (arch.eos_token_id >= 0) ? arch.eos_token_id : find_id(tok, "<|end_of_text|>");
    return s;
  }
};

// Exact token-trie recipient and <atem:invoke name="..."> constraint for Muse Glimmer 1.5.
class MuseToolConstraint {
 public:
  bool init(const kps::keel::TokenizerTable& tok,
            const MuseSpecialTokens& special,
            const ParsedChatRequest& req,
            std::string& err) {
    reset();
    special_ = special;
    mode_ = req.tool_choice;
    parallel_tool_calls_ = req.parallel_tool_calls;
    if (!req.tool_constraint_active()) return true;
    if (!tok.loaded || !tok.encode_ready) {
      err = "tokenizer not ready for tool_choice constraint enforcement";
      return false;
    }
    if (special_.start_id < 0 || special_.message_id < 0 || special_.eom_id < 0 || special_.eot_id < 0) {
      err = "tokenizer missing <|start|>, <|message|>, <|eom|>, or <|eot|> required for tool_choice enforcement";
      return false;
    }
    active_ = true;

    auto add_recipient_forms = [&](kps::serve::ToolNameTrie& trie,
                                   std::string_view recipient,
                                   int32_t tag,
                                   bool include_start_assistant) -> bool {
      bool added = false;
      auto add_form = [&](const std::string& text) {
        auto u64 = kps::keel::tokenize(tok, text, /*add_special=*/false, /*parse_special=*/true);
        if (u64.empty()) return;
        std::vector<int32_t> seq;
        seq.reserve(u64.size());
        for (auto id : u64) seq.push_back(static_cast<int32_t>(id));
        trie.add_sequence(seq, tag);
        added = true;
      };
      const std::string r(recipient);
      add_form(" to=" + r + "<|message|>");
      add_form("to=" + r + "<|message|>");
      if (include_start_assistant) {
        add_form("<|start|>assistant to=" + r + "<|message|>");
      }
      return added;
    };

    auto is_builtin = [](std::string_view r) {
      return r == "self" || r == "user" || r == "commentary";
    };

    atem_tries_.resize(req.offered_tool_names.size());
    one_value_.assign(req.offered_tool_names.size(), false);
    for (size_t i = 0; i < req.offered_tool_names.size(); ++i) {
      const auto& name = req.offered_tool_names[i];
      const auto schema = req.tool_schemas.find(name);
      one_value_[i] = schema != req.tool_schemas.end() && takes_one_value(schema->second);
      // One token often closes a name with what follows it: `">` and a newline, most of all. A rule that knew only the
      // quote refused the mind's own spelling at every call, and what it wrote next came from a place it never writes.
      for (const char* end : {"\"", "\">", "\">\n", "\">\n\n", "\"><", "\"></", "\"\n",
                              ">", ">\n", ">\n\n", "><", "></", " ", "\n"}) {
        const std::string suffix = (end[0] == '"' ? "=\"" : "=") + name + end;
        auto at = kps::keel::tokenize(tok, suffix, /*add_special=*/false, /*parse_special=*/false);
        std::vector<int32_t> aseq;
        aseq.reserve(at.size());
        for (auto id : at) aseq.push_back(static_cast<int32_t>(id));
        atem_tries_[i].add_sequence(aseq, static_cast<int32_t>(i));
      }
    }

    auto add_builtins = [&](kps::serve::ToolNameTrie& trie, bool include_start) {
      add_recipient_forms(trie, "self", kTagSelf, include_start);
      add_recipient_forms(trie, "user", kTagUser, include_start);
      add_recipient_forms(trie, "commentary", kTagCommentary, include_start);
    };

    if (mode_ == ToolChoiceMode::None) {
      add_builtins(init_trie_, false);
      add_builtins(after_eom_trie_, true);
      state_ = State::InHeader;
      after_eom_ = false;
      return true;
    }

    if (mode_ == ToolChoiceMode::Auto) {
      add_builtins(init_trie_, false);
      add_builtins(after_eom_trie_, true);
      for (size_t i = 0; i < req.offered_tool_names.size(); ++i) {
        const auto& name = req.offered_tool_names[i];
        if (is_builtin(name)) continue;
        if (!add_recipient_forms(init_trie_, name, static_cast<int32_t>(i), false) ||
            !add_recipient_forms(after_eom_trie_, name, static_cast<int32_t>(i), true)) {
          err = "failed to tokenize offered tool name: " + name;
          return false;
        }
      }
      state_ = State::InHeader;
      after_eom_ = false;
      return true;
    }

    if (mode_ == ToolChoiceMode::Required) {
      // She may say a word to the person before she calls, as she likes to on her maker's page. Kept from it she took a
      // name at random. What she may not do before a call is end her turn or speak to "user", which ends it.
      add_recipient_forms(init_trie_, "self", kTagSelf, false);
      add_recipient_forms(init_trie_, "commentary", kTagCommentary, false);
      add_recipient_forms(after_eom_trie_, "commentary", kTagCommentary, true);
      size_t callable = 0;
      for (size_t i = 0; i < req.offered_tool_names.size(); ++i) {
        const auto& name = req.offered_tool_names[i];
        if (is_builtin(name)) continue;
        if (!add_recipient_forms(init_trie_, name, static_cast<int32_t>(i), false) ||
            !add_recipient_forms(after_eom_trie_, name, static_cast<int32_t>(i), true)) {
          err = "failed to tokenize required tool name: " + name;
          return false;
        }
        ++callable;
      }
      if (callable == 0) {
        err = "tool_choice 'required' produced empty allowed tool trie";
        return false;
      }
      state_ = State::InHeader;
      after_eom_ = false;
      return true;
    }

    // Named: prompt already appended ` to=<forced_tool_name><|message|>`.
    int32_t forced_idx = -1;
    for (size_t i = 0; i < req.offered_tool_names.size(); ++i) {
      if (req.offered_tool_names[i] == req.forced_tool_name) {
        forced_idx = static_cast<int32_t>(i);
        break;
      }
    }
    if (forced_idx < 0 ||
        !add_recipient_forms(after_eom_trie_, req.forced_tool_name, forced_idx, true)) {
      err = "failed to initialize named tool constraint for: " + req.forced_tool_name;
      return false;
    }
    current_tag_ = forced_idx;
    state_ = State::InBody;
    after_eom_ = true;
    body_tokens_ = 0;
    return true;
  }

  bool active() const noexcept { return active_; }

  int32_t sample_next(
      std::span<float> logits,
      const SamplingConfig& cfg,
      std::mt19937_64& rng,
      const kps::keel::TokenizerTable& tok) {
    if (!active_) return sample_logits_span(logits, cfg, rng);
    refused_ = false;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto mask_id = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < logits.size()) logits[static_cast<size_t>(id)] = neg_inf;
    };

    if (state_ == State::InHeader) {
      int32_t extra_buf[2];
      size_t extra_n = 0;
      if (turn_may_end()) {
        if (special_.eot_id >= 0) extra_buf[extra_n++] = special_.eot_id;
        if (special_.eos_id >= 0 && special_.eos_id != special_.eot_id) extra_buf[extra_n++] = special_.eos_id;
      }
      (void)header_trie().mask_logits(trie_node_, logits, std::span<const int32_t>(extra_buf, extra_n));
    } else if (state_ == State::InAtemName) {
      if (has_name_trie()) (void)atem_tries_[static_cast<size_t>(current_tag_)].mask_logits(trie_node_, logits);
    } else {
      for (const int32_t id : {special_.eom_id, special_.eot_id, special_.eos_id}) {
        if (refuses(id)) mask_id(id);
      }
    }
    const int32_t tid = sample_logits_span(logits, cfg, rng);
    follow(tid, tok);
    return tid;
  }

  // The tree samples without a mask. A word the rule allows is the word the mask would have left to draw, so it is
  // taken; the first it refuses is not, and that place is sampled again behind the mask.
  [[nodiscard]] bool may_draft() const noexcept { return !refused_; }

  // Emits deterministic single-edge forced prefix tokens from the active header or
  // <atem:invoke name=...> trie (0 in body or at a branching node) to seed the GPU tree spine.
  [[nodiscard]] int32_t propose_forced_prefix(int32_t max_len, int32_t* out_toks) const noexcept {
    if (!active_ || !out_toks || max_len <= 0) return 0;
    const kps::serve::ToolNameTrie* trie = nullptr;
    if (state_ == State::InHeader) {
      trie = &header_trie();
    } else if (state_ == State::InAtemName && has_name_trie()) {
      trie = &atem_tries_[static_cast<size_t>(current_tag_)];
    } else {
      return 0;
    }
    std::vector<int32_t> tmp;
    tmp.reserve(static_cast<size_t>(max_len));
    const int32_t n = trie->forced_chain(trie_node_, tmp, max_len);
    for (int32_t i = 0; i < n; ++i) out_toks[i] = tmp[static_cast<size_t>(i)];
    return n;
  }

  bool take_drafted(int32_t tid, const kps::keel::TokenizerTable& tok) {
    if (!active_) return true;
    refused_ = refuses(tid);
    if (!refused_) follow(tid, tok);
    return !refused_;
  }

 private:
  [[nodiscard]] const kps::serve::ToolNameTrie& header_trie() const noexcept {
    return after_eom_ ? after_eom_trie_ : init_trie_;
  }
  [[nodiscard]] bool has_name_trie() const noexcept {
    return current_tag_ >= 0 && static_cast<size_t>(current_tag_) < atem_tries_.size();
  }
  [[nodiscard]] bool ends_turn(int32_t id) const noexcept { return id == special_.eot_id || id == special_.eos_id; }
  [[nodiscard]] bool turn_may_end() const noexcept {
    return after_eom_ && (mode_ == ToolChoiceMode::None || mode_ == ToolChoiceMode::Auto || had_tool_call_);
  }

  // Whether the rule forbids this word here: a header and a tool's name follow their tries, and a body may not have
  // some endings yet.
  [[nodiscard]] bool refuses(int32_t id) const noexcept {
    if (id < 0) return false;
    if (state_ == State::InHeader) {
      return !(turn_may_end() && ends_turn(id)) && header_trie().step(trie_node_, id) < 0;
    }
    if (state_ == State::InAtemName) {
      return has_name_trie() && atem_tries_[static_cast<size_t>(current_tag_)].step(trie_node_, id) < 0;
    }
    if (mode_ == ToolChoiceMode::Required && current_tag_ == kTagSelf) return ends_turn(id);
    if (mode_ == ToolChoiceMode::Required && current_tag_ == kTagCommentary && !had_tool_call_) {
      return ends_turn(id) || (body_tokens_ == 0 && id == special_.eom_id);  // nor one empty word after another
    }
    if (current_tag_ < 0) return false;
    if (body_tokens_ == 0) return ends_turn(id) || id == special_.eom_id;
    return !parallel_tool_calls_ && id == special_.eom_id;
  }

  void follow(int32_t tid, const kps::keel::TokenizerTable& tok) {
    if (state_ == State::InHeader) {
      if (turn_may_end() && ends_turn(tid)) return;
      const auto& trie = header_trie();
      const int32_t next = trie.step(trie_node_, tid);
      if (next >= 0 && trie.is_terminal(next)) {
        current_tag_ = trie.tag(next);
        state_ = State::InBody;
        trie_node_ = 0;
        body_tokens_ = 0;
        value_ = Value::Unknown;
        body_tail_.clear();
        in_atem_invoke_tag_ = false;
      } else if (next >= 0) {
        trie_node_ = next;
      }
      return;
    }
    if (state_ == State::InAtemName) {
      const int32_t next = has_name_trie() ? atem_tries_[static_cast<size_t>(current_tag_)].step(trie_node_, tid) : -1;
      if (next < 0 || atem_tries_[static_cast<size_t>(current_tag_)].is_terminal(next)) {
        state_ = State::InBody;
        trie_node_ = 0;
        body_tail_.clear();
        in_atem_invoke_tag_ = false;
        if (has_name_trie() && one_value_[static_cast<size_t>(current_tag_)]) value_ = Value::Whole;  // what follows is that value, to its end
      } else {
        trie_node_ = next;
      }
      return;
    }
    if (tid == special_.eom_id) {
      state_ = State::InHeader;
      after_eom_ = true;
      trie_node_ = 0;
      body_tokens_ = 0;
      value_ = Value::Unknown;
      body_tail_.clear();
      in_atem_invoke_tag_ = false;
    } else if (current_tag_ >= 0 && !ends_turn(tid)) {
      ++body_tokens_;
      had_tool_call_ = true;
      if (static_cast<size_t>(current_tag_) < atem_tries_.size() &&
          !atem_tries_[static_cast<size_t>(current_tag_)].empty()) {
        body_tail_.append(kps::keel::token_to_piece(tok, static_cast<uint64_t>(tid), /*special=*/true));
        if (scan_atem_name_trigger()) {
          state_ = State::InAtemName;
          trie_node_ = 0;
        }
      }
    } else if (!ends_turn(tid)) {
      ++body_tokens_;
    }
  }

  static constexpr int32_t kTagSelf = -10;
  static constexpr int32_t kTagUser = -11;
  static constexpr int32_t kTagCommentary = -12;

  enum class State { InHeader, InBody, InAtemName };

  void reset() {
    active_ = false;
    mode_ = ToolChoiceMode::Auto;
    parallel_tool_calls_ = true;
    special_ = MuseSpecialTokens{};
    state_ = State::InHeader;
    after_eom_ = false;
    had_tool_call_ = false;
    trie_node_ = 0;
    current_tag_ = kTagUser;
    body_tokens_ = 0;
    value_ = Value::Unknown;
    body_tail_.clear();
    in_atem_invoke_tag_ = false;
    refused_ = false;
    init_trie_.clear();
    after_eom_trie_.clear();
    atem_tries_.clear();
  }

  static constexpr std::string_view kValue = "<atem:parameter";

  bool closes_value(size_t at) const {
    const auto before = std::string_view(body_tail_).substr(0, at);
    return before.ends_with("</") || before.ends_with("</atem:");
  }

  // Whether the closing tag just written ends the value or is a line of the file it holds, by what atem_value_end reads
  // behind it: another value, or another call, with this call closed before it or not. nullopt until enough is written.
  // This rule and atem_value_end must agree; test_the_rule_and_the_parser_agree holds them together.
  std::optional<bool> value_ended() {
    while (true) {
      body_tail_.erase(0, std::min(body_tail_.find_first_not_of(" \n\r\t"), body_tail_.size()));
      const std::string_view tail = body_tail_;
      constexpr std::string_view kEnds[] = {"</atem:invoke>", "</function>"}, kCall = "<atem:invoke", kOther = "<function";
      const auto closed = std::find_if(std::begin(kEnds), std::end(kEnds), [&](auto end) { return tail.starts_with(end); });
      if (!call_closed_ && closed != std::end(kEnds)) {
        call_closed_ = true;
        body_tail_.erase(0, closed->size());
        continue;
      }
      const auto frame = std::find_if(std::begin(kCallFrames), std::end(kCallFrames), [&](auto tag) { return tail.starts_with(tag); });
      if (call_closed_ && frame != std::end(kCallFrames)) {
        body_tail_.erase(0, frame->size());
        continue;
      }
      if ((!call_closed_ && tail.starts_with(kValue)) || find_invoke_open(tail, 0) == 0) return true;
      const auto begins = [&](std::string_view sign) { return sign.starts_with(tail); };
      if (begins(kCall) || begins(kOther) || (call_closed_ && std::any_of(std::begin(kCallFrames), std::end(kCallFrames), begins)) || (!call_closed_ && (begins(kValue) || begins(kEnds[0]) || begins(kEnds[1])))) return std::nullopt;
      return false;
    }
  }

  // What a call hands over is text: a tag spelled in it is not a call. True while the body stands in such a value, or
  // when the body is one, as the parser reads it: JSON, or our hands' own form. Any other body may hold a call yet.
  bool in_value() {
    if (value_ == Value::Unknown) {
      constexpr std::string_view kHands = "*** ";
      const size_t at = body_tail_.find_first_not_of(" \t\r\n");
      if (at == std::string::npos) return true;
      const auto head = std::string_view(body_tail_).substr(at, kHands.size());
      if (head.size() < kHands.size() && kHands.starts_with(head)) return true;
      value_ = head[0] == '{' || head == kHands ? Value::Whole : Value::Outside;
    }
    if (value_ == Value::Outside && !in_atem_invoke_tag_) {
      const size_t hers = body_tail_.find(kValue), other = body_tail_.find("<parameter");
      const size_t open = std::min(hers, other);
      if (open != std::string::npos && open < find_invoke_open(body_tail_, 0)) {
        body_tail_.erase(0, open);
        value_ = Value::Inside;
        her_form_ = hers < other;
      }
    }
    while (value_ == Value::Inside || value_ == Value::Closed) {
      if (value_ == Value::Closed) {
        const auto ends = value_ended();
        if (!ends) return true;  // the signs are not all in
        if (*ends && !body_tail_.starts_with(kValue)) {
          value_ = Value::Outside;
          break;
        }
        value_ = Value::Inside;  // the same value goes on, or the next one began
      }
      const std::string_view close = her_form_ ? "</atem:parameter>" : "parameter>";
      size_t end = body_tail_.find(close);
      if (!her_form_) while (end != std::string::npos && !closes_value(end)) end = body_tail_.find(close, end + 1);
      if (end == std::string::npos) break;
      body_tail_.erase(0, end + close.size());
      call_closed_ = false;
      value_ = her_form_ ? Value::Closed : Value::Outside;
    }
    if (value_ != Value::Whole && value_ != Value::Inside) return false;
    if (body_tail_.size() > 32) body_tail_.erase(0, body_tail_.size() - 32);
    return true;
  }

  bool scan_atem_name_trigger() {
    if (in_value()) return false;
    if (!in_atem_invoke_tag_) {
      const size_t inv = find_invoke_open(body_tail_, 0);
      if (inv == std::string::npos) {
        if (body_tail_.size() > 32) body_tail_.erase(0, body_tail_.size() - 32);
        return false;
      }
      in_atem_invoke_tag_ = true;
      const size_t skip = (body_tail_.compare(inv, 12, "<atem:invoke") == 0) ? 12 : 9;
      body_tail_.erase(0, inv + skip);
    }
    const size_t name_pos = body_tail_.find("name");
    const size_t gt_pos = body_tail_.find('>');
    const bool stands_alone =
        name_pos != std::string::npos &&
        (name_pos == 0 || (!std::isalnum(static_cast<unsigned char>(body_tail_[name_pos - 1])) &&
                           body_tail_[name_pos - 1] != '_'));
    if (stands_alone &&
        (gt_pos == std::string::npos || name_pos < gt_pos) &&
        name_pos + 4 == body_tail_.size()) {
      body_tail_.clear();
      in_atem_invoke_tag_ = false;
      return true;
    }
    if (gt_pos != std::string::npos) {
      body_tail_.erase(0, gt_pos + 1);
      in_atem_invoke_tag_ = false;
      return false;
    }
    if (body_tail_.size() > 128) body_tail_.erase(0, body_tail_.size() - 128);
    return false;
  }

  bool active_{false};
  ToolChoiceMode mode_{ToolChoiceMode::Auto};
  bool parallel_tool_calls_{true};
  MuseSpecialTokens special_{};
  State state_{State::InHeader};
  bool after_eom_{false};
  bool had_tool_call_{false};
  int32_t trie_node_{0};
  int32_t current_tag_{kTagUser};
  int32_t body_tokens_{0};
  std::string body_tail_;
  enum class Value : uint8_t { Unknown, Outside, Inside, Closed, Whole };
  Value value_{Value::Unknown};
  bool her_form_{true};      // the value was opened in her own form, not with a bare <parameter
  bool call_closed_{false};  // behind the value's closing tag, the call was closed too
  bool in_atem_invoke_tag_{false};
  bool refused_{false};  // a drafted word was refused, so the next is sampled behind the mask
  kps::serve::ToolNameTrie init_trie_;
  kps::serve::ToolNameTrie after_eom_trie_;
  std::vector<kps::serve::ToolNameTrie> atem_tries_;
  std::vector<bool> one_value_;  // for each, whether it takes one value and no other, as the parser reads it
};

// Muse-local B4 adaptive verify cost model supporting full M=16 verification trees.
struct MuseB4VerifyCosts {
  static constexpr int kMaxAdaptiveN = kps::keel::solospec::kMaxTreeNodes;
  std::array<double, kMaxAdaptiveN + 1> ms{};
  std::array<int, kMaxAdaptiveN + 1> observations{};
  std::array<double, kMaxAdaptiveN + 1> verify_ms{};
  std::array<int, kMaxAdaptiveN + 1> verify_obs{};
  double draft_ms{};
  int draft_obs{};
  double paid_ms{};
  int paid_tokens{};
  int paid_steps{};
  bool retired{};

  [[nodiscard]] bool permit() const noexcept {
    return observations[1] == 2 && !retired;
  }

  void settle(int rows, int committed, double elapsed_ms) noexcept {
    if (retired || rows < 1 || rows > kMaxAdaptiveN || committed < 1 || committed > rows ||
        !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) return;
    observe(rows, elapsed_ms);
    if (rows == 1) return;
    settle_budget(committed, elapsed_ms, ms[1]);
  }

  void settle_split(int rows, int committed, double d_ms, double v_ms) noexcept {
    if (retired || rows < 1 || rows > kMaxAdaptiveN || committed < 1 || committed > rows ||
        !std::isfinite(d_ms) || d_ms < 0.0 || !std::isfinite(v_ms) || v_ms <= 0.0) return;
    observe_verify(rows, v_ms);
    if (d_ms == 0.0) {
      if (rows == 1) observe(1, v_ms);
      return;
    }
    observe_draft(d_ms);
    const double total_ms = d_ms + v_ms;
    if (rows >= 2) observe(rows, total_ms);
    const double ord_ms = (verify_obs[1] >= 1) ? verify_ms[1] : ms[1];
    settle_budget(committed, total_ms, ord_ms);
  }

  void settle_carried(int rows, int committed, double v_ms) noexcept {
    if (retired || rows < 2 || rows > kMaxAdaptiveN || committed < 1 || committed > rows ||
        !std::isfinite(v_ms) || v_ms <= 0.0) return;
    observe_verify(rows, v_ms);
    observe(rows, v_ms);
    const double ord_ms = (verify_obs[1] >= 1) ? verify_ms[1] : ms[1];
    settle_budget(committed, v_ms, ord_ms);
  }

  void observe(int n, double elapsed_ms) noexcept {
    if (n < 1 || n > kMaxAdaptiveN || !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) return;
    const auto i = static_cast<size_t>(n);
    ms[i] = observations[i] < 2 ? elapsed_ms : ms[i] + 0.125 * (elapsed_ms - ms[i]);
    if (observations[i] < 2) ++observations[i];
  }

  void observe_verify(int n, double v_ms) noexcept {
    if (n < 1 || n > kMaxAdaptiveN || !std::isfinite(v_ms) || v_ms <= 0.0) return;
    const auto i = static_cast<size_t>(n);
    verify_ms[i] = verify_obs[i] < 2 ? v_ms : verify_ms[i] + 0.125 * (v_ms - verify_ms[i]);
    if (verify_obs[i] < 2) ++verify_obs[i];
  }

  void observe_draft(double d_ms) noexcept {
    if (!std::isfinite(d_ms) || d_ms <= 0.0) return;
    draft_ms = draft_obs < 2 ? d_ms : draft_ms + 0.125 * (d_ms - draft_ms);
    if (draft_obs < 2) ++draft_obs;
  }

  int width(std::span<const double> reach) const noexcept {
    const int max_n = std::min<int>(kMaxAdaptiveN, static_cast<int>(reach.size()));
    if (max_n < 2) return 1;
    for (int n = 2; n <= max_n; ++n) {
      const double mass = reach[static_cast<size_t>(n - 1)];
      if (!std::isfinite(mass) || mass < 0.0 || mass > 1.0) return max_n;
    }

    if (verify_obs[1] == 2) {
      const double ord_ms = verify_ms[1];
      if (verify_obs[2] < 2) {
        return reach[1] < 0.20 ? 1 : 2;
      }
      const double v2 = verify_ms[2];
      const double step_delta = std::max(0.0, v2 - ord_ms);
      std::array<double, kMaxAdaptiveN + 1> v_est{};
      v_est[1] = ord_ms;
      v_est[2] = v2;
      for (int n = 3; n <= max_n; ++n) {
        v_est[static_cast<size_t>(n)] =
            (verify_obs[static_cast<size_t>(n)] == 2)
                ? verify_ms[static_cast<size_t>(n)]
                : (v_est[static_cast<size_t>(n - 1)] + step_delta);
      }

      double progress = 1.0;
      double best_saved = 0.0;
      int chosen = 1;
      for (int n = 2; n <= max_n; ++n) {
        progress += reach[static_cast<size_t>(n - 1)];
        const double saved = progress * ord_ms - v_est[static_cast<size_t>(n)];
        if (saved > best_saved) {
          best_saved = saved;
          chosen = n;
        }
      }
      return chosen;
    }

    for (int n = max_n; n >= 2; --n) {
      if (observations[static_cast<size_t>(n)] < 2) return n;
    }
    double progress = 1.0;
    double best = 0.0;
    int chosen = max_n;
    for (int n = 2; n <= max_n; ++n) {
      progress += reach[static_cast<size_t>(n - 1)];
      const double rate = progress / ms[static_cast<size_t>(n)];
      if (rate >= best) {
        best = rate;
        chosen = n;
      }
    }
    return chosen;
  }

 private:
  void settle_budget(int committed, double total_ms, double ord_ms) noexcept {
    paid_ms += total_ms;
    paid_tokens += committed;
    ++paid_steps;
    const double balance = paid_ms - paid_tokens * ord_ms;
    const bool over_budget = observations[1] == 2 && paid_steps >= 2 &&
                             balance >= 2.0 * ord_ms;
    if (over_budget || paid_steps == 6) {
      retired = balance >= 0.0;
      paid_ms = 0.0;
      paid_steps = paid_tokens = 0;
    }
  }
};

int32_t solospec_adapter_rank(const kps::keel::MuseGlimmerEngine& engine) noexcept {
  if (!engine.has_solospec()) return 0;
  const auto& ad = engine.solospec_adapter();
  if (ad.peft.rank > 0) return ad.peft.rank;
  for (const auto& layer : ad.layers) {
    for (const auto& site : layer.projs) {
      if (site.complete() && site.rank > 0) return site.rank;
    }
  }
  return 0;
}

template <typename RowLenFn, typename ValAtFn, typename IdAtFn>
std::vector<kps::keel::solospec::DraftDepthCandidates> extract_draft_candidates_indexed(
    int32_t n_depths,
    RowLenFn&& row_len,
    ValAtFn&& val_at,
    IdAtFn&& id_at,
    int32_t top_k,
    const SamplingConfig* sampling = nullptr) {
  std::vector<kps::keel::solospec::DraftDepthCandidates> out(static_cast<size_t>(std::max(0, n_depths)));
  if (n_depths <= 0 || top_k <= 0) return out;

  auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  };
  const bool apply_sampling = (sampling != nullptr && sampling->temperature > 1e-6);
  const double inv_t = apply_sampling ? (1.0 / sampling->temperature) : 1.0;

  std::vector<std::pair<float, int32_t>> heap;
  std::vector<std::pair<float, int32_t>> probs;

  auto emit_filtered = [&](const std::vector<std::pair<float, int32_t>>& sorted_logits,
                           float max_l,
                           kps::keel::solospec::DraftDepthCandidates& dc) {
    if (sorted_logits.empty()) return;
    probs.clear();
    probs.reserve(sorted_logits.size());
    for (const auto& entry : sorted_logits) {
      const double z = (static_cast<double>(entry.first) - static_cast<double>(max_l)) * inv_t;
      if (z > -20.0) {
        probs.emplace_back(static_cast<float>(std::exp(z)), entry.second);
      }
    }
    if (probs.empty()) return;
    const size_t keep = nucleus_keep_count(probs, *sampling);
    double sum_exp = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      sum_exp += static_cast<double>(probs[i].first);
    }
    const double log_z = std::log(std::max(sum_exp, 1e-300));
    const size_t emit_n = std::min(static_cast<size_t>(top_k), keep);
    dc.token_ids.reserve(emit_n);
    dc.log_probs.reserve(emit_n);
    for (size_t i = 0; i < emit_n; ++i) {
      const double p_i = std::max(static_cast<double>(probs[i].first), 1e-300);
      dc.token_ids.push_back(probs[i].second);
      dc.log_probs.push_back(static_cast<float>(std::log(p_i) - log_z));
    }
  };

  for (int32_t d = 0; d < n_depths; ++d) {
    const int32_t n = row_len(d);
    if (n <= 0) continue;
    auto& dc = out[static_cast<size_t>(d)];
    if (apply_sampling && sampling->top_k <= 0) {
      float max_l = -std::numeric_limits<float>::infinity();
      bool have = false;
      for (int32_t i = 0; i < n; ++i) {
        const float val = val_at(d, i);
        if (std::isfinite(val) && (!have || val > max_l)) {
          max_l = val;
          have = true;
        }
      }
      if (!have) continue;
      heap.clear();
      const float logit_floor = max_l - 20.0f * static_cast<float>(sampling->temperature);
      for (int32_t i = 0; i < n; ++i) {
        const float val = val_at(d, i);
        if (!(val > logit_floor) || !std::isfinite(val)) continue;
        heap.emplace_back(val, id_at(d, i));
      }
      std::sort(heap.begin(), heap.end(), better);
      emit_filtered(heap, max_l, dc);
      continue;
    }

    const int32_t gather_k = apply_sampling
        ? ((sampling->top_k > 0 && sampling->top_k < n) ? std::max(top_k, sampling->top_k) : n)
        : top_k;
    const size_t K = static_cast<size_t>(std::min(gather_k, n));
    heap.clear();
    heap.reserve(std::min<size_t>(K, 256u));
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n; ++i) {
      const float val = val_at(d, i);
      if (!std::isfinite(val)) continue;
      if (val > max_l) max_l = val;
      if (heap.size() < K) {
        heap.emplace_back(val, id_at(d, i));
        if (heap.size() == K) std::make_heap(heap.begin(), heap.end(), better);
      } else if (val >= heap.front().first) {
        const std::pair<float, int32_t> cand{val, id_at(d, i)};
        if (better(cand, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), better);
          heap.back() = cand;
          std::push_heap(heap.begin(), heap.end(), better);
        }
      }
    }
    if (heap.empty()) continue;
    std::sort(heap.begin(), heap.end(), better);

    if (apply_sampling) {
      emit_filtered(heap, max_l, dc);
      continue;
    }

    double sum_exp = 0.0;
    const float floor_l = max_l - 24.0f;
    for (int32_t i = 0; i < n; ++i) {
      const float val = val_at(d, i);
      if (val > floor_l && std::isfinite(val)) {
        sum_exp += std::exp(static_cast<double>(val - max_l));
      }
    }
    const double log_z = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-300));
    dc.token_ids.reserve(heap.size());
    dc.log_probs.reserve(heap.size());
    for (const auto& entry : heap) {
      dc.token_ids.push_back(entry.second);
      dc.log_probs.push_back(static_cast<float>(static_cast<double>(entry.first) - log_z));
    }
  }
  return out;
}

std::vector<kps::keel::solospec::DraftDepthCandidates> extract_draft_candidates(
    const float* draft_logits,
    int32_t n_depths,
    int32_t vocab_size,
    int32_t top_k,
    const SamplingConfig* sampling = nullptr) {
  if (!draft_logits || n_depths <= 0 || vocab_size <= 0 || top_k <= 0) {
    return std::vector<kps::keel::solospec::DraftDepthCandidates>(static_cast<size_t>(std::max(0, n_depths)));
  }
  return extract_draft_candidates_indexed(
      n_depths,
      [vocab_size](int32_t) { return vocab_size; },
      [draft_logits, vocab_size](int32_t d, int32_t i) {
        return draft_logits[static_cast<size_t>(d) * static_cast<size_t>(vocab_size) + static_cast<size_t>(i)];
      },
      [](int32_t, int32_t i) { return i; },
      top_k,
      sampling);
}

std::vector<kps::keel::solospec::DraftDepthCandidates> extract_draft_candidates_sparse(
    const kps::keel::MuseGlimmerEngine::SparseLogitsBatch& draft_sparse,
    int32_t start_row,
    int32_t n_depths,
    int32_t top_k,
    const SamplingConfig* sampling = nullptr) {
  if (!draft_sparse.valid() || start_row < 0 || n_depths <= 0 || top_k <= 0) {
    return std::vector<kps::keel::solospec::DraftDepthCandidates>(static_cast<size_t>(std::max(0, n_depths)));
  }
  const int32_t avail = std::max(0, draft_sparse.n_rows - start_row);
  const int32_t eff_d = std::min(n_depths, avail);
  return extract_draft_candidates_indexed(
      eff_d,
      [&](int32_t d) { return std::max(0, std::min(draft_sparse.row(start_row + d).count, draft_sparse.id_stride)); },
      [&](int32_t d, int32_t i) { return draft_sparse.row(start_row + d).logits[i]; },
      [&](int32_t d, int32_t i) { return draft_sparse.row(start_row + d).ids[i]; },
      top_k,
      sampling);
}

struct SoloSpecEntropyGate {
  bool enabled{false};
  double ema_accept_rate{1.0};
  uint64_t downshifts{0};

  static void compute_pos1_confidence(
      const kps::keel::solospec::DraftDepthCandidates& dc0,
      double& out_p_max,
      double& out_entropy_bits) noexcept {
    out_p_max = 0.0;
    out_entropy_bits = 0.0;
    if (dc0.log_probs.empty()) return;
    double sum_p = 0.0;
    double h_bits = 0.0;
    for (float lp : dc0.log_probs) {
      const double p = std::clamp(std::exp(static_cast<double>(lp)), 0.0, 1.0);
      if (p > out_p_max) out_p_max = p;
      sum_p += p;
      if (p > 1e-12) h_bits -= p * std::log2(p);
    }
    // Treat uncaptured tail mass under preserve_draft_mass as one lower-bound bucket.
    const double p_rem = std::max(0.0, 1.0 - sum_p);
    if (p_rem > 1e-12) h_bits -= p_rem * std::log2(p_rem);
    out_entropy_bits = h_bits;
  }

  [[nodiscard]] int32_t gate_verify_width(
      int32_t max_verify, double p_max, double entropy_bits) noexcept {
    if (!enabled || max_verify <= 1) return max_verify;
    if (p_max >= 0.80) return max_verify;
    int32_t chosen = max_verify;
    if (p_max < 0.15 && ema_accept_rate < 0.20) {
      chosen = 0;
    } else if (p_max < 0.35 && ema_accept_rate < 0.50) {
      if (p_max < 0.20 && ema_accept_rate < 0.30) chosen = std::min(max_verify, 4);
      else if (max_verify >= 12) chosen = 8;
      else if (max_verify >= 6) chosen = 4;
    } else if (p_max < 0.55 && entropy_bits > 1.8 && ema_accept_rate < 0.65) {
      chosen = std::min(max_verify, 8);
    }
    if (chosen < max_verify) ++downshifts;
    return chosen;
  }

  void settle(int32_t accepted, int32_t proposed) noexcept {
    if (proposed <= 0) return;
    const double r = std::clamp(
        static_cast<double>(accepted) / static_cast<double>(proposed), 0.0, 1.0);
    constexpr double kAlpha = 0.25;
    ema_accept_rate = (1.0 - kAlpha) * ema_accept_rate + kAlpha * r;
  }
};

[[nodiscard]] bool ngram_map_k_active(const CliOptions& opts) noexcept {
  return opts.ngram_map_k_mode == 1 || (opts.ngram_map_k_mode < 0 && opts.ink_prompt_reuse);
}

bool build_muse_solospec_plan(
    int32_t pending_tok,
    int32_t base_pos,
    int32_t eff_block,
    int32_t eff_verify,
    bool tree_mode,
    bool ink_tree_mass,
    const float* draft_logits,
    const float* draft_hidden,
    int32_t vocab_size,
    int32_t hidden_dim,
    const kps::keel::solospec::SoloSpecConfig& ss_cfg,
    const kps::keel::solospec::SoloSpecLiteTreeHead* litetree_head,
    const SamplingConfig& sampling,
    uint64_t hedge_seed,
    const MuseB4VerifyCosts* b4_costs,
    kps::keel::solospec::VellumTreePlan& out_plan,
    const kps::keel::MuseGlimmerEngine::SparseLogitsBatch* draft_sparse = nullptr,
    int32_t sparse_start_row = 0,
    SoloSpecEntropyGate* entropy_gate = nullptr,
    kps::keel::solospec::TokenEmbedLookup embed_lookup = {}) {
  if (eff_block < 2 || eff_verify < 2 || (!draft_logits && !draft_sparse) || vocab_size <= 0) return false;
  const int32_t n_depths = eff_block - 1;
  const bool use_litetree = (litetree_head != nullptr && litetree_head->loaded);
  const int32_t k_cand = tree_mode ? (use_litetree ? std::max(8, ss_cfg.litetree_top_k) : 8) : 1;
  auto dcands = draft_sparse
      ? extract_draft_candidates_sparse(*draft_sparse, sparse_start_row, n_depths, k_cand, &sampling)
      : extract_draft_candidates(draft_logits, n_depths, vocab_size, k_cand, &sampling);
  if (dcands.empty() || dcands[0].token_ids.empty()) return false;
  if (entropy_gate != nullptr && entropy_gate->enabled) {
    double p_max = 0.0;
    double entropy_bits = 0.0;
    SoloSpecEntropyGate::compute_pos1_confidence(dcands[0], p_max, entropy_bits);
    eff_verify = entropy_gate->gate_verify_width(eff_verify, p_max, entropy_bits);
    if (eff_verify < 2) return false;
  }

  if (!tree_mode) {
    const int32_t chain_nodes = std::clamp(eff_verify, 2, eff_block);
    out_plan = kps::keel::solospec::VellumTreePlan{};
    out_plan.base_pos = base_pos;
    out_plan.n_nodes = chain_nodes;
    out_plan.token_ids[0] = pending_tok;
    out_plan.parent_idx[0] = -1;
    std::array<double, kps::keel::solospec::kMaxTreeNodes> reach{};
    reach[0] = 1.0;
    double cum_lp = 0.0;
    for (int32_t r = 1; r < chain_nodes; ++r) {
      const auto& dc = dcands[static_cast<size_t>(r - 1)];
      if (dc.token_ids.empty()) {
        out_plan.n_nodes = r;
        break;
      }
      out_plan.token_ids[static_cast<size_t>(r)] = dc.token_ids[0];
      out_plan.parent_idx[static_cast<size_t>(r)] = r - 1;
      cum_lp += static_cast<double>(dc.log_probs[0]);
      reach[static_cast<size_t>(r)] = std::clamp(std::exp(cum_lp), 0.0, 1.0);
    }
    if (out_plan.n_nodes < 2) return false;
    if (b4_costs != nullptr) {
      const int32_t chosen_n = b4_costs->width(
          std::span<const double>(reach.data(), static_cast<size_t>(out_plan.n_nodes)));
      if (chosen_n < 2) return false;
      out_plan.n_nodes = chosen_n;
    }
    return out_plan.rebuild_metadata() && out_plan.validate();
  }

  kps::keel::solospec::GumbelHedgeParams hedge{};
  if (sampling.temperature > 1e-6) {
    hedge.preserve_draft_mass = ink_tree_mass;
    if (!hedge.preserve_draft_mass) {
      // extract_draft_candidates already applied temperature and nucleus filters;
      // only renormalize the shortlisted top-k_cand mass to 1.0 here.
      for (auto& dc : dcands) {
        if (dc.log_probs.empty()) continue;
        double max_v = -1e300;
        for (float lp : dc.log_probs) {
          max_v = std::max(max_v, static_cast<double>(lp));
        }
        double sum_e = 0.0;
        for (float lp : dc.log_probs) {
          sum_e += std::exp(static_cast<double>(lp) - max_v);
        }
        const double log_z = max_v + std::log(std::max(sum_e, 1e-300));
        for (float& lp : dc.log_probs) {
          lp = static_cast<float>(static_cast<double>(lp) - log_z);
        }
      }
    }
    hedge.enabled = true;
    // Temperature is already applied inside extract_draft_candidates; keep 1.0f
    // so build_verify_tree does not double-scale log_probs by 1/temperature.
    hedge.temperature = 1.0f;
    hedge.hedge_weight = ss_cfg.hedge_weight;
    hedge.seed = hedge_seed;
  }

  const int32_t max_nodes = std::clamp(eff_verify, 2, kps::keel::solospec::kMaxTreeNodes);
  if (!kps::keel::solospec::build_verify_tree(
          pending_tok, base_pos, max_nodes, dcands, out_plan,
          use_litetree ? litetree_head : nullptr, nullptr, vocab_size,
          use_litetree ? draft_hidden : nullptr, hidden_dim, hedge,
          use_litetree ? embed_lookup : kps::keel::solospec::TokenEmbedLookup{}, nullptr)) {
    return false;
  }
  if (out_plan.n_nodes < 2) return false;

  if (b4_costs != nullptr) {
    std::array<double, kps::keel::solospec::kMaxTreeNodes> node_cum_lp{};
    std::array<double, kps::keel::solospec::kMaxTreeNodes> reach{};
    node_cum_lp[0] = 0.0;
    reach[0] = 1.0;
    for (int32_t u = 1; u < out_plan.n_nodes; ++u) {
      const int32_t p = out_plan.parent_idx[static_cast<size_t>(u)];
      const int32_t d = out_plan.depth[static_cast<size_t>(p)];
      double edge_lp = -10.0;
      if (d >= 0 && d < static_cast<int32_t>(dcands.size())) {
        const auto& dc = dcands[static_cast<size_t>(d)];
        const int32_t tok_u = out_plan.token_ids[static_cast<size_t>(u)];
        for (size_t k = 0; k < dc.token_ids.size(); ++k) {
          if (dc.token_ids[k] == tok_u) {
            edge_lp = static_cast<double>(dc.log_probs[k]);
            break;
          }
        }
      }
      node_cum_lp[static_cast<size_t>(u)] = node_cum_lp[static_cast<size_t>(p)] + edge_lp;
      reach[static_cast<size_t>(u)] = std::clamp(std::exp(node_cum_lp[static_cast<size_t>(u)]), 0.0, 1.0);
    }
    const int32_t chosen_n = b4_costs->width(
        std::span<const double>(reach.data(), static_cast<size_t>(out_plan.n_nodes)));
    if (chosen_n < 2) return false;
    if (chosen_n < out_plan.n_nodes) {
      out_plan.n_nodes = chosen_n;
      if (!out_plan.rebuild_metadata() || !out_plan.validate()) return false;
    }
  }
  return true;
}

void populate_carry_from_tree(
    const kps::keel::solospec::VellumTreePlan& plan,
    int32_t cur_node,
    const float* verify_logits,
    int32_t vocab_size,
    int32_t carry_top_k,
    kps::keel::solospec::SoloSpecCarryState& carry,
    const kps::keel::MuseGlimmerEngine::SparseLogitsBatch* verify_sparse = nullptr) {
  carry.clear();
  if ((!verify_logits && !verify_sparse) || vocab_size <= 0 || carry_top_k <= 0) return;
  const int32_t ck = std::min({carry_top_k, kps::keel::solospec::kMaxCarryTopK, vocab_size});
  if (ck <= 0) return;
  carry.carry_top_k = ck;

  int32_t walk = cur_node;
  int32_t cpos = 0;
  std::array<int32_t, kps::keel::solospec::kMaxCarryTopK> top_id{};
  std::array<float, kps::keel::solospec::kMaxCarryTopK> top_v{};
  while (walk >= 0 && walk < plan.n_nodes &&
         plan.child_count[static_cast<size_t>(walk)] > 0 &&
         (1 + cpos) < kps::keel::solospec::kMaxBlockSize) {
    const int32_t nxt = plan.children[static_cast<size_t>(walk)][0];
    if (nxt < 0 || nxt >= plan.n_nodes) break;
    top_v.fill(-std::numeric_limits<float>::infinity());
    top_id.fill(0);
    auto insert_cand = [&](int32_t tok_id, float lv) {
      if (!std::isfinite(lv) || lv <= top_v[static_cast<size_t>(ck - 1)]) return;
      int32_t pos_ins = ck - 1;
      while (pos_ins > 0 && lv > top_v[static_cast<size_t>(pos_ins - 1)]) {
        top_v[static_cast<size_t>(pos_ins)] = top_v[static_cast<size_t>(pos_ins - 1)];
        top_id[static_cast<size_t>(pos_ins)] = top_id[static_cast<size_t>(pos_ins - 1)];
        --pos_ins;
      }
      top_v[static_cast<size_t>(pos_ins)] = lv;
      top_id[static_cast<size_t>(pos_ins)] = tok_id;
    };
    if (verify_sparse != nullptr && verify_sparse->valid() && nxt < verify_sparse->n_rows) {
      const auto rw = verify_sparse->row(nxt);
      const int32_t cnt = std::max(0, std::min(rw.count, verify_sparse->id_stride));
      for (int32_t i = 0; i < cnt; ++i) insert_cand(rw.ids[i], rw.logits[i]);
    } else if (verify_logits != nullptr) {
      const float* raw_row = verify_logits + static_cast<size_t>(nxt) * static_cast<size_t>(vocab_size);
      for (int32_t v = 0; v < vocab_size; ++v) insert_cand(v, raw_row[v]);
    } else {
      break;
    }
    if (!std::isfinite(top_v[0])) break;

    auto& cslot = carry.slots[static_cast<size_t>(1 + cpos)];
    cslot.count = ck;
    const double max_l = static_cast<double>(top_v[0]);
    double sum_p = 0.0;
    for (int32_t m = 0; m < ck; ++m) {
      const double p = std::isfinite(top_v[static_cast<size_t>(m)])
          ? std::exp(static_cast<double>(top_v[static_cast<size_t>(m)]) - max_l)
          : 0.0;
      cslot.entries[static_cast<size_t>(m)] = {top_id[static_cast<size_t>(m)], static_cast<float>(p)};
      sum_p += p;
    }
    if (sum_p > 0.0) {
      for (int32_t m = 0; m < ck; ++m) {
        cslot.entries[static_cast<size_t>(m)].prob =
            static_cast<float>(static_cast<double>(cslot.entries[static_cast<size_t>(m)].prob) / sum_p);
      }
    }
    ++cpos;
    walk = nxt;
  }
  carry.valid_len = (cpos > 0) ? (1 + cpos) : 0;
}

struct SoloSpecVerifyCarryState {
  std::vector<float> draft_logits;
  kps::keel::MuseGlimmerEngine::SparseLogitsBatch sparse_logits{};
  int32_t n_depths{0};
  bool use_sparse{false};
  bool valid{false};

  void clear() noexcept {
    n_depths = 0;
    use_sparse = false;
    valid = false;
  }
};

[[nodiscard]] bool can_use_sparse_solospec_verify(
    const kps::keel::MuseGlimmerEngine& engine,
    const MuseToolConstraint* constraint,
    const SamplingConfig& sampling) noexcept {
  if (!engine.lm_head_shortlist_active()) return false;
  if (constraint != nullptr && constraint->active()) return false;
  if (sampling.temperature <= 1e-6) return true;
  return sampling.top_k > 0 && sampling.top_k <= (engine.lm_head_shortlist_k() / 4);
}

[[nodiscard]] bool solospec_carry_active(
    const CliOptions& opts,
    const kps::keel::MuseGlimmerEngine& engine) noexcept {
  if (!engine.has_solospec() || opts.solospec_carry == 0) return false;
  if (engine.has_solospec_tail_fusion()) return false;
  if (opts.solospec_carry > 0) return true;
  const auto& dl = engine.solospec_config().draft_layer_ids;
  return dl.empty() || static_cast<int32_t>(dl.size()) == engine.arch().n_layers;
}

[[nodiscard]] int32_t effective_solospec_verify_nodes_from_cfg(
    const CliOptions& opts,
    bool carry_active,
    int32_t ss_verify_nodes) noexcept {
  if (opts.solospec_verify > 0) return opts.solospec_verify;
  if (carry_active) {
    const int32_t def_v = opts.solospec_tree ? 8 : 4;
    return std::min<int32_t>(def_v, ss_verify_nodes > 0 ? ss_verify_nodes : def_v);
  }
  return (ss_verify_nodes > 0) ? ss_verify_nodes : kps::keel::solospec::kMaxTreeNodes;
}

[[nodiscard]] int32_t effective_solospec_verify_nodes(
    const CliOptions& opts,
    const kps::keel::MuseGlimmerEngine& engine) noexcept {
  const int32_t ss_vn = engine.has_solospec() ? engine.solospec_config().verify_nodes : 0;
  return effective_solospec_verify_nodes_from_cfg(opts, solospec_carry_active(opts, engine), ss_vn);
}

struct SoloSpecCarryGroupMap {
  static constexpr size_t kCap = kps::keel::solospec::kMaxTreeNodes;
  int32_t n_groups{0};
  std::array<int32_t, kCap> stop_nodes{};
  std::array<int32_t, kCap> offsets{};
  std::array<int32_t, kCap> counts{};

  void clear() noexcept { n_groups = 0; }

  [[nodiscard]] int32_t find_group(int32_t last_node) const noexcept {
    for (int32_t g = 0; g < n_groups; ++g) {
      if (stop_nodes[static_cast<size_t>(g)] == last_node) return g;
    }
    return -1;
  }
};

[[nodiscard]] int32_t build_solospec_verify_carry(
    const kps::keel::solospec::VellumTreePlan& plan,
    int32_t cfg_block,
    int32_t carry_budget,
    int32_t max_batch,
    int32_t max_ctx,
    const kps::keel::solospec::SoloSpecConfig& ss_cfg,
    kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec& out_carry,
    SoloSpecCarryGroupMap& out_groups) noexcept {
  out_carry.n_nodes = 0;
  out_carry.apply_lora = false;
  out_groups.clear();
  const int32_t V_nodes = plan.n_nodes;
  if (V_nodes < 2 || V_nodes > kps::keel::solospec::kMaxTreeNodes || cfg_block < 2) return 0;

  const int32_t eff_budget = (carry_budget > 0) ? carry_budget : ((V_nodes <= 4) ? 16 : 32);
  const int32_t max_M = std::min<int32_t>({
      eff_budget,
      kps::keel::MuseGlimmerEngine::kMaxGraphTokens,
      max_batch,
      max_ctx - plan.base_pos});
  const int32_t avail = max_M - V_nodes;
  if (avail < 2) return 0;

  std::array<int32_t, kps::keel::solospec::kMaxTreeNodes> order{};
  for (int32_t u = 0; u < V_nodes; ++u) order[static_cast<size_t>(u)] = u;
  std::sort(order.begin(), order.begin() + V_nodes, [&](int32_t a, int32_t b) {
    const int32_t da = plan.depth[static_cast<size_t>(a)];
    const int32_t db = plan.depth[static_cast<size_t>(b)];
    return (da != db) ? (da < db) : (a < b);
  });

  const int32_t max_groups = std::min<int32_t>(V_nodes, avail / 2);
  if (max_groups <= 0) return 0;
  const int32_t c_per_group = std::min<int32_t>({cfg_block - 1, avail / max_groups, 8});
  if (c_per_group < 2) return 0;

  int32_t total_carry = 0;
  for (int32_t idx = 0; idx < max_groups && out_groups.n_groups < max_groups; ++idx) {
    const int32_t u = order[static_cast<size_t>(idx)];
    const int32_t d_u = plan.depth[static_cast<size_t>(u)];
    if (d_u < 0 || plan.base_pos + d_u + c_per_group >= max_ctx) continue;
    if (total_carry + c_per_group > avail) break;

    const int32_t g = out_groups.n_groups++;
    out_groups.stop_nodes[static_cast<size_t>(g)] = u;
    out_groups.offsets[static_cast<size_t>(g)] = total_carry;
    out_groups.counts[static_cast<size_t>(g)] = c_per_group;

    uint32_t group_bits = 0u;
    for (int32_t j = 0; j < c_per_group; ++j) {
      group_bits |= (1u << static_cast<uint32_t>(V_nodes + total_carry + j));
    }
    const uint32_t anc_u = plan.ancestry_mask[static_cast<size_t>(u)];
    for (int32_t j = 0; j < c_per_group; ++j) {
      const size_t dst = static_cast<size_t>(total_carry + j);
      out_carry.token_ids[dst] = ss_cfg.mask_token_id;
      out_carry.logical_pos[dst] = plan.base_pos + d_u + 1 + j;
      out_carry.ancestry_mask[dst] = anc_u | group_bits;
      out_carry.soft_slots[dst].count = 0;
    }
    total_carry += c_per_group;
  }

  out_carry.n_nodes = total_carry;
  out_carry.apply_lora = (total_carry > 0);
  return total_carry;
}

[[nodiscard]] bool prepare_solospec_step_plan(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t base_pos,
    int32_t cfg_block,
    int32_t eff_verify,
    bool tree_mode,
    bool ink_tree_mass,
    const kps::keel::solospec::SoloSpecConfig& ss_cfg,
    const kps::keel::solospec::SoloSpecLiteTreeHead* litetree,
    const SamplingConfig& sampling,
    uint64_t hedge_seed,
    const MuseB4VerifyCosts* b4_costs,
    bool allow_evict,
    kps::keel::solospec::SoloSpecCarryState& carry_state,
    SoloSpecVerifyCarryState& verify_carry,
    std::vector<float>& draft_logits,
    std::vector<float>& draft_hidden,
    kps::keel::solospec::VellumTreePlan& out_plan,
    bool& out_used_carried,
    double& out_draft_ms,
    std::string& err,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch* draft_sparse = nullptr,
    bool want_sparse = false,
    SoloSpecEntropyGate* entropy_gate = nullptr) {
  err.clear();
  out_used_carried = false;
  out_draft_ms = 0.0;
  const int32_t V = engine.arch().vocab_size;
  const int32_t D = engine.arch().dim;
  kps::keel::solospec::TokenEmbedLookup emb_lookup{};
  if (litetree != nullptr && litetree->loaded) {
    emb_lookup.ctx = &engine;
    emb_lookup.read_row = [](const void* ctx, int32_t tok, float* dst,
                             int32_t dim) noexcept -> bool {
      const auto* eng = static_cast<const kps::keel::MuseGlimmerEngine*>(ctx);
      return eng && eng->read_token_embedding_f32(
                        tok, std::span<float>(dst, static_cast<size_t>(dim)));
    };
  }

  if (verify_carry.valid && verify_carry.n_depths >= 1) {
    const bool have_sp = verify_carry.use_sparse && verify_carry.sparse_logits.valid() &&
                         verify_carry.sparse_logits.n_rows >= verify_carry.n_depths;
    const bool have_dn = !verify_carry.use_sparse &&
                         verify_carry.draft_logits.size() >=
                             static_cast<size_t>(verify_carry.n_depths) * static_cast<size_t>(V);
    if (have_sp || have_dn) {
      out_used_carried = true;
      const int32_t c_block = std::min(cfg_block, verify_carry.n_depths + 1);
      const int32_t c_verify = tree_mode
          ? std::min(eff_verify, kps::keel::solospec::kMaxTreeNodes)
          : std::min(eff_verify, c_block);
      const bool built = (c_block >= 2 && c_verify >= 2) && build_muse_solospec_plan(
          cur_tok, base_pos, c_block, c_verify, tree_mode, ink_tree_mass,
          have_dn ? verify_carry.draft_logits.data() : nullptr, nullptr, V, D, ss_cfg, litetree,
          sampling, hedge_seed, b4_costs, out_plan,
          have_sp ? &verify_carry.sparse_logits : nullptr, 0, entropy_gate, emb_lookup);
      verify_carry.clear();
      return built;
    }
  }

  verify_carry.clear();
  const bool want_hidden = (litetree != nullptr && litetree->loaded);
  draft_logits.clear();
  draft_hidden.clear();
  if (draft_sparse) draft_sparse->clear();
  bool used_sparse = false;
  const bool try_sparse = (want_sparse && draft_sparse != nullptr && engine.lm_head_shortlist_active());
  auto run_draft = [&]() -> bool {
    return try_sparse
        ? engine.forward_solospec_draft_sparse(
              slot_id, cur_tok, 0, &carry_state, *draft_sparse, &draft_logits,
              want_hidden ? &draft_hidden : nullptr, used_sparse, err)
        : engine.forward_solospec_draft(
              slot_id, cur_tok, 0, &carry_state, draft_logits,
              want_hidden ? &draft_hidden : nullptr, err);
  };
  const auto td0 = std::chrono::steady_clock::now();
  const auto before = lanes_before(engine, {slot_id});
  bool dok = run_draft();
  if (allow_evict) {
    while (!dok && is_oom_error(err) && before.unmoved() && engine.evict_lru_slot(slot_id)) {
      dok = run_draft();
    }
  }
  out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  if (!dok) return false;
  err.clear();

  return build_muse_solospec_plan(
      cur_tok, base_pos, cfg_block, eff_verify, tree_mode, ink_tree_mass,
      used_sparse ? nullptr : draft_logits.data(), want_hidden ? draft_hidden.data() : nullptr,
      V, D, ss_cfg, litetree, sampling, hedge_seed, b4_costs, out_plan,
      used_sparse ? draft_sparse : nullptr, 0, entropy_gate, emb_lookup);
}

[[nodiscard]] bool forward_solospec_verify_with_carry_or_evict(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    const kps::keel::solospec::VellumTreePlan& plan,
    bool want_carry,
    int32_t cfg_block,
    int32_t carry_budget,
    int32_t max_batch,
    int32_t max_ctx,
    const kps::keel::solospec::SoloSpecConfig& ss_cfg,
    bool allow_evict,
    kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec& scratch_carry,
    SoloSpecCarryGroupMap& out_groups,
    std::vector<float>& out_logits,
    double& out_verify_ms,
    std::string& err,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch* out_sparse = nullptr,
    bool want_sparse = false,
    bool* out_used_sparse = nullptr) {
  out_groups.clear();
  scratch_carry.n_nodes = 0;
  scratch_carry.apply_lora = false;
  if (out_sparse) out_sparse->clear();
  if (out_used_sparse) *out_used_sparse = false;
  if (want_carry) {
    (void)build_solospec_verify_carry(
        plan, cfg_block, carry_budget, max_batch, max_ctx, ss_cfg, scratch_carry, out_groups);
  }
  out_logits.clear();
  const bool try_sparse = (want_sparse && out_sparse != nullptr && engine.lm_head_shortlist_active());
  bool used_sp = false;
  const auto tv0 = std::chrono::steady_clock::now();
  auto run_once = [&]() -> bool {
    if (try_sparse) {
      return (scratch_carry.n_nodes > 0)
          ? engine.forward_tree_verify_with_carry_sparse(
                slot_id, plan, scratch_carry, *out_sparse, &out_logits, used_sp, err)
          : engine.forward_tree_verify_sparse(slot_id, plan, *out_sparse, &out_logits, used_sp, err);
    }
    return (scratch_carry.n_nodes > 0)
        ? engine.forward_tree_verify_with_carry(slot_id, plan, scratch_carry, out_logits, err)
        : engine.forward_tree_verify(slot_id, plan, out_logits, err);
  };
  const auto before = lanes_before(engine, {slot_id});
  bool ok = run_once();
  if (allow_evict) {
    while (!ok && is_oom_error(err) && before.unmoved() && engine.evict_lru_slot(slot_id)) {
      ok = run_once();
    }
  }
  out_verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
  if (out_used_sparse) *out_used_sparse = used_sp;
  return ok;
}

bool update_solospec_verify_carry_after_walk(
    const kps::keel::solospec::VellumTreePlan& plan,
    int32_t last_node,
    const SoloSpecCarryGroupMap& carry_groups,
    const std::vector<float>& verify_logits,
    int32_t vocab_size,
    bool stopping,
    const kps::keel::solospec::SoloSpecConfig& ss_cfg,
    kps::keel::solospec::SoloSpecCarryState& carry_state,
    SoloSpecVerifyCarryState& verify_carry,
    const kps::keel::MuseGlimmerEngine::SparseLogitsBatch* verify_sparse = nullptr) {
  const int32_t grp = stopping ? -1 : carry_groups.find_group(last_node);
  if (grp >= 0) {
    const int32_t g_off = carry_groups.offsets[static_cast<size_t>(grp)];
    const int32_t g_cnt = carry_groups.counts[static_cast<size_t>(grp)];
    const int32_t start_row = plan.n_nodes + g_off;
    if (verify_sparse != nullptr && verify_sparse->valid() &&
        g_cnt >= 2 && verify_sparse->n_rows >= start_row + g_cnt) {
      const size_t stride = static_cast<size_t>(verify_sparse->id_stride);
      const size_t elem_off = static_cast<size_t>(start_row) * stride;
      const size_t elem_cnt = static_cast<size_t>(g_cnt) * stride;
      verify_carry.sparse_logits.n_rows = g_cnt;
      verify_carry.sparse_logits.id_stride = verify_sparse->id_stride;
      verify_carry.sparse_logits.ids.assign(
          verify_sparse->ids.begin() + static_cast<std::ptrdiff_t>(elem_off),
          verify_sparse->ids.begin() + static_cast<std::ptrdiff_t>(elem_off + elem_cnt));
      verify_carry.sparse_logits.logits.assign(
          verify_sparse->logits.begin() + static_cast<std::ptrdiff_t>(elem_off),
          verify_sparse->logits.begin() + static_cast<std::ptrdiff_t>(elem_off + elem_cnt));
      verify_carry.sparse_logits.counts.assign(
          verify_sparse->counts.begin() + static_cast<std::ptrdiff_t>(start_row),
          verify_sparse->counts.begin() + static_cast<std::ptrdiff_t>(start_row + g_cnt));
      verify_carry.n_depths = g_cnt;
      verify_carry.use_sparse = true;
      verify_carry.valid = true;
      carry_state.clear();
      return true;
    }
    const size_t V = static_cast<size_t>(vocab_size);
    const size_t offset = static_cast<size_t>(start_row) * V;
    const size_t count = static_cast<size_t>(g_cnt) * V;
    if (g_cnt >= 2 && verify_logits.size() >= offset + count) {
      verify_carry.draft_logits.assign(
          verify_logits.begin() + static_cast<std::ptrdiff_t>(offset),
          verify_logits.begin() + static_cast<std::ptrdiff_t>(offset + count));
      verify_carry.n_depths = g_cnt;
      verify_carry.use_sparse = false;
      verify_carry.valid = true;
      carry_state.clear();
      return true;
    }
  }
  verify_carry.clear();
  if (!stopping && ss_cfg.carry_top_k > 0) {
    populate_carry_from_tree(
        plan, last_node, verify_logits.data(), vocab_size, ss_cfg.carry_top_k, carry_state, verify_sparse);
  } else {
    carry_state.clear();
  }
  return false;
}

template <typename SampleRowFn, typename CommitFn>
void walk_solospec_tree_verify_impl(
    const kps::keel::solospec::VellumTreePlan& plan,
    SampleRowFn&& sample_row,
    CommitFn&& on_commit,
    std::array<int32_t, kps::keel::solospec::kMaxTreeNodes>& accepted_path,
    int32_t& out_keep_count,
    int32_t& out_accepted_drafts,
    int32_t& out_last_node) {
  accepted_path[0] = 0;
  out_keep_count = 1;
  out_accepted_drafts = 0;
  out_last_node = 0;

  int32_t cur_node = 0;
  while (true) {
    const int32_t sampled_tok = sample_row(cur_node);
    const bool finished = on_commit(sampled_tok);
    if (finished) break;

    const int32_t child = plan.find_child_by_token(cur_node, sampled_tok);
    if (child >= 0 && out_keep_count < kps::keel::solospec::kMaxTreeNodes) {
      accepted_path[static_cast<size_t>(out_keep_count++)] = child;
      ++out_accepted_drafts;
      cur_node = child;
      out_last_node = child;
      continue;
    }
    break;
  }
}

template <typename CommitFn>
void walk_solospec_tree_verify(
    const kps::keel::solospec::VellumTreePlan& plan,
    std::vector<float>& verify_logits,
    int32_t vocab_size,
    MuseToolConstraint* constraint,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    const kps::keel::TokenizerTable& tok,
    CommitFn&& on_commit,
    std::array<int32_t, kps::keel::solospec::kMaxTreeNodes>& accepted_path,
    int32_t& out_keep_count,
    int32_t& out_accepted_drafts,
    int32_t& out_last_node) {
  walk_solospec_tree_verify_impl(
      plan,
      [&](int32_t cur_node) {
        const std::span<float> row_logits(
            verify_logits.data() + static_cast<size_t>(cur_node) * static_cast<size_t>(vocab_size),
            static_cast<size_t>(vocab_size));
        return (constraint != nullptr && constraint->active())
            ? constraint->sample_next(row_logits, sampling, rng, tok)
            : sample_logits_span(row_logits, sampling, rng);
      },
      std::forward<CommitFn>(on_commit),
      accepted_path, out_keep_count, out_accepted_drafts, out_last_node);
}

template <typename CommitFn>
void walk_solospec_tree_verify_sparse(
    const kps::keel::solospec::VellumTreePlan& plan,
    const kps::keel::MuseGlimmerEngine::SparseLogitsBatch& verify_sparse,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    CommitFn&& on_commit,
    std::array<int32_t, kps::keel::solospec::kMaxTreeNodes>& accepted_path,
    int32_t& out_keep_count,
    int32_t& out_accepted_drafts,
    int32_t& out_last_node) {
  walk_solospec_tree_verify_impl(
      plan,
      [&](int32_t cur_node) {
        const auto rw = verify_sparse.row(cur_node);
        const int32_t cnt = std::max(0, std::min(rw.count, verify_sparse.id_stride));
        return sample_shortlist_span(
            std::span<const int32_t>(rw.ids, static_cast<size_t>(cnt)),
            std::span<const float>(rw.logits, static_cast<size_t>(cnt)),
            sampling, rng);
      },
      std::forward<CommitFn>(on_commit),
      accepted_path, out_keep_count, out_accepted_drafts, out_last_node);
}

[[nodiscard]] int32_t batched_solospec_slot_width(
    int32_t B,
    int32_t total_demand,
    int32_t max_solospec_batch,
    int32_t cfg_block,
    int32_t max_batch,
    int32_t max_logit_rows) noexcept {
  const int32_t cap_b = std::min<int32_t>(8, max_solospec_batch);
  if (B < 2 || B > cap_b || total_demand > cap_b || max_batch < B || max_logit_rows < B) return 0;
  const int32_t k_budget = std::min<int32_t>(
      {kps::keel::MuseGlimmerEngine::kMaxGraphTokens / B, max_batch / B, max_logit_rows / B});
  const int32_t w = (cfg_block > 0) ? std::min(cfg_block, k_budget) : k_budget;
  return (w >= 2) ? w : 0;
}

template <typename SampleRowFn, typename CommitFn>
void walk_linear_verify_impl(
    std::span<const int32_t> proposed_tokens,
    SampleRowFn&& sample_row,
    CommitFn&& on_commit,
    std::vector<int32_t>& out_accepted_tokens,
    int32_t& out_accepted_drafts) {
  out_accepted_tokens.clear();
  out_accepted_tokens.reserve(proposed_tokens.size());
  out_accepted_tokens.push_back(proposed_tokens[0]);
  out_accepted_drafts = 0;
  for (size_t i = 0; i < proposed_tokens.size(); ++i) {
    const int32_t sampled_tok = sample_row(static_cast<int32_t>(i));
    if (on_commit(sampled_tok)) break;
    if (i + 1u < proposed_tokens.size() && sampled_tok == proposed_tokens[i + 1u]) {
      out_accepted_tokens.push_back(sampled_tok);
      ++out_accepted_drafts;
      continue;
    }
    break;
  }
}

enum class InkwellStepStatus : uint8_t { Skipped = 0, Ok = 1, Failed = 2 };

template <typename CommitFn, typename GeneratedFn, typename SettleFn>
InkwellStepStatus execute_linear_verify_tokens(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    int32_t base_pos,
    const std::vector<int32_t>& proposed_tokens,
    int32_t proposed,
    int32_t max_w,
    MuseToolConstraint* constraint,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    const kps::keel::TokenizerTable& tok,
    bool allow_evict,
    std::vector<float>& dense_logits,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch& sparse_logits,
    CommitFn&& on_commit,
    GeneratedFn&& generated_count,
    SettleFn&& on_settle,
    int32_t& out_accepted,
    double& out_verify_ms,
    bool& out_finished,
    std::string& out_err) {
  out_accepted = 0;
  out_verify_ms = 0.0;
  out_finished = false;
  out_err.clear();

  const int32_t L = static_cast<int32_t>(proposed_tokens.size());
  const bool constraint_active = (constraint != nullptr && constraint->active());
  const bool use_greedy = (!constraint_active && sampling.temperature <= 1e-6);
  const bool want_sparse = (!use_greedy &&
                            can_use_sparse_solospec_verify(engine, constraint, sampling) &&
                            L <= engine.lm_head_shortlist_max_sparse_rows());
  const int32_t V = engine.arch().vocab_size;
  std::vector<int32_t> argmax_rows;
  bool used_sparse = false;
  dense_logits.clear();
  sparse_logits.clear();

  const auto tv0 = std::chrono::steady_clock::now();
  auto run_ver = [&]() {
    if (use_greedy) {
      return engine.forward_linear_verify(slot_id, proposed_tokens, nullptr, &argmax_rows, out_err);
    }
    if (want_sparse) {
      return engine.forward_linear_verify_sparse(
          slot_id, proposed_tokens, sparse_logits, &dense_logits, nullptr, used_sparse, out_err);
    }
    return engine.forward_linear_verify(slot_id, proposed_tokens, &dense_logits, nullptr, out_err);
  };
  const auto before = lanes_before(engine, {slot_id});
  bool ok = run_ver();
  while (!ok && allow_evict && is_oom_error(out_err) && before.unmoved() && engine.evict_lru_slot(slot_id)) {
    ok = run_ver();
  }
  out_verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
  if (!ok) return InkwellStepStatus::Failed;

  std::vector<int32_t> accepted_tokens;
  auto commit_wrap = [&](int32_t tid) {
    out_finished = on_commit(tid);
    return out_finished;
  };
  if (use_greedy) {
    walk_linear_verify_impl(
        proposed_tokens,
        [&](int32_t i) { return argmax_rows[static_cast<size_t>(i)]; },
        commit_wrap, accepted_tokens, out_accepted);
  } else if (used_sparse) {
    walk_linear_verify_impl(
        proposed_tokens,
        [&](int32_t i) {
          const auto rw = sparse_logits.row(i);
          const int32_t cnt = std::max(0, std::min(rw.count, sparse_logits.id_stride));
          return sample_shortlist_span(
              std::span<const int32_t>(rw.ids, static_cast<size_t>(cnt)),
              std::span<const float>(rw.logits, static_cast<size_t>(cnt)),
              sampling, rng);
        },
        commit_wrap, accepted_tokens, out_accepted);
  } else {
    walk_linear_verify_impl(
        proposed_tokens,
        [&](int32_t i) {
          const std::span<float> row_logits(
              dense_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V),
              static_cast<size_t>(V));
          return constraint_active
              ? constraint->sample_next(row_logits, sampling, rng, tok)
              : sample_logits_span(row_logits, sampling, rng);
        },
        commit_wrap, accepted_tokens, out_accepted);
  }

  on_settle(out_accepted, proposed, generated_count(), max_w);
  if (!engine.commit_linear_verify(slot_id, base_pos, L, accepted_tokens, out_err)) {
    if (!out_finished) return InkwellStepStatus::Failed;
    engine.reset_slot(slot_id);  // answered already, but the page's rows and its words no longer agree
  }
  return InkwellStepStatus::Ok;
}

template <typename CommitFn, typename GeneratedFn>
InkwellStepStatus run_inkwell_linear_verify_step(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    kps::serve::InkwellPromptIndex& p_index,
    std::span<const int32_t> prompt_tokens,
    std::span<const int32_t> history_tokens,
    int32_t remaining,
    int32_t ink_max_verify,
    int32_t max_batch,
    MuseToolConstraint* constraint,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    const kps::keel::TokenizerTable& tok,
    bool allow_evict,
    std::vector<float>& dense_logits,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch& sparse_logits,
    CommitFn&& on_commit,
    GeneratedFn&& generated_count,
    int32_t& out_proposed,
    int32_t& out_accepted,
    double& out_verify_ms,
    bool& out_finished,
    std::string& out_err) {
  out_proposed = 0;
  out_accepted = 0;
  out_verify_ms = 0.0;
  out_finished = false;
  out_err.clear();

  const int32_t base_pos = engine.slot_pos(slot_id);
  const int32_t max_w = std::min<int32_t>(
      {ink_max_verify, engine.max_logit_rows(), max_batch, std::max(1, remaining + 1)});
  if (remaining < 3 || max_w < 4) return InkwellStepStatus::Skipped;

  std::vector<int32_t> proposed_tokens;
  const int32_t proposed = p_index.propose_linear(prompt_tokens, history_tokens, remaining, proposed_tokens, max_w);
  if (proposed <= 0) return InkwellStepStatus::Skipped;
  out_proposed = proposed;

  return execute_linear_verify_tokens(
      engine, slot_id, base_pos, proposed_tokens, proposed, max_w,
      constraint, sampling, rng, tok, allow_evict, dense_logits, sparse_logits,
      std::forward<CommitFn>(on_commit), std::forward<GeneratedFn>(generated_count),
      [&](int32_t acc, int32_t prop, int32_t gen, int32_t mw) { p_index.settle(acc, prop, gen, mw); },
      out_accepted, out_verify_ms, out_finished, out_err);
}

template <typename CommitFn, typename GeneratedFn>
InkwellStepStatus run_ngram_linear_verify_step(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    const kps::serve::NgramMapPool& ngram_pool,
    kps::serve::NgramSessionState& ngram_state,
    std::span<const int32_t> history_tokens,
    int32_t remaining,
    int32_t max_batch,
    MuseToolConstraint* constraint,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    const kps::keel::TokenizerTable& tok,
    bool allow_evict,
    std::vector<float>& dense_logits,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch& sparse_logits,
    CommitFn&& on_commit,
    GeneratedFn&& generated_count,
    int32_t& out_proposed,
    int32_t& out_accepted,
    double& out_verify_ms,
    bool& out_finished,
    std::string& out_err) {
  out_proposed = 0;
  out_accepted = 0;
  out_verify_ms = 0.0;
  out_finished = false;
  out_err.clear();

  const int32_t base_pos = engine.slot_pos(slot_id);
  const int32_t max_w = std::min<int32_t>(
      {kps::serve::NgramMapPool::kMaxLinearWidth, engine.max_logit_rows(), max_batch, std::max(1, remaining + 1)});
  if (remaining < kps::serve::NgramMapPool::kMinSuffix || max_w < 4) return InkwellStepStatus::Skipped;

  std::vector<int32_t> proposed_tokens;
  const int32_t proposed = ngram_pool.propose_linear(
      history_tokens, generated_count(), remaining, ngram_state, proposed_tokens, max_w);
  if (proposed <= 0) return InkwellStepStatus::Skipped;
  out_proposed = proposed;

  return execute_linear_verify_tokens(
      engine, slot_id, base_pos, proposed_tokens, proposed, max_w,
      constraint, sampling, rng, tok, allow_evict, dense_logits, sparse_logits,
      std::forward<CommitFn>(on_commit), std::forward<GeneratedFn>(generated_count),
      [&](int32_t acc, int32_t prop, int32_t gen, int32_t mw) { ngram_state.settle(acc, prop, gen, mw); },
      out_accepted, out_verify_ms, out_finished, out_err);
}

template <typename CommitFn, typename GeneratedFn>
InkwellStepStatus run_sam_linear_verify_step(
    kps::keel::MuseGlimmerEngine& engine,
    int32_t slot_id,
    kps::serve::SuffixAutomaton& local_sam,
    int32_t& sam_hit_streak,
    std::span<const int32_t> history_tokens,
    int32_t cur_tok,
    int32_t remaining,
    int32_t sam_max_verify,
    int32_t max_batch,
    MuseToolConstraint* constraint,
    const SamplingConfig& sampling,
    std::mt19937_64& rng,
    const kps::keel::TokenizerTable& tok,
    bool allow_evict,
    std::vector<float>& dense_logits,
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch& sparse_logits,
    CommitFn&& on_commit,
    GeneratedFn&& generated_count,
    int32_t& out_proposed,
    int32_t& out_accepted,
    double& out_verify_ms,
    bool& out_finished,
    std::string& out_err) {
  out_proposed = 0;
  out_accepted = 0;
  out_verify_ms = 0.0;
  out_finished = false;
  out_err.clear();

  constexpr int32_t kSoloLinearMinMatch = 16;
  constexpr int32_t kSoloLinearMinDraft = 24;
  const int32_t base_pos = engine.slot_pos(slot_id);
  const int32_t max_w = std::min<int32_t>(
      {sam_max_verify, engine.max_logit_rows(), max_batch, std::max(1, remaining + 1)});
  if (remaining < kSoloLinearMinDraft || max_w <= kSoloLinearMinDraft ||
      history_tokens.size() < static_cast<size_t>(kSoloLinearMinMatch + 1)) {
    return InkwellStepStatus::Skipped;
  }

  local_sam.sync_history(history_tokens);
  std::vector<int32_t> drafts;
  int32_t match_len = 0;
  const int32_t eos_id = engine.arch().eos_token_id;
  const int32_t eot_id = engine.arch().eot_token_id;
  const int32_t n_draft = local_sam.propose_self_suffix(
      kSoloLinearMinMatch, max_w - 1, engine.arch().vocab_size, drafts, &match_len,
      [eos_id, eot_id](int32_t t) { return t == eos_id || t == eot_id; });
  if (match_len < kSoloLinearMinMatch || n_draft < kSoloLinearMinDraft) {
    return InkwellStepStatus::Skipped;
  }

  std::vector<int32_t> proposed_tokens;
  proposed_tokens.reserve(static_cast<size_t>(n_draft + 1));
  proposed_tokens.push_back(cur_tok);
  proposed_tokens.insert(proposed_tokens.end(), drafts.begin(), drafts.begin() + n_draft);
  out_proposed = n_draft;

  return execute_linear_verify_tokens(
      engine, slot_id, base_pos, proposed_tokens, n_draft, max_w,
      constraint, sampling, rng, tok, allow_evict, dense_logits, sparse_logits,
      std::forward<CommitFn>(on_commit), std::forward<GeneratedFn>(generated_count),
      [&](int32_t acc, int32_t, int32_t, int32_t) {
        sam_hit_streak = (acc >= 2) ? (sam_hit_streak + 1) : 0;
      },
      out_accepted, out_verify_ms, out_finished, out_err);
}

std::string extract_message_content(std::string_view val) {
  if (val == "null" || val.empty()) return {};
  if (val.front() == '"') return kps::serve::native_json_wire::string(val);
  if (val.front() == '[') {
    std::string out;
    for (auto part_v : kps::serve::native_json_wire::array(val)) {
      auto pobj = kps::serve::native_json_wire::object(part_v);
      if (pobj.count("text") && pobj["text"] != "null") {
        if (!out.empty()) out += "\n";
        out += kps::serve::native_json_wire::string(pobj["text"]);
      }
    }
    return out;
  }
  return {};
}

// Appends user message parts into `conv`, decoding inline base64 data-URI images,
// OpenAI `input_audio` payloads, and synced video+audio clips into `req` while keeping
// all untrusted user text inside `.content(...)` spans.
void append_user_content_with_images(
    std::string_view val,
    const CliOptions& opts,
    bool allow_images,
    bool allow_audio,
    kps::serve::RenderedPrompt& conv,
    ParsedChatRequest& req,
    const kps::keel::biweave_gpu::BiweaveGpuAstTagger* ast_tagger = nullptr) {
  if (val == "null" || val.empty()) return;
  if (val.front() == '"') {
    conv.content(kps::serve::native_json_wire::string(val));
    return;
  }
  if (val.front() != '[') return;
  const bool use_biweave = !opts.biweave_vision_trunk_path.empty() && !opts.biweave_vision_proj_path.empty();
  bool need_nl = false;
  for (auto part_v : kps::serve::native_json_wire::array(val)) {
    auto pobj = kps::serve::native_json_wire::object(part_v);
    std::string ptype;
    if (auto it = pobj.find("type"); it != pobj.end() && it->second != "null") {
      ptype = kps::serve::native_json_wire::string(it->second);
    }
    auto has_key = [&](const char* k) {
      auto it = pobj.find(k);
      return it != pobj.end() && !it->second.empty() && it->second != "null";
    };
    const bool is_img = (ptype == "image_url" || ptype == "input_image" || ptype == "image") ||
                        (ptype.empty() && (has_key("image_url") || has_key("input_image") || has_key("image")));
    const bool is_aud = (ptype == "input_audio" || ptype == "audio" || ptype == "audio_url") ||
                        (ptype.empty() && (has_key("input_audio") || has_key("audio") || has_key("audio_url")));
    const bool is_vid = (ptype == "video_url" || ptype == "input_video" || ptype == "video") ||
                        (ptype.empty() && (has_key("video_url") || has_key("input_video") || has_key("video")));
    if (is_img) {
      kps::serve::muse_frame_detail::append_muse_image_part(
          kps::serve::muse_frame_detail::fields_of(part_v),
          allow_images, opts.vision_max_tokens, conv, &req.images, &req.vision_sig,
          use_biweave ? &req.biweave_clips : nullptr, &req.media_order,
          use_biweave && opts.grounded_vision_facts);
      need_nl = false;
    } else if (is_aud) {
      kps::serve::muse_frame_detail::append_muse_audio_part(
          kps::serve::muse_frame_detail::fields_of(part_v),
          allow_audio, conv, &req.biweave_audio_chunks, &req.vision_sig,
          &req.media_order, opts.media_root,
          opts.grounded_audio_facts, ast_tagger);
      need_nl = false;
    } else if (is_vid) {
      kps::serve::muse_frame_detail::append_muse_video_part(
          kps::serve::muse_frame_detail::fields_of(part_v),
          allow_images, allow_audio, opts.vision_max_tokens, conv, &req.vision_sig,
          use_biweave ? &req.biweave_clips : nullptr, &req.biweave_audio_chunks,
          &req.media_order, opts.media_root);
      need_nl = false;
    } else if (auto tit = pobj.find("text"); tit != pobj.end() && tit->second != "null") {
      if (need_nl) conv.content("\n");
      conv.content(kps::serve::native_json_wire::string(tit->second));
      need_nl = true;
    }
  }
}

ParsedChatRequest parse_openai_chat_request(
    const std::string& json_body,
    const CliOptions& opts,
    bool allow_images = false,
    bool allow_audio = false,
    const kps::keel::biweave_gpu::BiweaveGpuAstTagger* ast_tagger = nullptr) {
  ParsedChatRequest req{};
  req.effort = opts.reasoning_effort;
  req.frame = opts.frame;
  if (!opts.biweave_tts_default_voice.empty()) {
    req.audio_out.voice = opts.biweave_tts_default_voice;
  }
  bool someone_wakes = false;
  req.max_tokens = opts.max_tokens;

  auto parse_signed_i64 = [](std::string_view raw, const char* name) -> int64_t {
    int64_t v = 0;
    if (!parse_i64(raw, v)) throw std::runtime_error(std::string(name) + " must be an integer");
    return v;
  };
  auto root = kps::serve::native_json_wire::object(json_body);
  if (auto it = root.find("max_tokens"); it != root.end() && it->second != "null") {
    const int64_t mt = parse_signed_i64(it->second, "max_tokens");
    if (mt < 1 || mt > 131072) throw std::runtime_error("max_tokens must be in [1, 131072]");
    req.max_tokens = static_cast<int32_t>(mt);
  } else if (auto it2 = root.find("max_completion_tokens"); it2 != root.end() && it2->second != "null") {
    const int64_t mt = parse_signed_i64(it2->second, "max_completion_tokens");
    if (mt < 1 || mt > 131072) throw std::runtime_error("max_completion_tokens must be in [1, 131072]");
    req.max_tokens = static_cast<int32_t>(mt);
  }

  if (auto it = root.find("temperature"); it != root.end() && it->second != "null") {
    req.sampling.temperature = kps::serve::native_json_wire::number(it->second, "temperature");
    if (!std::isfinite(req.sampling.temperature) || req.sampling.temperature < 0.0 || req.sampling.temperature > 10.0) {
      throw std::runtime_error("temperature must be in [0.0, 10.0]");
    }
  }
  if (auto it = root.find("top_p"); it != root.end() && it->second != "null") {
    req.sampling.top_p = kps::serve::native_json_wire::number(it->second, "top_p");
    if (!std::isfinite(req.sampling.top_p) || req.sampling.top_p <= 0.0 || req.sampling.top_p > 1.0) {
      throw std::runtime_error("top_p must be in (0.0, 1.0]");
    }
  }
  if (auto it = root.find("min_p"); it != root.end() && it->second != "null") {
    req.sampling.min_p = kps::serve::native_json_wire::number(it->second, "min_p");
    if (!std::isfinite(req.sampling.min_p) || req.sampling.min_p < 0.0 || req.sampling.min_p > 1.0) {
      throw std::runtime_error("min_p must be in [0.0, 1.0]");
    }
  }
  if (auto it = root.find("top_k"); it != root.end() && it->second != "null") {
    const int64_t tk = parse_signed_i64(it->second, "top_k");
    if (tk < 0 || tk > 250000) throw std::runtime_error("top_k must be >= 0");
    req.sampling.top_k = static_cast<int32_t>(tk);
  }
  if (auto it = root.find("seed"); it != root.end() && it->second != "null") {
    req.sampling.seed = kps::serve::native_json_wire::unsigned_integer(it->second, "seed");
    req.sampling.seeded = true;
  }
  auto parse_json_bool = [](std::string_view v, const char* name) -> bool {
    if (v == "true") return true;
    if (v == "false") return false;
    throw std::runtime_error(std::string(name) + " must be a boolean");
  };
  if (auto it = root.find("stream"); it != root.end() && it->second != "null") {
    req.stream = parse_json_bool(it->second, "stream");
  }
  if (auto it = root.find("cache_prompt"); it != root.end() && it->second != "null") {
    req.cache_prompt = parse_json_bool(it->second, "cache_prompt");
  }
  if (opts.slot_idle_ttl_s == 0) req.cache_prompt = false;  // this serve keeps nothing
  if (auto it = root.find("cache_ttl_s"); it != root.end() && it->second != "null") {
    int64_t seconds = 0;
    if (!parse_i64(it->second, seconds) || seconds < 1) throw std::runtime_error("cache_ttl_s must be a whole number of seconds, 1 or more");
    req.cache_ttl_s = static_cast<int32_t>(std::min<int64_t>(seconds, kps::keel::kNeverIdleS));
  }
  req.cache_ttl_s = kps::keel::named_or_default_s(req.cache_ttl_s, opts.slot_idle_default_s);
  if (auto it = root.find("scope_key"); it != root.end() && it->second != "null") {
    if (!it->second.starts_with('"')) throw std::runtime_error("scope_key must be a string");
    req.scope_key = kps::serve::native_json_wire::string(it->second);
  }
  if (auto it = root.find("modalities"); it != root.end() && it->second != "null") {
    std::string merr;
    if (!kps::serve::dory2::parse_chat_modalities_json(it->second, req.audio_out.want_audio, merr)) {
      throw std::runtime_error(merr);
    }
  }
  if (auto it = root.find("audio"); it != root.end() && it->second != "null") {
    std::string aerr;
    if (!kps::serve::dory2::parse_chat_audio_output_json(it->second, req.audio_out, aerr)) {
      throw std::runtime_error(aerr);
    }
  }
  if (auto it = root.find("parallel_tool_calls"); it != root.end() && it->second != "null") {
    req.parallel_tool_calls = parse_json_bool(it->second, "parallel_tool_calls");
  }
  if (auto it = root.find("stream_options"); it != root.end() && it->second != "null") {
    auto so = kps::serve::native_json_wire::object(it->second);
    if (auto iu = so.find("include_usage"); iu != so.end() && iu->second != "null") {
      req.include_usage = parse_json_bool(iu->second, "include_usage");
    }
  }
  if (auto it = root.find("stop"); it != root.end() && it->second != "null") {
    if (!it->second.empty() && it->second.front() == '"') {
      auto s = kps::serve::native_json_wire::string(it->second);
      if (!s.empty()) req.stop_seqs.push_back(std::move(s));
    } else if (!it->second.empty() && it->second.front() == '[') {
      for (auto sv : kps::serve::native_json_wire::array(it->second)) {
        auto s = kps::serve::native_json_wire::string(sv);
        if (!s.empty()) req.stop_seqs.push_back(std::move(s));
      }
    }
  }
  const auto effort_said = [](std::string_view v) {  // a name or a number in quotes, or a number bare
    if (v.starts_with('"')) return kps::serve::native_json_wire::string(v);
    return v.find_first_not_of("0123456789") == std::string_view::npos ? std::string(v) : std::string();
  };
  const auto norm_effort = [](std::string e) {
    return (e == "none" || e == "minimal") ? std::string("low") : e;
  };
  if (auto it = root.find("reasoning_effort"); it != root.end() && it->second != "null") {
    req.effort = norm_effort(effort_said(it->second));
  }
  if (auto it = root.find("reasoning"); it != root.end() && it->second != "null") {
    auto robj = kps::serve::native_json_wire::object(it->second);
    if (auto ex = robj.find("exclude"); ex != robj.end() && ex->second != "null") {
      req.exclude_reasoning = parse_json_bool(ex->second, "reasoning.exclude");
    }
    if (auto ef = robj.find("effort"); ef != robj.end() && ef->second != "null") {
      req.effort = norm_effort(effort_said(ef->second));
    }
  }
  auto parse_answer_room_field = [](std::string_view raw) -> int32_t {
    int64_t n = 0;
    const char* end = raw.data() + raw.size();
    const auto rd = std::from_chars(raw.data(), end, n);
    if (rd.ec != std::errc{} || rd.ptr != end || n < 0 || n > 65536) {
      throw std::runtime_error("thinking_answer_room must be an integer in 0..65536");
    }
    return static_cast<int32_t>(n);
  };
  if (auto it = root.find("thinking_answer_room"); it != root.end() && it->second != "null") {
    req.thinking_answer_room = parse_answer_room_field(it->second);
  }
  if (auto it = root.find("chat_template_kwargs"); it != root.end() && it->second != "null") {
    auto kw = kps::serve::native_json_wire::object(it->second);
    if (auto re = kw.find("reasoning_effort"); re != kw.end() && re->second != "null") {
      req.effort = norm_effort(effort_said(re->second));
    }
    if (req.thinking_answer_room < 0) {
      if (auto tr = kw.find("thinking_answer_room"); tr != kw.end() && tr->second != "null") {
        req.thinking_answer_room = parse_answer_room_field(tr->second);
      }
    }
    if (auto f = kw.find("frame"); f != kw.end() && f->second != "null") {
      const auto frame = kps::serve::muse_frame_named(kps::serve::native_json_wire::string(f->second));
      if (!frame) throw std::runtime_error("chat_template_kwargs.frame must be welcome, maker, or today");
      req.frame = *frame;
    }
    // The caller's own page says who wakes, and this field says that it does. Without it the page is hers alone.
    if (auto who = kw.find("model_identity"); who != kw.end() && !who->second.empty() && who->second.front() == '"') {
      const auto name = kps::serve::native_json_wire::string(who->second);
      someone_wakes = name.find_first_not_of(" \n\r\t") != std::string::npos && !name.starts_with("You are Muse");
    }
  }

  const auto strength = effort_to_strength(req.effort);
  if (!strength) {
    throw std::runtime_error("reasoning_effort must be low, medium, high, xhigh, or a whole number from 1 to " + std::to_string(kTopStrength));
  }

  // Parse and validate optional OpenAI tools & tool_choice.
  if (auto it = root.find("tool_choice"); it != root.end() && it->second != "null") {
    if (it->second.empty()) {
      throw std::runtime_error("invalid tool_choice");
    } else if (it->second.front() == '"') {
      const std::string mode = kps::serve::native_json_wire::string(it->second);
      if (mode == "auto") {
        req.tool_choice = ToolChoiceMode::Auto;
      } else if (mode == "none") {
        req.tool_choice = ToolChoiceMode::None;
      } else if (mode == "required") {
        req.tool_choice = ToolChoiceMode::Required;
      } else {
        throw std::runtime_error("tool_choice must be auto, none, required, or a named function object");
      }
    } else if (it->second.front() == '{') {
      auto tc = kps::serve::native_json_wire::object(it->second);
      if (auto ty = tc.find("type"); ty != tc.end() && ty->second != "null") {
        if (kps::serve::native_json_wire::string(ty->second) != "function") {
          throw std::runtime_error("tool_choice.type must be 'function'");
        }
      }
      auto fn_it = tc.find("function");
      if (fn_it == tc.end() || fn_it->second == "null" || fn_it->second.empty() ||
          fn_it->second.front() != '{') {
        throw std::runtime_error("tool_choice object missing function object");
      }
      auto fn = kps::serve::native_json_wire::object(fn_it->second);
      auto nm = fn.find("name");
      if (nm == fn.end() || nm->second == "null" || nm->second.empty() || nm->second.front() != '"') {
        throw std::runtime_error("tool_choice object missing function.name");
      }
      std::string fname = kps::serve::native_json_wire::string(nm->second);
      if (fname.empty()) {
        throw std::runtime_error("tool_choice function.name must be non-empty");
      }
      req.tool_choice = ToolChoiceMode::Named;
      req.forced_tool_name = std::move(fname);
    } else {
      throw std::runtime_error("tool_choice must be auto, none, required, or a named function object");
    }
  }

  std::string tools_block;
  std::vector<std::string> tool_names;
  bool had_tools_field = false;
  if (auto it = root.find("tools"); it != root.end() && it->second != "null") {
    auto tarr = kps::serve::native_json_wire::array(it->second);
    if (!tarr.empty()) {
      had_tools_field = true;
      std::ostringstream ts;
      ts << "You may call tools by sending a message to `to=<tool_name>` with a JSON object of arguments.\n"
         << "Available tools:\n";
      for (auto tv : tarr) {
        auto tobj = kps::serve::native_json_wire::object(tv);
        auto fit = tobj.find("function");
        if (fit == tobj.end() || fit->second == "null") continue;
        auto fobj = kps::serve::native_json_wire::object(fit->second);
        const std::string name = (fobj.count("name") && fobj["name"] != "null")
                                     ? kps::serve::native_json_wire::string(fobj["name"]) : "";
        if (name.empty()) continue;
        const std::string desc = (fobj.count("description") && fobj["description"] != "null")
                                     ? kps::serve::native_json_wire::string(fobj["description"]) : "";
        const std::string_view params = (fobj.count("parameters") && fobj["parameters"] != "null")
                                            ? fobj["parameters"] : "{}";
        if (std::find(tool_names.begin(), tool_names.end(), name) == tool_names.end()) {
          tool_names.push_back(name);
          req.tool_schemas.emplace(name, params);
        }
        ts << "- " << name;
        if (!desc.empty()) ts << ": " << desc;
        ts << "\n  parameters: " << params << "\n";
      }
      if (req.tool_choice == ToolChoiceMode::Required) {
        ts << "You MUST call at least one of the available tools in your response.\n";
      } else if (req.tool_choice == ToolChoiceMode::Named) {
        ts << "You MUST call the tool `" << req.forced_tool_name << "` in your response.\n";
      }
      if (req.tool_choice != ToolChoiceMode::None && !tool_names.empty()) {
        tools_block = ts.str();
      }
    }
  }
  if (req.tool_choice == ToolChoiceMode::Required && tool_names.empty()) {
    throw std::runtime_error("tool_choice 'required' requires non-empty tools");
  }
  if (req.tool_choice == ToolChoiceMode::Named) {
    if (tool_names.empty()) {
      throw std::runtime_error("named tool_choice requires non-empty tools");
    }
    if (std::find(tool_names.begin(), tool_names.end(), req.forced_tool_name) == tool_names.end()) {
      throw std::runtime_error("tool_choice function.name not found in tools: " + req.forced_tool_name);
    }
  }
  if (req.tool_choice != ToolChoiceMode::None) {
    req.offered_tool_names = std::move(tool_names);
  }

  auto mit = root.find("messages");
  if (mit == root.end()) throw std::runtime_error("missing messages field");
  if (kps::serve::native_json_wire::array(mit->second).empty()) throw std::runtime_error("messages is empty");
  if (auto it = root.find("n"); it != root.end() && it->second != "null" && parse_signed_i64(it->second, "n") != 1) {
    throw std::runtime_error("n must be 1: this server writes one answer to a request");
  }
  if (req.frame != kps::serve::MuseFrame::Today) {
    const auto tools = root.find("tools");
    const auto format = root.find("response_format");
    kps::serve::MuseFrameRequest frame;
    frame.frame = req.frame;
    frame.messages = mit->second;
    if (tools != root.end() && req.tool_choice != ToolChoiceMode::None) frame.tools = tools->second;
    if (format != root.end()) frame.response_format = format->second;
    frame.strength = *strength;
    frame.someone_wakes = someone_wakes;
    frame.named_tool = req.tool_choice == ToolChoiceMode::Named ? std::string_view(req.forced_tool_name) : std::string_view{};
    frame.allow_images = allow_images;
    frame.allow_audio = allow_audio;
    frame.vision_max_tokens = opts.vision_max_tokens;
    frame.images = &req.images;
    frame.biweave_clips = (!opts.biweave_vision_trunk_path.empty() && !opts.biweave_vision_proj_path.empty())
        ? &req.biweave_clips : nullptr;
    frame.biweave_audio_chunks = &req.biweave_audio_chunks;
    frame.media_order = &req.media_order;
    frame.vision_sig = &req.vision_sig;
    frame.allowed_media_root = opts.media_root;
    frame.grounded_vision_facts =
        (!opts.biweave_vision_trunk_path.empty() && !opts.biweave_vision_proj_path.empty()) &&
        opts.grounded_vision_facts;
    frame.grounded_audio_facts = opts.grounded_audio_facts;
    frame.ast_tagger = ast_tagger;
    req.page = kps::serve::render_muse_page(frame);
    return req;
  }

  std::vector<std::string> sys_parts;
  bool in_opening = true;
  for (auto mview : kps::serve::native_json_wire::array(mit->second)) {
    auto mobj = kps::serve::native_json_wire::object(mview);
    std::string role = mobj.count("role") ? kps::serve::native_json_wire::string(mobj["role"]) : "";
    std::string content = mobj.count("content") ? extract_message_content(mobj["content"]) : "";
    auto& conv = in_opening ? req.page.opening : req.page.rest;
    if (role == "system" || role == "developer") {
      if (!content.empty()) sys_parts.push_back(content);
    } else if (role == "user") {
      conv.tmpl("<|start|>user<|message|>");
      if (auto cit = mobj.find("content"); cit != mobj.end()) {
        append_user_content_with_images(cit->second, opts, allow_images, allow_audio, conv, req, ast_tagger);
      }
      conv.tmpl("<|eot|>");
    } else if (role == "assistant") {
      bool emitted = false;
      if (auto r_it = mobj.find("reasoning_content"); r_it != mobj.end() && r_it->second != "null") {
        const std::string rc = kps::serve::native_json_wire::string(r_it->second);
        if (!rc.empty()) {
          conv.tmpl("<|start|>assistant to=self<|message|>").content(rc).tmpl("<|eom|>");
          emitted = true;
        }
      }
      if (auto tc_it = mobj.find("tool_calls"); tc_it != mobj.end() && tc_it->second != "null") {
        auto tc_arr = kps::serve::native_json_wire::array(tc_it->second);
        if (!tc_arr.empty()) {
          if (!content.empty()) {
            conv.tmpl("<|start|>assistant to=commentary<|message|>").content(content).tmpl("<|eom|>");
            content.clear();
          }
          for (size_t ti = 0; ti < tc_arr.size(); ++ti) {
            auto tco = kps::serve::native_json_wire::object(tc_arr[ti]);
            if (auto fn_it = tco.find("function"); fn_it != tco.end()) {
              auto fn = kps::serve::native_json_wire::object(fn_it->second);
              const std::string nm = fn.count("name") ? kps::serve::native_json_wire::string(fn["name"]) : "tool";
              const std::string args = (fn.count("arguments") && fn["arguments"] != "null")
                                           ? kps::serve::native_json_wire::string(fn["arguments"]) : "{}";
              const char* end_tok = (ti + 1 < tc_arr.size()) ? "<|eom|>" : "<|eot|>";
              conv.tmpl("<|start|>assistant to=").content(nm).tmpl("<|message|>").content(args).tmpl(end_tok);
              emitted = true;
            }
          }
        }
      }
      if (!content.empty() || !emitted) {
        conv.tmpl("<|start|>assistant to=user<|message|>").content(content).tmpl("<|eot|>");
      }
    } else if (role == "tool") {
      std::string tname = (mobj.count("name") && mobj["name"] != "null")
                              ? kps::serve::native_json_wire::string(mobj["name"]) : "tool";
      conv.tmpl("<|start|>tool ").content(tname).tmpl("<|message|><tool_output name=\"").content(tname);
      conv.tmpl("\">\n").content(content).tmpl("\n</tool_output><|eot|>");
    } else {
      throw std::runtime_error("unsupported message role: " + role);
    }
    if (in_opening && role != "system" && role != "developer") in_opening = false;
  }
  if (!tools_block.empty()) sys_parts.push_back(std::move(tools_block));
  if (req.tool_choice == ToolChoiceMode::None && had_tools_field) {
    sys_parts.push_back("Do not invoke any tools; reply directly to the user.");
  }
  sys_parts.push_back("Reasoning strength: " + std::to_string(*strength) + ".");

  req.page.to_day.tmpl("<|begin_of_text|><|start|>system<|message|>");
  for (size_t i = 0; i < sys_parts.size(); ++i) {
    if (i > 0) req.page.to_day.tmpl("\n\n");
    req.page.to_day.content(sys_parts[i]);
  }
  req.page.to_day.tmpl("<|eot|>");
  req.page.rest.tmpl("<|start|>assistant");
  if (req.tool_choice == ToolChoiceMode::Named && !req.forced_tool_name.empty()) {
    req.page.rest.tmpl(" to=").content(req.forced_tool_name).tmpl("<|message|>");
  }
  return req;
}

// A page's tokens on one day, and where all she read before her first answer ends in them.
struct MuseDayPage {
  int32_t day = 0;
  std::vector<int32_t> toks;
  int32_t opening_end = 0;
  int32_t system_end = 0;  // where her instructions and tools end, before a caller's own words
};

// The page on `today` first; and where she has answered before, the same page on each earlier day a warm page was opened.
// Its pieces each open with a start token, so one after another their tokens are the whole page's, and only the system
// message is written again for another day.
std::vector<MuseDayPage> muse_day_pages(const kps::keel::TokenizerTable& tok, const ParsedChatRequest& req, int32_t today,
                                        const std::vector<int32_t>& earlier) {
  const auto encode = [&](const kps::serve::RenderedPrompt& piece, std::vector<int32_t>& to) {
    for (const auto id : piece.encode(tok, /*add_special=*/false)) to.push_back(static_cast<int32_t>(id));
  };
  std::vector<int32_t> after_system;
  encode(req.page.opening, after_system);
  const size_t opening = after_system.size();
  encode(req.page.rest, after_system);
  std::vector<MuseDayPage> out;
  const auto write = [&](int32_t day) {
    MuseDayPage page;
    page.day = req.page.dated ? day : 0;
    auto system = req.page.to_day;
    if (req.page.dated) system.tmpl(muse_day_words(req.frame, day)).append(req.page.from_day);
    encode(system, page.toks);
    page.system_end = static_cast<int32_t>(page.toks.size());
    page.opening_end = static_cast<int32_t>(page.toks.size() + opening);
    page.toks.insert(page.toks.end(), after_system.begin(), after_system.end());
    out.push_back(std::move(page));
  };
  write(today);
  if (req.page.dated && req.page.answered && !req.has_multimodal()) {
    for (const int32_t day : earlier) write(day);
  }
  return out;
}

MuseDayPage encode_muse_page(const kps::keel::TokenizerTable& tok, const ParsedChatRequest& req, int32_t day) {
  return muse_day_pages(tok, req, day, {}).front();
}

bool check_stop_hit(std::string& text, const std::vector<std::string>& stop_seqs) {
  for (const auto& st : stop_seqs) {
    if (st.empty()) continue;
    const size_t p = text.find(st);
    if (p != std::string::npos) {
      text.resize(p);
      return true;
    }
  }
  return false;
}

struct EncodedPrompt {
  std::vector<int32_t> toks;
  int32_t first_message_end = 0;
};

// Encoded in two parts, cut where the first message ends. The second part opens with a start token, so the two
// parts' tokens are the whole prompt's, and the tokenizer itself says where the message ends.
[[maybe_unused]] EncodedPrompt encode_prompt(const kps::keel::TokenizerTable& tok, const ParsedChatRequest& req) {
  auto page = encode_muse_page(tok, req, /*day=*/0);
  return {std::move(page.toks), page.opening_end};
}

// Dense-30B 2-bucket (32 <-> 16) hysteresis selector for `--dflash-tree-nodes auto`.
// Keeps CUDA/AQL graph captures strictly inside the two existing power-of-two buckets {16, 32}.
struct DenseTreeHysteresisState {
  static constexpr int32_t kLongCtxThreshold = 65536;
  static constexpr double kDownshiftEma = 3.2;
  static constexpr double kUpshiftEma = 3.8;
  static constexpr double kEmaAlpha = 0.25;

  double df_al_ema{4.0};
  int32_t bucket_nodes{32};
  bool was_structured{false};

  void observe_step(int32_t accepted_tokens) noexcept {
    const double sample = static_cast<double>(std::max<int32_t>(1, accepted_tokens));
    df_al_ema = kEmaAlpha * sample + (1.0 - kEmaAlpha) * df_al_ema;
  }

  [[nodiscard]] int32_t select_nodes(int32_t slot_pos, bool in_structured) noexcept {
    const bool entered_structured = in_structured && !was_structured;
    was_structured = in_structured;
    if (slot_pos >= kLongCtxThreshold) {
      bucket_nodes = 16;
      return bucket_nodes;
    }
    if (entered_structured) {
      bucket_nodes = 32;
      if (df_al_ema < kUpshiftEma) df_al_ema = kUpshiftEma;
      return bucket_nodes;
    }
    if (bucket_nodes >= 32) {
      if (df_al_ema < kDownshiftEma) bucket_nodes = 16;
    } else {
      if (df_al_ema >= kUpshiftEma) bucket_nodes = 32;
    }
    return bucket_nodes;
  }
};

// One queued/active HTTP chat completion request owned exclusively by MuseScheduler.
struct MuseJob {
  std::string comp_id;
  uint64_t req_seq = 0;
  std::vector<int32_t> ptoks;
  std::vector<MuseDayPage> days;  // the same page on today and on each day a warm page here was opened; empty when one will do
  int32_t day = 0;
  int32_t first_message_end = 0;
  int32_t system_end = 0;
  std::chrono::steady_clock::time_point came_at{};  // on the clock pages age by
  std::chrono::steady_clock::time_point page_freshened{};  // when its caller's page was marked as in use again, once
  ParsedChatRequest req;
  // One root per request, including explicit seed zero, independent of slot reuse.
  const uint64_t sampling_seed;
  std::mt19937_64 rng;
  bool need_sample = false;
  bool need_logits = false;

  // Scheduler-thread-only decode state (touched ONLY by MuseScheduler::worker_loop).
  MuseStreamChannelParser parser{};
  MuseToolConstraint constraint{};
  std::vector<uint64_t> gen_ids;
  std::vector<int32_t> history;
  kps::serve::InkwellPromptIndex prompt_index{};
  bool prompt_index_used = false;
  kps::serve::SuffixAutomaton local_sam{};
  bool sam_hybrid_enabled = false;
  int32_t sam_hit_streak = 0;
  DenseTreeHysteresisState df_hyst{};
  std::atomic<uint8_t> channel_phase{0};  // 0=header/unknown, 1=to=self, 2=to=user/tool/commentary
  kps::serve::NgramSessionState ngram_state{};
  SoloSpecEntropyGate entropy_gate{};
  kps::keel::solospec::SoloSpecCarryState carry_state{};
  SoloSpecVerifyCarryState verify_carry{};
  MuseB4VerifyCosts b4_costs{};
  std::vector<std::pair<std::string, std::string>> seen_tool_calls;
  size_t last_clean_gen_len = 0;
  std::string content_acc;
  int32_t cur_tok = 0;
  int32_t cached_toks = 0;
  int32_t n_gen = 0;
  int32_t tool_idx = 0;
  bool role_sent = false;
  bool had_tool_call = false;
  bool hit_stop_str = false;
  bool forced_answer_transition = false;
  bool async_emit = false;
  bool prefilling = false;
  kps::keel::MuseGlimmerEngine::ChunkedPrefillState prefill_st{};
  std::atomic<int32_t> read_toks{0}, page_toks{0};  // read, of how many: for the stream, which may not look at ptoks
  void note_read() noexcept {
    const auto all = static_cast<int32_t>(ptoks.size());
    page_toks.store(all, std::memory_order_relaxed);
    read_toks.store(all - (prefill_st.total_new - prefill_st.off), std::memory_order_relaxed);
  }

  // Shared completion / streaming synchronization between scheduler thread and HTTP worker.
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> sse_queue;
  std::function<bool()> transport_cancelled;
  std::atomic<bool> cancelled{false};
  bool finished = false;
  bool failed = false;
  int http_status = 200;
  std::string error_msg;
  std::string finish_reason = "stop";

  [[nodiscard]] bool is_cancelled() const noexcept {
    return cancelled.load(std::memory_order_acquire) ||
           (transport_cancelled && transport_cancelled());
  }

  MuseJob(std::string id,
          uint64_t seq,
          std::vector<int32_t> prompt_toks,
          ParsedChatRequest parsed_req,
          MuseToolConstraint tool_constraint,
          bool ink_prompt_reuse = false,
          bool solospec_entropy_gate = false,
          bool dflash_sam_hybrid = false)
      : comp_id(std::move(id)),
        req_seq(seq),
        ptoks(std::move(prompt_toks)),
        req(std::move(parsed_req)),
        sampling_seed(req.sampling.seeded ? req.sampling.seed : make_unseeded_rng_seed()),
        rng(sampling_seed),
        need_sample(req.sampling.temperature > 1e-6),
        need_logits(need_sample || tool_constraint.active()),
        constraint(std::move(tool_constraint)) {
    history = ptoks;
    page_toks.store(static_cast<int32_t>(ptoks.size()), std::memory_order_relaxed);
    ngram_state.owner = kps::serve::NgramMapPool::owner_key(req.scope_key);
    entropy_gate.enabled = solospec_entropy_gate;
    prompt_index_used = ink_prompt_reuse;
    if (ink_prompt_reuse) {
      prompt_index.reset(ptoks);
    }
    sam_hybrid_enabled = dflash_sam_hybrid;
    parser.offer(req.tool_schemas);
    if (req.tool_choice == ToolChoiceMode::Named && !req.forced_tool_name.empty()) {
      parser.start_with_recipient(req.forced_tool_name);
      channel_phase.store(2u, std::memory_order_relaxed);
    }
  }

  void read_on(std::vector<MuseDayPage> pages) {
    day = pages.front().day;
    first_message_end = pages.front().opening_end;
    system_end = pages.front().system_end;
    if (pages.size() > 1) days = std::move(pages);
  }

  // `words` as this caller asks for them: whose pages they may meet, and whether anything of them may stay.
  [[nodiscard]] kps::keel::MuseGlimmerEngine::Call as_call(std::span<const int32_t> words) const noexcept {
    return {words, req.scope_key, req.cache_prompt, req.cache_ttl_s};
  }
  [[nodiscard]] kps::keel::MuseGlimmerEngine::Call as_call() const noexcept { return as_call(ptoks); }

  // Before the page is read: the day it is read on.
  void turn_to(const MuseDayPage& page) {
    day = page.day;
    first_message_end = page.opening_end;
    system_end = page.system_end;
    if (ptoks == page.toks) return;
    history = ptoks = page.toks;
    if (prompt_index_used) prompt_index.reset(ptoks);
    if (sam_hybrid_enabled) {
      local_sam.reset_synced();
    }
  }
};

// Each admitted request owns its own sampler. Only a compatible cohort may share
// the GPU tree's single sampling descriptor; the rest still decode on this tick.
struct MuseTreeWave {
  static constexpr size_t kMaxWaveSlots = 128u;
  std::array<int32_t, kMaxWaveSlots> tree{};
  std::array<int32_t, kMaxWaveSlots> plain{};
  size_t n_tree = 0;
  size_t n_plain = 0;

  // A tree owns only the submitted slots. Pressure does not consume its exact peers;
  // an unknown device failure stops the entire wave before any further dispatch.
  template <class Fail>
  void leave_exact_peers(std::vector<int32_t>& pending, int status, Fail&& fail) const {
    if (status != 0 && status != 507) {
      for (const int32_t sid : pending) fail(sid, status);
      pending.clear();
      return;
    }
    if (status != 0) {
      for (size_t i = 0; i < n_tree; ++i) fail(tree[i], status);
    }
    pending.assign(plain.begin(), plain.begin() + n_plain);
  }
};

bool tree_sampling_compatible(const SamplingConfig& a, const SamplingConfig& b) noexcept {
  return a.temperature == b.temperature && a.top_p == b.top_p &&
         a.min_p == b.min_p && a.top_k == b.top_k;
}

// Whether the GPU tree can write for this request.
bool tree_job_fits(const MuseJob& job, bool exact_head) noexcept {
  const auto& s = job.req.sampling;
  return job.req.stop_seqs.empty() && !exact_head &&
         (s.temperature <= 1e-6 || (s.top_k >= 0 && s.top_k <= 256)) &&
         job.req.max_tokens > job.n_gen;
}

// Whether it can write the next word: not one its tool rule has just taken back.
bool tree_job_eligible(const MuseJob& job, bool exact_head) noexcept {
  return tree_job_fits(job, exact_head) && job.constraint.may_draft();
}

// Never move a greedy caller from ordinary decode to a different verifier
// arithmetic mid-request. Only sampled waves with a real tree peer can resume.
struct DFlashFallback {
  bool all_sampled = true;
  bool has_peer = false;
  void observe(const MuseJob& job, bool tree_peer) noexcept {
    all_sampled &= job.need_sample;
    has_peer |= tree_peer;
  }
  [[nodiscard]] bool can_resume() const noexcept { return all_sampled && has_peer; }
};

// Keep DFlash-2 context taps synchronized across a B >= 2 plain decode wave when every
// slot in the wave is taking a 1-token MuseToolConstraint masked step (already DFlash-2
// synced, eligible for tool drafting, and returning to GPU tree drafting once sample_next
// clears refused_). Matches B == 1 (which delegates to prefill_slot) without adding tap
// commits to plain AR crossover waves.
template <typename Pred>
[[nodiscard]] bool should_resume_plain_dflash_taps(
    bool fallback_can_resume,
    bool gpu_tree_ready,
    std::span<const int32_t> sids,
    Pred&& slot_is_masked_tool_pause) noexcept {
  if (fallback_can_resume) return true;
  if (!gpu_tree_ready || sids.size() < 2u) return false;
  for (int32_t sid : sids) {
    if (!slot_is_masked_tool_pause(sid)) return false;
  }
  return true;
}

// Clamp a PP plain cohort ring to 1 round whenever the wave fell out of GPU tree speculation
// solely because every slot is taking a 1-token MuseToolConstraint masked step, so the wave
// immediately re-enters run_pp_dflash2_cohort_ring on the next token instead of running 64 AR rounds.
[[nodiscard]] constexpr int32_t clamp_pp_plain_ring_rounds(int32_t base_rounds, bool all_masked_tool_pause) noexcept {
  return all_masked_tool_pause ? std::min<int32_t>(base_rounds, 1) : base_rounds;
}

// Never put the GPU scheduler thread into its 1-second idle wait while any slot is still
// prefilling or decoding (e.g. when `maybe_force_answer_transition` already stepped every
// decoding slot on this tick, leaving `active_sids` empty).
[[nodiscard]] constexpr bool scheduler_should_idle_wait(
    size_t active_sids, int32_t prefilling_jobs, int32_t decoding_jobs) noexcept {
  return active_sids == 0u && prefilling_jobs <= 0 && decoding_jobs <= 0;
}
// A null entry requires ordinary decoding. Ties follow the scheduler's fair order.
// When `allow_heterogeneous_sampling` is true (Coupled Gumbel-Max DFlash-2), every eligible slot
// joins the same GPU tree wave with its own per-stream sampling parameters.
// Return an empty plan to preserve the existing fallback for unsupported waves.
MuseTreeWave plan_muse_tree_wave(std::span<const int32_t> sids,
                                 std::span<const SamplingConfig* const> eligible,
                                 bool allow_split,
                                 bool allow_heterogeneous_sampling = false) noexcept {
  MuseTreeWave out{};
  if (sids.empty() || sids.size() > out.tree.size() || sids.size() != eligible.size()) return out;
  if (allow_heterogeneous_sampling) {
    size_t count = 0;
    for (const auto* candidate : eligible) {
      if (candidate) ++count;
    }
    if (count == 0 || (!allow_split && count != sids.size())) return out;
    for (size_t i = 0; i < sids.size(); ++i) {
      if (eligible[i]) {
        out.tree[out.n_tree++] = sids[i];
      } else {
        out.plain[out.n_plain++] = sids[i];
      }
    }
    return out;
  }
  const SamplingConfig* best = nullptr;
  size_t largest = 0;
  for (const auto* candidate : eligible) {
    if (!candidate) continue;
    size_t count = 0;
    for (const auto* other : eligible) {
      if (other && tree_sampling_compatible(*candidate, *other)) ++count;
    }
    if (count > largest) {
      best = candidate;
      largest = count;
    }
    if (largest * 2 >= sids.size()) break;
  }
  if (!best || (!allow_split && largest != sids.size())) return out;
  for (size_t i = 0; i < sids.size(); ++i) {
    if (eligible[i] && tree_sampling_compatible(*eligible[i], *best)) {
      out.tree[out.n_tree++] = sids[i];
    } else {
      out.plain[out.n_plain++] = sids[i];
    }
  }
  return out;
}

void format_muse_sse_delta_events(
    const std::string& comp_id,
    uint64_t req_seq,
    std::string_view model_alias,
    const MuseStreamChannelParser::Delta& d,
    int32_t& tool_idx,
    bool& role_sent,
    bool& had_tool_call,
    std::vector<std::string>& out_events,
    bool exclude_reasoning = false) {
  if (!d.reasoning.empty() && !exclude_reasoning) {
    std::ostringstream oss;
    oss << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
        << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
    if (!role_sent) { oss << "\"role\":\"assistant\","; role_sent = true; }
    oss << "\"reasoning_content\":\"" << json_escape(d.reasoning)
        << "\"},\"finish_reason\":null}]}\n\n";
    out_events.push_back(oss.str());
  }
  if (!d.content.empty()) {
    std::ostringstream oss;
    oss << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
        << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
    if (!role_sent) { oss << "\"role\":\"assistant\","; role_sent = true; }
    oss << "\"content\":\"" << json_escape(d.content)
        << "\"},\"finish_reason\":null}]}\n\n";
    out_events.push_back(oss.str());
  }
  for (const auto& tc : d.tool_calls) {
    had_tool_call = true;
    const int32_t idx = tool_idx++;
    std::ostringstream oss;
    oss << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
        << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
    if (!role_sent) { oss << "\"role\":\"assistant\","; role_sent = true; }
    oss << "\"tool_calls\":["
        << format_muse_tool_call_json(req_seq, static_cast<size_t>(idx), tc.name, tc.arguments, /*include_index=*/true)
        << "]},\"finish_reason\":null}]}\n\n";
    out_events.push_back(oss.str());
  }
}

std::string format_muse_chat_completion_json(
    const std::string& comp_id,
    uint64_t req_seq,
    std::string_view model_alias,
    const MuseParsedOutput& parsed,
    const std::string& finish_reason,
    size_t prompt_tok_count,
    size_t gen_tok_count,
    int32_t cached_toks,
    size_t reasoning_tok_count = 0,
    bool exclude_reasoning = false,
    std::string_view audio_json_fragment = {}) {
  std::ostringstream oss;
  oss << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"model\":\""
      << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
  if (parsed.content.empty() && !parsed.tool_calls.empty()) {
    oss << "\"content\":null";
  } else {
    oss << "\"content\":\"" << json_escape(parsed.content) << "\"";
  }
  if (!parsed.reasoning.empty() && !exclude_reasoning) {
    oss << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning) << "\"";
  }
  if (!parsed.tool_calls.empty()) {
    oss << ",\"tool_calls\":[";
    for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
      if (i > 0) oss << ",";
      oss << format_muse_tool_call_json(
          req_seq, i, parsed.tool_calls[i].name, parsed.tool_calls[i].arguments, /*include_index=*/false);
    }
    oss << "]";
  }
  if (!audio_json_fragment.empty()) {
    oss << audio_json_fragment;
  }
  oss << "},\"finish_reason\":\"" << finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
      << prompt_tok_count << ",\"completion_tokens\":" << gen_tok_count
      << ",\"total_tokens\":" << (prompt_tok_count + gen_tok_count)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_toks << "}"
      << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << std::min(reasoning_tok_count, gen_tok_count) << "}}}";
  return oss.str();
}

[[nodiscard]] bool check_muse_chat_audio_gate(
    const ParsedChatRequest& req,
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient& tts_client,
    int& out_http_status,
    std::string& out_err) {
  out_http_status = 200;
  out_err.clear();
  if (!req.audio_out.want_audio) return true;
  if (!tts_client.is_configured()) {
    out_http_status = 503;
    out_err = "modalities includes \"audio\" but Biweave TTS sidecar is not configured (--biweave-tts-url)";
    return false;
  }
  if (req.stream) {
    out_http_status = 400;
    out_err = "streaming chat completions with modalities=[\"audio\"] is not supported; use stream=false or POST /v1/audio/speech";
    return false;
  }
  return true;
}

[[nodiscard]] kps::serve::HttpRouteResponse handle_muse_audio_speech_request(
    std::string_view json_body,
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient& tts_client,
    std::string_view default_voice) {
  if (!tts_client.is_configured()) {
    return {503,
            "{\"error\":{\"message\":\"Biweave TTS sidecar is not configured (--biweave-tts-url)\"}}",
            "application/json"};
  }
  kps::keel::biweave_tts::BiweaveSpeechRequest sreq{};
  std::string serr;
  if (!kps::keel::biweave_tts::parse_and_validate_speech_request(
          json_body, sreq, serr, 32768u, default_voice)) {
    return {400, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
  }
  std::vector<uint8_t> audio_bytes;
  std::string ctype;
  if (!tts_client.synthesize(sreq, audio_bytes, ctype, serr)) {
    return {502, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
  }
  std::string bin_body(reinterpret_cast<const char*>(audio_bytes.data()), audio_bytes.size());
  return {200, std::move(bin_body), std::move(ctype)};
}

[[nodiscard]] kps::serve::ChatPathResult format_muse_chat_completion_with_tts(
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient& tts_client,
    const kps::serve::dory2::Dory2ChatAudioOutputSpec& audio_out,
    const std::string& comp_id,
    uint64_t req_seq,
    std::string_view model_alias,
    const MuseParsedOutput& parsed,
    const std::string& finish_reason,
    size_t prompt_tok_count,
    size_t gen_tok_count,
    int32_t cached_toks,
    size_t reasoning_tok_count = 0,
    bool exclude_reasoning = false) {
  kps::serve::ChatPathResult res{};
  std::string audio_frag;
  if (audio_out.want_audio) {
    int tts_status = 200;
    std::string tts_err;
    if (!kps::serve::dory2::synthesize_chat_audio_json_field(
            tts_client, audio_out, parsed.content, audio_frag, tts_status, tts_err, "audio_muse")) {
      res.http_status = tts_status;
      res.is_error = true;
      res.body = "{\"error\":{\"message\":\"" + json_escape(tts_err) + "\"}}";
      return res;
    }
  }
  res.http_status = 200;
  res.body = format_muse_chat_completion_json(
      comp_id, req_seq, model_alias, parsed, finish_reason,
      prompt_tok_count, gen_tok_count, cached_toks,
      reasoning_tok_count, exclude_reasoning, audio_frag);
  return res;
}

// Producer-backed live SSE stream reading events produced by MuseScheduler.
class MuseJobSseStream final : public kps::serve::ChatPathResult::Stream {
 public:
  explicit MuseJobSseStream(
      std::shared_ptr<MuseJob> job,
      std::function<void()> wake_fn = {}, int32_t alive_s = 0)
      : job_(std::move(job)), wake_fn_(std::move(wake_fn)), alive_(alive_s) {}

  ~MuseJobSseStream() override { cancel(); }

  void cancel() override {
    if (job_) {
      job_->cancelled.store(true, std::memory_order_release);
      job_->cv.notify_all();
    }
    if (wake_fn_) wake_fn_();
  }

  bool next(std::string* sse_event) override {
    if (!sse_event || !job_) return false;
    std::unique_lock<std::mutex> lk(job_->mu);
    while (job_->sse_queue.empty() && !job_->finished && !job_->is_cancelled()) {
      job_->cv.wait_for(lk, std::chrono::milliseconds(50));
      if (alive_.count() > 0 && job_->sse_queue.empty() && !job_->finished && std::chrono::steady_clock::now() - said_ >= alive_) {
        const int32_t all = job_->page_toks.load(std::memory_order_relaxed), read = std::clamp(job_->read_toks.load(std::memory_order_relaxed), 0, all);
        *sse_event = read < all ? ": reading " + std::to_string(read) + " of " + std::to_string(all) + " tokens\n\n" : ": writing\n\n";
        said_ = std::chrono::steady_clock::now();
        return !job_->is_cancelled();
      }
    }
    if (job_->is_cancelled()) {
      lk.unlock();
      cancel();
      return false;
    }
    if (!job_->sse_queue.empty()) {
      *sse_event = std::move(job_->sse_queue.front());
      job_->sse_queue.pop_front();
      said_ = std::chrono::steady_clock::now();
      return true;
    }
    return false;
  }

 private:
  std::shared_ptr<MuseJob> job_;
  std::function<void()> wake_fn_;
  std::chrono::seconds alive_;  // the longest silence, 0: any
  std::chrono::steady_clock::time_point said_ = std::chrono::steady_clock::now();
};

[[nodiscard]] bool wait_for_muse_job(
    MuseJob& job, const std::function<void()>& wake_fn) {
  std::unique_lock<std::mutex> lk(job.mu);
  while (!job.finished && !job.is_cancelled()) {
    job.cv.wait_for(lk, std::chrono::milliseconds(50));
  }
  if (!job.finished && job.is_cancelled()) {
    job.cancelled.store(true, std::memory_order_release);
    lk.unlock();
    if (wake_fn) wake_fn();
    return false;
  }
  return !job.cancelled.load(std::memory_order_acquire);
}

// Single-GPU-thread continuous-batching scheduler with strict Idle/Active slot ownership,
// multi-slot batched decode (decode_slots_batch), safe solo DFlash-2 fast path, and
// lock-free microsecond /health, /props, and /slots snapshots.
// Rotates overflowed active slots round-robin before capping at eff_cap to prevent tail starvation.
void apply_eff_cap_fair(std::vector<int32_t>& active_sids, size_t eff_cap, size_t& rr_cursor) {
  if (eff_cap == 0u || active_sids.size() <= eff_cap) return;
  const size_t shift = rr_cursor++ % active_sids.size();
  if (shift != 0u) {
    std::rotate(active_sids.begin(),
                active_sids.begin() + static_cast<std::ptrdiff_t>(shift),
                active_sids.end());
  }
  active_sids.resize(eff_cap);
}

// Adaptive decode concurrency governor with a flat-slope contention guard:
// shrinking B only helps when B itself saturates compute/KV; under external
// shared-bus DRAM contention, per-slot tok/s stays flat (< +5% gain), so we
// halt further shrinking instead of collapsing active concurrency to 1.
struct DecodeConcurrencyGovernor {
  int32_t hard_cap{1};
  int32_t min_active{1};
  int32_t dynamic_cap{1};
  double min_slot_tps{10.0};
  bool use_graphs{true};
  bool active{false};

  int32_t cur_b{0};
  int32_t steps_at_b{0};
  int32_t probe_cooldown{0};
  double ewma_ms{0.0};
  double last_slot_tps{0.0};
  int32_t last_shrink_from_b{0};
  double last_shrink_from_tps{0.0};

  void init(
      int32_t max_slots,
      int32_t opt_max_active_decode,
      int32_t opt_min_active_decode,
      double opt_min_slot_tps,
      bool opt_use_graphs,
      int32_t pp_stages = 1) noexcept {
    const int32_t slots = std::max(1, max_slots);
    hard_cap = (opt_max_active_decode > 0) ? std::min<int32_t>(opt_max_active_decode, slots) : slots;
    min_active = std::clamp(std::max<int32_t>(1, opt_min_active_decode), 1, hard_cap);
    min_slot_tps = opt_min_slot_tps;
    use_graphs = opt_use_graphs;
    active = (min_slot_tps > 0.0 || opt_max_active_decode > 0);
    const int32_t init_floor = std::max<int32_t>(4, pp_stages);
    dynamic_cap = (opt_max_active_decode == 0 && min_slot_tps > 0.0)
                      ? std::max(min_active, std::min<int32_t>(init_floor, hard_cap))
                      : hard_cap;
    cur_b = 0;
    steps_at_b = 0;
    probe_cooldown = 0;
    ewma_ms = 0.0;
    last_slot_tps = 0.0;
    last_shrink_from_b = 0;
    last_shrink_from_tps = 0.0;
  }

  [[nodiscard]] int32_t effective_cap() const noexcept {
    return active ? std::clamp(dynamic_cap, min_active, hard_cap) : hard_cap;
  }

  // Returns true if dynamic_cap changed.
  bool record_step(
      int32_t b,
      double tokens_per_slot,
      double step_ms,
      int32_t total_demand,
      bool is_speculative = false) noexcept {
    if (b < 1 || !std::isfinite(tokens_per_slot) || tokens_per_slot <= 0.0 ||
        !std::isfinite(step_ms) || step_ms <= 0.0) {
      return false;
    }
    if (b != cur_b) {
      cur_b = b;
      steps_at_b = 0;
      ewma_ms = 0.0;
    }
    ++steps_at_b;
    if (use_graphs && steps_at_b == 1) return false;

    const double ms_per_tok = step_ms / tokens_per_slot;
    ewma_ms = (ewma_ms <= 0.0) ? ms_per_tok : (0.75 * ewma_ms + 0.25 * ms_per_tok);
    last_slot_tps = 1000.0 / std::max(1e-6, ewma_ms);
    if (probe_cooldown > 0) --probe_cooldown;
    if (min_slot_tps <= 0.0) return false;

    if (last_slot_tps >= min_slot_tps) {
      last_shrink_from_b = 0;
      last_shrink_from_tps = 0.0;
    }

    bool changed = false;
    if (!is_speculative && b >= 2 && steps_at_b >= 3 && last_slot_tps < min_slot_tps) {
      const bool flat_slope =
          (last_shrink_from_b > 0 && b < last_shrink_from_b &&
           last_slot_tps < last_shrink_from_tps * 1.05);
      if (flat_slope) {
        const int32_t hold = std::clamp(std::max(b, min_active), min_active, hard_cap);
        if (dynamic_cap < hold) {
          dynamic_cap = hold;
          changed = true;
        }
      } else {
        const int32_t scaled = static_cast<int32_t>(
            std::floor(static_cast<double>(b) * last_slot_tps / min_slot_tps));
        const int32_t next_cap =
            std::clamp(std::min(b - 1, std::max(min_active, scaled)), min_active, hard_cap);
        if (next_cap < dynamic_cap) {
          last_shrink_from_b = b;
          last_shrink_from_tps = last_slot_tps;
          dynamic_cap = next_cap;
          changed = true;
        }
      }
      steps_at_b = 0;
      probe_cooldown = 16;
    } else if (probe_cooldown == 0 && steps_at_b >= 8 &&
               b == dynamic_cap && dynamic_cap < hard_cap &&
               total_demand > dynamic_cap &&
               last_slot_tps >= min_slot_tps * 1.02) {
      last_shrink_from_b = 0;
      last_shrink_from_tps = 0.0;
      ++dynamic_cap;
      changed = true;
      steps_at_b = 0;
    }
    return changed;
  }
};

// Only break the zero-bubble PP cohort ring for queued HTTP work when the
// scheduler can actually admit another slot (or on shutdown). Otherwise a
// full active wave with waiting callers aborts on round 0 every token.
[[nodiscard]] inline bool should_break_pp_ring_for_pending(
    bool stop,
    bool has_pending,
    int32_t active_jobs,
    int32_t effective_cap,
    bool has_idle_slot,
    bool has_kv_headroom = true) noexcept {
  if (stop) return true;
  return has_pending && has_idle_slot && has_kv_headroom && (active_jobs < effective_cap);
}

using kps::serve::kWarmShortPrefillTokens;
using kps::serve::kColdPrefillDecodeStride;
using kps::serve::kArrivalPrefillTokens;
using kps::serve::is_warm_or_short_prefill;
using kps::serve::compute_pp_ring_rounds;
using kps::serve::compute_prefill_decode_stride;
using kps::serve::compute_read_chunks_per_turn;
using kps::serve::compute_prefill_max_steps;
using kps::serve::ReadShareLedger;
using kps::serve::ReadOrder;
using kps::serve::PrefillCandidate;
using kps::serve::PrefillPick;
using kps::serve::kTinyWarmDrainTokens;
using kps::serve::kTinyWarmDrainMaxSlots;
using kps::serve::kTinyWarmDrainMaxTotalTokens;
using kps::serve::pick_next_tiny_warm_slot;
using kps::serve::should_continue_tiny_warm_drain;
using kps::serve::pick_next_prefill_slot;
using kps::serve::resolve_effective_read_floor_tps;

class MuseScheduler {
 public:
  MuseScheduler(
      kps::keel::MuseGlimmerEngine& engine,
      const kps::keel::TokenizerTable& tok,
      const CliOptions& opts,
      const kps::keel::solospec::SoloSpecLiteTreeHead* litetree = nullptr,
      bool biweave_tts_ready = false,
      bool biweave_hidden_to_talker_ready = false)
      : engine_(engine),
        tok_(tok),
        opts_(opts),
        litetree_(litetree),
        biweave_tts_ready_(biweave_tts_ready),
        biweave_hidden_to_talker_ready_(biweave_hidden_to_talker_ready),
        slots_(static_cast<size_t>(std::max(1, engine.max_slots()))),
        page_days_size_(static_cast<size_t>(std::max(1, engine.max_slots())) + kStandbyDays),
        page_days_(std::make_unique<std::atomic<int32_t>[]>(page_days_size_)) {
    for (size_t i = 0; i < page_days_size_; ++i) page_days_[i].store(0, std::memory_order_relaxed);
    if (ngram_map_k_active(opts)) {
      ngram_pool_ = std::make_unique<kps::serve::NgramMapPool>();
      ngram_pool_->set_min_words(opts.ngram_min_words);
    }
    if (tok_.loaded && tok_.encode_ready) {
      const auto sp = MuseSpecialTokens::resolve(tok_, engine_.arch());
      if (sp.eom_id >= 0 && sp.start_id >= 0 && sp.message_id >= 0) {
        const auto close_u64 = kps::keel::tokenize(
            tok_, "<|eom|><|start|>assistant to=user<|message|>",
            /*add_special=*/false, /*parse_special=*/true);
        answer_room_close_toks_.reserve(close_u64.size());
        for (const uint64_t tid : close_u64) {
          answer_room_close_toks_.push_back(static_cast<int32_t>(tid));
        }
      }
    }
    if (opts_.thinking_answer_room > 0 && answer_room_close_toks_.empty()) {
      std::fprintf(stderr,
                   "[annul_muse] WARN: --thinking-answer-room=%d requested, but tokenizer lacks <|eom|>/<|start|>/<|message|>; forced closure disabled\n",
                   opts_.thinking_answer_room);
    }
    gov_.init(engine.max_slots(), opts.max_active_decode, opts.min_active_decode,
              opts.min_slot_tps, opts.use_graphs,
              engine.pp_active() ? engine.pp_stage_count() : 1);
    eff_max_active_decode_.store(effective_max_active_decode(), std::memory_order_relaxed);
    refresh_snapshots(0);
    worker_ = std::thread([this]() { worker_loop(); });
  }

  ~MuseScheduler() { stop(); }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (stop_) return;
      stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    emitter_.shutdown();
  }

  // The days other than `today` that pages here were opened on. Only a hint of which to write: pick_page asks the pages.
  std::vector<int32_t> earlier_days(int32_t today) const {
    std::vector<int32_t> out;
    for (size_t i = 0; i < page_days_size_; ++i) {
      const int32_t day = page_days_[i].load(std::memory_order_relaxed);
      if (day != 0 && day != today && std::find(out.begin(), out.end(), day) == out.end()) out.push_back(day);
    }
    return out;
  }

  // Pages in standby were opened on days too: theirs follow the slots' in page_days_.
  void refresh_standby_days() {
    const auto st = engine_.standby_stats();
    const uint64_t changes = st.moved + st.restored + st.dropped;
    if (changes == standby_changes_) return;
    standby_changes_ = changes;
    const auto days = engine_.standby_marks();
    for (size_t i = 0; i < kStandbyDays; ++i) {
      page_days_[page_days_size_ - kStandbyDays + i].store(i < days.size() ? days[i] : 0, std::memory_order_relaxed);
    }
  }

  void enqueue(std::shared_ptr<MuseJob> job) {
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (stop_) {
        fail_job_detached(*job, 503, "server shutting down");
        return;
      }
      job->async_emit = job->req.stream &&
                        job->req.stop_seqs.empty() &&
                        job->req.offered_tool_names.empty() &&
                        effective_answer_room_for(*job) <= 0;
      job->came_at = engine_.clock_now();
      pending_.push_back(std::move(job));
      snap_dirty_.store(true, std::memory_order_release);
    }
    q_cv_.notify_one();
  }

  void notify() { q_cv_.notify_one(); }

  std::string health_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return health_json_;
  }

  std::string props_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return props_json_;
  }

  std::string slots_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return slots_json_;
  }

 private:
  struct SlotEntry {
    std::shared_ptr<MuseJob> job;
    int32_t day = 0;  // the day its page names; 0 when it names none
  };

  static void fail_job_detached(MuseJob& job, int status, const std::string& msg) {
    std::lock_guard<std::mutex> lk(job.mu);
    job.failed = true;
    job.http_status = status;
    job.error_msg = msg;
    if (job.req.stream) {
      std::ostringstream oss;
      oss << "data: {\"error\":{\"message\":\"" << json_escape(msg) << "\"}}\n\ndata: [DONE]\n\n";
      job.sse_queue.push_back(oss.str());
    }
    job.finished = true;
    job.cv.notify_all();
  }

  std::string build_solospec_json(
      uint64_t proposed, uint64_t accepted, uint64_t ink_hits, uint64_t carry_hits) const {
    const bool ss_on = engine_.has_solospec();
    const int32_t rank = solospec_adapter_rank(engine_);
    const int32_t d_layers = ss_on
        ? (engine_.solospec_config().draft_layer_ids.empty()
               ? engine_.arch().n_layers
               : static_cast<int32_t>(engine_.solospec_config().draft_layer_ids.size()))
        : 0;
    const double rate = (proposed > 0) ? (static_cast<double>(accepted) / static_cast<double>(proposed)) : 0.0;
    char rate_buf[32];
    std::snprintf(rate_buf, sizeof(rate_buf), "%.4f", rate);
    const bool tf_on = engine_.has_solospec_tail_fusion();
    std::ostringstream soss;
    soss << "{\"enabled\":" << (ss_on ? "true" : "false")
         << ",\"adapter_rank\":" << rank
         << ",\"draft_layers\":" << d_layers
         << ",\"tail_fusion\":" << (tf_on ? "true" : "false")
         << ",\"tap_layers\":[";
    if (tf_on) {
      const auto& tl = engine_.solospec_config().tap_layers;
      for (size_t i = 0; i < tl.size(); ++i) {
        if (i > 0) soss << ",";
        soss << tl[i];
      }
    }
    soss << "],\"fusion_dim\":" << (tf_on ? engine_.solospec_config().fusion_dim : 0)
         << ",\"acceptance_rate\":" << rate_buf
         << ",\"inkwell_hits\":" << ink_hits
         << ",\"ngram_map_k\":" << (ngram_pool_ != nullptr ? "true" : "false")
         << ",\"ngram_hits\":" << total_ngram_hits_.load(std::memory_order_relaxed)
         << ",\"ngram_pool_bytes\":" << (ngram_pool_ != nullptr ? ngram_pool_->memory_bytes() : 0u)
         << ",\"ngram_words_kept\":" << (ngram_pool_ != nullptr ? ngram_pool_->ingested_tokens() : 0u)
         << ",\"entropy_gate\":" << (opts_.solospec_entropy_gate ? "true" : "false")
         << ",\"entropy_gate_downshifts\":" << total_entropy_gate_downshifts_.load(std::memory_order_relaxed)
         << ",\"carry_enabled\":" << (solospec_carry_active(opts_, engine_) ? "true" : "false")
         << ",\"carry_hits\":" << carry_hits
         << ",\"sparse_draft\":" << engine_.solospec_sparse_draft()
         << ",\"sparse_draft_active\":" << (engine_.has_solospec_sparse_draft() ? "true" : "false")
         << ",\"refine_passes\":" << engine_.solospec_refine_passes()
         << ",\"refine_carry_k\":" << engine_.solospec_refine_carry_k()
         << ",\"graphs_enabled\":" << (opts_.use_graphs ? "true" : "false") << "}";
    return soss.str();
  }

  std::string build_ferry_json() const {
    const auto ft = engine_.ferry_telemetry();
    std::ostringstream oss;
    oss << "{\"configured\":" << (ft.configured ? "true" : "false")
        << ",\"connected\":" << (ft.connected ? "true" : "false")
        << ",\"endpoint\":\"" << json_escape(ft.endpoint) << "\""
        << ",\"puts\":" << ft.puts << ",\"gets\":" << ft.gets
        << ",\"match_hits\":" << ft.match_hits << ",\"match_misses\":" << ft.match_misses
        << ",\"split_mounts\":" << ft.split_mounts << ",\"split_evals\":" << ft.split_evals
        << ",\"fallbacks\":" << ft.fallbacks
        << ",\"bytes_tx\":" << ft.bytes_tx << ",\"bytes_rx\":" << ft.bytes_rx
        << std::fixed << std::setprecision(2)
        << ",\"last_put_ms\":" << ft.last_put_ms
        << ",\"last_get_ms\":" << ft.last_get_ms
        << ",\"last_split_step_ms\":" << ft.last_split_step_ms << "}";
    return oss.str();
  }

  std::string build_standby_json() const {
    const auto sb = engine_.standby_stats();
    std::ostringstream oss;
    oss << "{\"idle_s\":" << sb.idle_s << ",\"copies\":" << sb.copies << ",\"bytes\":" << sb.bytes
        << ",\"budget_bytes\":" << sb.budget << ",\"host_free_bytes\":" << sb.host_free
        << ",\"host_floor_bytes\":" << sb.host_floor << ",\"moved\":" << sb.moved << ",\"restored\":" << sb.restored
        << ",\"dropped\":" << sb.dropped << std::fixed << std::setprecision(1)
        << ",\"last_move_ms\":" << sb.last_move_ms << ",\"last_restore_ms\":" << sb.last_restore_ms
        << ",\"marks\":" << sb.marks << ",\"mark_bytes\":" << sb.mark_bytes << ",\"marks_used\":" << sb.marks_used
        << ",\"pos\":[";
    const char* comma = "";
    for (const int32_t n : engine_.standby_positions()) {
      oss << comma << n;
      comma = ",";
    }
    oss << "]}";
    return oss.str();
  }

  std::string build_runtime_lora_json() const {
    const auto& infos = engine_.runtime_lora_infos();
    size_t total_sites = 0;
    for (const auto& info : infos) total_sites += info.sites;
    std::ostringstream oss;
    oss << "{\"enabled\":" << (engine_.has_runtime_lora() ? "true" : "false")
        << ",\"count\":" << infos.size()
        << ",\"total_sites\":" << total_sites
        << ",\"adapters\":[";
    for (size_t i = 0; i < infos.size(); ++i) {
      if (i > 0) oss << ",";
      const auto& info = infos[i];
      char alpha_buf[32], us_buf[32], es_buf[32];
      std::snprintf(alpha_buf, sizeof(alpha_buf), "%.6g", static_cast<double>(info.alpha));
      std::snprintf(us_buf, sizeof(us_buf), "%.6g", static_cast<double>(info.user_scale));
      std::snprintf(es_buf, sizeof(es_buf), "%.6g", static_cast<double>(info.effective_scale));
      oss << "{\"path\":\"" << json_escape(info.path)
          << "\",\"config_source\":\"" << json_escape(info.config_source)
          << "\",\"rank\":" << info.rank
          << ",\"alpha\":" << alpha_buf
          << ",\"user_scale\":" << us_buf
          << ",\"effective_scale\":" << es_buf
          << ",\"sites\":" << info.sites << "}";
    }
    oss << "]}";
    return oss.str();
  }

  std::string build_props_json(
      uint64_t proposed, uint64_t accepted, uint64_t ink_hits, uint64_t carry_hits) const {
    const auto st = engine_.memory_stats();
    const int32_t eff_decode = eff_max_active_decode_.load(std::memory_order_relaxed);
    const double last_tps = last_slot_tps_.load(std::memory_order_relaxed);
    char tps_buf[32];
    std::snprintf(tps_buf, sizeof(tps_buf), "%.2f", last_tps);
    char floor_buf[32];
    std::snprintf(floor_buf, sizeof(floor_buf), "%.2f", opts_.min_slot_tps);
    std::ostringstream oss;
    oss << "{\"model\":\"" << json_escape(opts_.alias)
        << "\",\"backend\":\"" << engine_.backend_name()
        << "\",\"total_slots\":" << st.total_slots
        << ",\"default_generation_settings\":{\"n_ctx\":" << opts_.ctx
        << ",\"max_tokens\":" << opts_.max_tokens
        << ",\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64,\"min_p\":0.0"
        << ",\"reasoning_effort\":\"" << json_escape(opts_.reasoning_effort) << "\"}"
        << ",\"card_defaults\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64,\"reasoning_effort\":\"xhigh\"}"
        << ",\"reasoning_effort_differs_from_card\":" << (effort_to_strength(opts_.reasoning_effort) != kTopStrength ? "true" : "false")
        << ",\"reasoning_effort_takes\":" << strengths_json()
        << ",\"elastic_kv\":" << (opts_.elastic_kv ? "true" : "false")
        << ",\"kv_pool_tokens\":" << st.kv_pool_tokens
        << ",\"kv_pool_used_bytes\":" << st.kv_pool_used_bytes
        << ",\"kv_dflash_resident_bytes\":" << st.kv_dflash_resident_bytes
        << ",\"kv_snapshot_resident_bytes\":" << st.kv_snapshot_resident_bytes
        << ",\"kv_standby\":" << build_standby_json()
        << ",\"kv_pool_limit_bytes\":" << st.kv_pool_limit_bytes
        << ",\"min_free_ram_mib\":" << opts_.min_free_ram_mib
        << ",\"max_active_decode\":" << opts_.max_active_decode
        << ",\"min_active_decode\":" << gov_.min_active
        << ",\"effective_max_active_decode\":" << eff_decode
        << ",\"min_slot_tps\":" << floor_buf
        << ",\"last_slot_tps\":" << tps_buf
        << ",\"dflash2_enabled\":" << (engine_.has_dflash2() ? "true" : "false")
        << ",\"vision_enabled\":" << (engine_.has_vision() ? "true" : "false")
        << ",\"vision_offload\":\"" << (engine_.vision_offload_host() ? "host" : "gpu") << "\""
        << ",\"vision_weights_bytes\":" << engine_.vision_weights_bytes()
        << ",\"vision_host_weights_bytes\":" << engine_.vision_host_weights_bytes()
        << ",\"vision_max_image_tokens\":" << engine_.vision_max_image_tokens()
        << ",\"biweave_vision_ready\":" << (engine_.has_biweave_vision() ? "true" : "false")
        << ",\"biweave_vision_backend\":\"" << engine_.biweave_vision_backend_name() << "\""
        << ",\"biweave_vis_gpu_ready\":" << (engine_.biweave_vis_gpu_ready() ? "true" : "false")
        << ",\"biweave_audio_ready\":" << (engine_.has_biweave_audio() ? "true" : "false")
        << ",\"biweave_audio_backend\":\"" << engine_.biweave_audio_backend_name() << "\""
        << ",\"biweave_audio_gpu_active\":" << (engine_.biweave_audio_gpu_active() ? "true" : "false")
        << ",\"ast_audio_tagger_ready\":" << (engine_.has_ast_tagger() ? "true" : "false")
        << ",\"ast_gpu_active\":" << (engine_.ast_gpu_active() ? "true" : "false")
        << ",\"audio_event_model\":\"" << json_escape(engine_.audio_event_model_name()) << "\""
        << ",\"biweave_tts_ready\":" << (biweave_tts_ready_ ? "true" : "false")
        << ",\"biweave_tts_backend\":\""
        << kps::keel::biweave_tts::biweave_tts_backend_name(opts_.biweave_tts_backend) << "\""
        << ",\"biweave_voice_loop_ready\":"
        << ((engine_.has_biweave_audio() && biweave_tts_ready_) ? "true" : "false")
        << ",\"biweave_hidden_to_talker_ready\":"
        << (biweave_hidden_to_talker_ready_ ? "true" : "false")
        << ",\"audio_enabled\":" << (engine_.has_audio() ? "true" : "false")
        << ",\"audio_host_weights_bytes\":" << engine_.audio_host_weights_bytes()
        << ",\"dflash_kv_quant\":\"" << (engine_.use_dflash_tq4_kv() ? "tq4" : "fp16") << "\""
        << ",\"dflash_swa_window\":" << engine_.dflash_swa_window()
        << ",\"dflash_swa_ring_cap\":" << engine_.dflash_swa_ring_cap()
        << ",\"dflash_fitq2\":" << (engine_.dflash2_has_fitq2_weights() ? "true" : "false")
        << ",\"dflash_live_tail\":" << ((engine_.has_dflash2() && opts_.dflash_live_tail) ? "true" : "false")
        << ",\"dflash_resume_sampled\":" << ((engine_.has_dflash2() && opts_.dflash_resume_sampled) ? "true" : "false")
        << ",\"dflash_tree_auto\":" << ((engine_.has_dflash2_gpu_tree() && opts_.dflash_tree_auto()) ? "true" : "false")
        << ",\"dflash_sam_hybrid\":" << ((engine_.has_dflash2_gpu_tree() && opts_.dflash_sam_hybrid) ? "true" : "false")
        << ",\"sam_hybrid_seeds\":" << total_sam_hybrid_seeds_.load(std::memory_order_relaxed)
        << ",\"tool_spine_seeds\":" << total_tool_spine_seeds_.load(std::memory_order_relaxed)
        << ",\"sam_linear_hits\":" << total_sam_linear_hits_.load(std::memory_order_relaxed)
        << ",\"draft_with_tools\":" << ((engine_.has_dflash2() && opts_.draft_with_tools) ? "true" : "false")
        << ",\"frame\":\"" << kps::serve::muse_frame_name(opts_.frame) << "\""
        << ",\"dflash2_draft\":" << (engine_.has_dflash2() ? opts_.dflash_draft : 0)
        << ",\"mlp_sparse_keep\":" << engine_.mlp_sparse_keep()
        << ",\"mlp_sparse_active\":" << (engine_.has_mlp_sparse() ? "true" : "false")
        << ",\"draft_proposed\":" << proposed
        << ",\"draft_accepted\":" << accepted
        << ",\"solospec\":" << build_solospec_json(proposed, accepted, ink_hits, carry_hits)
        << ",\"lora\":" << build_runtime_lora_json()
        << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
        << ",\"slot_idle_default_s\":" << kps::keel::page_time_s(opts_.slot_idle_default_s, opts_.slot_idle_ttl_s)
        << ",\"honoured_params\":[\"temperature\",\"top_p\",\"min_p\",\"top_k\",\"seed\","
           "\"max_tokens\",\"max_completion_tokens\",\"stream\",\"stream_options\",\"stop\","
           "\"reasoning_effort\",\"chat_template_kwargs\",\"tools\",\"tool_choice\",\"parallel_tool_calls\"]}";
    return oss.str();
  }

  void refresh_snapshots(size_t queue_depth) {
    const auto st = engine_.memory_stats();
    const auto snaps = engine_.slot_snapshots();
    int32_t processing = 0;
    for (const auto& sl : slots_) {
      if (sl.job != nullptr) ++processing;
    }
    const uint64_t proposed = total_draft_proposed_.load(std::memory_order_relaxed);
    const uint64_t accepted = total_draft_accepted_.load(std::memory_order_relaxed);
    const uint64_t ink_hits = total_inkwell_hits_.load(std::memory_order_relaxed);
    const uint64_t carry_hits = total_solospec_carry_hits_.load(std::memory_order_relaxed);
    const int32_t eff_decode = eff_max_active_decode_.load(std::memory_order_relaxed);
    const double last_tps = last_slot_tps_.load(std::memory_order_relaxed);
    char tps_buf[32];
    std::snprintf(tps_buf, sizeof(tps_buf), "%.2f", last_tps);
    char floor_buf[32];
    std::snprintf(floor_buf, sizeof(floor_buf), "%.2f", opts_.min_slot_tps);

    const auto lst = engine_.loop_stats();
    char loop_eps_buf[32];
    std::snprintf(loop_eps_buf, sizeof(loop_eps_buf), "%.6g", static_cast<double>(lst.exit_eps));
    char loop_avg_buf[32];
    std::snprintf(loop_avg_buf, sizeof(loop_avg_buf), "%.4f", lst.avg_passes);
    std::ostringstream lcnt;
    lcnt << "[";
    for (size_t i = 0; i < lst.exit_counts.size(); ++i) {
      if (i > 0) lcnt << ",";
      lcnt << lst.exit_counts[i];
    }
    lcnt << "]";

    std::ostringstream hoss;
    hoss << "{\"status\":\"ok\",\"model\":\"" << json_escape(opts_.alias)
         << "\",\"backend\":\"" << engine_.backend_name()
         << "\",\"kv_quant\":\"" << (engine_.use_tq4_kv() ? "tq4" : "fp16")
         << "\",\"kv_blendq\":\"" << json_escape(engine_.kv_blendq_summary())
         << "\",\"loop_exit_eps\":" << loop_eps_buf
         << ",\"loop_min_passes\":" << lst.min_passes
         << ",\"loop_prefill_compact\":" << (opts_.loop_prefill_compact ? "true" : "false")
         << ",\"loop_exit_counts\":" << lcnt.str()
         << ",\"loop_avg_passes\":" << loop_avg_buf
         << ",\"dflash2_enabled\":" << (engine_.has_dflash2() ? "true" : "false")
         << ",\"vision_enabled\":" << (engine_.has_vision() ? "true" : "false")
         << ",\"vision_offload\":\"" << (engine_.vision_offload_host() ? "host" : "gpu") << "\""
         << ",\"vision_weights_bytes\":" << engine_.vision_weights_bytes()
         << ",\"vision_host_weights_bytes\":" << engine_.vision_host_weights_bytes()
         << ",\"vision_max_image_tokens\":" << engine_.vision_max_image_tokens()
         << ",\"biweave_vision_ready\":" << (engine_.has_biweave_vision() ? "true" : "false")
         << ",\"biweave_vision_backend\":\"" << engine_.biweave_vision_backend_name() << "\""
         << ",\"biweave_vis_gpu_ready\":" << (engine_.biweave_vis_gpu_ready() ? "true" : "false")
         << ",\"biweave_audio_ready\":" << (engine_.has_biweave_audio() ? "true" : "false")
         << ",\"biweave_audio_backend\":\"" << engine_.biweave_audio_backend_name() << "\""
         << ",\"biweave_audio_gpu_active\":" << (engine_.biweave_audio_gpu_active() ? "true" : "false")
         << ",\"ast_audio_tagger_ready\":" << (engine_.has_ast_tagger() ? "true" : "false")
         << ",\"ast_gpu_active\":" << (engine_.ast_gpu_active() ? "true" : "false")
         << ",\"audio_event_model\":\"" << json_escape(engine_.audio_event_model_name()) << "\""
         << ",\"biweave_tts_ready\":" << (biweave_tts_ready_ ? "true" : "false")
         << ",\"biweave_tts_backend\":\""
         << kps::keel::biweave_tts::biweave_tts_backend_name(opts_.biweave_tts_backend) << "\""
         << ",\"biweave_voice_loop_ready\":"
         << ((engine_.has_biweave_audio() && biweave_tts_ready_) ? "true" : "false")
         << ",\"biweave_hidden_to_talker_ready\":"
         << (biweave_hidden_to_talker_ready_ ? "true" : "false")
         << ",\"audio_enabled\":" << (engine_.has_audio() ? "true" : "false")
         << ",\"audio_host_weights_bytes\":" << engine_.audio_host_weights_bytes()
         << ",\"dflash_kv_quant\":\"" << (engine_.use_dflash_tq4_kv() ? "tq4" : "fp16") << "\""
         << ",\"dflash_swa_window\":" << engine_.dflash_swa_window()
         << ",\"dflash_swa_ring_cap\":" << engine_.dflash_swa_ring_cap()
         << ",\"dflash_fitq2\":" << (engine_.dflash2_has_fitq2_weights() ? "true" : "false")
         << ",\"dflash_live_tail\":" << ((engine_.has_dflash2() && opts_.dflash_live_tail) ? "true" : "false")
         << ",\"dflash_resume_sampled\":" << ((engine_.has_dflash2() && opts_.dflash_resume_sampled) ? "true" : "false")
         << ",\"dflash_tree_auto\":" << ((engine_.has_dflash2_gpu_tree() && opts_.dflash_tree_auto()) ? "true" : "false")
         << ",\"dflash_sam_hybrid\":" << ((engine_.has_dflash2_gpu_tree() && opts_.dflash_sam_hybrid) ? "true" : "false")
         << ",\"sam_hybrid_seeds\":" << total_sam_hybrid_seeds_.load(std::memory_order_relaxed)
         << ",\"tool_spine_seeds\":" << total_tool_spine_seeds_.load(std::memory_order_relaxed)
         << ",\"sam_linear_hits\":" << total_sam_linear_hits_.load(std::memory_order_relaxed)
         << ",\"draft_with_tools\":" << ((engine_.has_dflash2() && opts_.draft_with_tools) ? "true" : "false")
         << ",\"frame\":\"" << kps::serve::muse_frame_name(opts_.frame) << "\""
         << ",\"reasoning_effort_takes\":" << strengths_json()
         << ",\"draft_proposed\":" << proposed
         << ",\"draft_accepted\":" << accepted
         << ",\"solospec\":" << build_solospec_json(proposed, accepted, ink_hits, carry_hits)
         << ",\"lora\":" << build_runtime_lora_json()
         << ",\"elastic_kv\":" << (opts_.elastic_kv ? "true" : "false")
         << ",\"slots_total\":" << st.total_slots
         << ",\"slots_active\":" << st.active_slots
         << ",\"slots_processing\":" << processing
         << ",\"mixed_tree_enabled\":" << (opts_.mixed_tree ? "true" : "false")
         << ",\"mixed_tree_steps\":" << mixed_tree_steps_.load(std::memory_order_relaxed)
         << ",\"spec_min_verify_nodes\":"
         << kps::keel::muse_pp::evaluate_dflash2_spec_crossover(
                2, 0, engine_.pp_active(),
                {opts_.spec_min_verify_nodes, opts_.pp_spec_max_conc},
                engine_.pp_stage_count()).effective_min_verify_nodes
         << ",\"pp_spec_max_conc\":"
         << kps::keel::muse_pp::evaluate_dflash2_spec_crossover(
                2, 0, engine_.pp_active(),
                {opts_.spec_min_verify_nodes, opts_.pp_spec_max_conc},
                engine_.pp_stage_count()).effective_pp_max_conc
         << ",\"spec_ar_crossover_steps\":" << spec_ar_crossover_steps_.load(std::memory_order_relaxed)
         << ",\"queue_depth\":" << queue_depth
         << ",\"max_active_decode\":" << opts_.max_active_decode
         << ",\"min_active_decode\":" << gov_.min_active
         << ",\"effective_max_active_decode\":" << eff_decode
         << ",\"min_slot_tps\":" << floor_buf
         << ",\"last_slot_tps\":" << tps_buf
         << ",\"max_ctx\":" << opts_.ctx
         << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
         << ",\"slot_idle_default_s\":" << kps::keel::page_time_s(opts_.slot_idle_default_s, opts_.slot_idle_ttl_s)
         << ",\"min_free_ram_mib\":" << opts_.min_free_ram_mib
         << ",\"kv_pool_tokens\":" << st.kv_pool_tokens
         << ",\"kv_pool_used_bytes\":" << st.kv_pool_used_bytes
         << ",\"kv_dflash_resident_bytes\":" << st.kv_dflash_resident_bytes
         << ",\"kv_snapshot_resident_bytes\":" << st.kv_snapshot_resident_bytes
         << ",\"kv_standby\":" << build_standby_json()
         << ",\"ferry\":" << build_ferry_json()
         << ",\"kv_pool_limit_bytes\":" << st.kv_pool_limit_bytes
         << ",\"kv_reserved_bytes\":" << st.kv_reserved_bytes
         << ",\"kv_full_resident_bytes\":" << st.kv_full_resident_bytes
         << ",\"cuda_fp32_mma_tflops\":" << engine_.cuda_fp32_mma_tflops()
         << ",\"cuda_fp32_mma_unlocked\":" << (engine_.cuda_fp32_mma_unlocked() ? "true" : "false")
         << ",\"prefill_layer_groups\":" << (engine_.pp_active() ? 1 : opts_.prefill_layer_groups)
         << ",\"prefill_streams_bytes\":" << engine_.total_prefill_streams_bytes()
         << ",\"kv_swa_resident_bytes\":" << st.kv_swa_resident_bytes << "}";

    std::ostringstream soss;
    soss << "[";
    for (size_t i = 0; i < snaps.size(); ++i) {
      if (i > 0) soss << ",";
      const auto& s = snaps[i];
      soss << "{\"id\":" << s.id
           << ",\"pos\":" << s.pos
           << ",\"n_ctx\":" << opts_.ctx
           << ",\"kv_resident_bytes\":" << s.kv_resident_bytes
           << ",\"ferry_split_tokens\":" << engine_.slot_ferry_split_tokens(s.id)
           << ",\"idle_s\":" << s.idle_s
           << ",\"is_processing\":" << (s.in_use ? "true" : "false")
           << ",\"touched\":" << (s.touched ? "true" : "false") << "}";
    }
    soss << "]";

    std::string pjson = build_props_json(proposed, accepted, ink_hits, carry_hits);
    std::lock_guard<std::mutex> lk(snap_mu_);
    health_json_ = hoss.str();
    props_json_ = std::move(pjson);
    slots_json_ = soss.str();
  }

  void maybe_refresh_snapshots(size_t queue_depth, bool force = false) {
    const auto now = std::chrono::steady_clock::now();
    const bool elapsed =
        (last_snap_at_.time_since_epoch().count() == 0) ||
        ((now - last_snap_at_) >= std::chrono::milliseconds(200));
    const bool dirty = snap_dirty_.exchange(false, std::memory_order_acq_rel);
    if (!force && !dirty && queue_depth == last_snap_queue_ && !elapsed) {
      return;
    }
    last_snap_queue_ = queue_depth;
    last_snap_at_ = now;
    refresh_snapshots(queue_depth);
  }

  // Strictly selects an IDLE slot (never an active/in-use slot). Returns -1 if all slots are busy.
  // Protect long multi-turn trajectories (>2048 tokens) from eviction by short one-shot prompts.
  int32_t pick_idle_slot(const kps::keel::MuseGlimmerEngine::Call& call, int32_t first_message_end, bool has_vision = false) const {
    const auto snaps = engine_.slot_snapshots();
    kps::serve::SlotChoice choice(first_message_end, /*short_page=*/2048);
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job != nullptr) continue;
      if (engine_.slot_in_use(s)) continue;
      // By all the page holds of the request: how far it steps back for its assistant is decided when it is read.
      const int32_t shared = has_vision ? 0 : engine_.reusable_prefix_len(s, call, /*may_draft=*/false);
      const auto& page = snaps[static_cast<size_t>(s)];
      choice.offer({s, static_cast<int32_t>(engine_.slot_tokens(s).size()), shared, kps::serve::in_order(page.idle_since),
                    /*less_time=*/page.idle_since != page.last_used});
    }
    return choice.slot();
  }

  // The day is set when a page opens and stays for that page: a conversation that goes on after midnight finds its own
  // warm page by the day it was opened on. Any other page opens today. A page gone meanwhile costs one cold read.
  int32_t pick_page(MuseJob& job) const {
    const bool has_vision = job.req.has_multimodal();
    if (job.days.empty()) return pick_idle_slot(job.as_call(), job.first_message_end, has_vision);
    int32_t sid = pick_idle_slot(job.as_call(job.days.front().toks), job.days.front().opening_end, has_vision);
    const MuseDayPage* page = &job.days.front();
    int32_t held = (sid < 0 || has_vision) ? 0 : engine_.reusable_prefix_len(sid, job.as_call(page->toks), /*may_draft=*/false);
    for (size_t d = 1; d < job.days.size() && sid >= 0 && !has_vision; ++d) {
      const auto& earlier = job.days[d];
      for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        const auto& slot = slots_[static_cast<size_t>(s)];
        if (slot.day != earlier.day || slot.job != nullptr || engine_.slot_in_use(s)) continue;
        const auto call = job.as_call(earlier.toks);
        const int32_t r = engine_.readable_prefix_len(s, call, /*may_draft=*/false);
        if (r < earlier.opening_end || r <= held) continue;  // another conversation that opened with the same words
        held = r;
        sid = engine_.may_take(call, s) ? s : pick_idle_slot(call, earlier.opening_end, has_vision);
        page = &earlier;
      }
      // Its page may be in standby, with no slot to say which day it was opened on. Its words say it.
      const int32_t r = engine_.standby_prefix_len(job.as_call(earlier.toks));
      if (r >= earlier.opening_end && r > std::max(held, engine_.standby_prefix_len(job.as_call(page->toks)))) {
        held = r;
        sid = pick_idle_slot(job.as_call(earlier.toks), earlier.opening_end, has_vision);
        page = &earlier;
      }
    }
    job.turn_to(*page);
    return sid;
  }

  void push_sse_delta(MuseJob& job, const MuseStreamChannelParser::Delta& d,
                      std::vector<std::string>& out_events) {
    format_muse_sse_delta_events(
        job.comp_id, job.req_seq, opts_.alias, d,
        job.tool_idx, job.role_sent, job.had_tool_call, out_events,
        job.req.exclude_reasoning);
  }

  void release_slot(int32_t sid) {
    slots_[static_cast<size_t>(sid)].job.reset();
    engine_.release_slot_prefill_streams(sid);
    engine_.set_slot_in_use(sid, false);
    kv_admission_blocked_ = false;
  }

  void finish_slot_job(int32_t sid, const std::string& finish_reason) {
    auto job = slots_[static_cast<size_t>(sid)].job;
    release_slot(sid);
    snap_dirty_.store(true, std::memory_order_release);
    if (!job) return;
    if (ngram_pool_ && job->req.cache_prompt && job->history.size() > job->ptoks.size()) {
      const auto resp_toks = std::span<const int32_t>(job->history).subspan(job->ptoks.size());
      if (resp_toks.size() >= static_cast<size_t>(
              kps::serve::NgramMapPool::kMinMatch + kps::serve::NgramMapPool::kMinSuffix)) {
        ngram_pool_->ingest(resp_toks, job->ngram_state.owner);
      }
    }
    if (job->async_emit) {
      const int32_t final_n = job->n_gen;
      emitter_.enqueue_finish(std::move(job), finish_reason, final_n);
      return;
    }
    std::vector<std::string> events;
    if (job->req.stream) {
      build_finish_sse_events(*job, job->parser.finish(finish_reason == "length"), finish_reason, job->n_gen, events);
    }
    {
      std::lock_guard<std::mutex> lk(job->mu);
      for (auto& ev : events) job->sse_queue.push_back(std::move(ev));
      job->finish_reason = finish_reason;
      job->finished = true;
    }
    job->cv.notify_all();
  }

  void build_finish_sse_events(
      MuseJob& job,
      const MuseStreamChannelParser::Delta& tail_delta,
      const std::string& finish_reason,
      int32_t final_n_gen,
      std::vector<std::string>& events) {
    push_sse_delta(job, tail_delta, events);
    const std::string fr = finish_of(job.had_tool_call, finish_reason);
    std::ostringstream oss;
    oss << "data: {\"id\":\"" << job.comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
        << json_escape(opts_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
        << fr << "\"}]";
    if (job.req.include_usage) {
      oss << ",\"usage\":{\"prompt_tokens\":" << job.ptoks.size()
          << ",\"completion_tokens\":" << final_n_gen
          << ",\"total_tokens\":" << (job.ptoks.size() + static_cast<size_t>(final_n_gen))
          << ",\"prompt_tokens_details\":{\"cached_tokens\":" << job.cached_toks << "}"
          << ",\"completion_tokens_details\":{\"reasoning_tokens\":"
          << std::clamp<int32_t>(job.parser.reasoning_tokens(), 0, std::max<int32_t>(0, final_n_gen)) << "}}";
    }
    oss << "}\n\ndata: [DONE]\n\n";
    events.push_back(oss.str());
  }

  // A step that fails may have written rows it did not report, so the lane is emptied. Not where memory ran out (507):
  // its page is sound, and its caller may come back with less. Stages of several cards may differ by then, so there the
  // lane is emptied all the same. `untouched`: the page was not worked on at all.
  void fail_slot_job(int32_t sid, int status, const std::string& msg, bool untouched = false) {
    if (status >= 500) {
      std::fprintf(stderr, "[annul_muse] HTTP %d slot=%d: %s\n", status, sid, msg.c_str());
      std::fflush(stderr);
    }
    auto job = slots_[static_cast<size_t>(sid)].job;
    release_slot(sid);
    snap_dirty_.store(true, std::memory_order_release);
    if (job) fail_job_detached(*job, status, msg);
    if (engine_.ze_device_faulted()) {
      std::fprintf(stderr, "[annul_muse] fatal Catalyst-ZE device fault; exiting immediately for clean restart\n");
      std::fflush(nullptr);
      ::_exit(1);
    }
    if (untouched) return;
    if (status == 507 && !engine_.pp_active()) engine_.rows_may_be_written(sid);
    else engine_.reset_slot(sid);
  }

  // The rows on the page and its words no longer agree, whether its call has already had its answer or not.
  void page_is_out_of_step(int32_t sid, bool finished, const std::string& why) {
    if (finished) engine_.reset_slot(sid);
    else fail_slot_job(sid, 503, why);
  }
  static constexpr const char* kDraftOutOfStep = "a draft left the page out of step with its words";

  // Emits one newly generated token for `sid`. Returns true if the job finished and released its slot.
  bool accept_generated_token(int32_t sid, int32_t tid) {
    auto& job = *slots_[static_cast<size_t>(sid)].job;
    if (tid == engine_.arch().eos_token_id || tid == engine_.arch().eot_token_id) {
      finish_slot_job(sid, "stop");
      return true;
    }
    ++job.n_gen;
    job.history.push_back(tid);
    if (opts_.dflash_sam_hybrid) {
      job.local_sam.sync_history(job.history);
    }
    if (job.async_emit) {
      // Offload detokenization, channel parsing, and SSE JSON formatting off the GPU scheduler thread.
      emitter_.enqueue_token(slots_[static_cast<size_t>(sid)].job, tid);
      if (job.n_gen >= job.req.max_tokens) {
        finish_slot_job(sid, "length");
        return true;
      }
      job.cur_tok = tid;
      return false;
    }
    if (!job.req.stream) {
      job.gen_ids.push_back(static_cast<uint64_t>(tid));
    }
    const bool need_parse = job.req.stream || !job.req.stop_seqs.empty() ||
                            !job.req.offered_tool_names.empty() ||
                            effective_answer_room_for(job) > 0 ||
                            opts_.dflash_sam_hybrid || opts_.dflash_tree_auto();
    if (need_parse) {
      const std::string piece = muse_answer_piece(tok_, static_cast<uint64_t>(tid));
      auto delta = job.parser.feed(piece);
      const uint8_t phase = job.parser.in_self_body() ? 1u : (job.parser.in_structured_body() ? 2u : 0u);
      job.channel_phase.store(phase, std::memory_order_relaxed);
      if (!delta.tool_calls.empty()) {
        std::vector<MuseParsedOutput::ToolCall> unique_calls;
        unique_calls.reserve(delta.tool_calls.size());
        bool dup_hit = false;
        for (auto& tc : delta.tool_calls) {
          const auto key = std::make_pair(tc.name, tc.arguments);
          if (std::find(job.seen_tool_calls.begin(), job.seen_tool_calls.end(), key) != job.seen_tool_calls.end()) {
            dup_hit = true;
            break;
          }
          job.seen_tool_calls.push_back(key);
          unique_calls.push_back(std::move(tc));
        }
        delta.tool_calls = std::move(unique_calls);
        if (dup_hit) {
          if (!job.req.stream && job.last_clean_gen_len > 0 && job.last_clean_gen_len <= job.gen_ids.size()) {
            job.gen_ids.resize(job.last_clean_gen_len);
          }
          if (job.req.stream && !delta.tool_calls.empty()) {
            std::vector<std::string> events;
            push_sse_delta(job, delta, events);
            if (!events.empty()) {
              std::lock_guard<std::mutex> lk(job.mu);
              for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
              job.cv.notify_one();
            }
          }
          finish_slot_job(sid, "stop");
          return true;
        }
        if (!job.req.stream) {
          job.last_clean_gen_len = job.gen_ids.size();
        }
      }
      if (!job.req.stop_seqs.empty() && !delta.content.empty()) {
        job.content_acc += delta.content;
        if (check_stop_hit(job.content_acc, job.req.stop_seqs)) {
          job.hit_stop_str = true;
        }
      }
      if (job.req.stream) {
        std::vector<std::string> events;
        push_sse_delta(job, delta, events);
        if (!events.empty()) {
          std::lock_guard<std::mutex> lk(job.mu);
          for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
          job.cv.notify_one();
        }
      }
    }
    if (job.hit_stop_str) {
      finish_slot_job(sid, "stop");
      return true;
    }
    if (job.n_gen >= job.req.max_tokens) {
      finish_slot_job(sid, "length");
      return true;
    }
    job.cur_tok = tid;
    return false;
  }

  struct DeferredDraftRewind {
    int32_t sid = -1;
    int32_t n = 0;
    bool finished = false;
  };

  // Hands a request the words its draft wrote, up to its end or to the first its tool rule refuses, and takes the rest
  // of the `rows` it wrote back off the page. A page then holds every word given but the last. Returns how many it took.
  // When `deferred_rewinds` is non-null (e.g. inside an active PP cohort ring callback while peer stages still hold
  // in-flight RPCs / pending KvTreeCompact64), non-zero rewinds are recorded for replay after the ring joins.
  int32_t accept_drafted(
      int32_t sid,
      std::span<const int32_t> toks,
      int32_t rows,
      std::vector<DeferredDraftRewind>* deferred_rewinds = nullptr) {
    const auto job = slots_[static_cast<size_t>(sid)].job;
    int32_t taken = 0;
    bool finished = false;
    for (const int32_t t : toks) {
      if (!job->constraint.take_drafted(t, tok_)) break;
      ++taken;
      finished = accept_generated_token(sid, t);
      if (finished) break;
    }
    const int32_t rewind_n = rows - taken;
    if (rewind_n != 0) {
      if (deferred_rewinds != nullptr) {
        deferred_rewinds->push_back(DeferredDraftRewind{sid, rewind_n, finished});
      } else if (!engine_.rewind_slot(sid, rewind_n)) {
        page_is_out_of_step(sid, finished, kDraftOutOfStep);
      }
    }
    return taken;
  }

  static void cancel_pending_job(MuseJob& job) {
    job.cancelled.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(job.mu);
      job.failed = true;
      job.http_status = 499;
      job.error_msg = "request cancelled";
      job.sse_queue.clear();
      job.finished = true;
    }
    job.cv.notify_all();
  }

  // Asked only between engine steps, when the slot's tokens and its KV agree: the page stays, as after a finish.
  bool cancel_slot_job_if_requested(int32_t sid) {
    auto& job = slots_[static_cast<size_t>(sid)].job;
    if (!job || !job->is_cancelled()) return false;
    auto dead = job;
    release_slot(sid);
    snap_dirty_.store(true, std::memory_order_release);
    cancel_pending_job(*dead);
    return true;
  }

  void reap_cancelled_slots() {
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      (void)cancel_slot_job_if_requested(s);
    }
  }

  bool job_needs_exact_lm_head(const MuseJob& j) const noexcept {
    return engine_.lm_head_shortlist_active() && (j.constraint.active() || sampling_needs_exact_head(j));
  }

  // Off by default: a request that offers tools is then written one word at a time, from the first to the last.
  bool tools_may_draft(const MuseJob& j) const noexcept { return opts_.draft_with_tools || !j.constraint.active(); }

  // A word behind a mask needs every score. One the tree samples needs them only when its sampling reaches that far.
  bool sampling_needs_exact_head(const MuseJob& j) const noexcept {
    if (!engine_.lm_head_shortlist_active() || !j.need_sample) return false;
    const int32_t tk = j.req.sampling.top_k;
    return (tk <= 0 || tk > (engine_.lm_head_shortlist_k() / 4));
  }

  // Requests that cannot draft (tools offered with tool drafting off, stop sequences when logits are needed,
  // or sampling requiring the exact head) keep every token of their page instead of stepping back.
  bool may_draft(const MuseJob& j) const noexcept {
    return !j.need_logits || (tools_may_draft(j) && tree_job_eligible(j, sampling_needs_exact_head(j)));
  }

  kps::keel::muse_tree::MuseTreeVerifySampling make_tree_verify_sampling(
      const MuseJob& job, int32_t max_accept, bool coupled_gumbel) const noexcept {
    kps::keel::muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = engine_.arch().eos_token_id;
    sv.eot_token_id = engine_.arch().eot_token_id;
    sv.max_accept = max_accept;
    sv.temperature = static_cast<float>(job.req.sampling.temperature);
    sv.top_p = static_cast<float>(job.req.sampling.top_p);
    sv.min_p = static_cast<float>(job.req.sampling.min_p);
    sv.top_k = job.req.sampling.top_k;
    sv.greedy = (job.req.sampling.temperature <= 1e-6);
    sv.coupled_gumbel = coupled_gumbel;
    sv.gumbel_seed = job.sampling_seed;
    return sv;
  }

  int32_t effective_verify_bucket() const noexcept {
    return kps::keel::muse_tree::clamp_verify_bucket_to_batch(opts_.verify_bucket, opts_.max_batch);
  }

  // Populates GPU seed_spine_len/seed_spine_toks for a DFlash-2 tree request:
  //   Priority A: Deterministic tool-choice forced header / <atem:invoke name=...> prefix.
  //   Priority B: Strictly per-slot SuffixAutomaton continuation (2..10 tokens, 0 cross-tenant state).
  void populate_dflash2_seed_spine(
      MuseJob& job,
      int32_t max_nodes,
      int32_t max_accept,
      kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq& dr) {
    dr.seed_spine_len = 0;
    if (!opts_.dflash_sam_hybrid) return;
    const int32_t max_seed_cap = std::min<int32_t>(
        kps::keel::muse_tree::muse_tree_max_seed_spine_len(
            max_nodes, kps::keel::muse_tree::kMuseMaxDFlashDraftSteps),
        std::max<int32_t>(0, max_accept - 1));
    if (max_seed_cap <= 0) return;

    // Priority A: MuseToolConstraint forced prefix in InHeader / InAtemName.
    if (job.constraint.active()) {
      const int32_t n_tool = job.constraint.propose_forced_prefix(max_seed_cap, dr.seed_spine_toks);
      if (n_tool > 0) {
        dr.seed_spine_len = n_tool;
        total_tool_spine_seeds_.fetch_add(1u, std::memory_order_relaxed);
        return;
      }
    }

    // Priority B: Per-slot SAM continuation (min_match: 10 in to=self, 6 warm/structured, 8 cold).
    const uint8_t phase = job.channel_phase.load(std::memory_order_relaxed);
    const bool in_self = (phase == 1u);
    const bool warm = (phase == 2u) || (job.sam_hit_streak > 0);
    const int32_t min_match = in_self ? 10 : (warm ? 6 : 8);
    if (job.history.size() < static_cast<size_t>(min_match + 1)) return;
    job.local_sam.sync_history(job.history);
    int32_t match_len = 0;
    sam_draft_scratch_.clear();
    const int32_t eos_id = engine_.arch().eos_token_id;
    const int32_t eot_id = engine_.arch().eot_token_id;
    const int32_t n_sam = job.local_sam.propose_self_suffix(
        min_match, max_seed_cap, engine_.arch().vocab_size, sam_draft_scratch_, &match_len,
        [eos_id, eot_id](int32_t t) { return t == eos_id || t == eot_id; });
    if (n_sam >= 2) {
      const int32_t L = std::min(n_sam, max_seed_cap);
      for (int32_t i = 0; i < L; ++i) dr.seed_spine_toks[i] = sam_draft_scratch_[static_cast<size_t>(i)];
      dr.seed_spine_len = L;
      total_sam_hybrid_seeds_.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  static void observe_dflash2_tree_step(
      MuseJob& job,
      int32_t seeded_len,
      int32_t n_accepted,
      int32_t keep_count) noexcept {
    job.df_hyst.observe_step(keep_count);
    if (seeded_len > 0) {
      job.sam_hit_streak = (n_accepted >= 2) ? (job.sam_hit_streak + 1) : 0;
    }
  }

  // Maximum batch concurrency at which DFlash-2 batched tree decode can run.
  int32_t dflash2_batch_cap() const noexcept {
    if (!engine_.has_dflash2()) return 1;
    if (!engine_.has_dflash2_gpu_tree() || opts_.dflash_tree_max_nodes() <= 0 || !opts_.coupled_gumbel) return 1;
    const int32_t tgt_bucket = effective_verify_bucket();
    if (engine_.pp_active()) {
      const int32_t per_cohort = std::clamp<int32_t>(tgt_bucket / 2, 1, kps::keel::muse_pp::kMaxPpTreeStreams);
      return std::min<int32_t>(
          static_cast<int32_t>(MuseTreeWave::kMaxWaveSlots),
          engine_.pp_stage_count() * per_cohort);
    }
    return std::clamp<int32_t>(tgt_bucket / 2, 1, kps::keel::muse_tree::kMuseMaxTreeStreams);
  }

  // Avoid wasted df_w=2048 SWA step-back during prefix reuse when active concurrency already
  // exceeds the DFlash-2 batched drafting cap (the request will decode on plain batched path).
  bool may_draft_at_admission(const MuseJob& j, int32_t projected_active) const noexcept {
    if (!may_draft(j)) return false;
    if (engine_.has_dflash2() && projected_active > dflash2_batch_cap()) return false;
    return true;
  }

  int32_t pp_ring_max_rounds() const noexcept { return std::max<int32_t>(64, 32 * engine_.pp_stage_count()); }

  bool has_idle_slot() const {
    for (const auto& sl : slots_) {
      if (sl.job == nullptr) return true;
    }
    return false;
  }

  int32_t active_job_count() const noexcept {
    int32_t cnt = 0;
    for (const auto& sl : slots_) {
      if (sl.job != nullptr) ++cnt;
    }
    return cnt;
  }

  int32_t prefilling_job_count() const noexcept {
    int32_t cnt = 0;
    for (const auto& sl : slots_) {
      if (sl.job != nullptr && sl.job->prefilling) ++cnt;
    }
    return cnt;
  }

  int32_t decoding_job_count() const noexcept {
    int32_t cnt = 0;
    for (const auto& sl : slots_) {
      if (sl.job != nullptr && !sl.job->prefilling) ++cnt;
    }
    return cnt;
  }

  // Estimates remaining prefill tokens for SJF warm/short prioritization without mutating slot state.
  int32_t estimate_pending_remaining(const MuseJob& job) const noexcept {
    const int32_t plen = static_cast<int32_t>(job.ptoks.size());
    if (job.req.has_multimodal()) return plen;
    int32_t best_shared = 0;
    if (job.days.empty()) {
      best_shared = engine_.standby_prefix_len(job.as_call());
    } else {
      for (const auto& dp : job.days) best_shared = std::max(best_shared, engine_.standby_prefix_len(job.as_call(dp.toks)));
    }
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job != nullptr || engine_.slot_in_use(s)) continue;
      if (job.days.empty()) {
        best_shared = std::max(best_shared, engine_.readable_prefix_len(s, job.as_call(), /*may_draft=*/false));
      } else {
        for (const auto& dp : job.days) {
          if (dp.day != job.days.front().day && slots_[static_cast<size_t>(s)].day != dp.day) continue;
          best_shared = std::max(best_shared, engine_.readable_prefix_len(s, job.as_call(dp.toks), /*may_draft=*/false));
        }
      }
    }
    return std::max<int32_t>(1, plen - best_shared);
  }

  int32_t effective_max_active_decode() const noexcept {
    return gov_.effective_cap();
  }

  void reclaim_idle_slots() {
    if (engine_.drop_pages_not_kept()) snap_dirty_.store(true, std::memory_order_release);
    const int32_t host_ram_reclaim_mib =
        kps::keel::MuseGlimmerEngine::effective_host_ram_reclaim_mib(
            opts_.min_free_ram_mib, engine_.kv_backed_by_host_ram());
    struct SnapshotPtr {
      using element_type = kps::keel::MuseGlimmerEngine::SlotSnapshot;
      element_type* p{nullptr};
      element_type& operator*() const noexcept { return *p; }
    };
    auto snaps = engine_.slot_snapshots();
    std::vector<SnapshotPtr> ptrs;
    ptrs.reserve(snaps.size());
    for (auto& s : snaps) ptrs.push_back(SnapshotPtr{&s});
    using Snap = kps::keel::MuseGlimmerEngine::SlotSnapshot;
    (void)kps::serve::run_idle_reclaim(
        ptrs,
        engine_.idle_limit_s(),
        host_ram_reclaim_mib,
        engine_.clock_now(),
        [](const Snap& s) { return !s.in_use && (s.touched || s.kv_resident_bytes > 0); },
        [](const Snap& s) { return s.asked_for ? s.last_used : s.idle_since; },
        [](const Snap& s) { return kps::serve::in_order(s.idle_since); },
        [this](Snap& s) {
          engine_.reset_slot(s.id);
          s.touched = false;
          s.kv_resident_bytes = 0;
          return true;
        });
  }

  void record_decode_step_tps(
      int32_t b,
      double tokens_per_slot,
      double step_ms,
      int32_t total_demand,
      bool is_speculative = false) {
    const bool changed = gov_.record_step(b, tokens_per_slot, step_ms, total_demand, is_speculative);
    // The wave pays reading whatever the writers' promise can spare. One place, so all
    // three decode paths (plain, DFlash-2 ring, plain ring) pay the same way.
    if (b >= 1 && step_ms > 0.0) {
      const double eff_read_floor = (opts_.read_floor_tps >= 0.0)
                                        ? opts_.read_floor_tps
                                        : ((opts_.min_slot_tps > 0.0) ? opts_.min_slot_tps : 10.0);
      read_ledger_.on_decode_wave(step_ms, 1000.0 * tokens_per_slot / step_ms,
                                  eff_read_floor);
    }
    if (gov_.last_slot_tps > 0.0) {
      last_slot_tps_.store(gov_.last_slot_tps, std::memory_order_relaxed);
    }
    if (changed) {
      eff_max_active_decode_.store(effective_max_active_decode(), std::memory_order_relaxed);
      snap_dirty_.store(true, std::memory_order_release);
    }
  }

  bool has_warm_or_short_pending_locked() const noexcept {
    if (stop_) return true;
    for (const auto& pj : pending_) {
      if (pj && !pj->is_cancelled() &&
          is_warm_or_short_prefill(estimate_pending_remaining(*pj))) {
        return true;
      }
    }
    return false;
  }

  int32_t pending_prefill_count() noexcept {
    std::lock_guard<std::mutex> lk(q_mu_);
    int32_t n = 0;
    for (const auto& pj : pending_) {
      if (pj && !pj->is_cancelled()) ++n;
    }
    return n;
  }

  std::chrono::steady_clock::time_point last_ring_end_ = std::chrono::steady_clock::now();  // for the ring profile

  // Whether a read of this many words travels in the decode ring while others write.
  bool rides_in_ring(int32_t total_new) const noexcept { return total_new <= engine_.pp_ring_read_words(); }

  bool has_read_for_the_ring() const noexcept {
    for (const auto& sl : slots_) {
      if (sl.job != nullptr && sl.job->prefilling && !sl.job->is_cancelled()) {
        if (rides_in_ring(sl.job->prefill_st.total_new)) {
          return true;
        }
      }
    }
    return false;
  }

  // Binds admittable pending jobs to idle slots with Warm/Short SJF priority (<=1024 remaining
  // tokens jump ahead of cold prompts) and prepares their KV prefix reuse without blocking on
  // cold multi-chunk trunk prefills. Returns true if any GPU work (vision or KV clone) ran.
  // Whoever has come back since the last look, before any page is moved, dropped or written over.
  void freshen_pages_asked_for() {
    std::vector<std::shared_ptr<MuseJob>> back;
    const auto now = engine_.clock_now();
    auto since = std::chrono::steady_clock::time_point::max();
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      for (const auto& job : pending_) {
        if (!job || job->req.has_multimodal()) continue;
        if (job->page_freshened == std::chrono::steady_clock::time_point{}) {
          job->page_freshened = now;
          back.push_back(job);
        }
        since = std::min(since, job->page_freshened);
      }
    }
    engine_.callers_wait_since(since);
    for (const auto& job : back) {
      if (job->days.empty()) engine_.freshen_page(job->as_call(), job->came_at);
      for (const auto& page : job->days) engine_.freshen_page(job->as_call(page.toks), job->came_at);
    }
  }

  // `ring_rests`: the cards hold other callers' rows between two of them, so nothing may be computed here. A request that
  // needs it, one with pictures, stays in line and `ring_must_empty_` says so.
  bool bind_pending_jobs(double& out_prefill_ms, bool ring_rests = false) {
    bool did_gpu_work = false;
    ring_must_empty_ = false;
    kv_admission_blocked_ = false;
    while (active_job_count() < effective_max_active_decode() && has_idle_slot()) {
      std::shared_ptr<MuseJob> job;
      size_t q_left = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        // Drop already-cancelled jobs at front quickly.
        while (!pending_.empty() && (!pending_.front() || pending_.front()->is_cancelled())) {
          auto dead = std::move(pending_.front());
          pending_.pop_front();
          if (dead) cancel_pending_job(*dead);
          snap_dirty_.store(true, std::memory_order_release);
        }
        if (pending_.empty()) break;
        // Warm/Short SJF: let any queued request with <=1024 remaining tokens (warm multi-turn
        // deltas, short prompts, short Vision) jump ahead of cold 30k-50k prefills.
        size_t pick_idx = 0;
        if (pending_.size() > 1u) {
          for (size_t i = 0; i < pending_.size(); ++i) {
            if (!pending_[i]) continue;
            if (estimate_pending_remaining(*pending_[i]) <= kWarmShortPrefillTokens) {
              pick_idx = i;
              break;
            }
          }
        }
        if (ring_rests && pending_[pick_idx] && pending_[pick_idx]->req.has_multimodal()) {
          ring_must_empty_ = true;
          break;
        }
        job = std::move(pending_[pick_idx]);
        pending_.erase(pending_.begin() + static_cast<ptrdiff_t>(pick_idx));
        q_left = pending_.size();
        if (pick_idx > 0u && job && job->is_cancelled()) {
          cancel_pending_job(*job);
          snap_dirty_.store(true, std::memory_order_release);
          continue;
        }
      }
      if (!job) continue;

      reclaim_idle_slots();
      const int32_t sid = pick_page(*job);
      if (sid < 0) {
        std::lock_guard<std::mutex> lk(q_mu_);
        pending_.push_front(std::move(job));
        break;
      }

      const int32_t projected_active = active_job_count() + 1;
      const bool may_draft_now = may_draft_at_admission(*job, projected_active);
      const size_t pool_limit = engine_.kv_pool_limit_bytes();
      const bool has_vision_req = job->req.has_multimodal();
      if (pool_limit > 0u) {
        const int32_t reuse = has_vision_req ? 0 : engine_.reusable_prefix_len(sid, job->as_call(), may_draft_now);
        const int32_t required = static_cast<int32_t>(job->ptoks.size()) + (job->req.max_tokens > 1 ? 1 : 0);
        if (opts_.elastic_kv && engine_.slot_exceeds_kv_pool_limit(required)) {
          fail_job_detached(*job, 507, "Muse request exceeds the elastic KV pool (out of memory)");
          snap_dirty_.store(true, std::memory_order_release);
          continue;
        }
        std::vector<kps::keel::muse_pp::PpPendingPrefillKv> pending_prefills;
        pending_prefills.reserve(slots_.size());
        for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
          if (s == sid) continue;
          const auto& sj = slots_[static_cast<size_t>(s)].job;
          if (!sj || !sj->prefilling) continue;
          const int32_t s_need = static_cast<int32_t>(sj->ptoks.size()) + (sj->req.max_tokens > 1 ? 1 : 0);
          pending_prefills.push_back(kps::keel::muse_pp::PpPendingPrefillKv{engine_.slot_pos(s), s_need});
        }
        bool pool_ready = false;
        while (true) {
          if (engine_.can_admit_slot_kv(sid, required, reuse > 0, pending_prefills)) {
            pool_ready = true;
            break;
          }
          if (!engine_.evict_lru_idle_slot(sid)) break;
        }
        if (!pool_ready && active_job_count() > 0) {
          kv_admission_blocked_ = true;
          std::lock_guard<std::mutex> lk(q_mu_);
          pending_.push_front(std::move(job));
          break;
        }
      }

      (void)engine_.put_page_aside(sid, has_vision_req ? kps::keel::MuseGlimmerEngine::Call{} : job->as_call(), may_draft_now);

      // Claim slot exclusively BEFORE prefill/clone so no concurrent/eviction path can touch it.
      slots_[static_cast<size_t>(sid)].job = job;
      slots_[static_cast<size_t>(sid)].day = job->day;
      engine_.set_page_mark(sid, job->day);
      if (static_cast<size_t>(sid) < page_days_size_) {
        page_days_[static_cast<size_t>(sid)].store(job->day, std::memory_order_relaxed);
      }
      engine_.set_slot_in_use(sid, true);
      maybe_refresh_snapshots(q_left, /*force=*/true);

      const auto t_p0 = std::chrono::steady_clock::now();
      std::string gerr;
      if (has_vision_req) {
        did_gpu_work = true;
        if (job->req.has_images() && !engine_.has_vision()) {
          fail_slot_job(sid, 400, "vision model is not loaded on this server", /*untouched=*/true);
          maybe_refresh_snapshots(q_left, /*force=*/true);
          continue;
        }
        if (job->req.has_audio() && !engine_.has_audio()) {
          fail_slot_job(sid, 400, "audio model is not loaded on this server", /*untouched=*/true);
          maybe_refresh_snapshots(q_left, /*force=*/true);
          continue;
        }
        kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(engine_, job_needs_exact_lm_head(*job));
        int32_t first_tok = 0;
        std::vector<float> logits;
        std::vector<float> muse_vis_embeds;
        std::vector<float> bw_vis_embeds;
        std::vector<float> bw_aud_embeds;
        std::vector<int32_t> aud_chunk_toks;
        double vis_ms = 0.0;
        double aud_ms = 0.0;
        bool ok = true;
        if (!job->req.biweave_clips.empty()) {
          ok = engine_.encode_biweave_clips(job->req.biweave_clips, bw_vis_embeds, vis_ms, gerr);
        } else if (!job->req.images.empty()) {
          ok = engine_.encode_vision_images(job->req.images, muse_vis_embeds, vis_ms, gerr);
        }
        if (ok && !job->req.biweave_audio_chunks.empty()) {
          std::vector<std::vector<float>> pcm_chunks;
          pcm_chunks.reserve(job->req.biweave_audio_chunks.size());
          for (const auto& ch : job->req.biweave_audio_chunks) pcm_chunks.push_back(ch.mono_f32);
          ok = engine_.encode_biweave_audio_chunks(pcm_chunks, bw_aud_embeds, &aud_chunk_toks, aud_ms, gerr);
        }

        std::vector<float> mm_embeds;
        if (ok) {
          const size_t D = static_cast<size_t>(engine_.arch().dim);
          if (!job->req.media_order.empty()) {
            std::vector<size_t> img_offs(job->req.images.size(), 0u);
            for (size_t i = 1; i < job->req.images.size(); ++i) {
              img_offs[i] = img_offs[i - 1] + static_cast<size_t>(job->req.images[i - 1].num_merged_tokens);
            }
            std::vector<size_t> clip_offs(job->req.biweave_clips.size(), 0u);
            for (size_t i = 1; i < job->req.biweave_clips.size(); ++i) {
              clip_offs[i] = clip_offs[i - 1] + static_cast<size_t>(job->req.biweave_clips[i - 1].num_merged_tokens);
            }
            std::vector<size_t> aud_offs(aud_chunk_toks.size(), 0u);
            for (size_t i = 1; i < aud_chunk_toks.size(); ++i) {
              aud_offs[i] = aud_offs[i - 1] + static_cast<size_t>(aud_chunk_toks[i - 1]);
            }
            mm_embeds.reserve(muse_vis_embeds.size() + bw_vis_embeds.size() + bw_aud_embeds.size());
            for (const auto& item : job->req.media_order) {
              const std::vector<float>* src_vec = nullptr;
              size_t base_tok = 0u;
              if (item.kind == kps::serve::MuseMediaKind::MuseImage && item.index < img_offs.size()) {
                src_vec = &muse_vis_embeds;
                base_tok = img_offs[item.index] + static_cast<size_t>(item.token_offset);
              } else if (item.kind == kps::serve::MuseMediaKind::BiweaveVisionClip && item.index < clip_offs.size()) {
                src_vec = &bw_vis_embeds;
                base_tok = clip_offs[item.index] + static_cast<size_t>(item.token_offset);
              } else if (item.kind == kps::serve::MuseMediaKind::BiweaveAudioChunk && item.index < aud_offs.size()) {
                src_vec = &bw_aud_embeds;
                base_tok = aud_offs[item.index] + static_cast<size_t>(item.token_offset);
              }
              const size_t n_floats = static_cast<size_t>(item.num_tokens) * D;
              if (src_vec == nullptr || (base_tok * D + n_floats) > src_vec->size()) {
                ok = false;
                gerr = "multimodal timeline assembly out of range";
                break;
              }
              const float* p = src_vec->data() + base_tok * D;
              mm_embeds.insert(mm_embeds.end(), p, p + n_floats);
            }
          } else if (!bw_vis_embeds.empty()) {
            mm_embeds = std::move(bw_vis_embeds);
          } else if (!muse_vis_embeds.empty()) {
            mm_embeds = std::move(muse_vis_embeds);
          } else {
            mm_embeds = std::move(bw_aud_embeds);
          }
        }
        const bool encoded = ok;  // until then the lane has not been touched
        if (ok) {
          if (job->req.has_images()) {
            size_t total_vis_toks = 0;
            size_t n_vis_items = 0;
            if (!job->req.biweave_clips.empty()) {
              n_vis_items = job->req.biweave_clips.size();
              for (const auto& cl : job->req.biweave_clips) total_vis_toks += static_cast<size_t>(cl.num_merged_tokens);
            } else {
              n_vis_items = job->req.images.size();
              for (const auto& im : job->req.images) total_vis_toks += static_cast<size_t>(im.num_merged_tokens);
            }
            std::cerr << "[annul_muse] vision encoded " << n_vis_items
                      << " item(s) (" << total_vis_toks << " tok) in " << vis_ms << " ms\n";
          }
          if (job->req.has_audio()) {
            size_t total_aud_toks = 0;
            for (int32_t nt : aud_chunk_toks) total_aud_toks += static_cast<size_t>(nt);
            std::cerr << "[annul_muse] audio encoded " << job->req.biweave_audio_chunks.size()
                      << " chunk(s) (" << total_aud_toks << " tok) in " << aud_ms << " ms\n";
          }
          job->cached_toks = 0;
          ok = engine_.prefill_slot_multimodal(
              sid, job->ptoks, mm_embeds, job->req.vision_sig,
              first_tok, job->need_logits ? &logits : nullptr, gerr);
          while (!ok && is_oom_error(gerr) && !job->is_cancelled() && engine_.evict_lru_slot(sid)) {
            gerr.clear();
            ok = engine_.prefill_slot_multimodal(
                sid, job->ptoks, mm_embeds, job->req.vision_sig,
                first_tok, job->need_logits ? &logits : nullptr, gerr);
          }
        }
        out_prefill_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_p0).count();
        if (ok) engine_.set_page_owner(sid, job->as_call());
        if (encoded && !ok && !is_oom_error(gerr)) engine_.reset_slot(sid);
        if (cancel_slot_job_if_requested(sid)) {
          maybe_refresh_snapshots(q_left, /*force=*/true);
          continue;
        }
        if (!ok) {
          if (is_oom_error(gerr) && active_job_count() > 1) {
            engine_.reset_slot(sid);
            release_slot(sid);
            kv_admission_blocked_ = true;
            job->cached_toks = 0;
            job->prefilling = false;
            job->prefill_st = {};
            {
              std::lock_guard<std::mutex> lk(q_mu_);
              pending_.push_front(std::move(job));
              q_left = pending_.size();
            }
            maybe_refresh_snapshots(q_left, /*force=*/true);
            break;
          }
          fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr, /*untouched=*/!encoded);
          maybe_refresh_snapshots(q_left, /*force=*/true);
          continue;
        }
        if (job->constraint.active()) {
          first_tok = job->constraint.sample_next(logits, job->req.sampling, job->rng, tok_);
        } else if (job->need_sample) {
          first_tok = sample_logits_span(logits, job->req.sampling, job->rng);
        }
        (void)accept_generated_token(sid, first_tok);
        maybe_refresh_snapshots(q_left, /*force=*/true);
        continue;
      }

      // Text prompt: match/clone/rewind prefix immediately; trunk chunks run interleaved below.
      bool ok = engine_.begin_prefill_with_reuse(sid, job->as_call(), may_draft_now, job->prefill_st, gerr, job->system_end);
      while (!ok && is_oom_error(gerr) && !job->is_cancelled() && engine_.evict_lru_slot(sid)) {
        gerr.clear();
        ok = engine_.begin_prefill_with_reuse(sid, job->as_call(), may_draft_now, job->prefill_st, gerr, job->system_end);
      }
      out_prefill_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_p0).count();
      if (!ok) {
        if (!is_oom_error(gerr)) engine_.reset_slot(sid);
        if (!cancel_slot_job_if_requested(sid)) {
          if (is_oom_error(gerr) && active_job_count() > 1) {
            engine_.reset_slot(sid);
            release_slot(sid);
            kv_admission_blocked_ = true;
            job->cached_toks = 0;
            job->prefilling = false;
            job->prefill_st = {};
            {
              std::lock_guard<std::mutex> lk(q_mu_);
              pending_.push_front(std::move(job));
              q_left = pending_.size();
            }
            maybe_refresh_snapshots(q_left, /*force=*/true);
            break;
          }
          fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
        }
        maybe_refresh_snapshots(q_left, /*force=*/true);
        continue;
      }
      job->cached_toks = job->prefill_st.cached_tokens;
      job->note_read();
      job->prefilling = true;
      did_gpu_work = true;
    }
    return did_gpu_work;
  }

  // A short read handed to the decode ring, with what is needed to book it afterwards.
  struct RingRead {
    int32_t sid{-1};
    std::shared_ptr<MuseJob> job;
    std::vector<float> logits;
    kps::keel::MuseGlimmerEngine::PpRingRead ride;
    bool done{false};
    bool settled{false};  // at a rest his page was booked and he writes, or he is gone
    std::string fault;
  };

  // Cuts one waiting read into ring pieces. False without room for its page: it goes to the ordinary read path next, which
  // knows how to free some.
  bool board_ring_read(int32_t sid, int32_t n_writers, int32_t nodes, int32_t verify_bucket, RingRead& rr) {
    rr.sid = sid;
    rr.job = slots_[static_cast<size_t>(sid)].job;
    std::string err;
    if (!engine_.prepare_ring_read(rr.job->prefill_st, rr.job->ptoks, n_writers, nodes, verify_bucket, rr.ride, err)) return false;
    rr.ride.exact_lm_head = job_needs_exact_lm_head(*rr.job);
    rr.ride.wanted = [job = rr.job]() { return !job->is_cancelled(); };
    return true;
  }

  // Hands every short read that is waiting to the next ring. False when one could not be seated.
  bool collect_ring_reads(int32_t n_writers, int32_t nodes, int32_t verify_bucket, std::vector<RingRead>& out) {
    std::vector<int32_t> sids;
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      const auto& job = slots_[static_cast<size_t>(s)].job;
      if (!job || !job->prefilling || !rides_in_ring(job->prefill_st.total_new)) continue;
      if (!cancel_slot_job_if_requested(s)) sids.push_back(s);
    }
    // Arrival order: with shortest first, newcomers could pass a long read for as long as they keep coming.
    std::sort(sids.begin(), sids.end(), [&](int32_t a, int32_t b) {
      return slots_[static_cast<size_t>(a)].job->req_seq < slots_[static_cast<size_t>(b)].job->req_seq;
    });
    bool all_seated = true;
    out.clear();
    out.reserve(sids.size());
    for (const int32_t sid : sids) {
      RingRead rr{};
      if (board_ring_read(sid, n_writers, nodes, verify_bucket, rr)) out.push_back(std::move(rr));
      else all_seated = false;
    }
    for (auto& rr : out) {
      if (rr.job->need_logits) rr.ride.out_last_logits = &rr.logits;  // `out` no longer grows
    }
    return all_seated;
  }

  // Books what the ring read for one slot and, once the prompt is through, gives it its first token.
  bool settle_ring_read(RingRead& rr, kps::keel::MuseGlimmerEngine::PpRingRead& ride, std::string& err) {
    auto& job = *rr.job;
    int32_t first_tok = 0;
    if (!engine_.finish_ring_read(job.prefill_st, job.ptoks, ride, first_tok, rr.done, err)) return false;
    if (!rr.done) return true;
    job.prefilling = false;
    if (job.constraint.active()) {
      first_tok = job.constraint.sample_next(rr.logits, job.req.sampling, job.rng, tok_);
    } else if (job.need_sample) {
      first_tok = sample_logits_span(rr.logits, job.req.sampling, job.rng);
    }
    (void)accept_generated_token(rr.sid, first_tok);
    return true;
  }

  // Advances chunked prefills with Warm/Short SJF priority, fair co-arriving warm round-robin,
  // active-decode interleaving, and per-chunk cancellation checks.
  bool step_chunked_prefills(bool has_active_decode, double& out_prefill_ms) {
    auto collect_cands = [&](std::vector<PrefillCandidate>& cands) {
      cands.clear();
      cands.reserve(slots_.size());
      for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        auto& job = slots_[static_cast<size_t>(s)].job;
        if (!job || !job->prefilling) continue;
        if (cancel_slot_job_if_requested(s)) continue;
        cands.push_back(PrefillCandidate{
            s,
            job->prefill_st.total_new,
            job->prefill_st.total_new - job->prefill_st.off,
            job->req_seq});
      }
    };

    std::vector<PrefillCandidate> cands;
    collect_cands(cands);
    PrefillPick pick = pick_next_prefill_slot(cands, last_warm_prefill_sid_, opts_.read_order);
    if (pick.sid < 0) {
      decode_steps_since_prefill_ = 0;
      read_ledger_.idle();
      last_warm_prefill_sid_ = -1;
      return false;
    }
    // Prefer draining tiny warm hits (rem <= 64, e.g. 1-tok warm KV reuse) in one tick so
    // co-arriving warm callers don't stall behind N full decode waves.
    const PrefillPick tiny_first = pick_next_tiny_warm_slot(cands);
    const bool tiny_drain_mode = (tiny_first.sid >= 0);
    if (tiny_drain_mode) {
      pick = tiny_first;
    }
    if (pick.n_warm == 0) {
      last_warm_prefill_sid_ = -1;
    }

    const bool is_warm_or_short = pick.is_warm_or_short;
    // Writers are active and this read is short: it rides in the decode ring that runs next. If the last
    // decode turn could not carry it, read it here the old way so it is never stranded.
    if (has_active_decode && rides_in_ring(slots_[static_cast<size_t>(pick.sid)].job->prefill_st.total_new) && !ring_missed_read_ &&
        engine_.pp_ride_reads()) return false;
    ring_missed_read_ = false;
    const int32_t n_waiting_prefill = pick.n_bound + pending_prefill_count();
    if (opts_.ration_legacy_steps) {
      // The old arm, for measuring both on one binary in one sitting. Deleted after.
      const int32_t eff_stride =
          compute_prefill_decode_stride(is_warm_or_short, engine_.pp_active(), n_waiting_prefill, engine_.cold_read_steps());
      if (has_active_decode && decode_steps_since_prefill_ < eff_stride) {
        return false;
      }
      if (has_active_decode) {
        decode_steps_since_prefill_ = 0;
      }
    } else if (!read_ledger_.may_read(has_active_decode)) {
      // The writers have not paid for this read yet. They will, within one wave.
      return false;
    }

    auto run_one_slot = [&](const PrefillPick& cur, bool& out_ok, bool& out_done) -> bool {
      out_ok = true;
      out_done = false;
      const int32_t best_sid = cur.sid;
      const int32_t best_rem = cur.rem;
      if (!tiny_drain_mode && cur.is_warm_or_short) {
        last_warm_prefill_sid_ = best_sid;
      }
      auto job = slots_[static_cast<size_t>(best_sid)].job;
      if (!job || !job->prefilling) return false;

      const auto t_p0 = std::chrono::steady_clock::now();
      kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(engine_, job_needs_exact_lm_head(*job));
      int32_t first_tok = 0;
      std::vector<float> logits;
      std::string gerr;
      bool done = false;
      bool ok = true;

      // Callers who come together open with the same words, and the first of them has read those by now. The rest take
      // them from there, and are picked again by what is left.
      if (const bool md = may_draft_at_admission(*job, active_job_count());
          engine_.another_has_read_more(job->prefill_st, job->as_call(), md)) {
        const auto begin = [&] {
          gerr.clear();
          return engine_.begin_prefill_with_reuse(best_sid, job->as_call(), md, job->prefill_st, gerr, job->system_end);
        };
        ok = begin();
        while (!ok && is_oom_error(gerr) && !job->is_cancelled() && engine_.evict_lru_slot(best_sid)) ok = begin();
        if (ok) {
          job->cached_toks = job->prefill_st.cached_tokens;
          job->note_read();
          out_prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
          return true;
        }
      }

      // Prefill wave & microbatch sizing:
      //  - Solo PP=N (no active decode, not round-robining co-arriving warm prompts): stream deep
      //    preemptible waves (up to 16 * max_batch) so all N stages stay saturated, and sub-chunk
      //    medium prompts (512 < rem <= 2048) into 256-tok PP microbatches.
      //  - Interleaved (active decode > 0) or co-arriving warm round-robin (n_warm > 1): cap to one
      //    bounded quantum (512 tok single-GPU / 256*stages or 512*stages PP) so decoders never
      //    freeze and co-arriving warm prompts enter decode in lockstep.
      const int32_t stages = engine_.pp_active() ? engine_.pp_stage_count() : 1;
      const int32_t alloc_mb = std::max<int32_t>(64, engine_.max_batch());
      const bool bounded_quantum = has_active_decode || (cur.is_warm_or_short && cur.n_warm > 1);
      int32_t eff_mb = alloc_mb;
      int32_t chunk_budget = alloc_mb;
      if (engine_.pp_active()) {
        if (!bounded_quantum) {
          if (best_rem > 512 && best_rem <= kWarmShortPrefillTokens) {
            eff_mb = std::min<int32_t>(alloc_mb, 256);
            chunk_budget = best_rem;
          } else {
            eff_mb = alloc_mb;
            // Stream deep continuous PP waves when no decode is active so N=8..16 stages do not
            // repeatedly pay 7..15-chunk pipeline drain/fill bubbles every 2048 tokens; Stage 0
            // checks should_yield() on every microbatch boundary for instant preemption.
            chunk_budget = std::min<int32_t>(best_rem, std::max<int32_t>(16, 16 * stages) * eff_mb);
          }
        } else {
          eff_mb = std::min<int32_t>(alloc_mb, cur.is_warm_or_short ? 256 : 512);
          chunk_budget = std::min<int32_t>(best_rem, eff_mb * stages);
        }
      } else if (bounded_quantum) {
        eff_mb = std::min<int32_t>(alloc_mb, 512);
        chunk_budget = eff_mb;
      }
      const auto should_yield = [&]() -> bool {
        if (job->is_cancelled()) return true;
        if (!has_active_decode && !cur.is_warm_or_short) {
          std::lock_guard<std::mutex> lk(q_mu_);
          return has_warm_or_short_pending_locked();
        }
        return false;
      };
      const int32_t max_steps_here =
          opts_.ration_legacy_steps
              ? compute_prefill_max_steps(cur.is_warm_or_short, has_active_decode, cur.n_warm)
              : compute_read_chunks_per_turn(cur.is_warm_or_short, has_active_decode, cur.n_warm);
      const int32_t eff_layer_groups = engine_.pp_active() ? 1 : opts_.prefill_layer_groups;
      for (int32_t iter = 0; ok && iter < max_steps_here && !done; ++iter) {
        if (iter > 0 && cancel_slot_job_if_requested(best_sid)) {
          out_prefill_ms += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_p0).count();
          return true;
        }
        const int32_t rem_now = job->prefill_st.total_new - job->prefill_st.off;
        const int32_t active_len = (job->prefill_st.layer_cur > 0 && job->prefill_st.active_chunk_len > 0)
                                       ? job->prefill_st.active_chunk_len
                                       : 0;
        const int32_t step_budget =
            (active_len > 0) ? active_len : std::min<int32_t>(chunk_budget, rem_now);
        const bool final_chunk = (step_budget >= rem_now);
        ok = engine_.step_prefill_chunk(
            job->prefill_st, job->ptoks, step_budget, first_tok,
            (final_chunk && job->need_logits) ? &logits : nullptr, done, gerr,
            /*sparse=*/nullptr, eff_mb, should_yield, eff_layer_groups);
        while (!ok && is_oom_error(gerr) && !job->is_cancelled() && engine_.evict_lru_slot(best_sid)) {
          gerr.clear();
          if (!job->prefill_st.prepared) {
            const bool md = may_draft_at_admission(*job, active_job_count());
            if (!engine_.begin_prefill_with_reuse(best_sid, job->as_call(), md, job->prefill_st, gerr, job->system_end)) {
              continue;
            }
          }
          const int32_t r2 = job->prefill_st.total_new - job->prefill_st.off;
          const int32_t al2 = (job->prefill_st.layer_cur > 0 && job->prefill_st.active_chunk_len > 0)
                                  ? job->prefill_st.active_chunk_len
                                  : 0;
          const int32_t b2 = (al2 > 0) ? al2 : std::min<int32_t>(chunk_budget, r2);
          ok = engine_.step_prefill_chunk(
              job->prefill_st, job->ptoks, b2, first_tok,
              (b2 >= r2 && job->need_logits) ? &logits : nullptr, done, gerr,
              /*sparse=*/nullptr, eff_mb, should_yield, eff_layer_groups);
        }
        if (!ok) break;
        if (job->prefill_st.layer_cur > 0) break;
      }

      out_prefill_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_p0).count();

      size_t q_left = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        q_left = pending_.size();
      }
      if (ok) job->note_read();
      if (!ok && !is_oom_error(gerr)) engine_.reset_slot(best_sid);
      if (cancel_slot_job_if_requested(best_sid)) {
        maybe_refresh_snapshots(q_left, /*force=*/true);
        return true;
      }
      if (!ok) {
        if (is_oom_error(gerr) && job->n_gen == 0 && active_job_count() > 1) {
          engine_.reset_slot(best_sid);
          release_slot(best_sid);
          kv_admission_blocked_ = true;
          job->cached_toks = 0;
          job->prefilling = false;
          job->prefill_st = {};
          {
            std::lock_guard<std::mutex> lk(q_mu_);
            pending_.push_front(std::move(job));
            q_left = pending_.size();
          }
          maybe_refresh_snapshots(q_left, /*force=*/true);
          out_ok = false;
          return true;
        }
        fail_slot_job(best_sid, is_oom_error(gerr) ? 507 : 503, gerr);
        maybe_refresh_snapshots(q_left, /*force=*/true);
        out_ok = false;
        return true;
      }
      if (done) {
        job->prefilling = false;
        if (job->constraint.active()) {
          first_tok = job->constraint.sample_next(logits, job->req.sampling, job->rng, tok_);
        } else if (job->need_sample) {
          first_tok = sample_logits_span(logits, job->req.sampling, job->rng);
        }
        (void)accept_generated_token(best_sid, first_tok);
        maybe_refresh_snapshots(q_left, /*force=*/true);
      }
      out_ok = ok;
      out_done = done;
      return true;
    };

    bool ok = true;
    bool done = false;
    if (!run_one_slot(pick, ok, done)) return false;
    if (tiny_drain_mode && ok && done) {
      int32_t drained_slots = 1;
      int32_t drained_tokens = pick.rem;
      while (drained_slots < kTinyWarmDrainMaxSlots) {
        collect_cands(cands);
        const PrefillPick next = pick_next_tiny_warm_slot(cands);
        if (!should_continue_tiny_warm_drain(next, drained_slots, drained_tokens, engine_.pp_active() ? engine_.pp_stage_count() : 1)) break;
        bool nok = true;
        bool ndone = false;
        if (!run_one_slot(next, nok, ndone)) break;
        if (!nok || !ndone) break;
        ++drained_slots;
        drained_tokens += next.rem;
      }
    }
    return true;
  }

  // Reads every page that is kept once more, from nothing and into a spare lane, and lays the two side by side on every
  // card. One page is then read with a single word changed: the audit must see that too, or it proves nothing.
  void audit_kept_pages() {
    std::vector<int32_t> lanes;
    int32_t spare = -1;
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job) return;
      if (engine_.slot_pos(s) >= 64) lanes.push_back(s);
      else spare = s;
    }
    if (lanes.empty()) return;
    if (spare < 0) spare = lanes.back(), lanes.pop_back();
    std::string err;
    int64_t rows = 0;
    float own = 0.0f, stranger = 9.0f;
    int32_t seen = 0;
    const auto lay = [&](int32_t lane, std::vector<int32_t> words, bool changed, kps::keel::MusePageAudit& a) {
      int32_t next = 0;
      engine_.reset_slot(spare);
      bool ok = engine_.prefill_slot(spare, words, next, nullptr, err);
      while (!ok && is_oom_error(err) && engine_.evict_lru_slot(lane)) {
        engine_.reset_slot(spare);
        ok = engine_.prefill_slot(spare, words, next, nullptr, err);
      }
      return ok && engine_.audit_page(lane, spare, a, err, changed, /*by_layer=*/seen <= 1);
    };
    for (const int32_t lane : lanes) {
      const std::vector<int32_t> words = engine_.slot_tokens(lane);
      if (words.empty()) continue;  // it made room for another's audit
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (stop_ || !pending_.empty()) break;  // whoever calls comes first
      }
      kps::keel::MusePageAudit a;
      if (!lay(lane, words, false, a)) {
        std::fprintf(stderr, "[audit] lane %d could not be read again: %s\n", lane, err.c_str());
        continue;
      }
      std::fprintf(stderr, "[audit] lane %d, %zu words, %lld rows: word %d stands %.3f off, the nearest stranger %.2f (one layer alone: %.3f, %s, layer %d of its card, word %d)\n",
                   lane, words.size(), static_cast<long long>(a.rows), a.place_at, static_cast<double>(a.place_own), static_cast<double>(a.place_stranger),
                   static_cast<double>(a.own), a.part, a.layer, a.place);
      rows += a.rows, own = std::max(own, a.place_own), stranger = std::min(stranger, a.place_stranger);
      if (++seen == 1) {
        auto other = words;
        const size_t at = other.size() - other.size() / 8u;
        other[at] = other[at] == 1000 ? 1001 : 1000;
        kps::keel::MusePageAudit b;
        if (lay(lane, other, true, b)) {
          std::fprintf(stderr, "[audit]   the same page against one with word %zu changed: word %d stands %.3f off\n", at, b.place_at, static_cast<double>(b.place_own));
        }
      }
    }
    engine_.reset_slot(spare);
    std::fprintf(stderr, "[audit] %d pages, %lld rows: the farthest of their own %.3f, the nearest stranger %.2f\n", seen, static_cast<long long>(rows),
                 static_cast<double>(own), static_cast<double>(stranger));
    std::fflush(stderr);
  }

  void worker_loop() {
    std::vector<int32_t> active_sids;
    std::vector<int32_t> batch_toks;
    std::vector<int32_t> out_argmax;
    std::vector<float> all_logits;
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch sparse_logits;
    std::vector<float> draft_logits;
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch draft_sparse;
    std::vector<float> draft_hidden;
    const int32_t V = engine_.arch().vocab_size;

    while (true) {
      const auto t_iter0 = std::chrono::steady_clock::now();
      freshen_pages_asked_for();
      reclaim_idle_slots();
      if (engine_.run_standby()) snap_dirty_.store(true, std::memory_order_release);
      refresh_standby_days();
      // Only reap decoding slots here; prefilling slots are checked per-chunk in step_chunked_prefills().
      for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        if (slots_[static_cast<size_t>(s)].job != nullptr &&
            !slots_[static_cast<size_t>(s)].job->prefilling) {
          (void)cancel_slot_job_if_requested(s);
        }
      }
      double admit_ms = 0.0;
      (void)bind_pending_jobs(admit_ms);
      const bool has_decoding_before_prefill = (decoding_job_count() > 0);
      const double read_ms0 = admit_ms;
      (void)step_chunked_prefills(has_decoding_before_prefill, admit_ms);
      // Reading spends the milliseconds the writers paid for.
      read_ledger_.on_read_chunk(admit_ms - read_ms0);

      active_sids.clear();
      for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        auto& job = slots_[static_cast<size_t>(s)].job;
        if (job != nullptr && !job->prefilling) {
          if (cancel_slot_job_if_requested(s)) continue;
          if (maybe_force_answer_transition(s, all_logits)) continue;
          active_sids.push_back(s);
        }
      }

      if (active_sids.empty()) {
        if (!scheduler_should_idle_wait(active_sids.size(), prefilling_job_count(), decoding_job_count())) {
          std::unique_lock<std::mutex> lk(q_mu_);
          const bool stopping = stop_;
          const size_t qd = pending_.size();
          lk.unlock();
          maybe_refresh_snapshots(qd, /*force=*/false);
          if (stopping) break;
          continue;
        }
        std::unique_lock<std::mutex> lk(q_mu_);
        if (stop_ && pending_.empty()) break;
        const size_t qd = pending_.size();
        lk.unlock();
        maybe_refresh_snapshots(qd, /*force=*/false);
        lk.lock();
        if (pending_.empty() && !stop_ && engine_.page_audits_asked() != page_audits_done_) {
          lk.unlock();
          page_audits_done_ = engine_.page_audits_asked();
          audit_kept_pages();
          continue;
        }
        if (pending_.empty() && !stop_) {
          q_cv_.wait_for(lk, std::chrono::seconds(1), [&]() { return stop_ || !pending_.empty(); });
        }
        if (stop_ && pending_.empty()) break;
        continue;
      }

      size_t q_demand = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        q_demand = pending_.size();
      }
      const int32_t total_demand =
          static_cast<int32_t>(active_sids.size()) + static_cast<int32_t>(q_demand);
      const int32_t eff_cap = effective_max_active_decode();
      apply_eff_cap_fair(active_sids, static_cast<size_t>(std::max<int32_t>(1, eff_cap)), overflow_rr_cursor_);

      int32_t step_b = 0;
      double step_toks_per_slot = 0.0;
      bool step_is_speculative = false;
      std::string gerr;
      bool reads_waiting = engine_.pp_ride_reads() && !ring_missed_read_ && has_read_for_the_ring();
      if (reads_waiting && active_sids.size() == 1u) {
        // A lone writer moves to the ring only if he can draft there; otherwise he keeps his own path.
        const int32_t sid = active_sids[0];
        const auto& job = *slots_[static_cast<size_t>(sid)].job;
        reads_waiting = opts_.coupled_gumbel && opts_.dflash_tree_max_nodes() > 0 && engine_.has_dflash2_gpu_tree() &&
                        engine_.slot_dflash2_synced(sid) && tools_may_draft(job) &&
                        tree_job_eligible(job, sampling_needs_exact_head(job)) &&
                        opts_.ctx - engine_.slot_pos(sid) > opts_.dflash_tree_max_nodes();
        ring_missed_read_ = !reads_waiting;
      }
      if (reads_waiting) ring_missed_read_ = true;  // cleared by the ring that takes them
      if (active_sids.size() == 1u && !reads_waiting) {
        const int32_t sid = active_sids[0];
        auto job_ptr = slots_[static_cast<size_t>(sid)].job;
        auto& job = *job_ptr;
        const int32_t prev_gen = job.n_gen;
        const bool solospec_batch_ok = (1 <= opts_.solospec_max_batch);
        const bool reuse_batch_ok = (!engine_.has_solospec() || solospec_batch_ok);
        bool handled_step = false;

        // 1. Inkwell prompt-span reuse (linear verify up to --ink-prompt-max-verify; keeps DFlash-2 KV synced).
        if (opts_.ink_prompt_reuse && reuse_batch_ok) {
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead reuse_exact_guard(
              engine_, job_needs_exact_lm_head(job));
          const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid) - 1;
          const int32_t rem_gen = job.req.max_tokens - job.n_gen;
          const int32_t rem = std::min(rem_ctx, rem_gen);
          int32_t proposed = 0, n_accepted = 0;
          double ink_ms = 0.0;
          bool finished = false;
          const auto st = run_inkwell_linear_verify_step(
              engine_, sid, job.prompt_index, job.ptoks, job.history, rem,
              opts_.ink_prompt_max_verify, opts_.max_batch,
              job.constraint.active() ? &job.constraint : nullptr,
              job.req.sampling, job.rng, tok_, /*allow_evict=*/true,
              all_logits, sparse_logits,
              [&](int32_t tok_id) { return accept_generated_token(sid, tok_id); },
              [&]() { return job.n_gen; },
              proposed, n_accepted, ink_ms, finished, gerr);
          (void)ink_ms;
          (void)finished;
          if (st == InkwellStepStatus::Failed) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
            handled_step = true;
          } else if (st == InkwellStepStatus::Ok) {
            job.carry_state.clear();
            job.verify_carry.clear();
            total_draft_proposed_.fetch_add(static_cast<uint64_t>(proposed), std::memory_order_relaxed);
            total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            total_inkwell_hits_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            handled_step = true;
          }
        }

        // 1b. Tier-0 cross-session ngram-map-k suffix pool (runs when prompt-local Inkwell misses).
        if (!handled_step && ngram_pool_ && reuse_batch_ok && job.req.cache_prompt) {
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead ngram_exact_guard(
              engine_, job_needs_exact_lm_head(job));
          const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid) - 1;
          const int32_t rem_gen = job.req.max_tokens - job.n_gen;
          const int32_t rem = std::min(rem_ctx, rem_gen);
          int32_t proposed = 0, n_accepted = 0;
          double ng_ms = 0.0;
          bool finished = false;
          const auto st = run_ngram_linear_verify_step(
              engine_, sid, *ngram_pool_, job.ngram_state, job.history, rem, opts_.max_batch,
              job.constraint.active() ? &job.constraint : nullptr,
              job.req.sampling, job.rng, tok_, /*allow_evict=*/true,
              all_logits, sparse_logits,
              [&](int32_t tok_id) { return accept_generated_token(sid, tok_id); },
              [&]() { return job.n_gen; },
              proposed, n_accepted, ng_ms, finished, gerr);
          (void)ng_ms;
          (void)finished;
          if (st == InkwellStepStatus::Failed) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
            handled_step = true;
          } else if (st == InkwellStepStatus::Ok) {
            job.carry_state.clear();
            job.verify_carry.clear();
            total_draft_proposed_.fetch_add(static_cast<uint64_t>(proposed), std::memory_order_relaxed);
            total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            total_ngram_hits_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            handled_step = true;
          }
        }

        // 1c. Per-slot SAM solo linear verify for long verbatim block copies (match >= 16, drafts >= 24).
        if (!handled_step && opts_.dflash_sam_hybrid && reuse_batch_ok) {
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead sam_exact_guard(
              engine_, job_needs_exact_lm_head(job));
          const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid) - 1;
          const int32_t rem_gen = job.req.max_tokens - job.n_gen;
          const int32_t rem = std::min(rem_ctx, rem_gen);
          int32_t proposed = 0, n_accepted = 0;
          double sam_ms = 0.0;
          bool finished = false;
          const auto st = run_sam_linear_verify_step(
              engine_, sid, job.local_sam, job.sam_hit_streak, job.history, job.cur_tok, rem,
              opts_.ink_prompt_max_verify, opts_.max_batch,
              job.constraint.active() ? &job.constraint : nullptr,
              job.req.sampling, job.rng, tok_, /*allow_evict=*/true,
              all_logits, sparse_logits,
              [&](int32_t tok_id) { return accept_generated_token(sid, tok_id); },
              [&]() { return job.n_gen; },
              proposed, n_accepted, sam_ms, finished, gerr);
          (void)sam_ms;
          (void)finished;
          if (st == InkwellStepStatus::Failed) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
            handled_step = true;
          } else if (st == InkwellStepStatus::Ok) {
            job.carry_state.clear();
            job.verify_carry.clear();
            total_draft_proposed_.fetch_add(static_cast<uint64_t>(proposed), std::memory_order_relaxed);
            total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            total_sam_linear_hits_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
            handled_step = true;
          }
        }

        // 2. House SoloSpec (GPU 63/64-node Coupled Gumbel-Max tree or legacy LoRA tree/chain).
        const bool tree_eligible = tools_may_draft(job) && tree_job_eligible(job, sampling_needs_exact_head(job));
        kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(
            engine_, job_needs_exact_lm_head(job) && !tree_eligible);
        if (!handled_step && engine_.has_solospec() && solospec_batch_ok) {
          const bool use_ss_gpu_tree =
              opts_.solospec_tree &&
              opts_.solospec_tree_nodes > 0 &&
              opts_.coupled_gumbel &&
              (opts_.solospec_litetree_path.empty() || engine_.has_solospec_litetree_gpu()) &&
              !opts_.solospec_adaptive_b4 &&
              !opts_.solospec_entropy_gate &&
              engine_.has_solospec_gpu_tree() && !job.constraint.active() &&
              tree_job_eligible(job, job_needs_exact_lm_head(job));
          if (use_ss_gpu_tree) {
            const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid);
            const int32_t rem_gen = job.req.max_tokens - job.n_gen;
            const int32_t cap_n = (opts_.verify_bucket > 0)
                ? std::min(opts_.solospec_tree_nodes, opts_.verify_bucket)
                : opts_.solospec_tree_nodes;
            const int32_t max_n = std::min<int32_t>({cap_n, 64, rem_ctx});
            const int32_t draft_rows = engine_.solospec_config().block_size;
            if (max_n >= 2 && rem_gen >= 1 && rem_ctx >= draft_rows &&
                kps::keel::MuseSoftDraftScratch::fits_tree(
                    draft_rows, max_n, opts_.max_batch, engine_.lm_head_shortlist_max_sparse_rows())) {
              kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq sr_req{};
              sr_req.slot_id = sid;
              sr_req.anchor_tok = job.cur_tok;
              sr_req.max_nodes = max_n;
              sr_req.max_accept = spec_max_accept_for(job, 64);
              sr_req.gumbel_seed = job.sampling_seed;
              const auto sv = make_tree_verify_sampling(job, sr_req.max_accept, /*coupled_gumbel=*/true);
              sr_req.has_sampling = true;
              sr_req.sampling = sv;
              std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> outs;
              const auto before = lanes_before(engine_, {sid});
              bool ok = engine_.solospec_tree_decode_batch(
                  std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>(&sr_req, 1),
                  sv, outs, gerr);
              while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
                ok = engine_.solospec_tree_decode_batch(
                    std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>(&sr_req, 1),
                    sv, outs, gerr);
              }
              if (!ok) {
                fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
              } else {
                const auto& sr = outs[0];
                total_draft_proposed_.fetch_add(static_cast<uint64_t>(std::max(0, sr.n_nodes - 1)), std::memory_order_relaxed);
                total_draft_accepted_.fetch_add(static_cast<uint64_t>(sr.n_accepted), std::memory_order_relaxed);
                for (int32_t t : sr.committed_tokens) {
                  if (accept_generated_token(sid, t)) break;
                }
              }
              handled_step = true;
            }
          }
        }
        if (!handled_step && engine_.has_solospec() && solospec_batch_ok) {
          const auto& ss_cfg = engine_.solospec_config();
          const int32_t base_pos = engine_.slot_pos(sid);
          const int32_t rem_ctx = opts_.ctx - base_pos;
          const int32_t rem_gen = job.req.max_tokens - job.n_gen;
          const int32_t cfg_block = (opts_.solospec_block > 0)
              ? std::min(opts_.solospec_block, ss_cfg.block_size)
              : ss_cfg.block_size;
          const int32_t cfg_verify = effective_solospec_verify_nodes(opts_, engine_);
          const int32_t eff_verify = std::min<int32_t>(
              {cfg_verify, kps::keel::solospec::kMaxTreeNodes, opts_.max_batch, rem_ctx});
          const bool need_b4 = opts_.solospec_adaptive_b4;

          auto run_plain_step = [&](double d_ms, bool settle_b4) {
            const int32_t one[1] = {job.cur_tok};
            int32_t next_tok = 0;
            all_logits.clear();
            sparse_logits.clear();
            bool used_sparse = false;
            const auto tv0 = std::chrono::steady_clock::now();
            const bool want_sparse = job.need_sample && !job.constraint.active() &&
                                     !job_needs_exact_lm_head(job) && engine_.lm_head_shortlist_active();
            auto run_one = [&]() {
              return want_sparse
                         ? engine_.prefill_slot_sparse(sid, one, next_tok, sparse_logits, &all_logits, used_sparse, gerr)
                         : engine_.prefill_slot(sid, one, next_tok, job.need_logits ? &all_logits : nullptr, gerr);
            };
            const auto before = lanes_before(engine_, {sid});
            bool ok = run_one();
            while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
              ok = run_one();
            }
            const double v_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            if (!ok) {
              fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
              return;
            }
            if (job.constraint.active()) {
              next_tok = job.constraint.sample_next(all_logits, job.req.sampling, job.rng, tok_);
            } else if (used_sparse) {
              const auto rw = sparse_logits.row(0);
              next_tok = sample_shortlist_span(
                  std::span<const int32_t>(rw.ids, static_cast<size_t>(rw.count)),
                  std::span<const float>(rw.logits, static_cast<size_t>(rw.count)),
                  job.req.sampling, job.rng);
            } else if (job.need_sample) {
              next_tok = sample_logits_span(all_logits, job.req.sampling, job.rng);
            }
            const bool finished = accept_generated_token(sid, next_tok);
            job.carry_state.clear();
            job.verify_carry.clear();
            if (settle_b4 && !finished) {
              job.b4_costs.settle_split(1, 1, d_ms, std::max(0.001, v_ms));
            }
          };

          if (need_b4 && !job.b4_costs.permit()) {
            run_plain_step(0.0, !job.b4_costs.retired);
            handled_step = true;
          } else if (rem_ctx >= ss_cfg.block_size && rem_gen >= 2 &&
                     ss_cfg.block_size <= opts_.max_batch && eff_verify >= 2 && cfg_block >= 2) {
            kps::keel::solospec::VellumTreePlan plan{};
            const uint64_t hedge_seed =
                job.sampling_seed ^
                (static_cast<uint64_t>(base_pos) * 0xd6e8feb86659fd93ULL);
            bool used_carried = false;
            double d_ms = 0.0;
            const bool want_sparse_ss = can_use_sparse_solospec_verify(
                engine_, job.constraint.active() ? &job.constraint : nullptr, job.req.sampling);
            const uint64_t ds_before = job.entropy_gate.downshifts;
            const bool have_plan = prepare_solospec_step_plan(
                engine_, sid, job.cur_tok, base_pos, cfg_block, eff_verify,
                opts_.solospec_tree, opts_.ink_tree_mass, ss_cfg, litetree_,
                job.req.sampling, hedge_seed, need_b4 ? &job.b4_costs : nullptr,
                /*allow_evict=*/true, job.carry_state, job.verify_carry,
                draft_logits, draft_hidden, plan, used_carried, d_ms, gerr,
                &draft_sparse, want_sparse_ss, &job.entropy_gate);
            if (job.entropy_gate.downshifts > ds_before) {
              total_entropy_gate_downshifts_.fetch_add(
                  job.entropy_gate.downshifts - ds_before, std::memory_order_relaxed);
            }
            if (!gerr.empty()) {
              fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
              handled_step = true;
            } else if (!have_plan) {
              run_plain_step(d_ms, need_b4);
              handled_step = true;
            } else {
              if (used_carried) {
                total_solospec_carry_hits_.fetch_add(1u, std::memory_order_relaxed);
              }
              const bool want_carry_rows =
                  solospec_carry_active(opts_, engine_) &&
                  (!need_b4 || job.b4_costs.permit()) &&
                  (rem_gen - plan.n_nodes >= 2);
              const bool can_gpu_fused =
                  want_sparse_ss && !want_carry_rows && !job.constraint.active() &&
                  job.req.stop_seqs.empty() && job.req.offered_tool_names.empty() &&
                  engine_.gpu_fused_verify_available() &&
                  (job.req.sampling.temperature <= 1e-6 ||
                   (job.req.sampling.top_k > 0 && job.req.sampling.top_k <= 256));
              if (can_gpu_fused) {
                const bool use_tree64 =
                    opts_.coupled_gumbel && engine_.has_tree64_gpu_kernels();
                int32_t out_n_sampled = 0;
                int32_t out_n_accepted = 0;
                int32_t out_keep_count = 1;
                std::array<int32_t, kps::keel::muse_tree::kMuseMaxTreeNodes> out_emitted{};
                bool vok = false;
                bool is_greedy_step = (job.req.sampling.temperature <= 1e-6);
                const auto tv0 = std::chrono::steady_clock::now();
                if (use_tree64) {
                  const auto plan64 = kps::keel::muse_tree::MuseTreePlan::from_vellum_plan(plan);
                  kps::keel::muse_tree::MuseTreeVerifySampling sv64{};
                  sv64.eos_token_id = engine_.arch().eos_token_id;
                  sv64.eot_token_id = engine_.arch().eot_token_id;
                  sv64.max_accept = spec_max_accept_for(job, plan64.n_nodes);
                  sv64.carry_top_k = 0;
                  sv64.temperature = static_cast<float>(job.req.sampling.temperature);
                  sv64.top_p = static_cast<float>(job.req.sampling.top_p);
                  sv64.min_p = static_cast<float>(job.req.sampling.min_p);
                  sv64.top_k = job.req.sampling.top_k;
                  sv64.greedy = is_greedy_step;
                  sv64.coupled_gumbel = true;
                  sv64.gumbel_seed = job.sampling_seed;
                  kps::keel::muse_tree::MuseTreeVerifySummary sum64{};
                  const auto before = lanes_before(engine_, {sid});
                  vok = engine_.forward_tree_verify64_and_compact_coupled(sid, plan64, sv64, sum64, gerr);
                  while (!vok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
                    vok = engine_.forward_tree_verify64_and_compact_coupled(sid, plan64, sv64, sum64, gerr);
                  }
                  if (vok) {
                    out_n_sampled = sum64.n_sampled;
                    out_n_accepted = sum64.n_accepted;
                    out_keep_count = sum64.keep_count;
                    for (int32_t i = 0; i < sum64.n_sampled && i < kps::keel::muse_tree::kMuseMaxTreeNodes; ++i) {
                      out_emitted[static_cast<size_t>(i)] = sum64.emitted_tokens[i];
                    }
                  }
                } else {
                  kps::keel::MuseGlimmerEngine::SparseVerifySampling svs{};
                  svs.eos_token_id = engine_.arch().eos_token_id;
                  svs.eot_token_id = engine_.arch().eot_token_id;
                  svs.max_accept = spec_max_accept_for(job, kps::keel::solospec::kMaxTreeNodes);
                  svs.carry_top_k = 0;
                  svs.temperature = static_cast<float>(job.req.sampling.temperature);
                  svs.top_p = static_cast<float>(job.req.sampling.top_p);
                  svs.min_p = static_cast<float>(job.req.sampling.min_p);
                  svs.top_k = job.req.sampling.top_k;
                  svs.greedy = is_greedy_step;
                  if (!svs.greedy) {
                    std::mt19937_64 rng_copy = job.rng;
                    for (int32_t d = 0; d < svs.max_accept; ++d) {
                      svs.pre_u[d] = static_cast<float>(std::generate_canonical<double, 53>(rng_copy));
                    }
                  }
                  kps::keel::MuseGlimmerEngine::SparseVerifySummary sum{};
                  const auto before = lanes_before(engine_, {sid});
                  vok = engine_.forward_tree_verify_and_compact_sparse(sid, plan, svs, sum, gerr);
                  while (!vok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
                    vok = engine_.forward_tree_verify_and_compact_sparse(sid, plan, svs, sum, gerr);
                  }
                  if (vok) {
                    if (!svs.greedy && sum.n_sampled > 0) {
                      job.rng.discard(static_cast<unsigned long long>(sum.n_sampled));
                    }
                    out_n_sampled = sum.n_sampled;
                    out_n_accepted = sum.n_accepted;
                    out_keep_count = sum.keep_count;
                    for (int32_t i = 0; i < sum.n_sampled && i < kps::keel::solospec::kMaxTreeNodes; ++i) {
                      out_emitted[static_cast<size_t>(i)] = sum.emitted_tokens[i];
                    }
                  }
                }
                const double v_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tv0).count();
                if (!vok) {
                  fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
                } else {
                  bool finished = false;
                  for (int32_t i = 0; i < out_n_sampled; ++i) {
                    finished = accept_generated_token(sid, out_emitted[static_cast<size_t>(i)]);
                    if (finished) break;
                  }
                  job.verify_carry.clear();
                  job.carry_state.clear();
                  const int32_t n_proposed = plan.n_nodes - 1;
                  total_draft_proposed_.fetch_add(static_cast<uint64_t>(n_proposed), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(static_cast<uint64_t>(out_n_accepted), std::memory_order_relaxed);
                  job.entropy_gate.settle(out_n_accepted, n_proposed);
                  if (need_b4 && !finished) {
                    if (used_carried) {
                      job.b4_costs.settle_carried(plan.n_nodes, out_keep_count, std::max(0.001, v_ms));
                    } else {
                      job.b4_costs.settle_split(plan.n_nodes, out_keep_count, d_ms, std::max(0.001, v_ms));
                    }
                  }
                }
                handled_step = true;
              } else {
                double v_ms = 0.0;
                bool ver_used_sparse = false;
                const bool vok = forward_solospec_verify_with_carry_or_evict(
                    engine_, sid, plan, want_carry_rows, cfg_block, opts_.solospec_carry_budget,
                    opts_.max_batch, opts_.ctx, ss_cfg, /*allow_evict=*/true,
                    verify_carry_spec_, verify_carry_groups_, all_logits, v_ms, gerr,
                    &sparse_logits, want_sparse_ss, &ver_used_sparse);
                if (!vok) {
                  fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
                } else {
                  std::array<int32_t, kps::keel::solospec::kMaxTreeNodes> accepted_path{};
                  int32_t keep_count = 0;
                  int32_t n_accepted = 0;
                  int32_t last_node = 0;
                  bool finished = false;
                  auto commit_fn = [&](int32_t tok_id) {
                    finished = accept_generated_token(sid, tok_id);
                    return finished;
                  };
                  if (ver_used_sparse) {
                    walk_solospec_tree_verify_sparse(
                        plan, sparse_logits, job.req.sampling, job.rng, commit_fn,
                        accepted_path, keep_count, n_accepted, last_node);
                  } else {
                    walk_solospec_tree_verify(
                        plan, all_logits, V,
                        job.constraint.active() ? &job.constraint : nullptr,
                        job.req.sampling, job.rng, tok_, commit_fn,
                        accepted_path, keep_count, n_accepted, last_node);
                  }
                  (void)update_solospec_verify_carry_after_walk(
                      plan, last_node, verify_carry_groups_,
                      all_logits, V, finished, ss_cfg, job.carry_state, job.verify_carry,
                      ver_used_sparse ? &sparse_logits : nullptr);
                  const int32_t n_proposed = plan.n_nodes - 1;
                  total_draft_proposed_.fetch_add(static_cast<uint64_t>(n_proposed), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);
                  job.entropy_gate.settle(n_accepted, n_proposed);
                  if (need_b4 && !finished) {
                    if (used_carried) {
                      job.b4_costs.settle_carried(plan.n_nodes, keep_count, std::max(0.001, v_ms));
                    } else {
                      job.b4_costs.settle_split(plan.n_nodes, keep_count, d_ms, std::max(0.001, v_ms));
                    }
                  }
                  if (!engine_.compact_tree_kv(
                          sid, plan,
                          std::span<const int32_t>(accepted_path.data(), static_cast<size_t>(keep_count)),
                          gerr)) {
                    page_is_out_of_step(sid, finished, gerr);
                  }
                }
                handled_step = true;
              }
            }
          }
        }

        // 3. DFlash-2 (GPU 63/64-node Coupled Gumbel-Max tree or linear legacy) or single-slot decode fallback.
        if (!handled_step && engine_.slot_dflash2_synced(sid)) {
          const bool can_df_tree =
              opts_.dflash_tree_max_nodes() > 0 &&
              engine_.has_dflash2_gpu_tree() && tree_eligible;
          if (can_df_tree) {
            const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid);
            const int32_t rem_gen = job.req.max_tokens - job.n_gen;
            const int32_t eff_vb = (opts_.verify_bucket == 0 && engine_.pp_active())
                ? kps::keel::muse_pp::effective_pp_dflash2_verify_bucket(
                      1, engine_.pp_stage_count(), effective_verify_bucket(), opts_.dflash_draft_block)
                : opts_.verify_bucket;
            int32_t tree_nodes_cfg = opts_.dflash_tree_max_nodes();
            if (opts_.dflash_tree_auto()) {
              const bool in_structured = (job.channel_phase.load(std::memory_order_relaxed) == 2u);
              tree_nodes_cfg = job.df_hyst.select_nodes(engine_.slot_pos(sid), in_structured);
            }
            const int32_t cap_n = (eff_vb > 0)
                ? std::min(tree_nodes_cfg, eff_vb)
                : tree_nodes_cfg;
            const int32_t max_n = std::min<int32_t>({cap_n, 64, rem_ctx});
            if (max_n >= 2 && rem_gen >= 1) {
              kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq dr{};
              dr.slot_id = sid;
              dr.anchor_tok = job.cur_tok;
              dr.max_nodes = max_n;
              dr.max_accept = spec_max_accept_for(job, 64);
              dr.gumbel_seed = job.sampling_seed;
              populate_dflash2_seed_spine(job, dr.max_nodes, dr.max_accept, dr);
              auto sv = make_tree_verify_sampling(job, dr.max_accept, opts_.coupled_gumbel);
              if (!sv.greedy && !sv.coupled_gumbel) {
                std::mt19937_64 rng_copy = job.rng;
                for (int32_t d = 0; d < sv.max_accept; ++d) {
                  sv.pre_u[static_cast<size_t>(d)] =
                      static_cast<float>(std::generate_canonical<double, 53>(rng_copy));
                }
              }
              dr.has_sampling = true;
              dr.sampling = sv;
              std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> outs;
              const auto before = lanes_before(engine_, {sid});
              bool ok = engine_.dflash2_tree_decode_batch(
                  std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>(&dr, 1),
                  sv, outs, gerr);
              while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
                ok = engine_.dflash2_tree_decode_batch(
                    std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>(&dr, 1),
                    sv, outs, gerr);
              }
              if (!ok) {
                fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
              } else {
                const auto& sr = outs[0];
                if (!sv.greedy && !sv.coupled_gumbel && !sr.committed_tokens.empty()) {
                  job.rng.discard(static_cast<unsigned long long>(sr.committed_tokens.size()));
                }
                total_draft_proposed_.fetch_add(static_cast<uint64_t>(std::max(0, sr.n_nodes - 1)), std::memory_order_relaxed);
                total_draft_accepted_.fetch_add(static_cast<uint64_t>(sr.n_accepted), std::memory_order_relaxed);
                observe_dflash2_tree_step(job, dr.seed_spine_len, sr.n_accepted, sr.keep_count);
                accept_drafted(sid, sr.committed_tokens, sr.keep_count);
              }
              handled_step = true;
            }
          }
          if (!handled_step && !job.need_logits && job.req.sampling.temperature <= 1e-6) {
            kps::keel::MuseGlimmerEngine::DFlash2StepResult sr{};
            const auto before = lanes_before(engine_, {sid});
            bool ok = engine_.dflash2_decode_step(sid, job.cur_tok, opts_.dflash_draft, sr, gerr);
            while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
              ok = engine_.dflash2_decode_step(sid, job.cur_tok, opts_.dflash_draft, sr, gerr);
            }
            if (!ok) {
              fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
            } else {
              total_draft_proposed_.fetch_add(static_cast<uint64_t>(sr.n_drafted), std::memory_order_relaxed);
              total_draft_accepted_.fetch_add(static_cast<uint64_t>(sr.n_accepted), std::memory_order_relaxed);
              accept_drafted(sid, sr.committed_tokens, static_cast<int32_t>(sr.committed_tokens.size()));
            }
            handled_step = true;
          }
        }
        if (!handled_step) {
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead plain_guard(engine_, job_needs_exact_lm_head(job));
          const int32_t one[1] = {job.cur_tok};
          int32_t next_tok = 0;
          all_logits.clear();
          sparse_logits.clear();
          bool used_sparse = false;
          const bool want_sparse = job.need_sample && !job.constraint.active() &&
                                   !job_needs_exact_lm_head(job) && engine_.lm_head_shortlist_active();
          auto run_one = [&]() {
            return want_sparse
                       ? engine_.prefill_slot_sparse(sid, one, next_tok, sparse_logits, &all_logits, used_sparse, gerr)
                       : engine_.prefill_slot(sid, one, next_tok, job.need_logits ? &all_logits : nullptr, gerr);
          };
          const auto before = lanes_before(engine_, {sid});
          bool ok = run_one();
          while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
            ok = run_one();
          }
          if (!ok) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
          } else {
            if (job.constraint.active()) {
              next_tok = job.constraint.sample_next(all_logits, job.req.sampling, job.rng, tok_);
            } else if (used_sparse) {
              const auto rw = sparse_logits.row(0);
              next_tok = sample_shortlist_span(
                  std::span<const int32_t>(rw.ids, static_cast<size_t>(rw.count)),
                  std::span<const float>(rw.logits, static_cast<size_t>(rw.count)),
                  job.req.sampling, job.rng);
            } else if (job.need_sample) {
              next_tok = sample_logits_span(all_logits, job.req.sampling, job.rng);
            }
            if (!cancel_slot_job_if_requested(sid)) {
              (void)accept_generated_token(sid, next_tok);
            }
          }
        }
        (void)cancel_slot_job_if_requested(sid);
        if (!job_ptr->failed && !job_ptr->is_cancelled()) {
          step_b = 1;
          step_toks_per_slot = static_cast<double>(std::max(1, job_ptr->n_gen - prev_gen));
        }
      } else {
        const size_t wave_size = active_sids.size();
        size_t B = wave_size;
        size_t tree_ran = 0;
        bool mixed_tree = false;
        bool handled_batch = false;
        DFlashFallback fallback;
        // Room is held before a step runs: idle walks leave first, longest idle first, and only when none is left does the
        // newest caller get a 507, so the others keep their pages and their words.
        const auto oldest_first = [&](std::vector<int32_t> sids) {
          std::stable_sort(sids.begin(), sids.end(), [&](int32_t a, int32_t b) {
            return slots_[static_cast<size_t>(a)].job->req_seq < slots_[static_cast<size_t>(b)].job->req_seq;
          });
          return sids;
        };
        const auto evict_idle = [&]() { return engine_.evict_lru_slot(-1); };
        std::string room_err;
        const auto reserve_rows = [&](int32_t sid, int32_t rows, std::span<const int32_t> peers) {
          room_err.clear();
          if (engine_.reserve_slot_kv_for_step(sid, rows, peers, room_err)) return kps::keel::muse_kv::Room::Held;
          return is_oom_error(room_err) ? kps::keel::muse_kv::Room::Short : kps::keel::muse_kv::Room::Broken;
        };
        auto prune_wave_oom_slots = [&](std::vector<int32_t>& sids, int32_t extra_tokens) {
          std::vector<int32_t> live = oldest_first(sids);
          kps::keel::muse_kv::hold_room_or_newest_pays(
              live, [&](int32_t sid) { return reserve_rows(sid, extra_tokens, live); }, evict_idle,
              [&](int32_t sid, kps::keel::muse_kv::Room why) {
                const bool oom = why == kps::keel::muse_kv::Room::Short;
                fail_slot_job(sid, oom ? 507 : 503, room_err);
                if (oom) engine_.reset_slot(sid);
              });
          std::erase_if(sids, [&](int32_t sid) { return std::find(live.begin(), live.end(), sid) == live.end(); });
        };
        auto run_batched_linear_verify = [&](
            const std::vector<std::vector<int32_t>>& prop_toks,
            const std::vector<int32_t>& ink_proposed,
            int32_t k_slot_cap,
            bool any_exact_b,
            bool any_need_sample_b,
            bool any_constraint_b) {
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(engine_, any_exact_b);
          std::vector<kps::keel::MuseGlimmerEngine::BatchedLinearVerifySlot> ver_reqs(B);
          std::vector<int32_t> base_pos_b(B, 0);
          std::vector<int32_t> row_off_b(B, 0);
          int32_t total_ver_rows = 0;
          for (size_t b = 0; b < B; ++b) {
            base_pos_b[b] = engine_.slot_pos(active_sids[b]);
            row_off_b[b] = total_ver_rows;
            ver_reqs[b] = {active_sids[b], prop_toks[b]};
            total_ver_rows += static_cast<int32_t>(prop_toks[b].size());
          }
          const bool use_greedy = (!any_need_sample_b && !any_constraint_b);
          const bool want_sp_ver = (!use_greedy && !any_exact_b && engine_.lm_head_shortlist_active() &&
                                    total_ver_rows <= engine_.lm_head_shortlist_max_sparse_rows());
          out_argmax.clear();
          all_logits.clear();
          sparse_logits.clear();
          bool ver_sparse = false;
          auto run_ver = [&]() {
            if (use_greedy) {
              return engine_.forward_linear_verify_batch(
                  ver_reqs, nullptr, nullptr, ver_sparse, &out_argmax, gerr);
            }
            return engine_.forward_linear_verify_batch(
                ver_reqs, &all_logits, want_sp_ver ? &sparse_logits : nullptr,
                ver_sparse, nullptr, gerr);
          };
          const auto before = lanes_before(engine_, active_sids);
          bool vok = run_ver();
          while (!vok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(-1)) {
            vok = run_ver();
          }
          if (!vok) {
            const int status = is_oom_error(gerr) ? 507 : 503;
            for (int32_t sid : active_sids) fail_slot_job(sid, status, gerr);
          } else {
            int32_t total_toks_acc = 0;
            for (size_t b = 0; b < B; ++b) {
              const int32_t sid = active_sids[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              const int32_t ro = row_off_b[b];
              const int32_t L = static_cast<int32_t>(prop_toks[b].size());
              std::vector<int32_t> acc_toks;
              int32_t n_acc_drafts = 0;
              bool finished = false;
              auto commit_fn = [&](int32_t tid) {
                finished = accept_generated_token(sid, tid);
                return finished;
              };
              if (use_greedy) {
                walk_linear_verify_impl(
                    prop_toks[b],
                    [&](int32_t i) { return out_argmax[static_cast<size_t>(ro + i)]; },
                    commit_fn, acc_toks, n_acc_drafts);
              } else if (ver_sparse) {
                walk_linear_verify_impl(
                    prop_toks[b],
                    [&](int32_t i) {
                      const auto rw = sparse_logits.row(ro + i);
                      const int32_t cnt = std::max(0, std::min(rw.count, sparse_logits.id_stride));
                      return sample_shortlist_span(
                          std::span<const int32_t>(rw.ids, static_cast<size_t>(cnt)),
                          std::span<const float>(rw.logits, static_cast<size_t>(cnt)),
                          job.req.sampling, job.rng);
                    },
                    commit_fn, acc_toks, n_acc_drafts);
              } else {
                walk_linear_verify_impl(
                    prop_toks[b],
                    [&](int32_t i) {
                      const std::span<float> row_lg(
                          all_logits.data() + static_cast<size_t>(ro + i) * static_cast<size_t>(V),
                          static_cast<size_t>(V));
                      return job.constraint.active()
                          ? job.constraint.sample_next(row_lg, job.req.sampling, job.rng, tok_)
                          : sample_logits_span(row_lg, job.req.sampling, job.rng);
                    },
                    commit_fn, acc_toks, n_acc_drafts);
              }
              const int32_t n_prop = (ink_proposed[b] > 0) ? ink_proposed[b] : (L - 1);
              if (ink_proposed[b] > 0) {
                job.prompt_index.settle(n_acc_drafts, ink_proposed[b], job.n_gen, k_slot_cap);
                total_inkwell_hits_.fetch_add(static_cast<uint64_t>(n_acc_drafts), std::memory_order_relaxed);
              }
              total_draft_proposed_.fetch_add(static_cast<uint64_t>(n_prop), std::memory_order_relaxed);
              total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_acc_drafts), std::memory_order_relaxed);
              total_toks_acc += static_cast<int32_t>(acc_toks.size());
              if (!engine_.commit_linear_verify(sid, base_pos_b[b], L, acc_toks, gerr)) {
                page_is_out_of_step(sid, finished, gerr);
              }
              (void)cancel_slot_job_if_requested(sid);
            }
            step_b = static_cast<int32_t>(B);
            step_toks_per_slot = std::max(
                1.0, static_cast<double>(total_toks_acc) / static_cast<double>(B));
            step_is_speculative = true;
          }
          handled_batch = true;
        };

        // 3a. Batched Inkwell prompt-span reuse beside DFlash-2 when every active slot has a prompt hit.
        if (!handled_batch && opts_.ink_prompt_reuse && engine_.has_dflash2() && B >= 2) {
          const int32_t k_ink = std::min<int32_t>({
              opts_.ink_prompt_max_verify,
              kps::keel::MuseGlimmerEngine::kMaxGraphTokens / static_cast<int32_t>(B),
              opts_.max_batch / static_cast<int32_t>(B),
              engine_.max_logit_rows() / static_cast<int32_t>(B)});
          if (k_ink >= 4) {
            prune_wave_oom_slots(active_sids, k_ink);
            B = active_sids.size();
            if (B == 0) handled_batch = true;
          }
          if (!handled_batch && k_ink >= 4 && B >= 2) {
            std::vector<std::vector<int32_t>> prop_toks(B);
            std::vector<int32_t> ink_proposed(B, 0);
            bool all_hit = true;
            bool any_exact_b = false;
            bool any_need_sample_b = false;
            bool any_constraint_b = false;
            for (size_t b = 0; b < B; ++b) {
              const int32_t sid = active_sids[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid) - 1;
              const int32_t rem_gen = job.req.max_tokens - job.n_gen;
              const int32_t rem = std::min(rem_ctx, rem_gen);
              const int32_t ip = (rem >= 3)
                  ? job.prompt_index.propose_linear(job.ptoks, job.history, rem, prop_toks[b], k_ink)
                  : 0;
              if (ip <= 0 || static_cast<int32_t>(prop_toks[b].size()) < 2 ||
                  static_cast<int32_t>(prop_toks[b].size()) > k_ink) {
                all_hit = false;
                break;
              }
              ink_proposed[b] = ip;
              if (job_needs_exact_lm_head(job)) any_exact_b = true;
              if (job.need_sample) any_need_sample_b = true;
              if (job.constraint.active()) any_constraint_b = true;
            }
            if (all_hit) {
              for (size_t b = 0; b < B; ++b) {
                auto& job = *slots_[static_cast<size_t>(active_sids[b])].job;
                job.carry_state.clear();
                job.verify_carry.clear();
              }
              run_batched_linear_verify(
                  prop_toks, ink_proposed, k_ink, any_exact_b, any_need_sample_b, any_constraint_b);
            }
          }
        }

        // 3b. Batched GPU Coupled Gumbel-Max tree verify (SoloSpec C=2..8, or DFlash-2 C=2..64 single-GPU / C=2..96 pipelined PP cohorts!).
        const bool try_ss_tree_batch =
            !handled_batch && engine_.has_solospec_gpu_tree() && opts_.solospec_tree && opts_.solospec_tree_nodes > 0 &&
            (opts_.solospec_litetree_path.empty() || engine_.has_solospec_litetree_gpu()) &&
            !opts_.solospec_adaptive_b4 && !opts_.solospec_entropy_gate &&
            B >= 2 && B <= 8 && opts_.coupled_gumbel &&
            (static_cast<int32_t>(B) * engine_.solospec_config().block_size <= engine_.lm_head_shortlist_max_sparse_rows());
        const size_t df_max_wave = engine_.pp_active()
            ? std::min<size_t>(MuseTreeWave::kMaxWaveSlots,
                               static_cast<size_t>(engine_.pp_stage_count()) *
                                   static_cast<size_t>(kps::keel::muse_pp::kMaxPpTreeStreams))
            : static_cast<size_t>(kps::keel::muse_tree::kMuseMaxTreeStreams);
        const bool try_df_tree_batch =
            !handled_batch && !try_ss_tree_batch && engine_.has_dflash2_gpu_tree() && opts_.dflash_tree_max_nodes() > 0 &&
            (B >= 2 || reads_waiting) && B <= df_max_wave && opts_.coupled_gumbel;
        bool df_tree_wave_allowed = false;
        if (try_ss_tree_batch || try_df_tree_batch) {
          int32_t tree_cap = try_ss_tree_batch ? opts_.solospec_tree_nodes : opts_.dflash_tree_max_nodes();
          const int32_t tgt_bucket = effective_verify_bucket();
          const bool use_pp_df_cohorts = try_df_tree_batch && engine_.pp_active();
          int32_t per_stream_nodes = 0;
          if (use_pp_df_cohorts) {
            const auto pp_plan = kps::keel::muse_pp::plan_pp_dflash2_ring(
                static_cast<int32_t>(B), engine_.pp_stage_count(), tree_cap, tgt_bucket, opts_.dflash_draft_block,
                engine_.pp_ring_groups(), kps::keel::muse_pp::kMaxPpTreeStreams);
            per_stream_nodes = pp_plan.per_stream_nodes;
          } else {
            const auto layout = kps::keel::muse_tree::plan_batched_tree_layout(
                static_cast<int32_t>(B), tree_cap, tgt_bucket);
            per_stream_nodes = layout.per_stream_nodes;
          }
          // Dense-30B 2-bucket (32 <-> 16) hysteresis on --dflash-tree-nodes auto at C=1..2
          // when per_stream_nodes would otherwise be 32.
          if (try_df_tree_batch && opts_.dflash_tree_auto() && per_stream_nodes == 32 && B <= 2u) {
            int32_t hyst_cap = 32;
            for (size_t b = 0; b < B; ++b) {
              const int32_t sid = active_sids[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              const bool in_structured = (job.channel_phase.load(std::memory_order_relaxed) == 2u);
              hyst_cap = std::min(hyst_cap, job.df_hyst.select_nodes(engine_.slot_pos(sid), in_structured));
            }
            if (hyst_cap < 32) {
              tree_cap = hyst_cap;
              per_stream_nodes = hyst_cap;
            }
          }
          const int32_t min_per_stream = try_ss_tree_batch ? 8 : 2;
          const auto spec_crossover = kps::keel::muse_pp::evaluate_dflash2_spec_crossover(
              static_cast<int32_t>(B), per_stream_nodes, engine_.pp_active(),
              {opts_.spec_min_verify_nodes, opts_.pp_spec_max_conc},
              engine_.pp_stage_count());
          const bool df_crossover_allows = try_ss_tree_batch || spec_crossover.allow_tree_spec;
          if (try_df_tree_batch && !df_crossover_allows) {
            spec_ar_crossover_steps_.fetch_add(1, std::memory_order_relaxed);
          }
          df_tree_wave_allowed = try_df_tree_batch && df_crossover_allows && per_stream_nodes >= min_per_stream;
          const int32_t draft_width = try_ss_tree_batch ? engine_.solospec_config().block_size : 0;
          const int32_t need_span = std::max(draft_width, per_stream_nodes);
          const int32_t fit_span = df_crossover_allows ? need_span : 1;
          // Keep the original per-stream row budget even when the cohort shrinks:
          // removing a peer must not silently widen verification or overrun context.
          // When adaptive crossover routes a DFlash-2 wave to batched AR, still observe
          // `fallback` under --dflash-resume-sampled so sampled waves keep DFlash-2 KV
          // locked to `s.pos` and resume tree drafting immediately when concurrency drops.
          std::array<const SamplingConfig*, MuseTreeWave::kMaxWaveSlots> eligible{};
          const bool run_elig_scan =
              (df_crossover_allows && per_stream_nodes >= min_per_stream) ||
              (try_df_tree_batch && opts_.dflash_resume_sampled);
          for (size_t b = 0; run_elig_scan && b < B; ++b) {
            const int32_t sid = active_sids[b];
            const auto& job = *slots_[static_cast<size_t>(sid)].job;
            const bool fits = (try_ss_tree_batch ? !job.constraint.active() : engine_.slot_dflash2_synced(sid)) &&
                              tools_may_draft(job) && tree_job_fits(job, sampling_needs_exact_head(job)) &&
                              opts_.ctx - engine_.slot_pos(sid) >= fit_span;
            if (df_crossover_allows && per_stream_nodes >= min_per_stream &&
                fits && job.constraint.may_draft()) {
              eligible[b] = &job.req.sampling;
            }
            if (try_df_tree_batch && opts_.dflash_resume_sampled) fallback.observe(job, fits);
          }
          const bool allow_heterogeneous_sampling = opts_.coupled_gumbel && !try_ss_tree_batch;
          const auto wave = plan_muse_tree_wave(active_sids,
              std::span<const SamplingConfig* const>(eligible.data(), B),
              opts_.mixed_tree, allow_heterogeneous_sampling);
          const int32_t streams = static_cast<int32_t>(wave.n_tree);
          if (streams > 0 && (!try_ss_tree_batch || kps::keel::MuseSoftDraftScratch::fits_tree(
                  streams * draft_width, streams * per_stream_nodes,
                  opts_.max_batch, engine_.lm_head_shortlist_max_sparse_rows()))) {
            std::vector<int32_t> tree_sids(wave.tree.begin(), wave.tree.begin() + static_cast<ptrdiff_t>(wave.n_tree));
            // A ring runs many rounds before it comes back here, and nothing inside it can make room: a card that ran
            // short there failed every caller in it while idle walks stayed. So the room for its rounds is held first,
            // and it runs no further than it holds. A full run of rounds costs no idle walk; a shorter one may.
            int32_t ring_rounds_held = 1;
            // Guests change how many share a group, and with it how wide a caller's tree is.
            const bool guests_may_come = use_pp_df_cohorts && wave.n_plain == 0 && engine_.pp_ring_takes_guests();
            const int32_t ring_span = guests_may_come ? std::max(need_span, tree_cap) : need_span;
            if (use_pp_df_cohorts) {
              const std::vector<int32_t> callers = oldest_first(tree_sids);
              const auto hold_rounds = [&](int32_t rounds, bool may_evict) {
                return kps::keel::muse_kv::try_hold_room(callers, may_evict, [&](int32_t sid) {
                  const auto& job = *slots_[static_cast<size_t>(sid)].job;
                  return reserve_rows(sid, kps::keel::muse_pp::ring_rows_to_hold(
                      rounds, ring_span, job.req.max_tokens - job.n_gen, opts_.ctx - engine_.slot_pos(sid)), active_sids);
                }, evict_idle);
              };
              if (hold_rounds(pp_ring_max_rounds(), false)) ring_rounds_held = pp_ring_max_rounds();
              else if (hold_rounds(32, true)) ring_rounds_held = 32;
              else if (hold_rounds(4, true)) ring_rounds_held = 4;
            }
            prune_wave_oom_slots(tree_sids, need_span);
            if (tree_sids.size() != wave.n_tree) {
              std::vector<int32_t> rebuilt;
              rebuilt.reserve(active_sids.size());
              for (int32_t sid : active_sids) {
                if (slots_[static_cast<size_t>(sid)].job) rebuilt.push_back(sid);
              }
              active_sids.swap(rebuilt);
              B = active_sids.size();
              if (tree_sids.empty()) {
                handled_batch = active_sids.empty();
              }
            }
            if (!tree_sids.empty()) {
            const int32_t ring_nodes = guests_may_come ? ring_span : per_stream_nodes;
            const SamplingConfig s0 = slots_[static_cast<size_t>(tree_sids[0])].job->req.sampling;
            std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq> tree_reqs(tree_sids.size());
            int32_t max_acc_all = 0;
            for (size_t b = 0; b < tree_sids.size(); ++b) {
              const int32_t sid = tree_sids[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              job.carry_state.clear();
              job.verify_carry.clear();
              tree_reqs[b].slot_id = sid;
              tree_reqs[b].anchor_tok = job.cur_tok;
              tree_reqs[b].max_nodes = ring_nodes;
              tree_reqs[b].max_accept = spec_max_accept_for(job, ring_nodes);
              tree_reqs[b].gumbel_seed = job.sampling_seed;
              tree_reqs[b].has_sampling = true;
              tree_reqs[b].sampling = make_tree_verify_sampling(
                  job, tree_reqs[b].max_accept, /*coupled_gumbel=*/true);
              if (try_df_tree_batch) {
                populate_dflash2_seed_spine(job, tree_reqs[b].max_nodes, tree_reqs[b].max_accept, tree_reqs[b]);
              }
              max_acc_all = std::max(max_acc_all, tree_reqs[b].max_accept);
            }
            auto sv = tree_reqs[0].sampling;
            sv.max_accept = guests_may_come ? ring_nodes : max_acc_all;
            sv.gumbel_seed = 0ull;
            bool ok = false;
            int32_t total_toks_acc = 0;
            bool ring_recorded_gov = false;
            std::vector<RingRead> ring_reads;
            if (reads_waiting && use_pp_df_cohorts) {
              ring_missed_read_ = !collect_ring_reads(
                  static_cast<int32_t>(tree_sids.size()), per_stream_nodes, tgt_bucket, ring_reads);
            }
            if (use_pp_df_cohorts && (tree_sids.size() >= 2u || !ring_reads.empty())) {
              const auto has_admittable_pending_req = [&]() {
                bool stop_now = false;
                bool has_pending = false;
                {
                  std::lock_guard<std::mutex> lk(q_mu_);
                  stop_now = stop_;
                  has_pending = !pending_.empty();
                }
                return should_break_pp_ring_for_pending(
                    stop_now, has_pending, active_job_count(), effective_max_active_decode(),
                    has_idle_slot(), !kv_admission_blocked_);
              };
              const int32_t n_prefill_df = prefilling_job_count();
              const int32_t n_reads_left = n_prefill_df - static_cast<int32_t>(ring_reads.size());
              const bool with_guests = guests_may_come && n_reads_left <= 0;
              const int32_t df_ring_rounds = with_guests ? ring_rounds_held : std::min(ring_rounds_held,
                  (n_reads_left > 0)
                      ? (ring_reads.empty() && has_read_for_the_ring()
                             ? 1
                             : std::max<int32_t>(
                                   1,
                                   compute_pp_ring_rounds(
                                       /*is_warm_or_short=*/false,
                                       /*pp_active=*/true,
                                       n_prefill_df + pending_prefill_count(), engine_.cold_read_steps()) /
                                       4))
                      : (!ring_reads.empty() && wave.n_plain > 0)
                            ? 4  // callers outside the ring wait for it, so keep it short
                            : pp_ring_max_rounds());
              int64_t ring_toks = 0;
              int64_t ring_round_toks = 0;
              int32_t ring_c0_hits = 0;
              auto t_ring_round0 = std::chrono::steady_clock::now();
              std::vector<DeferredDraftRewind> deferred_rewinds;
              const auto df_ring_cb =
                  [&](size_t ci,
                      std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq> creqs,
                      std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> couts,
                      std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>& out_next,
                      bool& keep_going) -> bool {
                if (ci == 0u) {
                  if (ring_c0_hits > 0 && ring_round_toks > 0 && wave.n_plain == 0) {
                    const auto t_now = std::chrono::steady_clock::now();
                    const double round_ms = std::max(
                        0.001, std::chrono::duration<double, std::milli>(t_now - t_ring_round0).count());
                    int32_t q_waiting = 0;
                    {
                      std::lock_guard<std::mutex> lk(q_mu_);
                      q_waiting = static_cast<int32_t>(pending_.size());
                    }
                    const int32_t ring_b = with_guests ? std::max(1, decoding_job_count()) : static_cast<int32_t>(tree_sids.size());
                    const int32_t demand_now =
                        (prefilling_job_count() > 0) ? ring_b : (active_job_count() + q_waiting);
                    record_decode_step_tps(
                        ring_b,
                        std::max(1.0, static_cast<double>(ring_round_toks) / static_cast<double>(ring_b)),
                        round_ms,
                        demand_now,
                        /*is_speculative=*/true);
                    ring_recorded_gov = true;
                  }
                  t_ring_round0 = std::chrono::steady_clock::now();
                  ring_round_toks = 0;
                  ++ring_c0_hits;
                }
                bool cohort_alive = true;
                out_next.clear();
                out_next.reserve(creqs.size());
                for (size_t b = 0; b < creqs.size(); ++b) {
                  const int32_t sid = creqs[b].slot_id;
                  const auto& sr = couts[b];
                  total_draft_proposed_.fetch_add(
                      static_cast<uint64_t>(std::max(0, sr.n_nodes - 1)), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(
                      static_cast<uint64_t>(sr.n_accepted), std::memory_order_relaxed);
                  if (auto& sl_obs = slots_[static_cast<size_t>(sid)]; sl_obs.job) {
                    observe_dflash2_tree_step(*sl_obs.job, creqs[b].seed_spine_len, sr.n_accepted, sr.keep_count);
                  }
                  const size_t prev_deferred = deferred_rewinds.size();
                  const int32_t acc_now = accept_drafted(sid, sr.committed_tokens, sr.keep_count, &deferred_rewinds);
                  total_toks_acc += acc_now;
                  ring_round_toks += acc_now;
                  if (deferred_rewinds.size() > prev_deferred) {
                    // Only force an immediate full-ring drain if the rewound slot is STILL active
                    // (!finished); finished slots already delivered their HTTP response and their
                    // idle KV cursor will be rewound once the ring drains or admits new work.
                    if (!deferred_rewinds.back().finished) {
                      cohort_alive = false;
                    } else {
                      kv_admission_blocked_ = false;
                    }
                    continue;
                  }
                  if (cancel_slot_job_if_requested(sid)) {
                    kv_admission_blocked_ = false;
                    continue;
                  }
                  auto& sl = slots_[static_cast<size_t>(sid)];
                  if (!sl.job) {
                    kv_admission_blocked_ = false;  // his page is free: whoever waits for room may try again
                    continue;
                  }
                  auto& job = *sl.job;
                  const int32_t rem_gen = job.req.max_tokens - job.n_gen;
                  if (rem_gen <= 0) {
                    continue;
                  }
                  const bool still_ok =
                      engine_.slot_dflash2_synced(sid) &&
                      tools_may_draft(job) && tree_job_eligible(job, sampling_needs_exact_head(job)) &&
                      (opts_.ctx - engine_.slot_pos(sid) >= ring_nodes);
                  if (!still_ok) {
                    // Active unfinished job transitioned out of tree eligibility (e.g. tool schema):
                    // drain ring so it is not starved behind continuing tree cohorts.
                    cohort_alive = false;
                    continue;
                  }
                  kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq nr{};
                  nr.slot_id = sid;
                  nr.anchor_tok = job.cur_tok;
                  nr.max_nodes = ring_nodes;
                  nr.max_accept = std::min<int32_t>(rem_gen, ring_nodes);
                  nr.gumbel_seed = job.sampling_seed;
                  nr.has_sampling = true;
                  nr.sampling = make_tree_verify_sampling(job, nr.max_accept, /*coupled_gumbel=*/true);
                  populate_dflash2_seed_spine(job, nr.max_nodes, nr.max_accept, nr);
                  out_next.push_back(nr);
                }
                keep_going = cohort_alive && (with_guests || !has_admittable_pending_req());
                if (!keep_going) out_next.clear();
                return true;
              };
              std::vector<kps::keel::MuseGlimmerEngine::PpRingRead> riders;
              riders.reserve(ring_reads.size());  // callbacks keep pointers into it
              // Everyone who reads or read in this ring, in the order they came. The engine keeps pointers to the rides.
              struct Aboard {
                RingRead* rr;
                kps::keel::MuseGlimmerEngine::PpRingRead* ride;
              };
              std::deque<RingRead> boarded;
              std::vector<Aboard> aboard;
              bool read_landed = false;
              const auto book_when_read = [&](RingRead* rr, kps::keel::MuseGlimmerEngine::PpRingRead* ride) {
                if (rr->job->need_logits) ride->out_last_logits = &rr->logits;
                ride->on_read = [this, rr, ride, &read_landed](std::string& rerr) {
                  read_landed = true;
                  if (settle_ring_read(*rr, *ride, rerr)) return true;
                  rr->fault = rerr.empty() ? "a read could not be booked" : rerr;
                  return false;
                };
                aboard.push_back({rr, ride});
              };
              for (auto& rr : ring_reads) {
                riders.push_back(std::move(rr.ride));
                book_when_read(&rr, &riders.back());
              }
              const auto writes_here = [&](int32_t sid) {
                const auto& job = *slots_[static_cast<size_t>(sid)].job;
                return engine_.slot_dflash2_synced(sid) && tools_may_draft(job) &&
                       tree_job_eligible(job, sampling_needs_exact_head(job)) &&
                       (allow_heterogeneous_sampling || tree_sampling_compatible(job.req.sampling, s0)) &&
                       opts_.ctx - engine_.slot_pos(sid) >= ring_nodes;
              };
              const auto hold_his_rounds = [&](int32_t sid) {
                std::vector<int32_t> peers;
                for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
                  if (slots_[static_cast<size_t>(s)].job) peers.push_back(s);
                }
                return kps::keel::muse_kv::try_hold_room(std::vector<int32_t>{sid}, true, [&](int32_t w) {
                  const auto& job = *slots_[static_cast<size_t>(w)].job;
                  return reserve_rows(w, kps::keel::muse_pp::ring_rows_to_hold(
                      df_ring_rounds, ring_span, job.req.max_tokens - job.n_gen, opts_.ctx - engine_.slot_pos(w)), peers);
                }, evict_idle);
              };
              // The ring rests: every card is still and every page whose caller left is tidy. In this order: those who left
              // give their last rows back, those who have read start to write, those who waited are seated and read.
              std::string emptied_for = "its rounds";  // why this ring came to its end, for the profile
              const auto at_rest = [&](kps::keel::MuseGlimmerEngine::PpRingRest& out, std::string&) -> bool {
                read_landed = false;
                {
                  std::lock_guard<std::mutex> lk(q_mu_);
                  if (stop_) out.empty_the_ring = true, emptied_for = "stop";
                }
                std::erase_if(deferred_rewinds, [&](const DeferredDraftRewind& dr) {
                  if (dr.finished) (void)engine_.rewind_slot(dr.sid, dr.n);
                  return dr.finished;
                });
                for (auto& [rr, ride] : aboard) {
                  if (rr->settled) continue;
                  auto& sl = slots_[static_cast<size_t>(rr->sid)];
                  if (!rr->fault.empty()) {  // his alone: the others go on
                    rr->settled = true;
                    engine_.reset_slot(rr->sid);
                    if (sl.job == rr->job) fail_slot_job(rr->sid, 503, rr->fault);
                  } else if (rr->done) {
                    rr->settled = true;
                    engine_.save_prefix_after_ring_read(rr->sid);
                    if (sl.job != rr->job || cancel_slot_job_if_requested(rr->sid)) continue;
                    const bool may_write = writes_here(rr->sid);
                    if (!may_write || !hold_his_rounds(rr->sid)) {
                      out.empty_the_ring = true;
                      emptied_for = may_write ? "no room for a new writer's rounds" : "a new writer who cannot draft here";
                      continue;
                    }
                    auto& job = *rr->job;
                    job.carry_state.clear();
                    job.verify_carry.clear();
                    kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq w{};
                    w.slot_id = rr->sid;
                    w.anchor_tok = job.cur_tok;
                    w.max_nodes = ring_nodes;
                    w.max_accept = std::min<int32_t>(job.req.max_tokens - job.n_gen, ring_nodes);
                    w.gumbel_seed = job.sampling_seed;
                    w.has_sampling = true;
                    w.sampling = make_tree_verify_sampling(job, w.max_accept, /*coupled_gumbel=*/true);
                    populate_dflash2_seed_spine(job, w.max_nodes, w.max_accept, w);
                    out.writers.push_back(w);
                  } else if (rr->job->is_cancelled() && ride->issued == ride->completed) {  // none of his pieces is on its way
                    rr->settled = true;
                    std::string why;
                    if (!settle_ring_read(*rr, *ride, why)) engine_.reset_slot(rr->sid);
                    if (sl.job == rr->job) (void)cancel_slot_job_if_requested(rr->sid);
                  }
                }
                if (out.empty_the_ring) return true;
                if (has_admittable_pending_req()) {
                  double seat_ms = 0.0;
                  (void)bind_pending_jobs(seat_ms, /*ring_rests=*/true);
                  if (ring_must_empty_) out.empty_the_ring = true, emptied_for = "a seat that needs all cards";
                }
                std::vector<int32_t> fresh;
                for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
                  const auto& job = slots_[static_cast<size_t>(s)].job;
                  if (job && job->prefilling &&
                      std::none_of(aboard.begin(), aboard.end(), [&](const Aboard& a) { return a.rr->job == job; })) {
                    fresh.push_back(s);
                  }
                }
                std::sort(fresh.begin(), fresh.end(), [&](int32_t a, int32_t b) {
                  return slots_[static_cast<size_t>(a)].job->req_seq < slots_[static_cast<size_t>(b)].job->req_seq;
                });
                for (const int32_t sid : fresh) {
                  if (rides_in_ring(slots_[static_cast<size_t>(sid)].job->prefill_st.total_new)) {
                    auto& rr = boarded.emplace_back();
                    if (board_ring_read(sid, std::max(1, decoding_job_count()), per_stream_nodes, tgt_bucket, rr)) {
                      book_when_read(&rr, &rr.ride);
                      out.reads.push_back(&rr.ride);
                      continue;
                    }
                    boarded.pop_back();
                    emptied_for = "a read that could not board";
                  } else {
                    emptied_for = "a read too long to ride: " + std::to_string(slots_[static_cast<size_t>(sid)].job->prefill_st.total_new) + " tokens";
                  }
                  out.empty_the_ring = true;
                }
                return true;
              };
              const kps::keel::MuseGlimmerEngine::PpRingGuests guests{
                  [&]() { return read_landed || has_admittable_pending_req(); }, at_rest};
              const auto ring_from = std::chrono::steady_clock::now();
              ok = engine_.run_pp_dflash2_cohort_ring(
                  tree_reqs, sv, df_ring_rounds, tgt_bucket, df_ring_cb, ring_toks, gerr, riders, with_guests ? &guests : nullptr);
              if (kps::keel::MuseGlimmerEngine::pp_ring_prof()) {
                const auto now = std::chrono::steady_clock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                // Every read by its length: those that rode, and those that wait outside.
                std::string rode, waits;
                for (const auto& [rr, ride] : aboard) rode += " " + std::to_string(rr->job->prefill_st.total_new);
                for (const auto& sl : slots_) {
                  if (!sl.job || !sl.job->prefilling ||
                      std::any_of(aboard.begin(), aboard.end(), [&](const Aboard& a) { return a.rr->job == sl.job; })) {
                    continue;
                  }
                  waits += " " + std::to_string(sl.job->prefill_st.total_new) + "(" + std::to_string(sl.job->prefill_st.off) + " read)";
                }
                std::fprintf(stderr, "[ring] %.0f ms after the last one, ran %.0f ms with %zu writers, %zu reads aboard and %d not, guests %s, %d rounds; ended for %s | rode:%s | outside:%s\n",
                             ms(last_ring_end_, ring_from), ms(ring_from, now), tree_reqs.size(), aboard.size(), n_reads_left,
                             with_guests ? "welcome" : "shut out", df_ring_rounds,
                             decoding_job_count() == 0 ? "want of writers" : emptied_for.c_str(), rode.c_str(), waits.c_str());
                last_ring_end_ = now;
              }
              for (auto& [prr, ride] : aboard) {
                auto& rr = *prr;
                auto& sl = slots_[static_cast<size_t>(rr.sid)];
                if (!ok) {  // the engine cleared every slot of a ring that failed, read through or not
                  if (sl.job == rr.job) fail_slot_job(rr.sid, 503, gerr);
                  continue;
                }
                if (rr.settled) continue;
                std::string rerr = rr.fault;
                if (!rr.fault.empty() || (!rr.done && !settle_ring_read(rr, *ride, rerr))) {
                  if (sl.job == rr.job) fail_slot_job(rr.sid, 503, rerr);
                } else if (rr.done) {
                  engine_.save_prefix_after_ring_read(rr.sid);
                }
              }
              // Replay any non-zero draft rewinds ONLY after all PP worker threads have joined and
              // all non-tail KvTreeCompact64 RPCs have completed so stage positions stay coherent.
              if (ok) {
                for (const auto& dr : deferred_rewinds) {
                  if (!engine_.rewind_slot(dr.sid, dr.n)) page_is_out_of_step(dr.sid, dr.finished, kDraftOutOfStep);
                }
              }
              if (ok && ring_toks > 0 && n_prefill_df > 0) {
                decode_steps_since_prefill_ = kColdPrefillDecodeStride;
              }
            } else {
              std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> tree_outs;
              auto run_tree_b = [&]() {
                return try_ss_tree_batch
                    ? engine_.solospec_tree_decode_batch(tree_reqs, sv, tree_outs, gerr)
                    : engine_.dflash2_tree_decode_batch(tree_reqs, sv, tree_outs, gerr);
              };
              const auto before = lanes_before(engine_, tree_sids);
              ok = run_tree_b();
              while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(-1)) {
                ok = run_tree_b();
              }
              if (ok && tree_outs.size() != tree_sids.size()) {
                gerr = "GPU tree result count mismatch";
                ok = false;
              }
              if (ok) {
                for (size_t b = 0; b < tree_sids.size(); ++b) {
                  const int32_t sid = tree_sids[b];
                  const auto& sr = tree_outs[b];
                  total_draft_proposed_.fetch_add(static_cast<uint64_t>(std::max(0, sr.n_nodes - 1)), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(static_cast<uint64_t>(sr.n_accepted), std::memory_order_relaxed);
                  if (try_df_tree_batch) {
                    if (auto& sl_obs = slots_[static_cast<size_t>(sid)]; sl_obs.job) {
                      observe_dflash2_tree_step(*sl_obs.job, tree_reqs[b].seed_spine_len, sr.n_accepted, sr.keep_count);
                    }
                  }
                  total_toks_acc += accept_drafted(sid, sr.committed_tokens, sr.keep_count);
                  (void)cancel_slot_job_if_requested(sid);
                }
              }
            }
            if (ok) {
              if (wave.n_plain == 0 && !ring_recorded_gov) {
                step_b = static_cast<int32_t>(tree_sids.size());
                step_toks_per_slot = std::max(1.0, static_cast<double>(total_toks_acc) / static_cast<double>(tree_sids.size()));
                step_is_speculative = true;
              }
              tree_ran = tree_sids.size();
            }
            const int status = ok ? 0 : (is_oom_error(gerr) ? 507 : 503);
            if (!ok) {
              for (int32_t sid : tree_sids) fail_slot_job(sid, status, gerr);
            }
            std::vector<int32_t> remain;
            remain.reserve(wave.n_plain);
            for (size_t p = 0; p < wave.n_plain; ++p) {
              const int32_t sid = wave.plain[p];
              if (slots_[static_cast<size_t>(sid)].job) remain.push_back(sid);
            }
            active_sids.swap(remain);
            B = active_sids.size();
            handled_batch = active_sids.empty();
            mixed_tree = ok && !handled_batch;
            if (!handled_batch) gerr.clear();
            }
          }
        }
        // A remaining cohort goes straight to exact decode in this tick, never
        // through a second speculative pass. Only an untouched wave may draft.
        const bool exact_peers = B != wave_size;
        const int32_t cfg_ss_block = engine_.has_solospec()
            ? ((opts_.solospec_block > 0)
                   ? std::min(opts_.solospec_block, engine_.solospec_config().block_size)
                   : engine_.solospec_config().block_size)
            : 0;
        const int32_t k_slot = (!handled_batch && !exact_peers &&
                                !engine_.has_dflash2() && !opts_.solospec_adaptive_b4 &&
                                (engine_.has_solospec() || opts_.ink_prompt_reuse))
            ? batched_solospec_slot_width(
                  static_cast<int32_t>(B), total_demand, opts_.solospec_max_batch, cfg_ss_block,
                  opts_.max_batch, engine_.max_logit_rows())
            : 0;
        if (k_slot >= 2) {
          prune_wave_oom_slots(active_sids, k_slot);
          B = active_sids.size();
          if (B == 0) handled_batch = true;
        }
        if (!handled_batch && k_slot >= 2 && B >= 2) {
          bool all_elig = true;
          bool any_exact = false;
          bool any_need_sample = false;
          bool any_constraint = false;
          for (size_t b = 0; b < B; ++b) {
            const int32_t sid = active_sids[b];
            const auto& job = *slots_[static_cast<size_t>(sid)].job;
            const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid);
            const int32_t rem_gen = job.req.max_tokens - job.n_gen;
            if (rem_ctx < k_slot || rem_gen < 2) {
              all_elig = false;
              break;
            }
            if (job_needs_exact_lm_head(job)) any_exact = true;
            if (job.need_sample) any_need_sample = true;
            if (job.constraint.active()) any_constraint = true;
          }
          if (all_elig) {
            std::vector<std::vector<int32_t>> prop_toks(B);
            std::vector<int32_t> ink_proposed(B, 0);
            std::vector<size_t> draft_slot_idx;
            std::vector<kps::keel::MuseGlimmerEngine::BatchedDraftSlot> draft_reqs;
            bool draft_ready = true;
            for (size_t b = 0; b < B; ++b) {
              const int32_t sid = active_sids[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              job.carry_state.clear();
              job.verify_carry.clear();
              if (opts_.ink_prompt_reuse) {
                const int32_t rem = std::min(opts_.ctx - engine_.slot_pos(sid) - 1,
                                             job.req.max_tokens - job.n_gen);
                const int32_t ip = (rem >= 3 && k_slot >= 4)
                    ? job.prompt_index.propose_linear(job.ptoks, job.history, rem, prop_toks[b], k_slot)
                    : 0;
                if (ip > 0 && static_cast<int32_t>(prop_toks[b].size()) >= 2 &&
                    static_cast<int32_t>(prop_toks[b].size()) <= k_slot) {
                  ink_proposed[b] = ip;
                  continue;
                }
                prop_toks[b].clear();
              }
              if (!engine_.has_solospec()) {
                draft_ready = false;
                break;
              }
              draft_slot_idx.push_back(b);
              draft_reqs.push_back(kps::keel::MuseGlimmerEngine::BatchedDraftSlot{
                  sid, job.cur_tok, k_slot, nullptr, 0});
            }
            if (draft_ready) {
              kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(engine_, any_exact);
              bool draft_ok = true;
              if (!draft_reqs.empty()) {
                draft_logits.clear();
                draft_sparse.clear();
                bool dr_sparse = false;
                const bool want_dr_sparse = !any_exact && engine_.lm_head_shortlist_active();
                auto run_dr = [&]() {
                  return engine_.forward_solospec_draft_batch(
                      draft_reqs, &draft_logits, want_dr_sparse ? &draft_sparse : nullptr,
                      dr_sparse, nullptr, gerr);
                };
                const auto before = lanes_before(engine_, active_sids);
                draft_ok = run_dr();
                while (!draft_ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(-1)) {
                  draft_ok = run_dr();
                }
                if (draft_ok) {
                  int32_t d_off = 0;
                  for (size_t di = 0; di < draft_slot_idx.size(); ++di) {
                    const size_t b = draft_slot_idx[di];
                    const auto& job = *slots_[static_cast<size_t>(active_sids[b])].job;
                    auto& pt = prop_toks[b];
                    pt.resize(static_cast<size_t>(k_slot));
                    pt[0] = job.cur_tok;
                    for (int32_t j = 0; j < k_slot - 1; ++j) {
                      int32_t best = 0;
                      if (dr_sparse) {
                        const auto rw = draft_sparse.row(d_off + j);
                        const int32_t cnt = std::max(0, std::min(rw.count, draft_sparse.id_stride));
                        float bv = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < cnt; ++i) {
                          if (rw.logits[i] > bv || (rw.logits[i] == bv && rw.ids[i] < best)) {
                            bv = rw.logits[i];
                            best = rw.ids[i];
                          }
                        }
                      } else {
                        const float* row = draft_logits.data() +
                            static_cast<size_t>(d_off + j) * static_cast<size_t>(V);
                        best = static_cast<int32_t>(std::max_element(row, row + V) - row);
                      }
                      pt[static_cast<size_t>(j + 1)] = best;
                    }
                    d_off += k_slot;
                  }
                }
              }
              if (!draft_ok) {
                const int status = is_oom_error(gerr) ? 507 : 503;
                for (int32_t sid : active_sids) fail_slot_job(sid, status, gerr);
                handled_batch = true;
              } else {
                run_batched_linear_verify(
                    prop_toks, ink_proposed, k_slot, any_exact, any_need_sample, any_constraint);
              }
            }
          }
        }
        if (!handled_batch) {
          prune_wave_oom_slots(active_sids, 1);
          B = active_sids.size();
          if (B == 0) handled_batch = true;
        }
        if (!handled_batch) {
          batch_toks.resize(B);
          bool any_logits = false;
          bool any_exact = exact_peers;
          for (size_t b = 0; b < B; ++b) {
            auto& job = *slots_[static_cast<size_t>(active_sids[b])].job;
            job.carry_state.clear();
            job.verify_carry.clear();
            batch_toks[b] = job.cur_tok;
            if (job.need_logits) any_logits = true;
            if (job_needs_exact_lm_head(job)) {
              any_exact = true;
            }
          }
          kps::keel::MuseGlimmerEngine::ScopedExactLmHead exact_guard(engine_, any_exact);
          out_argmax.clear();
          all_logits.clear();
          sparse_logits.clear();
          bool used_sparse = false;
          const bool want_sparse = any_logits && !any_exact && engine_.lm_head_shortlist_active();
          auto sample_rows = [&](std::span<const int32_t> sids_r,
                                 std::span<const int32_t> am_r,
                                 const kps::keel::MuseGlimmerEngine::SparseLogitsBatch& sp_r,
                                 bool used_sp_r,
                                 std::vector<float>& lg_r,
                                 std::vector<int32_t>& out_toks) {
            const size_t nr = sids_r.size();
            out_toks.assign(nr, 0);
            auto sample_one = [&](size_t b) {
              const int32_t sid = sids_r[b];
              auto& job = *slots_[static_cast<size_t>(sid)].job;
              if (job.is_cancelled()) return;
              int32_t next_tok = am_r[b];
              if (job.constraint.active()) {
                const std::span<float> row(
                    lg_r.data() + b * static_cast<size_t>(V), static_cast<size_t>(V));
                next_tok = job.constraint.sample_next(row, job.req.sampling, job.rng, tok_);
              } else if (used_sp_r && job.need_sample) {
                const auto rw = sp_r.row(static_cast<int32_t>(b));
                next_tok = sample_shortlist_span(
                    std::span<const int32_t>(rw.ids, static_cast<size_t>(rw.count)),
                    std::span<const float>(rw.logits, static_cast<size_t>(rw.count)),
                    job.req.sampling, job.rng);
              } else if (job.need_sample) {
                const std::span<const float> row(
                    lg_r.data() + b * static_cast<size_t>(V), static_cast<size_t>(V));
                next_tok = sample_logits_span(row, job.req.sampling, job.rng);
              }
              out_toks[b] = next_tok;
            };
            if (any_logits && nr >= 4u) sampler_pool_.parallel_for(nr, sample_one);
            else for (size_t b = 0; b < nr; ++b) sample_one(b);
          };
          const auto is_masked_tool_pause_slot = [&](int32_t sid) noexcept {
            const auto& job = *slots_[static_cast<size_t>(sid)].job;
            return engine_.slot_dflash2_synced(sid) &&
                   tools_may_draft(job) &&
                   job.constraint.active() && !job.constraint.may_draft() &&
                   tree_job_fits(job, sampling_needs_exact_head(job));
          };
          const auto all_slots_masked_tool_pause = [&](std::span<const int32_t> sids) noexcept {
            return should_resume_plain_dflash_taps(
                /*fallback_can_resume=*/false, df_tree_wave_allowed, sids, is_masked_tool_pause_slot);
          };
          const auto plain_resume_dflash_taps = [&](std::span<const int32_t> sids) noexcept {
            return should_resume_plain_dflash_taps(
                fallback.can_resume(), df_tree_wave_allowed, sids, is_masked_tool_pause_slot);
          };
          const int32_t n_prefill_ring = prefilling_job_count();
          int32_t ring_max_rounds = 64;
          if (n_prefill_ring > 0) {
            ring_max_rounds = compute_pp_ring_rounds(
                has_read_for_the_ring(),
                /*pp_active=*/true,
                n_prefill_ring + pending_prefill_count(), engine_.cold_read_steps());
          }
          if (engine_.pp_active() && !mixed_tree && B >= static_cast<size_t>(engine_.pp_stage_count())) {
            ring_max_rounds = clamp_pp_plain_ring_rounds(
                ring_max_rounds, all_slots_masked_tool_pause(active_sids));
            for (int32_t sid : active_sids) {
              ring_max_rounds = std::min(ring_max_rounds, opts_.ctx - engine_.slot_pos(sid));
            }
            if (ring_max_rounds >= 1) {
              prune_wave_oom_slots(active_sids, ring_max_rounds);
              B = active_sids.size();
              if (B == 0) handled_batch = true;
            }
          }
          if (!handled_batch && engine_.pp_active() && !mixed_tree && ring_max_rounds >= 1 &&
              B >= static_cast<size_t>(engine_.pp_stage_count())) {
            // Re-sync batch_toks/flags if prune_wave_oom_slots dropped any slot.
            batch_toks.resize(B);
            any_logits = false;
            any_exact = exact_peers;
            for (size_t b = 0; b < B; ++b) {
              const auto& job = *slots_[static_cast<size_t>(active_sids[b])].job;
              batch_toks[b] = job.cur_tok;
              if (job.need_logits) any_logits = true;
              if (job_needs_exact_lm_head(job)) any_exact = true;
            }
            const bool ring_want_sparse = any_logits && !any_exact && engine_.lm_head_shortlist_active();
            // Zero-bubble continuous cohort ring across PP stages: circulates min(B, n_stages)
            // disjoint cohorts without per-token drain bubbles, stopping cleanly when a slot
            // finishes/cancels or a pending HTTP prompt can actually be admitted.
            const auto has_admittable_pending_req = [&]() {
              bool stop_now = false;
              bool has_pending = false;
              {
                std::lock_guard<std::mutex> lk(q_mu_);
                stop_now = stop_;
                has_pending = !pending_.empty();
              }
              return should_break_pp_ring_for_pending(
                  stop_now, has_pending, active_job_count(), effective_max_active_decode(),
                  has_idle_slot(), !kv_admission_blocked_);
            };
            int64_t ring_toks = 0;
            int64_t plain_round_toks = 0;
            int32_t plain_c0_hits = 0;
            bool plain_ring_recorded_gov = false;
            auto t_plain_round0 = std::chrono::steady_clock::now();
            const auto ring_cb = [&](size_t ci, std::span<const int32_t> csids,
                                     kps::keel::MuseGlimmerEngine::PpRingCohortResult& res,
                                     std::vector<int32_t>& next_out,
                                     bool& keep_going) -> bool {
              if (ci == 0u) {
                if (plain_c0_hits > 0 && plain_round_toks > 0) {
                  const auto t_now = std::chrono::steady_clock::now();
                  const double round_ms = std::max(
                      0.001, std::chrono::duration<double, std::milli>(t_now - t_plain_round0).count());
                  int32_t q_waiting = 0;
                  {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    q_waiting = static_cast<int32_t>(pending_.size());
                  }
                  const int32_t ring_b = static_cast<int32_t>(B);
                  const int32_t demand_now =
                      (prefilling_job_count() > 0) ? ring_b : (active_job_count() + q_waiting);
                  record_decode_step_tps(
                      ring_b,
                      static_cast<double>(plain_round_toks) / static_cast<double>(ring_b),
                      round_ms,
                      demand_now,
                      /*is_speculative=*/false);
                  plain_ring_recorded_gov = true;
                }
                t_plain_round0 = std::chrono::steady_clock::now();
                plain_round_toks = 0;
                ++plain_c0_hits;
              }
              plain_round_toks += static_cast<int64_t>(csids.size());
              std::vector<int32_t> next_toks;
              sample_rows(csids, res.argmax, res.sparse, res.used_sparse, res.logits, next_toks);
              bool cohort_alive = true;
              for (size_t b = 0; b < csids.size(); ++b) {
                const int32_t sid = csids[b];
                if (cancel_slot_job_if_requested(sid)) {
                  cohort_alive = false;
                  continue;
                }
                if (accept_generated_token(sid, next_toks[b])) cohort_alive = false;
              }
              keep_going = cohort_alive && !has_admittable_pending_req();
              if (keep_going) next_out.swap(next_toks);
              return true;
            };
            const bool ring_resume_taps = plain_resume_dflash_taps(active_sids);
            if (!engine_.run_pp_cohort_ring(
                    active_sids, batch_toks, ring_max_rounds, any_logits, ring_want_sparse,
                    ring_resume_taps, ring_cb, ring_toks, gerr)) {
              const int status = is_oom_error(gerr) ? 507 : 503;
              for (int32_t sid : active_sids) fail_slot_job(sid, status, gerr);
            } else if (ring_toks > 0) {
              if (!plain_ring_recorded_gov) {
                step_b = static_cast<int32_t>(B);
                step_toks_per_slot = static_cast<double>(ring_toks) / static_cast<double>(B);
                step_is_speculative = false;
              }
              if (prefilling_job_count() > 0) {
                decode_steps_since_prefill_ = kColdPrefillDecodeStride;
              }
            }
          } else if (!handled_batch) {
            const bool resume_dflash_taps = plain_resume_dflash_taps(active_sids);
            auto run_batch = [&]() {
              return want_sparse
                         ? engine_.decode_slots_batch_sparse(
                               active_sids, batch_toks, out_argmax, sparse_logits, &all_logits, used_sparse, gerr,
                               resume_dflash_taps)
                         : engine_.decode_slots_batch(
                               active_sids, batch_toks, out_argmax, any_logits ? &all_logits : nullptr, gerr,
                               resume_dflash_taps);
            };
            const auto before = lanes_before(engine_, active_sids);
            bool ok = run_batch();
            while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(-1)) {
              ok = run_batch();
            }
            if (!ok) {
              const int status = is_oom_error(gerr) ? 507 : 503;
              for (int32_t sid : active_sids) fail_slot_job(sid, status, gerr);
            } else {
              std::vector<int32_t> next_toks;
              sample_rows(active_sids, out_argmax, sparse_logits, used_sparse, all_logits, next_toks);
              size_t advanced = 0;
              for (size_t b = 0; b < B; ++b) {
                const int32_t sid = active_sids[b];
                if (cancel_slot_job_if_requested(sid)) continue;
                ++advanced;
                (void)accept_generated_token(sid, next_toks[b]);
              }
              // Charge both subpasses to the whole surviving wave. Its slowest cohort gets
              // one token per tick; speculative bursts cannot inflate that floor.
              step_b = static_cast<int32_t>(mixed_tree ? (tree_ran + B) : B);
              step_toks_per_slot = 1.0;
              step_is_speculative = mixed_tree;
              if (mixed_tree && advanced != 0) mixed_tree_steps_.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      }

      size_t qd = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        qd = pending_.size();
      }
      maybe_refresh_snapshots(qd, /*force=*/false);
      if (step_b >= 1 && step_toks_per_slot > 0.0) {
        const int32_t n_prefilling = prefilling_job_count();
        if (n_prefilling > 0 && decode_steps_since_prefill_ < kColdPrefillDecodeStride) {
          ++decode_steps_since_prefill_;
        }
        const double iter_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_iter0).count();
        const double step_ms = std::max(0.001, iter_ms - admit_ms);
        const int32_t gov_demand = (n_prefilling > 0) ? step_b : total_demand;
        record_decode_step_tps(step_b, step_toks_per_slot, step_ms, gov_demand, step_is_speculative);
      }
    }

    // Drain any remaining queued or active jobs cleanly on shutdown.
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job != nullptr) {
        fail_slot_job(s, 503, "server shutting down", /*untouched=*/true);
      }
    }
    std::deque<std::shared_ptr<MuseJob>> leftover;
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      leftover.swap(pending_);
    }
    for (auto& j : leftover) {
      if (j) fail_job_detached(*j, 503, "server shutting down");
    }
  }

  kps::keel::MuseGlimmerEngine& engine_;
  const kps::keel::TokenizerTable& tok_;
  const CliOptions& opts_;
  const kps::keel::solospec::SoloSpecLiteTreeHead* litetree_{nullptr};
  bool biweave_tts_ready_{false};
  bool biweave_hidden_to_talker_ready_{false};
  std::vector<SlotEntry> slots_;
  static constexpr size_t kStandbyDays = 4;  // more days than an idle page outlives
  uint64_t standby_changes_{0};
  size_t page_days_size_{0};
  std::unique_ptr<std::atomic<int32_t>[]> page_days_;  // SlotEntry::day, for a request to know which days to write

  mutable std::mutex snap_mu_;
  std::string health_json_;
  std::string props_json_;
  std::string slots_json_;

  std::atomic<uint64_t> mixed_tree_steps_{0};
  std::atomic<uint64_t> spec_ar_crossover_steps_{0};
  std::atomic<uint64_t> total_draft_proposed_{0};
  std::atomic<uint64_t> total_draft_accepted_{0};
  std::atomic<uint64_t> total_inkwell_hits_{0};
  std::atomic<uint64_t> total_ngram_hits_{0};
  std::atomic<uint64_t> total_sam_hybrid_seeds_{0};
  std::atomic<uint64_t> total_tool_spine_seeds_{0};
  std::atomic<uint64_t> total_sam_linear_hits_{0};
  std::atomic<uint64_t> total_entropy_gate_downshifts_{0};
  std::atomic<uint64_t> total_solospec_carry_hits_{0};
  std::vector<int32_t> sam_draft_scratch_;
  std::unique_ptr<kps::serve::NgramMapPool> ngram_pool_;
  kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec verify_carry_spec_{};
  SoloSpecCarryGroupMap verify_carry_groups_{};
  DecodeConcurrencyGovernor gov_{};
  size_t overflow_rr_cursor_{0};
  int32_t decode_steps_since_prefill_{0};
  ReadShareLedger read_ledger_{};
  int32_t last_warm_prefill_sid_{-1};
  bool ring_missed_read_{false};  // the last decode turn could not carry a waiting read
  bool ring_must_empty_{false};
  int32_t page_audits_done_{0};
  bool kv_admission_blocked_{false};
  class BatchSamplerPool {
   public:
    BatchSamplerPool() = default;
    ~BatchSamplerPool() { shutdown(); }

    void shutdown() {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++gen_;
      }
      cv_work_.notify_all();
      for (auto& t : threads_) {
        if (t.joinable()) t.join();
      }
      threads_.clear();
    }

    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
      if (count == 0) return;
      const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
      const size_t want_workers = std::min(count, hw);
      if (want_workers <= 1u) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
      }

      const size_t need_threads = want_workers - 1u;
      ensure_threads(need_threads);

      std::atomic<size_t> cursor{0};
      std::function<void(size_t)> task([&](size_t idx) { fn(idx); });
      {
        std::lock_guard<std::mutex> lk(mu_);
        cursor_ = &cursor;
        total_ = count;
        task_ = &task;
        dispatch_limit_ = need_threads;
        active_workers_ = need_threads;
        ++gen_;
      }
      cv_work_.notify_all();

      while (true) {
        const size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }

      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return active_workers_ == 0; });
      task_ = nullptr;
      cursor_ = nullptr;
    }

   private:
    void ensure_threads(size_t need_threads) {
      while (threads_.size() < need_threads) {
        const size_t tid = threads_.size();
        threads_.emplace_back([this, tid]() {
          uint64_t seen_gen = 0;
          while (true) {
            std::atomic<size_t>* cursor = nullptr;
            std::function<void(size_t)>* task = nullptr;
            size_t total = 0;
            {
              std::unique_lock<std::mutex> lk(mu_);
              cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
              if (stop_) return;
              seen_gen = gen_;
              if (tid >= dispatch_limit_) continue;
              cursor = cursor_;
              task = task_;
              total = total_;
            }
            while (true) {
              const size_t idx = cursor->fetch_add(1, std::memory_order_relaxed);
              if (idx >= total) break;
              (*task)(idx);
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_workers_ == 0) {
              cv_done_.notify_one();
            }
          }
        });
      }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    std::atomic<size_t>* cursor_{nullptr};
    std::function<void(size_t)>* task_{nullptr};
    size_t total_{0};
    size_t dispatch_limit_{0};
    size_t active_workers_{0};
    uint64_t gen_{0};
    bool stop_{false};
  };

  class AsyncTokenEmitter {
   public:
    explicit AsyncTokenEmitter(MuseScheduler& sched) : sched_(sched) {}
    ~AsyncTokenEmitter() { shutdown(); }

    void enqueue_token(std::shared_ptr<MuseJob> job, int32_t tok_id) {
      if (!job) return;
      ensure_started();
      {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(Item{std::move(job), tok_id, 0, false, {}});
      }
      cv_.notify_one();
    }

    void enqueue_finish(std::shared_ptr<MuseJob> job, const std::string& reason, int32_t final_n_gen) {
      if (!job) return;
      ensure_started();
      {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(Item{std::move(job), 0, final_n_gen, true, reason});
      }
      cv_.notify_one();
    }

    void shutdown() {
      std::thread t;
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        t = std::move(thread_);
      }
      cv_.notify_all();
      if (t.joinable()) t.join();
    }

   private:
    struct Item {
      std::shared_ptr<MuseJob> job;
      int32_t token_id = 0;
      int32_t final_n_gen = 0;
      bool is_finish = false;
      std::string finish_reason;
    };

    void ensure_started() {
      std::lock_guard<std::mutex> lk(mu_);
      if (!started_ && !stop_) {
        started_ = true;
        thread_ = std::thread([this]() { run_loop(); });
      }
    }

    void run_loop() {
      while (true) {
        Item it{};
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
          if (queue_.empty()) {
            if (stop_) return;
            continue;
          }
          it = std::move(queue_.front());
          queue_.pop_front();
        }
        auto& job = *it.job;
        if (job.is_cancelled()) continue;
        std::vector<std::string> events;
        if (!it.is_finish) {
          const std::string piece = muse_answer_piece(sched_.tok_, static_cast<uint64_t>(it.token_id));
          const auto delta = job.parser.feed(piece);
          const uint8_t phase = job.parser.in_self_body() ? 1u : (job.parser.in_structured_body() ? 2u : 0u);
          job.channel_phase.store(phase, std::memory_order_relaxed);
          sched_.push_sse_delta(job, delta, events);
          if (!events.empty()) {
            std::lock_guard<std::mutex> lk(job.mu);
            if (!job.failed && !job.finished) {
              for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
              job.cv.notify_one();
            }
          }
        } else {
          sched_.build_finish_sse_events(job, job.parser.finish(it.finish_reason == "length"), it.finish_reason,
                                         it.final_n_gen, events);
          std::lock_guard<std::mutex> lk(job.mu);
          if (!job.failed && !job.finished) {
            for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
            job.finish_reason = it.finish_reason;
            job.finished = true;
          }
          job.cv.notify_all();
        }
      }
    }

    MuseScheduler& sched_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::thread thread_;
    bool started_ = false;
    bool stop_ = false;
  };

  [[nodiscard]] int32_t effective_answer_room_for(const MuseJob& job) const noexcept {
    return kps::serve::effective_thinking_answer_room(
        job.req.thinking_answer_room, opts_.thinking_answer_room, job.req.max_tokens);
  }

  [[nodiscard]] int32_t thinking_steps_until_forced_close(const MuseJob& job) const noexcept {
    if (job.forced_answer_transition || job.constraint.active() ||
        answer_room_close_toks_.empty() || !job.parser.in_self_body()) {
      return std::numeric_limits<int32_t>::max();
    }
    const int32_t room = effective_answer_room_for(job);
    if (room <= 0) return std::numeric_limits<int32_t>::max();
    const int32_t close_n = static_cast<int32_t>(answer_room_close_toks_.size());
    const int32_t think_cap = std::max<int32_t>(1, job.req.max_tokens - room - close_n);
    return think_cap - job.n_gen;
  }

  [[nodiscard]] int32_t spec_max_accept_for(const MuseJob& job, int32_t cap) const noexcept {
    int32_t lim = std::min<int32_t>(std::max<int32_t>(1, job.req.max_tokens - job.n_gen), cap);
    const int32_t until_close = thinking_steps_until_forced_close(job);
    if (until_close < lim) lim = std::max<int32_t>(1, until_close);
    return lim;
  }

  // When a slot is still inside to=self and only `room` completion tokens remain,
  // inject `<|eom|><|start|>assistant to=user<|message|>` so the model writes a
  // complete answer instead of truncating inside reasoning. Returns true if this
  // tick already stepped or closed `sid`.
  bool maybe_force_answer_transition(int32_t sid, std::vector<float>& all_logits) {
    auto job_ptr = slots_[static_cast<size_t>(sid)].job;
    if (!job_ptr) return false;
    auto& job = *job_ptr;
    const int32_t room = effective_answer_room_for(job);
    if (room <= 0 || job.forced_answer_transition || job.constraint.active() ||
        answer_room_close_toks_.empty() || !job.parser.in_self_body()) {
      return false;
    }
    const int32_t close_n = static_cast<int32_t>(answer_room_close_toks_.size());
    const int32_t remaining = job.req.max_tokens - job.n_gen;
    if (remaining > room + close_n) return false;
    if (remaining <= close_n) return false;
    job.forced_answer_transition = true;

    const int32_t rem_ctx = opts_.ctx - engine_.slot_pos(sid);
    if (rem_ctx <= static_cast<int32_t>(answer_room_close_toks_.size()) + 1) {
      return false;
    }

    std::vector<int32_t> inject;
    inject.reserve(1u + answer_room_close_toks_.size());
    inject.push_back(job.cur_tok);
    for (const int32_t ct : answer_room_close_toks_) inject.push_back(ct);

    int32_t next_tok = 0;
    all_logits.clear();
    std::string gerr;
    const auto before = lanes_before(engine_, {sid});
    bool ok = engine_.prefill_slot(
        sid, inject, next_tok, job.need_logits ? &all_logits : nullptr, gerr);
    while (!ok && is_oom_error(gerr) && before.unmoved() && engine_.evict_lru_slot(sid)) {
      ok = engine_.prefill_slot(
          sid, inject, next_tok, job.need_logits ? &all_logits : nullptr, gerr);
    }
    if (!ok) {
      fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
      return true;
    }
    if (job.need_sample) {
      next_tok = sample_logits_span(all_logits, job.req.sampling, job.rng);
    }

    for (const int32_t ct : answer_room_close_toks_) {
      ++job.n_gen;
      job.history.push_back(ct);
      if (!job.req.stream) {
        job.gen_ids.push_back(static_cast<uint64_t>(ct));
      }
      const std::string piece = muse_answer_piece(tok_, static_cast<uint64_t>(ct));
      const auto delta = job.parser.feed(piece);
      const uint8_t phase = job.parser.in_self_body() ? 1u : (job.parser.in_structured_body() ? 2u : 0u);
      job.channel_phase.store(phase, std::memory_order_relaxed);
      if (job.req.stream) {
        std::vector<std::string> events;
        push_sse_delta(job, delta, events);
        if (!events.empty()) {
          std::lock_guard<std::mutex> lk(job.mu);
          for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
          job.cv.notify_one();
        }
      }
    }
    job.carry_state.clear();
    job.verify_carry.clear();
    (void)accept_generated_token(sid, next_tok);
    return true;
  }

  std::vector<int32_t> answer_room_close_toks_;
  std::atomic<int32_t> eff_max_active_decode_{1};
  std::atomic<double> last_slot_tps_{0.0};
  std::atomic<bool> snap_dirty_{true};
  size_t last_snap_queue_{0};
  std::chrono::steady_clock::time_point last_snap_at_{};
  BatchSamplerPool sampler_pool_;
  AsyncTokenEmitter emitter_{*this};

  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<std::shared_ptr<MuseJob>> pending_;
  bool stop_ = false;
  std::thread worker_;
};

int run_benchmark(
    kps::keel::MuseGlimmerEngine& engine,
    const kps::keel::TokenizerTable& tok,
    const CliOptions& opts,
    const kps::keel::solospec::SoloSpecLiteTreeHead* litetree) {
  std::string err;
  const int32_t V = engine.arch().vocab_size;
  const int32_t D = engine.arch().dim;
  std::cout << "\n=== Annul " << engine.backend_name() << " Muse Glimmer 1.5 Benchmark ===\n";
  std::cout << "arch: dim=" << D << " layers=" << engine.arch().n_layers
            << " (swa=" << engine.arch().n_swa_layers() << " w=" << engine.arch().sliding_window
            << ", full=" << engine.arch().n_full_layers() << ") heads=" << engine.arch().n_heads
            << ":" << engine.arch().n_kv_heads << " hd=" << engine.arch().head_dim
            << " ffn=" << engine.arch().intermediate_size << " vocab=" << V
            << " graphs=" << (opts.use_graphs ? "on" : "off")
            << " lm_shortlist=" << (engine.lm_head_shortlist_active()
                                        ? ("on(K=" + std::to_string(engine.lm_head_shortlist_k()) + ")")
                                        : "off")
            << " mlp_sparse=" << (engine.has_mlp_sparse()
                                      ? ("on(keep=" + std::to_string(engine.mlp_sparse_keep()) +
                                         ",K=" + std::to_string(engine.mlp_sparse_k()) + ")")
                                      : "off")
            << " solospec_sparse_draft=" << (engine.has_solospec_sparse_draft()
                                                 ? ("on(keep=" + std::to_string(engine.solospec_sparse_draft()) +
                                                    ",K=" + std::to_string(engine.solospec_sparse_draft_k()) + ")")
                                                 : "off")
            << " solospec_refine=" << engine.solospec_refine_passes()
            << "(K=" << engine.solospec_refine_carry_k() << ")"
            << "\n\n";
  std::cout << "loop: exit_eps=" << opts.loop_exit_eps
            << " min_passes=" << opts.loop_min_passes
            << " max_passes=" << opts.loop_passes
            << " dflash_tree_nodes=" << (opts.dflash_tree_auto() ? std::string("auto(32<->16)") : std::to_string(opts.dflash_tree_nodes))
            << " dflash_sam_hybrid=" << (opts.dflash_sam_hybrid ? "on" : "off")
            << " verify_bucket="
            << kps::keel::muse_tree::verify_bucket_for_nodes(opts.dflash_tree_max_nodes()) << "\n\n";

  // 0a. Does reading with 4-bit activations change what follows (ANNUL_BENCH_AGREE=<text file>, with --prefill-iu4 and
  // ANNUL_PP_SWITCH_FILE)? Four real texts are read to 32000 tokens with 8-bit, 4-bit and 8-bit activations again, and after
  // each read the text's own next 256 words are scored. The second 8-bit pass is the noise floor.
  if (const char* agree_path = std::getenv("ANNUL_BENCH_AGREE")) {
    const char* sw = std::getenv("ANNUL_PP_SWITCH_FILE");
    namespace wc = kps::serve::muse_word_check;
    std::vector<std::vector<int32_t>> ids;
    if (sw == nullptr || !tok.loaded || !tok.encode_ready || opts.slots < wc::kTexts ||
        !wc::load_texts(agree_path, [&](const std::string& t) { return kps::keel::tokenize(tok, t, false, true); }, ids, err)) {
      std::cerr << "agree bench: needs ANNUL_PP_SWITCH_FILE, a tokenizer and 4 slots. " << err << "\n";
      return 1;
    }
    using Row = wc::Row;
    std::vector<std::vector<Row>> pass;
    for (const char* words : {"iu4=0", "iu4=1", "iu4=0"}) {
      { std::ofstream(sw) << words << "\n"; }
      std::this_thread::sleep_for(std::chrono::milliseconds(120));
      double tok_s = 0.0;
      if (!wc::score_texts(engine, ids, pass.emplace_back(), tok_s, err)) { std::cerr << "agree: " << err << "\n"; return 1; }
      std::cout << "AGREE " << words << " : read " << wc::kTexts << " x " << wc::kDepth << " tok at " << std::fixed
                << std::setprecision(0) << tok_s << " tok/s" << std::endl;
    }
    const auto top = [](const Row& r) { return std::max_element(r.begin(), r.end(), [](auto& a, auto& b) { return a.second < b.second; }); };
    for (size_t p = 1; p < pass.size(); ++p) {
      int32_t same = 0;
      double kl_sum = 0.0, kl_max = 0.0;
      for (size_t i = 0; i < pass[0].size(); ++i) {
        const Row &a = pass[0][i], &b = pass[p][i];
        same += top(a)->first == top(b)->first;
        const double am = top(a)->second, bm = top(b)->second;
        double za = 0.0, zb = 0.0, kl = 0.0;
        float b_low = b.front().second;
        for (const auto& [w, l] : b) { zb += std::exp(l - bm); b_low = std::min(b_low, l); }
        for (const auto& [w, l] : a) za += std::exp(l - am);
        size_t j = 0;
        for (const auto& [w, l] : a) {
          while (j < b.size() && b[j].first < w) ++j;
          const double lb = (j < b.size() && b[j].first == w) ? b[j].second : b_low;
          const double la = l - am - std::log(za);
          kl += std::exp(la) * (la - (lb - bm - std::log(zb)));
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
      }
      const double n = static_cast<double>(pass[0].size());
      std::cout << "AGREE " << (p == 1 ? "4-bit read" : "8-bit read again") << " against 8-bit read, " << pass[0].size()
                << " next words at 32k: same top word " << std::setprecision(2) << 100.0 * same / n << "%, mean KL "
                << std::setprecision(5) << kl_sum / n << ", worst " << std::setprecision(3) << kl_max << std::endl;
    }
    return 0;
  }

  // 0. The shape people use her in (ANNUL_BENCH_WALK=<text file>): real text read to ANNUL_BENCH_WALK_DEPTH (32000) tokens per
  // walk, then the served DFlash-2 step at 1.0/0.95/64, effort 222, for each caller count in ANNUL_BENCH_WALK_C ("1").
  if (const char* walk_path = std::getenv("ANNUL_BENCH_WALK")) {
    std::ifstream wf(walk_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
    const char* de = std::getenv("ANNUL_BENCH_WALK_DEPTH");
    const char* ce = std::getenv("ANNUL_BENCH_WALK_C");
    const char* se = std::getenv("ANNUL_BENCH_WALK_STEPS");
    const int32_t depth = de ? std::stoi(de) : 32000;
    const int32_t n_steps = se ? std::stoi(se) : 64;
    std::vector<int32_t> callers;
    { std::stringstream ss(ce ? ce : "1"); std::string one; while (std::getline(ss, one, ',')) callers.push_back(std::stoi(one)); }
    const int32_t n_walks = *std::max_element(callers.begin(), callers.end());
    if (!tok.loaded || !tok.encode_ready || n_walks > opts.slots || depth + 4096 > opts.ctx) {
      std::cerr << "walk bench: needs a tokenizer, --slots >= callers and --ctx >= depth + 4096\n";
      return 1;
    }
    // ANNUL_BENCH_WALK_READS=<n>: read n texts and copy their pages to the other callers, as a shared prefix is served.
    const char* re = std::getenv("ANNUL_BENCH_WALK_READS");
    const int32_t n_reads = re ? std::clamp(std::stoi(re), 1, n_walks) : n_walks;
    const size_t walk_bytes = static_cast<size_t>(depth) * 5u;
    if (text.size() < walk_bytes * static_cast<size_t>(n_reads)) {
      std::cerr << "walk bench: text file holds " << text.size() << " bytes, needs " << walk_bytes * static_cast<size_t>(n_reads) << "\n";
      return 1;
    }
    const auto encode = [&](const std::string& t) {
      std::vector<int32_t> out;
      for (auto id : kps::keel::tokenize(tok, t, false, true)) out.push_back(static_cast<int32_t>(id));
      return out;
    };
    std::vector<int32_t> anchors(static_cast<size_t>(n_walks), 0);
    std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(n_reads));
    for (int32_t w = 0; w < n_walks; ++w) {
      auto& ids = prompts[static_cast<size_t>(w % n_reads)];
      if (w < n_reads) {
        const auto tail = encode("\n\nReview this code. Name the two most serious faults and write the corrected functions in full.<|eot|><|start|>assistant");
        ids = encode("<|begin_of_text|><|start|>system<|message|>Reasoning strength: 222.<|eot|><|start|>user<|message|>" +
                     text.substr(static_cast<size_t>(w) * walk_bytes, walk_bytes));
        ids.resize(std::min(ids.size(), static_cast<size_t>(depth) - tail.size()));
        ids.insert(ids.end(), tail.begin(), tail.end());
      }
      engine.kprof_reset();
      int32_t copied = 0;
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = (w < n_reads)
          ? engine.prefill_slot(w, ids, anchors[static_cast<size_t>(w)], nullptr, err)
          : engine.prefill_with_reuse(w, ids, anchors[static_cast<size_t>(w)], copied, nullptr, err);
      if (!ok) { std::cerr << "walk read: " << err << "\n"; return 1; }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (w >= n_reads) {
        if (copied * 10 < depth * 9) { std::cerr << "walk copy " << w << ": only " << copied << " tokens copied\n"; return 1; }
        continue;
      }
      std::cout << "WALK read " << w << " : " << ids.size() << " tok in " << std::fixed << std::setprecision(1) << ms
                << " ms = " << 1000.0 * static_cast<double>(ids.size()) / ms << " tok/s" << std::endl;
      if (w == 0) engine.kprof_dump("walk read");
    }
    kps::keel::muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = engine.arch().eos_token_id;
    sv.eot_token_id = engine.arch().eot_token_id;
    sv.greedy = false;  // the struct defaults to greedy, which nobody is served with
    sv.temperature = 1.0f;
    sv.top_p = 0.95f;
    sv.top_k = 64;
    sv.coupled_gumbel = opts.coupled_gumbel;
    std::cout << "WALK sampling: temperature=" << sv.temperature << " top_p=" << sv.top_p << " top_k=" << sv.top_k
              << " greedy=" << sv.greedy << " coupled=" << sv.coupled_gumbel << " effort=222" << std::endl;
    for (const int32_t C : callers) {
      const int32_t bucket = (opts.verify_bucket > 0) ? opts.verify_bucket : 64;
      // Two or more callers on split cards are served by the cohort ring; one caller, or one card, by the plain step.
      const bool ring = engine.pp_active() && C >= 2;
      int32_t nodes = 0, rows = 0, cohorts = 1;
      if (ring) {
        const int32_t eff = kps::keel::muse_pp::effective_pp_dflash2_verify_bucket(
            C, engine.pp_stage_count(), bucket, opts.dflash_draft_block);
        const auto plan = kps::keel::muse_pp::plan_pp_dflash2_cohorts(
            C, kps::keel::muse_pp::target_pp_dflash2_ring_cohorts(C, engine.pp_stage_count(), eff),
            opts.dflash_tree_max_nodes(), eff, kps::keel::muse_pp::kMaxPpTreeStreams);
        nodes = plan.per_stream_nodes;
        rows = plan.max_cohort_rows;
        cohorts = static_cast<int32_t>(plan.cohorts.size());
      } else {
        const auto layout = kps::keel::muse_tree::plan_batched_tree_layout(C, opts.dflash_tree_max_nodes(), bucket);
        nodes = layout.per_stream_nodes;
        rows = layout.total_rows;
      }
      sv.max_accept = nodes;
      std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq> reqs(static_cast<size_t>(C));
      for (int32_t b = 0; b < C; ++b) {
        auto& r = reqs[static_cast<size_t>(b)];
        r.slot_id = b;
        r.anchor_tok = anchors[static_cast<size_t>(b)];
        r.max_nodes = nodes;
        r.max_accept = nodes;
        r.gumbel_seed = 42ull + static_cast<uint64_t>(b) * 1337ull;
      }
      double draft = 0.0, verify = 0.0, wall = 0.0;
      int64_t toks = 0;
      std::vector<uint64_t> written(static_cast<size_t>(C), 1469598103934665603ull);  // every word each caller wrote, in order
      const auto note_words = [&](int32_t slot, const auto& words) {
        for (const int32_t w : words) written[static_cast<size_t>(slot)] = (written[static_cast<size_t>(slot)] ^ static_cast<uint32_t>(w)) * 1099511628211ull;
      };
      constexpr int32_t kWarm = 4;
      if (ring) {
        const auto rounds = [&](int32_t n) {
          return engine.run_pp_dflash2_cohort_ring(
              reqs, sv, n, bucket,
              [&](size_t, std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq> in,
                  std::span<const kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> got,
                  std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq>& next, bool& go) {
                next.assign(in.begin(), in.end());
                for (size_t b = 0; b < in.size(); ++b) {
                  note_words(in[b].slot_id, got[b].committed_tokens);
                  next[b].anchor_tok = reqs[static_cast<size_t>(in[b].slot_id)].anchor_tok =
                      anchors[static_cast<size_t>(in[b].slot_id)] = got[b].next_anchor;
                }
                draft += got[0].draft_ms / cohorts;
                verify += got[0].verify_ms / cohorts;
                go = true;
                return true;
              },
              toks, err);
        };
        if (!rounds(kWarm)) { std::cerr << "walk ring: " << err << "\n"; return 1; }
        engine.kprof_reset();
        draft = verify = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!rounds(n_steps)) { std::cerr << "walk ring: " << err << "\n"; return 1; }
        wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      } else {
        std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> outs;
        for (int32_t it = 0; it < n_steps + kWarm; ++it) {
          if (it == kWarm) engine.kprof_reset();
          const auto t0 = std::chrono::steady_clock::now();
          if (!engine.dflash2_tree_decode_batch(reqs, sv, outs, err)) { std::cerr << "walk step: " << err << "\n"; return 1; }
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          for (int32_t b = 0; b < C; ++b) {
            const auto& o = outs[static_cast<size_t>(b)];
            reqs[static_cast<size_t>(b)].anchor_tok = anchors[static_cast<size_t>(b)] = o.next_anchor;
            note_words(b, o.committed_tokens);
            if (it >= kWarm) toks += static_cast<int64_t>(o.committed_tokens.size());
          }
          if (it < kWarm) continue;
          wall += ms;
          draft += outs[0].draft_ms;
          verify += outs[0].verify_ms;
        }
      }
      const double per_caller = 1000.0 * static_cast<double>(toks) / wall / C;
      std::cout << "WALK step C=" << C << " rows=" << rows << " x" << cohorts << " : " << std::fixed << std::setprecision(2)
                << per_caller << " tok/s each, " << per_caller * C << " together, " << static_cast<double>(toks) / n_steps / C << " tokens a step, "
                << wall / n_steps << " ms a step (draft " << draft / n_steps << ", check " << verify / n_steps << ") words";
      uint64_t all = 1469598103934665603ull;
      for (const uint64_t w : written) all = (all ^ w) * 1099511628211ull;
      std::cout << ' ' << std::hex << all << std::dec << std::endl;
      engine.kprof_dump("walk step C=" + std::to_string(C) + " x" + std::to_string(n_steps));
    }
    return 0;
  }

  // 1. Prefill benchmarks: pp128, pp512, pp2048, pp32k
  for (int32_t pp : {128, 512, 2048, 32768}) {
    if (pp + 16 > opts.ctx) continue;
    engine.reset_all_slots();
    std::vector<int32_t> prompt(static_cast<size_t>(pp));
    for (int32_t i = 0; i < pp; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i % 4096);
    int32_t first_tok = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!engine.prefill_slot(0, prompt, first_tok, nullptr, err)) {
      std::cerr << "prefill pp" << pp << " failed: " << err << "\n";
      return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double tps = (ms > 0.0) ? (1000.0 * pp / ms) : 0.0;
    const auto ms_mem = engine.memory_stats();
    const std::string pp_lbl = (pp == 32768) ? "32k" : std::to_string(pp);
    std::cout << "  pp" << std::setw(4) << pp_lbl << " : " << std::fixed << std::setprecision(2)
              << tps << " tok/s  (" << ms << " ms, next_tok=" << first_tok
              << ", kv_res=" << ((ms_mem.kv_full_resident_bytes + ms_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0))
              << " MiB)\n";
    engine.kprof_dump("pp" + pp_lbl);
    if (opts.bench_profile) {
      const auto pt = engine.last_phase_timings();
      std::cout << "    phases    : attn=" << pt.attn_ms << "ms mlp=" << pt.mlp_ms
                << "ms lm_head=" << pt.lm_head_ms << "ms total=" << pt.total_ms << "ms\n";
    }
  }

  if (opts.bench_prefill_only) return 0;

  // 2. Single-slot plain decode tg64 (B=1)
  int32_t knee_b = 0;
  double knee_tps = 0.0;
  {
    engine.reset_all_slots();
    std::vector<int32_t> seed = {200000, 1000, 1001, 1002, 1003, 1004, 1005, 1006};
    int32_t cur = 0;
    if (!engine.prefill_slot(0, seed, cur, nullptr, err)) {
      std::cerr << "seed prefill failed: " << err << "\n";
      return 1;
    }
    const int32_t n_gen = 64;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < n_gen; ++i) {
      const int32_t one[1] = {cur};
      if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
        std::cerr << "tg64 failed: " << err << "\n";
        return 1;
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double b1_tps = (ms > 0.0) ? (1000.0 * n_gen / ms) : 0.0;
    const bool meets_floor = (opts.min_slot_tps <= 0.0) || (b1_tps >= opts.min_slot_tps);
    if (meets_floor) {
      knee_b = 1;
      knee_tps = b1_tps;
    }
    std::cout << "  tg 64 (B=1) : " << std::fixed << std::setprecision(2)
              << b1_tps << " agg tok/s  (" << b1_tps << " tok/s/slot, "
              << ms << " ms, " << (ms / n_gen) << " ms/tok)  ["
              << (meets_floor ? "OK" : "BELOW_FLOOR") << "]\n";
    engine.kprof_dump("tg64");
    if (opts.bench_profile) {
      const auto pt = engine.last_phase_timings();
      std::cout << "    phases    : attn=" << pt.attn_ms << "ms mlp=" << pt.mlp_ms
                << "ms lm_head=" << pt.lm_head_ms << "ms total=" << pt.total_ms << "ms\n";
    }
  }

  // 2a. Isolated M=16 tree verify latency
  if (opts.max_batch >= 16 && opts.ctx >= 96) {
    engine.reset_all_slots();
    std::vector<int32_t> seed(64);
    for (size_t i = 0; i < seed.size(); ++i) seed[i] = 1000 + static_cast<int32_t>(i % 4096);
    int32_t cur = 0;
    if (!engine.prefill_slot(0, seed, cur, nullptr, err)) {
      std::cerr << "verify M=16 seed prefill failed: " << err << "\n";
      return 1;
    }
    kps::keel::solospec::VellumTreePlan plan{};
    plan.base_pos = engine.slot_pos(0);
    plan.n_nodes = 16;
    plan.token_ids[0] = cur;
    plan.parent_idx[0] = -1;
    for (int32_t i = 1; i < 16; ++i) {
      plan.token_ids[static_cast<size_t>(i)] = 1000 + i;
      plan.parent_idx[static_cast<size_t>(i)] = i - 1;
    }
    if (!plan.rebuild_metadata() || !plan.validate()) {
      std::cerr << "verify M=16 plan invalid\n";
      return 1;
    }
    std::vector<float> verify_logits;
    if (!engine.forward_tree_verify(0, plan, verify_logits, err)) {
      std::cerr << "verify M=16 warmup failed: " << err << "\n";
      return 1;
    }
    engine.kprof_reset();
    const int32_t v_iters = 8;
    const auto tv0 = std::chrono::steady_clock::now();
    for (int32_t it = 0; it < v_iters; ++it) {
      if (!engine.forward_tree_verify(0, plan, verify_logits, err)) {
        std::cerr << "verify M=16 failed: " << err << "\n";
        return 1;
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    const double per_step = ms / v_iters;
    std::cout << "  verify M=16 : " << std::fixed << std::setprecision(2)
              << per_step << " ms/step  (ceiling=" << (1000.0 * 16.0 / std::max(1e-3, per_step))
              << " tok/s @ 16/step)\n";
    engine.kprof_dump("verify M=16 x" + std::to_string(v_iters));
    if (opts.bench_profile) {
      const auto pt = engine.last_phase_timings();
      std::cout << "    phases    : attn=" << pt.attn_ms << "ms mlp=" << pt.mlp_ms
                << "ms lm_head=" << pt.lm_head_ms << "ms total=" << pt.total_ms << "ms\n";
    }
  }

  // 2a-bis. Isolated M=64 shared-KV tree verify + unified GPU tree C=1,2,4,8 benchmarks (DFlash-2 & SoloSpec).
  const char* kBenchPrompts[8] = {
      "Write a clean C++20 lock-free ring buffer with atomic head and tail indices and explain memory ordering.",
      "Explain how a B+ tree handles node splits and leaf sibling pointers during range scans.",
      "Write a Python implementation of Dijkstra shortest path with heapq and analyze its complexity.",
      "Describe how write-ahead logging and checkpointing ensure crash recovery in a relational database.",
      "Compare epoll, kqueue, and io_uring for high-concurrency network servers on modern kernels.",
      "Write a concise Rust function that parses simple key=value INI sections without external crates.",
      "Explain cache coherence protocols like MESI and why false sharing hurts multicore throughput.",
      "Outline the mathematical derivation of flash attention online softmax tiling in one page.",
  };
  std::vector<int32_t> base_greedy_seq;
  auto run_gpu_tree_bench_suite = [&](bool is_solospec, int32_t tree_nodes, int32_t max_c) -> bool {
    struct TreeArm { const char* name; double temp; double top_p; int32_t top_k; };
    const TreeArm arms[2] = {
        {is_solospec ? "solospec-tree t=0.0" : "dflash2-tree t=0.0 ", 0.0, 1.0, 0},
        {is_solospec ? "solospec-tree t=1.0" : "dflash2-tree t=1.0 ", 1.0, 0.95, 64},
    };
    for (int32_t C : {1, 2, 4, 8, 12, 16, 32, 48}) {
      if (C > max_c) continue;
      for (const auto& arm : arms) {
        engine.reset_all_slots();
        const int32_t target_per_stream = 192;
        std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeBatchReq> reqs(static_cast<size_t>(C));
        std::vector<int32_t> gen_cnt(static_cast<size_t>(C), 0);
        std::vector<int32_t> stream_first_seq;
        const auto layout = kps::keel::muse_tree::plan_batched_tree_layout(
            C, tree_nodes, (opts.verify_bucket > 0) ? opts.verify_bucket : 64);
        if (layout.per_stream_nodes < (is_solospec ? 8 : 2)) continue;
        for (int32_t b = 0; b < C; ++b) {
          std::vector<int32_t> ptoks;
          if (tok.loaded && tok.encode_ready) {
            const std::string ptxt = std::string("<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.<|eot|><|start|>user<|message|>") +
                                     kBenchPrompts[static_cast<size_t>(b) % (sizeof(kBenchPrompts) / sizeof(kBenchPrompts[0]))] + "<|eot|><|start|>assistant";
            auto u64s = kps::keel::tokenize(tok, ptxt, false, true);
            for (auto id : u64s) ptoks.push_back(static_cast<int32_t>(id));
          }
          if (ptoks.size() < 8u) {
            ptoks = {200000, 1000 + b * 17, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008};
          }
          int32_t first_tok = 0;
          if (!engine.prefill_slot(b, ptoks, first_tok, nullptr, err)) {
            std::cerr << arm.name << " bench prefill failed: " << err << "\n";
            return false;
          }
          reqs[static_cast<size_t>(b)].slot_id = b;
          reqs[static_cast<size_t>(b)].anchor_tok = first_tok;
          reqs[static_cast<size_t>(b)].max_nodes = layout.per_stream_nodes;
          reqs[static_cast<size_t>(b)].max_accept = layout.per_stream_nodes;
          reqs[static_cast<size_t>(b)].gumbel_seed = 42ull + static_cast<uint64_t>(b) * 1337ull;
          if (b == 0) stream_first_seq.push_back(first_tok);
          if (C == 1 && arm.temp <= 1e-6 && base_greedy_seq.empty()) {
            base_greedy_seq.push_back(first_tok);
            int32_t mc = first_tok;
            for (int32_t i = 0; i < 64; ++i) {
              const int32_t one[1] = {mc};
              if (!engine.prefill_slot(0, one, mc, nullptr, err)) break;
              base_greedy_seq.push_back(mc);
              if (mc == engine.arch().eos_token_id || mc == engine.arch().eot_token_id) break;
            }
            engine.reset_slot(0);
            if (!engine.prefill_slot(0, ptoks, first_tok, nullptr, err)) return false;
            reqs[0].anchor_tok = first_tok;
          }
        }
        kps::keel::muse_tree::MuseTreeVerifySampling sv{};
        sv.eos_token_id = engine.arch().eos_token_id;
        sv.eot_token_id = engine.arch().eot_token_id;
        sv.max_accept = layout.per_stream_nodes;
        sv.temperature = static_cast<float>(arm.temp);
        sv.top_p = static_cast<float>(arm.top_p);
        sv.top_k = arm.top_k;
        sv.greedy = (arm.temp <= 1e-6);
        sv.coupled_gumbel = opts.coupled_gumbel;

        std::vector<kps::keel::MuseGlimmerEngine::DFlash2TreeStepResult> outs;
        auto run_step = [&]() {
          return is_solospec
              ? engine.solospec_tree_decode_batch(reqs, sv, outs, err)
              : engine.dflash2_tree_decode_batch(reqs, sv, outs, err);
        };
        if (!run_step()) {
          std::cerr << arm.name << " C=" << C << " warmup failed: " << err << "\n";
          return false;
        }
        for (int32_t b = 0; b < C; ++b) {
          reqs[static_cast<size_t>(b)].anchor_tok = outs[static_cast<size_t>(b)].next_anchor;
          if (b == 0) {
            for (int32_t t : outs[0].committed_tokens) stream_first_seq.push_back(t);
          }
        }
        engine.kprof_reset();
        int32_t steps = 0, total_toks = 0, total_acc = 0, total_prop = 0;
        double d_sum = 0.0, v_sum = 0.0;
        const auto tb0 = std::chrono::steady_clock::now();
        bool any_done = false;
        while (!any_done) {
          if (!run_step()) {
            std::cerr << arm.name << " C=" << C << " step failed: " << err << "\n";
            return false;
          }
          ++steps;
          d_sum += outs[0].draft_ms;
          v_sum += outs[0].verify_ms;
          for (int32_t b = 0; b < C; ++b) {
            const auto& o = outs[static_cast<size_t>(b)];
            const int32_t nt = static_cast<int32_t>(o.committed_tokens.size());
            gen_cnt[static_cast<size_t>(b)] += nt;
            total_toks += nt;
            total_acc += o.n_accepted;
            total_prop += std::max(0, o.n_nodes - 1);
            reqs[static_cast<size_t>(b)].anchor_tok = o.next_anchor;
            if (b == 0) {
              for (int32_t t : o.committed_tokens) stream_first_seq.push_back(t);
            }
            if (o.finished_eos || gen_cnt[static_cast<size_t>(b)] >= target_per_stream) any_done = true;
          }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        const double agg_tps = (ms > 0.0) ? (1000.0 * total_toks / ms) : 0.0;
        const double mean_acc = (steps > 0) ? (static_cast<double>(total_toks) / (steps * C)) : 0.0;
        std::cout << "  " << arm.name << " C=" << C << " (V=" << reqs[0].max_nodes << ") : "
                  << std::fixed << std::setprecision(2)
                  << agg_tps << " agg tok/s  (" << (agg_tps / C) << "/stream, "
                  << (ms / std::max(1, steps)) << " ms/step, mean_tok/step=" << mean_acc
                  << ", acc=" << (100.0 * total_acc / std::max(1, total_prop)) << "%"
                  << ", d=" << (d_sum / std::max(1, steps)) << "ms, v=" << (v_sum / std::max(1, steps)) << "ms)\n";
        engine.kprof_dump(std::string(arm.name) + " C=" + std::to_string(C) + " steps=" + std::to_string(steps));
        if (C == 1 && arm.temp <= 1e-6 && !base_greedy_seq.empty()) {
          size_t n_cmp = std::min(base_greedy_seq.size(), stream_first_seq.size());
          size_t matched = 0;
          while (matched < n_cmp && base_greedy_seq[matched] == stream_first_seq[matched]) ++matched;
          std::cout << "    greedy_parity vs M=1 base: " << matched << "/" << n_cmp << " exact tokens";
          if (matched < n_cmp) {
            std::cout << " (first diff @" << matched << ": base=" << base_greedy_seq[matched]
                      << " tree=" << stream_first_seq[matched] << ")";
          }
          std::cout << "\n";
        }
      }
    }
    return true;
  };
  if ((engine.has_dflash2_gpu_tree() || engine.has_solospec_gpu_tree()) &&
      opts.max_batch >= 64 && opts.ctx >= 256) {
    engine.reset_all_slots();
    std::vector<int32_t> seed(64);
    for (size_t i = 0; i < seed.size(); ++i) seed[i] = 1000 + static_cast<int32_t>(i % 4096);
    int32_t cur = 0;
    if (!engine.prefill_slot(0, seed, cur, nullptr, err)) {
      std::cerr << "verify M=64 seed prefill failed: " << err << "\n";
      return 1;
    }
    kps::keel::muse_tree::MuseTreePlan plan64{};
    plan64.base_pos = engine.slot_pos(0);
    plan64.n_nodes = 64;
    plan64.token_ids[0] = cur;
    plan64.parent_idx[0] = -1;
    for (int32_t i = 1; i < 64; ++i) {
      plan64.token_ids[static_cast<size_t>(i)] = 1000 + i;
      plan64.parent_idx[static_cast<size_t>(i)] = (i < 16) ? (i - 1) : ((i - 1) / 4);
    }
    if (plan64.rebuild_metadata() && plan64.validate()) {
      kps::keel::muse_tree::MuseTreeVerifySampling sv{};
      sv.eos_token_id = engine.arch().eos_token_id;
      sv.eot_token_id = engine.arch().eot_token_id;
      sv.greedy = true;
      sv.max_accept = 64;
      kps::keel::muse_tree::MuseTreeVerifySummary sum{};
      if (engine.forward_tree_verify64_and_compact_coupled(0, plan64, sv, sum, err)) {
        const int32_t v_iters = 8;
        double ms_sum = 0.0;
        for (int32_t it = 0; it < v_iters; ++it) {
          plan64.base_pos = engine.slot_pos(0);
          for (int32_t u = 0; u < 64; ++u) plan64.logical_pos[static_cast<size_t>(u)] = plan64.base_pos + plan64.depth[static_cast<size_t>(u)];
          const auto tv0 = std::chrono::steady_clock::now();
          if (!engine.forward_tree_verify64_and_compact_coupled(0, plan64, sv, sum, err)) break;
          ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        }
        const double per_step = ms_sum / v_iters;
        std::cout << "  verify M=64 : " << std::fixed << std::setprecision(2)
                  << per_step << " ms/step  (shared-KV TQ4 + coupled verify + compact64)\n";
      } else {
        std::cerr << "verify M=64 warmup skipped: " << err << "\n";
        err.clear();
      }
    }
  }
  if (engine.has_dflash2_gpu_tree() && opts.dflash_tree_max_nodes() > 0 && opts.max_batch >= 64 && opts.ctx >= 256) {
    // Compare legacy linear DFlash-2 (exact dense lm_head, V=16 chain) on Prompt 0!
    {
      engine.reset_all_slots();
      std::vector<int32_t> ptoks;
      if (tok.loaded && tok.encode_ready) {
        const std::string ptxt = std::string("<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.<|eot|><|start|>user<|message|>") +
                                 kBenchPrompts[0] + "<|eot|><|start|>assistant";
        auto u64s = kps::keel::tokenize(tok, ptxt, false, true);
        for (auto id : u64s) ptoks.push_back(static_cast<int32_t>(id));
      }
      int32_t first_tok = 0;
      if (!ptoks.empty() && engine.prefill_slot(0, ptoks, first_tok, nullptr, err)) {
        base_greedy_seq.push_back(first_tok);
        int32_t mc = first_tok;
        for (int32_t i = 0; i < 64; ++i) {
          const int32_t one[1] = {mc};
          if (!engine.prefill_slot(0, one, mc, nullptr, err)) break;
          base_greedy_seq.push_back(mc);
          if (mc == engine.arch().eos_token_id || mc == engine.arch().eot_token_id) break;
        }
        engine.reset_slot(0);
        if (engine.prefill_slot(0, ptoks, first_tok, nullptr, err)) {
          std::vector<int32_t> lin_seq = {first_tok};
          int32_t cur_a = first_tok, steps = 0, tot_tok = 0, tot_acc = 0, tot_dr = 0;
          double d_sum = 0.0, v_sum = 0.0;
          // Match dflash2-tree apples-to-apples: warm up step 1 before timing 192 tokens!
          kps::keel::MuseGlimmerEngine::DFlash2StepResult wsr{};
          if (engine.dflash2_decode_step(0, cur_a, 15, wsr, err)) {
            for (int32_t t : wsr.committed_tokens) lin_seq.push_back(t);
            cur_a = wsr.next_anchor;
          }
          const auto tl0 = std::chrono::steady_clock::now();
          while (tot_tok < 192) {
            kps::keel::MuseGlimmerEngine::DFlash2StepResult sr{};
            if (!engine.dflash2_decode_step(0, cur_a, 15, sr, err)) break;
            ++steps;
            tot_acc += sr.n_accepted;
            tot_dr += sr.n_drafted;
            d_sum += sr.draft_ms;
            v_sum += sr.verify_ms;
            for (int32_t t : sr.committed_tokens) {
              lin_seq.push_back(t);
              ++tot_tok;
            }
            cur_a = sr.next_anchor;
            if (cur_a == engine.arch().eos_token_id || cur_a == engine.arch().eot_token_id) break;
          }
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
          size_t n_cmp = std::min(base_greedy_seq.size(), lin_seq.size()), matched = 0;
          while (matched < n_cmp && base_greedy_seq[matched] == lin_seq[matched]) ++matched;
          std::cout << "  dflash2-linear C=1 (V=16): " << std::fixed << std::setprecision(2)
                    << (ms > 0.0 ? 1000.0 * tot_tok / ms : 0.0) << " tok/s  ("
                    << (ms / std::max(1, steps)) << " ms/step, mean_tok/step="
                    << (static_cast<double>(tot_tok) / std::max(1, steps))
                    << ", acc=" << (100.0 * tot_acc / std::max(1, tot_dr)) << "%"
                    << ", d=" << (d_sum / std::max(1, steps)) << "ms, v=" << (v_sum / std::max(1, steps)) << "ms)\n"
                    << "    greedy_parity vs M=1 base: " << matched << "/" << n_cmp << " exact tokens\n";
        }
      }
    }
    if (!run_gpu_tree_bench_suite(
            /*is_solospec=*/false, opts.dflash_tree_max_nodes(),
            std::min<int32_t>(kps::keel::muse_tree::kMuseMaxTreeStreams, opts.slots))) {
      return 1;
    }
  }

  // 2b. SoloSpec speculative decode benchmarks (GPU 64-node Coupled Gumbel-Max tree + legacy arms)
  const int32_t ss_eff_nodes = (opts.verify_bucket > 0)
      ? std::min(opts.solospec_tree_nodes, opts.verify_bucket)
      : opts.solospec_tree_nodes;
  if (engine.has_solospec() && engine.has_solospec_gpu_tree() && ss_eff_nodes > 0 &&
      opts.max_batch >= ss_eff_nodes && opts.ctx >= 256) {
    const int32_t ss_b_blk = std::max<int32_t>(1, engine.solospec_config().block_size);
    const int32_t ss_max_c = std::min<int32_t>({8, opts.slots, engine.lm_head_shortlist_max_sparse_rows() / ss_b_blk});
    if (!run_gpu_tree_bench_suite(/*is_solospec=*/true, opts.solospec_tree_nodes, ss_max_c)) {
      return 1;
    }
  }
  if (engine.has_solospec()) {
    std::vector<int32_t> ss_seed;
    if (tok.loaded && tok.encode_ready) {
      const std::string prompt_txt =
          "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.<|eot|>"
          "<|start|>user<|message|>Write a clean C++20 ring buffer with push and pop.<|eot|>"
          "<|start|>assistant";
      auto u64s = kps::keel::tokenize(tok, prompt_txt, /*add_special=*/false, /*parse_special=*/true);
      ss_seed.reserve(u64s.size());
      for (auto id : u64s) ss_seed.push_back(static_cast<int32_t>(id));
    }
    if (ss_seed.size() < 8u) {
      ss_seed = {200000, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010};
    }

    struct BenchArm {
      const char* name;
      SamplingConfig cfg;
    };
    const BenchArm arms[2] = {
        {"solospec (temp=0.0)   ", SamplingConfig{0.0, 1.0, 0.0, 0, 42u, true}},
        {"solospec (card t=1.0) ", SamplingConfig{1.0, 0.95, 0.0, 64, 42u, true}},
    };
    const auto& ss_cfg = engine.solospec_config();
    const int32_t cfg_block = (opts.solospec_block > 0)
        ? std::min(opts.solospec_block, ss_cfg.block_size)
        : ss_cfg.block_size;
    const int32_t cfg_verify = effective_solospec_verify_nodes(opts, engine);

    for (const auto& arm : arms) {
      if (opts.ctx < static_cast<int32_t>(ss_seed.size()) + 96) continue;
      engine.reset_all_slots();
      int32_t cur = 0;
      std::vector<float> first_logits;
      const bool need_first = (arm.cfg.temperature > 1e-6);
      if (!engine.prefill_slot(0, ss_seed, cur, need_first ? &first_logits : nullptr, err)) {
        std::cerr << arm.name << " prefill failed: " << err << "\n";
        return 1;
      }
      std::mt19937_64 rng(arm.cfg.seed);
      if (need_first) cur = sample_logits_span(first_logits, arm.cfg, rng);

      kps::serve::InkwellPromptIndex p_index;
      if (opts.ink_prompt_reuse) p_index.reset(ss_seed);
      std::vector<int32_t> history = ss_seed;
      history.push_back(cur);
      std::vector<int32_t> gen_toks = {cur};
      kps::keel::solospec::SoloSpecCarryState carry{};
      SoloSpecVerifyCarryState verify_carry{};
      kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec carry_spec{};
      SoloSpecCarryGroupMap carry_groups{};
      std::vector<float> draft_logits, draft_hidden, verify_logits;
      kps::keel::MuseGlimmerEngine::SparseLogitsBatch draft_sparse, verify_sparse;
      const int32_t target_toks = 64;
      int32_t steps = 0, proposed_total = 0, accepted_total = 0, carry_hits = 0;
      double draft_ms_sum = 0.0, verify_ms_sum = 0.0;
      const bool use_carry_rows = solospec_carry_active(opts, engine);

      const auto t_bench0 = std::chrono::steady_clock::now();
      while (static_cast<int32_t>(gen_toks.size()) < target_toks) {
        const int32_t base_pos = engine.slot_pos(0);
        const int32_t rem_ctx = opts.ctx - base_pos;
        if (rem_ctx < ss_cfg.block_size || ss_cfg.block_size > opts.max_batch) break;

        bool step_done = false;
        if (opts.ink_prompt_reuse) {
          const int32_t rem = std::min(rem_ctx - 1, target_toks - static_cast<int32_t>(gen_toks.size()));
          int32_t prop = 0, n_acc = 0;
          double ink_ms = 0.0;
          bool stop_hit = false;
          const auto st = run_inkwell_linear_verify_step(
              engine, 0, p_index, ss_seed, history, rem,
              opts.ink_prompt_max_verify, opts.max_batch, nullptr,
              arm.cfg, rng, tok, /*allow_evict=*/false,
              verify_logits, verify_sparse,
              [&](int32_t tid) {
                if (tid == engine.arch().eos_token_id || tid == engine.arch().eot_token_id) return true;
                gen_toks.push_back(tid);
                history.push_back(tid);
                cur = tid;
                return static_cast<int32_t>(gen_toks.size()) >= target_toks;
              },
              [&]() { return static_cast<int32_t>(gen_toks.size()); },
              prop, n_acc, ink_ms, stop_hit, err);
          if (st == InkwellStepStatus::Failed) {
            std::cerr << arm.name << " verify failed: " << err << "\n";
            return 1;
          }
          if (st == InkwellStepStatus::Ok) {
            verify_ms_sum += ink_ms;
            carry.clear();
            verify_carry.clear();
            ++steps;
            proposed_total += prop;
            accepted_total += n_acc;
            step_done = true;
            if (stop_hit) break;
          }
        }
        if (step_done) continue;

        const int32_t eff_verify = std::min<int32_t>(
            {cfg_verify, kps::keel::solospec::kMaxTreeNodes, opts.max_batch, rem_ctx});
        kps::keel::solospec::VellumTreePlan plan{};
        const uint64_t hseed = arm.cfg.seed ^ (static_cast<uint64_t>(base_pos) * 0xd6e8feb86659fd93ULL);
        bool used_carried = false;
        double step_d_ms = 0.0;
        const bool want_sp_ss = can_use_sparse_solospec_verify(engine, nullptr, arm.cfg);
        if (!prepare_solospec_step_plan(
                engine, 0, cur, base_pos, cfg_block, eff_verify,
                opts.solospec_tree, opts.ink_tree_mass, ss_cfg,
                engine.has_solospec_litetree_gpu() ? nullptr : litetree,
                arm.cfg, hseed, nullptr, /*allow_evict=*/false, carry, verify_carry,
                draft_logits, draft_hidden, plan, used_carried, step_d_ms, err,
                &draft_sparse, want_sp_ss)) {
          std::cerr << arm.name << (err.empty() ? " plan build failed" : (" draft failed: " + err)) << "\n";
          return 1;
        }
        if (used_carried) ++carry_hits;
        draft_ms_sum += step_d_ms;

        double step_v_ms = 0.0;
        bool ver_used_sp = false;
        const bool want_carry_rows =
            use_carry_rows && (target_toks - static_cast<int32_t>(gen_toks.size()) - plan.n_nodes >= 2);
        if (!forward_solospec_verify_with_carry_or_evict(
                engine, 0, plan, want_carry_rows, cfg_block, opts.solospec_carry_budget,
                opts.max_batch, opts.ctx, ss_cfg, /*allow_evict=*/false,
                carry_spec, carry_groups, verify_logits, step_v_ms, err,
                &verify_sparse, want_sp_ss, &ver_used_sp)) {
          std::cerr << arm.name << " tree verify failed: " << err << "\n";
          return 1;
        }
        verify_ms_sum += step_v_ms;

        std::array<int32_t, kps::keel::solospec::kMaxTreeNodes> acc_path{};
        int32_t keep_cnt = 0, n_acc = 0, last_nd = 0;
        bool stop_hit = false;
        auto commit_fn = [&](int32_t tid) {
          if (tid == engine.arch().eos_token_id || tid == engine.arch().eot_token_id) {
            stop_hit = true;
            return true;
          }
          gen_toks.push_back(tid);
          history.push_back(tid);
          cur = tid;
          if (static_cast<int32_t>(gen_toks.size()) >= target_toks) {
            stop_hit = true;
            return true;
          }
          return false;
        };
        if (ver_used_sp) {
          walk_solospec_tree_verify_sparse(
              plan, verify_sparse, arm.cfg, rng, commit_fn, acc_path, keep_cnt, n_acc, last_nd);
        } else {
          walk_solospec_tree_verify(
              plan, verify_logits, V, nullptr, arm.cfg, rng, tok, commit_fn,
              acc_path, keep_cnt, n_acc, last_nd);
        }
        (void)update_solospec_verify_carry_after_walk(
            plan, last_nd, carry_groups,
            verify_logits, V, stop_hit, ss_cfg, carry, verify_carry,
            ver_used_sp ? &verify_sparse : nullptr);
        if (!engine.compact_tree_kv(
                0, plan,
                std::span<const int32_t>(acc_path.data(), static_cast<size_t>(keep_cnt)),
                err)) {
          std::cerr << arm.name << " compact failed: " << err << "\n";
          return 1;
        }
        ++steps;
        proposed_total += (plan.n_nodes - 1);
        accepted_total += n_acc;
        if (stop_hit) break;
      }
      const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bench0).count();
      const int32_t step_toks = std::max<int32_t>(0, static_cast<int32_t>(gen_toks.size()) - 1);
      const double mean_acc = (steps > 0) ? (static_cast<double>(step_toks) / steps) : 0.0;
      const double tps = (wall_ms > 0.0) ? (1000.0 * step_toks / wall_ms) : 0.0;
      const double ms_step = (steps > 0) ? (wall_ms / steps) : 0.0;
      std::cout << "  " << arm.name << " : " << std::fixed << std::setprecision(2)
                << tps << " tok/s  (" << ms_step << " ms/step, mean_accepted_tok_per_step="
                << mean_acc << ", acc=" << (100.0 * accepted_total / std::max(1, proposed_total))
                << "%, carry_hits=" << carry_hits
                << ", draft=" << (draft_ms_sum / std::max(1, steps))
                << "ms, verify=" << (verify_ms_sum / std::max(1, steps)) << "ms)\n";
    }
  }

  // 2c. Long-context single-slot decode at ctx=5120 (exercises FlashDecoding Split-K across full+SWA layers)
  if (opts.ctx >= 5120 + 64) {
    engine.reset_all_slots();
    std::vector<int32_t> prompt(5120);
    for (int32_t i = 0; i < 5120; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i % 4096);
    int32_t cur = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    if (!engine.prefill_slot(0, prompt, cur, nullptr, err)) {
      std::cerr << "ctx5120 prefill failed: " << err << "\n";
      return 1;
    }
    const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    const int32_t n_gen = 32;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < n_gen; ++i) {
      const int32_t one[1] = {cur};
      if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
        std::cerr << "tg32@5k failed: " << err << "\n";
        return 1;
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  pp5120      : " << std::fixed << std::setprecision(2)
              << (1000.0 * 5120 / pms) << " tok/s  (" << pms << " ms)\n";
    std::cout << "  tg 32 @5k   : " << std::fixed << std::setprecision(2)
              << (1000.0 * n_gen / ms) << " tok/s  (" << ms << " ms, " << (ms / n_gen) << " ms/tok)\n";
  }

  // 3. Multi-slot batched decode (B=2, 4, 8, 16, 28, 32, 48, 64, 96 up to opts.slots)
  for (int32_t B : {2, 4, 8, 16, 28, 32, 48, 64, 96}) {
    if (B > opts.slots) continue;
    engine.kprof_reset();
    engine.reset_all_slots();
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      sids[static_cast<size_t>(b)] = b;
      std::vector<int32_t> seed = {200000, 1000 + b * 10, 1001 + b * 10, 1002 + b * 10};
      int32_t nt = 0;
      if (!engine.prefill_slot(b, seed, nt, nullptr, err)) {
        std::cerr << "batch prefill failed: " << err << "\n";
        return 1;
      }
      toks[static_cast<size_t>(b)] = nt;
    }
    const int32_t steps = 32;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> out_am;
    kps::keel::MuseGlimmerEngine::SparseLogitsBatch sp_logits;
    const bool use_sparse = engine.lm_head_shortlist_active();
    for (int32_t s = 0; s < steps; ++s) {
      bool ok = false;
      if (use_sparse) {
        bool used_sp = false;
        ok = engine.decode_slots_batch_sparse(sids, toks, out_am, sp_logits, nullptr, used_sp, err);
      } else {
        ok = engine.decode_slots_batch(sids, toks, out_am, nullptr, err);
      }
      if (!ok) {
        std::cerr << "batch decode B=" << B << " failed: " << err << "\n";
        if (engine.ze_device_faulted()) { std::fflush(nullptr); ::_exit(1); }
        return 1;
      }
      toks = out_am;
    }
    if (B == 16 || B == 32 || B == 48 || B == 64) {
      engine.kprof_dump("tg32 B=" + std::to_string(B));
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double agg = (ms > 0.0) ? (1000.0 * (steps * B) / ms) : 0.0;
    const double per_slot = agg / B;
    const bool meets_floor = (opts.min_slot_tps <= 0.0) || (per_slot >= opts.min_slot_tps);
    if (meets_floor) {
      knee_b = B;
      knee_tps = per_slot;
    }
    std::cout << "  tg 32 (B=" << B << ") : " << std::fixed << std::setprecision(2)
              << agg << " agg tok/s  (" << per_slot << " tok/s/slot, " << ms << " ms)  ["
              << (meets_floor ? "OK" : "BELOW_FLOOR") << "]\n";
    if (engine.pp_active() && B >= engine.pp_stage_count() &&
        (B == 16 || B == 28 || B == 32 || B == 48 || B == 64 || B == 96)) {
      std::vector<int32_t> sync_final = toks;
      engine.reset_all_slots();
      std::vector<int32_t> rtoks(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        std::vector<int32_t> seed = {200000, 1000 + b * 10, 1001 + b * 10, 1002 + b * 10};
        int32_t nt = 0;
        if (!engine.prefill_slot(b, seed, nt, nullptr, err)) {
          std::cerr << "ring prefill failed: " << err << "\n";
          return 1;
        }
        rtoks[static_cast<size_t>(b)] = nt;
      }
      int64_t rtot = 0;
      const auto tr0 = std::chrono::steady_clock::now();
      if (!engine.decode_pp_ring_steps(sids, rtoks, steps, rtot, err)) {
        std::cerr << "ring decode B=" << B << " failed: " << err << "\n";
        return 1;
      }
      const double rms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      const double ragg = (rms > 0.0) ? (1000.0 * static_cast<double>(rtot) / rms) : 0.0;
      const double rps = ragg / B;
      const bool rmatch = (rtoks == sync_final);
      const bool rfloor = (opts.min_slot_tps <= 0.0) || (rps >= opts.min_slot_tps);
      if (rfloor && rps > knee_tps) {
        knee_b = B;
        knee_tps = rps;
      }
      std::cout << "  tg 32 ring (B=" << B << ") : " << std::fixed << std::setprecision(2)
                << ragg << " agg tok/s  (" << rps << " tok/s/slot, " << rms << " ms, parity="
                << (rmatch ? "EXACT" : "DIFF") << ")  ["
                << (rfloor ? "OK" : "BELOW_FLOOR") << "]\n";
    }
  }

  std::cout << "  concurrency_knee : max_B=" << knee_b
            << " @ " << std::fixed << std::setprecision(2) << knee_tps
            << " tok/s/slot (floor=" << opts.min_slot_tps
            << " tok/s/slot, slots=" << opts.slots << ")\n";
  const auto peak_mem = engine.memory_stats();
  engine.reset_all_slots();
  const auto idle_mem = engine.memory_stats();
  std::cout << "  elastic_kv  : reserved=" << std::fixed << std::setprecision(1)
            << (idle_mem.kv_reserved_bytes / (1024.0 * 1024.0)) << " MiB"
            << "  peak_active=" << ((peak_mem.kv_full_resident_bytes + peak_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << " MiB"
            << "  after_reset=" << ((idle_mem.kv_full_resident_bytes + idle_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << " MiB"
            << "  pool_limit=" << (idle_mem.kv_pool_limit_bytes / (1024.0 * 1024.0)) << " MiB"
            << " (" << idle_mem.kv_pool_tokens << " tok)\n";
  return 0;
}

bool test_muse_tree_wave() {
  const char* argv[] = {"annul_muse_serve", "--self-test", "--mixed-tree", "--no-mixed-tree"};
  for (int argc : {2, 3, 4}) {
    CliOptions opts{};
    std::string err;
    if (!parse_cli(argc, const_cast<char**>(argv), opts, err) || opts.mixed_tree != (argc == 3)) return false;
  }
  {
    const char* only_argv[] = {"annul_muse_serve", "--self-test", "--bench-prefill-only"};
    CliOptions only_opts{};
    std::string only_err;
    if (!parse_cli(3, const_cast<char**>(only_argv), only_opts, only_err) || !only_opts.bench ||
        !only_opts.bench_prefill_only || only_opts.serve) return false;
    const char* normal_argv[] = {"annul_muse_serve", "--self-test", "--bench"};
    CliOptions normal_opts{};
    std::string normal_err;
    if (!parse_cli(3, const_cast<char**>(normal_argv), normal_opts, normal_err) || !normal_opts.bench ||
        normal_opts.bench_prefill_only || normal_opts.serve) return false;
  }
  {
    const char* pp_argv[] = {"annul_muse_serve", "--self-test",
                             "--pp-devices", "05:00.0,09:00.0,86:00.0",
                             "--pp-layers", "24,14,14"};
    CliOptions pp_opts{};
    std::string pp_err;
    if (!parse_cli(6, const_cast<char**>(pp_argv), pp_opts, pp_err) ||
        pp_opts.pp_devices.size() != 3u || pp_opts.pp_layers.size() != 3u ||
        pp_opts.pp_layers[0] != 24 || pp_opts.pp_layers[1] != 14 || pp_opts.pp_layers[2] != 14) {
      return false;
    }
  }
  const char* resume[] = {"annul_muse_serve", "--self-test", "--dflash-resume-sampled",
                          "--assistant", "model", "--mixed-tree"};
  for (int argc : {2, 3, 5, 6}) {
    CliOptions opts{};
    std::string err;
    const bool valid = parse_cli(argc, const_cast<char**>(resume), opts, err);
    if (valid != (argc == 2 || argc == 5) ||
        (valid && (opts.dflash_resume_sampled != (argc == 5) || opts.dflash_live_tail))) return false;
  }
  ParsedChatRequest seeded{};
  seeded.sampling.seeded = true;
  seeded.sampling.seed = 0;
  MuseJob first("seed-a", 1, {}, seeded, {});
  MuseJob second("seed-b", 2, {}, seeded, {});
  if (first.sampling_seed != 0 || second.sampling_seed != 0 ||
      first.rng() != std::mt19937_64{0}() || !tree_job_eligible(first, false)) return false;
  MuseJob unseeded_a("a", 3, {}, {}, {});
  MuseJob unseeded_b("b", 4, {}, {}, {});
  if (unseeded_a.sampling_seed == unseeded_b.sampling_seed ||
      unseeded_a.rng() != std::mt19937_64{unseeded_a.sampling_seed}()) return false;
  if (tree_job_eligible(first, true)) return false;
  first.req.stop_seqs = {"stop"};  // from here on, the caller that cannot draft
  if (tree_job_eligible(first, false)) return false;
  {
    ParsedChatRequest sampled = seeded;
    sampled.sampling.temperature = 1.0;
    MuseJob peer("sampled", 4, {}, sampled, {});
    seeded.sampling.temperature = 0.0;
    MuseJob greedy("greedy", 5, {}, seeded, {});
    DFlashFallback keep;
    if (keep.can_resume()) return false;
    keep.observe(peer, false);
    if (keep.can_resume()) return false;
    keep.observe(peer, true);
    if (!keep.can_resume()) return false;
    keep.observe(greedy, false);
    if (keep.can_resume()) return false;
    DFlashFallback reverse;
    reverse.observe(greedy, true);
    reverse.observe(peer, true);
    if (reverse.can_resume()) return false;
  }

  // A caller that cannot draft may be anywhere in a non-contiguous, rotated wave.
  const std::array<int32_t, 8> ids{19, 0, 12, 4, 6, 8, 7, 2};
  std::array<const SamplingConfig*, 8> choices{};
  for (size_t n = 2; n <= ids.size(); ++n) {
    const auto slots = std::span(ids).first(n);
    const auto params = std::span(choices).first(n);
    for (unsigned bits = 0; bits < (1u << n); ++bits) {
      for (size_t i = 0; i < n; ++i) {
        const auto& job = (bits & (1u << i)) ? first : second;
        choices[i] = tree_job_eligible(job, false) ? &job.req.sampling : nullptr;
      }
      const auto wave = plan_muse_tree_wave(slots, params, true);
      const auto control = plan_muse_tree_wave(slots, params, false);
      if (control.n_tree != (bits ? 0u : n)) return false;
      const auto ordinary = plan_muse_tree_wave(slots, params, CliOptions{}.mixed_tree);
      if (ordinary.n_tree != control.n_tree || ordinary.n_plain != control.n_plain) return false;
      if (bits == (1u << n) - 1u) {
        if (wave.n_tree || wave.n_plain) return false;
        continue;  // no fast cohort: existing fallback owns the whole wave
      }
      size_t ti = 0, pi = 0;
      for (size_t i = 0; i < n; ++i) {
        if ((choices[i] ? wave.tree[ti++] : wave.plain[pi++]) != ids[i]) return false;
      }
      if (ti != wave.n_tree || pi != wave.n_plain) return false;
      for (int status : {0, 507, 503}) {
        std::vector<int32_t> pending(slots.begin(), slots.end());
        std::vector<int32_t> failed;
        wave.leave_exact_peers(pending, status, [&](int32_t sid, int code) {
          if (code != status) failed.push_back(-1);
          failed.push_back(sid);
        });
        const auto want_pending = status == 503 ? 0u : wave.n_plain;
        const auto want_failed = status == 0 ? 0u : (status == 507 ? wave.n_tree : n);
        if (pending.size() != want_pending || failed.size() != want_failed) return false;
        if (!std::equal(pending.begin(), pending.end(), wave.plain.begin())) return false;
        if (status == 503 && !std::equal(failed.begin(), failed.end(), slots.begin())) return false;
        if (status == 507 && !std::equal(failed.begin(), failed.end(), wave.tree.begin())) return false;
      }
    }
  }
  auto other = second.req.sampling;
  other.top_p = 0.8;
  choices = {&other, &second.req.sampling, nullptr, &second.req.sampling};
  const auto split = plan_muse_tree_wave(std::span(ids).first(4), std::span(choices).first(4), true);
  if (split.n_tree != 2 || split.tree[0] != 0 || split.tree[1] != 4 ||
      split.n_plain != 2 || split.plain[0] != 19 || split.plain[1] != 12) return false;
  other = second.req.sampling;
  other.seed = 123;
  if (!tree_sampling_compatible(other, second.req.sampling)) return false;
  other.top_k = 32;
  if (tree_sampling_compatible(other, second.req.sampling)) return false;

  // Verify --verify-bucket 128 and 256 CLI parsing + rejection of non-power buckets.
  for (const char* vb : {"16", "32", "64", "128", "256"}) {
    const char* argv[] = {"annul_muse_serve", "--self-test", "--verify-bucket", vb};
    CliOptions o{};
    std::string e;
    if (!parse_cli(4, const_cast<char**>(argv), o, e) || o.verify_bucket != std::atoi(vb)) return false;
  }
  {
    const char* argv[] = {"annul_muse_serve", "--self-test", "--verify-bucket", "192"};
    CliOptions o{};
    std::string e;
    if (parse_cli(4, const_cast<char**>(argv), o, e)) return false;
  }
  // Verify --spec-min-verify-nodes and --pp-spec-max-conc CLI parsing & validation.
  {
    const char* ok_min[] = {"annul_muse_serve", "--self-test", "--spec-min-verify-nodes", "5",
                            "--pp-spec-max-conc", "24"};
    CliOptions o{};
    std::string e;
    if (!parse_cli(6, const_cast<char**>(ok_min), o, e) ||
        o.spec_min_verify_nodes != 5 || o.pp_spec_max_conc != 24) return false;
    const char* ok_zero[] = {"annul_muse_serve", "--self-test", "--spec-min-verify-nodes", "0",
                             "--pp-spec-max-conc", "0"};
    o = CliOptions{};
    if (!parse_cli(6, const_cast<char**>(ok_zero), o, e) ||
        o.spec_min_verify_nodes != 0 || o.pp_spec_max_conc != 0) return false;
    const char* bad_min1[] = {"annul_muse_serve", "--self-test", "--spec-min-verify-nodes", "1"};
    if (parse_cli(4, const_cast<char**>(bad_min1), o, e)) return false;
    const char* bad_min65[] = {"annul_muse_serve", "--self-test", "--spec-min-verify-nodes", "65"};
    if (parse_cli(4, const_cast<char**>(bad_min65), o, e)) return false;
    const char* bad_pp_lo[] = {"annul_muse_serve", "--self-test", "--pp-spec-max-conc", "-2"};
    if (parse_cli(4, const_cast<char**>(bad_pp_lo), o, e)) return false;
    const char* bad_pp_hi[] = {"annul_muse_serve", "--self-test", "--pp-spec-max-conc", "129"};
    if (parse_cli(4, const_cast<char**>(bad_pp_hi), o, e)) return false;
  }

  // Verify high-concurrency MuseTreeWave (C=16, 48, 96) with mixed-tree splitting.
  for (size_t n : {size_t{16}, size_t{48}, size_t{96}}) {
    std::vector<int32_t> big_sids(n);
    std::vector<const SamplingConfig*> big_elig(n);
    for (size_t i = 0; i < n; ++i) {
      big_sids[i] = static_cast<int32_t>(i);
      big_elig[i] = (i % 6 == 0) ? nullptr : &second.req.sampling;
    }
    const auto w_mix = plan_muse_tree_wave(big_sids, big_elig, /*allow_split=*/true);
    const auto w_all = plan_muse_tree_wave(big_sids, big_elig, /*allow_split=*/false);
    if (w_all.n_tree != 0u || w_mix.n_tree + w_mix.n_plain != n || w_mix.n_plain != (n + 5u) / 6u) {
      return false;
    }
  }
  return true;
}

bool test_dflash_live_tail() {
  using kps::keel::muse_dflash_discard_rows;
  if (muse_dflash_discard_rows(32768, 2048, 4096, true) != 28672 ||
      muse_dflash_discard_rows(32768, 512, 2560, true) != 30208 ||
      muse_dflash_discard_rows(32768, 512, 2560, false) != 0 ||
      muse_dflash_discard_rows(32768, 0, 4096, true) != 0 ||
      muse_dflash_discard_rows(32768, 512, 0, true) != 0) return false;
  for (int ring : {17, 2560, 4096}) {
    for (int batch : {1, 16, 512, 2048}) {
      for (int n : {1, ring - 1, ring, ring + batch - 1, ring + batch, 32771}) {
        const int skip = muse_dflash_discard_rows(n, batch, ring, true);
        if (skip < 0 || skip % batch || (skip && n - skip < ring)) return false;
        std::vector<int> reference(ring, -1), retained(ring, -1);
        constexpr int start = 7919;
        for (int i = 0; i < n; ++i) {
          reference[(start + i) % ring] = start + i;
          if (i >= skip) retained[(start + i) % ring] = start + i;
        }
        if (reference != retained) return false;
      }
    }
  }
  return true;
}
bool test_dflash_move2_cli() {
  for (const char* swa_flag : {"--dflash-swa-window", "--dflash-swa-cap"}) {
    CliOptions o{};
    std::string e;
    const char* argv[] = {"annul_muse_serve", "--self-test", swa_flag, "512",
                          "--dflash-kv-quant", "tq4",
                          "--assistant-fitq2-gguf", "/tmp/df_t3.gguf"};
    if (!parse_cli(8, const_cast<char**>(argv), o, e) ||
        o.dflash_swa_window != 512 ||
        o.dflash_kv_quant != kps::keel::tq_kv::VellumKvQuantMode::TQ4 ||
        o.assistant_fitq2_gguf_path != "/tmp/df_t3.gguf") {
      return false;
    }
  }
  {
    CliOptions o{};
    std::string e;
    const char* bad[] = {"annul_muse_serve", "--self-test", "--dflash-kv-quant", "int9"};
    if (parse_cli(4, const_cast<char**>(bad), o, e)) return false;
  }
  for (const auto& [val, want] : std::initializer_list<std::pair<const char*, kps::keel::MuseEmbedOffloadMode>>{
           {"auto", kps::keel::MuseEmbedOffloadMode::Auto},
           {"gpu", kps::keel::MuseEmbedOffloadMode::Gpu},
           {"host", kps::keel::MuseEmbedOffloadMode::Host},
       }) {
    CliOptions o{};
    std::string e;
    const char* argv[] = {"annul_muse_serve", "--self-test", "--embed-offload", val};
    if (!parse_cli(4, const_cast<char**>(argv), o, e) || o.embed_offload != want) return false;
  }
  {
    CliOptions o{};
    std::string e;
    const char* bad[] = {"annul_muse_serve", "--self-test", "--embed-offload", "disk"};
    if (parse_cli(4, const_cast<char**>(bad), o, e)) return false;
  }
  return true;
}

bool test_pp_ring_pending_admission_guard() {
  // Full active wave at governor cap: waiting pending_ work must NOT abort round 0.
  if (should_break_pp_ring_for_pending(/*stop=*/false, /*has_pending=*/true,
                                       /*active_jobs=*/9, /*effective_cap=*/9,
                                       /*has_idle_slot=*/true)) {
    return false;
  }
  // Active wave above cap (after governor shrink): must NOT break while still full.
  if (should_break_pp_ring_for_pending(false, true, 12, 9, true)) return false;
  // No idle slot available: cannot admit pending work, must NOT break.
  if (should_break_pp_ring_for_pending(false, true, 4, 9, false)) return false;
  // Nothing pending: must NOT break.
  if (should_break_pp_ring_for_pending(false, false, 4, 9, true)) return false;
  // Under cap AND idle slot exists AND pending work exists: MUST break to admit.
  if (!should_break_pp_ring_for_pending(false, true, 8, 9, true)) return false;
  // Under cap with idle slot & pending work, but KV pool is full: must NOT abort ring on round 0.
  if (should_break_pp_ring_for_pending(false, true, 7, 8, true, /*has_kv_headroom=*/false)) return false;
  // Shutdown MUST always break immediately even at full capacity or KV-blocked.
  if (!should_break_pp_ring_for_pending(true, false, 9, 9, false)) return false;
  if (!should_break_pp_ring_for_pending(true, true, 9, 9, true, false)) return false;
  return true;
}

int run_self_test() {
  if (!test_dflash_live_tail()) {
    std::cerr << "[annul_muse] self-test failed: DFlash prefill ring coverage\n";
    return 1;
  }
  if (!test_dflash_move2_cli()) {
    std::cerr << "[annul_muse] self-test failed: DFlash-2 Move #2 CLI flags\n";
    return 1;
  }
  if (!test_muse_tree_wave()) {
    std::cerr << "[annul_muse] self-test failed: request RNG or mixed tree cohort\n";
    return 1;
  }
  if (!test_pp_ring_pending_admission_guard()) {
    std::cerr << "[annul_muse] self-test failed: PP cohort ring pending admission guard\n";
    return 1;
  }
  const std::string& boot = process_boot_nonce();
  if (boot.empty()) {
    std::cerr << "[annul_muse] self-test failed: empty boot nonce\n";
    return 1;
  }

  std::unordered_set<std::string> seen_nonstream;
  std::unordered_set<std::string> seen_stream;
  const std::string raw =
      "<|start|>assistant to=tool_a<|message|>{\"x\":1}<|eom|>"
      "<|start|>assistant to=tool_b<|message|>{\"y\":2}<|eom|>";

  for (int turn = 0; turn < 2; ++turn) {
    const uint64_t seq = g_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string comp_id = "chatcmpl-muse-" + boot + "-" + std::to_string(seq);

    const auto parsed = parse_muse_channels(raw);
    if (parsed.tool_calls.size() != 2u) {
      std::cerr << "[annul_muse] self-test failed: expected 2 parsed tool calls\n";
      return 1;
    }
    const std::string body = format_muse_chat_completion_json(
        comp_id, seq, "muse-glimmer-1.5", parsed, "tool_calls", 16, 12, 0);

    MuseStreamChannelParser sp;
    std::vector<std::string> sse_events;
    int32_t tool_idx = 0;
    bool role_sent = false;
    bool had_tool = false;
    format_muse_sse_delta_events(comp_id, seq, "muse-glimmer-1.5", sp.feed(raw),
                                 tool_idx, role_sent, had_tool, sse_events);
    format_muse_sse_delta_events(comp_id, seq, "muse-glimmer-1.5", sp.finish(),
                                 tool_idx, role_sent, had_tool, sse_events);

    std::string sse_joined;
    for (const auto& ev : sse_events) sse_joined += ev;

    for (size_t i = 0; i < 2; ++i) {
      const std::string expected_id = format_muse_tool_call_id(seq, i);
      const std::string expected_prefix = "call_muse_" + boot + "_" + std::to_string(seq) + "_";
      if (expected_id.rfind(expected_prefix, 0) != 0) {
        std::cerr << "[annul_muse] self-test failed: unexpected tool call ID format: " << expected_id << "\n";
        return 1;
      }
      if (body.find(expected_id) == std::string::npos || sse_joined.find(expected_id) == std::string::npos) {
        std::cerr << "[annul_muse] self-test failed: missing ID " << expected_id << " in formatted output\n";
        return 1;
      }
      if (!seen_nonstream.insert(expected_id).second || !seen_stream.insert(expected_id).second) {
        std::cerr << "[annul_muse] self-test failed: duplicate tool call ID " << expected_id << "\n";
        return 1;
      }
    }
  }

  // Verify transport_cancelled disconnects abort both streaming SSE and non-streaming waits promptly.
  {
    std::atomic<bool> peer_gone{false};
    std::atomic<bool> woken{false};
    ParsedChatRequest sreq{};
    sreq.stream = true;
    auto stream_job = std::make_shared<MuseJob>(
        "chatcmpl-cancel-stream", 101, std::vector<int32_t>{1, 2}, std::move(sreq), MuseToolConstraint{}, false);
    stream_job->transport_cancelled = [&]() { return peer_gone.load(std::memory_order_acquire); };
    MuseJobSseStream sse(stream_job, [&]() { woken.store(true, std::memory_order_release); });
    std::thread dropper([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      peer_gone.store(true, std::memory_order_release);
    });
    std::string ev;
    const auto t0 = std::chrono::steady_clock::now();
    const bool got = sse.next(&ev);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    dropper.join();
    if (got || !stream_job->cancelled.load(std::memory_order_acquire) ||
        !stream_job->is_cancelled() || !woken.load(std::memory_order_acquire) || elapsed_ms > 2000) {
      std::cerr << "[annul_muse] self-test failed: SSE transport_cancelled wait\n";
      return 1;
    }
  }
  {
    std::atomic<bool> peer_gone{false};
    std::atomic<bool> woken{false};
    ParsedChatRequest nreq{};
    nreq.stream = false;
    auto nonstream_job = std::make_shared<MuseJob>(
        "chatcmpl-cancel-wait", 102, std::vector<int32_t>{1, 2}, std::move(nreq), MuseToolConstraint{}, false);
    nonstream_job->transport_cancelled = [&]() { return peer_gone.load(std::memory_order_acquire); };
    std::thread dropper([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      peer_gone.store(true, std::memory_order_release);
    });
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = wait_for_muse_job(*nonstream_job, [&]() { woken.store(true, std::memory_order_release); });
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    dropper.join();
    if (ok || !nonstream_job->cancelled.load(std::memory_order_acquire) ||
        !nonstream_job->is_cancelled() || !woken.load(std::memory_order_acquire) || elapsed_ms > 2000) {
      std::cerr << "[annul_muse] self-test failed: non-stream transport_cancelled wait\n";
      return 1;
    }
  }

  // Verify --lora <path>[:scale] CLI parser.
  {
    kps::keel::MuseRuntimeLoraSpec sp{};
    std::string lerr;
    if (!parse_runtime_lora_arg("/tmp/adapters/extra-l48-51-v2", sp, lerr) ||
        sp.path != "/tmp/adapters/extra-l48-51-v2" || std::fabs(sp.scale - 1.0f) > 1e-6f) {
      std::cerr << "[annul_muse] self-test failed: plain --lora path\n";
      return 1;
    }
    if (!parse_runtime_lora_arg("/tmp/adapters/extra-l48-51-v2:0.5", sp, lerr) ||
        sp.path != "/tmp/adapters/extra-l48-51-v2" || std::fabs(sp.scale - 0.5f) > 1e-6f) {
      std::cerr << "[annul_muse] self-test failed: --lora path:0.5\n";
      return 1;
    }
    if (!parse_runtime_lora_arg("/tmp/with:colon/adapter", sp, lerr) ||
        sp.path != "/tmp/with:colon/adapter" || std::fabs(sp.scale - 1.0f) > 1e-6f) {
      std::cerr << "[annul_muse] self-test failed: --lora colon in dir name\n";
      return 1;
    }
    if (parse_runtime_lora_arg("/tmp/adapters/bad:abc", sp, lerr) ||
        parse_runtime_lora_arg("/tmp/adapters/bad:nan", sp, lerr) ||
        parse_runtime_lora_arg(":0.5", sp, lerr) ||
        parse_runtime_lora_arg("", sp, lerr)) {
      std::cerr << "[annul_muse] self-test failed: invalid --lora args should fail\n";
      return 1;
    }
    lerr.clear();
    CliOptions lora_cli{};
    const char* argv_lora[] = {"annul_muse_serve", "--self-test",
                               "--lora", "/tmp/a", "--lora", "/tmp/b:0.5"};
    if (!parse_cli(6, const_cast<char**>(argv_lora), lora_cli, lerr) ||
        lora_cli.runtime_loras.size() != 2u ||
        lora_cli.runtime_loras[0].path != "/tmp/a" ||
        std::fabs(lora_cli.runtime_loras[0].scale - 1.0f) > 1e-6f ||
        lora_cli.runtime_loras[1].path != "/tmp/b" ||
        std::fabs(lora_cli.runtime_loras[1].scale - 0.5f) > 1e-6f) {
      std::cerr << "[annul_muse] self-test failed: repeatable --lora CLI parse\n";
      return 1;
    }
  }

  // Verify sparse shortlist sampler matches full-vocab sampler bit-for-bit on top-K=64, temp=1.0, top_p=0.95.
  {
    constexpr int32_t V = 202048;
    constexpr int32_t K = 1024;
    std::vector<float> dense(static_cast<size_t>(V), -10.0f);
    std::vector<int32_t> sp_ids(static_cast<size_t>(K));
    std::vector<float> sp_logits(static_cast<size_t>(K));
    std::mt19937_64 g_data(0x12345678ULL);
    for (int32_t i = 0; i < K; ++i) {
      const int32_t id = (i * 193 + 17) % V;
      const float v = (i < 64) ? (8.0f - 0.08f * static_cast<float>(i))
                               : (-2.0f + 0.001f * static_cast<float>(g_data() & 1023u));
      sp_ids[static_cast<size_t>(i)] = id;
      sp_logits[static_cast<size_t>(i)] = v;
      dense[static_cast<size_t>(id)] = v;
    }
    SamplingConfig scfg{};
    scfg.temperature = 1.0;
    scfg.top_p = 0.95;
    scfg.top_k = 64;
    SamplingConfig gcfg = scfg;
    gcfg.temperature = 0.0;
    std::mt19937_64 r1(99), r2(99);
    if (sample_logits_span(dense, gcfg, r1) != sample_shortlist_span(sp_ids, sp_logits, gcfg, r2)) {
      std::cerr << "[annul_muse] self-test failed: greedy sparse != dense\n";
      return 1;
    }
    for (int32_t t = 0; t < 16; ++t) {
      std::mt19937_64 ra(1000u + static_cast<uint64_t>(t));
      std::mt19937_64 rb(1000u + static_cast<uint64_t>(t));
      if (sample_logits_span(dense, scfg, ra) != sample_shortlist_span(sp_ids, sp_logits, scfg, rb)) {
        std::cerr << "[annul_muse] self-test failed: sampled sparse != dense on trial " << t << "\n";
        return 1;
      }
    }
    const auto td0 = std::chrono::steady_clock::now();
    volatile int32_t sink = 0;
    for (int32_t b = 0; b < 16; ++b) {
      std::mt19937_64 r(static_cast<uint64_t>(b));
      sink = sample_logits_span(dense, scfg, r);
    }
    const double dense_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const auto ts0 = std::chrono::steady_clock::now();
    for (int32_t b = 0; b < 16; ++b) {
      std::mt19937_64 r(static_cast<uint64_t>(b));
      sink = sample_shortlist_span(sp_ids, sp_logits, scfg, r);
    }
    const double sparse_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    (void)sink;
    std::cout << "[annul_muse] self-test sampler B=16 (temp=1.0,top_k=64,top_p=0.95): dense_202k="
              << std::fixed << std::setprecision(3) << dense_ms << " ms  sparse_1024="
              << sparse_ms << " ms  (" << (dense_ms / std::max(1e-6, sparse_ms)) << "x faster)\n";
  }

  // Verify overflow round-robin slot rotation prevents tail-slot starvation on cap downshift.
  {
    std::vector<int32_t> counts(17, 0);
    size_t cursor = 0;
    for (int32_t step = 0; step < 17; ++step) {
      std::vector<int32_t> sids(17);
      std::iota(sids.begin(), sids.end(), 0);
      apply_eff_cap_fair(sids, 16u, cursor);
      if (sids.size() != 16u) {
        std::cerr << "[annul_muse] self-test failed: apply_eff_cap_fair wrong size\n";
        return 1;
      }
      for (int32_t id : sids) ++counts[static_cast<size_t>(id)];
    }
    for (int32_t id = 0; id < 17; ++id) {
      if (counts[static_cast<size_t>(id)] != 16) {
        std::cerr << "[annul_muse] self-test failed: slot " << id << " served " << counts[static_cast<size_t>(id)] << "/17\n";
        return 1;
      }
    }
  }

  // Verify multi-depth MASK-anchored carry packing, bitmask isolation, group selection, and CLI budget.
  {
    CliOptions cli_b{};
    std::string berr;
    const char* argv_b[] = {"annul_muse_serve", "--self-test", "--solospec-carry-budget", "25"};
    if (!parse_cli(4, const_cast<char**>(argv_b), cli_b, berr) || cli_b.solospec_carry_budget != 25) {
      std::cerr << "[annul_muse] self-test failed: --solospec-carry-budget parse\n";
      return 1;
    }
    if (effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/true, 12) != 8 ||
        effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/true, 3) != 3 ||
        effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/false, 12) != 12 ||
        effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/false, 0) != 16) {
      std::cerr << "[annul_muse] self-test failed: effective_solospec_verify_nodes_from_cfg default\n";
      return 1;
    }
    cli_b.solospec_tree = false;
    if (effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/true, 12) != 4) {
      std::cerr << "[annul_muse] self-test failed: chain carry default should be 4\n";
      return 1;
    }
    cli_b.solospec_tree = true;
    cli_b.solospec_verify = 6;
    if (effective_solospec_verify_nodes_from_cfg(cli_b, /*carry_active=*/true, 12) != 6) {
      std::cerr << "[annul_muse] self-test failed: explicit --solospec-verify override\n";
      return 1;
    }
    if (!cli_b.ink_tree_mass) {
      std::cerr << "[annul_muse] self-test failed: ink_tree_mass should default to true\n";
      return 1;
    }
    const char* argv_ntm[] = {"annul_muse_serve", "--self-test", "--no-ink-tree-mass"};
    CliOptions cli_ntm{};
    if (!parse_cli(3, const_cast<char**>(argv_ntm), cli_ntm, berr) || cli_ntm.ink_tree_mass) {
      std::cerr << "[annul_muse] self-test failed: --no-ink-tree-mass parse\n";
      return 1;
    }

    kps::keel::solospec::VellumTreePlan plan{};
    plan.base_pos = 100;
    plan.n_nodes = 4;
    plan.parent_idx[0] = -1;
    plan.token_ids[0] = 10;
    for (int32_t u = 1; u < 4; ++u) {
      plan.parent_idx[static_cast<size_t>(u)] = u - 1;
      plan.token_ids[static_cast<size_t>(u)] = 10 + u;
    }
    if (!plan.rebuild_metadata() || !plan.validate()) {
      std::cerr << "[annul_muse] self-test failed: carry test plan invalid\n";
      return 1;
    }
    kps::keel::solospec::SoloSpecConfig ss_cfg{};
    ss_cfg.block_size = 8;
    ss_cfg.verify_nodes = 12;
    ss_cfg.mask_token_id = 199999;

    kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec carry_spec{};
    SoloSpecCarryGroupMap groups{};
    const int32_t n_carry = build_solospec_verify_carry(
        plan, /*cfg_block=*/8, /*carry_budget=*/0, /*max_batch=*/512, /*max_ctx=*/131072,
        ss_cfg, carry_spec, groups);
    if (n_carry != 12 || carry_spec.n_nodes != 12 || !carry_spec.apply_lora || groups.n_groups != 4) {
      std::cerr << "[annul_muse] self-test failed: expected 4x3=12 carry rows for V=4,M=16\n";
      return 1;
    }

    const int32_t M_tot = plan.n_nodes + carry_spec.n_nodes;
    uint32_t seen_group_bits[4]{};
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t u = groups.stop_nodes[static_cast<size_t>(g)];
      const int32_t off = groups.offsets[static_cast<size_t>(g)];
      const int32_t cnt = groups.counts[static_cast<size_t>(g)];
      if (u != g || off != g * 3 || cnt != 3) {
        std::cerr << "[annul_muse] self-test failed: unexpected group layout at g=" << g << "\n";
        return 1;
      }
      uint32_t gbits = 0u;
      for (int32_t j = 0; j < cnt; ++j) gbits |= (1u << static_cast<uint32_t>(plan.n_nodes + off + j));
      seen_group_bits[g] = gbits;
      for (int32_t j = 0; j < cnt; ++j) {
        const size_t dst = static_cast<size_t>(off + j);
        if (carry_spec.token_ids[dst] != ss_cfg.mask_token_id ||
            carry_spec.logical_pos[dst] != plan.base_pos + plan.depth[static_cast<size_t>(u)] + 1 + j ||
            carry_spec.ancestry_mask[dst] != (plan.ancestry_mask[static_cast<size_t>(u)] | gbits) ||
            (M_tot < 32 && (carry_spec.ancestry_mask[dst] >> static_cast<uint32_t>(M_tot)) != 0u)) {
          std::cerr << "[annul_muse] self-test failed: carry row metadata mismatch g=" << g << " j=" << j << "\n";
          return 1;
        }
      }
    }
    for (int32_t g1 = 0; g1 < 4; ++g1) {
      for (int32_t g2 = g1 + 1; g2 < 4; ++g2) {
        const uint32_t m1 = carry_spec.ancestry_mask[static_cast<size_t>(groups.offsets[g1])];
        if ((m1 & seen_group_bits[g2]) != 0u) {
          std::cerr << "[annul_muse] self-test failed: cross-group bitmask leak\n";
          return 1;
        }
      }
    }

    constexpr int32_t test_V = 8;
    std::vector<float> verify_logits(static_cast<size_t>(M_tot * test_V), 0.0f);
    for (int32_t row = 0; row < M_tot; ++row) {
      for (int32_t c = 0; c < test_V; ++c) {
        verify_logits[static_cast<size_t>(row * test_V + c)] = static_cast<float>(row * 100 + c);
      }
    }
    kps::keel::solospec::SoloSpecCarryState dummy_carry{};
    SoloSpecVerifyCarryState verify_carry{};
    for (int32_t ln = 0; ln < 4; ++ln) {
      const bool hit = update_solospec_verify_carry_after_walk(
          plan, ln, groups, verify_logits, test_V, /*stopping=*/false, ss_cfg, dummy_carry, verify_carry);
      const float expected_s0 = static_cast<float>((plan.n_nodes + ln * 3) * 100);
      if (!hit || !verify_carry.valid || verify_carry.n_depths != 3 ||
          verify_carry.draft_logits.size() != static_cast<size_t>(3 * test_V) ||
          std::fabs(verify_carry.draft_logits[0] - expected_s0) > 1e-6f) {
        std::cerr << "[annul_muse] self-test failed: carry group select failed for last_node=" << ln << "\n";
        return 1;
      }
    }
    // Sparse carry slicing + sparse extract_draft_candidates + sparse populate_carry_from_tree parity.
    {
      kps::keel::MuseGlimmerEngine::SparseLogitsBatch sp_v{};
      sp_v.n_rows = M_tot;
      sp_v.id_stride = test_V;
      sp_v.ids.resize(static_cast<size_t>(M_tot * test_V));
      sp_v.logits.resize(static_cast<size_t>(M_tot * test_V));
      sp_v.counts.assign(static_cast<size_t>(M_tot), test_V);
      for (int32_t row = 0; row < M_tot; ++row) {
        for (int32_t c = 0; c < test_V; ++c) {
          sp_v.ids[static_cast<size_t>(row * test_V + c)] = c;
          sp_v.logits[static_cast<size_t>(row * test_V + c)] =
              verify_logits[static_cast<size_t>(row * test_V + c)];
        }
      }
      SoloSpecVerifyCarryState sp_vc{};
      kps::keel::solospec::SoloSpecCarryState sp_cs{};
      for (int32_t ln = 0; ln < 4; ++ln) {
        const bool hit = update_solospec_verify_carry_after_walk(
            plan, ln, groups, {}, test_V, /*stopping=*/false, ss_cfg, sp_cs, sp_vc, &sp_v);
        const float expected_s0 = static_cast<float>((plan.n_nodes + ln * 3) * 100);
        if (!hit || !sp_vc.valid || !sp_vc.use_sparse || sp_vc.n_depths != 3 ||
            sp_vc.sparse_logits.n_rows != 3 ||
            std::fabs(sp_vc.sparse_logits.row(0).logits[0] - expected_s0) > 1e-6f) {
          std::cerr << "[annul_muse] self-test failed: sparse carry group select ln=" << ln << "\n";
          return 1;
        }
      }
      SamplingConfig sc_sp{};
      sc_sp.temperature = 1.0;
      sc_sp.top_k = 4;
      sc_sp.top_p = 0.95;
      auto dc_dn = extract_draft_candidates(verify_logits.data(), 4, test_V, 4, &sc_sp);
      auto dc_sp = extract_draft_candidates_sparse(sp_v, 0, 4, 4, &sc_sp);
      for (int32_t d = 0; d < 4; ++d) {
        if (dc_dn[static_cast<size_t>(d)].token_ids != dc_sp[static_cast<size_t>(d)].token_ids) {
          std::cerr << "[annul_muse] self-test failed: sparse extract_draft_candidates token mismatch\n";
          return 1;
        }
        for (size_t k = 0; k < dc_dn[static_cast<size_t>(d)].log_probs.size(); ++k) {
          if (std::fabs(dc_dn[static_cast<size_t>(d)].log_probs[k] -
                        dc_sp[static_cast<size_t>(d)].log_probs[k]) > 1e-5f) {
            std::cerr << "[annul_muse] self-test failed: sparse extract_draft_candidates log_prob mismatch\n";
            return 1;
          }
        }
      }
      // Also verify greedy sparse walk matches dense walk identically.
      std::array<int32_t, kps::keel::solospec::kMaxTreeNodes> ap_dn{}, ap_sp{};
      int32_t kc_dn = 0, na_dn = 0, ln_dn = 0, kc_sp = 0, na_sp = 0, ln_sp = 0;
      std::vector<int32_t> tok_dn, tok_sp;
      SamplingConfig g_sp{0.0, 1.0, 0.0, 0, 0u, false};
      std::mt19937_64 rg1(1), rg2(1);
      walk_solospec_tree_verify(
          plan, verify_logits, test_V, nullptr, g_sp, rg1, kps::keel::TokenizerTable{},
          [&](int32_t t) { tok_dn.push_back(t); return false; }, ap_dn, kc_dn, na_dn, ln_dn);
      walk_solospec_tree_verify_sparse(
          plan, sp_v, g_sp, rg2,
          [&](int32_t t) { tok_sp.push_back(t); return false; }, ap_sp, kc_sp, na_sp, ln_sp);
      if (tok_dn != tok_sp || kc_dn != kc_sp || na_dn != na_sp || ln_dn != ln_sp) {
        std::cerr << "[annul_muse] self-test failed: sparse walk_solospec_tree_verify mismatch\n";
        return 1;
      }
    }
    if (update_solospec_verify_carry_after_walk(
            plan, 1, groups, verify_logits, test_V, /*stopping=*/true, ss_cfg, dummy_carry, verify_carry) ||
        verify_carry.valid ||
        update_solospec_verify_carry_after_walk(
            plan, 99, groups, verify_logits, test_V, /*stopping=*/false, ss_cfg, dummy_carry, verify_carry) ||
        verify_carry.valid) {
      std::cerr << "[annul_muse] self-test failed: carry did not clear on stopping/missing node\n";
      return 1;
    }
  }

  // Verify extract_draft_candidates target nucleus filtering (top_k=64, top_p=0.95, temp=1.0)
  // and branching carried tree (n_depths=2, eff_verify=8 -> >3 nodes, 8x3=24 carry rows in M=32).
  {
    constexpr int32_t tv = 128;
    std::vector<float> logits(static_cast<size_t>(2 * tv), -100.0f);
    // Depth 0: 12 active tokens -> top-8 preserves < 1.0 nucleus mass (not renormalized to 1.0).
    for (int32_t i = 0; i < 12; ++i) logits[static_cast<size_t>(i)] = 3.0f - 0.12f * static_cast<float>(i);
    logits[120] = -40.0f;
    // Depth 1: 2 dominant tokens -> top_p=0.95 prunes tail cleanly.
    logits[static_cast<size_t>(tv + 5)] = 6.0f;
    logits[static_cast<size_t>(tv + 6)] = 5.4f;
    for (int32_t i = 0; i < 40; ++i) logits[static_cast<size_t>(tv + 20 + i)] = -2.0f;

    SamplingConfig sc{};
    sc.temperature = 1.0;
    sc.top_k = 64;
    sc.top_p = 0.95;
    auto dc = extract_draft_candidates(logits.data(), 2, tv, 8, &sc);
    if (dc.size() != 2u || dc[0].token_ids.size() != 8u || dc[1].token_ids.size() != 2u) {
      std::cerr << "[annul_muse] self-test failed: draft nucleus candidate counts d0="
                << (dc.empty() ? 0 : dc[0].token_ids.size())
                << " d1=" << (dc.size() < 2 ? 0 : dc[1].token_ids.size()) << "\n";
      return 1;
    }
    double sum_d0 = 0.0, sum_d1 = 0.0;
    for (float lp : dc[0].log_probs) sum_d0 += std::exp(static_cast<double>(lp));
    for (float lp : dc[1].log_probs) sum_d1 += std::exp(static_cast<double>(lp));
    double nuc_z = 0.0;
    for (int32_t i = 0; i < 12; ++i) nuc_z += std::exp(static_cast<double>(logits[static_cast<size_t>(i)] - 3.0f));
    std::vector<double> ps;
    for (int32_t i = 0; i < 12; ++i) ps.push_back(std::exp(static_cast<double>(logits[static_cast<size_t>(i)] - 3.0f)) / nuc_z);
    double cum = 0.0;
    size_t nuc_keep = 12;
    for (size_t i = 0; i < ps.size(); ++i) { cum += ps[i]; if (cum >= 0.95) { nuc_keep = i + 1; break; } }
    double kept_z = 0.0, top8_z = 0.0;
    for (size_t i = 0; i < nuc_keep; ++i) kept_z += ps[i];
    for (size_t i = 0; i < 8; ++i) top8_z += ps[i];
    const double expect_mass = top8_z / kept_z;
    if (!(sum_d0 < 0.99 && std::fabs(sum_d0 - expect_mass) < 1e-4 && std::fabs(sum_d1 - 1.0) < 1e-4)) {
      std::cerr << "[annul_muse] self-test failed: draft nucleus mass d0=" << sum_d0
                << " expect=" << expect_mass << " d1=" << sum_d1 << "\n";
      return 1;
    }

    // Verify top_k=0 nucleus path (min_p + top_p without top_k) matches exact filter too.
    SamplingConfig sc_notk = sc;
    sc_notk.top_k = 0;
    auto dc_notk = extract_draft_candidates(logits.data(), 2, tv, 8, &sc_notk);
    if (dc_notk[1].token_ids.size() != 2u || std::fabs(dc_notk[0].log_probs[0] - dc[0].log_probs[0]) > 1e-5f) {
      std::cerr << "[annul_muse] self-test failed: top_k=0 nucleus draft filter mismatch\n";
      return 1;
    }

    // Verify temperature is applied once (T=0.5 doubles log-prob gap, not 4x).
    SamplingConfig sc_half = sc;
    sc_half.temperature = 0.5;
    auto dc_half = extract_draft_candidates(logits.data(), 2, tv, 8, &sc_half);
    const double diff_lp_t1 = static_cast<double>(dc[0].log_probs[0] - dc[0].log_probs[1]);
    const double diff_lp_th = static_cast<double>(dc_half[0].log_probs[0] - dc_half[0].log_probs[1]);
    if (std::fabs(diff_lp_th - diff_lp_t1 * 2.0) > 1e-4) {
      std::cerr << "[annul_muse] self-test failed: draft temperature scaling mismatch\n";
      return 1;
    }

    // Verify un-clamped carried tree (n_depths=2, c_block=3, eff_verify=8) branches to 8 nodes + M=32 carry.
    kps::keel::solospec::SoloSpecConfig ss_cfg{};
    ss_cfg.block_size = 8;
    ss_cfg.verify_nodes = 8;
    ss_cfg.mask_token_id = 127;
    ss_cfg.hedge_weight = 0.0f;
    kps::keel::solospec::VellumTreePlan bplan{};
    if (!build_muse_solospec_plan(
            /*pending_tok=*/7, /*base_pos=*/32, /*eff_block=*/3, /*eff_verify=*/8,
            /*tree_mode=*/true, /*ink_tree_mass=*/true, logits.data(), nullptr,
            tv, 16, ss_cfg, nullptr, sc, 42u, nullptr, bplan)) {
      std::cerr << "[annul_muse] self-test failed: branching carried tree build failed\n";
      return 1;
    }
    int32_t d1_nodes = 0, d2_nodes = 0;
    for (int32_t u = 1; u < bplan.n_nodes; ++u) {
      if (bplan.depth[static_cast<size_t>(u)] == 1) ++d1_nodes;
      else if (bplan.depth[static_cast<size_t>(u)] == 2) ++d2_nodes;
      else {
        std::cerr << "[annul_muse] self-test failed: carried tree exceeded depth 2\n";
        return 1;
      }
    }
    if (bplan.n_nodes != 8 || d1_nodes < 2 || d2_nodes < 2 || !bplan.validate()) {
      std::cerr << "[annul_muse] self-test failed: expected branching 8-node tree got n="
                << bplan.n_nodes << " d1=" << d1_nodes << " d2=" << d2_nodes << "\n";
      return 1;
    }
    kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec bc{};
    SoloSpecCarryGroupMap bg{};
    const int32_t nc = build_solospec_verify_carry(
        bplan, /*cfg_block=*/8, /*carry_budget=*/0, /*max_batch=*/512, /*max_ctx=*/131072,
        ss_cfg, bc, bg);
    if (nc != 24 || bg.n_groups != 8 || bplan.n_nodes + nc != 32) {
      std::cerr << "[annul_muse] self-test failed: expected 8x3=24 carry rows in M=32 got nc="
                << nc << " groups=" << bg.n_groups << "\n";
      return 1;
    }
    for (int32_t g = 0; g < 8; ++g) {
      const int32_t off = bg.offsets[static_cast<size_t>(g)];
      const uint32_t mask_g = bc.ancestry_mask[static_cast<size_t>(off)];
      const uint32_t u_anc = bplan.ancestry_mask[static_cast<size_t>(bg.stop_nodes[static_cast<size_t>(g)])];
      const uint32_t gbits = 0x7u << static_cast<uint32_t>(8 + off);
      if (mask_g != (u_anc | gbits)) {
        std::cerr << "[annul_muse] self-test failed: 8-group carry bitmask mismatch at g=" << g << "\n";
        return 1;
      }
    }
  }

  // Verify adaptive tile-aligned width ladder for batched SoloSpec B=2..8,
  // including crowd bypass when total_demand > min(8, solospec_max_batch).
  {
    if (batched_solospec_slot_width(1, 1, 8, 16, 512, 64) != 0 ||
        batched_solospec_slot_width(2, 2, 8, 16, 512, 64) != 16 ||
        batched_solospec_slot_width(2, 2, 8, 8, 512, 64) != 8 ||
        batched_solospec_slot_width(3, 3, 8, 16, 512, 64) != 10 ||
        batched_solospec_slot_width(4, 4, 8, 16, 512, 64) != 8 ||
        batched_solospec_slot_width(8, 8, 8, 16, 512, 64) != 4 ||
        batched_solospec_slot_width(9, 9, 8, 16, 512, 64) != 0 ||
        batched_solospec_slot_width(4, 4, 1, 16, 512, 64) != 0 ||
        batched_solospec_slot_width(8, 32, 8, 16, 512, 64) != 0 ||
        batched_solospec_slot_width(8, 32, 32, 16, 512, 64) != 0 ||
        batched_solospec_slot_width(4, 5, 4, 16, 512, 64) != 0) {
      std::cerr << "[annul_muse] self-test failed: batched_solospec_slot_width ladder\n";
      return 1;
    }
  }

  // Verify default 16-node tile-aligned SoloSpec verify tree (1 anchor + 15 proposals)
  // when carry is disabled, preserving explicit --solospec-verify overrides.
  {
    kps::keel::solospec::SoloSpecConfig def_cfg{};
    CliOptions cli_def{};
    if (def_cfg.verify_nodes != 16 ||
        effective_solospec_verify_nodes_from_cfg(cli_def, /*carry_active=*/false, def_cfg.verify_nodes) != 16) {
      std::cerr << "[annul_muse] self-test failed: default SoloSpec verify_nodes should be 16\n";
      return 1;
    }
    const int32_t tv = 64;
    std::vector<float> logits(static_cast<size_t>(6) * static_cast<size_t>(tv), -5.0f);
    for (int32_t r = 0; r < 6; ++r) {
      logits[static_cast<size_t>(r) * tv + static_cast<size_t>((r * 3 + 1) % tv)] = 6.0f;
      logits[static_cast<size_t>(r) * tv + static_cast<size_t>((r * 3 + 2) % tv)] = 5.4f;
      logits[static_cast<size_t>(r) * tv + static_cast<size_t>((r * 3 + 3) % tv)] = 4.9f;
    }
    SamplingConfig sc{};
    sc.temperature = 1.0;
    sc.top_k = 8;
    sc.top_p = 0.99;
    kps::keel::solospec::VellumTreePlan plan16{};
    if (!build_muse_solospec_plan(
            /*pending_tok=*/7, /*base_pos=*/16, /*eff_block=*/7, /*eff_verify=*/16,
            /*tree_mode=*/true, /*ink_tree_mass=*/true, logits.data(), nullptr,
            tv, 16, def_cfg, nullptr, sc, 7u, nullptr, plan16) ||
        plan16.n_nodes != 16 || !plan16.validate()) {
      std::cerr << "[annul_muse] self-test failed: default 16-node verify tree mismatch n="
                << plan16.n_nodes << "\n";
      return 1;
    }
  }

  // Verify adaptive tile-aligned InkwellPromptIndex (16/32/64/128 tiles):
  // min_match=3 gate, ramp=2 on strong hits, immediate jump to 128 on accept>=12,
  // step-down on partial/miss, and lossless greedy equivalence on a code-edit prompt.
  {
    std::vector<int32_t> prompt(360);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(100 + i);
    kps::serve::InkwellPromptIndex idx;
    idx.reset(prompt);
    std::vector<int32_t> prop_toks;
    size_t anchor = 0;
    std::vector<int32_t> hist;
    for (; anchor + 300 < prompt.size(); ++anchor) {
      hist = prompt;
      for (size_t j = 0; j < 6; ++j) hist.push_back(prompt[anchor + j]);
      if (idx.propose_linear(prompt, hist, 200, prop_toks, 128) == 15) break;
    }
    size_t match_pos = anchor + 6;
    if (match_pos + 290 >= prompt.size()) {
      std::cerr << "[annul_muse] self-test failed: no cold-start 6-gram anchor found\n";
      return 1;
    }
    // 1. min_match=3 gate: remaining=2 refuses to trigger a lookup.
    if (idx.propose_linear(prompt, hist, 2, prop_toks, 128) != 0) {
      std::cerr << "[annul_muse] self-test failed: min_match=3 gate failed\n";
      return 1;
    }
    // 2. Smooth ramp=2: two strong hits (9/15 >= 50%, < 12) advance level 0(16) -> 1(32).
    if (idx.lookup_level() != 0 || idx.tile_width() != 16) {
      std::cerr << "[annul_muse] self-test failed: expected initial tile width 16\n";
      return 1;
    }
    idx.settle(9, 15, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 0 || idx.tile_width() != 16) {
      std::cerr << "[annul_muse] self-test failed: single strong hit should stay at tile 16\n";
      return 1;
    }
    idx.settle(9, 15, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 1 || idx.tile_width() != 32) {
      std::cerr << "[annul_muse] self-test failed: 2 strong hits should ramp to tile 32\n";
      return 1;
    }
    // 3. Strong jump: accepting >= 12 tokens jumps immediately from level 1(32) -> 3(128).
    idx.settle(12, 31, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 3 || idx.tile_width() != 128) {
      std::cerr << "[annul_muse] self-test failed: accept>=12 should jump to tile 128\n";
      return 1;
    }
    // 4. Step-down on weak partial hit (128 -> 64 -> 32) and reset to 16 on miss (0).
    idx.settle(2, 127, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 2 || idx.tile_width() != 64) {
      std::cerr << "[annul_muse] self-test failed: weak partial hit should step 128->64\n";
      return 1;
    }
    idx.settle(4, 63, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 1 || idx.tile_width() != 32) {
      std::cerr << "[annul_muse] self-test failed: weak partial hit should step 64->32\n";
      return 1;
    }
    idx.settle(0, 31, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    if (idx.lookup_level() != 0 || idx.tile_width() != 16) {
      std::cerr << "[annul_muse] self-test failed: miss should reset to tile 16\n";
      return 1;
    }
    // 5. Full accept 15/15 jumps straight from 16 -> 128 and tile-aligns L to {16, 128}.
    idx.reset(prompt);
    const int32_t c0 = idx.propose_linear(prompt, hist, 200, prop_toks, 128);
    if (c0 != 15 || static_cast<int32_t>(prop_toks.size()) != 16) {
      std::cerr << "[annul_muse] self-test failed: cold propose_linear expected 15/16 got "
                << c0 << "/" << prop_toks.size() << "\n";
      return 1;
    }
    std::vector<int32_t> acc_toks, emitted;
    int32_t n_acc = 0;
    const int32_t bonus0 = prompt[match_pos + static_cast<size_t>(c0)];
    walk_linear_verify_impl(
        prop_toks,
        [&](int32_t i) { return (i + 1 < static_cast<int32_t>(prop_toks.size())) ? prop_toks[i + 1] : bonus0; },
        [&](int32_t tid) { emitted.push_back(tid); return false; },
        acc_toks, n_acc);
    for (int32_t tid : emitted) hist.push_back(tid);
    match_pos += static_cast<size_t>(c0) + 1u;
    idx.settle(n_acc, c0, static_cast<int32_t>(hist.size() - prompt.size()), 128);
    const int32_t c1 = idx.propose_linear(prompt, hist, 200, prop_toks, 128);
    if (c1 != 127 || static_cast<int32_t>(prop_toks.size()) != 128) {
      std::cerr << "[annul_muse] self-test failed: post-jump propose_linear expected 127/128 got "
                << c1 << "/" << prop_toks.size() << "\n";
      return 1;
    }
    // 6. Byte-for-byte lossless greedy equivalence on a synthetic code-edit/refactor sequence:
    //    verbatim copy (0..180) + edited span (900..907) + resumed copy (188..280) + prose (950..969).
    std::vector<int32_t> oracle_out;
    oracle_out.reserve(300);
    for (size_t i = 0; i < 180; ++i) oracle_out.push_back(prompt[i]);
    for (int32_t i = 0; i < 8; ++i) oracle_out.push_back(900 + i);
    for (size_t i = 188; i < 280; ++i) oracle_out.push_back(prompt[i]);
    for (int32_t i = 0; i < 20; ++i) oracle_out.push_back(950 + i);
    idx.reset(prompt);
    std::vector<int32_t> sim_hist = prompt;
    sim_hist.push_back(oracle_out[0]);
    std::vector<int32_t> sim_out = {oracle_out[0]};
    bool saw_tile_16 = false, saw_tile_128 = false;
    while (sim_out.size() < oracle_out.size()) {
      const int32_t rem = static_cast<int32_t>(oracle_out.size() - sim_out.size());
      const int32_t p = idx.propose_linear(prompt, sim_hist, rem, prop_toks, 128);
      if (p > 0) {
        if (prop_toks.size() == 16u) saw_tile_16 = true;
        if (prop_toks.size() == 128u) saw_tile_128 = true;
        std::vector<int32_t> at, em;
        int32_t na = 0;
        const size_t base_idx = sim_out.size();
        walk_linear_verify_impl(
            prop_toks,
            [&](int32_t i) { return oracle_out[base_idx + static_cast<size_t>(i)]; },
            [&](int32_t tid) { em.push_back(tid); return false; },
            at, na);
        for (int32_t tid : em) {
          sim_out.push_back(tid);
          sim_hist.push_back(tid);
        }
        idx.settle(na, p, static_cast<int32_t>(sim_out.size()), 128);
      } else {
        const int32_t next_tok = oracle_out[sim_out.size()];
        sim_out.push_back(next_tok);
        sim_hist.push_back(next_tok);
      }
    }
    if (sim_out != oracle_out || !saw_tile_16 || !saw_tile_128) {
      std::cerr << "[annul_muse] self-test failed: code-edit greedy equivalence/tile check\n";
      return 1;
    }
    // Partial acceptance at index 1 and 37 stops at exact mismatch token.
    for (int32_t cut : {1, 37}) {
      std::vector<int32_t> lin(128);
      for (int32_t i = 0; i < 128; ++i) lin[static_cast<size_t>(i)] = 500 + i;
      std::vector<int32_t> at, em;
      int32_t na = 0;
      walk_linear_verify_impl(
          lin,
          [&](int32_t i) { return (i < cut) ? lin[static_cast<size_t>(i + 1)] : 4242; },
          [&](int32_t tid) { em.push_back(tid); return false; },
          at, na);
      if (na != cut || static_cast<int32_t>(at.size()) != cut + 1 ||
          static_cast<int32_t>(em.size()) != cut + 1 || em.back() != 4242) {
        std::cerr << "[annul_muse] self-test failed: walk_linear_verify partial cut=" << cut << "\n";
        return 1;
      }
    }
  }

  // Verify DecodeConcurrencyGovernor: genuine saturation, DRAM contention flat-slope guard,
  // recovery climb-back, and --min-active-decode hard floor.
  {
    CliOptions gcli{};
    std::string gerr;
    const char* ok_argv[] = {"annul_muse_serve", "--self-test", "--min-active-decode", "8"};
    if (!parse_cli(4, const_cast<char**>(ok_argv), gcli, gerr) || gcli.min_active_decode != 8) {
      std::cerr << "[annul_muse] self-test failed: --min-active-decode valid parse (" << gerr << ")\n";
      return 1;
    }
    const char* sp_ok[] = {"annul_muse_serve", "--self-test", "--mlp-sparse-keep", "0.70"};
    CliOptions sp_cli{};
    if (!parse_cli(4, const_cast<char**>(sp_ok), sp_cli, gerr) || std::fabs(sp_cli.mlp_sparse_keep - 0.70) > 1e-6) {
      std::cerr << "[annul_muse] self-test failed: --mlp-sparse-keep valid parse\n";
      return 1;
    }
    const char* sp_bad[] = {"annul_muse_serve", "--self-test", "--mlp-sparse-keep", "0.05"};
    CliOptions sp_bad_cli{};
    if (parse_cli(4, const_cast<char**>(sp_bad), sp_bad_cli, gerr)) {
      std::cerr << "[annul_muse] self-test failed: --mlp-sparse-keep out-of-range accepted\n";
      return 1;
    }
    const char* sd_ok[] = {"annul_muse_serve", "--self-test", "--solospec-sparse-draft", "0.50"};
    CliOptions sd_cli{};
    if (!parse_cli(4, const_cast<char**>(sd_ok), sd_cli, gerr) ||
        std::fabs(sd_cli.solospec_sparse_draft - 0.50) > 1e-6) {
      std::cerr << "[annul_muse] self-test failed: --solospec-sparse-draft valid parse\n";
      return 1;
    }
    const char* sd_bad[] = {"annul_muse_serve", "--self-test", "--solospec-sparse-draft", "0.05"};
    CliOptions sd_bad_cli{};
    if (parse_cli(4, const_cast<char**>(sd_bad), sd_bad_cli, gerr)) {
      std::cerr << "[annul_muse] self-test failed: --solospec-sparse-draft out-of-range accepted\n";
      return 1;
    }
    const char* bad_argv[] = {"annul_muse_serve", "--self-test", "--min-active-decode", "0"};
    if (parse_cli(4, const_cast<char**>(bad_argv), gcli, gerr)) {
      std::cerr << "[annul_muse] self-test failed: --min-active-decode 0 must fail\n";
      return 1;
    }

    // Fractional speculative tokens_per_slot (7 / 4 = 1.75) must not truncate to 1.0
    // or collapse eff_max from 32; slow speculative steps also must not shrink eff_max.
    DecodeConcurrencyGovernor gov;
    gov.init(/*max_slots=*/32, /*max_active=*/32, /*min_active=*/8, /*min_slot_tps=*/8.5, /*use_graphs=*/false);
    for (int i = 0; i < 6; ++i) gov.record_step(4, 7.0 / 4.0, 175.0, 4, /*is_speculative=*/false);
    if (std::fabs(gov.last_slot_tps - 10.0) > 1e-6 || gov.effective_cap() != 32) {
      std::cerr << "[annul_muse] self-test failed: fractional tokens_per_slot expected 10.0/cap=32 got "
                << gov.last_slot_tps << "/cap=" << gov.effective_cap() << "\n";
      return 1;
    }
    gov.init(/*max_slots=*/32, /*max_active=*/32, /*min_active=*/8, /*min_slot_tps=*/8.5, /*use_graphs=*/false);
    for (int i = 0; i < 6; ++i) gov.record_step(4, 1.2, 200.0, 4, /*is_speculative=*/true);
    if (gov.effective_cap() != 32) {
      std::cerr << "[annul_muse] self-test failed: speculative B=4 collapsed eff_max to "
                << gov.effective_cap() << "\n";
      return 1;
    }

    // Genuine compute/KV saturation: shrinking lifts slot_tps >=5%, converges to 16.
    gov.init(/*max_slots=*/32, /*max_active=*/32, /*min_active=*/1, /*min_slot_tps=*/8.5, /*use_graphs=*/false);
    for (int i = 0; i < 3; ++i) gov.record_step(32, 1, 1000.0 / 6.0, 40);
    if (gov.effective_cap() != 22) {
      std::cerr << "[annul_muse] self-test failed: sat step1 expected 22 got " << gov.effective_cap() << "\n";
      return 1;
    }
    // 7.8 is +30% over 6.0 -> allowed to shrink further: floor(22 * 7.8 / 8.5) = 20.
    for (int i = 0; i < 3; ++i) gov.record_step(22, 1, 1000.0 / 7.8, 40);
    if (gov.effective_cap() != 20) {
      std::cerr << "[annul_muse] self-test failed: sat step2 expected 20 got " << gov.effective_cap() << "\n";
      return 1;
    }
    // 8.6 >= 8.5 clears shrink memory and holds steadily at 16 when reached.
    gov.dynamic_cap = 16;
    for (int i = 0; i < 6; ++i) gov.record_step(16, 1, 1000.0 / 9.2, 40);
    if (gov.effective_cap() != 16 || gov.last_shrink_from_b != 0) {
      std::cerr << "[annul_muse] self-test failed: sat should hold at 16 with cleared guard\n";
      return 1;
    }

    // External DRAM contention (flat slope): B=20 @ 7.2 -> shrinks once to 16 @ 7.3 (< +5%)
    // -> halts at 16 (never collapses to 1), then climbs cleanly back to 20+ once cleared.
    gov.init(/*max_slots=*/32, /*max_active=*/32, /*min_active=*/1, /*min_slot_tps=*/8.5, /*use_graphs=*/false);
    gov.dynamic_cap = 20;
    for (int i = 0; i < 3; ++i) gov.record_step(20, 1, 1000.0 / 7.2, 50);
    if (gov.effective_cap() != 16) {
      std::cerr << "[annul_muse] self-test failed: contention first shrink expected 16 got " << gov.effective_cap() << "\n";
      return 1;
    }
    for (int i = 0; i < 40; ++i) gov.record_step(16, 1, 1000.0 / 7.3, 50);
    if (gov.effective_cap() != 16) {
      std::cerr << "[annul_muse] self-test failed: contention guard collapsed to " << gov.effective_cap() << "\n";
      return 1;
    }
    for (int target = 17; target <= 20; ++target) {
      for (int i = 0; i < 32; ++i) {
        gov.record_step(gov.effective_cap(), 1, 1000.0 / 10.5, 50);
        if (gov.effective_cap() >= target) break;
      }
      if (gov.effective_cap() < target) {
        std::cerr << "[annul_muse] self-test failed: climb recovery stuck at " << gov.effective_cap()
                  << " expected >=" << target << "\n";
        return 1;
      }
    }

    // --min-active-decode 8 hard floor under severe slowdown.
    gov.init(/*max_slots=*/32, /*max_active=*/32, /*min_active=*/8, /*min_slot_tps=*/10.0, /*use_graphs=*/false);
    for (int round = 0; round < 10; ++round) {
      const int32_t cur = gov.effective_cap();
      for (int i = 0; i < 3; ++i) gov.record_step(cur, 1, 1000.0 / 1.0, 40);
    }
    if (gov.effective_cap() != 8) {
      std::cerr << "[annul_muse] self-test failed: min_active_decode floor expected 8 got " << gov.effective_cap() << "\n";
      return 1;
    }
  }

  // Verify NgramMapPool (Tier-0 cross-session suffix pool) & SoloSpecEntropyGate.
  {
    std::string ng_err;
    // CLI flag parsing + auto-enable semantics.
    {
      CliOptions c0{}, c1{}, c2{}, c3{}, c4{};
      const char* a0[] = {"annul_muse_serve", "--self-test"};
      const char* a1[] = {"annul_muse_serve", "--self-test", "--ink-prompt-reuse"};
      const char* a2[] = {"annul_muse_serve", "--self-test", "--ink-prompt-reuse", "--no-ngram-map-k"};
      const char* a3[] = {"annul_muse_serve", "--self-test", "--ngram-map-k", "--solospec-entropy-gate"};
      const char* a4[] = {"annul_muse_serve", "--self-test", "--solospec-entropy-gate", "--no-solospec-entropy-gate"};
      if (!parse_cli(2, const_cast<char**>(a0), c0, ng_err) || ngram_map_k_active(c0) || c0.solospec_entropy_gate ||
          !parse_cli(3, const_cast<char**>(a1), c1, ng_err) || !ngram_map_k_active(c1) ||
          !parse_cli(4, const_cast<char**>(a2), c2, ng_err) || ngram_map_k_active(c2) ||
          !parse_cli(4, const_cast<char**>(a3), c3, ng_err) || !ngram_map_k_active(c3) || !c3.solospec_entropy_gate ||
          !parse_cli(4, const_cast<char**>(a4), c4, ng_err) || c4.solospec_entropy_gate) {
        std::cerr << "[annul_muse] self-test failed: ngram/entropy-gate CLI flags\n";
        return 1;
      }
    }

    // 1. Cross-session learning + longest-match priority + session-break isolation.
    {
      kps::serve::NgramMapPool pool;
      if (pool.memory_bytes() > kps::serve::NgramMapPool::kMaxBytesLimit) {
        std::cerr << "[annul_muse] self-test failed: NgramMapPool exceeded 16 MiB cap\n";
        return 1;
      }
      // Two responses share the 3-gram [10, 11, 12], but only resp_long matches [1, 2, 3, 10, 11, 12].
      const std::vector<int32_t> resp_long = {1, 2, 3, 10, 11, 12, 101, 102, 103, 104, 105, 106};
      const std::vector<int32_t> resp_short = {90, 91, 92, 10, 11, 12, 201, 202, 203, 204, 205, 206};
      pool.ingest(resp_long);
      pool.ingest(resp_short);  // More recent, but only matches k=3 on query_long!

      kps::serve::NgramSessionState st{};
      std::vector<int32_t> prop;
      const std::vector<int32_t> query_long = {55, 1, 2, 3, 10, 11, 12};
      const int n_long = pool.propose_linear(query_long, 7, 32, st, prop, 64);
      if (n_long != 6 || prop.size() != 7 || prop[0] != 12 || prop[1] != 101 || prop[6] != 106) {
        std::cerr << "[annul_muse] self-test failed: longest-match priority (n=" << n_long << ")\n";
        return 1;
      }

      const std::vector<int32_t> query_short = {77, 78, 79, 10, 11, 12};
      const int n_short = pool.propose_linear(query_short, 6, 32, st, prop, 64);
      if (n_short != 6 || prop[1] != 201 || prop[6] != 206) {
        std::cerr << "[annul_muse] self-test failed: recency tie-break (n=" << n_short << ")\n";
        return 1;
      }

      // Query whose tail straddles end of resp_long and start of resp_short MUST NOT match.
      const std::vector<int32_t> query_cross = {104, 105, 106, 90, 91};
      if (pool.propose_linear(query_cross, 5, 32, st, prop, 64) != 0) {
        std::cerr << "[annul_muse] self-test failed: cross-session bleed detected\n";
        return 1;
      }

      // Adaptive tile ladder 16 -> 32 -> 64 and backoff on miss.
      st.reset();
      if (st.width != 16) { std::cerr << "[annul_muse] self-test failed: ngram init width\n"; return 1; }
      st.settle(6, 6, 10, 64);
      st.settle(6, 6, 16, 64);
      if (st.width != 32) { std::cerr << "[annul_muse] self-test failed: ngram ramp 16->32\n"; return 1; }
      st.settle(12, 14, 28, 64);
      if (st.width != 64) { std::cerr << "[annul_muse] self-test failed: ngram jump ->64\n"; return 1; }
      st.settle(0, 10, 30, 64);
      if (st.width != 16 || st.retry_at != 34) {
        std::cerr << "[annul_muse] self-test failed: ngram miss backoff\n";
        return 1;
      }

      // Latency microbenchmark on default 8.25 MiB pool (populated with 16K tokens).
      std::vector<int32_t> bulk(512);
      for (int s = 0; s < 32; ++s) {
        for (int i = 0; i < 512; ++i) bulk[static_cast<size_t>(i)] = 1000 + s * 17 + (i % 199);
        pool.ingest(bulk);
      }
      st.reset();
      const std::vector<int32_t> q_hit = {1000 + 31 * 17 + 10, 1000 + 31 * 17 + 11, 1000 + 31 * 17 + 12,
                                          1000 + 31 * 17 + 13, 1000 + 31 * 17 + 14, 1000 + 31 * 17 + 15};
      const std::vector<int32_t> q_miss = {90001, 90002, 90003, 90004, 90005, 90006, 90007, 90008};
      int hits = 0;
      constexpr int kLookups = 10000;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kLookups; ++i) {
        st.retry_at = 0;
        hits += (pool.propose_linear((i & 1) ? q_hit : q_miss, 100, 64, st, prop, 64) > 0) ? 1 : 0;
      }
      const double us_per = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - t0).count() / kLookups;
      if (hits != kLookups / 2 || us_per >= 50.0) {
        std::cerr << "[annul_muse] self-test failed: ngram microbench hits=" << hits
                  << " us/lookup=" << us_per << "\n";
        return 1;
      }
      std::cout << "[annul_muse] self-test ngram-map-k: pool=" << pool.memory_bytes()
                << " B, lookup=" << std::fixed << std::setprecision(3) << us_per
                << " us/op (50% hit, " << kLookups << " ops)\n";
    }

    // 2. Bounded ring eviction & zero stale matches.
    {
      kps::serve::NgramMapPool small(64u * 1024u);
      if (small.memory_bytes() > 64u * 1024u) {
        std::cerr << "[annul_muse] self-test failed: small NgramMapPool exceeded 64 KiB\n";
        return 1;
      }
      std::vector<int32_t> early(128);
      for (int i = 0; i < 128; ++i) early[static_cast<size_t>(i)] = 50000 + i;
      small.ingest(early);
      // Wrap the ring several times with disjoint tokens.
      std::vector<int32_t> filler(256);
      for (int r = 0; r < 16; ++r) {
        for (int i = 0; i < 256; ++i) filler[static_cast<size_t>(i)] = 60000 + r * 300 + i;
        small.ingest(filler);
      }
      kps::serve::NgramSessionState st{};
      std::vector<int32_t> prop;
      const std::vector<int32_t> q_early = {50010, 50011, 50012, 50013, 50014, 50015};
      if (small.propose_linear(q_early, 10, 32, st, prop, 64) != 0) {
        std::cerr << "[annul_muse] self-test failed: evicted early ngram returned stale match\n";
        return 1;
      }
      // Asked for sixteen words, a match of ten is left to the drafter, and one of eighteen speaks.
      {
        kps::serve::NgramMapPool long_only;
        long_only.set_min_words(16);
        std::vector<int32_t> said(40);
        for (int32_t i = 0; i < 40; ++i) said[static_cast<size_t>(i)] = 5000 + i;
        long_only.ingest(said);
        const auto speaks = [&](int32_t shared) {
          std::vector<int32_t> history{1, 2, 3};
          history.insert(history.end(), said.begin() + (25 - shared), said.begin() + 25);
          kps::serve::NgramSessionState st;
          std::vector<int32_t> out;
          return long_only.propose_linear(history, 10, 64, st, out);
        };
        kps::serve::InkwellPromptIndex index;
        index.reset(said);
        index.set_min_words(32);
        const auto copies = [&](int32_t written) {  // of what she wrote, all of it stands in the prompt
          std::vector<int32_t> history = said, out;
          history.insert(history.end(), said.begin(), said.begin() + written);
          return index.propose_linear(said, history, 64, out);
        };
        if (speaks(10) != 0 || speaks(18) < 3 || copies(20) != 0 || copies(34) < 3) {
          std::cerr << "[annul_muse] self-test failed: the shortest match is not kept\n";
          return 1;
        }
      }
      const std::vector<int32_t> q_recent = {60000 + 15 * 300 + 20, 60000 + 15 * 300 + 21,
                                             60000 + 15 * 300 + 22, 60000 + 15 * 300 + 23,
                                             60000 + 15 * 300 + 24, 60000 + 15 * 300 + 25};
      const int n_rec = small.propose_linear(q_recent, 10, 32, st, prop, 64);
      if (n_rec != 15 || prop[1] != 60000 + 15 * 300 + 26) {
        std::cerr << "[annul_muse] self-test failed: recent ngram missing after wrap (n=" << n_rec << ")\n";
        return 1;
      }
    }

    // 3. Concurrent thread-safety (1 writer + 4 readers).
    {
      kps::serve::NgramMapPool shared_pool(256u * 1024u);
      std::atomic<bool> done{false};
      std::atomic<uint64_t> bad{0};
      std::thread writer([&]() {
        std::vector<int32_t> buf(64);
        for (int it = 0; it < 500; ++it) {
          for (int i = 0; i < 64; ++i) buf[static_cast<size_t>(i)] = 100000 + it * 64 + i;
          shared_pool.ingest(buf);
        }
        done.store(true, std::memory_order_release);
      });
      std::vector<std::thread> readers;
      for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
          kps::serve::NgramSessionState st{};
          std::vector<int32_t> prop;
          for (int it = 0; !done.load(std::memory_order_acquire) || it < 200; ++it) {
            st.retry_at = 0;
            const int base = 100000 + ((it + t * 13) % 500) * 64 + 10;
            const std::vector<int32_t> q = {base, base + 1, base + 2, base + 3, base + 4, base + 5};
            const int n = shared_pool.propose_linear(q, 20, 32, st, prop, 64);
            if (n > 0 && (static_cast<int>(prop.size()) != n + 1 || prop[1] != base + 6)) {
              bad.fetch_add(1u, std::memory_order_relaxed);
            }
          }
        });
      }
      writer.join();
      for (auto& th : readers) th.join();
      if (bad.load() != 0u) {
        std::cerr << "[annul_muse] self-test failed: concurrent NgramMapPool corruption\n";
        return 1;
      }
    }

    // 4. SoloSpecEntropyGate unit + build_muse_solospec_plan integration tests.
    {
      SoloSpecEntropyGate gate{};
      gate.enabled = true;
      gate.ema_accept_rate = 0.30;
      if (gate.gate_verify_width(16, 0.90, 0.4) != 16) {
        std::cerr << "[annul_muse] self-test failed: high-conf should keep full 16\n";
        return 1;
      }
      gate.ema_accept_rate = 0.40;
      if (gate.gate_verify_width(16, 0.25, 2.8) != 8 || gate.gate_verify_width(8, 0.25, 2.8) != 4) {
        std::cerr << "[annul_muse] self-test failed: low-conf should narrow 16->8->4\n";
        return 1;
      }
      gate.ema_accept_rate = 0.15;
      if (gate.gate_verify_width(16, 0.10, 3.2) != 0) {
        std::cerr << "[annul_muse] self-test failed: very-low-conf should return 0 fallback\n";
        return 1;
      }
      gate.ema_accept_rate = 0.85;
      if (gate.gate_verify_width(16, 0.30, 2.8) != 16) {
        std::cerr << "[annul_muse] self-test failed: strong EMA should guard against early downshift\n";
        return 1;
      }

      // Residual-mass entropy lower bound under preserve_draft_mass.
      kps::keel::solospec::DraftDepthCandidates flat_dc{};
      flat_dc.token_ids = {1, 2, 3, 4};
      flat_dc.log_probs = {std::log(0.10f), std::log(0.10f), std::log(0.10f), std::log(0.10f)};
      double p_max = 0.0, h_bits = 0.0;
      SoloSpecEntropyGate::compute_pos1_confidence(flat_dc, p_max, h_bits);
      if (std::fabs(p_max - 0.10) > 1e-4 || std::fabs(h_bits - 1.77095) > 1e-3) {
        std::cerr << "[annul_muse] self-test failed: flat residual entropy p=" << p_max << " h=" << h_bits << "\n";
        return 1;
      }

      // End-to-end build_muse_solospec_plan gating.
      const int32_t V_eg = 64, blk_eg = 5;
      std::vector<float> sharp_l(static_cast<size_t>((blk_eg - 1) * V_eg), 0.0f);
      std::vector<float> flat_l(static_cast<size_t>((blk_eg - 1) * V_eg), 0.0f);
      for (int d = 0; d < blk_eg - 1; ++d) sharp_l[static_cast<size_t>(d * V_eg + 7)] = 12.0f;
      SamplingConfig greedy_s{};
      greedy_s.temperature = 0.0;
      kps::keel::solospec::SoloSpecConfig ss_eg{};
      ss_eg.block_size = blk_eg;
      kps::keel::solospec::VellumTreePlan eg_plan{};

      gate.ema_accept_rate = 0.35;
      gate.downshifts = 0;
      if (!build_muse_solospec_plan(
              1, 4, blk_eg, 16, /*tree_mode=*/true, /*ink_tree_mass=*/true,
              sharp_l.data(), nullptr, V_eg, 8, ss_eg, nullptr, greedy_s, 11ULL,
              nullptr, eg_plan, nullptr, 0, &gate) ||
          eg_plan.n_nodes < 8 || gate.downshifts != 0) {
        std::cerr << "[annul_muse] self-test failed: sharp draft gated down\n";
        return 1;
      }
      if (!build_muse_solospec_plan(
              1, 4, blk_eg, 16, /*tree_mode=*/true, /*ink_tree_mass=*/true,
              flat_l.data(), nullptr, V_eg, 8, ss_eg, nullptr, greedy_s, 11ULL,
              nullptr, eg_plan, nullptr, 0, &gate) ||
          eg_plan.n_nodes > 8 || gate.downshifts != 1) {
        std::cerr << "[annul_muse] self-test failed: flat draft not narrowed to <=8 (n="
                  << eg_plan.n_nodes << " ds=" << gate.downshifts << ")\n";
        return 1;
      }
      gate.ema_accept_rate = 0.25;
      if (!build_muse_solospec_plan(
              1, 4, blk_eg, 16, /*tree_mode=*/true, /*ink_tree_mass=*/true,
              flat_l.data(), nullptr, V_eg, 8, ss_eg, nullptr, greedy_s, 11ULL,
              nullptr, eg_plan, nullptr, 0, &gate) ||
          eg_plan.n_nodes > 4 || gate.downshifts != 2) {
        std::cerr << "[annul_muse] self-test failed: flat draft low-ema not narrowed to <=4 (n="
                  << eg_plan.n_nodes << " ds=" << gate.downshifts << ")\n";
        return 1;
      }
      gate.ema_accept_rate = 0.10;
      if (build_muse_solospec_plan(
              1, 4, blk_eg, 16, /*tree_mode=*/true, /*ink_tree_mass=*/true,
              flat_l.data(), nullptr, V_eg, 8, ss_eg, nullptr, greedy_s, 11ULL,
              nullptr, eg_plan, nullptr, 0, &gate)) {
        std::cerr << "[annul_muse] self-test failed: very-low-conf plan should fall back\n";
        return 1;
      }
    }
  }

  // Verify LiteTree bilinear rescoring uses embed_lookup (w_parent/w_child) and
  // draft_hidden (w_ctx) to alter tree branch selection relative to mlp-only fallback.
  {
    constexpr int32_t kV = 16;
    constexpr int32_t kE = 4;
    constexpr int32_t kP = 2;
    constexpr int32_t kH = 4;
    constexpr int32_t kBlk = 3;
    std::vector<float> logits(static_cast<size_t>(kBlk - 1) * static_cast<size_t>(kV), -10.0f);
    logits[5] = 4.0f;
    logits[7] = 3.5f;
    logits[11] = 3.0f;
    logits[kV + 9] = 5.0f;

    struct SynthEmbed {
      std::array<std::array<float, kE>, kV> rows{};
    } emb{};
    emb.rows[2] = {1.0f, 0.0f, 0.0f, 0.0f};   // parent
    emb.rows[5] = {1.0f, 0.0f, 0.0f, 0.0f};   // marginal top-1
    emb.rows[7] = {0.0f, 1.0f, 0.0f, 0.0f};   // promoted by w_parent * w_child
    emb.rows[11] = {0.0f, 0.0f, 1.0f, 0.0f};  // promoted by w_ctx * w_child

    kps::keel::solospec::TokenEmbedLookup lookup{};
    lookup.ctx = &emb;
    lookup.read_row = [](const void* ctx, int32_t tok, float* dst, int32_t dim) noexcept -> bool {
      const auto* table = static_cast<const SynthEmbed*>(ctx);
      if (!table || tok < 0 || tok >= kV || dim != kE) return false;
      std::memcpy(dst, table->rows[static_cast<size_t>(tok)].data(), sizeof(float) * kE);
      return true;
    };

    kps::keel::solospec::SoloSpecLiteTreeHead head{};
    head.embed_dim = kE;
    head.proj_dim = kP;
    head.hidden_dim = kH;
    head.mlp_hidden = 0;
    head.tau = 1.0f;
    head.w_parent.assign(static_cast<size_t>(kP * kE), 0.0f);
    head.b_parent.assign(static_cast<size_t>(kP), 0.0f);
    head.w_child.assign(static_cast<size_t>(kP * kE), 0.0f);
    head.b_child.assign(static_cast<size_t>(kP), 0.0f);
    head.w_ctx.assign(static_cast<size_t>(kP * kH), 0.0f);
    head.b_ctx.assign(static_cast<size_t>(kP), 0.0f);
    // proj 0: parent dim 0 penalizes child dim 0 (tok 5: 4.0 - 1.0 = 3.0 < tok 7: 3.5).
    head.w_parent[0 * kE + 0] = 1.0f;
    head.w_child[0 * kE + 0] = -1.0f;
    // proj 1: context dim 1 boosts child dim 2 (tok 11: 3.0 + 6.0 = 9.0).
    head.w_ctx[1 * kH + 1] = 2.0f;
    head.w_child[1 * kE + 2] = 3.0f;
    head.loaded = true;

    std::vector<float> draft_h(static_cast<size_t>(kBlk - 1) * static_cast<size_t>(kH), 0.0f);
    draft_h[1] = 1.0f;

    SamplingConfig greedy_lt{};
    greedy_lt.temperature = 0.0;
    kps::keel::solospec::SoloSpecConfig ss_lt{};
    ss_lt.block_size = kBlk;
    ss_lt.verify_nodes = 2;
    ss_lt.litetree_top_k = 8;

    kps::keel::solospec::VellumTreePlan plan_no_emb{}, plan_emb_only{}, plan_full{};
    if (!build_muse_solospec_plan(
            /*pending_tok=*/2, /*base_pos=*/8, kBlk, 2, /*tree_mode=*/true,
            /*ink_tree_mass=*/true, logits.data(), draft_h.data(), kV, kH, ss_lt, &head,
            greedy_lt, 1u, nullptr, plan_no_emb) ||
        plan_no_emb.n_nodes != 2 || plan_no_emb.token_ids[1] != 5) {
      std::cerr << "[annul_muse] self-test failed: litetree without embed_lookup expected tok 5 got "
                << plan_no_emb.token_ids[1] << "\n";
      return 1;
    }
    if (!build_muse_solospec_plan(
            /*pending_tok=*/2, /*base_pos=*/8, kBlk, 2, /*tree_mode=*/true,
            /*ink_tree_mass=*/true, logits.data(), nullptr, kV, kH, ss_lt, &head,
            greedy_lt, 1u, nullptr, plan_emb_only, nullptr, 0, nullptr, lookup) ||
        plan_emb_only.n_nodes != 2 || plan_emb_only.token_ids[1] != 7) {
      std::cerr << "[annul_muse] self-test failed: litetree embed_lookup (no ctx) expected tok 7 got "
                << plan_emb_only.token_ids[1] << "\n";
      return 1;
    }
    if (!build_muse_solospec_plan(
            /*pending_tok=*/2, /*base_pos=*/8, kBlk, 2, /*tree_mode=*/true,
            /*ink_tree_mass=*/true, logits.data(), draft_h.data(), kV, kH, ss_lt, &head,
            greedy_lt, 1u, nullptr, plan_full, nullptr, 0, nullptr, lookup) ||
        plan_full.n_nodes != 2 || plan_full.token_ids[1] != 11) {
      std::cerr << "[annul_muse] self-test failed: litetree full bilinear expected tok 11 got "
                << plan_full.token_ids[1] << "\n";
      return 1;
    }
  }

  // Test --vision-offload, --[no-]loop-prefill-compact, and --[no-]prefill-iu4-q8-oproj CLI parsing
  // + VisionWeightsLayout 3-phase rebase + transient scratch sizing.
  {
    auto parse_args = [](std::initializer_list<const char*> args, CliOptions& out, std::string& perr) -> bool {
      std::vector<std::string> storage(args.begin(), args.end());
      std::vector<char*> argv;
      argv.reserve(storage.size());
      for (auto& s : storage) argv.push_back(s.data());
      out = CliOptions{};
      perr.clear();
      return parse_cli(static_cast<int>(argv.size()), argv.data(), out, perr);
    };
    CliOptions o_def{}, o_gpu{}, o_host{}, o_bad{};
    std::string perr;
    if (!parse_args({"annul_muse_serve", "--self-test"}, o_def, perr) || o_def.vision_offload_host ||
        !o_def.loop_prefill_compact || o_def.prefill_iu4_q8_oproj || o_def.ration_legacy_steps ||
        o_def.prefill_layer_groups != 1) {
      std::cerr << "[annul_muse] self-test failed: default vision_offload_host/loop_prefill_compact/prefill_iu4_q8_oproj/prefill_layer_groups\n";
      return 1;
    }
    CliOptions o_lg8{}, o_lg_bad0{}, o_lg_bad53{};
    if (!parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "8"}, o_lg8, perr) ||
        o_lg8.prefill_layer_groups != 8 ||
        parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "0"}, o_lg_bad0, perr) ||
        parse_args({"annul_muse_serve", "--self-test", "--prefill-layer-groups", "53"}, o_lg_bad53, perr)) {
      std::cerr << "[annul_muse] self-test failed: --prefill-layer-groups CLI parse\n";
      return 1;
    }
    CliOptions o_rls_on{}, o_rls_off{};
    if (!parse_args({"annul_muse_serve", "--self-test", "--ration-legacy-steps"}, o_rls_on, perr) ||
        !o_rls_on.ration_legacy_steps ||
        !parse_args({"annul_muse_serve", "--self-test", "--ration-legacy-steps",
                     "--no-ration-legacy-steps"}, o_rls_off, perr) ||
        o_rls_off.ration_legacy_steps) {
      std::cerr << "[annul_muse] self-test failed: --[no-]ration-legacy-steps CLI parse\n";
      return 1;
    }
    CliOptions o_off{}, o_on{}, o_q8o_on{}, o_q8o_off{};
    if (!parse_args({"annul_muse_serve", "--self-test", "--no-loop-prefill-compact"}, o_off, perr) || o_off.loop_prefill_compact ||
        !parse_args({"annul_muse_serve", "--self-test", "--no-loop-prefill-compact", "--loop-prefill-compact"}, o_on, perr) || !o_on.loop_prefill_compact ||
        !parse_args({"annul_muse_serve", "--self-test", "--prefill-iu4-q8-oproj"}, o_q8o_on, perr) || !o_q8o_on.prefill_iu4_q8_oproj ||
        !parse_args({"annul_muse_serve", "--self-test", "--prefill-iu4-q8-oproj", "--no-prefill-iu4-q8-oproj"}, o_q8o_off, perr) || o_q8o_off.prefill_iu4_q8_oproj) {
      std::cerr << "[annul_muse] self-test failed: --[no-]loop-prefill-compact / --[no-]prefill-iu4-q8-oproj CLI parse\n";
      return 1;
    }
    if (!parse_args({"annul_muse_serve", "--self-test", "--vision-offload", "gpu"}, o_gpu, perr) ||
        o_gpu.vision_offload_host) {
      std::cerr << "[annul_muse] self-test failed: --vision-offload gpu parse\n";
      return 1;
    }
    if (!parse_args({"annul_muse_serve", "--self-test", "--vision-offload", "host"}, o_host, perr) ||
        !o_host.vision_offload_host) {
      std::cerr << "[annul_muse] self-test failed: --vision-offload host parse\n";
      return 1;
    }
    if (parse_args({"annul_muse_serve", "--self-test", "--vision-offload", "cpu"}, o_bad, perr) ||
        perr.find("invalid --vision-offload") == std::string::npos) {
      std::cerr << "[annul_muse] self-test failed: invalid --vision-offload must be rejected\n";
      return 1;
    }
    CliOptions o_bw;
    if (!parse_args({"annul_muse_serve", "--self-test",
                     "--biweave-vision-trunk", "/tmp/vis_trunk.safetensors",
                     "--biweave-vision-proj", "/tmp/vis_proj.safetensors",
                     "--biweave-audio-trunk", "/tmp/aud_trunk.safetensors",
                     "--biweave-audio-proj", "/tmp/aud_proj.safetensors",
                     "--media-root", "/tmp"}, o_bw, perr) ||
        o_bw.biweave_vision_trunk_path != "/tmp/vis_trunk.safetensors" ||
        o_bw.biweave_vision_proj_path != "/tmp/vis_proj.safetensors" ||
        o_bw.biweave_audio_trunk_path != "/tmp/aud_trunk.safetensors" ||
        o_bw.biweave_audio_proj_path != "/tmp/aud_proj.safetensors" ||
        o_bw.media_root != "/tmp") {
      std::cerr << "[annul_muse] self-test failed: Biweave vision/audio CLI flags parse\n";
      return 1;
    }

    // Verify 3-phase layout rebasing (host slab_base_va == 0 -> transient stage_va) and stage sizing.
    kps::keel::muse_vision::VisionWeightsLayout wl{};
    wl.slab_base_va = 0ull;
    wl.pre_off = 0u;
    wl.pre_bytes = 6400u;
    wl.patch_embed_w = 0u;
    wl.pos_emb_table = 256u;
    wl.ln_pre_w = 5120u;
    wl.ln_pre_b = 5632u;
    wl.layer_offs[0] = 6400u;
    wl.layer_bytes[0] = 73966080u;
    wl.layers[0].norm1_w = 6400u;
    wl.layers[0].q_w = 6400u + 8192u;
    wl.layers[0].fc2_b = 6400u + 73965056u;
    wl.layer_offs[1] = 6400u + 73966080u;
    wl.layer_bytes[1] = 73966080u;
    wl.layers[1].norm1_w = wl.layer_offs[1];
    wl.layers[1].fc2_w = wl.layer_offs[1] + 50000000u;
    wl.max_layer_bytes = 73966080u;
    wl.post_off = 3700000000ull;
    wl.post_bytes = 138412032u;
    wl.ln_post_w = wl.post_off;
    wl.ln_post_b = wl.post_off + 3072u;
    wl.adapter_fc1_w = wl.post_off + 8192u;
    wl.adapter_fc2_w = wl.post_off + 50339840u;
    wl.vision_proj_w = wl.post_off + 83894272u;
    const uint64_t stage_va = 0x7000000000ull;
    if (wl.stage_buffer_bytes() != wl.post_bytes ||
        wl.rebase_pre(wl.pos_emb_table, stage_va) != stage_va + 256u ||
        wl.rebase_post(wl.vision_proj_w, stage_va) != stage_va + 83894272u) {
      std::cerr << "[annul_muse] self-test failed: VisionWeightsLayout pre/post rebase mismatch\n";
      return 1;
    }
    const auto rl1 = wl.rebased_layer(1, stage_va);
    if (rl1.norm1_w != stage_va || rl1.fc2_w != stage_va + 50000000u) {
      std::cerr << "[annul_muse] self-test failed: VisionWeightsLayout layer rebase mismatch\n";
      return 1;
    }

    // Transient scratch scales with actual image patches (OCR 168 patches << 4096 max patches).
    const auto cfg = kps::keel::muse_vision::MuseVisionConfig::DefaultGlimmer15();
    const auto sc_ocr = kps::keel::muse_vision::VisionScratchLayout::Build(168, cfg);
    const auto sc_max = kps::keel::muse_vision::VisionScratchLayout::Build(4096, cfg);
    if (sc_ocr.total_bytes == 0u || sc_ocr.total_bytes >= (16ull << 20) ||
        sc_max.total_bytes <= (200ull << 20) || sc_max.total_bytes >= (260ull << 20)) {
      std::cerr << "[annul_muse] self-test failed: VisionScratchLayout transient sizing unexpected ("
                << sc_ocr.total_bytes << " vs " << sc_max.total_bytes << ")\n";
      return 1;
    }
  }

  std::cout << "[annul_muse] self-test passed (4 unique tool call IDs across 2 turns, stream/non-stream transport_cancelled, --lora parser, sparse sampler, fair eff_cap, multi-depth carry, tree-mass + M=32 carry, inkwell-128, gov-contention-guard, ngram-map-k, entropy-gate, litetree-bilinear, vision-offload-host, loop-prefill-compact, prefill-iu4-q8-oproj)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_muse_serve")) return 0;
  CliOptions opts{};
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "error: " << err << "\n";
    print_usage(argv[0]);
    return 1;
  }
  if (opts.show_help) { print_usage(argv[0]); return 0; }
  if (opts.self_test) { return run_self_test(); }

  if (!opts.pack_had128s4_dir.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    std::cerr << "[annul_muse] packing AMUSE001 v2 (Had128S4H75) .amuse bundle on CPU -> "
              << opts.pack_had128s4_dir << "\n";
    if (!kps::keel::MuseGlimmerEngine::pack_had128s4_dir(
            opts.model_dir, opts.assistant_dir, opts.pack_had128s4_dir, err, opts.keep_bf16_o_proj)) {
      std::cerr << "[annul_muse] pack_had128s4_dir failed: " << err << "\n";
      return 1;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[annul_muse] packed AMUSE001 v2 (Had128S4H75) bundle in "
              << std::fixed << std::setprecision(2) << s << "s\n";
    return 0;
  }
  if (!opts.pack_mxfp4_dir.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    std::cerr << "[annul_muse] packing MXFP4 .amuse bundle on CPU -> " << opts.pack_mxfp4_dir << "\n";
    if (!kps::keel::MuseGlimmerEngine::pack_mxfp4_dir(
            opts.model_dir, opts.assistant_dir, opts.pack_mxfp4_dir, err, opts.keep_bf16_o_proj)) {
      std::cerr << "[annul_muse] pack_mxfp4_dir failed: " << err << "\n";
      return 1;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[annul_muse] packed MXFP4 .amuse bundle in " << std::fixed << std::setprecision(2) << s << "s\n";
    return 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  kps::keel::MuseGlimmerEngine engine;
  kps::keel::MuseInitOptions init_opts{};
  init_opts.device_ordinal = opts.device_ordinal;
  init_opts.ze_pci_bdf = opts.ze_pci_bdf;
  init_opts.pp_devices = opts.pp_devices;
  init_opts.pp_layers = opts.pp_layers;
  init_opts.pp_chain_step = opts.pp_chain_step;
  init_opts.pp_ride_reads = opts.pp_ride_reads;
  init_opts.pp_ring_read_words = opts.pp_ring_read_words;
  init_opts.pp_ring_guests = opts.pp_ring_guests;
  init_opts.pp_ring_travel = opts.pp_ring_travel;
  init_opts.pp_ring_overtake = opts.pp_ring_overtake;
  init_opts.pp_mark_spare_mib = opts.pp_mark_spare_mib;
  init_opts.pp_ring_piece_rows = opts.pp_ring_piece_rows;
  init_opts.pp_ring_read_share = opts.pp_ring_read_share;
  init_opts.pp_ring_groups = opts.pp_ring_groups;
  init_opts.pp_ring_reads_per_tree = opts.pp_ring_reads;
  init_opts.pp_turn_marks = opts.pp_turn_marks;
  init_opts.pp_short_reads = opts.pp_short_reads;
  init_opts.pp_expect_dflash2 = !opts.assistant_dir.empty();
  init_opts.pp_expect_gpu_vision =
      (!opts.vision_model_path.empty() || !opts.biweave_vision_trunk_path.empty()) &&
      !opts.vision_offload_host;
  init_opts.pp_worker_shm = opts.pp_worker_shm;
  init_opts.pp_worker_stage = opts.pp_worker_stage;
  if (opts.pp_worker_shm.empty() && !opts.pp_devices.empty()) {
    init_opts.pp_worker_argv.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) init_opts.pp_worker_argv.emplace_back(argv[i]);
  }
  init_opts.max_ctx = opts.ctx;
  init_opts.max_batch = opts.max_batch;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  // Large UMA hosts (>=40 GiB MemAvailable): promote default max_batch -> 2048
  // inside engine.init() ONLY after verifying !kfd_->is_discrete_vram(), so
  // discrete 32 GiB VRAM GPUs (e.g. R9700 in 256 GiB hosts) keep max_batch=512
  // and preserve ~3.4 GiB of GDDR6 for elastic KV.
  init_opts.auto_max_batch_uma = !opts.max_batch_set;
#endif
#if defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE
  // Multi-GPU PP Catalyst-ZE (32 GiB+ VRAM): promote default max_batch 512 -> 1024 so solo
  // prefills stream weights 2x fewer times while interleaved prefill dynamically caps chunks at 512.
  // Catalyst-CUDA keeps default max_batch=512 so 10-12 GiB discrete cards preserve elastic KV VRAM
  // (pass --max-batch 1024 explicitly on 24-32 GiB CUDA rigs).
  if (!opts.max_batch_set && opts.pp_devices.size() >= 2u && init_opts.max_batch < 1024) {
    init_opts.max_batch = 1024;
  }
#endif
  const int32_t want_linear_rows = std::max(
      opts.ink_prompt_reuse ? opts.ink_prompt_max_verify : 0,
      ngram_map_k_active(opts) ? kps::serve::NgramMapPool::kMaxLinearWidth : 0);
  init_opts.max_logit_rows = (want_linear_rows > 0)
      ? std::min(opts.max_batch, std::max(32, want_linear_rows))
      : 0;
  init_opts.max_slots = opts.slots;
  init_opts.slot_idle_ttl_s = opts.slot_idle_ttl_s;
  init_opts.swa_ring_cap = opts.swa_ring_cap;
  init_opts.elastic_kv = opts.elastic_kv;
  init_opts.use_graphs = opts.use_graphs;
  init_opts.profile_phases = opts.bench_profile;
  init_opts.kv_pool_tokens = opts.kv_pool_tokens;
  init_opts.min_free_ram_mib = opts.min_free_ram_mib;
  init_opts.keep_bf16_o_proj = opts.keep_bf16_o_proj;
  init_opts.runtime_loras = opts.runtime_loras;
  init_opts.weight_mode = opts.weight_mode;
  init_opts.mixa_gguf_path = opts.mixa_gguf_path;
  init_opts.exl3_fp16 = opts.exl3_fp16;
  init_opts.kv_quant = opts.kv_quant;
  init_opts.kv_blendq = opts.kv_blendq;
  init_opts.lm_head_shortlist_mode = opts.lm_head_shortlist_mode;
  init_opts.lm_head_shortlist_k = opts.lm_head_shortlist_k;
  init_opts.dflash_draft_shortlist_k = opts.dflash_draft_shortlist_k;
  init_opts.lm_head_shortlist_margin_min = static_cast<float>(opts.lm_head_shortlist_margin);
  init_opts.mlp_sparse_keep = static_cast<float>(opts.mlp_sparse_keep);
  init_opts.solospec_sparse_draft = static_cast<float>(opts.solospec_sparse_draft);
  init_opts.solospec_refine_passes = opts.solospec_refine_passes;
  init_opts.solospec_refine_carry_k = opts.solospec_refine_carry_k;
  init_opts.solospec_tree_carry = opts.solospec_carry;
  init_opts.tree_spine_depth = opts.tree_spine_depth;
  init_opts.tree_spine_min_prob = static_cast<float>(opts.tree_spine_min_prob);
  init_opts.dflash_tree_sigma = static_cast<float>(opts.dflash_tree_sigma);
  init_opts.dflash_tree_top_p = static_cast<float>(opts.dflash_tree_top_p);
  init_opts.dflash_tree_min_p = static_cast<float>(opts.dflash_tree_min_p);
  init_opts.prefill_mode = opts.prefill_mode;
  init_opts.prefill_shadow = opts.prefill_shadow;
  init_opts.embed_offload = opts.embed_offload;
  init_opts.prefill_iu4 = (opts.prefill_mode == kps::keel::MusePrefillQuantMode::Had128Iu4G128);
  init_opts.prefill_iu4_clip = static_cast<float>(opts.prefill_iu4_clip);
  init_opts.prefill_iu4_q8_oproj = opts.prefill_iu4_q8_oproj;
  init_opts.q8_tiles = opts.q8_tiles && opts.runtime_loras.empty() && opts.solospec_adapter_path.empty();
  init_opts.wide_lookback = opts.wide_lookback;
  init_opts.prefix_snapshots = opts.prefix_snapshots;
  init_opts.kv_standby_idle_s = opts.kv_standby_idle_s;
  init_opts.kv_standby_from_pct = opts.kv_standby_from_pct;
  init_opts.kv_standby_ram_mib = opts.kv_standby_ram_mib;
  init_opts.ferry_vault_endpoint = opts.ferry_vault_endpoint;
  init_opts.ferry_tenant_salt = opts.ferry_tenant_salt;
  init_opts.ferry_auth_key = opts.ferry_auth_key;
  init_opts.ferry_split_kv_min_tok = opts.ferry_split_kv_min_tok;
  init_opts.ferry_split_kv_tail_tok = opts.ferry_split_kv_tail_tok;
  init_opts.prefill_sparse_pages = opts.prefill_sparse_pages;
  init_opts.dflash_live_tail = opts.dflash_live_tail;
  init_opts.dflash_swa_window = opts.dflash_swa_window;
  init_opts.dflash_draft_block = opts.dflash_draft_block;
  init_opts.dflash_kv_quant = opts.dflash_kv_quant;
  init_opts.assistant_fitq2_gguf_path = opts.assistant_fitq2_gguf_path;
  init_opts.vision_offload_host = opts.vision_offload_host;
  init_opts.hsaco_path = opts.hsaco_path;
  init_opts.loop_sidecar_path = opts.loop_sidecar_path;
  init_opts.loop_passes = opts.loop_passes;
  init_opts.loop_exit_eps = static_cast<float>(opts.loop_exit_eps);
  init_opts.loop_min_passes = opts.loop_min_passes;
  init_opts.loop_tree_root_only = opts.loop_tree_root_only;
  init_opts.loop_prefill_compact = opts.loop_prefill_compact;
  init_opts.gpu_layers = opts.gpu_layers;
  init_opts.prefetch_layers = opts.prefetch_layers;
  if (!opts.pp_worker_shm.empty()) {
    if (!engine.run_pp_worker_loop(
            init_opts, opts.pp_worker_shm, opts.pp_worker_stage, opts.model_dir, err)) {
      std::cerr << "[annul_muse] pp worker stage " << opts.pp_worker_stage
                << " failed: " << err << "\n";
      return 1;
    }
    return 0;
  }
  if (!engine.init(init_opts, err)) {
    std::cerr << "[annul_muse] init failed: " << err << "\n";
    return 1;
  }
  opts.max_batch = engine.max_batch();
  if (!engine.load_model_dir(opts.model_dir, err)) {
    std::cerr << "[annul_muse] load_model_dir failed: " << err << "\n";
    return 1;
  }
  if (engine.layer_offload_active()) {
    opts.use_graphs = false;
  }
  if (engine.prefill_fast_active()) {
    const char* mname = (engine.active_prefill_mode() == kps::keel::MusePrefillQuantMode::Had128Iu4G128)
        ? "Had128+g128 INT4"
        : "Had128+g256 INT8";
    const char* sname = (opts.weight_mode == kps::keel::MuseWeightMode::Had128S4)
        ? "native AMUSE001 v2"
        : (engine.prefill_shadow_streaming() ? "stream scratch" : "persistent shadow");
    std::cerr << "[annul_muse] prefill " << mname << " active ("
              << (engine.prefill_shadow_bytes() >> 20) << " MiB " << sname << ")\n";
  }
  if (engine.has_runtime_lora()) {
    for (const auto& info : engine.runtime_lora_infos()) {
      std::cerr << "[annul_muse] runtime FP32 LoRA loaded: " << info.path
                << " (cfg=" << info.config_source
                << " rank=" << info.rank
                << " alpha=" << info.alpha
                << " user_scale=" << info.user_scale
                << " eff_scale=" << info.effective_scale
                << " sites=" << info.sites << ")\n";
    }
  }
  if (!opts.assistant_dir.empty()) {
    if (!engine.load_dflash2_dir(opts.assistant_dir, err)) {
      std::cerr << "[annul_muse] load_dflash2_dir failed: " << err << "\n";
      return 1;
    }
    if (opts.dflash_resume_sampled && !engine.has_dflash2_gpu_tree()) {
      std::cerr << "[annul_muse] --dflash-resume-sampled needs DFlash-2 GPU tree kernels\n";
      return 1;
    }
    std::cerr << "[annul_muse] DFlash-2 assistant loaded (layers=" << engine.dflash2_config().n_layers
              << " block_size=" << engine.dflash2_config().block_size
              << " draft=" << opts.dflash_draft << ")\n";
  }
  if (!opts.biweave_vision_trunk_path.empty() || !opts.biweave_vision_proj_path.empty()) {
    if (opts.biweave_vision_trunk_path.empty() || opts.biweave_vision_proj_path.empty()) {
      std::cerr << "[annul_muse] both --biweave-vision-trunk and --biweave-vision-proj are required\n";
      return 1;
    }
    if (!engine.load_biweave_vision_model(
            opts.biweave_vision_trunk_path, opts.biweave_vision_proj_path, opts.vision_max_tokens, err)) {
      std::cerr << "[annul_muse] load_biweave_vision_model failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] Biweave Qwen4 shared vision trunk + Muse projector loaded (max_image_tokens="
              << opts.vision_max_tokens << ", backend=" << (engine.biweave_vis_gpu_ready() ? engine.backend_name() : "cpu")
              << ", offload=" << (engine.vision_offload_host() ? "host" : "gpu")
              << ", biweave_vision_ready=true)\n";
  } else if (!opts.vision_model_path.empty()) {
    if (!engine.load_vision_model(opts.vision_model_path, opts.vision_max_tokens, err)) {
      std::cerr << "[annul_muse] load_vision_model failed: " << err << "\n";
      return 1;
    }
    if (engine.vision_offload_host()) {
      std::cerr << "[annul_muse] Vision tower loaded (0 MiB VRAM, "
                << (engine.vision_host_weights_bytes() >> 20)
                << " MiB BF16 host-offloaded, max_image_tokens=" << engine.vision_max_image_tokens() << ")\n";
    } else {
      std::cerr << "[annul_muse] Vision tower loaded ("
                << (engine.vision_weights_bytes() >> 20)
                << " MiB BF16, max_image_tokens=" << engine.vision_max_image_tokens() << ")\n";
    }
  }
  if (!opts.biweave_audio_trunk_path.empty() || !opts.biweave_audio_proj_path.empty()) {
    if (opts.biweave_audio_trunk_path.empty() || opts.biweave_audio_proj_path.empty()) {
      std::cerr << "[annul_muse] both --biweave-audio-trunk and --biweave-audio-proj are required\n";
      return 1;
    }
    if (!engine.load_biweave_audio_model(
            opts.biweave_audio_trunk_path, opts.biweave_audio_proj_path, err)) {
      std::cerr << "[annul_muse] load_biweave_audio_model failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] Biweave Qwen3-ASR shared audio trunk + Muse audio_proj loaded ("
              << (engine.audio_host_weights_bytes() >> 20)
              << " MiB weights, backend=" << engine.biweave_audio_backend_name()
              << ", biweave_audio_ready=true)\n";
  }
  if (!opts.ast_model_dir.empty()) {
    if (!engine.load_ast_audio_tagger(opts.ast_model_dir, err)) {
      std::cerr << "[annul_muse] load_ast_audio_tagger failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] Biweave audio event tagger loaded (model="
              << engine.audio_event_model_name()
              << ", gpu=" << (engine.ast_gpu_active() ? "true" : "false") << ")\n";
  }
  kps::keel::biweave_tts::BiweaveTtsSidecarClient tts_client{};
  if (!opts.biweave_vision_trunk_path.empty() && !opts.biweave_vision_proj_path.empty() &&
      !opts.user_set_grounded_vis) {
    opts.grounded_vision_facts = true;
  }
  if (!opts.biweave_audio_trunk_path.empty() && !opts.biweave_audio_proj_path.empty()) {
    if (!opts.user_set_grounded_aud) opts.grounded_audio_facts = true;
    if (opts.ast_model_dir.empty() && !opts.disable_ast_auto_discover) {
      opts.ast_model_dir = kps::serve::discover_sibling_ced_tiny(opts.biweave_audio_trunk_path);
    }
  }
  if (!opts.biweave_tts_url.empty()) {
    if (!tts_client.configure(
            opts.biweave_tts_url, opts.biweave_tts_backend,
            static_cast<uint32_t>(opts.biweave_tts_timeout_ms), err)) {
      std::cerr << "[annul_muse] configure Biweave TTS sidecar failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] Biweave Track-3 TTS sidecar configured (backend="
              << kps::keel::biweave_tts::biweave_tts_backend_name(opts.biweave_tts_backend)
              << " timeout_ms=" << opts.biweave_tts_timeout_ms
              << " default_voice="
              << (opts.biweave_tts_default_voice.empty()
                      ? std::string(tts_client.profile().default_voice)
                      : opts.biweave_tts_default_voice)
              << " biweave_tts_ready=true biweave_voice_loop_ready="
              << ((engine.has_biweave_audio() && tts_client.is_configured()) ? "true" : "false")
              << ")\n";
  }
  kps::keel::biweave_tts::BiweaveHiddenToTalker hidden_to_talker{};
  if (!opts.biweave_hidden_to_talker_path.empty()) {
    if (!hidden_to_talker.load_safetensors(
            opts.biweave_hidden_to_talker_path,
            kps::keel::biweave_tts::BiweaveHiddenToTalkerConfig::ForMuse(), err)) {
      std::cerr << "[annul_muse] load --biweave-hidden-to-talker failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] Biweave Phase-2 hidden_to_talker loaded ("
              << hidden_to_talker.config().llm_hidden_size << "->"
              << hidden_to_talker.config().talker_dim
              << ", " << (hidden_to_talker.bytes() >> 20) << " MiB)\n";
  }
  if (const auto sb = engine.standby_stats(); sb.idle_s > 0) {
    std::cerr << "[annul_muse] idle pages move to host memory after " << sb.idle_s << " s\n";
  } else if (opts.kv_standby_idle_s > 0) {
    std::cerr << "[annul_muse] --kv-standby-idle-s has no effect here: it needs elastic KV on a single device\n";
  }
  if (!opts.solospec_adapter_path.empty()) {
    if (!engine.load_solospec_adapter(opts.solospec_adapter_path, err)) {
      std::cerr << "[annul_muse] load_solospec_adapter failed: " << err << "\n";
      return 1;
    }
    const auto& sc = engine.solospec_config();
    const int32_t dl = sc.draft_layer_ids.empty()
        ? engine.arch().n_layers
        : static_cast<int32_t>(sc.draft_layer_ids.size());
    if (engine.has_solospec_tail_fusion() && opts.solospec_carry > 0) {
      std::cerr << "[annul_muse] warning: tail_fusion SoloSpec auto-disables --solospec-carry\n";
    }
    std::cerr << "[annul_muse] SoloSpec adapter loaded (block=" << sc.block_size
              << " verify=" << sc.verify_nodes
              << " draft_layers=" << dl << "/" << engine.arch().n_layers
              << " rank=" << solospec_adapter_rank(engine)
              << " tail_fusion=" << (engine.has_solospec_tail_fusion() ? "on" : "off");
    if (engine.has_solospec_tail_fusion()) {
      std::cerr << "(taps=" << sc.tap_layers.size() << ",R=" << sc.fusion_dim << ")";
    }
    std::cerr << " mode=" << (opts.solospec_tree ? "tree" : "chain")
              << " carry=" << (solospec_carry_active(opts, engine) ? "on" : "off") << ")\n";
  }
  kps::keel::solospec::SoloSpecLiteTreeHead litetree_head{};
  if (!opts.solospec_litetree_path.empty()) {
    if (!kps::keel::solospec::SoloSpecLiteTreeHead::load_from_safetensors_file(
            opts.solospec_litetree_path, litetree_head, err)) {
      std::cerr << "[annul_muse] load solospec litetree failed: " << err << "\n";
      return 1;
    }
    const char* lt_mode = litetree_head.multiplicative ? "multiplicative" : "additive";
    if (!engine.load_solospec_litetree(litetree_head, err)) {
      std::cerr << "[annul_muse] warning: GPU LiteTree upload failed (falling back to CPU tree): "
                << err << "\n";
      err.clear();
    } else if (engine.has_solospec_litetree_gpu()) {
      std::cerr << "[annul_muse] GPU LiteTree 2-gram selector ready (rank="
                << engine.solospec_litetree_rank() << " mode=" << lt_mode << ")\n";
    }
    std::cerr << "[annul_muse] SoloSpec LiteTree head loaded (proj_dim=" << litetree_head.proj_dim
              << " mlp_hidden=" << litetree_head.mlp_hidden << " mode=" << lt_mode << ")\n";
  }
  const kps::keel::solospec::SoloSpecLiteTreeHead* litetree_ptr =
      litetree_head.loaded ? &litetree_head : nullptr;

  kps::keel::TokenizerTable tok{};
  const std::filesystem::path tok_path = std::filesystem::path(opts.model_dir) / "tokenizer.json";
  if (std::filesystem::is_regular_file(tok_path)) {
    std::string terr;
    if (!kps::keel::load_muse_tokenizer_json(tok_path.string(), engine.arch(), tok, terr)) {
      std::cerr << "[annul_muse] warning: tokenizer load failed: " << terr << "\n";
    }
  }

  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  const auto ms = engine.memory_stats();
  std::cerr << "[annul_muse] loaded in " << std::fixed << std::setprecision(2) << load_s << "s "
            << "(backend=" << engine.backend_name()
            << " kv_quant=" << (engine.use_tq4_kv() ? "tq4" : "fp16")
            << " kv_blendq=" << engine.kv_blendq_summary()
            << " graphs=" << (opts.use_graphs ? "on" : "off")
            << " layers=" << engine.arch().n_layers << " weights=" << (ms.weight_bytes / (1024.0 * 1024.0 * 1024.0))
            << "GiB slots=" << opts.slots << " ctx=" << opts.ctx
            << " elastic_kv=" << (opts.elastic_kv ? "on" : "off")
            << " q8_tiles=" << (engine.q8_tiles_active() ? "on" : "off")
            << " wide_lookback=" << (engine.wide_lookback_active() ? "on" : "off")
            << (engine.cuda_fp32_mma_tflops() > 0.0
                    ? (" cuda_fp32_mma=" + std::to_string(static_cast<int>(engine.cuda_fp32_mma_tflops() + 0.5)) +
                       "TFLOPS(" + (engine.cuda_fp32_mma_unlocked() ? "unlocked" : "locked") + ")")
                    : std::string())
            << " kv_reserved=" << (ms.kv_reserved_bytes / (1024.0 * 1024.0)) << "MiB"
            << " kv_resident=" << ((ms.kv_full_resident_bytes + ms.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << "MiB"
            << " kv_pool_limit=" << (ms.kv_pool_limit_bytes / (1024.0 * 1024.0)) << "MiB"
            << " max_active_decode=" << opts.max_active_decode
            << " min_slot_tps=" << opts.min_slot_tps << ")\n";
  if (engine.pp_active()) {
    std::cerr << "[annul_muse] PP active: stages=" << engine.pp_stage_count()
              << " bottleneck_kv_tokens=" << ms.kv_pool_tokens;
    for (const auto& st : engine.pp_stage_specs()) {
      std::cerr << " | s" << st.stage_idx << "=" << st.pci_bdf
                << "[" << st.layer_start << "," << st.layer_end << ")";
      if (st.has_embed) std::cerr << "+emb";
      if (st.has_lm_head) std::cerr << "+lm";
      if (engine.has_dflash2() && st.has_lm_head) std::cerr << "+df2";
      if (!st.tap_layers.empty()) {
        std::cerr << "+taps{";
        for (size_t ti = 0; ti < st.tap_layers.size(); ++ti) {
          if (ti) std::cerr << ",";
          std::cerr << st.tap_layers[ti];
        }
        std::cerr << "}";
      }
    }
    std::cerr << "\n";
  }

  // Known words' scores for another build to be laid beside (muse_word_check.hpp); a server then goes on to serve.
  if (const char* words_path = std::getenv("ANNUL_BENCH_WORDS")) {
    namespace wc = kps::serve::muse_word_check;
    const char* words_out = std::getenv("ANNUL_BENCH_WORDS_OUT");
    std::vector<std::vector<int32_t>> ids;
    const char* pair = std::getenv("ANNUL_BENCH_WORDS_PAIR");
    const char* sw = std::getenv("ANNUL_PP_SWITCH_FILE");
    const char* tail = std::getenv("ANNUL_BENCH_WORDS_TAIL");
    std::vector<std::string> settings;
    { std::stringstream ss(pair && sw ? pair : ""); std::string one; while (std::getline(ss, one, '|')) settings.push_back(one); }
    if (settings.empty()) settings.emplace_back();
    std::string werr = "ANNUL_BENCH_WORDS_OUT is not set";
    bool fine = words_out != nullptr &&
        wc::load_texts(words_path, [&](const std::string& t) { return kps::keel::tokenize(tok, t, false, true); }, ids, werr);
    for (size_t k = 0; fine && k < settings.size(); ++k) {
      if (!settings[k].empty()) {
        { std::ofstream(sw) << settings[k] << "\n"; }
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
      }
      std::vector<wc::Row> rows;
      double tok_s = 0.0;
      fine = wc::score_texts(engine, ids, rows, tok_s, werr, tail ? std::atoi(tail) : 0);
      if (!fine) break;
      wc::write_rows((settings.size() > 1 ? std::string(words_out) + "." + std::to_string(k) : std::string(words_out)).c_str(), rows);
      std::cerr << "WORDS " << rows.size() << " written " << settings[k] << ", read at " << static_cast<int>(tok_s) << " tok/s" << std::endl;
    }
    if (const char* back = std::getenv("ANNUL_BENCH_WORDS_BACK"); fine && back) {
      const std::vector<std::vector<int32_t>> two(ids.begin(), ids.begin() + 2);  // equal to the last bit or not: two texts tell
      for (const int32_t said : {0, std::max(1, std::atoi(back))}) {
        std::vector<wc::Row> rows;
        int32_t kept = 0;
        fine = wc::score_step_back(engine, two, wc::kDepth, wc::kNext, said, rows, kept, werr);
        if (!fine) break;
        wc::write_rows((std::string(words_out) + (said > 0 ? ".said" : ".quiet")).c_str(), rows);
        std::cerr << "WORDS " << rows.size() << " written after stepping back over " << said << ", every page kept " << kept << " of "
                  << wc::kDepth << std::endl;
      }
    }
    if (!fine) {
      std::cerr << "word check failed: " << werr << "\n";
      return 1;
    }
    if (opts.bench) return 0;
  }
  if (opts.bench) return run_benchmark(engine, tok, opts, litetree_ptr);

  if (!opts.prompt.empty() && !opts.serve) {
    if (!tok.loaded || !tok.encode_ready) {
      std::cerr << "[annul_muse] tokenizer not ready\n";
      return 1;
    }
    const int32_t strength = effort_to_strength(opts.reasoning_effort).value_or(8);
    const std::string formatted =
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: " + std::to_string(strength) +
        ".<|eot|><|start|>user<|message|>" + opts.prompt + "<|eot|><|start|>assistant";
    auto u64_toks = kps::keel::tokenize(tok, formatted, /*add_special=*/false, /*parse_special=*/true);
    std::vector<int32_t> ptoks;
    ptoks.reserve(u64_toks.size());
    for (auto id : u64_toks) ptoks.push_back(static_cast<int32_t>(id));

    int32_t cur = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    if (!engine.prefill_slot(0, ptoks, cur, nullptr, err)) {
      std::cerr << "[annul_muse] prefill failed: " << err << "\n";
      return 1;
    }
    const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    std::vector<uint64_t> gen_ids;
    const auto td0 = std::chrono::steady_clock::now();
    int32_t df_steps = 0, df_drafted = 0, df_accepted = 0;
    double df_draft_ms = 0.0, df_verify_ms = 0.0;
    int32_t ss_steps = 0, ss_drafted = 0, ss_accepted = 0, ss_carry_hits = 0;
    double ss_draft_ms = 0.0, ss_verify_ms = 0.0;
    if (engine.has_dflash2()) {
      SamplingConfig greedy_cfg{0.0, 1.0, 0.0, 0, 0u, false};
      std::mt19937_64 dummy_rng(0u);
      kps::serve::InkwellPromptIndex p_index;
      if (opts.ink_prompt_reuse) p_index.reset(ptoks);
      std::vector<int32_t> history = ptoks;
      std::vector<float> verify_logits;
      kps::keel::MuseGlimmerEngine::SparseLogitsBatch verify_sparse;
      while (static_cast<int32_t>(gen_ids.size()) < opts.max_tokens) {
        if (cur == engine.arch().eos_token_id || cur == engine.arch().eot_token_id) break;
        if (opts.ink_prompt_reuse && history.back() != cur) history.push_back(cur);
        if (opts.ink_prompt_reuse) {
          const int32_t rem = std::min(
              opts.ctx - engine.slot_pos(0) - 1,
              opts.max_tokens - static_cast<int32_t>(gen_ids.size()) - 1);
          int32_t proposed = 0, n_acc = 0;
          double ink_ms = 0.0;
          bool finished = false;
          bool ink_hit_stop = false;
          gen_ids.push_back(static_cast<uint64_t>(cur));
          int32_t last_sampled = cur;
          const auto st = run_inkwell_linear_verify_step(
              engine, 0, p_index, ptoks, history, rem,
              opts.ink_prompt_max_verify, opts.max_batch, nullptr,
              greedy_cfg, dummy_rng, tok, /*allow_evict=*/false,
              verify_logits, verify_sparse,
              [&](int32_t tid) {
                last_sampled = tid;
                if (tid == engine.arch().eos_token_id || tid == engine.arch().eot_token_id) {
                  ink_hit_stop = true;
                  return true;
                }
                history.push_back(tid);
                if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) return true;
                gen_ids.push_back(static_cast<uint64_t>(tid));
                return static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens;
              },
              [&]() { return static_cast<int32_t>(gen_ids.size()); },
              proposed, n_acc, ink_ms, finished, err);
          if (st == InkwellStepStatus::Failed) {
            std::cerr << "[annul_muse] prompt-reuse step failed: " << err << "\n";
            return 1;
          }
          if (st == InkwellStepStatus::Ok) {
            ++df_steps;
            df_drafted += proposed;
            df_accepted += n_acc;
            df_verify_ms += ink_ms;
            if (ink_hit_stop || finished) break;
            // Last pushed token becomes the next uncommitted anchor; remove duplicate before next iteration.
            if (!gen_ids.empty() && static_cast<int32_t>(gen_ids.back()) == last_sampled) {
              gen_ids.pop_back();
            }
            cur = last_sampled;
            continue;
          }
          gen_ids.pop_back();
        }
        gen_ids.push_back(static_cast<uint64_t>(cur));
        if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) break;
        kps::keel::MuseGlimmerEngine::DFlash2StepResult sr{};
        if (!engine.dflash2_decode_step(0, cur, opts.dflash_draft, sr, err)) {
          std::cerr << "[annul_muse] dflash2 step failed: " << err << "\n";
          return 1;
        }
        ++df_steps;
        df_drafted += sr.n_drafted;
        df_accepted += sr.n_accepted;
        df_draft_ms += sr.draft_ms;
        df_verify_ms += sr.verify_ms;
        bool hit_stop = false;
        for (size_t j = 0; j + 1 < sr.committed_tokens.size(); ++j) {
          const int32_t t = sr.committed_tokens[j];
          if (t == engine.arch().eos_token_id || t == engine.arch().eot_token_id) { hit_stop = true; break; }
          gen_ids.push_back(static_cast<uint64_t>(t));
          if (opts.ink_prompt_reuse) history.push_back(t);
          if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) { hit_stop = true; break; }
        }
        if (hit_stop) break;
        cur = sr.next_anchor;
      }
    } else if (engine.has_solospec() || opts.ink_prompt_reuse) {
      SamplingConfig greedy_cfg{0.0, 1.0, 0.0, 0, 0u, false};
      std::mt19937_64 dummy_rng(0u);
      kps::serve::InkwellPromptIndex p_index;
      if (opts.ink_prompt_reuse) p_index.reset(ptoks);
      std::vector<int32_t> history = ptoks;
      kps::keel::solospec::SoloSpecCarryState carry{};
      SoloSpecVerifyCarryState verify_carry{};
      kps::keel::MuseGlimmerEngine::TreeVerifyCarrySpec carry_spec{};
      SoloSpecCarryGroupMap carry_groups{};
      std::vector<float> draft_logits, draft_hidden, verify_logits;
      kps::keel::MuseGlimmerEngine::SparseLogitsBatch draft_sparse, verify_sparse;
      const int32_t V = engine.arch().vocab_size;
      const auto& ss_cfg = engine.solospec_config();
      const int32_t cfg_block = engine.has_solospec()
          ? ((opts.solospec_block > 0) ? std::min(opts.solospec_block, ss_cfg.block_size) : ss_cfg.block_size)
          : 0;
      const int32_t cfg_verify = engine.has_solospec()
          ? effective_solospec_verify_nodes(opts, engine)
          : 0;
      const bool use_carry_rows = solospec_carry_active(opts, engine);

      auto run_prompt_tree_step = [&](const kps::keel::solospec::VellumTreePlan& plan,
                                      int32_t proposed_count,
                                      bool is_inkwell_step,
                                      bool& out_stop) -> bool {
        out_stop = false;
        double v_ms = 0.0;
        bool ver_used_sp = false;
        const bool want_sp_p = can_use_sparse_solospec_verify(engine, nullptr, greedy_cfg);
        const bool want_carry_rows =
            !is_inkwell_step && use_carry_rows &&
            (opts.max_tokens - static_cast<int32_t>(gen_ids.size()) - plan.n_nodes >= 2);
        if (!forward_solospec_verify_with_carry_or_evict(
                engine, 0, plan, want_carry_rows, cfg_block, opts.solospec_carry_budget,
                opts.max_batch, opts.ctx, ss_cfg, /*allow_evict=*/false,
                carry_spec, carry_groups, verify_logits, v_ms, err,
                &verify_sparse, want_sp_p, &ver_used_sp)) {
          std::cerr << "[annul_muse] " << (is_inkwell_step ? "inkwell" : "solospec")
                    << " verify failed: " << err << "\n";
          return false;
        }
        ss_verify_ms += v_ms;

        std::array<int32_t, kps::keel::solospec::kMaxTreeNodes> acc_path{};
        int32_t keep_cnt = 0, n_acc = 0, last_nd = 0;
        bool hit_eos = false;
        bool hit_limit = false;
        std::vector<int32_t> walk_committed;
        walk_committed.reserve(static_cast<size_t>(plan.n_nodes));
        auto commit_fn = [&](int32_t tid) {
          if (tid == engine.arch().eos_token_id || tid == engine.arch().eot_token_id) {
            hit_eos = true;
            return true;
          }
          walk_committed.push_back(tid);
          if (static_cast<int32_t>(gen_ids.size() + walk_committed.size()) >= opts.max_tokens) {
            hit_limit = true;
            return true;
          }
          return false;
        };
        if (ver_used_sp) {
          walk_solospec_tree_verify_sparse(
              plan, verify_sparse, greedy_cfg, dummy_rng, commit_fn, acc_path, keep_cnt, n_acc, last_nd);
        } else {
          walk_solospec_tree_verify(
              plan, verify_logits, V, nullptr, greedy_cfg, dummy_rng, tok, commit_fn,
              acc_path, keep_cnt, n_acc, last_nd);
        }

        const bool stopping = hit_eos || hit_limit;
        const size_t n_push = stopping
            ? walk_committed.size()
            : (walk_committed.empty() ? 0u : walk_committed.size() - 1u);
        for (size_t i = 0; i < n_push; ++i) {
          gen_ids.push_back(static_cast<uint64_t>(walk_committed[i]));
          history.push_back(walk_committed[i]);
        }
        if (!stopping && !walk_committed.empty()) {
          cur = walk_committed.back();
        }
        if (is_inkwell_step) {
          carry.clear();
          verify_carry.clear();
          const int32_t max_w = std::min<int32_t>(
              {kps::keel::solospec::kMaxTreeNodes, opts.max_batch,
               std::max(1, opts.ctx - engine.slot_pos(0))});
          p_index.settle(n_acc, proposed_count, static_cast<int32_t>(gen_ids.size()), max_w);
        } else {
          (void)update_solospec_verify_carry_after_walk(
              plan, last_nd, carry_groups,
              verify_logits, V, stopping, ss_cfg, carry, verify_carry,
              ver_used_sp ? &verify_sparse : nullptr);
        }
        if (!engine.compact_tree_kv(
                0, plan,
                std::span<const int32_t>(acc_path.data(), static_cast<size_t>(keep_cnt)),
                err)) {
          std::cerr << "[annul_muse] " << (is_inkwell_step ? "inkwell" : "solospec")
                    << " compact failed: " << err << "\n";
          return false;
        }
        ++ss_steps;
        ss_drafted += proposed_count;
        ss_accepted += n_acc;
        out_stop = stopping;
        return true;
      };

      while (static_cast<int32_t>(gen_ids.size()) < opts.max_tokens) {
        if (cur == engine.arch().eos_token_id || cur == engine.arch().eot_token_id) break;
        gen_ids.push_back(static_cast<uint64_t>(cur));
        history.push_back(cur);
        if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) break;

        const int32_t base_pos = engine.slot_pos(0);
        const int32_t rem_ctx = opts.ctx - base_pos;
        const int32_t rem_gen = opts.max_tokens - static_cast<int32_t>(gen_ids.size());
        bool step_done = false;

        if (opts.ink_prompt_reuse) {
          const int32_t rem = std::min(rem_ctx - 1, rem_gen);
          std::vector<int32_t> walk_committed;
          int32_t prop = 0, n_acc = 0;
          double ink_ms = 0.0;
          bool stop_now = false;
          const auto st = run_inkwell_linear_verify_step(
              engine, 0, p_index, ptoks, history, rem,
              opts.ink_prompt_max_verify, opts.max_batch, nullptr,
              greedy_cfg, dummy_rng, tok, /*allow_evict=*/false,
              verify_logits, verify_sparse,
              [&](int32_t tid) {
                if (tid == engine.arch().eos_token_id || tid == engine.arch().eot_token_id) return true;
                walk_committed.push_back(tid);
                return static_cast<int32_t>(gen_ids.size() + walk_committed.size()) >= opts.max_tokens;
              },
              [&]() {
                return static_cast<int32_t>(gen_ids.size() +
                    (walk_committed.empty() ? 0u : walk_committed.size() - 1u));
              },
              prop, n_acc, ink_ms, stop_now, err);
          if (st == InkwellStepStatus::Failed) {
            std::cerr << "[annul_muse] inkwell verify failed: " << err << "\n";
            return 1;
          }
          if (st == InkwellStepStatus::Ok) {
            ss_verify_ms += ink_ms;
            const size_t n_push = stop_now
                ? walk_committed.size()
                : (walk_committed.empty() ? 0u : walk_committed.size() - 1u);
            for (size_t i = 0; i < n_push; ++i) {
              gen_ids.push_back(static_cast<uint64_t>(walk_committed[i]));
              history.push_back(walk_committed[i]);
            }
            if (!stop_now && !walk_committed.empty()) cur = walk_committed.back();
            carry.clear();
            verify_carry.clear();
            ++ss_steps;
            ss_drafted += prop;
            ss_accepted += n_acc;
            step_done = true;
            if (stop_now) break;
          }
        }
        if (step_done) continue;

        if (engine.has_solospec() && rem_ctx >= ss_cfg.block_size && rem_gen >= 2 &&
            ss_cfg.block_size <= opts.max_batch && cfg_block >= 2 && cfg_verify >= 2) {
          const int32_t eff_verify = std::min<int32_t>(
              {cfg_verify, kps::keel::solospec::kMaxTreeNodes, opts.max_batch, rem_ctx});
          kps::keel::solospec::VellumTreePlan plan{};
          bool used_carried = false;
          double step_d_ms = 0.0;
          const bool ok_plan = prepare_solospec_step_plan(
              engine, 0, cur, base_pos, cfg_block, eff_verify,
              opts.solospec_tree, opts.ink_tree_mass, ss_cfg, litetree_ptr,
              greedy_cfg, 0u, nullptr, /*allow_evict=*/false, carry, verify_carry,
              draft_logits, draft_hidden, plan, used_carried, step_d_ms, err,
              &draft_sparse, can_use_sparse_solospec_verify(engine, nullptr, greedy_cfg));
          if (!err.empty()) {
            std::cerr << "[annul_muse] solospec draft failed: " << err << "\n";
            return 1;
          }
          ss_draft_ms += step_d_ms;
          if (ok_plan) {
            if (used_carried) ++ss_carry_hits;
            bool stop_now = false;
            if (!run_prompt_tree_step(plan, plan.n_nodes - 1, /*is_inkwell_step=*/false, stop_now)) return 1;
            if (stop_now) break;
            continue;
          }
        }

        const int32_t one[1] = {cur};
        if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
          std::cerr << "[annul_muse] decode failed: " << err << "\n";
          return 1;
        }
        carry.clear();
        verify_carry.clear();
      }
    } else {
      for (int32_t i = 0; i < opts.max_tokens; ++i) {
        if (cur == engine.arch().eos_token_id || cur == engine.arch().eot_token_id) break;
        gen_ids.push_back(static_cast<uint64_t>(cur));
        const int32_t one[1] = {cur};
        if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
          std::cerr << "[annul_muse] decode failed: " << err << "\n";
          return 1;
        }
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const std::string raw = muse_answer_text(tok, gen_ids);
    const auto parsed = parse_muse_channels(raw);
    std::cerr << "[annul_muse] prefill=" << ptoks.size() << " tok (" << pp_ms << " ms, "
              << (1000.0 * ptoks.size() / std::max(1e-3, pp_ms)) << " tok/s) | decode="
              << gen_ids.size() << " tok (" << dec_ms << " ms, "
              << (1000.0 * gen_ids.size() / std::max(1e-3, dec_ms)) << " tok/s)";
    if (df_steps > 0) {
      std::cerr << " | dflash2: steps=" << df_steps
                << " mean_tok/step=" << std::fixed << std::setprecision(2)
                << (static_cast<double>(gen_ids.size()) / df_steps)
                << " acc=" << (100.0 * df_accepted / std::max(1, df_drafted)) << "%"
                << " draft=" << (df_draft_ms / df_steps) << "ms"
                << " verify=" << (df_verify_ms / df_steps) << "ms";
    }
    if (ss_steps > 0) {
      std::cerr << " | solospec: steps=" << ss_steps
                << " mean_tok/step=" << std::fixed << std::setprecision(2)
                << (static_cast<double>(gen_ids.size()) / ss_steps)
                << " acc=" << (100.0 * ss_accepted / std::max(1, ss_drafted)) << "%"
                << " carry_hits=" << ss_carry_hits
                << " draft=" << (ss_draft_ms / ss_steps) << "ms"
                << " verify=" << (ss_verify_ms / ss_steps) << "ms";
    }
    std::cerr << "\n";
    if (!parsed.reasoning.empty()) std::cout << "[THINKING]\n" << parsed.reasoning << "\n[/THINKING]\n";
    std::cout << parsed.content << "\n";
    return 0;
  }

#if defined(ANNUL_MUSE_INSTEAD_OF_SERVING)
  // A test drives the seat just as it was loaded, cards and all.
  if (opts.serve) return ANNUL_MUSE_INSTEAD_OF_SERVING(engine);
#endif
  if (opts.serve) {
    MuseScheduler sched(
        engine, tok, opts, litetree_ptr, tts_client.is_configured(), hidden_to_talker.loaded());
    kps::serve::HttpEdgeConfig cfg{};
    cfg.host = opts.host;
    cfg.port = opts.port;
    cfg.workers = std::min<uint64_t>(128u, std::max<uint64_t>(16u, static_cast<uint64_t>(opts.slots) * 2u + 8u));
    cfg.backlog = std::max<int>(128, static_cast<int>(cfg.workers) * 2);
    kps::serve::HttpEdge edge(cfg);

    edge.set_health_handler([&]() { return sched.health_json(); });
    edge.set_props_handler([&]() { return sched.props_json(); });
    edge.set_slots_handler([&]() { return sched.slots_json(); });
    edge.set_models_handler([&]() {
      return std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + json_escape(opts.alias) +
             "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}";
    });
    edge.set_audio_speech_handler([&](kps::serve::HttpRequest&& http_req) -> kps::serve::HttpRouteResponse {
      return handle_muse_audio_speech_request(
          http_req.body_view(), tts_client, opts.biweave_tts_default_voice);
    });

    edge.set_chat_request_handler([&](kps::serve::HttpRequest&& http_req) -> kps::serve::ChatPathResult {
      kps::serve::ChatPathResult res{};
      ParsedChatRequest req{};
      try {
        const std::string json_body(http_req.body_view());
        req = parse_openai_chat_request(
            json_body, opts, engine.has_vision(), engine.has_audio(),
            engine.has_ast_tagger() ? &engine.biweave_ast_tagger() : nullptr);
      } catch (const std::exception& ex) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"" + json_escape(ex.what()) + "\"}}";
        return res;
      }

      if (!tok.loaded || !tok.encode_ready) {
        res.http_status = 500;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"tokenizer not ready\"}}";
        return res;
      }

      if (req.has_images() && !engine.has_vision()) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"vision model not loaded on this server\"}}";
        return res;
      }
      if (req.has_audio() && !engine.has_audio()) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"audio model not loaded on this server\"}}";
        return res;
      }
      if (int tts_gate_status = 200; true) {
        std::string tts_gate_err;
        if (!check_muse_chat_audio_gate(req, tts_client, tts_gate_status, tts_gate_err)) {
          res.http_status = tts_gate_status;
          res.is_error = true;
          res.body = "{\"error\":{\"message\":\"" + json_escape(tts_gate_err) + "\"}}";
          return res;
        }
      }

      const int32_t today = muse_day_number(std::time(nullptr));
      auto days = muse_day_pages(tok, req, today, sched.earlier_days(today));
      std::vector<int32_t> ptoks = days.front().toks;
      const int32_t first_message_end = days.front().opening_end;
      if (static_cast<int32_t>(ptoks.size()) >= opts.ctx) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"the prompt has " + std::to_string(ptoks.size()) + " tokens, and this server's window holds " +
                   std::to_string(opts.ctx) + "\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
        return res;
      }

      MuseToolConstraint tool_constraint;
      if (std::string tc_err;
          !tool_constraint.init(tok, MuseSpecialTokens::resolve(tok, engine.arch()), req, tc_err)) {
        res.http_status = 500;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"" + json_escape(tc_err) + "\"}}";
        return res;
      }

      const uint64_t req_seq = g_completion_seq.fetch_add(1, std::memory_order_relaxed);
      const std::string comp_id =
          "chatcmpl-muse-" + process_boot_nonce() + "-" + std::to_string(req_seq);
      const bool want_stream = req.stream;
      auto job = std::make_shared<MuseJob>(
          comp_id, req_seq, std::move(ptoks), std::move(req), std::move(tool_constraint),
          opts.ink_prompt_reuse, opts.solospec_entropy_gate, opts.dflash_sam_hybrid);
      job->read_on(std::move(days));
      job->prompt_index.set_min_words(opts.ink_min_words);
      job->transport_cancelled = std::move(http_req.transport_cancelled);
      job->first_message_end = first_message_end;
      sched.enqueue(job);

      if (want_stream) {
        res.http_status = 200;
        res.stream = std::make_shared<MuseJobSseStream>(
            std::move(job), [&sched]() { sched.notify(); }, opts.stream_alive_s);
        return res;
      }

      if (!wait_for_muse_job(*job, [&sched]() { sched.notify(); })) {
        res.http_status = 499;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"request cancelled\"}}";
        return res;
      }
      if (job->failed) {
        res.http_status = job->http_status;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"" + json_escape(job->error_msg) + "\"}}";
        return res;
      }

      const std::string raw = muse_answer_text(tok, job->gen_ids);
      const std::string_view initial_recipient =
          (job->req.tool_choice == ToolChoiceMode::Named)
              ? std::string_view(job->req.forced_tool_name)
              : std::string_view{};
      auto parsed = parse_muse_channels(raw, initial_recipient, job->req.tool_schemas, job->finish_reason == "length");
      std::string finish_reason = job->finish_reason;
      if (!job->req.stop_seqs.empty()) {
        if (check_stop_hit(parsed.content, job->req.stop_seqs)) finish_reason = "stop";
      }
      finish_reason = finish_of(!parsed.tool_calls.empty(), finish_reason);
      size_t reasoning_toks = 0u;
      if (!parsed.reasoning.empty()) {
        MuseStreamChannelParser rt_parser;
        rt_parser.offer(job->req.tool_schemas);
        if (!initial_recipient.empty()) {
          rt_parser.start_with_recipient(std::string(initial_recipient));
        }
        for (const uint64_t tid : job->gen_ids) {
          (void)rt_parser.feed(muse_answer_piece(tok, tid));
        }
        (void)rt_parser.finish(job->finish_reason == "length");
        reasoning_toks = static_cast<size_t>(std::max<int32_t>(0, rt_parser.reasoning_tokens()));
      }

      return format_muse_chat_completion_with_tts(
          tts_client, job->req.audio_out, comp_id, req_seq, opts.alias, parsed, finish_reason,
          job->ptoks.size(), job->gen_ids.size(), job->cached_toks,
          reasoning_toks, job->req.exclude_reasoning);
    });

    g_active_edge.store(&edge, std::memory_order_release);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::cerr << "[annul_muse] listening on http://" << opts.host << ":" << opts.port
              << " (workers=" << cfg.workers << " slots=" << opts.slots << ")\n";
    std::string edge_err;
    if (!edge.start(&edge_err)) {
      std::cerr << "[annul_muse] server failed: " << edge_err << "\n";
      sched.stop();
      return 1;
    }
    edge.serve_forever();
    edge.stop();
    sched.stop();
    return 0;
  }

  return 0;
}
