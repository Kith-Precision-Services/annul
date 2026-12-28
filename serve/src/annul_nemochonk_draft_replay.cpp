// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// How many words a drafter lands, replayed on recorded answers with the engine's own drafting kernels.
//
// A walk (annul_nemochonk_mtp_cache --answer) holds her words, the trunk's hidden state of every place and the odds
// of the next word. The trunk never runs here: each lane walks one answer as the serve does, drafting from the
// recorded states. A drafted word is accepted and equals the recorded one with chance min(1, q/p), which is exact
// because the recorded words were drawn from p. The same chances decide for every drafter, so results are paired.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "kps/keel/nemochonk_aql_engine.hpp"

namespace fs = std::filesystem;
using kps::keel::NemoChonkAqlEngine;

namespace {

constexpr int32_t kMaxDepth = NemoChonkAqlEngine::kMaxVerifyW - 1;

struct Walk {
  std::string name;
  std::vector<int32_t> ids;       // places 0..L
  int32_t p0 = 0, h0 = 0;         // first answer place, first place with a hidden state
  int32_t answers = 0;            // odds rows: after places p0..p0+answers
  int32_t K = 0;
  std::vector<uint16_t> h16;      // BF16 states of the prompt places h0..p0-1, [places, D]
  std::vector<float> h;           // states of the places p0-1.., [places, D]
  std::vector<uint32_t> top_ids;  // [answers, K]
  std::vector<float> top_p;
};

float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

bool read_walk(const fs::path& path, int32_t keep_prompt, size_t& D, Walk& w, std::string& err) {
  kps::keel::solospec::SafetensorsView st{};
  if (!kps::keel::solospec::SafetensorsView::open(path.string(), st, err)) return false;
  const auto& meta = st.metadata();
  const auto* ids = st.find_tensor("ids");
  const auto* h = st.find_tensor("h");
  const auto* ti = st.find_tensor("topk_ids");
  const auto* tp = st.find_tensor("topk_probs");
  if (!meta.count("p0") || !ids || !h || !ti || !tp || (D != 0 && static_cast<size_t>(h->shape[1]) != D)) {
    err = "not a recorded walk of one model with the others: " + path.string();
    return false;
  }
  D = static_cast<size_t>(h->shape[1]);
  w.name = meta.at("prompt_id");
  w.p0 = std::stoi(meta.at("p0"));
  const int32_t h_file0 = std::stoi(meta.at("h0"));
  w.ids.resize(static_cast<size_t>(ids->shape[0]));
  std::memcpy(w.ids.data(), ids->data, w.ids.size() * sizeof(int32_t));
  w.answers = static_cast<int32_t>(ti->shape[0]);
  w.K = static_cast<int32_t>(ti->shape[1]);
  w.top_ids.resize(static_cast<size_t>(w.answers) * static_cast<size_t>(w.K));
  w.top_p.resize(w.top_ids.size());
  std::memcpy(w.top_ids.data(), ti->data, w.top_ids.size() * 4);
  std::memcpy(w.top_p.data(), tp->data, w.top_p.size() * 4);
  w.h0 = std::max(0, w.p0 - 1 - keep_prompt);
  if (h_file0 > w.h0) {
    err = path.string() + " holds hidden states from token " + std::to_string(h_file0) + " on; these feeds need them from " +
          std::to_string(w.h0) + " (record with a larger --h-window)";
    return false;
  }
  const auto* src = reinterpret_cast<const uint16_t*>(h->data) + static_cast<size_t>(w.h0 - h_file0) * D;
  const size_t n_prompt = static_cast<size_t>(w.p0 - 1 - w.h0) * D;
  w.h16.assign(src, src + n_prompt);
  w.h.resize((static_cast<size_t>(h->shape[0]) - static_cast<size_t>(w.h0 - h_file0)) * D - n_prompt);
  for (size_t i = 0; i < w.h.size(); ++i) w.h[i] = from_bf16(src[n_prompt + i]);
  return true;
}

// One uniform number for (walk, seed, place, depth), the same for every drafter and setting.
double chance(uint64_t walk, uint64_t seed, uint64_t place, uint64_t d) {
  uint64_t x = walk * 0x9e3779b97f4a7c15ull ^ (seed + 1) * 0xbf58476d1ce4e5b9ull ^ place * 0x94d049bb133111ebull ^ (d + 7) * 0xd6e8feb86659fd93ull;
  for (int i = 0; i < 2; ++i) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; x ^= x >> 31;
  }
  return static_cast<double>(x >> 11) * 0x1.0p-53;
}

struct Feed {
  std::string name;
  bool as_before = false;  // rows as the serve left them before the look-back was kept whole
  int32_t prompt = 0;      // prompt places with rows
};

struct Setting {
  Feed feed;
  int32_t depth = 1;
  double stop = 0.0;
};

struct Tally {
  double steps = 0, words = 0, drafted = 0, outside = 0;
  std::array<double, kMaxDepth> tried{}, kept{}, overlap{}, asked{};
  void add(const Tally& o) {
    steps += o.steps; words += o.words; drafted += o.drafted; outside += o.outside;
    for (int32_t d = 0; d < kMaxDepth; ++d) {
      tried[d] += o.tried[d]; kept[d] += o.kept[d]; overlap[d] += o.overlap[d]; asked[d] += o.asked[d];
    }
  }
};

struct Lane {
  int32_t walk = -1, seed = 0, base = 0, kept = 0, drafted = 0;
  bool open = false, refused = false;
};

class Replay {
 public:
  Replay(NemoChonkAqlEngine& engine, const std::vector<Walk>& walks, double min_p)
      : engine_(engine), walks_(walks), min_p_(min_p), D_(static_cast<size_t>(engine.arch().dim)) {
    const auto& d2t = engine.mtp_draft_vocab_ids();
    head_v_ = static_cast<size_t>(engine.mtp_draft_vocab_size());
    row_of_.assign(static_cast<size_t>(engine.arch().vocab_size), -1);
    for (size_t i = 0; i < head_v_; ++i) row_of_[engine.mtp_draft_vocab_active() ? static_cast<size_t>(d2t[i]) : i] = static_cast<int32_t>(i);
  }

  bool run(const Setting& set, int32_t seeds, std::vector<Tally>& per_walk, std::string& err) {
    per_walk.assign(walks_.size(), {});
    open_ms_ = 0.0;
    opened_ = 0;
    std::vector<std::pair<int32_t, int32_t>> todo;
    for (int32_t s = seeds - 1; s >= 0; --s) {
      for (int32_t w = static_cast<int32_t>(walks_.size()) - 1; w >= 0; --w) todo.push_back({w, s});
    }
    std::vector<Lane> lanes(static_cast<size_t>(engine_.max_slots()));
    for (;;) {
      std::vector<int32_t> live;
      for (size_t l = 0; l < lanes.size(); ++l) {
        if (!lanes[l].open && !todo.empty()) {
          lanes[l] = Lane{todo.back().first, todo.back().second};
          todo.pop_back();
          if (!open_lane(static_cast<int32_t>(l), lanes[l], set, err)) return false;
        }
        if (lanes[l].open) live.push_back(static_cast<int32_t>(l));
      }
      if (live.empty()) return true;
      if (!step(live, lanes, set, per_walk, err)) return false;
    }
  }

  // Mean time to give one lane the rows of its prompt.
  double open_ms() const { return opened_ > 0 ? open_ms_ / opened_ : 0.0; }

 private:
  // Places are counted from the first one kept, so that a lane holds no memory for the prompt before it.
  int32_t local(const Walk& w, int32_t place) const { return place - w.h0; }
  const float* h_of(const Walk& w, int32_t place) const { return w.h.data() + static_cast<size_t>(place - (w.p0 - 1)) * D_; }

  bool open_lane(int32_t l, Lane& lane, const Setting& set, std::string& err) {
    const Walk& w = walks_[static_cast<size_t>(lane.walk)];
    lane.base = w.p0;
    lane.open = true;
    engine_.reset_slot(l);
    auto* sl = engine_.slot_state(l);
    sl->cur_pos = local(w, lane.base);
    sl->mtp_feed_from = std::max(0, sl->cur_pos - 1 - set.feed.prompt);
    std::memcpy(sl->trunk_last_h.data(), h_of(w, lane.base - 1), D_ * sizeof(float));
    // Row m of the prompt: the word after place m and the state of place m, a piece at a time as a server reads.
    constexpr int32_t kPiece = 512;
    double ms = 0.0;
    for (int32_t at = sl->mtp_feed_from; at < sl->cur_pos - 1; at += kPiece) {
      const int32_t n = std::min(kPiece, sl->cur_pos - 1 - at);
      NemoChonkAqlEngine::MtpRowFeed feed;
      for (int32_t i = 0; i < n; ++i) {
        feed.slot.push_back(l);
        feed.pos.push_back(at + i);
        feed.tok.push_back(w.ids[static_cast<size_t>(w.h0 + at + i + 1)]);
      }
      feed.h.resize(static_cast<size_t>(n) * D_);
      const uint16_t* src = w.h16.data() + static_cast<size_t>(at) * D_;
      for (size_t i = 0; i < feed.h.size(); ++i) feed.h[i] = from_bf16(src[i]);
      const auto t0 = std::chrono::steady_clock::now();
      if (!engine_.write_mtp_rows(feed, err)) return false;
      ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    open_ms_ += ms;
    ++opened_;
    return true;
  }

  bool step(std::vector<int32_t> live, std::vector<Lane>& lanes, const Setting& set, std::vector<Tally>& out, std::string& err) {
    const std::vector<int32_t> all = live;
    for (int32_t l : live) lanes[static_cast<size_t>(l)].kept = lanes[static_cast<size_t>(l)].drafted = 0, lanes[static_cast<size_t>(l)].refused = false;
    for (int32_t d = 0; d < set.depth && !live.empty(); ++d) {
      std::vector<int32_t> toks, m_pos, am;
      for (int32_t l : live) {
        const Lane& lane = lanes[static_cast<size_t>(l)];
        const Walk& w = walks_[static_cast<size_t>(lane.walk)];
        toks.push_back(w.ids[static_cast<size_t>(lane.base + d)]);
        m_pos.push_back(local(w, lane.base - 1 + d));
      }
      if (!engine_.forward_mtp_slots(live, toks, m_pos, d == 0, am, &logits_, err)) return false;
      std::vector<int32_t> next;
      for (size_t i = 0; i < live.size(); ++i) {
        Lane& lane = lanes[static_cast<size_t>(live[i])];
        const Walk& w = walks_[static_cast<size_t>(lane.walk)];
        Tally& t = out[static_cast<size_t>(lane.walk)];
        const float* row = logits_.data() + i * head_v_;
        const int32_t place = lane.base + d;
        const size_t o = static_cast<size_t>(place - w.p0) * static_cast<size_t>(w.K);
        const int32_t word = w.ids[static_cast<size_t>(place + 1)];
        const float best = *std::max_element(row, row + head_v_);
        double q_sum = 0.0;
        for (size_t v = 0; v < head_v_; ++v) {
          const double e = std::exp(static_cast<double>(row[v]) - best);
          if (e >= min_p_) q_sum += e;
        }
        auto q_of = [&](uint32_t id) {
          const int32_t r = row_of_[id];
          const double e = r < 0 ? 0.0 : std::exp(static_cast<double>(row[r]) - best);
          return e >= min_p_ ? e / q_sum : 0.0;
        };
        double p_sum = 0.0, p_word = 0.0, both = 0.0;
        const double p_floor = static_cast<double>(w.top_p[o]) * min_p_;
        for (int32_t k = 0; k < w.K; ++k) if (w.top_p[o + static_cast<size_t>(k)] >= p_floor) p_sum += w.top_p[o + static_cast<size_t>(k)];
        for (int32_t k = 0; k < w.K; ++k) {
          const double p = w.top_p[o + static_cast<size_t>(k)];
          if (p < p_floor) continue;
          const uint32_t id = w.top_ids[o + static_cast<size_t>(k)];
          both += std::min(p / p_sum, q_of(id));
          if (id == static_cast<uint32_t>(word)) p_word = p / p_sum;
        }
        ++lane.drafted;
        t.asked[static_cast<size_t>(d)] += 1.0;
        t.overlap[static_cast<size_t>(d)] += both;
        if (!lane.refused) {
          t.tried[static_cast<size_t>(d)] += 1.0;
          if (p_word <= 0.0) t.outside += 1.0;
          const double a = p_word > 0.0 ? std::min(1.0, q_of(static_cast<uint32_t>(word)) / p_word) : 0.0;
          if (chance(static_cast<uint64_t>(lane.walk), static_cast<uint64_t>(lane.seed), static_cast<uint64_t>(place), static_cast<uint64_t>(d)) < a) {
            ++lane.kept;
            t.kept[static_cast<size_t>(d)] += 1.0;
          } else {
            lane.refused = true;
          }
        }
        // The serve stops drafting after a word it was not sure of. What follows a refused word is never used.
        const double top_q = 1.0 / q_sum;
        if (!(set.stop > 0.0 && top_q < set.stop) && !lane.refused) next.push_back(live[i]);
        else if (lane.refused && !(set.stop > 0.0 && top_q < set.stop)) t.drafted += set.depth - lane.drafted;
      }
      live = std::move(next);
    }
    NemoChonkAqlEngine::MtpRowFeed feed;
    for (int32_t l : all) {
      Lane& lane = lanes[static_cast<size_t>(l)];
      const Walk& w = walks_[static_cast<size_t>(lane.walk)];
      Tally& t = out[static_cast<size_t>(lane.walk)];
      const int32_t n = lane.kept + 1;
      t.steps += 1.0;
      t.words += n;
      t.drafted += lane.drafted;
      auto* sl = engine_.slot_state(l);
      if (set.feed.as_before) {
        // The rows the drafter guessed stay, and the row nobody wrote counts as if it had been.
        sl->mtp_rows.end = local(w, lane.base + n - 1);
      } else {
        engine_.gather_kept_rows(feed, l, local(w, lane.base),
                                 std::span<const int32_t>(w.ids).subspan(static_cast<size_t>(lane.base), static_cast<size_t>(n)), h_of(w, lane.base));
      }
      lane.base += n;
      sl->cur_pos = local(w, lane.base);
      if (lane.base + set.depth + 1 >= w.p0 + w.answers) {
        lane.open = false;
        continue;
      }
      std::memcpy(sl->trunk_last_h.data(), h_of(w, lane.base - 1), D_ * sizeof(float));
    }
    return engine_.write_mtp_rows(feed, err);
  }

  NemoChonkAqlEngine& engine_;
  const std::vector<Walk>& walks_;
  double min_p_;
  size_t D_, head_v_ = 0;
  std::vector<int32_t> row_of_;
  std::vector<float> logits_;
  double open_ms_ = 0.0;
  int32_t opened_ = 0;
};

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t at = 0;
  while (at <= s.size()) {
    const size_t c = std::min(s.find(',', at), s.size());
    if (c > at) out.push_back(s.substr(at, c - at));
    at = c + 1;
  }
  return out;
}

double per(double a, double b) { return b > 0.0 ? a / b : 0.0; }

void print_tally(const char* tag, const std::string& drafter, const Setting& s, const std::string& what, const Tally& t) {
  std::printf("%s\t%s\t%s\t%d\t%.2f\t%s\t%.4f\t%.4f\t%.0f\t%.0f\t%.0f", tag, drafter.c_str(), s.feed.name.c_str(), s.depth, s.stop,
              what.c_str(), per(t.words, t.steps), per(t.drafted, t.steps), t.steps, t.words, t.outside);
  for (int32_t d = 0; d < kMaxDepth; ++d) std::printf("\t%.4f/%.4f", per(t.kept[d], t.tried[d]), per(t.overlap[d], t.asked[d]));
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> a{{"--lanes", "32"}, {"--seeds", "4"}, {"--depths", "1,4"}, {"--stops", "0.18"},
                                       {"--feeds", "before,0,32,256,1024,2048"}, {"--min-p", "0.005"}, {"--kv-quant", "tq4"},
                                       {"--kv-blendq", "balanced,mtp-f16"}, {"--draft-vocab", ""}, {"--drafters", "model"}, {"--window", "0"}};
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
  if (!a.count("--model") || !a.count("--hsaco") || !a.count("--walks")) {
    std::cerr << "usage: annul_nemochonk_draft_replay --model GGUF --hsaco FILE --walks DIR[,DIR]\n"
                 "  [--drafters model,name=override.safetensors] [--draft-vocab FILE] [--feeds before,0,32,2048]\n"
                 "  [--window ROWS] [--depths 1,4] [--stops 0,0.18] [--seeds 4] [--lanes 32] [--kv-quant tq4] [--kv-blendq SPEC]\n";
    return 2;
  }
  std::string err;
  std::vector<Setting> settings;
  int32_t keep_prompt = 1;
  for (const auto& f : split(a["--feeds"])) {
    Feed feed{f, f == "before", f == "before" ? 0 : std::stoi(f)};
    keep_prompt = std::max(keep_prompt, feed.prompt + 1);
    for (const auto& d : split(a["--depths"])) {
      for (const auto& c : split(a["--stops"])) settings.push_back({feed, std::clamp(std::stoi(d), 1, kMaxDepth), std::stod(c)});
    }
  }
  std::vector<Walk> walks;
  size_t D = 0;
  int32_t longest = 0;
  for (const auto& dir : split(a["--walks"])) {
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir)) if (e.path().extension() == ".safetensors") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
      Walk w;
      if (!read_walk(f, keep_prompt, D, w, err)) {
        std::cerr << err << "\n";
        return 1;
      }
      longest = std::max(longest, w.answers);
      if (w.answers > 16) walks.push_back(std::move(w));
    }
  }
  NemoChonkAqlEngine engine;
  kps::keel::NemoChonkInitOptions o{};
  o.max_slots = std::stoi(a["--lanes"]);
  o.mtp_window = std::stoi(a["--window"]);
  o.max_ctx = keep_prompt + longest + 16;
  o.max_batch = std::max(256, o.max_slots * NemoChonkAqlEngine::kMaxVerifyW);
  o.hsaco_path = a["--hsaco"];
  o.kv_quant = a["--kv-quant"] == "fp16" ? kps::keel::tq_kv::VellumKvQuantMode::FP16 : kps::keel::tq_kv::VellumKvQuantMode::TQ4;
  o.kv_blendq = a["--kv-blendq"];
  o.mtp_draft_vocab_path = a["--draft-vocab"];
  if (!engine.init(o, err) || !engine.load_model(a["--model"], err)) {
    std::cerr << "engine did not open: " << err << "\n";
    return 1;
  }
  if (!walks.empty() && static_cast<size_t>(engine.arch().dim) != D) {
    std::cerr << "these walks were recorded with another model\n";
    return 1;
  }
  std::cerr << "[replay] " << walks.size() << " walks, draft tokens " << engine.mtp_draft_vocab_size() << "\n";
  std::printf("what\tdrafter\tfeed\tdepth\tstop\twalk\ttokens_a_step\tdrafted_a_step\tsteps\ttokens\toutside");
  for (int32_t d = 1; d <= kMaxDepth; ++d) std::printf("\td%d kept/overlap", d);
  std::printf("\n");
  Replay replay(engine, walks, std::stod(a["--min-p"]));
  for (const auto& spec : split(a["--drafters"])) {
    const size_t eq = spec.find('=');
    const std::string name = spec.substr(0, eq);
    engine.clear_mtp_override();
    if (eq != std::string::npos && !engine.load_mtp_override_safetensors(spec.substr(eq + 1), err)) {
      std::cerr << name << ": " << err << "\n";
      return 1;
    }
    for (const auto& s : settings) {
      std::vector<Tally> t;
      if (!replay.run(s, std::stoi(a["--seeds"]), t, err)) {
        std::cerr << name << ": " << err << "\n";
        return 1;
      }
      Tally all;
      std::vector<double> each;
      for (size_t w = 0; w < walks.size(); ++w) {
        print_tally("walk", name, s, walks[w].name, t[w]);
        all.add(t[w]);
        each.push_back(per(t[w].words, t[w].steps));
      }
      std::sort(each.begin(), each.end());
      char range[64];
      std::snprintf(range, sizeof range, "low %.3f mid %.3f high %.3f", each.front(), each[each.size() / 2], each.back());
      print_tally("ALL", name, s, range, all);
      std::fflush(stdout);
      std::fprintf(stderr, "[replay] %-8s feed %-7s depth %d stop %.2f: %.3f tokens a step (%s), %.2f drafted, prompt rows in %.1f ms\n",
                   name.c_str(), s.feed.name.c_str(), s.depth, s.stop, per(all.words, all.steps), range, per(all.drafted, all.steps), replay.open_ms());
    }
  }
  return 0;
}
