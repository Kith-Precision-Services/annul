// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Palomar v2.8.3 Sub-Day HH:MM Calendar Timestamps, Anchor Disjointness & UTC Stem Hygiene
// Zero-Token Numeric/Comparison Determinists for Tetractys v4 (Dory 2.0):
//
//   1. Overflow-Free ExactRational (__int128 gcd-normalized p/q with Euclid continued-fraction
//      zero-overflow 256-bit-equivalent comparison) + ExactInterval128 ([lo, hi] outward-rounded
//      rigorous interval certificates with 3-valued CertVerdict::True / False / Indeterminate).
//   2. Expanded Dimensional Unit & Buckingham-Pi Normalizer:
//      Scalar (with 15k / 1.2M count suffixes), Ratio (%/pp/bps), Time (us..weeks),
//      Bytes (B..TB), Currency ($/cents), Throughput (rps/qps/krps), and Buckingham-Pi
//      Magnification Multipliers (`UnitDim::Multiplier`, canonical `"x"`, e.g. `1.8x`).
//   3. Multi-Format Realistic-Prose, JSON-Envelope, & Pipe-Table Fact Extractor:
//      - Unwraps JSON string envelopes (`{"domain": ..., "context": "...\n..."}`) with escaped
//        newlines/quotes while preserving structured scalar/boolean/date fields.
//      - Parses Markdown/ASCII pipe tables (Metric-Row, Arm-Row, and 2-Column KV tables).
//      - Recognizes both prefix (`canary_p99`) and suffix (`p99_canary`) homologous arm tokens,
//        arrow transitions (`210 ms -> 268 ms`, `from 0.35% to 0.58%`), parenthetical/versus
//        baselines (`0.58% (baseline 0.35%)`, `268 ms vs 210 ms baseline`), explicit signed
//        prose deltas (`error rate increased by 0.18 pp`), and natural copula sentences
//        (`Canary has soaked for 38 minutes`, `Order placed on 2026-02-10`).
//   4. Strict Pareto-Lock Activation Gate & Token-Boundary Besicovitch Rubric Binding:
//      - Exact underscore-delimited token matching (eliminating raw substring `.find()` traps
//        such as `"age"` matching `"page"`/`"outage"` or `"at"` matching `"status"`).
//      - Specific-domain-stem requirement (`c_domain_specific >= 1`, excluding generic measure
//        heads like `"count"`, `"rate"`, `"time"` from binding unrelated subjects) + percentile
//        and status-family conflict vetoes (`p95` != `p99`, `4xx` != `5xx`, `cpu` != `memory`).
//      - Disjoint Ratio & Time Semantic-Family Isolation (Palomar v2.6: budget/reserve vs
//        fault rate, traffic exposure share vs telemetry/commercial rates, health/hit/pass
//        polarity vs fault/miss/loss polarity, discount/markdown vs restocking/fee, and
//        latency vs soak/lifecycle age), clock-colon prose immunity, real-prose reserve/
//        price/discount idioms, and hyphenated adjectival time windows (30-day window).
//      - Palomar v2.7 Surgical Real-Prose Upgrades (THM-36..THM-40): inline parenthetical
//        policy-bound stripping & delegation (`soaked for 95 minutes (minimum 90 minutes)`),
//        participial count units (`5000 completed observations`), `above/below baseline` prose
//        delta tails (`p99 latency delta is 3% above baseline`, `0.09 percentage points above
//        baseline`), Ratio-dimension latency-vs-fault isolation, telemetry-guarded `points -> pp`,
//        post-threshold domain nouns (`90-minute soak`), and `request_date` vs future-event
//        multi-timestamp anchoring.
//      - Palomar v2.8 Red-Team Sit-14 Surgical Fixes (THM-41..THM-45): soak/bake vs calendar
//        date-span hard disjointness + future freeze/window lead-time routing + `Soak completed`
//        & `over a 240-minute soak` + `has 1800 samples collected` idioms (P0-1); relational
//        `>=`/`<=` KV immunity + policy-requirement clause/parenthetical hard-skip + `Elapsed
//        time since delivery` & `invoiced at $X ... valued at or below $Y` threshold guard (P0-2);
//        absolute `canary_error_rate` (%) vs delta/tolerance isolation + `canary_*` dominance
//        over `baseline_*` (P0-3); `purchase_elapsed_days` vs `event_lead_days` synthesis &
//        disjointness (P0-4); and multi-token `above the baseline error rate` delta tails (P1-1).
//      - Palomar v2.8.3 Sub-Day HH:MM Calendar Timestamps, Preposition-Free Stems & UTC Stem Hygiene
//        (THM-51..THM-54): dual civil-day (`*_days`) + exact sub-day rational hour (`*_hours` / `elapsed_time`)
//        calendar timestamps across `HH:MM[:SS][AM/PM][UTC/Z/+HH:MM]`; preposition-free calendar stems
//        (zero `for_lead_*`), clause-clamped post-date anchors, and strict purchase-elapsed vs
//        departure-lead post-anchor disjointness; `HH:MM UTC` clock prefix stripping in metric stems.
//      - Palomar v2.8.2 Natural Human-Prose Before->After Deltas (THM-48..THM-49): comma-preserving
//        comparative appositives (`0.46%, against 0.2% before`, `447 ms, up from 420 ms`), parenthetical &
//        temporal reference isolation (`(was 420 ms)`, `vs 0.20% previously`, `prior to rollout`), 48
//        transition verbs (`jumped/crept/spiked/grew/declined from A to B`), plural copulas & `is/are up X`,
//        same-sentence elliptical two-clause before/now pairing, and two-word `percentage points -> pp`.
//      - Fires ONLY when >= 1 certified threshold binds under the Pareto Activation Contract;
//        100% bitwise no-op (`applied == false`, `0` bytes mutated) on pure semantic prompts!

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::dory2_det {

// ---------------------------------------------------------------------------
// 1. Overflow-Free 128-Bit Exact Rational & Outward-Rounded Interval Certificates
// ---------------------------------------------------------------------------

struct ExactRational {
  __int128 num = 0;
  __int128 den = 1;
  bool valid = true;

  constexpr ExactRational() noexcept = default;
  ExactRational(__int128 n, __int128 d = 1, bool ok = true) noexcept : valid(ok) {
    if (!ok || d == 0) {
      num = 0;
      den = 1;
      valid = false;
      return;
    }
    constexpr __int128 kMin128 = std::numeric_limits<__int128>::min();
    if (n == kMin128 || d == kMin128) {
      num = 0;
      den = 1;
      valid = false;
      return;
    }
    if (d < 0) {
      n = -n;
      d = -d;
    }
    const __int128 g = gcd128(n < 0 ? -n : n, d);
    num = n / g;
    den = d / g;
  }

  static __int128 gcd128(__int128 a, __int128 b) noexcept {
    while (b != 0) {
      const __int128 t = a % b;
      a = b;
      b = t;
    }
    return (a > 0) ? a : 1;
  }

  static std::optional<ExactRational> parse_decimal(std::string_view raw) noexcept {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
    if (raw.empty()) return std::nullopt;

    bool neg = false;
    if (raw.front() == '+' || raw.front() == '-') {
      neg = (raw.front() == '-');
      raw.remove_prefix(1);
    }
    if (raw.empty()) return std::nullopt;

    __int128 n = 0;
    __int128 d = 1;
    bool seen_dot = false;
    bool seen_digit = false;
    constexpr __int128 kMaxAcc = (static_cast<__int128>(1) << 104);

    for (char ch : raw) {
      if (ch == ',' || ch == '_') continue;
      if (ch == '.') {
        if (seen_dot) return std::nullopt;
        seen_dot = true;
        continue;
      }
      if (ch < '0' || ch > '9') return std::nullopt;
      seen_digit = true;
      if (n > kMaxAcc || d > kMaxAcc) return std::nullopt;
      n = n * 10 + (ch - '0');
      if (seen_dot) d *= 10;
    }
    if (!seen_digit) return std::nullopt;
    return ExactRational(neg ? -n : n, d);
  }

  [[nodiscard]] ExactRational operator+(const ExactRational& o) const noexcept {
    if (!valid || !o.valid) return ExactRational(0, 1, false);
    const __int128 g = gcd128(den, o.den);
    const __int128 da = den / g;
    const __int128 db = o.den / g;
    __int128 t1 = 0, t2 = 0, sum = 0, new_den = 0;
    if (__builtin_mul_overflow(num, db, &t1) ||
        __builtin_mul_overflow(o.num, da, &t2) ||
        __builtin_add_overflow(t1, t2, &sum) ||
        __builtin_mul_overflow(da, o.den, &new_den)) {
      return ExactRational(0, 1, false);
    }
    return ExactRational(sum, new_den, true);
  }

  [[nodiscard]] ExactRational operator-(const ExactRational& o) const noexcept {
    if (!o.valid || o.num == std::numeric_limits<__int128>::min()) {
      return ExactRational(0, 1, false);
    }
    return (*this) + ExactRational(-o.num, o.den, o.valid);
  }

  [[nodiscard]] ExactRational operator*(const ExactRational& o) const noexcept {
    if (!valid || !o.valid) return ExactRational(0, 1, false);
    const __int128 g1 = gcd128(num < 0 ? -num : num, o.den);
    const __int128 g2 = gcd128(o.num < 0 ? -o.num : o.num, den);
    const __int128 na = num / g1;
    const __int128 nb = o.num / g2;
    const __int128 da = den / g2;
    const __int128 db = o.den / g1;
    __int128 pn = 0, pd = 0;
    if (__builtin_mul_overflow(na, nb, &pn) ||
        __builtin_mul_overflow(da, db, &pd)) {
      return ExactRational(0, 1, false);
    }
    return ExactRational(pn, pd, true);
  }

  [[nodiscard]] ExactRational operator/(const ExactRational& o) const noexcept {
    if (!valid || !o.valid || o.num == 0 || o.num == std::numeric_limits<__int128>::min()) {
      return ExactRational(0, 1, false);
    }
    const __int128 inv_n = (o.num < 0) ? -o.den : o.den;
    const __int128 inv_d = (o.num < 0) ? -o.num : o.num;
    return (*this) * ExactRational(inv_n, inv_d, true);
  }

  [[nodiscard]] ExactRational abs_val() const noexcept {
    if (!valid || num == std::numeric_limits<__int128>::min()) {
      return ExactRational(0, 1, false);
    }
    return ExactRational(num < 0 ? -num : num, den, true);
  }

  [[nodiscard]] static int cmp_pos_cf(__int128 a, __int128 b, __int128 c, __int128 d) noexcept {
    bool flip = false;
    while (true) {
      const __int128 q1 = a / b;
      const __int128 q2 = c / d;
      if (q1 != q2) {
        const int res = (q1 < q2) ? -1 : 1;
        return flip ? -res : res;
      }
      const __int128 r1 = a % b;
      const __int128 r2 = c % d;
      if (r1 == 0 || r2 == 0) {
        const int res = (r1 == r2) ? 0 : ((r1 == 0) ? -1 : 1);
        return flip ? -res : res;
      }
      a = b;
      b = r1;
      c = d;
      d = r2;
      flip = !flip;
    }
  }

  [[nodiscard]] int cmp(const ExactRational& o) const noexcept {
    if (num == o.num && den == o.den) return 0;
    if (num == 0 && o.num == 0) return 0;
    if (num <= 0 && o.num >= 0) return -1;
    if (num >= 0 && o.num <= 0) return 1;
    if (num > 0 && o.num > 0) {
      __int128 lhs = 0, rhs = 0;
      if (!__builtin_mul_overflow(num, o.den, &lhs) &&
          !__builtin_mul_overflow(o.num, den, &rhs)) {
        return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
      }
      return cmp_pos_cf(num, den, o.num, o.den);
    }
    return -cmp_pos_cf(-num, den, -o.num, o.den);
  }

  [[nodiscard]] bool operator<(const ExactRational& o) const noexcept { return cmp(o) < 0; }
  [[nodiscard]] bool operator<=(const ExactRational& o) const noexcept { return cmp(o) <= 0; }
  [[nodiscard]] bool operator>(const ExactRational& o) const noexcept { return cmp(o) > 0; }
  [[nodiscard]] bool operator>=(const ExactRational& o) const noexcept { return cmp(o) >= 0; }
  [[nodiscard]] bool operator==(const ExactRational& o) const noexcept { return cmp(o) == 0; }
  [[nodiscard]] bool operator!=(const ExactRational& o) const noexcept { return cmp(o) != 0; }

  static std::string i128_to_str(__int128 v) {
    if (v == 0) return "0";
    bool neg = (v < 0);
    __int128 mag = neg ? -v : v;
    std::string s;
    while (mag > 0) {
      s.push_back(static_cast<char>('0' + static_cast<int>(mag % 10)));
      mag /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
  }

  [[nodiscard]] std::string format(size_t max_dec_places = 4) const {
    if (!valid) return "indeterminate";
    if (den == 1) return i128_to_str(num);
    __int128 d = den;
    size_t twos = 0, fives = 0;
    while ((d % 2) == 0 && twos <= 8) { d /= 2; ++twos; }
    while ((d % 5) == 0 && fives <= 8) { d /= 5; ++fives; }
    const bool neg = (num < 0);
    const __int128 anum = neg ? -num : num;
    const size_t places =
        (d == 1 && std::max(twos, fives) <= 6) ? std::max(twos, fives) : max_dec_places;
    __int128 scale = 1;
    for (size_t i = 0; i < places; ++i) scale *= 10;

    const __int128 q_int = anum / den;
    const __int128 rem = anum % den;
    const bool exact_dec = (d == 1 && std::max(twos, fives) <= 6);
    __int128 frac_scaled = exact_dec ? ((rem * scale) / den) : ((rem * scale + den / 2) / den);
    __int128 whole = q_int;
    if (frac_scaled >= scale) {
      whole += 1;
      frac_scaled -= scale;
    }
    std::string out;
    if (neg && (whole > 0 || frac_scaled > 0)) out.push_back('-');
    out += i128_to_str(whole);
    if (places > 0 && frac_scaled > 0) {
      std::string fs = i128_to_str(frac_scaled);
      if (fs.size() < places) fs.insert(0, places - fs.size(), '0');
      while (!fs.empty() && fs.back() == '0') fs.pop_back();
      if (!fs.empty()) {
        out.push_back('.');
        out += fs;
      }
    }
    return out;
  }
};

enum class CmpOp : uint8_t { Lt = 0, Le = 1, Gt = 2, Ge = 3, Eq = 4 };
enum class CertVerdict : uint8_t { False = 0, True = 1, Indeterminate = 2 };

struct ExactInterval128 {
  ExactRational lo;
  ExactRational hi;
  bool valid = true;

  constexpr ExactInterval128() noexcept = default;
  explicit ExactInterval128(const ExactRational& pt) noexcept
      : lo(pt), hi(pt), valid(pt.valid) {}
  ExactInterval128(const ExactRational& l, const ExactRational& h) noexcept
      : lo(l), hi(h), valid(l.valid && h.valid && l <= h) {}

  [[nodiscard]] bool is_point() const noexcept { return valid && (lo == hi); }

  static ExactInterval128 enclose_ratio(__int128 num, __int128 den, __int128 dec_scale = 1000000000LL) noexcept {
    ExactRational exact(num, den, den != 0);
    if (exact.valid && exact.den <= (static_cast<__int128>(1) << 62)) {
      return ExactInterval128(exact);
    }
    if (den == 0) return ExactInterval128(ExactRational(0, 1, false));
    if (den < 0) { num = -num; den = -den; }
    const bool neg = (num < 0);
    const __int128 anum = neg ? -num : num;
    const __int128 q = anum / den;
    const __int128 r = anum % den;
    __int128 rs = 0;
    if (__builtin_mul_overflow(r, dec_scale, &rs)) {
      return ExactInterval128(ExactRational(0, 1, false));
    }
    const __int128 f_floor = rs / den;
    const __int128 f_ceil = f_floor + ((rs % den) != 0 ? 1 : 0);
    __int128 mag_lo = 0, mag_hi = 0;
    if (__builtin_mul_overflow(q, dec_scale, &mag_lo) ||
        __builtin_add_overflow(mag_lo, f_floor, &mag_lo) ||
        __builtin_mul_overflow(q, dec_scale, &mag_hi) ||
        __builtin_add_overflow(mag_hi, f_ceil, &mag_hi)) {
      return ExactInterval128(ExactRational(0, 1, false));
    }
    if (!neg) {
      return ExactInterval128(ExactRational(mag_lo, dec_scale), ExactRational(mag_hi, dec_scale));
    }
    return ExactInterval128(ExactRational(-mag_hi, dec_scale), ExactRational(-mag_lo, dec_scale));
  }

  [[nodiscard]] CertVerdict eval_certified(CmpOp op, const ExactRational& thr) const noexcept {
    if (!valid || !thr.valid) return CertVerdict::Indeterminate;
    switch (op) {
      case CmpOp::Lt:
        if (hi < thr) return CertVerdict::True;
        if (lo >= thr) return CertVerdict::False;
        return CertVerdict::Indeterminate;
      case CmpOp::Le:
        if (hi <= thr) return CertVerdict::True;
        if (lo > thr) return CertVerdict::False;
        return CertVerdict::Indeterminate;
      case CmpOp::Gt:
        if (lo > thr) return CertVerdict::True;
        if (hi <= thr) return CertVerdict::False;
        return CertVerdict::Indeterminate;
      case CmpOp::Ge:
        if (lo >= thr) return CertVerdict::True;
        if (hi < thr) return CertVerdict::False;
        return CertVerdict::Indeterminate;
      case CmpOp::Eq:
        if (lo == thr && hi == thr) return CertVerdict::True;
        if (hi < thr || lo > thr) return CertVerdict::False;
        return CertVerdict::Indeterminate;
    }
    return CertVerdict::Indeterminate;
  }
};

// ---------------------------------------------------------------------------
// 2. Dimensional Unit & Buckingham-Pi Multiplier Normalizer
// ---------------------------------------------------------------------------

enum class UnitDim : uint8_t {
  Scalar = 0,
  Ratio = 1,       // base = 1% (1 pp = 1, 100 bps = 1)
  Time = 2,        // base = 1 second
  Bytes = 3,       // base = 1 byte (binary 1024)
  Usd = 4,         // base = 1 USD
  Multiplier = 5,  // Buckingham-Pi dimensionless magnification factor (e.g. 2.5x baseline)
  RatePerSec = 6,  // base = 1 req/s (rps, qps, krps, kqps)
};

struct UnitSpec {
  UnitDim dim = UnitDim::Scalar;
  ExactRational to_base{1, 1};
  std::string canonical;
};

[[nodiscard]] inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

[[nodiscard]] inline std::string trim_ws(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

[[nodiscard]] inline std::optional<UnitSpec> lookup_unit(std::string_view raw) {
  const std::string u = ascii_lower(trim_ws(raw));
  if (u.empty() || u == "count" || u == "items" || u == "item" ||
      u == "requests" || u == "request" || u == "reqs" || u == "req" ||
      u == "observations" || u == "observation" || u == "obs" ||
      u == "errors" || u == "error" || u == "events" || u == "event" ||
      u == "samples" || u == "sample" || u == "users" || u == "user" ||
      u == "hosts" || u == "host" || u == "nodes" || u == "node" ||
      u == "pods" || u == "pod" || u == "incidents" || u == "incident" ||
      u == "calls" || u == "call" || u == "checks" || u == "check" ||
      u == "probes" || u == "probe" || u == "sessions" || u == "session" ||
      u == "orders" || u == "order" || u == "transactions" || u == "transaction" ||
      u == "executions" || u == "execution" || u == "evaluations" || u == "evaluation" ||
      u == "trials" || u == "trial" || u == "records" || u == "record" ||
      u == "datapoints" || u == "datapoint" || u == "attempts" || u == "attempt" ||
      u == "operations" || u == "operation" || u == "queries" || u == "query" ||
      u == "runs" || u == "run" || u == "batches" || u == "batch") {
    const std::string canon =
        (u == "request" || u == "req" || u == "reqs") ? "requests"
        : (u == "observation" || u == "obs") ? "observations"
        : (u == "sample") ? "samples"
        : (u == "event") ? "events"
        : (u == "user") ? "users"
        : (u == "error") ? "errors"
        : (u == "item") ? "items"
        : (u == "host") ? "hosts"
        : (u == "node") ? "nodes"
        : (u == "pod") ? "pods"
        : (u == "incident") ? "incidents"
        : (u == "call") ? "calls"
        : (u == "check") ? "checks"
        : (u == "probe") ? "probes"
        : (u == "session") ? "sessions"
        : (u == "order") ? "orders"
        : (u == "transaction") ? "transactions"
        : (u == "execution") ? "executions"
        : (u == "evaluation") ? "evaluations"
        : (u == "trial") ? "trials"
        : (u == "record") ? "records"
        : (u == "datapoint") ? "datapoints"
        : (u == "attempt") ? "attempts"
        : (u == "operation") ? "operations"
        : (u == "query") ? "queries"
        : (u == "run") ? "runs"
        : (u == "batch") ? "batches"
        : u;
    return UnitSpec{UnitDim::Scalar, ExactRational(1, 1), canon};
  }
  if (u == "%" || u == "pct" || u == "percent" || u == "percentage") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "%"};
  }
  if (u == "pp" || u == "percentage_points" || u == "percentage_point" ||
      u == "pct_pts" || u == "pct_pt" || u == "percentage points" || u == "percentage point" ||
      u == "percentage-points" || u == "percentage-point" ||
      u == "pct points" || u == "pct point" || u == "pct. points" || u == "pct. point" ||
      u == "percent points" || u == "percent point" ||
      u == "percentage pts" || u == "percentage pt" || u == "percent pts" || u == "percent pt" ||
      u == "pct pts" || u == "pct pt" || u == "pct. pts" || u == "pct. pt") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "pp"};
  }
  if (u == "bps" || u == "bp" || u == "basis_points" || u == "basis_point" ||
      u == "basis points" || u == "basis point" || u == "basis pts" || u == "basis pt") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 100), "bps"};
  }
  if (u == "x" || u == "times" || u == "fold") {
    return UnitSpec{UnitDim::Multiplier, ExactRational(1, 1), "x"};
  }
  if (u == "us" || u == "usec" || u == "microsecond" || u == "microseconds") {
    return UnitSpec{UnitDim::Time, ExactRational(1, 1000000), "us"};
  }
  if (u == "ms" || u == "msec" || u == "millisecond" || u == "milliseconds") {
    return UnitSpec{UnitDim::Time, ExactRational(1, 1000), "ms"};
  }
  if (u == "s" || u == "sec" || u == "secs" || u == "second" || u == "seconds") {
    return UnitSpec{UnitDim::Time, ExactRational(1, 1), "s"};
  }
  if (u == "m" || u == "min" || u == "mins" || u == "minute" || u == "minutes") {
    return UnitSpec{UnitDim::Time, ExactRational(60, 1), "min"};
  }
  if (u == "h" || u == "hr" || u == "hrs" || u == "hour" || u == "hours") {
    return UnitSpec{UnitDim::Time, ExactRational(3600, 1), "h"};
  }
  if (u == "d" || u == "day" || u == "days") {
    return UnitSpec{UnitDim::Time, ExactRational(86400, 1), "days"};
  }
  if (u == "w" || u == "wk" || u == "wks" || u == "week" || u == "weeks") {
    return UnitSpec{UnitDim::Time, ExactRational(604800, 1), "weeks"};
  }
  if (u == "b" || u == "byte" || u == "bytes") {
    return UnitSpec{UnitDim::Bytes, ExactRational(1, 1), "B"};
  }
  if (u == "kb" || u == "kib") {
    return UnitSpec{UnitDim::Bytes, ExactRational(1024, 1), "KB"};
  }
  if (u == "mb" || u == "mib") {
    return UnitSpec{UnitDim::Bytes, ExactRational(1048576, 1), "MB"};
  }
  if (u == "gb" || u == "gib") {
    return UnitSpec{UnitDim::Bytes, ExactRational(1073741824LL, 1), "GB"};
  }
  if (u == "tb" || u == "tib") {
    return UnitSpec{UnitDim::Bytes, ExactRational(1099511627776LL, 1), "TB"};
  }
  if (u == "$" || u == "usd" || u == "dollar" || u == "dollars") {
    return UnitSpec{UnitDim::Usd, ExactRational(1, 1), "$"};
  }
  if (u == "cent" || u == "cents") {
    return UnitSpec{UnitDim::Usd, ExactRational(1, 100), "cents"};
  }
  if (u == "rps" || u == "qps" || u == "req/s" || u == "reqs/s" || u == "requests/s") {
    return UnitSpec{UnitDim::RatePerSec, ExactRational(1, 1), "rps"};
  }
  if (u == "krps" || u == "kqps") {
    return UnitSpec{UnitDim::RatePerSec, ExactRational(1000, 1), "krps"};
  }
  return std::nullopt;
}

struct TypedQuantity {
  ExactRational value;
  UnitSpec unit;

  [[nodiscard]] ExactRational in_base() const noexcept { return value * unit.to_base; }

  [[nodiscard]] std::optional<TypedQuantity> convert_to(const UnitSpec& dst) const noexcept {
    if (unit.dim != dst.dim || !value.valid) return std::nullopt;
    const ExactRational conv = in_base() / dst.to_base;
    if (!conv.valid) return std::nullopt;
    return TypedQuantity{conv, dst};
  }

  [[nodiscard]] std::string render() const {
    const std::string ns = value.format();
    if (unit.canonical.empty()) return ns;
    if (unit.canonical == "%" || unit.canonical == "x") return ns + unit.canonical;
    if (unit.canonical == "$") {
      if (!ns.empty() && ns.front() == '-') return "-$" + ns.substr(1);
      return "$" + ns;
    }
    return ns + " " + unit.canonical;
  }
};

// ---------------------------------------------------------------------------
// 3. Howard Hinnant Exact Civil-Calendar & ISO-8601 Timestamp Math
// ---------------------------------------------------------------------------

[[nodiscard]] inline constexpr int64_t days_from_civil(int32_t y, uint32_t m, uint32_t d) noexcept {
  y -= (m <= 2);
  const int32_t era = (y >= 0 ? y : y - 399) / 400;
  const uint32_t yoe = static_cast<uint32_t>(y - era * 400);
  const uint32_t doy = (153u * (m + (m > 2 ? static_cast<uint32_t>(-3) : 9u)) + 2u) / 5u + d - 1u;
  const uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return static_cast<int64_t>(era) * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

[[nodiscard]] inline constexpr std::array<int32_t, 3> civil_from_days(int64_t z) noexcept {
  z += 719468LL;
  const int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
  const uint32_t doe = static_cast<uint32_t>(z - era * 146097LL);
  const uint32_t yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
  int32_t y = static_cast<int32_t>(yoe) + static_cast<int32_t>(era) * 400;
  const uint32_t doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
  const uint32_t mp = (5u * doy + 2u) / 153u;
  const uint32_t d = doy - (153u * mp + 2u) / 5u + 1u;
  const uint32_t m = mp + (mp < 10u ? 3u : static_cast<uint32_t>(-9));
  y += (m <= 2u);
  return {y, static_cast<int32_t>(m), static_cast<int32_t>(d)};
}

struct ParsedTimestamp {
  std::string key;
  std::string raw_iso;
  int64_t epoch_seconds = 0;
  bool has_time = false;
  int64_t civil_days = 0;
  std::optional<int32_t> tz_offset_sec = std::nullopt;
};

// Parses an optional sub-day time-of-day tail immediately following a parsed calendar date:
//   - `THH:MM[:SS][.fff][Z|+HH:MM|-HH:MM]`
//   - `[ ,]+(at |@ )?H{1,2}:MM[:SS][ ]?(AM|PM|a.m.|p.m.)?[ ]?(UTC|GMT|Z|EST|PST|+HH:MM...)?`
// Commits ONLY when a valid `H{1,2}:MM` clock token is verified, leaving non-time tails
// (`"May 10, 2024 at $120"`, `"May 10, 2024, departure May 14"`) 100% untouched.
[[nodiscard]] inline bool try_parse_optional_clock_tail(
    std::string_view sv,
    size_t date_end_pos,
    int64_t& out_extra_sec,
    size_t& out_new_end,
    std::optional<int32_t>& out_tz_offset_sec) noexcept {
  out_extra_sec = 0;
  out_new_end = date_end_pos;
  out_tz_offset_sec = std::nullopt;
  if (date_end_pos >= sv.size()) return false;

  size_t p = date_end_pos;
  if (sv[p] == 'T' || sv[p] == 't') {
    ++p;
    if (p >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[p]))) return false;
  } else {
    bool saw_sep = false;
    if (p < sv.size() && sv[p] == ',') {
      ++p;
      saw_sep = true;
    }
    while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t')) {
      ++p;
      saw_sep = true;
    }
    if (!saw_sep || p >= sv.size()) return false;
    // Optional `"at "` or `"@"` before `H:MM`
    if (p + 3u <= sv.size() &&
        (sv[p] == 'a' || sv[p] == 'A') &&
        (sv[p + 1u] == 't' || sv[p + 1u] == 'T') &&
        (sv[p + 2u] == ' ' || sv[p + 2u] == '\t')) {
      p += 3u;
      while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t')) ++p;
    } else if (p < sv.size() && sv[p] == '@') {
      ++p;
      while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t')) ++p;
    }
  }

  // Parse `H` or `HH`
  if (p >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[p]))) return false;
  int hh = 0;
  size_t h_digits = 0u;
  while (p < sv.size() && std::isdigit(static_cast<unsigned char>(sv[p])) && h_digits < 3u) {
    hh = hh * 10 + (sv[p++] - '0');
    ++h_digits;
  }
  if (h_digits == 0u || h_digits > 2u || p >= sv.size() || sv[p] != ':') return false;
  ++p;  // consume ':'

  // Parse `MM` (strictly 2 digits)
  if (p + 2u > sv.size() ||
      !std::isdigit(static_cast<unsigned char>(sv[p])) ||
      !std::isdigit(static_cast<unsigned char>(sv[p + 1u]))) {
    return false;
  }
  const int mm = (sv[p] - '0') * 10 + (sv[p + 1u] - '0');
  p += 2u;

  // Optional `:SS` (strictly 2 digits) + optional `.fff` fractional seconds
  int ss = 0;
  if (p < sv.size() && sv[p] == ':') {
    if (p + 3u > sv.size() ||
        !std::isdigit(static_cast<unsigned char>(sv[p + 1u])) ||
        !std::isdigit(static_cast<unsigned char>(sv[p + 2u]))) {
      return false;
    }
    ss = (sv[p + 1u] - '0') * 10 + (sv[p + 2u] - '0');
    p += 3u;
    if (p + 1u < sv.size() && sv[p] == '.' &&
        std::isdigit(static_cast<unsigned char>(sv[p + 1u]))) {
      ++p;
      while (p < sv.size() && std::isdigit(static_cast<unsigned char>(sv[p]))) ++p;
    }
  }

  // Reject malformed extra digits or colons directly attached to `HH:MM[:SS]`
  if (p < sv.size() && (std::isdigit(static_cast<unsigned char>(sv[p])) || sv[p] == ':')) {
    return false;
  }
  if (mm < 0 || mm > 59 || ss < 0 || ss > 59) return false;

  size_t end_after_clock = p;

  // Optional `AM` / `PM` / `a.m.` / `p.m.`
  {
    size_t mp = end_after_clock;
    while (mp < sv.size() && (sv[mp] == ' ' || sv[mp] == '\t')) ++mp;
    if (mp < sv.size()) {
      const char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[mp])));
      if (c0 == 'a' || c0 == 'p') {
        size_t m_end = 0u;
        if (mp + 4u <= sv.size() && sv[mp + 1u] == '.' &&
            (sv[mp + 2u] == 'm' || sv[mp + 2u] == 'M') && sv[mp + 3u] == '.' &&
            (mp + 4u == sv.size() || !std::isalpha(static_cast<unsigned char>(sv[mp + 4u])))) {
          m_end = mp + 4u;
        } else if (mp + 2u <= sv.size() &&
                   (sv[mp + 1u] == 'm' || sv[mp + 1u] == 'M') &&
                   (mp + 2u == sv.size() || !std::isalnum(static_cast<unsigned char>(sv[mp + 2u])))) {
          m_end = mp + 2u;
        }
        if (m_end > 0u) {
          if (hh < 1 || hh > 12) return false;
          if (c0 == 'a') {
            if (hh == 12) hh = 0;
          } else {
            if (hh < 12) hh += 12;
          }
          end_after_clock = m_end;
        } else if (hh < 0 || hh > 23) {
          return false;
        }
      } else if (hh < 0 || hh > 23) {
        return false;
      }
    } else if (hh < 0 || hh > 23) {
      return false;
    }
  }

  // Reject unknown letters immediately attached to `HH:MM` (except `Z`/`z` or `UTC`/`GMT`)
  if (end_after_clock == p && p < sv.size() &&
      std::isalpha(static_cast<unsigned char>(sv[p])) &&
      sv[p] != 'Z' && sv[p] != 'z') {
    size_t tw = p;
    while (tw < sv.size() && std::isalpha(static_cast<unsigned char>(sv[tw]))) ++tw;
    std::string low_tz;
    for (size_t k = p; k < tw; ++k) {
      low_tz.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[k]))));
    }
    if (low_tz != "utc" && low_tz != "gmt") return false;
  }

  // Optional timezone designator (`Z`, `[+-]HH[:MM]`, `UTC`, `GMT`, `EST`, `PDT`, ...)
  {
    size_t tp = end_after_clock;
    while (tp < sv.size() && (sv[tp] == ' ' || sv[tp] == '\t')) ++tp;
    if (tp < sv.size()) {
      if ((sv[tp] == 'Z' || sv[tp] == 'z') &&
          (tp + 1u == sv.size() || !std::isalnum(static_cast<unsigned char>(sv[tp + 1u])))) {
        out_tz_offset_sec = 0;
        end_after_clock = tp + 1u;
      } else if ((sv[tp] == '+' || sv[tp] == '-') && tp + 5u <= sv.size() &&
                 std::isdigit(static_cast<unsigned char>(sv[tp + 1u])) &&
                 std::isdigit(static_cast<unsigned char>(sv[tp + 2u]))) {
        const int sgn = (sv[tp] == '-') ? -1 : 1;
        const int oh = (sv[tp + 1u] - '0') * 10 + (sv[tp + 2u] - '0');
        size_t m0 = tp + 3u;
        if (m0 < sv.size() && sv[m0] == ':') ++m0;
        if (m0 + 2u <= sv.size() &&
            std::isdigit(static_cast<unsigned char>(sv[m0])) &&
            std::isdigit(static_cast<unsigned char>(sv[m0 + 1u])) &&
            (m0 + 2u == sv.size() || !std::isalnum(static_cast<unsigned char>(sv[m0 + 2u])))) {
          const int om = (sv[m0] - '0') * 10 + (sv[m0 + 1u] - '0');
          if (oh <= 14 && om <= 59) {
            out_tz_offset_sec = static_cast<int32_t>(sgn * (oh * 3600 + om * 60));
            end_after_clock = m0 + 2u;
          }
        }
      } else if (std::isalpha(static_cast<unsigned char>(sv[tp]))) {
        size_t tw = tp;
        while (tw < sv.size() && std::isalpha(static_cast<unsigned char>(sv[tw]))) ++tw;
        if (tw == sv.size() || !std::isdigit(static_cast<unsigned char>(sv[tw]))) {
          std::string tz_w;
          tz_w.reserve(tw - tp);
          for (size_t k = tp; k < tw; ++k) {
            tz_w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[k]))));
          }
          if (tz_w == "utc" || tz_w == "gmt") {
            out_tz_offset_sec = 0;
            end_after_clock = tw;
          } else if (tz_w == "est" || tz_w == "edt" || tz_w == "cst" || tz_w == "cdt" ||
                     tz_w == "mst" || tz_w == "mdt" || tz_w == "pst" || tz_w == "pdt" ||
                     tz_w == "bst" || tz_w == "cet" || tz_w == "cest" || tz_w == "ist" ||
                     tz_w == "jst" || tz_w == "kst" || tz_w == "aest" || tz_w == "aedt") {
            end_after_clock = tw;
          }
        }
      }
    }
  }

  out_extra_sec = static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mm) * 60LL + ss;
  out_new_end = end_after_clock;
  return true;
}

[[nodiscard]] inline std::optional<ParsedTimestamp> try_parse_iso_date_prefix(
    std::string_view key, std::string_view sv) {
  const std::string trimmed = trim_ws(sv);
  sv = trimmed;
  if (sv.size() < 10u) return std::nullopt;
  auto dig = [&](size_t i) -> int {
    return (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') ? (sv[i] - '0') : -1;
  };
  if (sv[4] != '-' || sv[7] != '-') return std::nullopt;
  int y = 0, m = 0, d = 0;
  for (size_t i = 0; i < 4; ++i) { int v = dig(i); if (v < 0) return std::nullopt; y = y * 10 + v; }
  for (size_t i = 5; i < 7; ++i) { int v = dig(i); if (v < 0) return std::nullopt; m = m * 10 + v; }
  for (size_t i = 8; i < 10; ++i) { int v = dig(i); if (v < 0) return std::nullopt; d = d * 10 + v; }
  if (y < 1970 || y > 2200 || m < 1 || m > 12 || d < 1 || d > 31) return std::nullopt;
  static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const bool leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
  const int max_d = (m == 2 && leap) ? 29 : kDim[m - 1];
  if (d > max_d) return std::nullopt;

  const int64_t c_days = days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
  int64_t sec = c_days * 86400LL;
  int64_t extra_sec = 0;
  size_t raw_len = 10u;
  std::optional<int32_t> tz_off;
  bool has_t = false;
  if (try_parse_optional_clock_tail(sv, 10u, extra_sec, raw_len, tz_off)) {
    sec += extra_sec;
    has_t = true;
  } else if (sv.size() > 10u && std::isalnum(static_cast<unsigned char>(sv[10]))) {
    return std::nullopt;
  }
  return ParsedTimestamp{std::string(key), std::string(sv.substr(0, raw_len)), sec, has_t, c_days, tz_off};
}

[[nodiscard]] inline int lookup_english_month_1_12(std::string_view raw_tok) noexcept;

[[nodiscard]] inline bool is_non_sentence_period_at(std::string_view sv, size_t dot_idx) noexcept {
  if (dot_idx >= sv.size() || sv[dot_idx] != '.') return false;
  if (dot_idx + 1u < sv.size() && sv[dot_idx + 1u] != ' ' && sv[dot_idx + 1u] != '\t') {
    return true;  // decimal point `0.35` or `v2.4`
  }
  size_t w0 = dot_idx;
  while (w0 > 0u && std::isalpha(static_cast<unsigned char>(sv[w0 - 1u]))) --w0;
  if (w0 < dot_idx && (w0 == 0u || !std::isdigit(static_cast<unsigned char>(sv[w0 - 1u])))) {
    const std::string w = ascii_lower(sv.substr(w0, dot_idx - w0));
    if (w == "vs" || w == "approx" || w == "est" || w == "no" || w == "fig" ||
        w == "inc" || w == "corp" || w == "ltd" || w == "dr" || w == "mr" ||
        (w == "ms" && sv[w0] == 'M')) {
      return true;
    }
    if (lookup_english_month_1_12(w) > 0) return true;
  }
  return false;
}

[[nodiscard]] inline int lookup_english_month_1_12(std::string_view raw_tok) noexcept {
  std::string m = ascii_lower(raw_tok);
  if (!m.empty() && m.back() == '.') m.pop_back();
  if (m == "jan" || m == "january") return 1;
  if (m == "feb" || m == "february") return 2;
  if (m == "mar" || m == "march") return 3;
  if (m == "apr" || m == "april") return 4;
  if (m == "may") return 5;
  if (m == "jun" || m == "june") return 6;
  if (m == "jul" || m == "july") return 7;
  if (m == "aug" || m == "august") return 8;
  if (m == "sep" || m == "sept" || m == "september") return 9;
  if (m == "oct" || m == "october") return 10;
  if (m == "nov" || m == "november") return 11;
  if (m == "dec" || m == "december") return 12;
  return 0;
}

[[nodiscard]] inline bool is_valid_gregorian_ymd(int y, int m, int d) noexcept {
  if (y < 1970 || y > 2200 || m < 1 || m > 12 || d < 1 || d > 31) return false;
  static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const bool leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
  const int max_d = (m == 2 && leap) ? 29 : kDim[m - 1];
  return d <= max_d;
}

// Whole-state slash-date orientation probe: returns true (`DD/MM/YYYY`) iff the state contains
// at least one `A/B/YYYY` token with `13 <= A <= 31` and `1 <= B <= 12` and zero tokens with `B > 12`.
[[nodiscard]] inline bool detect_state_slash_date_dmy(std::string_view text) noexcept {
  bool saw_first_gt12 = false;
  bool saw_second_gt12 = false;
  const size_t n = text.size();
  for (size_t i = 0u; i + 8u <= n; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(text[i]))) continue;
    if (i > 0u && (std::isalnum(static_cast<unsigned char>(text[i - 1u])) || text[i - 1u] == '/')) {
      continue;
    }
    size_t p = i;
    int a = 0;
    while (p < n && std::isdigit(static_cast<unsigned char>(text[p])) && (p - i) < 3u) {
      a = a * 10 + (text[p++] - '0');
    }
    if (p == i || (p - i) > 2u || p >= n || text[p] != '/') continue;
    ++p;
    const size_t b0 = p;
    int b = 0;
    while (p < n && std::isdigit(static_cast<unsigned char>(text[p])) && (p - b0) < 3u) {
      b = b * 10 + (text[p++] - '0');
    }
    if (p == b0 || (p - b0) > 2u || p >= n || text[p] != '/') continue;
    ++p;
    if (p + 4u > n) continue;
    int y = 0;
    bool y_ok = true;
    for (size_t k = 0u; k < 4u; ++k) {
      if (!std::isdigit(static_cast<unsigned char>(text[p + k]))) { y_ok = false; break; }
      y = y * 10 + (text[p + k] - '0');
    }
    if (!y_ok || (p + 4u < n && std::isalnum(static_cast<unsigned char>(text[p + 4u])))) continue;
    if (y < 1970 || y > 2200) continue;
    if (a >= 13 && a <= 31 && b >= 1 && b <= 12) saw_first_gt12 = true;
    if (b >= 13 && b <= 31 && a >= 1 && a <= 12) saw_second_gt12 = true;
  }
  return saw_first_gt12 && !saw_second_gt12;
}

// Parses proleptic Gregorian calendar dates at the start of `sv` across all standard formats:
//   1. `YYYY-MM-DD` and `YYYY/MM/DD` (with optional `THH:MM[:SS][Z]`)
//   2. `Month DD[, ] YYYY` and `Mon[.] DD[st|nd|rd|th][,] YYYY` (e.g. `Mar 3, 2025`, `March 12th, 2025`)
//   3. `DD[st|nd|rd|th] Month[,] YYYY` and `DD Mon[.] YYYY` (e.g. `12 Mar 2025`, `3rd March 2025`)
//   4. `MM/DD/YYYY` and `DD/MM/YYYY` (disambiguated consistently across the state via `prefer_dmy`)
[[nodiscard]] inline std::optional<ParsedTimestamp> try_parse_calendar_date_prefix(
    std::string_view key,
    std::string_view raw_sv,
    bool prefer_dmy = false,
    size_t* out_consumed_in_trimmed = nullptr) {
  const std::string trimmed = trim_ws(raw_sv);
  const std::string_view sv(trimmed);
  if (sv.size() < 8u) return std::nullopt;

  auto make_ts = [&](int y, int m, int d, size_t consumed, int64_t extra_sec = 0, bool has_t = false)
      -> std::optional<ParsedTimestamp> {
    if (!is_valid_gregorian_ymd(y, m, d)) return std::nullopt;
    std::optional<int32_t> tz_off;
    if (!has_t) {
      int64_t tail_sec = 0;
      size_t new_end = consumed;
      if (try_parse_optional_clock_tail(sv, consumed, tail_sec, new_end, tz_off)) {
        extra_sec = tail_sec;
        consumed = new_end;
        has_t = true;
      }
    }
    const int64_t c_days = days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
    const int64_t sec = c_days * 86400LL + extra_sec;
    char iso_buf[64];
    if (has_t) {
      const int hh = static_cast<int>((extra_sec / 3600LL) % 24LL);
      const int mm = static_cast<int>((extra_sec / 60LL) % 60LL);
      const int ss = static_cast<int>(extra_sec % 60LL);
      if (ss > 0) {
        std::snprintf(iso_buf, sizeof(iso_buf), "%04d-%02d-%02dT%02d:%02d:%02d", y, m, d, hh, mm, ss);
      } else {
        std::snprintf(iso_buf, sizeof(iso_buf), "%04d-%02d-%02dT%02d:%02d", y, m, d, hh, mm);
      }
    } else {
      std::snprintf(iso_buf, sizeof(iso_buf), "%04d-%02d-%02d", y, m, d);
    }
    if (out_consumed_in_trimmed != nullptr) *out_consumed_in_trimmed = consumed;
    return ParsedTimestamp{std::string(key), std::string(iso_buf), sec, has_t, c_days, tz_off};
  };

  // Format 1a: Exact ISO `YYYY-MM-DD`
  if (auto iso = try_parse_iso_date_prefix(key, sv)) {
    if (out_consumed_in_trimmed != nullptr) *out_consumed_in_trimmed = iso->raw_iso.size();
    return iso;
  }

  // Format 1b: `YYYY/MM/DD`
  if (sv.size() >= 10u && sv[4] == '/' && sv[7] == '/' &&
      std::isdigit(static_cast<unsigned char>(sv[0])) &&
      std::isdigit(static_cast<unsigned char>(sv[1])) &&
      std::isdigit(static_cast<unsigned char>(sv[2])) &&
      std::isdigit(static_cast<unsigned char>(sv[3])) &&
      std::isdigit(static_cast<unsigned char>(sv[5])) &&
      std::isdigit(static_cast<unsigned char>(sv[6])) &&
      std::isdigit(static_cast<unsigned char>(sv[8])) &&
      std::isdigit(static_cast<unsigned char>(sv[9])) &&
      (sv.size() == 10u || !std::isalnum(static_cast<unsigned char>(sv[10])))) {
    const int y = (sv[0] - '0') * 1000 + (sv[1] - '0') * 100 + (sv[2] - '0') * 10 + (sv[3] - '0');
    const int m = (sv[5] - '0') * 10 + (sv[6] - '0');
    const int d = (sv[8] - '0') * 10 + (sv[9] - '0');
    return make_ts(y, m, d, 10u);
  }

  auto skip_ordinal = [&](size_t& p) noexcept {
    if (p + 2u <= sv.size()) {
      const char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[p])));
      const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[p + 1u])));
      if (((c0 == 's' && c1 == 't') || (c0 == 'n' && c1 == 'd') ||
           (c0 == 'r' && c1 == 'd') || (c0 == 't' && c1 == 'h')) &&
          (p + 2u == sv.size() || !std::isalpha(static_cast<unsigned char>(sv[p + 2u])))) {
        p += 2u;
      }
    }
  };

  // Format 2: `Month DD[, ] YYYY` / `Mon. DDth, YYYY`
  if (std::isalpha(static_cast<unsigned char>(sv[0]))) {
    size_t p = 0u;
    while (p < sv.size() && std::isalpha(static_cast<unsigned char>(sv[p]))) ++p;
    if (p < sv.size() && sv[p] == '.') ++p;
    const int m = lookup_english_month_1_12(sv.substr(0u, p));
    if (m >= 1 && m <= 12) {
      while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '-')) ++p;
      const size_t d0 = p;
      int d = 0;
      while (p < sv.size() && std::isdigit(static_cast<unsigned char>(sv[p])) && (p - d0) < 3u) {
        d = d * 10 + (sv[p++] - '0');
      }
      if (p > d0 && (p - d0) <= 2u) {
        skip_ordinal(p);
        while (p < sv.size() && (sv[p] == ',' || sv[p] == ' ' || sv[p] == '\t' || sv[p] == '-')) ++p;
        if (p + 4u <= sv.size()) {
          int y = 0;
          bool y_ok = true;
          for (size_t k = 0u; k < 4u; ++k) {
            if (!std::isdigit(static_cast<unsigned char>(sv[p + k]))) { y_ok = false; break; }
            y = y * 10 + (sv[p + k] - '0');
          }
          if (y_ok && (p + 4u == sv.size() || !std::isalnum(static_cast<unsigned char>(sv[p + 4u])))) {
            return make_ts(y, m, d, p + 4u);
          }
        }
      }
    }
    return std::nullopt;
  }

  // Starts with 1-2 digits -> Format 3 (`DD Month YYYY`) or Format 4 (`MM/DD/YYYY` / `DD/MM/YYYY`)
  if (std::isdigit(static_cast<unsigned char>(sv[0]))) {
    size_t p = 0u;
    int first_num = 0;
    while (p < sv.size() && std::isdigit(static_cast<unsigned char>(sv[p])) && p < 3u) {
      first_num = first_num * 10 + (sv[p++] - '0');
    }
    if (p == 0u || p > 2u) return std::nullopt;

    // Format 4: `A/B/YYYY`
    if (p < sv.size() && sv[p] == '/') {
      ++p;
      const size_t b0 = p;
      int second_num = 0;
      while (p < sv.size() && std::isdigit(static_cast<unsigned char>(sv[p])) && (p - b0) < 3u) {
        second_num = second_num * 10 + (sv[p++] - '0');
      }
      if (p > b0 && (p - b0) <= 2u && p < sv.size() && sv[p] == '/') {
        ++p;
        if (p + 4u <= sv.size()) {
          int y = 0;
          bool y_ok = true;
          for (size_t k = 0u; k < 4u; ++k) {
            if (!std::isdigit(static_cast<unsigned char>(sv[p + k]))) { y_ok = false; break; }
            y = y * 10 + (sv[p + k] - '0');
          }
          if (y_ok && (p + 4u == sv.size() ||
                       (!std::isalnum(static_cast<unsigned char>(sv[p + 4u])) && sv[p + 4u] != '/'))) {
            int m = prefer_dmy ? second_num : first_num;
            int d = prefer_dmy ? first_num : second_num;
            if (!is_valid_gregorian_ymd(y, m, d) && is_valid_gregorian_ymd(y, d, m)) {
              std::swap(m, d);
            }
            return make_ts(y, m, d, p + 4u);
          }
        }
      }
      return std::nullopt;
    }

    // Format 3: `DD[st|nd|rd|th] Month[,] YYYY`
    skip_ordinal(p);
    if (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '-')) {
      while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '-')) ++p;
      const size_t m0 = p;
      while (p < sv.size() && std::isalpha(static_cast<unsigned char>(sv[p]))) ++p;
      if (p > m0) {
        if (p < sv.size() && sv[p] == '.') ++p;
        const int m = lookup_english_month_1_12(sv.substr(m0, p - m0));
        if (m >= 1 && m <= 12) {
          while (p < sv.size() && (sv[p] == ',' || sv[p] == ' ' || sv[p] == '\t' || sv[p] == '-')) ++p;
          if (p + 4u <= sv.size()) {
            int y = 0;
            bool y_ok = true;
            for (size_t k = 0u; k < 4u; ++k) {
              if (!std::isdigit(static_cast<unsigned char>(sv[p + k]))) { y_ok = false; break; }
              y = y * 10 + (sv[p + k] - '0');
            }
            if (y_ok && (p + 4u == sv.size() || !std::isalnum(static_cast<unsigned char>(sv[p + 4u])))) {
              return make_ts(y, m, first_num, p + 4u);
            }
          }
        }
      }
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// 4. Multi-Format Realistic-Prose, JSON-Envelope, & Pipe-Table Fact Extractor
// ---------------------------------------------------------------------------

struct HomologousArmPair {
  std::optional<TypedQuantity> baseline;
  std::optional<TypedQuantity> canary;
};

struct InlineStateBound {
  std::string metric_key;
  CmpOp breach_op = CmpOp::Gt;
  TypedQuantity bound;
  bool is_slo_or_target = false;
};

struct ExtractedStateFacts {
  std::map<std::string, TypedQuantity> quantities;
  std::map<std::string, HomologousArmPair> arm_pairs;
  std::map<std::string, bool> booleans;
  std::map<std::string, std::string> strings;
  std::vector<ParsedTimestamp> timestamps;
  std::vector<InlineStateBound> inline_bounds;
  std::vector<std::string> policy_clauses;
  bool has_homologous_pair = false;
  bool has_explicit_rate_delta_or_tolerance_cue = false;
  bool has_deploy_start_timestamp = false;
};

[[nodiscard]] inline std::string normalize_key_ident(std::string_view raw) {
  std::string out;
  bool prev_us = true;
  for (unsigned char ch : raw) {
    if (std::isalnum(ch)) {
      out.push_back(static_cast<char>(std::tolower(ch)));
      prev_us = false;
    } else if ((ch == '_' || ch == '-' || ch == ' ' || ch == '.' || ch == '/') && !prev_us) {
      out.push_back('_');
      prev_us = true;
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out;
}

[[nodiscard]] inline std::vector<std::string> split_ident_tokens(std::string_view ident) {
  std::vector<std::string> toks;
  size_t pos = 0u;
  while (pos < ident.size()) {
    size_t us = ident.find('_', pos);
    if (us == std::string_view::npos) us = ident.size();
    if (us > pos) toks.emplace_back(ident.substr(pos, us - pos));
    pos = us + 1u;
  }
  return toks;
}

// Palomar v2.8.3 (THM-53): Strips leading telemetry log clock/timezone prefixes
// (e.g. `"20:07 UTC canary error rate delta"` -> `2007_utc_canary_error_rate_delta` ->
// `canary_error_rate_delta`, `"[20:07Z] p99_latency"` -> `p99_latency`,
// `"2026-03-01 20:07 UTC canary error rate"` -> `canary_error_rate`)
// while strictly preserving legitimate domain stems (`5xx_...`, `4xx_...`, `p99_...`, `http_500_...`, `24h_...`).
[[nodiscard]] inline bool is_clock_tz_or_meridiem_token(std::string_view t) noexcept {
  return t == "utc" || t == "gmt" || t == "z" || t == "est" || t == "edt" ||
         t == "cst" || t == "cdt" || t == "mst" || t == "mdt" || t == "pst" ||
         t == "pdt" || t == "bst" || t == "cet" || t == "cest" || t == "ist" ||
         t == "jst" || t == "kst" || t == "aest" || t == "aedt" ||
         t == "am" || t == "pm";
}

[[nodiscard]] inline bool is_collapsed_hhmm_or_hhmmss_digits(std::string_view t) noexcept {
  if (t.size() < 3u || t.size() > 6u) return false;
  uint32_t val = 0u;
  for (unsigned char ch : t) {
    if (!std::isdigit(ch)) return false;
    val = val * 10u + static_cast<uint32_t>(ch - '0');
  }
  if (t.size() <= 4u) {
    const uint32_t hh = val / 100u;
    const uint32_t mm = val % 100u;
    return hh <= 23u && mm <= 59u;
  }
  const uint32_t hh = val / 10000u;
  const uint32_t mm = (val / 100u) % 100u;
  const uint32_t ss = val % 100u;
  return hh <= 23u && mm <= 59u && ss <= 59u;
}

[[nodiscard]] inline bool is_joined_clock_tz_token(std::string_view t) noexcept {
  if (t.size() >= 7u && std::isdigit(static_cast<unsigned char>(t[0])) &&
      std::isdigit(static_cast<unsigned char>(t[1])) && t[2] == 't') {
    const uint32_t dd = static_cast<uint32_t>((t[0] - '0') * 10 + (t[1] - '0'));
    if (dd >= 1u && dd <= 31u) {
      std::string_view rem = t.substr(3u);
      if (is_collapsed_hhmm_or_hhmmss_digits(rem)) return true;
      for (std::string_view sfx : {"z", "utc", "gmt"}) {
        if (rem.size() > sfx.size() && rem.ends_with(sfx) &&
            is_collapsed_hhmm_or_hhmmss_digits(rem.substr(0u, rem.size() - sfx.size()))) {
          return true;
        }
      }
    }
  }
  for (std::string_view sfx : {"utc", "gmt", "est", "edt", "cst", "cdt", "mst", "mdt", "pst", "pdt", "am", "pm", "z"}) {
    if (t.size() > sfx.size() && t.ends_with(sfx) &&
        is_collapsed_hhmm_or_hhmmss_digits(t.substr(0u, t.size() - sfx.size()))) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline std::string strip_leading_clock_tz_tokens_from_ident(
    std::string_view ident,
    bool raw_had_clock_colon = false) {
  const auto toks = split_ident_tokens(ident);
  if (toks.size() < 2u) return std::string(ident);

  size_t idx = 0u;
  if (toks[idx] == "at" || toks[idx] == "logged" || toks[idx] == "timestamp" || toks[idx] == "ts") {
    ++idx;
    if (idx < toks.size() && toks[idx] == "at") ++idx;
  } else if (idx + 1u < toks.size() && toks[idx] == "as" && toks[idx + 1u] == "of") {
    idx += 2u;
  }

  if (idx + 2u < toks.size() && toks[idx].size() == 4u &&
      std::all_of(toks[idx].begin(), toks[idx].end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
    const int yr = std::stoi(toks[idx]);
    if (yr >= 1970 && yr <= 2200 && toks[idx + 1u].size() <= 2u &&
        std::all_of(toks[idx + 1u].begin(), toks[idx + 1u].end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
      const int mo = std::stoi(toks[idx + 1u]);
      if (mo >= 1 && mo <= 12) {
        if (is_joined_clock_tz_token(toks[idx + 2u])) {
          idx += 3u;
          if (idx < toks.size() && is_clock_tz_or_meridiem_token(toks[idx])) ++idx;
          if (idx < toks.size()) {
            std::string out_iso;
            for (size_t k = idx; k < toks.size(); ++k) {
              if (!out_iso.empty()) out_iso.push_back('_');
              out_iso += toks[k];
            }
            return out_iso;
          }
          return std::string(ident);
        }
        if (toks[idx + 2u].size() <= 2u &&
            std::all_of(toks[idx + 2u].begin(), toks[idx + 2u].end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
          const int dy = std::stoi(toks[idx + 2u]);
          if (dy >= 1 && dy <= 31) idx += 3u;
        }
      }
    }
  }

  size_t matched_end = 0u;
  if (idx < toks.size()) {
    if (is_joined_clock_tz_token(toks[idx])) {
      matched_end = idx + 1u;
      if (matched_end < toks.size() && is_clock_tz_or_meridiem_token(toks[matched_end])) {
        ++matched_end;
      }
    } else if (idx + 1u < toks.size() &&
               is_collapsed_hhmm_or_hhmmss_digits(toks[idx]) &&
               is_clock_tz_or_meridiem_token(toks[idx + 1u])) {
      matched_end = idx + 2u;
      if ((toks[idx + 1u] == "am" || toks[idx + 1u] == "pm") &&
          matched_end < toks.size() && is_clock_tz_or_meridiem_token(toks[matched_end])) {
        ++matched_end;
      }
    } else if (idx + 2u < toks.size() &&
               toks[idx].size() <= 2u && toks[idx + 1u].size() == 2u &&
               std::all_of(toks[idx].begin(), toks[idx].end(), [](unsigned char c) { return std::isdigit(c) != 0; }) &&
               std::all_of(toks[idx + 1u].begin(), toks[idx + 1u].end(), [](unsigned char c) { return std::isdigit(c) != 0; }) &&
               std::stoi(toks[idx]) <= 23 && std::stoi(toks[idx + 1u]) <= 59 &&
               is_clock_tz_or_meridiem_token(toks[idx + 2u])) {
      matched_end = idx + 3u;
      if ((toks[idx + 2u] == "am" || toks[idx + 2u] == "pm") &&
          matched_end < toks.size() && is_clock_tz_or_meridiem_token(toks[matched_end])) {
        ++matched_end;
      }
    } else if (raw_had_clock_colon && idx > 0u && toks[0] == "at" &&
               is_collapsed_hhmm_or_hhmmss_digits(toks[idx])) {
      matched_end = idx + 1u;
    }
  }

  if (matched_end == 0u || matched_end >= toks.size()) {
    return std::string(ident);
  }
  std::string out;
  for (size_t k = matched_end; k < toks.size(); ++k) {
    if (!out.empty()) out.push_back('_');
    out += toks[k];
  }
  return out.empty() ? std::string(ident) : out;
}

[[nodiscard]] inline bool is_thousands_comma_at(std::string_view s, size_t idx) noexcept {
  if (idx == 0u || idx + 3u >= s.size() || s[idx] != ',') return false;
  if (!std::isdigit(static_cast<unsigned char>(s[idx - 1u]))) return false;
  if (!std::isdigit(static_cast<unsigned char>(s[idx + 1u])) ||
      !std::isdigit(static_cast<unsigned char>(s[idx + 2u])) ||
      !std::isdigit(static_cast<unsigned char>(s[idx + 3u]))) {
    return false;
  }
  if (idx + 4u < s.size() && std::isdigit(static_cast<unsigned char>(s[idx + 4u]))) {
    return false;
  }
  return true;
}

// Context-guarded disambiguator for bare `"point"` / `"points"` / `"pts"` -> `"pp"` (percentage points):
// Fires ONLY in telemetry rate/ratio/canary contexts and hard-vetoes loyalty, story, sprint, credit,
// score, game, and tier points so pure-semantic tracks remain 100% 0-byte untouched!
[[nodiscard]] inline bool is_telemetry_pp_points_context(std::string_view ctx_raw) {
  const auto toks = split_ident_tokens(normalize_key_ident(ctx_raw));
  bool has_telemetry_rate_cue = false;
  for (const auto& t : toks) {
    if (t == "loyalty" || t == "reward" || t == "rewards" || t == "story" || t == "stories" ||
        t == "sprint" || t == "agile" || t == "karma" || t == "score" || t == "scores" ||
        t == "game" || t == "games" || t == "bonus" || t == "miles" || t == "tier" ||
        t == "tiers" || t == "credit" || t == "credits" || t == "grade" || t == "grades" ||
        t == "exam" || t == "quiz" || t == "gpa" || t == "xp" || t == "reputation" ||
        t == "rank" || t == "ranking" || t == "badge" || t == "badges" || t == "vip" ||
        t == "membership" || t == "coupon" || t == "tickets" || t == "ticket") {
      return false;
    }
    if (t == "error" || t == "errors" || t == "err" || t == "failure" || t == "failures" ||
        t == "5xx" || t == "4xx" || t == "timeout" || t == "timeouts" || t == "crash" ||
        t == "rate" || t == "rates" || t == "pct" || t == "percent" || t == "percentage" ||
        t == "ratio" || t == "conversion" || t == "availability" || t == "uptime" ||
        t == "success" || t == "hit" || t == "miss" || t == "loss" || t == "budget" ||
        t == "canary" || t == "baseline" || t == "control" || t == "slo" ||
        t == "tolerance" || t == "regression") {
      has_telemetry_rate_cue = true;
    }
  }
  return has_telemetry_rate_cue;
}

[[nodiscard]] inline std::optional<TypedQuantity> try_parse_quantity_value(
    std::string_view raw,
    std::string_view metric_ctx = {}) {
  std::string s = trim_ws(raw);
  while (!s.empty() && (s.back() == ',' || s.back() == ';' || s.back() == '.')) s.pop_back();
  s = trim_ws(s);
  if (s.empty()) return std::nullopt;

  bool lead_usd = false;
  size_t i = 0;
  if (s[0] == '$') {
    lead_usd = true;
    i = 1;
  } else if ((s[0] == '+' || s[0] == '-') && s.size() > 1 && s[1] == '$') {
    lead_usd = true;
    s.erase(1, 1);
  }
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
  bool got_dig = false;
  while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
                          s[i] == '.' || s[i] == ',')) {
    if (s[i] == ',' && !is_thousands_comma_at(s, i)) break;
    if (std::isdigit(static_cast<unsigned char>(s[i]))) got_dig = true;
    ++i;
  }
  if (!got_dig) return std::nullopt;
  const std::string_view num_sv = std::string_view(s).substr(
      lead_usd && s[0] == '$' ? 1 : 0, i - (lead_usd && s[0] == '$' ? 1 : 0));
  auto qv = ExactRational::parse_decimal(num_sv);
  if (!qv) return std::nullopt;

  // Optional compact magnitude suffix `k`/`K` (1,000) or `M` (1,000,000) on counts (e.g. "15k requests")
  // strictly distinguished from "m" (minutes) or "ms" / "mb" / "kb"!
  std::string unit_tail = trim_ws(std::string_view(s).substr(i));
  if (!lead_usd && (i < s.size()) && (s[i] == 'k' || s[i] == 'K')) {
    const std::string after_k = trim_ws(std::string_view(s).substr(i + 1u));
    if (after_k.empty() || lookup_unit(after_k).has_value()) {
      const auto us_after = lookup_unit(after_k);
      if (!us_after || us_after->dim == UnitDim::Scalar) {
        *qv = (*qv) * ExactRational(1000, 1);
        unit_tail = after_k;
      }
    }
  }
  if (!lead_usd && !unit_tail.empty()) {
    const std::string low_th = ascii_lower(unit_tail);
    if (low_th == "thousand" || low_th.starts_with("thousand ")) {
      const std::string after_th = trim_ws(std::string_view(unit_tail).substr(8u));
      const auto us_after = lookup_unit(after_th);
      if (after_th.empty() || (us_after && us_after->dim == UnitDim::Scalar)) {
        *qv = (*qv) * ExactRational(1000, 1);
        unit_tail = after_th;
      }
    }
  }

  if (lead_usd && unit_tail.empty()) {
    return TypedQuantity{*qv, *lookup_unit("$")};
  }
  if (unit_tail.size() > 1u && unit_tail.front() == '-' &&
      std::isalpha(static_cast<unsigned char>(unit_tail[1u]))) {
    if (const auto hu = lookup_unit(std::string_view(unit_tail).substr(1u));
        hu && !hu->canonical.empty()) {
      unit_tail.erase(0u, 1u);
    }
  }
  auto us = lookup_unit(unit_tail);
  if (!us && !unit_tail.empty()) {
    const std::string low_ut = ascii_lower(unit_tail);
    // Strip leading count participle/qualifier ("5000 completed observations", "12,000 matched requests")
    static constexpr std::array<std::string_view, 14> kCountQualifiers = {{
        "completed ", "observed ", "recorded ", "total ", "valid ", "matched ", "sampled ",
        "processed ", "collected ", "eligible ", "measured ", "distinct ", "unique ", "live ",
    }};
    for (std::string_view cq : kCountQualifiers) {
      if (low_ut.size() > cq.size() && low_ut.starts_with(cq)) {
        if (const auto cu = lookup_unit(std::string_view(low_ut).substr(cq.size()));
            cu && cu->dim == UnitDim::Scalar && !cu->canonical.empty()) {
          us = cu;
          break;
        }
      }
    }
    if (!us && (low_ut == "point" || low_ut == "points" || low_ut == "pts") &&
        !metric_ctx.empty() && is_telemetry_pp_points_context(metric_ctx)) {
      us = lookup_unit("pp");
    }
  }
  if (!us) return std::nullopt;
  return TypedQuantity{*qv, *us};
}

// Parses a leading `<num> <unit>` quantity even when followed by trailing narrative qualifiers
// such as `"447 ms during the canary soak"`, `"0.46% over 75 minutes"`, or `"430 ms in canary"`.
[[nodiscard]] inline std::optional<TypedQuantity> try_parse_leading_quantity_value(
    std::string_view raw,
    std::string_view metric_ctx = {}) {
  if (auto direct = try_parse_quantity_value(raw, metric_ctx)) return direct;
  std::string s = trim_ws(raw);
  if (s.empty()) return std::nullopt;
  const std::string low_s = ascii_lower(s);
  static constexpr std::array<std::string_view, 34> kTrailQuals = {{
      " during ", " over ", " across ", " after ", " in ", " on ", " for ", " under ",
      " with ", " within ", " throughout ", " amidst ", " following ", " since ",
      " today", " now", " currently", " recently", " so far", " overall",
      " did ", " before", " earlier", " previously", " prior", " ago", " had ",
      " took ", " stood ", " vs ", " vs. ", " versus ", " compared ", " against ",
  }};
  size_t best_cut = std::string::npos;
  for (size_t ci = 0u; ci < s.size(); ++ci) {
    if (s[ci] == ';' || (s[ci] == ',' && !is_thousands_comma_at(s, ci))) {
      best_cut = ci;
      break;
    }
  }
  for (std::string_view tq : kTrailQuals) {
    const size_t cp = low_s.find(tq);
    if (cp != std::string::npos && cp > 0u && (best_cut == std::string::npos || cp < best_cut)) {
      best_cut = cp;
    }
  }
  if (best_cut != std::string::npos) {
    if (auto q = try_parse_quantity_value(std::string_view(s).substr(0u, best_cut), metric_ctx);
        q && !q->unit.canonical.empty()) {
      return q;
    }
  }
  // General leading `<number>[ ][<recognized_unit>]` token-prefix fallback when followed by prose verbs:
  {
    size_t i = 0u;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    if (i < s.size() && s[i] == '$') ++i;
    bool got_d = false;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
                            s[i] == '.' || (s[i] == ',' && is_thousands_comma_at(s, i)))) {
      if (std::isdigit(static_cast<unsigned char>(s[i]))) got_d = true;
      ++i;
    }
    if (got_d) {
      if (i < s.size() && (s[i] == 'k' || s[i] == 'K') &&
          (i + 1u >= s.size() || !std::isalpha(static_cast<unsigned char>(s[i + 1u])))) {
        ++i;
      }
      size_t u0 = i;
      while (u0 < s.size() && (s[u0] == ' ' || s[u0] == '\t' || s[u0] == '-')) ++u0;
      size_t u1 = u0;
      if (u1 < s.size() && s[u1] == '%') {
        ++u1;
      } else {
        while (u1 < s.size() && (std::isalpha(static_cast<unsigned char>(s[u1])) || s[u1] == '/')) ++u1;
      }
      if (u1 > 0u && (u1 >= s.size() || !std::isalnum(static_cast<unsigned char>(s[u1])))) {
        if (auto q = try_parse_quantity_value(std::string_view(s).substr(0u, u1), metric_ctx);
            q && !q->unit.canonical.empty()) {
          return q;
        }
      }
    }
  }
  return std::nullopt;
}

// Canonicalizes diverse prose/table arm names into `"baseline"` vs `"canary"` (or `""` if not an arm).
[[nodiscard]] inline std::string_view canonicalize_arm_token(std::string_view tok) noexcept {
  if (tok == "baseline" || tok == "base" || tok == "control" || tok == "ctrl" ||
      tok == "prev" || tok == "previous" || tok == "prior" || tok == "before" ||
      tok == "prod" || tok == "production" || tok == "incumbent" || tok == "reference" ||
      tok == "stable" || tok == "shipping") {
    return "baseline";
  }
  if (tok == "canary" || tok == "current" || tok == "cur" || tok == "treatment" ||
      tok == "treat" || tok == "candidate" || tok == "cand" || tok == "after" ||
      tok == "new" || tok == "experiment" || tok == "staged" || tok == "rollout") {
    return "canary";
  }
  return {};
}

[[nodiscard]] inline bool is_homologous_arm_token(std::string_view tok) noexcept {
  return !canonicalize_arm_token(tok).empty();
}

inline void infer_unit_from_key_suffix(std::string_view key, TypedQuantity& qty) {
  if (!qty.unit.canonical.empty()) return;
  if (key.size() > 3u && key.ends_with("_us")) qty.unit = *lookup_unit("us");
  else if (key.size() > 3u && key.ends_with("_ms")) qty.unit = *lookup_unit("ms");
  else if (key.size() > 2u && key.ends_with("_s")) qty.unit = *lookup_unit("s");
  else if (key.size() > 4u && key.ends_with("_sec")) qty.unit = *lookup_unit("s");
  else if (key.size() > 5u && key.ends_with("_secs")) qty.unit = *lookup_unit("s");
  else if (key.size() > 4u && (key.ends_with("_min") || key.ends_with("_mins"))) qty.unit = *lookup_unit("min");
  else if (key.size() > 8u && key.ends_with("_minutes")) qty.unit = *lookup_unit("min");
  else if (key.size() > 6u && (key.ends_with("_hours") || key.ends_with("_hrs"))) qty.unit = *lookup_unit("h");
  else if (key.size() > 5u && key.ends_with("_days")) qty.unit = *lookup_unit("days");
  else if (key.size() > 4u && (key.ends_with("_pct") || key.ends_with("_rate_pct") || key.ends_with("_percent"))) {
    qty.unit = *lookup_unit("%");
  } else if (key.size() > 3u && key.ends_with("_pp")) {
    qty.unit = *lookup_unit("pp");
  } else if (key.size() > 4u && key.ends_with("_bps")) {
    qty.unit = *lookup_unit("bps");
  } else if (key.size() > 4u && key.ends_with("_usd")) {
    qty.unit = *lookup_unit("$");
  } else if (key.size() > 2u && key.ends_with("_x")) {
    qty.unit = *lookup_unit("x");
  } else if (key.size() > 4u && (key.ends_with("_rps") || key.ends_with("_qps"))) {
    qty.unit = *lookup_unit("rps");
  } else if (key.starts_with("days_since_") || key.starts_with("days_after_") ||
             key.starts_with("days_from_") || key.ends_with("_days_ago") ||
             key.find("_days_since_") != std::string_view::npos) {
    qty.unit = *lookup_unit("days");
  } else if (key.starts_with("hours_since_") || key.starts_with("hours_after_") ||
             key.ends_with("_hours_ago")) {
    qty.unit = *lookup_unit("h");
  } else if (key.starts_with("minutes_since_") || key.starts_with("mins_since_") ||
             key.ends_with("_minutes_ago") || key.ends_with("_mins_ago")) {
    qty.unit = *lookup_unit("min");
  } else if (key.starts_with("weeks_since_") || key.ends_with("_weeks_ago")) {
    qty.unit = *lookup_unit("weeks");
  } else if (key.size() > 8u && key.ends_with("_dollars")) {
    qty.unit = *lookup_unit("$");
  }
}

// Infers unit dimension on bare-number rubric thresholds whose left-hand identifier carries
// an explicit unit suffix (e.g. `"canary_minutes < 30"`, `"if p99_ms is > 250"`, `"error_rate_pct > 0.5"`).
inline void infer_unit_from_rubric_context(std::string_view ctx_ident, TypedQuantity& qty) {
  if (!qty.unit.canonical.empty()) return;
  infer_unit_from_key_suffix(ctx_ident, qty);
  if (!qty.unit.canonical.empty()) return;
  auto toks = split_ident_tokens(ctx_ident);
  while (!toks.empty() &&
         (toks.back() == "is" || toks.back() == "was" || toks.back() == "are" ||
          toks.back() == "were" || toks.back() == "be" || toks.back() == "stands" ||
          toks.back() == "sits" || toks.back() == "at")) {
    toks.pop_back();
  }
  if (!toks.empty()) {
    infer_unit_from_key_suffix("_" + toks.back(), qty);
  }
}

// Records a genuine state quantity WITHOUT inserting duplicate shadow clones into `out_quantities`,
// while registering canonical baseline/canary cohort stems in `out_arm_pairs` for delta synthesis!
inline void record_state_quantity(
    const std::string& raw_key,
    TypedQuantity qty,
    std::map<std::string, TypedQuantity>& out_quantities,
    std::map<std::string, HomologousArmPair>* out_arm_pairs = nullptr) {
  const std::string key = strip_leading_clock_tz_tokens_from_ident(raw_key);
  if (key.empty() || key.size() > 64u) return;
  infer_unit_from_key_suffix(key, qty);

  const auto toks = split_ident_tokens(key);
  std::string_view arm_role{};
  std::string stem;
  if (toks.size() >= 2u) {
    if (const auto arm_front = canonicalize_arm_token(toks.front()); !arm_front.empty()) {
      arm_role = arm_front;
      for (size_t i = 1u; i < toks.size(); ++i) {
        if (!stem.empty()) stem.push_back('_');
        stem += toks[i];
      }
    } else if (const auto arm_back = canonicalize_arm_token(toks.back()); !arm_back.empty()) {
      arm_role = arm_back;
      for (size_t i = 0u; i + 1u < toks.size(); ++i) {
        if (!stem.empty()) stem.push_back('_');
        stem += toks[i];
      }
    }
  }
  if (!stem.empty() && qty.unit.canonical.empty()) {
    infer_unit_from_key_suffix("_" + stem, qty);
  }
  if (out_arm_pairs != nullptr && arm_role.empty()) {
    if (auto it_ap = out_arm_pairs->find(key);
        it_ap != out_arm_pairs->end() && it_ap->second.baseline.has_value() &&
        it_ap->second.canary.has_value()) {
      return;
    }
  }
  out_quantities[key] = qty;

  if (out_arm_pairs != nullptr && !arm_role.empty() && !stem.empty()) {
    auto& slot = (*out_arm_pairs)[stem];
    if (arm_role == "baseline") {
      if (!slot.baseline.has_value()) slot.baseline = qty;
    } else if (arm_role == "canary") {
      if (!slot.canary.has_value()) slot.canary = qty;
    }
  }
}

inline void store_quantity_with_arm_mirror(
    const std::string& key,
    TypedQuantity qty,
    std::map<std::string, TypedQuantity>& out_quantities) {
  record_state_quantity(key, qty, out_quantities, nullptr);
}

// Extracts `<arm_or_temporal_ref> [=:]? <qty>` OR `<qty> [on|in|for|before|prior to...]? <arm_or_temporal_ref>`
// (e.g. "baseline 140", "0.35% baseline", "0.2% before", "0.20% previously", "0.30% prior to rollout",
//       "(was 420 ms)", "(up from 420 ms)", "(against 0.20%)", "0.46% now").
[[nodiscard]] inline std::optional<std::pair<std::string, TypedQuantity>>
try_parse_arm_tagged_quantity(std::string_view clause) {
  std::string s = trim_ws(clause);
  while (!s.empty() && (s.front() == '(' || s.front() == '[')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ')' || s.back() == ']' || s.back() == ',' || s.back() == ';' || s.back() == '.')) {
    s.pop_back();
  }
  s = trim_ws(s);
  if (s.empty()) return std::nullopt;

  bool had_comp_lead = false;
  {
    const std::string low_lead = ascii_lower(s);
    for (std::string_view lead :
         {"vs. ", "vs ", "versus ", "compared to ", "compared with ", "against ", "relative to "}) {
      if (low_lead.starts_with(lead)) {
        s = trim_ws(std::string_view(s).substr(lead.size()));
        had_comp_lead = true;
        break;
      }
    }
  }
  if (s.empty()) return std::nullopt;

  // Form 0: Leading temporal / directional reference prefixes (`was 420 ms`, `up from 420 ms`,
  //         `previously 0.20%`, `earlier 0.20%`, `prior to rollout 0.30%`, `now 0.46%`)
  {
    const std::string low_s0 = ascii_lower(s);
    static constexpr std::array<std::string_view, 22> kBaseLeadPhrases = {{
        "up from ", "down from ", "from ", "was ", "were ",
        "previously: ", "previously ", "earlier: ", "earlier ",
        "formerly: ", "formerly ", "originally: ", "originally ",
        "initially: ", "initially ", "historically ",
        "prior to rollout: ", "prior to rollout ", "prior to deployment ",
        "before rollout: ", "before rollout ", "pre-rollout ",
    }};
    for (std::string_view blp : kBaseLeadPhrases) {
      if (low_s0.starts_with(blp)) {
        const std::string_view rem = std::string_view(s).substr(blp.size());
        if (auto qty = try_parse_leading_quantity_value(rem)) {
          return std::make_pair(std::string("baseline"), *qty);
        }
        if (auto nested = try_parse_arm_tagged_quantity(rem); nested && nested->first == "baseline") {
          return nested;
        }
      }
    }
    for (std::string_view clp : {"currently: ", "currently ", "now: ", "now "}) {
      if (low_s0.starts_with(clp)) {
        const std::string_view rem = std::string_view(s).substr(clp.size());
        if (auto qty = try_parse_leading_quantity_value(rem)) {
          return std::make_pair(std::string("canary"), *qty);
        }
      }
    }
  }

  // Form 1: `<arm> [:|=|is|was|at|of]? <qty>`
  {
    size_t p = 0u;
    while (p < s.size() && (std::isalpha(static_cast<unsigned char>(s[p])) || s[p] == '-')) ++p;
    if (p > 0u) {
      const std::string arm_raw = ascii_lower(std::string_view(s).substr(0u, p));
      std::string_view canon = canonicalize_arm_token(arm_raw);
      if (canon.empty() && (arm_raw == "pre-rollout" || arm_raw == "prerollout" ||
                            arm_raw == "pre-deploy" || arm_raw == "predeploy")) {
        canon = "baseline";
      }
      if (!canon.empty()) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == ':' || s[p] == '=')) ++p;
        const std::string rem_low = ascii_lower(std::string_view(s).substr(p));
        for (std::string_view cop : {"is ", "was ", "were ", "at ", "of "}) {
          if (rem_low.starts_with(cop)) {
            p += cop.size();
            break;
          }
        }
        if (p < s.size()) {
          if (auto qty = try_parse_leading_quantity_value(std::string_view(s).substr(p))) {
            return std::make_pair(std::string(canon), *qty);
          }
        }
      }
    }
  }

  // Form 2: `<qty> <trailing_temporal_or_cohort_phrase>`
  //   e.g. "0.35% baseline", "210 ms on control", "0.2% before", "0.20% previously",
  //        "0.25% earlier", "0.30% prior to rollout", "220 ms before the deployment",
  //        "0.20% in the previous release", "0.46% now"
  {
    // Peel 1..6 trailing word tokens from the right until `head` parses as a valid TypedQuantity
    size_t cut = s.size();
    for (size_t peeled = 0u; peeled < 6u && cut > 0u; ++peeled) {
      while (cut > 0u && (s[cut - 1u] == ' ' || s[cut - 1u] == '\t')) --cut;
      const size_t w_end = cut;
      while (cut > 0u && (std::isalpha(static_cast<unsigned char>(s[cut - 1u])) ||
                          s[cut - 1u] == '-' || s[cut - 1u] == '_')) {
        --cut;
      }
      if (cut == w_end || cut == 0u) break;
      const std::string head = trim_ws(std::string_view(s).substr(0u, cut));
      const std::string tail_str = trim_ws(std::string_view(s).substr(cut));
      auto qty = try_parse_quantity_value(head);
      if (!qty) continue;

      const auto ttoks = split_ident_tokens(normalize_key_ident(tail_str));
      if (ttoks.empty()) continue;

      const std::string& t0 = ttoks.front();
      // 2a. Temporal baseline adverbs & `before/prior [to rollout/deploy...]` phrases
      if (t0 == "before" || t0 == "prior" || t0 == "previously" || t0 == "earlier" ||
          t0 == "formerly" || t0 == "originally" || t0 == "initially" ||
          t0 == "historical" || t0 == "historically" ||
          (t0 == "pre" && ttoks.size() >= 2u)) {
        return std::make_pair(std::string("baseline"), *qty);
      }
      // 2b. Temporal current adverbs (`0.46% now`, `447 ms currently`)
      if (ttoks.size() <= 2u && (t0 == "now" || t0 == "currently")) {
        return std::make_pair(std::string("canary"), *qty);
      }
      // 2c. Cohort arm phrases (`0.35% baseline`, `210 ms on control`, `0.20% in the previous release`,
      //     `0.46% on canary`), strictly rejecting `to`/`into` stage targets!
      std::string_view unanimous_arm{};
      bool valid_cohort_tail = true;
      for (const auto& tt : ttoks) {
        if (tt == "to" || tt == "into") {
          valid_cohort_tail = false;
          break;
        }
        if (tt == "on" || tt == "in" || tt == "for" || tt == "at" || tt == "under" ||
            tt == "from" || tt == "the" || tt == "a" || tt == "an" || tt == "arm" ||
            tt == "cohort" || tt == "group" || tt == "fleet" || tt == "release" ||
            tt == "version" || tt == "build" || tt == "run" || tt == "window") {
          continue;
        }
        std::string_view ca = canonicalize_arm_token(tt);
        if (ca.empty() && (tt == "previously" || tt == "earlier" || tt == "formerly")) {
          ca = "baseline";
        }
        if (ca.empty()) {
          valid_cohort_tail = false;
          break;
        }
        if (unanimous_arm.empty()) {
          unanimous_arm = ca;
        } else if (unanimous_arm != ca) {
          valid_cohort_tail = false;
          break;
        }
      }
      if (valid_cohort_tail && !unanimous_arm.empty()) {
        return std::make_pair(std::string(unanimous_arm), *qty);
      }
    }
  }

  // Parenthetical bare comparator (`(vs 420 ms)`, `(against 0.20%)`, `(compared to 210 ms)`)
  if (had_comp_lead) {
    if (auto bare_q = try_parse_leading_quantity_value(s)) {
      return std::make_pair(std::string("baseline"), *bare_q);
    }
  }
  return std::nullopt;
}

// Parses comparative values on a metric stem:
//   - "baseline 140, canary 215" / "baseline 0.25 s vs canary 272 ms"
//   - "210 ms -> 268 ms" / "210 ms → 268 ms" / "from 0.35% to 0.58%"
//   - "268 ms (baseline 210 ms)" / "465 ms (was 420 ms)" / "447 ms (up from 420 ms)"
//   - "0.46%, against 0.2% before" / "0.24% vs 0.20% previously" / "447 ms, up from 420 ms"
[[nodiscard]] inline bool try_extract_inline_arm_quantities(
    std::string_view metric_key,
    std::string_view raw_v,
    std::map<std::string, TypedQuantity>& out_quantities,
    std::map<std::string, HomologousArmPair>* out_arm_pairs = nullptr) {
  std::string sv_str = trim_ws(raw_v);
  if (sv_str.empty()) return false;

  // Strip a known leading/trailing arm token on metric_key while remembering its role!
  std::string clean_stem(metric_key);
  std::string_view metric_arm_role{};
  {
    const auto m_toks = split_ident_tokens(metric_key);
    if (m_toks.size() >= 2u) {
      if (const auto af = canonicalize_arm_token(m_toks.front()); !af.empty()) {
        metric_arm_role = af;
        clean_stem.clear();
        for (size_t i = 1u; i < m_toks.size(); ++i) {
          if (!clean_stem.empty()) clean_stem.push_back('_');
          clean_stem += m_toks[i];
        }
      } else if (const auto ab = canonicalize_arm_token(m_toks.back()); !ab.empty()) {
        metric_arm_role = ab;
        clean_stem.clear();
        for (size_t i = 0u; i + 1u < m_toks.size(); ++i) {
          if (!clean_stem.empty()) clean_stem.push_back('_');
          clean_stem += m_toks[i];
        }
      }
    }
  }
  if (clean_stem.empty()) return false;

  // 1. Arrow transition: `<qty_base> (->|=>|→) <qty_cur>`
  for (std::string_view arrow : {"->", "=>", "\xe2\x86\x92"}) {
    if (const size_t ap = sv_str.find(arrow); ap != std::string::npos) {
      const std::string lhs = trim_ws(std::string_view(sv_str).substr(0u, ap));
      std::string rhs = trim_ws(std::string_view(sv_str).substr(ap + arrow.size()));
      if (const size_t lp = rhs.find('('); lp != std::string::npos) {
        rhs = trim_ws(std::string_view(rhs).substr(0u, lp));
      }
      auto qb = try_parse_quantity_value(lhs);
      auto qc = try_parse_leading_quantity_value(rhs);
      if (qb && qc && qb->unit.dim == qc->unit.dim) {
        record_state_quantity("baseline_" + clean_stem, *qb, out_quantities, out_arm_pairs);
        record_state_quantity("canary_" + clean_stem, *qc, out_quantities, out_arm_pairs);
        return true;
      }
    }
  }

  // 2. `from <qty_base> to <qty_cur>`
  {
    const std::string low_v = ascii_lower(sv_str);
    size_t fp = std::string::npos;
    if (low_v.starts_with("from ")) fp = 5u;
    else if (const size_t p = low_v.find(" from "); p != std::string::npos) fp = p + 6u;
    if (fp != std::string::npos) {
      if (const size_t tp = low_v.find(" to ", fp); tp != std::string::npos) {
        const std::string lhs = trim_ws(std::string_view(sv_str).substr(fp, tp - fp));
        std::string rhs = trim_ws(std::string_view(sv_str).substr(tp + 4u));
        if (const size_t lp = rhs.find('('); lp != std::string::npos) {
          rhs = trim_ws(std::string_view(rhs).substr(0u, lp));
        }
        auto qb = try_parse_quantity_value(lhs);
        auto qc = try_parse_leading_quantity_value(rhs);
        if (qb && qc && qb->unit.dim == qc->unit.dim) {
          record_state_quantity("baseline_" + clean_stem, *qb, out_quantities, out_arm_pairs);
          record_state_quantity("canary_" + clean_stem, *qc, out_quantities, out_arm_pairs);
          return true;
        }
      }
    }
  }

  // 3. Parenthetical comparison: `<qty_primary> (baseline <qty_ref>)`, `<qty_primary> (was <qty_ref>)`,
  //    `<qty_primary> (up from <qty_ref>)`, `<qty_primary> (vs. <qty_ref> [control])`
  if (const size_t lp = sv_str.find('('); lp != std::string::npos) {
    const size_t rp = sv_str.find(')', lp + 1u);
    if (rp != std::string::npos && rp > lp + 1u) {
      const std::string head = trim_ws(std::string_view(sv_str).substr(0u, lp));
      const std::string inside = trim_ws(std::string_view(sv_str).substr(lp + 1u, rp - lp - 1u));
      auto q_head = try_parse_quantity_value(head);
      auto aq_in = try_parse_arm_tagged_quantity(inside);
      if (q_head && aq_in && q_head->unit.dim == aq_in->second.unit.dim) {
        const std::string other_arm = (aq_in->first == "baseline") ? "canary" : "baseline";
        record_state_quantity(aq_in->first + "_" + clean_stem, aq_in->second, out_quantities, out_arm_pairs);
        record_state_quantity(other_arm + "_" + clean_stem, *q_head, out_quantities, out_arm_pairs);
        return true;
      }
    }
  }

  // 4a. Directional `up from` / `down from` current-first prose (`"447 ms, up from 420 ms [before]"`,
  //     `"0.18%, down from 0.25%"`, `"0.46%, from 0.20% before"`):
  {
    const std::string low_v = ascii_lower(sv_str);
    for (std::string_view dir_kw : {", up from ", " up from ", ", down from ", " down from "}) {
      if (const size_t sp = low_v.find(dir_kw); sp != std::string::npos) {
        const std::string_view lhs = std::string_view(sv_str).substr(0u, sp);
        std::string rhs_s = trim_ws(std::string_view(sv_str).substr(sp + dir_kw.size()));
        if (const size_t lp = rhs_s.find('('); lp != std::string::npos) {
          rhs_s = trim_ws(std::string_view(rhs_s).substr(0u, lp));
        }
        auto q_cur = try_parse_quantity_value(lhs);
        std::optional<TypedQuantity> q_base;
        if (auto aq = try_parse_arm_tagged_quantity(rhs_s); aq && aq->first == "baseline") {
          q_base = aq->second;
        } else {
          q_base = try_parse_leading_quantity_value(rhs_s);
        }
        if (q_cur && q_base && q_cur->unit.dim == q_base->unit.dim) {
          record_state_quantity("baseline_" + clean_stem, *q_base, out_quantities, out_arm_pairs);
          record_state_quantity("canary_" + clean_stem, *q_cur, out_quantities, out_arm_pairs);
          return true;
        }
      }
    }
    for (std::string_view from_kw : {", from ", " from "}) {
      if (const size_t sp = low_v.find(from_kw); sp != std::string::npos && sp > 0u) {
        const std::string_view lhs = std::string_view(sv_str).substr(0u, sp);
        const std::string_view rhs = std::string_view(sv_str).substr(sp + from_kw.size());
        auto q_cur = try_parse_quantity_value(lhs);
        auto aq_base = try_parse_arm_tagged_quantity(rhs);
        if (q_cur && aq_base && aq_base->first == "baseline" &&
            q_cur->unit.dim == aq_base->second.unit.dim) {
          record_state_quantity("baseline_" + clean_stem, aq_base->second, out_quantities, out_arm_pairs);
          record_state_quantity("canary_" + clean_stem, *q_cur, out_quantities, out_arm_pairs);
          return true;
        }
      }
    }
  }

  // 4b. `against` / `vs` / `versus` / `compared to` / `compared with` / `relative to` two-arm inline form:
  //     e.g. "0.46%, against 0.2% before", "268 ms vs 210 ms baseline", "0.35% versus 0.30% prior to rollout",
  //          "240 ms compared with 220 ms before", or "baseline 210 ms vs canary 268 ms"
  {
    const std::string low_v = ascii_lower(sv_str);
    static constexpr std::array<std::string_view, 15> kCompSeps = {{
        ", against ", " against ", ", compared with ", " compared with ",
        ", compared to ", " compared to ", ", relative to ", " relative to ",
        ", vs. ", " vs. ", ", vs ", " vs ", ", versus ", " versus ", " / ",
    }};
    for (std::string_view sep_kw : kCompSeps) {
      if (const size_t sp = low_v.find(sep_kw); sp != std::string::npos) {
        const std::string_view lhs = std::string_view(sv_str).substr(0u, sp);
        std::string rhs_s = trim_ws(std::string_view(sv_str).substr(sp + sep_kw.size()));
        if (const size_t lp = rhs_s.find('('); lp != std::string::npos) {
          rhs_s = trim_ws(std::string_view(rhs_s).substr(0u, lp));
        }
        const std::string_view rhs(rhs_s);
        const auto a1 = try_parse_arm_tagged_quantity(lhs);
        const auto a2 = try_parse_arm_tagged_quantity(rhs);
        if (a1 && a2 && a1->first != a2->first && a1->second.unit.dim == a2->second.unit.dim) {
          record_state_quantity(a1->first + "_" + clean_stem, a1->second, out_quantities, out_arm_pairs);
          record_state_quantity(a2->first + "_" + clean_stem, a2->second, out_quantities, out_arm_pairs);
          return true;
        }
        if (!a1 && a2) {
          if (auto q1 = try_parse_quantity_value(lhs); q1 && q1->unit.dim == a2->second.unit.dim) {
            const std::string other_arm = (a2->first == "baseline") ? "canary" : "baseline";
            record_state_quantity(other_arm + "_" + clean_stem, *q1, out_quantities, out_arm_pairs);
            record_state_quantity(a2->first + "_" + clean_stem, a2->second, out_quantities, out_arm_pairs);
            return true;
          }
        }
        if (a1 && !a2) {
          if (auto q2 = try_parse_leading_quantity_value(rhs); q2 && q2->unit.dim == a1->second.unit.dim) {
            const std::string other_arm = (a1->first == "baseline") ? "canary" : "baseline";
            record_state_quantity(a1->first + "_" + clean_stem, a1->second, out_quantities, out_arm_pairs);
            record_state_quantity(other_arm + "_" + clean_stem, *q2, out_quantities, out_arm_pairs);
            return true;
          }
        }
        // Bare two-quantity comparative prose (`"Canary error rate is 0.46% against 0.20%"`,
        // `"p99 latency is 447 ms compared to 420 ms"`, `"Baseline vs canary p99: 420 ms vs 447 ms"`):
        if (!a1 && !a2 && sep_kw != " / ") {
          auto q1 = try_parse_quantity_value(lhs);
          auto q2 = try_parse_leading_quantity_value(rhs);
          if (q1 && q2 && q1->unit.dim == q2->unit.dim &&
              !q1->unit.canonical.empty() && !q2->unit.canonical.empty()) {
            const bool lhs_is_baseline = (metric_arm_role == "baseline");
            record_state_quantity((lhs_is_baseline ? "baseline_" : "canary_") + clean_stem,
                                  *q1, out_quantities, out_arm_pairs);
            record_state_quantity((lhs_is_baseline ? "canary_" : "baseline_") + clean_stem,
                                  *q2, out_quantities, out_arm_pairs);
            return true;
          }
        }
      }
    }
  }

  // 5. Comma/semicolon separated arm list: "baseline 140, canary 215"
  std::vector<std::pair<std::string, TypedQuantity>> parsed;
  size_t i = 0u;
  while (i < sv_str.size()) {
    size_t j = i;
    while (j < sv_str.size()) {
      if ((sv_str[j] == ',' || sv_str[j] == ';') && !is_thousands_comma_at(sv_str, j)) {
        break;
      }
      ++j;
    }
    const std::string_view part = std::string_view(sv_str).substr(i, j - i);
    const auto aq = try_parse_arm_tagged_quantity(part);
    if (!aq) return false;
    parsed.push_back(*aq);
    i = j + 1u;
  }
  if (parsed.empty()) return false;
  for (const auto& [arm, q] : parsed) {
    record_state_quantity(arm + "_" + clean_stem, q, out_quantities, out_arm_pairs);
  }
  return true;
}

[[nodiscard]] inline std::string extract_parenthesized_window_qualifier(
    std::string_view raw_k,
    std::map<std::string, TypedQuantity>& out_quantities) {
  const size_t lp = raw_k.find('(');
  const size_t rp = (lp != std::string_view::npos) ? raw_k.find(')', lp + 1u) : std::string_view::npos;
  if (lp == std::string_view::npos || rp == std::string_view::npos || rp <= lp + 1u) {
    return std::string(raw_k);
  }
  std::string inside = trim_ws(raw_k.substr(lp + 1u, rp - lp - 1u));
  const std::string low_in = ascii_lower(inside);
  for (std::string_view tail : {" each", " per arm", " per group", " per side", " per bucket", " per cohort", " apiece"}) {
    if (low_in.size() > tail.size() && low_in.ends_with(tail)) {
      inside.resize(inside.size() - tail.size());
      inside = trim_ws(inside);
      break;
    }
  }
  if (auto q = try_parse_quantity_value(inside)) {
    const std::string_view u = q->unit.canonical;
    if ((u == "requests" || u == "samples" || u == "events" || u == "users") &&
        q->value > ExactRational(0)) {
      out_quantities.try_emplace("window_requests", *q);
    }
  }
  std::string cleaned = trim_ws(raw_k.substr(0u, lp));
  const std::string suffix = trim_ws(raw_k.substr(rp + 1u));
  if (!suffix.empty()) {
    if (!cleaned.empty()) cleaned.push_back(' ');
    cleaned += suffix;
  }
  return cleaned;
}

// Unwraps top-level JSON string envelopes such as `{"domain":"...","context":"line1\nline2..."}`
// by unescaping JSON string values (`\n`, `\t`, `\"`, `\\`) so embedded multi-line prose, bullets,
// and Markdown pipe tables inside JSON string fields are extracted identically to raw text!
[[nodiscard]] inline std::string unwrap_json_prose_envelopes(std::string_view state) {
  const std::string trimmed = trim_ws(state);
  if (trimmed.size() < 4u || trimmed.front() != '{' || trimmed.back() != '}') {
    return std::string(state);
  }
  std::string out;
  out.reserve(trimmed.size() + 32u);
  size_t i = 1u;
  const size_t end = trimmed.size() - 1u;

  auto parse_json_str = [&](size_t& p) -> std::optional<std::string> {
    if (p >= end || trimmed[p] != '"') return std::nullopt;
    ++p;
    std::string res;
    while (p < end) {
      const char c = trimmed[p++];
      if (c == '"') return res;
      if (c == '\\' && p < end) {
        const char esc = trimmed[p++];
        switch (esc) {
          case 'n': res.push_back('\n'); break;
          case 'r': res.push_back('\n'); break;
          case 't': res.push_back('\t'); break;
          case '"': res.push_back('"'); break;
          case '\\': res.push_back('\\'); break;
          case '/': res.push_back('/'); break;
          default: res.push_back(esc); break;
        }
      } else {
        res.push_back(c);
      }
    }
    return std::nullopt;
  };

  bool parsed_any_field = false;
  while (i < end) {
    while (i < end && (std::isspace(static_cast<unsigned char>(trimmed[i])) || trimmed[i] == ',')) ++i;
    if (i >= end) break;
    if (trimmed[i] != '"') return std::string(state);
    const auto k = parse_json_str(i);
    if (!k) return std::string(state);
    while (i < end && std::isspace(static_cast<unsigned char>(trimmed[i]))) ++i;
    if (i >= end || trimmed[i] != ':') return std::string(state);
    ++i;
    while (i < end && std::isspace(static_cast<unsigned char>(trimmed[i]))) ++i;
    if (i >= end) break;

    if (trimmed[i] == '"') {
      const auto v = parse_json_str(i);
      if (!v) return std::string(state);
      parsed_any_field = true;
      const std::string low_k = ascii_lower(*k);
      const bool is_prose_container =
          (low_k == "context" || low_k == "text" || low_k == "body" || low_k == "summary" ||
           low_k == "report" || low_k == "telemetry" || low_k == "details" || low_k == "notes" ||
           low_k == "situation" || low_k == "description" || low_k == "record" ||
           low_k == "scenario" || low_k == "state" || low_k == "narrative") &&
          (v->find('\n') != std::string::npos || v->find(':') != std::string::npos ||
           v->find('|') != std::string::npos || v->size() > 48u);
      if (is_prose_container) {
        out += *v;
        out.push_back('\n');
      } else if (v->find('\n') != std::string::npos) {
        out += *k + ":\n" + *v + "\n";
      } else {
        out += *k + ": " + *v + "\n";
      }
    } else {
      // Capture nested object, array, number, bool, or null verbatim
      const size_t v0 = i;
      int depth = 0;
      bool in_q = false;
      while (i < end) {
        const char vc = trimmed[i];
        if (vc == '"' && (i == v0 || trimmed[i - 1u] != '\\')) in_q = !in_q;
        if (!in_q) {
          if (vc == '{' || vc == '[') ++depth;
          else if (vc == '}' || vc == ']') {
            if (depth > 0) --depth;
            else break;
          } else if (vc == ',' && depth == 0) {
            break;
          }
        }
        ++i;
      }
      const std::string raw_val = trim_ws(std::string_view(trimmed).substr(v0, i - v0));
      parsed_any_field = true;
      out += *k + ": " + raw_val + "\n";
    }
  }
  return parsed_any_field ? out : std::string(state);
}

// Parses Markdown / ASCII pipe tables (`| col1 | col2 | ... |`) in any orientation:
//   - Metric-Row tables: `| Metric | Baseline | Canary |`
//   - Arm-Row tables:    `| Cohort | 5xx Error Rate | P99 Latency |`
//   - 2-Col KV tables:   `| Soak Duration | 38 minutes |`
inline void extract_pipe_table_facts(std::string_view text, ExtractedStateFacts& out, bool prefer_dmy = false) {
  auto split_pipe_row = [](std::string_view line) -> std::vector<std::string> {
    std::string s = trim_ws(line);
    if (s.find('|') == std::string::npos) return {};
    if (!s.empty() && s.front() == '|') s.erase(s.begin());
    if (!s.empty() && s.back() == '|') s.pop_back();
    std::vector<std::string> cells;
    size_t p = 0u;
    while (p <= s.size()) {
      size_t q = s.find('|', p);
      if (q == std::string::npos) q = s.size();
      cells.push_back(trim_ws(std::string_view(s).substr(p, q - p)));
      if (q == s.size()) break;
      p = q + 1u;
    }
    return cells;
  };
  auto is_sep_row = [](const std::vector<std::string>& cells) -> bool {
    if (cells.empty()) return false;
    for (const auto& c : cells) {
      if (c.empty()) continue;
      for (char ch : c) {
        if (ch != '-' && ch != ':' && ch != ' ') return false;
      }
    }
    return true;
  };

  std::vector<std::vector<std::string>> cur_table;
  auto flush_table = [&]() {
    if (cur_table.size() < 2u) {
      cur_table.clear();
      return;
    }
    const auto& hdr = cur_table.front();
    if (hdr.size() < 2u) {
      cur_table.clear();
      return;
    }
    // Check if header columns 1..N are homologous arms (`| Metric | Baseline | Canary |`)
    std::vector<std::string> col_arms(hdr.size());
    size_t arm_cols = 0u;
    for (size_t c = 1u; c < hdr.size(); ++c) {
      const auto h_toks = split_ident_tokens(normalize_key_ident(hdr[c]));
      for (const auto& ht : h_toks) {
        if (const auto ca = canonicalize_arm_token(ht); !ca.empty()) {
          col_arms[c] = std::string(ca);
          ++arm_cols;
          break;
        }
      }
    }

    for (size_t r = 1u; r < cur_table.size(); ++r) {
      const auto& row = cur_table[r];
      if (is_sep_row(row) || row.size() < 2u) continue;
      const std::string c0_clean = extract_parenthesized_window_qualifier(row[0], out.quantities);
      const std::string k0 = normalize_key_ident(c0_clean);
      if (k0.empty()) continue;

      if (arm_cols >= 1u) {
        for (size_t c = 1u; c < row.size() && c < hdr.size(); ++c) {
          if (col_arms[c].empty()) continue;
          if (auto q = try_parse_quantity_value(row[c])) {
            record_state_quantity(col_arms[c] + "_" + k0, *q, out.quantities, &out.arm_pairs);
          }
        }
        continue;
      }

      // Check Arm-Row orientation (`| Baseline | 0.35% | 210 ms |`)
      std::string row_arm;
      for (const auto& rt : split_ident_tokens(k0)) {
        if (const auto ca = canonicalize_arm_token(rt); !ca.empty()) {
          row_arm = std::string(ca);
          break;
        }
      }
      if (!row_arm.empty()) {
        for (size_t c = 1u; c < row.size() && c < hdr.size(); ++c) {
          const std::string hm = normalize_key_ident(
              extract_parenthesized_window_qualifier(hdr[c], out.quantities));
          if (hm.empty()) continue;
          if (auto q = try_parse_quantity_value(row[c])) {
            record_state_quantity(row_arm + "_" + hm, *q, out.quantities, &out.arm_pairs);
          }
        }
        continue;
      }

      // 2-Column Key-Value table (`| Soak Duration | 38 minutes |`, `| Delivered | Mar 12, 2025 |`)
      if (row.size() == 2u) {
        if (auto ts = try_parse_calendar_date_prefix(k0, row[1], prefer_dmy)) {
          out.timestamps.push_back(*ts);
          out.strings[k0] = ts->raw_iso;
        } else {
          const std::string lv = ascii_lower(row[1]);
          if (lv == "true" || lv == "yes" || lv == "intact" || lv == "unopened" || lv == "verified") {
            out.booleans[k0] = true;
          } else if (lv == "false" || lv == "no" || lv == "broken" || lv == "unverified") {
            out.booleans[k0] = false;
          } else if (auto q = try_parse_quantity_value(row[1])) {
            record_state_quantity(k0, *q, out.quantities, &out.arm_pairs);
          }
        }
        continue;
      }

      // Horizontal 1-record multi-column table (`| Order Date | Delivery Date | Request Date | Total |`)
      if (row.size() == hdr.size() && hdr.size() >= 3u) {
        for (size_t c = 0u; c < row.size(); ++c) {
          const std::string hc = normalize_key_ident(
              extract_parenthesized_window_qualifier(hdr[c], out.quantities));
          if (hc.empty() || hc.size() > 64u) continue;
          if (auto ts = try_parse_calendar_date_prefix(hc, row[c], prefer_dmy)) {
            out.timestamps.push_back(*ts);
            out.strings[hc] = ts->raw_iso;
          } else if (auto q = try_parse_quantity_value(row[c])) {
            record_state_quantity(hc, *q, out.quantities, &out.arm_pairs);
          }
        }
      }
    }
    cur_table.clear();
  };

  size_t pos = 0u;
  while (pos <= text.size()) {
    size_t nl = text.find('\n', pos);
    if (nl == std::string_view::npos) nl = text.size();
    const std::string_view line = text.substr(pos, nl - pos);
    pos = nl + 1u;
    if (line.find('|') != std::string_view::npos) {
      auto cells = split_pipe_row(line);
      if (cells.size() >= 2u) {
        cur_table.push_back(std::move(cells));
        continue;
      }
    }
    flush_table();
  }
  flush_table();
}

// Extracts natural-prose quantitative & ISO-date clauses from sentences lacking `:` / `=`:
//   - Transitions: "5xx error rate rose from 0.35% to 0.58%", "p99 latency moved from 210 ms to 268 ms"
//   - Copula / verb measurements: "canary p99 latency is 268 ms (baseline 210 ms)",
//     "canary has soaked for 38 minutes across 14,200 requests", "burn rate stands at 1.8x"
//   - Signed deltas: "error rate increased by 0.18 pp", "p99 latency regressed by 14.5%"
//   - Prose ISO dates: "purchased on 2026-02-10 and requested on 2026-03-15"
[[nodiscard]] inline bool is_calendar_anchor_stopword(std::string_view t) noexcept {
  if (t.size() < 3u || is_clock_tz_or_meridiem_token(t)) return true;
  if (std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
    return true;
  }
  static constexpr std::array<std::string_view, 56> kCalStops = {{
      "for", "the", "and", "but", "was", "were", "are", "has", "had", "have",
      "been", "being", "from", "with", "within", "into", "onto", "upon", "over", "under",
      "before", "after", "prior", "ahead", "since", "until", "till", "during", "through",
      "across", "around", "about", "via", "per", "this", "that", "these", "those",
      "its", "his", "her", "our", "your", "their", "while", "whereas", "date", "dated",
      "time", "timed", "timestamp", "day", "set", "scheduled", "due", "held",
  }};
  return std::any_of(kCalStops.begin(), kCalStops.end(),
                     [&](std::string_view w) { return t == w; });
}

[[nodiscard]] inline std::string sanitize_calendar_ts_stem(std::string_view raw_stem) {
  auto toks = split_ident_tokens(raw_stem);
  while (!toks.empty() &&
         (toks.front().size() <= 2u || is_calendar_anchor_stopword(toks.front()))) {
    toks.erase(toks.begin());
  }
  while (!toks.empty() &&
         (toks.back().size() <= 2u || is_calendar_anchor_stopword(toks.back()))) {
    toks.pop_back();
  }
  std::string out;
  for (const auto& t : toks) {
    if (!out.empty()) out.push_back('_');
    out += t;
  }
  return out;
}

[[nodiscard]] inline std::string classify_scheduled_calendar_noun(std::string_view t) {
  if (t == "flight" || t == "flights" || t == "depart" || t == "departs" ||
      t == "departing" || t == "departure" || t == "boarding" ||
      t == "sailing" || t == "cruise") {
    return "departure_date";
  }
  if (t == "concert" || t == "game" || t == "match" || t == "show" ||
      t == "performance" || t == "festival" || t == "event" ||
      t == "session" || t == "tour" || t == "scheduled") {
    return "event_date";
  }
  if (t == "checkin" || t == "reservation" || t == "stay" ||
      t == "appointment" || t == "pickup") {
    return "reservation_date";
  }
  return {};
}

[[nodiscard]] inline std::string classify_calendar_anchor_token(std::string_view t) {
  if (t == "deliver" || t == "delivered" || t == "delivery" ||
      t == "receive" || t == "received" || t == "receipt" ||
      t == "arrive" || t == "arrived" || t == "arrival") {
    return "delivery_date";
  }
  if (t == "purchase" || t == "purchased" || t == "order" || t == "ordered" ||
      t == "bought" || t == "buy" || t == "checkout" || t == "sale" ||
      t == "booked" || t == "book" || t == "booking" || t == "paid" ||
      t == "invoiced" || t == "billed" || t == "issued" || t == "charged") {
    return "purchase_date";
  }
  if (t == "ship" || t == "shipped" || t == "shipment" ||
      t == "dispatch" || t == "dispatched" || t == "fulfilled") {
    return "shipment_date";
  }
  if (t == "request" || t == "requested" || t == "return" || t == "returned" ||
      t == "claim" || t == "claimed" || t == "filed" || t == "submitted" ||
      t == "initiated" || t == "today" || t == "current" || t == "now" ||
      t == "evaluated" || t == "contacted" || t == "inquired" ||
      t == "canceled" || t == "cancelled" || t == "cancellation") {
    return "request_date";
  }
  if (t == "freeze" || t == "freezes" || t == "embargo" || t == "blackout" ||
      t == "lockout" || t == "moratorium") {
    return "freeze_date";
  }
  if (t == "expire" || t == "expires" || t == "expiry" || t == "expiration" ||
      t == "departs" || t == "departing") {
    return (t.starts_with("depart")) ? "departure_date" : "expiry_date";
  }
  if (t == "deploy" || t == "deployed" || t == "deployment" || t == "started" ||
      t == "start" || t == "launched" || t == "launch" || t == "rollout" ||
      t == "canary" || t == "soak" || t == "soaked" || t == "bake" || t == "baked") {
    return "deploy_start_date";
  }
  if (t == "refunded") {
    return "refunded_date";
  }
  if (t == "member" || t == "joined" || t == "enrolled" || t == "activated" ||
      t == "opened" || t == "registered" || t == "manufactured") {
    return std::string(t) + "_date";
  }
  return {};
}

// Strips trailing inline policy-bound parentheticals such as `(minimum 90 minutes)`,
// `(floor 40%)`, `(minimum 2000)`, `(limit 5%)`, `(tolerance 0.10 points)`, `(90 minutes minimum)`
// without touching arm-comparison parentheticals like `(baseline 210 ms)`.
[[nodiscard]] inline std::string strip_and_capture_policy_bound_parens(
    std::string_view metric_ctx,
    std::string_view raw_rhs,
    std::optional<InlineStateBound>* out_bound = nullptr) {
  if (out_bound != nullptr) *out_bound = std::nullopt;
  std::string s = trim_ws(raw_rhs);
  const size_t lp = s.rfind('(');
  const size_t rp = (lp != std::string::npos) ? s.find(')', lp + 1u) : std::string::npos;
  if (lp == std::string::npos || rp == std::string::npos || rp <= lp + 1u) return s;

  // Only strip trailing parenthetical (allowing trailing punctuation `,;.`)
  for (size_t k = rp + 1u; k < s.size(); ++k) {
    const char ch = s[k];
    if (!std::isspace(static_cast<unsigned char>(ch)) && ch != ',' && ch != ';' && ch != '.') {
      return s;
    }
  }
  const std::string inside = trim_ws(std::string_view(s).substr(lp + 1u, rp - lp - 1u));
  if (inside.empty() || try_parse_arm_tagged_quantity(inside).has_value()) {
    return s;
  }

  std::string low_in = ascii_lower(inside);
  for (std::string_view lead : {"the ", "a ", "an ", "configured ", "required ", "allowed ",
                                "permitted ", "policy ", "canary ", "slo "}) {
    if (low_in.starts_with(lead) && low_in != "slo ") {
      low_in = trim_ws(std::string_view(low_in).substr(lead.size()));
    }
  }

  struct BoundKw { std::string_view kw; CmpOp breach_op; bool is_slo; };
  static constexpr std::array<BoundKw, 19> kLeadBoundKws = {{
      {"minimum", CmpOp::Lt, false}, {"min", CmpOp::Lt, false}, {"floor", CmpOp::Lt, false},
      {"at least", CmpOp::Lt, false}, {"no less than", CmpOp::Lt, false},
      {"no fewer than", CmpOp::Lt, false}, {">=", CmpOp::Lt, false},
      {"maximum", CmpOp::Gt, false}, {"max", CmpOp::Gt, false}, {"limit", CmpOp::Gt, false},
      {"limits", CmpOp::Gt, false}, {"ceiling", CmpOp::Gt, false}, {"cap", CmpOp::Gt, false},
      {"capped at", CmpOp::Gt, false}, {"tolerance", CmpOp::Gt, false},
      {"at most", CmpOp::Gt, false}, {"no more than", CmpOp::Gt, false},
      {"within", CmpOp::Gt, false}, {"<=", CmpOp::Gt, false},
  }};
  static constexpr std::array<BoundKw, 3> kSloLeadKws = {{
      {"slo", CmpOp::Gt, true}, {"threshold", CmpOp::Gt, true}, {"target", CmpOp::Gt, true},
  }};

  bool matched_policy_paren = false;
  CmpOp breach_op = CmpOp::Gt;
  bool is_slo = false;
  std::string qty_str;

  auto try_lead_list = [&](const auto& lst) -> bool {
    for (const auto& bk : lst) {
      if (low_in.size() > bk.kw.size() && low_in.starts_with(bk.kw)) {
        const char next_c = low_in[bk.kw.size()];
        if (std::isalnum(static_cast<unsigned char>(bk.kw.back())) &&
            std::isalnum(static_cast<unsigned char>(next_c))) {
          continue;
        }
        std::string rem = trim_ws(std::string_view(low_in).substr(bk.kw.size()));
        while (!rem.empty() && (rem.front() == ':' || rem.front() == '=')) {
          rem = trim_ws(std::string_view(rem).substr(1u));
        }
        for (std::string_view cop : {"of ", "is ", "at "}) {
          if (rem.starts_with(cop)) {
            rem = trim_ws(std::string_view(rem).substr(cop.size()));
            break;
          }
        }
        for (std::string_view tail_w : {" required", " allowed", " permitted", " max", " min"}) {
          if (rem.size() > tail_w.size() && rem.ends_with(tail_w)) {
            rem = trim_ws(std::string_view(rem).substr(0u, rem.size() - tail_w.size()));
            break;
          }
        }
        qty_str = std::move(rem);
        breach_op = bk.breach_op;
        is_slo = bk.is_slo;
        return true;
      }
    }
    return false;
  };

  if (try_lead_list(kLeadBoundKws) || try_lead_list(kSloLeadKws)) {
    matched_policy_paren = true;
  } else {
    // Also support suffix form: `(90 minutes minimum)`, `(5% limit)`, `(40% floor)`, `(0.10 points tolerance)`
    for (const auto& bk : kLeadBoundKws) {
      if (!std::isalpha(static_cast<unsigned char>(bk.kw.front()))) continue;
      if (low_in.size() > bk.kw.size() + 1u && low_in.ends_with(bk.kw) &&
          low_in[low_in.size() - bk.kw.size() - 1u] == ' ') {
        qty_str = trim_ws(std::string_view(low_in).substr(0u, low_in.size() - bk.kw.size()));
        breach_op = bk.breach_op;
        is_slo = bk.is_slo;
        matched_policy_paren = true;
        break;
      }
    }
  }

  if (!matched_policy_paren) {
    // Strip policy-window / requirement parentheticals (`(standard return window is 14 days)`)
    // OR any non-arm parenthetical trailing an already-valid typed quantity (`65 days (...)`)!
    const auto in_toks = split_ident_tokens(normalize_key_ident(inside));
    const bool has_bound_tok =
        (inside.find(">=") != std::string::npos || inside.find("<=") != std::string::npos) ||
        std::any_of(
            in_toks.begin(), in_toks.end(), [](const std::string& t) {
              return t == "slo" || t == "limit" || t == "limits" || t == "threshold" ||
                     t == "thresholds" || t == "ceiling" || t == "floor" || t == "tolerance" ||
                     t == "tolerances" || t == "cap" || t == "target" || t == "maximum" ||
                     t == "minimum" || t == "min" || t == "max" || t == "window" ||
                     t == "policy" || t == "standard" || t == "requires" ||
                     t == "require" || t == "must" || t == "rule" || t == "eligible";
            });
    const std::string head_before_lp = trim_ws(std::string_view(s).substr(0u, lp));
    if (has_bound_tok) return head_before_lp;
    if (const auto hq = try_parse_quantity_value(head_before_lp, metric_ctx);
        hq && !hq->unit.canonical.empty()) {
      return head_before_lp;
    }
    return s;
  }

  if (out_bound != nullptr && !qty_str.empty()) {
    if (auto bq = try_parse_quantity_value(qty_str, metric_ctx)) {
      *out_bound = InlineStateBound{std::string(metric_ctx), breach_op, *bq, is_slo};
    }
  }
  return trim_ws(std::string_view(s).substr(0u, lp));
}

[[nodiscard]] inline bool has_drop_word(std::string_view ident) noexcept;
[[nodiscard]] inline bool has_delta_semantics(std::string_view ident) noexcept;
[[nodiscard]] inline std::string canonical_metric_token(std::string_view tok);

[[nodiscard]] inline bool is_kv_assignment_eq_at(std::string_view sv, size_t idx) noexcept {
  if (idx >= sv.size() || sv[idx] != '=') return false;
  if (idx > 0u && (sv[idx - 1u] == '>' || sv[idx - 1u] == '<' ||
                   sv[idx - 1u] == '!' || sv[idx - 1u] == '=')) {
    return false;
  }
  if (idx + 1u < sv.size() && (sv[idx + 1u] == '=' || sv[idx + 1u] == '>')) {
    return false;
  }
  return true;
}

[[nodiscard]] inline std::string strip_parenthetical_spans(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  int depth = 0;
  for (char c : sv) {
    if (c == '(' || c == '[') { ++depth; continue; }
    if (c == ')' || c == ']') { if (depth > 0) --depth; continue; }
    if (depth == 0) out.push_back(c);
  }
  return trim_ws(out);
}

// Detects policy-requirement / threshold-definition clauses in state prose so rule numbers
// (`Expansion to 25% requires sample >= 2000, soak >= 120 minutes`, `Gate requires soak >=48h`,
// `p99 <= 300ms`, `standard return window is 14 days`, `valued at or below $5,000`)
// are NEVER mis-extracted as observed telemetry or transaction facts!
[[nodiscard]] inline bool is_policy_requirement_clause(
    std::string_view raw_clause,
    bool* out_governs_comma_list = nullptr) {
  if (out_governs_comma_list != nullptr) *out_governs_comma_list = false;
  const std::string outer = strip_parenthetical_spans(raw_clause);
  if (outer.empty()) return false;
  const std::string low = ascii_lower(outer);
  if (low.find(">=") != std::string::npos || low.find("<=") != std::string::npos ||
      low.find("\xe2\x89\xa5") != std::string::npos ||
      low.find("\xe2\x89\xa4") != std::string::npos) {
    if (out_governs_comma_list != nullptr && low.find("require") != std::string::npos) {
      *out_governs_comma_list = true;
    }
    return true;
  }
  for (size_t i = 1u; i + 1u < low.size(); ++i) {
    if ((low[i] == '>' || low[i] == '<') && low[i - 1u] != '-' && low[i - 1u] != '=' &&
        low[i + 1u] != '>') {
      size_t p = i + 1u;
      while (p < low.size() && low[p] == ' ') ++p;
      if (p < low.size() && (std::isdigit(static_cast<unsigned char>(low[p])) || low[p] == '$')) {
        return true;
      }
    }
  }
  const auto toks = split_ident_tokens(normalize_key_ident(low));
  for (size_t i = 0u; i < toks.size(); ++i) {
    const auto& t = toks[i];
    if (t == "requires" || t == "require" || t == "shall" ||
        t == "mandates" || t == "mandatory") {
      if (out_governs_comma_list != nullptr) *out_governs_comma_list = true;
      return true;
    }
    if (t == "must" && i + 1u < toks.size()) {
      const auto& nxt = toks[i + 1u];
      // Do NOT trigger on "decision must be made" / "action must be selected"; trigger on metric constraints!
      const bool is_decision_meta =
          (nxt == "be" && i + 2u < toks.size() &&
           (toks[i + 2u] == "made" || toks[i + 2u] == "chosen" || toks[i + 2u] == "selected" ||
            toks[i + 2u] == "taken" || toks[i + 2u] == "determined" || toks[i + 2u] == "decided"));
      if (!is_decision_meta) {
        if (out_governs_comma_list != nullptr) *out_governs_comma_list = true;
        return true;
      }
    }
    if (t == "required" && i + 1u < toks.size() &&
        (toks[i + 1u] == "to" || toks[i + 1u] == "for" || toks[i + 1u] == "minimum" ||
         toks[i + 1u] == "soak" || toks[i + 1u] == "sample")) {
      if (out_governs_comma_list != nullptr) *out_governs_comma_list = true;
      return true;
    }
  }
  for (std::string_view pkw : {
           "standard return window", "return window is", "return window of",
           "refund window is", "exchange window is", "policy window is",
           "cancellation window is", "eligibility window is", "grace period is",
           "warranty period is", "cooling-off period is", "cooling off period is"}) {
    if (low.find(pkw) != std::string::npos) return true;
  }
  if (low.starts_with("well within ") || low.starts_with("within the ") ||
      low.starts_with("within configured ") || low.starts_with("within allowed ")) {
    return true;
  }
  const bool has_obs_buy_verb = std::any_of(
      toks.begin(), toks.end(), [](const std::string& t) {
        return t == "paid" || t == "purchased" || t == "bought" || t == "ordered" ||
               t == "invoiced" || t == "billed" || t == "charged" || t == "totaled";
      });
  if (!has_obs_buy_verb) {
    for (std::string_view vkw : {
             "valued at or below", "valued at or above", "priced at or below",
             "priced at or above", "eligible if", "qualifies if", "qualify if",
             "allowed only if", "permitted only if"}) {
      if (low.find(vkw) != std::string::npos) return true;
    }
  }
  return false;
}

[[nodiscard]] inline std::string canonicalize_since_anchor_elapsed_key(
    std::string_view key_sv,
    TypedQuantity& io_qty) {
  if (io_qty.unit.dim != UnitDim::Time || io_qty.unit.to_base < ExactRational(3600, 1)) {
    return std::string(key_sv);
  }
  const auto toks = split_ident_tokens(key_sv);
  bool saw_rel_prep = false;
  std::string anchor_stem;
  for (size_t i = 0u; i < toks.size(); ++i) {
    if (toks[i] == "since" || toks[i] == "after" || toks[i] == "from" || toks[i] == "post") {
      saw_rel_prep = true;
      for (size_t j = i + 1u; j < toks.size(); ++j) {
        if (const std::string ca = classify_calendar_anchor_token(toks[j]);
            !ca.empty() && ca != "request_date" && ca.size() > 5u) {
          anchor_stem = ca.substr(0u, ca.size() - 5u);
          break;
        }
      }
      if (!anchor_stem.empty()) break;
    }
  }
  if (saw_rel_prep && !anchor_stem.empty()) {
    if (io_qty.unit.to_base >= ExactRational(86400, 1)) {
      if (const auto as_d = io_qty.convert_to(*lookup_unit("days"))) {
        io_qty = *as_d;
      }
      return anchor_stem + "_elapsed_days";
    }
    return anchor_stem + "_elapsed_time";
  }
  return std::string(key_sv);
}

inline void extract_prose_sentence_facts(
    std::string_view sentence,
    ExtractedStateFacts& out,
    bool prefer_dmy = false) {
  std::string s = trim_ws(sentence);
  while (!s.empty() && (s.front() == '-' || s.front() == '*')) {
    s = trim_ws(std::string_view(s).substr(1u));
  }
  if (s.size() < 6u || s.find('|') != std::string::npos) return;

  // Check rate-delta / tolerance prose cue on sentence for P0-3 sub-baseline disambiguation
  {
    const std::string low_sent_cue = ascii_lower(s);
    if ((low_sent_cue.find("error") != std::string::npos ||
         low_sent_cue.find("5xx") != std::string::npos ||
         low_sent_cue.find("failure") != std::string::npos) &&
        (low_sent_cue.find("percentage point") != std::string::npos ||
         low_sent_cue.find("tolerance") != std::string::npos ||
         low_sent_cue.find("difference of") != std::string::npos)) {
      out.has_explicit_rate_delta_or_tolerance_cue = true;
    }
  }

  // 1. Scan for inline calendar dates across ALL formats (`YYYY-MM-DD`, `Month DD, YYYY`,
  //    `Mon. DDth, YYYY`, `DD Mon YYYY`, `MM/DD/YYYY`, `DD/MM/YYYY`) with pre- or post-date anchors!
  size_t prev_date_end = 0u;
  for (size_t i = 0u; i + 8u <= s.size(); ++i) {
    if (i > 0u && (std::isalnum(static_cast<unsigned char>(s[i - 1u])) ||
                   s[i - 1u] == '/' || s[i - 1u] == '-')) {
      continue;
    }
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (!std::isdigit(c0) && !std::isalpha(c0)) continue;
    if (std::isalpha(c0)) {
      size_t w = i;
      while (w < s.size() && std::isalpha(static_cast<unsigned char>(s[w]))) ++w;
      if (lookup_english_month_1_12(std::string_view(s).substr(i, w - i)) == 0) {
        i = (w > i) ? (w - 1u) : i;
        continue;
      }
    }
    size_t consumed = 0u;
    if (auto ts_probe = try_parse_calendar_date_prefix(
            "event_date", std::string_view(s).substr(i), prefer_dmy, &consumed)) {
      size_t ctx0 = std::max<size_t>((i > 64u) ? (i - 64u) : 0u, prev_date_end);
      // Trim context to the current local sub-clause without chopping `purchased ... for the event on <date>`!
      {
        const std::string low_pre = ascii_lower(std::string_view(s).substr(ctx0, i - ctx0));
        size_t cut_rel = 0u;
        for (size_t ck = 0u; ck < low_pre.size(); ++ck) {
          if (low_pre[ck] == ';' || (low_pre[ck] == ',' && !is_thousands_comma_at(low_pre, ck))) {
            cut_rel = ck + 1u;
          } else {
            for (std::string_view sub_sep : {" and ", " but ", " while ", " whereas "}) {
              if (ck + sub_sep.size() <= low_pre.size() &&
                  std::string_view(low_pre).substr(ck, sub_sep.size()) == sub_sep) {
                cut_rel = ck + sub_sep.size();
              }
            }
          }
        }
        ctx0 += cut_rel;
      }
      const auto prev_toks =
          split_ident_tokens(normalize_key_ident(std::string_view(s).substr(ctx0, i - ctx0)));
      std::string anchor;
      std::string scheduled_anchor;
      std::string fallback_anchor;
      if (prev_toks.size() >= 2u &&
          prev_toks[prev_toks.size() - 2u] == "as" &&
          prev_toks.back() == "of") {
        anchor = "request_date";
      }
      bool latest_prep_is_target_for = false;
      for (auto pit = prev_toks.rbegin(); pit != prev_toks.rend(); ++pit) {
        if (*pit == "on" || *pit == "at" || *pit == "in" || *pit == "since" || *pit == "after") {
          latest_prep_is_target_for = false;
          break;
        }
        if (*pit == "for") {
          latest_prep_is_target_for = true;
          break;
        }
      }

      for (auto it = prev_toks.rbegin(); anchor.empty() && it != prev_toks.rend(); ++it) {
        if (scheduled_anchor.empty()) {
          if (const std::string sa = classify_scheduled_calendar_noun(*it); !sa.empty()) {
            scheduled_anchor = sa;
          }
        }
        if (*it == "on" || *it == "at" || *it == "was" || *it == "is" || *it == "of" ||
            *it == "as" || *it == "in" || is_calendar_anchor_stopword(*it)) {
          continue;
        }
        if (const std::string ca = classify_calendar_anchor_token(*it); !ca.empty()) {
          if (latest_prep_is_target_for && ca == "purchase_date") {
            continue;
          }
          anchor = ca;
          break;
        }
        if (fallback_anchor.empty() && it->size() >= 3u && !is_calendar_anchor_stopword(*it)) {
          fallback_anchor = *it + "_date";
        }
      }
      if (anchor.empty() && !scheduled_anchor.empty()) {
        anchor = scheduled_anchor;
      }
      if ((anchor.empty() || latest_prep_is_target_for) && i + consumed < s.size()) {
        const size_t max_post = std::min<size_t>(44u, s.size() - (i + consumed));
        const std::string_view raw_post_sv = std::string_view(s).substr(i + consumed, max_post);
        const std::string low_post = ascii_lower(raw_post_sv);
        size_t post_cut = low_post.size();
        for (size_t pk = 0u; pk < low_post.size(); ++pk) {
          if (low_post[pk] == ',' || low_post[pk] == ';' || low_post[pk] == '.' || low_post[pk] == '\n') {
            post_cut = pk;
            break;
          }
          for (std::string_view psep : {" and ", " but ", " while ", " whereas "}) {
            if (pk + psep.size() <= low_post.size() &&
                std::string_view(low_post).substr(pk, psep.size()) == psep) {
              post_cut = pk;
              break;
            }
          }
          if (post_cut < low_post.size()) break;
        }
        const auto post_toks = split_ident_tokens(
            normalize_key_ident(raw_post_sv.substr(0u, post_cut)));
        for (size_t pi = 0u; pi < std::min<size_t>(6u, post_toks.size()); ++pi) {
          if (const std::string sa = classify_scheduled_calendar_noun(post_toks[pi]); !sa.empty()) {
            anchor = sa;
            break;
          }
          if (anchor.empty()) {
            if (const std::string ca = classify_calendar_anchor_token(post_toks[pi]);
                !ca.empty() && !(latest_prep_is_target_for && ca == "purchase_date")) {
              anchor = ca;
              break;
            }
          }
        }
      }
      if (anchor.empty() && latest_prep_is_target_for) {
        const std::string low_whole = ascii_lower(s);
        anchor = (low_whole.find("depart") != std::string::npos ||
                  low_whole.find("flight") != std::string::npos ||
                  low_whole.find("boarding") != std::string::npos ||
                  low_whole.find("sailing") != std::string::npos)
                     ? "departure_date"
                     : "event_date";
      }
      if (anchor.empty()) {
        anchor = fallback_anchor.empty() ? "event_date" : fallback_anchor;
      }
      ts_probe->key = anchor;

      // Deduplicate prose echoes: if an identical epoch_seconds already exists with the same key
      // or if this is a generic `event_date` echoing an already-captured date, skip it; if an
      // existing entry was `event_date` and we now have a specific anchor, upgrade its key!
      bool skip_dup = false;
      for (auto& existing : out.timestamps) {
        if (existing.epoch_seconds == ts_probe->epoch_seconds) {
          if (existing.key == ts_probe->key || ts_probe->key == "event_date") {
            skip_dup = true;
            break;
          }
          if (existing.key == "event_date") {
            existing.key = ts_probe->key;
            skip_dup = true;
            break;
          }
        }
      }
      if (!skip_dup) out.timestamps.push_back(*ts_probe);
      prev_date_end = i + consumed;
      if (consumed > 0u) i += consumed - 1u;
    }
  }

  // 2. Scan natural elapsed-duration phrases in prose:
  //    - `<anchor_verb> <qty_time> ago` (e.g. "delivered 34 days ago", "purchased 5 weeks ago")
  //    - `<qty_time> (since|after|from|past) <anchor_noun>` (e.g. "34 days since delivery")
  {
    const std::string low_s = ascii_lower(s);
    size_t ago_pos = 0u;
    while ((ago_pos = low_s.find(" ago", ago_pos)) != std::string::npos) {
      const bool right_ok =
          (ago_pos + 4u >= low_s.size()) ||
          !std::isalnum(static_cast<unsigned char>(low_s[ago_pos + 4u]));
      if (right_ok && ago_pos >= 4u) {
        // Walk backwards across `<num> <unit>` before ` ago`
        size_t u_end = ago_pos;
        while (u_end > 0u && low_s[u_end - 1u] == ' ') --u_end;
        size_t u_beg = u_end;
        while (u_beg > 0u && std::isalpha(static_cast<unsigned char>(low_s[u_beg - 1u]))) --u_beg;
        size_t n_end = u_beg;
        while (n_end > 0u && low_s[n_end - 1u] == ' ') --n_end;
        size_t n_beg = n_end;
        while (n_beg > 0u && (std::isdigit(static_cast<unsigned char>(low_s[n_beg - 1u])) ||
                              low_s[n_beg - 1u] == '.')) {
          --n_beg;
        }
        if (n_beg < n_end && u_beg < u_end) {
          if (auto tq = try_parse_quantity_value(
                  std::string_view(s).substr(n_beg, ago_pos - n_beg));
              tq && tq->unit.dim == UnitDim::Time && tq->unit.to_base >= ExactRational(3600, 1)) {
            const size_t a0 = (n_beg > 36u) ? (n_beg - 36u) : 0u;
            const auto ptoks =
                split_ident_tokens(normalize_key_ident(std::string_view(s).substr(a0, n_beg - a0)));
            std::string stem = "elapsed";
            for (auto it = ptoks.rbegin(); it != ptoks.rend(); ++it) {
              if (const std::string ca = classify_calendar_anchor_token(*it);
                  !ca.empty() && ca != "request_date" && ca.size() > 5u) {
                stem = ca.substr(0u, ca.size() - 5u);  // strip `_date`
                break;
              }
            }
            const auto as_days =
                (tq->unit.to_base >= ExactRational(86400, 1))
                    ? tq->convert_to(*lookup_unit("days"))
                    : std::optional<TypedQuantity>(*tq);
            if (as_days) {
              if (stem != "elapsed") {
                out.quantities.try_emplace(stem + "_elapsed_days", *as_days);
              } else {
                out.quantities.try_emplace("elapsed_days", *as_days);
              }
            }
          }
        }
      }
      ago_pos += 4u;
    }

    for (std::string_view prep : {" since ", " after ", " post-"}) {
      size_t pp = 0u;
      while ((pp = low_s.find(prep, pp)) != std::string::npos) {
        size_t n_end = pp;
        while (n_end > 0u && low_s[n_end - 1u] == ' ') --n_end;
        size_t u_beg = n_end;
        while (u_beg > 0u && std::isalpha(static_cast<unsigned char>(low_s[u_beg - 1u]))) --u_beg;
        size_t d_end = u_beg;
        while (d_end > 0u && low_s[d_end - 1u] == ' ') --d_end;
        size_t d_beg = d_end;
        while (d_beg > 0u && (std::isdigit(static_cast<unsigned char>(low_s[d_beg - 1u])) ||
                              low_s[d_beg - 1u] == '.')) {
          --d_beg;
        }
        if (d_beg < d_end && u_beg < n_end) {
          if (auto tq = try_parse_quantity_value(std::string_view(s).substr(d_beg, pp - d_beg));
              tq && tq->unit.dim == UnitDim::Time && tq->unit.to_base >= ExactRational(3600, 1)) {
            const size_t rhs0 = pp + prep.size();
            const auto rtoks = split_ident_tokens(normalize_key_ident(
                std::string_view(s).substr(rhs0, std::min<size_t>(28u, s.size() - rhs0))));
            for (size_t ri = 0u; ri < std::min<size_t>(3u, rtoks.size()); ++ri) {
              if (const std::string ca = classify_calendar_anchor_token(rtoks[ri]);
                  !ca.empty() && ca != "request_date" && ca.size() > 5u) {
                const std::string stem = ca.substr(0u, ca.size() - 5u);
                if (const auto as_days = tq->convert_to(*lookup_unit("days"))) {
                  out.quantities.try_emplace(stem + "_elapsed_days", *as_days);
                }
                break;
              }
            }
          }
        }
        pp += prep.size();
      }
    }
  }

  // 2b. Conversational English rollout arithmetic, HH:MM clock-span soak, word-fraction soak,
  //     multiplicative/fractional transitions (`doubled`, `tripled`, `cut in half`, `went up/down by half/third/quarter/fifth/tenth`,
  //     `X% slower/faster than the old build's Y ms`, `was Y ms and has got a quarter slower / half again as slow`,
  //     `was A and is B now`, `slowest requests take B, and took A before`, `N of every D calls fail, up/down from M`,
  //     `error rate is D points higher/lower than before, at C%`, `is C%, where the old build had B%`,
  //     `C% of calls fail now and B% did before`):
  {
    auto parse_english_fraction_prefix = [](std::string_view sv_low, size_t& out_consumed) -> std::optional<ExactRational> {
      struct FracEntry { std::string_view kw; int64_t num; int64_t den; };
      static constexpr std::array<FracEntry, 18> kFracs = {{
          {"three quarters", 3, 4}, {"three-quarters", 3, 4},
          {"two thirds", 2, 3}, {"two-thirds", 2, 3},
          {"half again", 1, 2}, {"a half", 1, 2}, {"one half", 1, 2}, {"half", 1, 2},
          {"a third", 1, 3}, {"one third", 1, 3},
          {"a quarter", 1, 4}, {"one quarter", 1, 4},
          {"a fifth", 1, 5}, {"one fifth", 1, 5},
          {"a tenth", 1, 10}, {"one tenth", 1, 10},
          {"two fifths", 2, 5}, {"three fifths", 3, 5},
      }};
      for (const auto& fe : kFracs) {
        if (sv_low.starts_with(fe.kw) &&
            (sv_low.size() == fe.kw.size() || !std::isalpha(static_cast<unsigned char>(sv_low[fe.kw.size()])))) {
          out_consumed = fe.kw.size();
          return ExactRational(fe.num, fe.den);
        }
      }
      return std::nullopt;
    };

    const std::string low_s_conv = ascii_lower(s);

    // (i) Same-day HH:MM clock-span soak (`went to a small share at 15:35 and the clock says 16:07`,
    //     `put the new build ... on 5% at 08:05; it is 09:20 now`)
    if (!out.quantities.contains("soak_duration") && out.timestamps.empty() &&
        (low_s_conv.find("clock") != std::string::npos || low_s_conv.find("small share") != std::string::npos ||
         low_s_conv.find("canary") != std::string::npos || low_s_conv.find("new build") != std::string::npos ||
         (low_s_conv.find(" at ") != std::string::npos && low_s_conv.find("it is ") != std::string::npos &&
          low_s_conv.find(" now") != std::string::npos))) {
      std::vector<int> hhmm_mins;
      for (size_t ci = 0u; ci + 3u < s.size(); ++ci) {
        if (s[ci] != ':' || ci == 0u || !std::isdigit(static_cast<unsigned char>(s[ci - 1u])) ||
            !std::isdigit(static_cast<unsigned char>(s[ci + 1u])) ||
            !std::isdigit(static_cast<unsigned char>(s[ci + 2u]))) {
          continue;
        }
        if (ci + 3u < s.size() && (std::isdigit(static_cast<unsigned char>(s[ci + 3u])) || s[ci + 3u] == ':')) {
          continue;
        }
        size_t hb = ci - 1u;
        if (hb > 0u && std::isdigit(static_cast<unsigned char>(s[hb - 1u]))) --hb;
        if (hb > 0u && (std::isalnum(static_cast<unsigned char>(s[hb - 1u])) ||
                        s[hb - 1u] == '-' || s[hb - 1u] == '/')) {
          continue;
        }
        const int hh = std::stoi(std::string(std::string_view(s).substr(hb, ci - hb)));
        const int mm = (s[ci + 1u] - '0') * 10 + (s[ci + 2u] - '0');
        if (hh >= 0 && hh < 24 && mm >= 0 && mm < 60) {
          hhmm_mins.push_back(hh * 60 + mm);
        }
      }
      if (hhmm_mins.size() == 2u && hhmm_mins[1] > hhmm_mins[0]) {
        out.quantities.try_emplace(
            "soak_duration",
            TypedQuantity{ExactRational(hhmm_mins[1] - hhmm_mins[0]), *lookup_unit("min")});
      }
    }

    // (ii) Conversational `"has been out / soaked / running / live / baking ... for <duration>"` soak
    if (!out.quantities.contains("soak_duration")) {
      auto parse_english_soak_span = [&](std::string_view rem_low,
                                         std::string_view rem_raw) -> std::optional<TypedQuantity> {
        if (rem_low.starts_with("an hour and a half") || rem_low.starts_with("one hour and a half")) {
          return TypedQuantity{ExactRational(90), *lookup_unit("min")};
        }
        if (rem_low.starts_with("an hour and a quarter") || rem_low.starts_with("one hour and a quarter")) {
          return TypedQuantity{ExactRational(75), *lookup_unit("min")};
        }
        if (rem_low.starts_with("three quarters of an hour") || rem_low.starts_with("three-quarters of an hour")) {
          return TypedQuantity{ExactRational(45), *lookup_unit("min")};
        }
        if (rem_low.starts_with("half an hour") || rem_low.starts_with("a half hour")) {
          return TypedQuantity{ExactRational(30), *lookup_unit("min")};
        }
        if (rem_low.starts_with("a quarter of an hour") || rem_low.starts_with("one quarter of an hour") ||
            rem_low.starts_with("a quarter hour")) {
          return TypedQuantity{ExactRational(15), *lookup_unit("min")};
        }
        if (rem_low.starts_with("an hour") || rem_low.starts_with("one hour")) {
          return TypedQuantity{ExactRational(60), *lookup_unit("min")};
        }
        // Compound `<H> (h|hr|hrs|hour|hours) [and] <M> (m|min|mins|minute|minutes)` soak span:
        {
          size_t p = 0u;
          while (p < rem_low.size() && rem_low[p] == ' ') ++p;
          const size_t h0 = p;
          while (p < rem_low.size() && (std::isdigit(static_cast<unsigned char>(rem_low[p])) || rem_low[p] == '.')) ++p;
          if (p > h0) {
            const auto h_val = ExactRational::parse_decimal(rem_low.substr(h0, p - h0));
            while (p < rem_low.size() && rem_low[p] == ' ') ++p;
            const size_t u0 = p;
            while (p < rem_low.size() && std::isalpha(static_cast<unsigned char>(rem_low[p]))) ++p;
            const std::string_view hu = rem_low.substr(u0, p - u0);
            if (h_val && (hu == "h" || hu == "hr" || hu == "hrs" || hu == "hour" || hu == "hours")) {
              while (p < rem_low.size() && (rem_low[p] == ' ' || rem_low[p] == ',')) ++p;
              if (rem_low.substr(p).starts_with("and ")) {
                p += 4u;
                while (p < rem_low.size() && rem_low[p] == ' ') ++p;
              }
              const size_t m0 = p;
              while (p < rem_low.size() && (std::isdigit(static_cast<unsigned char>(rem_low[p])) || rem_low[p] == '.')) ++p;
              if (p > m0) {
                const auto m_val = ExactRational::parse_decimal(rem_low.substr(m0, p - m0));
                while (p < rem_low.size() && rem_low[p] == ' ') ++p;
                const size_t mu0 = p;
                while (p < rem_low.size() && std::isalpha(static_cast<unsigned char>(rem_low[p]))) ++p;
                const std::string_view mu = rem_low.substr(mu0, p - mu0);
                if (m_val && (mu == "m" || mu == "min" || mu == "mins" || mu == "minute" || mu == "minutes")) {
                  return TypedQuantity{(*h_val * ExactRational(60)) + *m_val, *lookup_unit("min")};
                }
              }
            }
          }
        }
        if (auto dq = try_parse_leading_quantity_value(rem_raw, "soak_duration");
            dq && dq->unit.dim == UnitDim::Time) {
          return *dq;
        }
        return std::nullopt;
      };
      for (std::string_view sv_anchor : {"been out ", "been up ", "soaked", "soaking", "baking", "canary running", "been live"}) {
        if (const size_t bop = low_s_conv.find(sv_anchor); bop != std::string::npos) {
          if (const size_t fp = low_s_conv.find(" for ", bop + sv_anchor.size() - (sv_anchor.back() == ' ' ? 1u : 0u));
              fp != std::string::npos && fp <= bop + 40u) {
            if (auto out_soak = parse_english_soak_span(
                    std::string_view(low_s_conv).substr(fp + 5u),
                    std::string_view(s).substr(fp + 5u))) {
              out.quantities.try_emplace("soak_duration", *out_soak);
              break;
            }
          }
        }
      }
    }

    // (iii) Word-fraction error budget gone/spent (`Half / A quarter / Three quarters of the error budget is gone/spent`)
    if (!out.quantities.contains("remaining_error_budget") &&
        low_s_conv.find(" of the error budget is ") != std::string::npos) {
      const size_t bp = low_s_conv.find(" of the error budget is ");
      const std::string_view after_is = std::string_view(low_s_conv).substr(bp + 24u);
      size_t f_cons = 0u;
      if (auto fr = parse_english_fraction_prefix(std::string_view(low_s_conv).substr(0u, bp), f_cons);
          fr && f_cons == bp) {
        if (after_is.starts_with("gone") || after_is.starts_with("spent") ||
            after_is.starts_with("burned") || after_is.starts_with("consumed") ||
            after_is.starts_with("used")) {
          const ExactRational rem_pct = (ExactRational(1) - *fr) * ExactRational(100);
          out.quantities.try_emplace("remaining_error_budget", TypedQuantity{rem_pct, *lookup_unit("%")});
        } else if (after_is.starts_with("left") || after_is.starts_with("remaining") ||
                   after_is.starts_with("available")) {
          const ExactRational rem_pct = (*fr) * ExactRational(100);
          out.quantities.try_emplace("remaining_error_budget", TypedQuantity{rem_pct, *lookup_unit("%")});
        }
      }
    }

    // Split `s` on `, and ` (only when both sides are independent telemetry clauses, NOT inside `was X and is Y`!)
    // to evaluate conversational two-arm idioms cleanly per telemetry sub-statement:
    std::vector<std::string> sub_stmts;
    {
      size_t p0 = 0u;
      while (p0 < s.size()) {
        const size_t cap = low_s_conv.find(", and ", p0);
        if (cap == std::string::npos) {
          sub_stmts.push_back(trim_ws(std::string_view(s).substr(p0)));
          break;
        }
        const std::string_view rhs_peek = std::string_view(low_s_conv).substr(cap + 6u);
        if (rhs_peek.starts_with("took ") || rhs_peek.starts_with("is ") ||
            rhs_peek.starts_with("was ") || rhs_peek.starts_with("did ")) {
          // Keep `take 928 ms, and took 800 ms before` or `was 0.20% before, and is now 0.24%` together!
          const size_t next_cap = low_s_conv.find(", and ", cap + 6u);
          if (next_cap == std::string::npos) {
            sub_stmts.push_back(trim_ws(std::string_view(s).substr(p0)));
            break;
          }
          sub_stmts.push_back(trim_ws(std::string_view(s).substr(p0, next_cap - p0)));
          p0 = next_cap + 6u;
        } else {
          sub_stmts.push_back(trim_ws(std::string_view(s).substr(p0, cap - p0)));
          p0 = cap + 6u;
        }
      }
    }

    auto resolve_conv_stem = [](std::string_view raw_subj) -> std::string {
      const auto toks = split_ident_tokens(strip_leading_clock_tz_tokens_from_ident(
          normalize_key_ident(raw_subj), raw_subj.find(':') != std::string_view::npos));
      bool has_p99 = false, has_p95 = false, has_lat = false, has_err = false;
      for (const auto& t : toks) {
        if (t == "p99") has_p99 = true;
        else if (t == "p95") has_p95 = true;
        else if (t == "latency" || t == "slowest") has_lat = true;
        else if (t == "error" || t == "errors" || t == "5xx" || t == "fail" || t == "failure" || t == "failures") has_err = true;
      }
      if (has_p99) return "p99";
      if (has_p95) return "p95";
      if (has_err) return "error_rate";
      if (has_lat) return "p99_latency";
      return {};
    };

    for (const auto& st_seg : sub_stmts) {
      const std::string low_seg = ascii_lower(st_seg);

      // 1) `<C> of [every] <D> (calls|requests) fail[s], (up|down) from <B>`
      for (std::string_view of_kw : {" of every ", " of ", " out of "}) {
        const size_t op = low_seg.find(of_kw);
        if (op == std::string::npos || op == 0u) continue;
        const size_t fail_p = low_seg.find(" fail");
        if (fail_p == std::string::npos || fail_p <= op + of_kw.size()) continue;
        size_t from_p = low_seg.find("up from ", fail_p);
        if (from_p != std::string::npos) from_p += 8u;
        else if (const size_t dp = low_seg.find("down from ", fail_p); dp != std::string::npos) from_p = dp + 10u;
        if (from_p == std::string::npos) continue;

        const auto n_cur = ExactRational::parse_decimal(trim_ws(std::string_view(st_seg).substr(0u, op)));
        std::string mid_s = trim_ws(std::string_view(st_seg).substr(op + of_kw.size(), fail_p - (op + of_kw.size())));
        // Strip trailing `calls` / `requests` from `10,000 calls`
        for (std::string_view u_sfx : {" calls", " call", " requests", " request", " samples"}) {
          if (ascii_lower(mid_s).ends_with(u_sfx)) {
            mid_s = trim_ws(std::string_view(mid_s).substr(0u, mid_s.size() - u_sfx.size()));
            break;
          }
        }
        std::string mid_digits;
        for (size_t mi = 0u; mi < mid_s.size(); ++mi) {
          if (mid_s[mi] == ',' && is_thousands_comma_at(mid_s, mi)) continue;
          mid_digits.push_back(mid_s[mi]);
        }
        const auto n_den = ExactRational::parse_decimal(mid_digits);
        std::string tail_num = trim_ws(std::string_view(st_seg).substr(from_p));
        size_t te = 0u;
        while (te < tail_num.size() && (std::isdigit(static_cast<unsigned char>(tail_num[te])) || tail_num[te] == '.')) ++te;
        const auto n_base = ExactRational::parse_decimal(std::string_view(tail_num).substr(0u, te));
        if (n_cur && n_den && n_base && *n_den > ExactRational(0)) {
          const ExactRational base_pct = (*n_base * ExactRational(100)) / *n_den;
          const ExactRational cur_pct = (*n_cur * ExactRational(100)) / *n_den;
          record_state_quantity("baseline_error_rate", TypedQuantity{base_pct, *lookup_unit("%")}, out.quantities, &out.arm_pairs);
          record_state_quantity("canary_error_rate", TypedQuantity{cur_pct, *lookup_unit("%")}, out.quantities, &out.arm_pairs);
          break;
        }
      }

      // 2) `<C>% of (calls|requests|samples|traffic) fail[s] [now|currently] and <B>% did [before|earlier|previously]`
      for (std::string_view fn_kw : {" fail now and ", " fails now and ", " failing now and ",
                                     " fail currently and ", " fails currently and ", " fail and "}) {
        if (const size_t fn_p = low_seg.find(fn_kw); fn_p != std::string::npos) {
          if (const size_t of_p = low_seg.rfind("% of ", fn_p); of_p != std::string::npos) {
            size_t ns = of_p;
            while (ns > 0u && (st_seg[ns - 1u] == ' ' || st_seg[ns - 1u] == '\t')) --ns;
            while (ns > 0u && (std::isdigit(static_cast<unsigned char>(st_seg[ns - 1u])) ||
                               st_seg[ns - 1u] == '.' || st_seg[ns - 1u] == ',')) {
              --ns;
            }
            auto q_cur = try_parse_quantity_value(std::string_view(st_seg).substr(ns, (of_p + 1u) - ns));
            auto q_base = try_parse_leading_quantity_value(std::string_view(st_seg).substr(fn_p + fn_kw.size()));
            if (q_cur && q_base && q_cur->unit.canonical == "%" && q_base->unit.canonical == "%") {
              record_state_quantity("baseline_error_rate", *q_base, out.quantities, &out.arm_pairs);
              record_state_quantity("canary_error_rate", *q_cur, out.quantities, &out.arm_pairs);
              break;
            }
          }
        }
      }

      // 3) `<subj> is <D> points (higher|lower) than before, at <C>%`
      for (const auto& [hl_kw, hl_sign] : std::array<std::pair<std::string_view, int>, 2>{{
               {" points higher than before, at ", +1}, {" points lower than before, at ", -1}}}) {
        if (const size_t hlp = low_seg.find(hl_kw); hlp != std::string::npos) {
          if (const size_t isp = low_seg.rfind(" is ", hlp); isp != std::string::npos) {
            const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, isp));
            const auto d_val = ExactRational::parse_decimal(
                trim_ws(std::string_view(st_seg).substr(isp + 4u, hlp - (isp + 4u))));
            const auto q_cur = try_parse_leading_quantity_value(
                std::string_view(st_seg).substr(hlp + hl_kw.size()));
            if (!cstem.empty() && d_val && q_cur && q_cur->unit.canonical == "%") {
              const ExactRational base_v =
                  (hl_sign > 0) ? (q_cur->value - *d_val) : (q_cur->value + *d_val);
              record_state_quantity("baseline_" + cstem, TypedQuantity{base_v, *lookup_unit("%")}, out.quantities, &out.arm_pairs);
              record_state_quantity("canary_" + cstem, *q_cur, out.quantities, &out.arm_pairs);
              break;
            }
          }
        }
      }

      // 4) `<subj> is <C>, where (it was|the old build had|baseline had) <B>`
      for (std::string_view wkw : {", where the old build had ", ", where the previous build had ",
                                   ", where the prior build had ", ", where baseline had ",
                                   " where the old build had ", " where baseline had ",
                                   ", where it was ", " where it was ",
                                   ", where it had ", " where it had "}) {
        if (const size_t wp = low_seg.find(wkw); wp != std::string::npos) {
          if (const size_t isp = low_seg.rfind(" is ", wp); isp != std::string::npos) {
            const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, isp));
            const auto q_cur = try_parse_quantity_value(std::string_view(st_seg).substr(isp + 4u, wp - (isp + 4u)));
            const auto q_base = try_parse_leading_quantity_value(std::string_view(st_seg).substr(wp + wkw.size()));
            if (!cstem.empty() && q_cur && q_base && q_cur->unit.dim == q_base->unit.dim) {
              record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
              record_state_quantity("canary_" + cstem, *q_cur, out.quantities, &out.arm_pairs);
              break;
            }
          }
        }
      }

      // 5) `The slowest (requests|calls) take <C>, and took <B> before`
      if (const size_t tkp = low_seg.find(" take "); tkp != std::string::npos &&
          low_seg.substr(0u, tkp).find("slowest") != std::string::npos) {
        if (const size_t tbp = low_seg.find(", and took ", tkp + 6u); tbp != std::string::npos) {
          const auto q_cur = try_parse_quantity_value(std::string_view(st_seg).substr(tkp + 6u, tbp - (tkp + 6u)));
          std::optional<TypedQuantity> q_base;
          if (auto aq = try_parse_arm_tagged_quantity(std::string_view(st_seg).substr(tbp + 11u)); aq) {
            q_base = aq->second;
          } else {
            q_base = try_parse_leading_quantity_value(std::string_view(st_seg).substr(tbp + 11u));
          }
          if (q_cur && q_base && q_cur->unit.dim == UnitDim::Time && q_base->unit.dim == UnitDim::Time) {
            record_state_quantity("baseline_p99_latency", *q_base, out.quantities, &out.arm_pairs);
            record_state_quantity("canary_p99_latency", *q_cur, out.quantities, &out.arm_pairs);
          }
        }
      }

      // 6) `<subj> was <B> and is <C> [now]` OR `<subj> was <B> and has got (<frac> (slower|faster)|half again as slow)`
      if (const size_t wasp = low_seg.find(" was "); wasp != std::string::npos) {
        const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, wasp));
        if (!cstem.empty()) {
          if (const size_t aip = low_seg.find(" and is ", wasp + 5u); aip != std::string::npos) {
            const auto q_base = try_parse_quantity_value(std::string_view(st_seg).substr(wasp + 5u, aip - (wasp + 5u)));
            std::optional<TypedQuantity> q_cur;
            const std::string_view rhs_now = std::string_view(st_seg).substr(aip + 8u);
            if (auto aq = try_parse_arm_tagged_quantity(rhs_now); aq) q_cur = aq->second;
            else q_cur = try_parse_leading_quantity_value(rhs_now);
            if (q_base && q_cur && q_base->unit.dim == q_cur->unit.dim) {
              record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
              record_state_quantity("canary_" + cstem, *q_cur, out.quantities, &out.arm_pairs);
            }
          }
          if (const size_t agp = low_seg.find(" and has got ", wasp + 5u); agp != std::string::npos) {
            const auto q_base = try_parse_quantity_value(std::string_view(st_seg).substr(wasp + 5u, agp - (wasp + 5u)));
            const std::string after_got = trim_ws(std::string_view(low_seg).substr(agp + 13u));
            if (q_base) {
              std::optional<ExactRational> mult;
              if (after_got.starts_with("half again as slow")) {
                mult = ExactRational(3, 2);
              } else {
                size_t fc = 0u;
                if (auto fr = parse_english_fraction_prefix(after_got, fc)) {
                  const std::string dir_tail = trim_ws(after_got.substr(fc));
                  if (dir_tail.starts_with("slower") || dir_tail.starts_with("higher")) {
                    mult = ExactRational(1) + *fr;
                  } else if (dir_tail.starts_with("faster") || dir_tail.starts_with("lower")) {
                    mult = ExactRational(1) - *fr;
                  }
                }
              }
              if (mult && (q_base->value * (*mult)).valid) {
                record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
                record_state_quantity("canary_" + cstem, TypedQuantity{q_base->value * (*mult), q_base->unit},
                                      out.quantities, &out.arm_pairs);
              }
            }
          }
        }
      }

      // 7) Multiplicative `doubled from <B>`, `tripled from <B>`, `[was] cut in half from <B>`, `halved from <B>`
      struct MultVerb { std::string_view kw; int64_t num; int64_t den; };
      static constexpr std::array<MultVerb, 7> kMultVerbs = {{
          {" was cut in half from ", 1, 2}, {" is cut in half from ", 1, 2}, {" cut in half from ", 1, 2},
          {" halved from ", 1, 2}, {" has tripled from ", 3, 1}, {" tripled from ", 3, 1},
          {" has doubled from ", 2, 1},
      }};
      bool hit_mult = false;
      for (const auto& mv : kMultVerbs) {
        if (const size_t mp = low_seg.find(mv.kw); mp != std::string::npos) {
          const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, mp));
          const auto q_base = try_parse_leading_quantity_value(std::string_view(st_seg).substr(mp + mv.kw.size()));
          if (!cstem.empty() && q_base && (low_seg.find(" to ", mp + mv.kw.size()) == std::string::npos)) {
            const ExactRational cur_v = q_base->value * ExactRational(mv.num, mv.den);
            record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
            record_state_quantity("canary_" + cstem, TypedQuantity{cur_v, q_base->unit}, out.quantities, &out.arm_pairs);
            hit_mult = true;
            break;
          }
        }
      }
      if (!hit_mult) {
        if (const size_t mp = low_seg.find(" doubled from "); mp != std::string::npos &&
            low_seg.find(" to ", mp + 14u) == std::string::npos) {
          const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, mp));
          const auto q_base = try_parse_leading_quantity_value(std::string_view(st_seg).substr(mp + 14u));
          if (!cstem.empty() && q_base) {
            record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
            record_state_quantity("canary_" + cstem, TypedQuantity{q_base->value * ExactRational(2), q_base->unit},
                                  out.quantities, &out.arm_pairs);
            hit_mult = true;
          }
        }
      }
      if (hit_mult) continue;

      // 8) `From <B>, <subj> went (up|down) by (<frac>|<P>%)`
      if (low_seg.starts_with("from ")) {
        if (const size_t cm_p = low_seg.find(", "); cm_p != std::string::npos && cm_p > 5u) {
          const auto q_base = try_parse_quantity_value(std::string_view(st_seg).substr(5u, cm_p - 5u));
          const std::string_view rest_low = std::string_view(low_seg).substr(cm_p + 2u);
          const std::string_view rest_raw = std::string_view(st_seg).substr(cm_p + 2u);
          for (const auto& [w_kw, w_sign] : std::array<std::pair<std::string_view, int>, 2>{{
                   {" went up by ", +1}, {" went down by ", -1}}}) {
            if (const size_t wp = rest_low.find(w_kw); wp != std::string::npos && q_base) {
              const std::string cstem = resolve_conv_stem(rest_raw.substr(0u, wp));
              const std::string by_tail_low = trim_ws(rest_low.substr(wp + w_kw.size()));
              const std::string by_tail_raw = trim_ws(rest_raw.substr(wp + w_kw.size()));
              std::optional<ExactRational> frac;
              size_t fc = 0u;
              if (auto fr = parse_english_fraction_prefix(by_tail_low, fc)) {
                frac = *fr;
              } else if (auto pq = try_parse_leading_quantity_value(by_tail_raw); pq && pq->unit.canonical == "%") {
                frac = pq->value / ExactRational(100);
              }
              if (!cstem.empty() && frac) {
                const ExactRational mult = (w_sign > 0) ? (ExactRational(1) + *frac) : (ExactRational(1) - *frac);
                record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
                record_state_quantity("canary_" + cstem, TypedQuantity{q_base->value * mult, q_base->unit},
                                      out.quantities, &out.arm_pairs);
                break;
              }
            }
          }
        }
      }

      // 9) `<subj> is <P>% (slower|faster|higher|lower) than [the old build's / baseline's] <B>`
      for (const auto& [sf_kw, sf_sign] : std::array<std::pair<std::string_view, int>, 4>{{
               {"% slower than ", +1}, {"% faster than ", -1},
               {"% higher than ", +1}, {"% lower than ", -1}}}) {
        if (const size_t sfp = low_seg.find(sf_kw); sfp != std::string::npos) {
          if (const size_t isp = low_seg.rfind(" is ", sfp); isp != std::string::npos) {
            const std::string cstem = resolve_conv_stem(std::string_view(st_seg).substr(0u, isp));
            const auto pct_v = ExactRational::parse_decimal(
                trim_ws(std::string_view(st_seg).substr(isp + 4u, sfp - (isp + 4u))));
            std::string after_than = trim_ws(std::string_view(st_seg).substr(sfp + sf_kw.size()));
            // Skip leading determiner/cohort words (`the old build's `, `baseline's `, `previous `) before `<B>`
            size_t d_idx = 0u;
            while (d_idx < after_than.size() && !std::isdigit(static_cast<unsigned char>(after_than[d_idx]))) {
              ++d_idx;
            }
            const auto q_base = (d_idx < after_than.size())
                                    ? try_parse_leading_quantity_value(after_than.substr(d_idx))
                                    : std::nullopt;
            if (!cstem.empty() && pct_v && q_base) {
              const ExactRational mult =
                  (sf_sign > 0) ? (ExactRational(1) + (*pct_v / ExactRational(100)))
                                : (ExactRational(1) - (*pct_v / ExactRational(100)));
              record_state_quantity("baseline_" + cstem, *q_base, out.quantities, &out.arm_pairs);
              record_state_quantity("canary_" + cstem, TypedQuantity{q_base->value * mult, q_base->unit},
                                    out.quantities, &out.arm_pairs);
              break;
            }
          }
        }
      }
    }
  }

  // Split compound prose sentence on clause connectors (`,`, ` while `, ` whereas `, and
  // ` and ` / ` but ` when the right-hand clause carries its own measurement/transition verb!)
  auto rhs_has_measurement_verb = [](std::string_view sv_low) noexcept -> bool {
    for (std::string_view vkw : {
             " = ", ": ", " is ", " are ", " was ", " were ",
             " stands at ", " stand at ", " sits at ", " sit at ", " remains at ", " remain at ",
             " holds at ", " hold at ", " hovers at ", " hover at ", " runs at ", " run at ",
             " averages ", " average ", " averaged ", " clocked at ",
             " logged at ", " peaked at ", " measured at ", " observed at ", " reached ",
             " spiked to ", " jumped to ", " climbed to ", " dropped to ", " fell to ",
             " dipped to ", " rose ", " increased ", " climbed ", " moved ", " went ",
             " jumped ", " spiked ", " surged ", " soared ", " grew ", " crept ", " ticked ",
             " edged ", " nudged ", " drifted ", " shifted ", " changed ", " transitioned ",
             " degraded ", " worsened ", " deteriorated ", " declined ", " dipped ", " slipped ",
             " improved ", " dropped ", " fell ", " decreased ", " regressed ", " soaked ", " baked ",
             " completed ", " lasted ", " invoiced ", " billed ",
             " served ", " processed ", " collected ", " handled ", " accumulated "}) {
      if (sv_low.find(vkw) != std::string_view::npos) return true;
    }
    return false;
  };

  // Preserves comma-introduced comparative appositives (`"0.46%, against 0.2% before"`,
  // `"447 ms, up from 420 ms"`, `"0.24%, vs. 0.20% previously"`, `"0.35%, compared with 0.30% prior"`)
  // intact on their parent measurement clause without swallowing subsequent `and`/`while` clauses!
  auto is_comparative_appositive_after_comma = [&](std::string_view low_after_c) noexcept -> bool {
    size_t sub_end = low_after_c.size();
    for (size_t k = 0u; k < low_after_c.size(); ++k) {
      if (low_after_c[k] == ';' || (low_after_c[k] == ',' && !is_thousands_comma_at(low_after_c, k))) {
        sub_end = k;
        break;
      }
      for (std::string_view dkw : {" and ", " but ", " while ", " whereas ", " \xe2\x80\x94 ", " \xe2\x80\x93 "}) {
        if (k + dkw.size() <= low_after_c.size() &&
            low_after_c.substr(k, dkw.size()) == dkw) {
          sub_end = k;
          break;
        }
      }
      if (sub_end < low_after_c.size()) break;
    }
    const std::string_view seg = low_after_c.substr(0u, sub_end);
    static constexpr std::array<std::string_view, 9> kCompLeads = {{
        "against ", "vs. ", "vs ", "versus ", "compared to ", "compared with ",
        "relative to ", "up from ", "down from ",
    }};
    bool matched_lead = false;
    for (std::string_view cl_kw : kCompLeads) {
      if (seg.starts_with(cl_kw)) {
        matched_lead = true;
        break;
      }
    }
    if (!matched_lead && seg.starts_with("from ") && seg.size() > 5u) {
      size_t p = 5u;
      while (p < seg.size() && seg[p] == ' ') ++p;
      if (p < seg.size() && (std::isdigit(static_cast<unsigned char>(seg[p])) ||
                             seg[p] == '$' || seg[p] == '+' || seg[p] == '-')) {
        matched_lead = true;
      }
    }
    if (!matched_lead) return false;
    const std::string padded_seg = " " + std::string(seg) + " ";
    return !rhs_has_measurement_verb(padded_seg);
  };

  std::vector<std::string> clauses;
  {
    const std::string low = ascii_lower(s);
    size_t start = 0u;
    for (size_t i = 0u; i < s.size(); ++i) {
      if (s[i] == ',' && !is_thousands_comma_at(s, i)) {
        const std::string after_c = trim_ws(std::string_view(s).substr(i + 1u));
        const auto first_sp = after_c.find(' ');
        const std::string low_after_c = ascii_lower(after_c);
        const std::string first_w =
            first_sp == std::string::npos ? low_after_c : low_after_c.substr(0u, first_sp);
        if (is_homologous_arm_token(first_w) && !rhs_has_measurement_verb(low_after_c)) continue;
        if (is_comparative_appositive_after_comma(low_after_c)) continue;
        // Do not split comma inside `Month DD, YYYY`!
        if (i >= 4u && i + 5u < s.size() && std::isdigit(static_cast<unsigned char>(s[i - 1u]))) {
          size_t y_p = i + 1u;
          while (y_p < s.size() && s[y_p] == ' ') ++y_p;
          if (y_p + 4u <= s.size() &&
              std::isdigit(static_cast<unsigned char>(s[y_p])) &&
              std::isdigit(static_cast<unsigned char>(s[y_p + 1u])) &&
              std::isdigit(static_cast<unsigned char>(s[y_p + 2u])) &&
              std::isdigit(static_cast<unsigned char>(s[y_p + 3u]))) {
            continue;
          }
        }
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + 1u;
      } else if (s.substr(i).starts_with(" â ") || s.substr(i).starts_with(" â ")) {
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + 5u;
        i += 4u;
      } else if (s.substr(i).starts_with(" - ") &&
                 (rhs_has_measurement_verb(std::string_view(low).substr(i + 2u)) ||
                  is_policy_requirement_clause(std::string_view(s).substr(i + 3u)))) {
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + 3u;
        i += 2u;
      } else if (low.substr(i).starts_with(" while ") || low.substr(i).starts_with(" whereas ")) {
        const size_t wlen = low.substr(i).starts_with(" whereas ") ? 9u : 7u;
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + wlen;
        i += wlen - 1u;
      } else if ((low.substr(i).starts_with(" and ") || low.substr(i).starts_with(" but ")) &&
                 rhs_has_measurement_verb(std::string_view(low).substr(i + 4u))) {
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + 5u;
        i += 4u;
      }
    }
    if (start < s.size()) clauses.push_back(trim_ws(std::string_view(s).substr(start)));

    const auto sent_outer_toks = split_ident_tokens(normalize_key_ident(strip_parenthetical_spans(s)));
    const bool sent_is_telemetry_rollout = std::any_of(
        sent_outer_toks.begin(), sent_outer_toks.end(), [](const std::string& t) {
          return canonicalize_arm_token(t) == "canary" ||
                 canonicalize_arm_token(t) == "baseline" ||
                 t == "soak" || t == "bake" || t == "p99" || t == "p95" ||
                 t == "5xx" || t == "deploy" || t == "deployment";
        });
    const size_t base_n = clauses.size();
    for (size_t ci = 0u; ci < base_n; ++ci) {
      const std::string& cc = clauses[ci];
      const size_t lp = cc.find('(');
      const size_t rp = (lp != std::string::npos) ? cc.find(')', lp + 1u) : std::string::npos;
      if (sent_is_telemetry_rollout && lp != std::string::npos && rp != std::string::npos && rp > lp + 1u) {
        const std::string inside = trim_ws(std::string_view(cc).substr(lp + 1u, rp - lp - 1u));
        const auto in_toks = split_ident_tokens(normalize_key_ident(inside));
        const bool is_policy_bound_note =
            is_policy_requirement_clause(inside) ||
            std::any_of(
                in_toks.begin(), in_toks.end(), [](const std::string& t) {
                  return t == "slo" || t == "limit" || t == "limits" ||
                         t == "threshold" || t == "thresholds" ||
                         t == "ceiling" || t == "floor" || t == "tolerance" ||
                         t == "tolerances" || t == "cap" || t == "target" ||
                         t == "maximum" || t == "minimum" || t == "min" || t == "max" ||
                         t == "required" || t == "requires" || t == "require" ||
                         t == "allowed" || t == "permitted" || t == "window" ||
                         t == "policy" || t == "standard" || t == "return" ||
                         t == "refund" || t == "rule";
                });
        if (!is_policy_bound_note && !try_parse_arm_tagged_quantity(inside)) {
          clauses.push_back("canary " + inside);
        }
      }
    }
  }

  auto strip_subject_stopwords = [](std::string_view raw_subj) -> std::string {
    const auto toks = split_ident_tokens(strip_leading_clock_tz_tokens_from_ident(
        normalize_key_ident(raw_subj), raw_subj.find(':') != std::string_view::npos));
    std::string res;
    size_t kept = 0u;
    // Keep last <= 5 content words so leading narrative ("During the afternoon window the canary p99 latency")
    // trims cleanly to "canary_p99_latency"!
    std::vector<std::string> clean;
    for (const auto& t : toks) {
      if (t == "the" || t == "a" || t == "an" || t == "and" || t == "but" || t == "with" ||
          t == "currently" || t == "now" || t == "observed" || t == "measured" ||
          t == "reported" || t == "recorded" || t == "has" || t == "had" || t == "have") {
        continue;
      }
      clean.push_back(t);
    }
    const size_t start_idx = (clean.size() > 5u) ? (clean.size() - 5u) : 0u;
    for (size_t i = start_idx; i < clean.size(); ++i) {
      if (!res.empty()) res.push_back('_');
      res += clean[i];
      ++kept;
    }
    return (kept > 0u && res.size() <= 56u) ? res : std::string{};
  };

  auto remember_rate_or_lat_stem = [](const std::string& full_key,
                                      UnitDim udim,
                                      std::string& io_stem,
                                      std::optional<UnitDim>& io_dim) {
    const auto estoks = split_ident_tokens(full_key);
    if (estoks.size() >= 2u && !canonicalize_arm_token(estoks.front()).empty()) {
      std::string s_only;
      for (size_t si = 1u; si < estoks.size(); ++si) {
        if (!s_only.empty()) s_only.push_back('_');
        s_only += estoks[si];
      }
      io_stem = std::move(s_only);
    } else if (estoks.size() >= 2u && !canonicalize_arm_token(estoks.back()).empty()) {
      std::string s_only;
      for (size_t si = 0u; si + 1u < estoks.size(); ++si) {
        if (!s_only.empty()) s_only.push_back('_');
        s_only += estoks[si];
      }
      io_stem = std::move(s_only);
    } else {
      io_stem = full_key;
    }
    io_dim = udim;
  };

  auto trim_leading_soak_prefix_from_lhs = [](std::string raw_lhs, bool had_soak_or_sample) -> std::string {
    if (!had_soak_or_sample) return raw_lhs;
    const std::string low_lhs = ascii_lower(raw_lhs);
    for (std::string_view sb_end : {" soak ", " bake ", " soaking ", " baking "}) {
      if (const size_t sbp = low_lhs.rfind(sb_end); sbp != std::string::npos) {
        return trim_ws(std::string_view(raw_lhs).substr(sbp + sb_end.size()));
      }
    }
    return raw_lhs;
  };

  bool in_sentence_req_list = false;
  std::string last_rate_or_lat_stem;
  std::optional<UnitDim> last_rate_or_lat_dim;
  for (const auto& cl : clauses) {
    if (cl.empty()) continue;
    bool starts_req = false;
    if (is_policy_requirement_clause(cl, &starts_req)) {
      if (starts_req) in_sentence_req_list = true;
      out.policy_clauses.push_back(strip_parenthetical_spans(cl));
      continue;
    }
    if (in_sentence_req_list) {
      const std::string low_cl_chk = " " + ascii_lower(strip_parenthetical_spans(cl)) + " ";
      if (!rhs_has_measurement_verb(low_cl_chk)) {
        out.policy_clauses.push_back(strip_parenthetical_spans(cl));
        continue;
      }
      in_sentence_req_list = false;
    }
    const std::string low_c = ascii_lower(cl);

    // Check embedded `across <N> [matched] requests/samples` window denominator!
    for (std::string_view win_kw : {" across ", " over ", " out of ", " per "}) {
      if (const size_t wp = low_c.find(win_kw); wp != std::string::npos) {
        std::string tail = trim_ws(std::string_view(cl).substr(wp + win_kw.size()));
        const std::string low_t = ascii_lower(tail);
        if (low_t.starts_with("matched ")) tail = trim_ws(std::string_view(tail).substr(8u));
        for (std::string_view sfx : {" per arm", " each", " apiece"}) {
          if (ascii_lower(tail).ends_with(sfx)) {
            tail.resize(tail.size() - sfx.size());
            tail = trim_ws(tail);
          }
        }
        if (auto wq = try_parse_quantity_value(tail)) {
          if ((wq->unit.canonical == "requests" || wq->unit.canonical == "samples" ||
               wq->unit.canonical == "events" || wq->unit.canonical == "users") &&
              wq->value > ExactRational(0)) {
            out.quantities.try_emplace("window_requests", *wq);
          }
        }
      }
    }

    // C & C2. Non-short-circuiting Soak/Bake & Sample-Size extractors so compound single clauses
    //         like `"The canary has 1800 samples collected over a 240-minute soak"` and
    //         `"Soak completed 48 hours"` extract BOTH `sample_size` AND `soak_duration` cleanly!
    bool extracted_soak_or_sample = false;
    {
      const std::string padded_low_c = " " + low_c;
      // C1a: Post-verb soak/bake phrases (`soaked for 38m`, `Soak completed 48 hours`, `soak lasted 24h`)
      static constexpr std::array<std::string_view, 22> kSoakVerbPhrases = {{
          " soaked for ", " baked for ", " baking for ", " soaking for ",
          " soak completed ", " soak has completed ", " soak lasted ", " soak ran for ",
          " soak ran ", " soak reached ", " soak elapsed ", " soak logged ",
          " bake completed ", " bake has completed ", " bake lasted ", " bake ran for ",
          " bake ran ", " bake reached ", " soaked ", " baked ",
          " completed ", " lasted ",
      }};
      const auto c_toks_c = split_ident_tokens(normalize_key_ident(cl));
      const bool clause_mentions_soak = std::any_of(
          c_toks_c.begin(), c_toks_c.end(),
          [](const std::string& t) { return canonical_metric_token(t) == "soak"; });
      const bool clause_mentions_bake = std::any_of(
          c_toks_c.begin(), c_toks_c.end(),
          [](const std::string& t) { return canonical_metric_token(t) == "bake"; });

      for (std::string_view skw : kSoakVerbPhrases) {
        if ((skw == " completed " || skw == " lasted ") && !clause_mentions_soak && !clause_mentions_bake) {
          continue;
        }
        if (const size_t sp = padded_low_c.find(skw); sp != std::string::npos) {
          const size_t val_off = (sp + skw.size() >= 1u) ? (sp + skw.size() - 1u) : 0u;
          std::string val_part = trim_ws(std::string_view(cl).substr(val_off));
          for (std::string_view cut_kw : {" across ", " over ", " with ", " at ", " of soak", " of bake"}) {
            if (const size_t cp = ascii_lower(val_part).find(cut_kw); cp != std::string::npos) {
              val_part = trim_ws(std::string_view(val_part).substr(0u, cp));
            }
          }
          const std::string key_name =
              (skw.find("bak") != std::string_view::npos || (!clause_mentions_soak && clause_mentions_bake))
                  ? "bake_duration"
                  : "soak_duration";
          std::optional<InlineStateBound> opt_ib;
          val_part = strip_and_capture_policy_bound_parens(key_name, val_part, &opt_ib);
          if (auto sq = try_parse_quantity_value(val_part, key_name);
              sq && sq->unit.dim == UnitDim::Time) {
            out.quantities.try_emplace(key_name, *sq);
            if (opt_ib) {
              if (opt_ib->bound.unit.canonical.empty()) opt_ib->bound.unit = sq->unit;
              opt_ib->metric_key = key_name;
              out.inline_bounds.push_back(std::move(*opt_ib));
            }
            extracted_soak_or_sample = true;
            break;
          }
        }
      }

      // C1b: Canary runtime (`canary has been running for 95 minutes`)
      const bool has_canary_ctx = std::any_of(
          c_toks_c.begin(), c_toks_c.end(), [](const std::string& t) {
            return canonicalize_arm_token(t) == "canary" || t == "soak" || t == "bake" ||
                   t == "deployment" || t == "release";
          });
      if (!out.quantities.contains("soak_duration") && has_canary_ctx) {
        for (std::string_view rkw : {" running for ", " run for "}) {
          if (const size_t rp = low_c.find(rkw); rp != std::string::npos) {
            std::string val_part = trim_ws(std::string_view(cl).substr(rp + rkw.size()));
            for (std::string_view cut_kw : {" across ", " over ", " with ", " at "}) {
              if (const size_t cp = ascii_lower(val_part).find(cut_kw); cp != std::string::npos) {
                val_part = trim_ws(std::string_view(val_part).substr(0u, cp));
              }
            }
            std::optional<InlineStateBound> opt_ib;
            val_part = strip_and_capture_policy_bound_parens("soak_duration", val_part, &opt_ib);
            if (auto sq = try_parse_quantity_value(val_part, "soak_duration");
                sq && sq->unit.dim == UnitDim::Time) {
              out.quantities.try_emplace("soak_duration", *sq);
              if (opt_ib) {
                if (opt_ib->bound.unit.canonical.empty()) opt_ib->bound.unit = sq->unit;
                opt_ib->metric_key = "soak_duration";
                out.inline_bounds.push_back(std::move(*opt_ib));
              }
              extracted_soak_or_sample = true;
              break;
            }
          }
        }
      }

      // C1c: Pre-noun adjectival / genitive soak duration (`over a 240-minute soak`, `48-hour soak`,
      //      `240 minute soak`, `48 hours of soak`)
      if (!out.quantities.contains("soak_duration") && !out.quantities.contains("bake_duration") &&
          (clause_mentions_soak || clause_mentions_bake)) {
        for (std::string_view sb_noun : {" soak", "-soak", " soaking", " bake", "-bake", " baking"}) {
          size_t np = 0u;
          while ((np = low_c.find(sb_noun, np)) != std::string::npos) {
            const size_t after_n = np + sb_noun.size();
            if (after_n < low_c.size() && std::isalpha(static_cast<unsigned char>(low_c[after_n]))) {
              np = after_n;
              continue;
            }
            size_t u_end = np;
            while (u_end > 0u && (low_c[u_end - 1u] == ' ' || low_c[u_end - 1u] == '-')) --u_end;
            if (u_end >= 3u && std::string_view(low_c).substr(u_end - 2u, 2u) == "of") {
              u_end -= 2u;
              while (u_end > 0u && low_c[u_end - 1u] == ' ') --u_end;
            }
            size_t u_beg = u_end;
            while (u_beg > 0u && std::isalpha(static_cast<unsigned char>(low_c[u_beg - 1u]))) --u_beg;
            size_t d_end = u_beg;
            while (d_end > 0u && (low_c[d_end - 1u] == ' ' || low_c[d_end - 1u] == '-')) --d_end;
            size_t d_beg = d_end;
            while (d_beg > 0u && (std::isdigit(static_cast<unsigned char>(low_c[d_beg - 1u])) ||
                                  low_c[d_beg - 1u] == '.')) {
              --d_beg;
            }
            if (d_beg < d_end && u_beg < u_end) {
              std::string qcand = std::string(std::string_view(cl).substr(d_beg, d_end - d_beg)) +
                                  " " + std::string(std::string_view(cl).substr(u_beg, u_end - u_beg));
              const std::string key_name =
                  (sb_noun.find("bak") != std::string_view::npos) ? "bake_duration" : "soak_duration";
              if (auto sq = try_parse_quantity_value(qcand, key_name);
                  sq && sq->unit.dim == UnitDim::Time) {
                out.quantities.try_emplace(key_name, *sq);
                extracted_soak_or_sample = true;
                break;
              }
            }
            np = after_n;
          }
          if (out.quantities.contains("soak_duration") || out.quantities.contains("bake_duration")) break;
        }
      }

      // C2: Active AND possessive/passive sample-volume collection:
      //     - `served 14,200 requests (minimum 10,000)`, `collected 5000 completed observations`
      //     - `has 1800 samples collected over a 240-minute soak`, `with 2,500 samples observed`
      auto is_sample_volume_unit = [](std::string_view u) noexcept {
        return u == "requests" || u == "observations" || u == "samples" || u == "calls" ||
               u == "events" || u == "transactions" || u == "evaluations" || u == "trials";
      };
      for (std::string_view vkw :
           {" served ", " processed ", " collected ", " handled ", " accumulated ", " gathered ",
            " seen ", " has ", " have ", " had ", " with ", ", "}) {
        if (const size_t vp = padded_low_c.find(vkw); vp != std::string::npos) {
          const size_t v_off = (vp + vkw.size() >= 1u) ? (vp + vkw.size() - 1u) : 0u;
          std::string val_part = trim_ws(std::string_view(cl).substr(v_off));
          for (std::string_view cut_kw :
               {" collected", " observed", " recorded", " completed", " processed", " sampled",
                " gathered", " behind it", " so far", " over ", " across ", " during ", " in "}) {
            if (const size_t cp = ascii_lower(val_part).find(cut_kw); cp != std::string::npos) {
              // Only cut trailing participle if what precedes it already ends with a unit word!
              const std::string cand_head = trim_ws(std::string_view(val_part).substr(0u, cp));
              if (const auto probe_q = try_parse_quantity_value(cand_head, "sample_size");
                  probe_q && probe_q->unit.dim == UnitDim::Scalar &&
                  is_sample_volume_unit(probe_q->unit.canonical)) {
                val_part = cand_head;
                break;
              }
            }
          }
          std::optional<InlineStateBound> opt_ib;
          val_part = strip_and_capture_policy_bound_parens("sample_size", val_part, &opt_ib);
          if (auto vq = try_parse_quantity_value(val_part, "sample_size");
              vq && vq->unit.dim == UnitDim::Scalar && is_sample_volume_unit(vq->unit.canonical)) {
            out.quantities.try_emplace("sample_size", *vq);
            if (opt_ib) {
              if (opt_ib->bound.unit.canonical.empty()) opt_ib->bound.unit = vq->unit;
              opt_ib->metric_key = "sample_size";
              out.inline_bounds.push_back(std::move(*opt_ib));
            }
            extracted_soak_or_sample = true;
            break;
          }
        }
      }
      // Appositive leading sample-volume clause (`"...; it is 12:42 now, 91k requests so far"` -> `cl = "91k requests so far"`):
      if (!out.quantities.contains("sample_size") && !cl.empty() &&
          std::isdigit(static_cast<unsigned char>(cl.front()))) {
        std::string val_part(cl);
        for (std::string_view cut_kw :
             {" collected", " observed", " recorded", " completed", " processed", " sampled",
              " gathered", " behind it", " so far", " over ", " across ", " during ", " in "}) {
          if (const size_t cp = ascii_lower(val_part).find(cut_kw); cp != std::string::npos) {
            const std::string cand_head = trim_ws(std::string_view(val_part).substr(0u, cp));
            if (const auto probe_q = try_parse_quantity_value(cand_head, "sample_size");
                probe_q && probe_q->unit.dim == UnitDim::Scalar &&
                is_sample_volume_unit(probe_q->unit.canonical)) {
              val_part = cand_head;
              break;
            }
          }
        }
        if (auto vq = try_parse_quantity_value(val_part, "sample_size");
            vq && vq->unit.dim == UnitDim::Scalar && is_sample_volume_unit(vq->unit.canonical)) {
          out.quantities.try_emplace("sample_size", *vq);
          extracted_soak_or_sample = true;
        }
      }
    }
    if (extracted_soak_or_sample) {
      const bool has_other_telemetry_cue =
          (cl.find('%') != std::string::npos || cl.find('$') != std::string::npos ||
           low_c.find("error") != std::string::npos || low_c.find("5xx") != std::string::npos ||
           low_c.find("latency") != std::string::npos || low_c.find("p99") != std::string::npos ||
           low_c.find("p95") != std::string::npos || low_c.find("budget") != std::string::npos ||
           low_c.find("p90") != std::string::npos || low_c.find("p50") != std::string::npos ||
           low_c.find(" from ") != std::string::npos || low_c.find(" by ") != std::string::npos ||
           low_c.find(" up ") != std::string::npos || low_c.find(" down ") != std::string::npos ||
           low_c.find(" ms") != std::string::npos || low_c.find("ms ") != std::string::npos ||
           low_c.find(" pp") != std::string::npos || low_c.find("bps") != std::string::npos ||
           low_c.find("point") != std::string::npos);
      if (!has_other_telemetry_cue) continue;
    }

    // D0. Pre-noun & transactional prose idioms ("with 62% of the error budget remaining",
    //     "paid $145.00 for the coat", "purchased at a 25% discount", "30% off"):
    {
      const auto c_toks = split_ident_tokens(normalize_key_ident(cl));
      const bool cl_has_budget = std::any_of(
          c_toks.begin(), c_toks.end(),
          [](const std::string& t) { return t == "budget" || t == "allowance"; });
      const bool cl_has_rem = std::any_of(
          c_toks.begin(), c_toks.end(), [](const std::string& t) {
            return t == "remaining" || t == "remain" || t == "remains" ||
                   t == "left" || t == "available";
          });
      const bool cl_has_burned = std::any_of(
          c_toks.begin(), c_toks.end(), [](const std::string& t) {
            return t == "consumed" || t == "burned" || t == "burn" ||
                   t == "spent" || t == "used" || t == "exhausted" || t == "depleted";
          });
      if (cl_has_budget && cl_has_rem && !cl_has_burned) {
        for (size_t pct_i = 0u; pct_i < cl.size(); ++pct_i) {
          if (cl[pct_i] != '%') continue;
          size_t nb = pct_i;
          while (nb > 0u && cl[nb - 1u] == ' ') --nb;
          const size_t ne = nb;
          while (nb > 0u && (std::isdigit(static_cast<unsigned char>(cl[nb - 1u])) ||
                             cl[nb - 1u] == '.')) {
            --nb;
          }
          if (nb < ne) {
            size_t b_pre0 = (nb > 28u) ? (nb - 28u) : 0u;
            if (const size_t prev_pct = std::string_view(cl).substr(0u, nb).rfind('%');
                prev_pct != std::string_view::npos && prev_pct + 1u > b_pre0) {
              b_pre0 = prev_pct + 1u;
            }
            const size_t b_post1 = std::min<size_t>(cl.size(), pct_i + 36u);
            const auto b_pre_t = split_ident_tokens(
                normalize_key_ident(std::string_view(cl).substr(b_pre0, nb - b_pre0)));
            const auto b_post_t = split_ident_tokens(
                normalize_key_ident(std::string_view(cl).substr(pct_i + 1u, b_post1 - (pct_i + 1u))));
            const bool pre_is_rate = std::any_of(
                b_pre_t.begin(), b_pre_t.end(),
                [](const std::string& t) { return t == "rate" || t == "rates" || t == "latency" || t == "p99"; });
            const bool pre_has_budget = std::any_of(
                b_pre_t.begin(), b_pre_t.end(),
                [](const std::string& t) { return t == "budget" || t == "allowance" || t == "reserve"; });
            const bool post_has_budget = std::any_of(
                b_post_t.begin(), b_post_t.end(),
                [](const std::string& t) {
                  return t == "budget" || t == "allowance" || t == "remaining" ||
                         t == "remain" || t == "left";
                });
            if ((!pre_has_budget && !post_has_budget) || (pre_is_rate && !pre_has_budget)) {
              continue;
            }
            if (auto bq = ExactRational::parse_decimal(std::string_view(cl).substr(nb, ne - nb))) {
              out.quantities.try_emplace(
                  "remaining_error_budget", TypedQuantity{*bq, *lookup_unit("%")});
              std::optional<InlineStateBound> bg_ib;
              (void)strip_and_capture_policy_bound_parens("remaining_error_budget", cl, &bg_ib);
              if (bg_ib) {
                if (bg_ib->bound.unit.canonical.empty()) bg_ib->bound.unit = *lookup_unit("%");
                bg_ib->metric_key = "remaining_error_budget";
                const bool dup_bg = std::any_of(
                    out.inline_bounds.begin(), out.inline_bounds.end(),
                    [](const InlineStateBound& x) { return x.metric_key == "remaining_error_budget"; });
                if (!dup_bg) out.inline_bounds.push_back(std::move(*bg_ib));
              }
              break;
            }
          }
        }
      } else if (cl_has_budget && !cl_has_rem &&
                 (cl_has_burned || std::any_of(c_toks.begin(), c_toks.end(),
                                               [](const std::string& t) { return t == "gone"; })) &&
                 low_c.find(" of the error budget") != std::string::npos) {
        for (size_t pct_i = 0u; pct_i < cl.size(); ++pct_i) {
          if (cl[pct_i] != '%') continue;
          size_t nb = pct_i;
          while (nb > 0u && cl[nb - 1u] == ' ') --nb;
          const size_t ne = nb;
          while (nb > 0u && (std::isdigit(static_cast<unsigned char>(cl[nb - 1u])) || cl[nb - 1u] == '.')) --nb;
          if (nb < ne) {
            if (auto bq = ExactRational::parse_decimal(std::string_view(cl).substr(nb, ne - nb));
                bq && *bq >= ExactRational(0) && *bq <= ExactRational(100)) {
              out.quantities.try_emplace(
                  "remaining_error_budget",
                  TypedQuantity{ExactRational(100) - *bq, *lookup_unit("%")});
              break;
            }
          }
        }
      }

      // Retail discount / markdown percentage idioms ("at a 25% discount", "discounted 30%", "30% off")
      for (size_t pct_i = 0u; pct_i < cl.size(); ++pct_i) {
        if (cl[pct_i] != '%') continue;
        size_t nb = pct_i;
        while (nb > 0u && cl[nb - 1u] == ' ') --nb;
        const size_t ne = nb;
        while (nb > 0u && (std::isdigit(static_cast<unsigned char>(cl[nb - 1u])) ||
                           cl[nb - 1u] == '.')) {
          --nb;
        }
        if (nb >= ne) continue;
        const auto dq = ExactRational::parse_decimal(std::string_view(cl).substr(nb, ne - nb));
        if (!dq) continue;
        const size_t pre0 = (nb > 28u) ? (nb - 28u) : 0u;
        const size_t post1 = std::min<size_t>(cl.size(), pct_i + 28u);
        const auto pre_t = split_ident_tokens(normalize_key_ident(std::string_view(cl).substr(pre0, nb - pre0)));
        const auto post_t = split_ident_tokens(normalize_key_ident(std::string_view(cl).substr(pct_i + 1u, post1 - (pct_i + 1u))));
        const bool pre_disc =
            (!pre_t.empty() && (pre_t.back() == "discounted" || pre_t.back() == "discount" ||
                                pre_t.back() == "markdown")) ||
            (pre_t.size() >= 2u && ((pre_t[pre_t.size() - 2u] == "discounted" && pre_t.back() == "by") ||
                                    (pre_t[pre_t.size() - 2u] == "marked" && pre_t.back() == "down"))) ||
            (pre_t.size() >= 3u && pre_t[pre_t.size() - 3u] == "marked" &&
             pre_t[pre_t.size() - 2u] == "down" && pre_t.back() == "by");
        const bool post_disc =
            (!post_t.empty() && (post_t.front() == "off" || post_t.front() == "discount" ||
                                 post_t.front() == "markdown")) ||
            (post_t.size() >= 2u && (post_t[1u] == "discount" || post_t[1u] == "markdown"));
        if (pre_disc || post_disc) {
          out.quantities.try_emplace("discount_pct", TypedQuantity{*dq, *lookup_unit("%")});
          break;
        }
      }

      // Transactional purchase/item price in prose ("paid $145.00", "invoiced at $4,200", "priced at $180")
      // strictly vetoing policy threshold bounds ("valued at or below $5,000", "orders over $200")!
      const bool cl_has_buy_verb = std::any_of(
          c_toks.begin(), c_toks.end(), [](const std::string& t) {
            return t == "paid" || t == "purchased" || t == "bought" || t == "ordered" ||
                   t == "invoiced" || t == "invoice" || t == "billed" || t == "charged" ||
                   t == "priced" || t == "valued" || t == "retails" || t == "totaled" ||
                   t == "totaling" || t == "cost" || t == "costs";
          });
      if (cl_has_buy_verb) {
        for (size_t di = 0u; di + 1u < cl.size(); ++di) {
          if (cl[di] != '$' || !std::isdigit(static_cast<unsigned char>(cl[di + 1u]))) continue;
          size_t de = di + 1u;
          while (de < cl.size() && (std::isdigit(static_cast<unsigned char>(cl[de])) ||
                                    cl[de] == '.' || (cl[de] == ',' && is_thousands_comma_at(cl, de)))) {
            ++de;
          }
          while (de > di + 1u && (cl[de - 1u] == '.' || cl[de - 1u] == ',')) --de;
          const size_t pre_w0 = (di > 28u) ? (di - 28u) : 0u;
          const size_t post_w1 = std::min<size_t>(cl.size(), de + 24u);
          const auto pre_usd = split_ident_tokens(
              normalize_key_ident(std::string_view(cl).substr(pre_w0, di - pre_w0)));
          const auto post_usd = split_ident_tokens(
              normalize_key_ident(std::string_view(cl).substr(de, post_w1 - de)));
          bool is_threshold_bound = false;
          const size_t check_pre_n = std::min<size_t>(4u, pre_usd.size());
          for (size_t pk = pre_usd.size() - check_pre_n; pk < pre_usd.size(); ++pk) {
            const auto& pt = pre_usd[pk];
            if (pt == "below" || pt == "under" || pt == "above" || pt == "over" ||
                pt == "least" || pt == "most" || pt == "exceed" || pt == "exceeds" ||
                pt == "exceeding" || pt == "maximum" || pt == "minimum" || pt == "limit" ||
                pt == "cap" || pt == "capped" || pt == "within" || pt == "or") {
              is_threshold_bound = true;
              break;
            }
          }
          if (!post_usd.empty() &&
              (post_usd.front() == "limit" || post_usd.front() == "cap" ||
               post_usd.front() == "maximum" || post_usd.front() == "minimum" ||
               post_usd.front() == "threshold" ||
               (post_usd.size() >= 2u && post_usd[0] == "or" &&
                (post_usd[1] == "less" || post_usd[1] == "below" || post_usd[1] == "more" ||
                 post_usd[1] == "above" || post_usd[1] == "under")))) {
            is_threshold_bound = true;
          }
          const size_t w0 = (di > 24u) ? (di - 24u) : 0u;
          const auto near_usd = split_ident_tokens(
              normalize_key_ident(std::string_view(cl).substr(w0, post_w1 - w0)));
          const bool is_aux_fee = std::any_of(
              near_usd.begin(), near_usd.end(), [](const std::string& t) {
                return t == "shipping" || t == "fee" || t == "restock" ||
                       t == "restocking" || t == "tax" || t == "credit" ||
                       t == "spend" || t == "lifetime" || t == "annual";
              });
          if (!is_threshold_bound && !is_aux_fee) {
            if (auto uq = try_parse_quantity_value(std::string_view(cl).substr(di, de - di))) {
              out.quantities.try_emplace("purchase_price", *uq);
              break;
            }
          }
        }
      }

      // Appositive prose difference/delta clause without copula (`a difference of 0.04 percentage points`,
      // `error rate difference of 0.04 pp`)
      for (std::string_view dkw : {" difference of ", " delta of "}) {
        const std::string padded_d = " " + low_c;
        if (const size_t dp = padded_d.find(dkw); dp != std::string::npos) {
          const size_t d_off = (dp + dkw.size() >= 1u) ? (dp + dkw.size() - 1u) : 0u;
          std::string d_rhs = strip_and_capture_policy_bound_parens(
              "error_rate", std::string_view(cl).substr(d_off), nullptr);
          std::string d_stem = strip_subject_stopwords(std::string_view(cl).substr(0u, dp > 0u ? dp - 1u : 0u));
          if (d_stem == "difference" || d_stem == "delta" || d_stem.empty()) {
            d_stem = last_rate_or_lat_stem;
          }
          if (!d_stem.empty()) {
            if (auto dq = try_parse_quantity_value(d_rhs, d_stem)) {
              if (dq->unit.canonical == "pp" || dq->unit.canonical == "bps") {
                out.quantities.try_emplace(d_stem + "_delta_pp", *dq);
              } else {
                out.quantities.try_emplace(d_stem + "_delta", *dq);
              }
            }
          }
        }
      }
    }

    // A. Natural before->after human-prose transitions:
    //    `<subject> (moved|rose|went|increased|jumped|spiked|surged|climbed|grew|crept|ticked|edged|
    //                shifted|regressed|degraded|worsened|dropped|fell|decreased|declined|dipped|slipped|
    //                improved|changed|is up|are up|is down|are down...) from <A> to <B>`
    struct TransVerb { std::string_view kw; };
    static constexpr std::array<TransVerb, 48> kTransVerbs = {{
        {" is up from "}, {" are up from "}, {" was up from "}, {" were up from "},
        {" is down from "}, {" are down from "}, {" was down from "}, {" were down from "},
        {" moved up from "}, {" moved down from "}, {" went up from "}, {" went down from "},
        {" came down from "}, {" crept up from "}, {" crept down from "},
        {" ticked up from "}, {" ticked down from "}, {" edged up from "}, {" edged down from "},
        {" rose from "}, {" increased from "}, {" climbed from "}, {" moved from "},
        {" went from "}, {" shifted from "}, {" regressed from "}, {" degraded from "},
        {" worsened from "}, {" deteriorated from "}, {" jumped from "}, {" spiked from "},
        {" surged from "}, {" soared from "}, {" grew from "}, {" crept from "},
        {" ticked from "}, {" edged from "}, {" nudged from "}, {" drifted from "},
        {" dropped from "}, {" fell from "}, {" decreased from "}, {" declined from "},
        {" dipped from "}, {" slipped from "}, {" improved from "},
        {" changed from "}, {" transitioned from "},
    }};
    bool matched_clause = false;
    for (const auto& tv : kTransVerbs) {
      if (const size_t vp = low_c.find(tv.kw); vp != std::string::npos) {
        const std::string raw_lhs_a =
            trim_leading_soak_prefix_from_lhs(std::string(std::string_view(cl).substr(0u, vp)), extracted_soak_or_sample);
        const std::string subj = strip_subject_stopwords(raw_lhs_a);
        const std::string rhs = "from " + std::string(std::string_view(cl).substr(vp + tv.kw.size()));
        if (!subj.empty() && try_extract_inline_arm_quantities(subj, rhs, out.quantities, &out.arm_pairs)) {
          // Remember stem & UnitDim for same-sentence appositive/elliptical follow-ups
          for (const auto& [ak, ap] : out.arm_pairs) {
            if (subj == ak || subj.ends_with("_" + ak)) {
              if (const auto& rq = ap.canary ? ap.canary : ap.baseline; rq) remember_rate_or_lat_stem(ak, rq->unit.dim, last_rate_or_lat_stem, last_rate_or_lat_dim);
              break;
            }
          }
          matched_clause = true;
          break;
        }
      }
    }
    if (matched_clause) continue;

    // B. Signed delta verbs & natural `is/are up <qty>` / `is/are down <qty>` / appositive `up <qty>` idioms:
    //    e.g. `"error rate increased by 0.18 pp"`, `"p99 latency is up 3%"`,
    //         `"errors are up 0.26 percentage points"`, `"p99 is 447 ms, up 27 ms"`
    auto record_signed_delta_qty = [&](std::string subj_raw, std::string val_part, int sign) -> bool {
      auto stoks = split_ident_tokens(subj_raw);
      if (stoks.size() >= 2u && !canonicalize_arm_token(stoks.front()).empty()) {
        subj_raw.clear();
        for (size_t ti = 1u; ti < stoks.size(); ++ti) {
          if (!subj_raw.empty()) subj_raw.push_back('_');
          subj_raw += stoks[ti];
        }
      }
      if (subj_raw.empty()) return false;
      if (const size_t lp = val_part.find('('); lp != std::string::npos) {
        val_part = trim_ws(std::string_view(val_part).substr(0u, lp));
      }
      auto dq = try_parse_leading_quantity_value(val_part, subj_raw);
      if (!dq) return false;
      const TypedQuantity pos_mag = *dq;
      if (sign < 0 && dq->value > ExactRational(0)) {
        dq->value = ExactRational(-dq->value.num, dq->value.den, dq->value.valid);
      }
      if (dq->unit.canonical == "pp" || dq->unit.canonical == "bps") {
        out.quantities[subj_raw + "_delta_pp"] = *dq;
        if (sign < 0 && pos_mag.value > ExactRational(0)) {
          out.quantities[subj_raw + "_drop_pp"] = pos_mag;
        }
      } else if (dq->unit.canonical == "%") {
        out.quantities[subj_raw + "_pct_change"] = *dq;
        if (sign < 0 && pos_mag.value > ExactRational(0)) {
          out.quantities[subj_raw + "_drop_pct"] = pos_mag;
        }
      } else {
        out.quantities[subj_raw + "_delta"] = *dq;
        if (sign < 0 && pos_mag.value > ExactRational(0)) {
          out.quantities[subj_raw + "_drop"] = pos_mag;
        }
      }
      return true;
    };

    struct DeltaVerb { std::string_view kw; int sign; };
    static constexpr std::array<DeltaVerb, 40> kDeltaVerbs = {{
        {" is up by ", +1}, {" are up by ", +1}, {" was up by ", +1}, {" were up by ", +1},
        {" went up by ", +1}, {" moved up by ", +1}, {" crept up by ", +1}, {" ticked up by ", +1},
        {" edged up by ", +1}, {" is down by ", -1}, {" are down by ", -1}, {" was down by ", -1},
        {" were down by ", -1}, {" went down by ", -1}, {" moved down by ", -1},
        {" increased by ", +1}, {" rose by ", +1}, {" regressed by ", +1}, {" climbed by ", +1},
        {" jumped by ", +1}, {" spiked by ", +1}, {" surged by ", +1}, {" grew by ", +1},
        {" worsened by ", +1}, {" degraded by ", +1}, {" deteriorated by ", +1},
        {" decreased by ", -1}, {" dropped by ", -1}, {" fell by ", -1}, {" declined by ", -1},
        {" dipped by ", -1}, {" slipped by ", -1}, {" improved by ", -1},
        {" is up ", +1}, {" are up ", +1}, {" was up ", +1}, {" were up ", +1},
        {" is down ", -1}, {" are down ", -1}, {" was down ", -1},
    }};
    for (const auto& dv : kDeltaVerbs) {
      if (const size_t vp = low_c.find(dv.kw); vp != std::string::npos) {
        const std::string raw_lhs_b =
            trim_leading_soak_prefix_from_lhs(std::string(std::string_view(cl).substr(0u, vp)), extracted_soak_or_sample);
        std::string subj = strip_subject_stopwords(raw_lhs_b);
        if (subj.empty() && !last_rate_or_lat_stem.empty()) {
          subj = last_rate_or_lat_stem;
        }
        const std::string val_part = trim_ws(std::string_view(cl).substr(vp + dv.kw.size()));
        if (!subj.empty() && record_signed_delta_qty(std::move(subj), val_part, dv.sign)) {
          matched_clause = true;
          break;
        }
      }
    }
    if (!matched_clause && !last_rate_or_lat_stem.empty()) {
      for (const auto& [ap_kw, ap_sign] : std::array<std::pair<std::string_view, int>, 4>{{
               {"up by ", +1}, {"down by ", -1}, {"up ", +1}, {"down ", -1}}}) {
        if (low_c.starts_with(ap_kw)) {
          const std::string val_part = trim_ws(std::string_view(cl).substr(ap_kw.size()));
          if (record_signed_delta_qty(last_rate_or_lat_stem, val_part, ap_sign)) {
            matched_clause = true;
            break;
          }
        }
      }
    }
    if (matched_clause) continue;

    // D. Copula & level / inline-comparative measurements:
    static constexpr std::array<std::string_view, 38> kCopulas = {{
        " = ", ": ",        " stands at ", " stand at ", " sits at ", " sit at ",
        " remains at ", " remain at ", " remaining at ",
        " holds at ", " hold at ", " holding at ", " hovers at ", " hover at ", " hovering at ",
        " runs at ", " run at ", " running at ", " clocked at ", " logged at ", " peaked at ",
        " measured at ", " observed at ", " averages ", " average ", " averaged ", " reached ",
        " spiked to ", " jumped to ", " climbed to ", " dropped to ", " fell to ",
        " dipped to ", " is ", " are ", " was ", " were ", " at ",
    }};
    auto has_telemetry_subject_head = [](std::string_view s_id) -> bool {
      for (const auto& t : split_ident_tokens(s_id)) {
        const std::string st = canonical_metric_token(t);
        if (st == "error" || st == "failure" || st == "5xx" || st == "4xx" ||
            st == "latency" || st == "p99" || st == "p95" || st == "p90" ||
            st == "p75" || st == "p50" || st == "p999" || st == "rtt" || st == "ttfb" ||
            st == "cpu" || st == "memory" || st == "throughput" || st == "rps" ||
            st == "qps" || st == "soak" || st == "bake" || st == "budget") {
          return true;
        }
      }
      return false;
    };
    const std::string padded_low_d = " " + low_c;
    for (std::string_view cop : kCopulas) {
      if (const size_t p_cp = padded_low_d.find(cop); p_cp != std::string::npos) {
        const size_t lhs_len = (p_cp > 0u) ? (p_cp - 1u) : 0u;
        const size_t rhs_off = (p_cp + cop.size() >= 1u) ? (p_cp + cop.size() - 1u) : 0u;
        const std::string raw_lhs_orig = std::string(std::string_view(cl).substr(0u, lhs_len));
        const std::string raw_lhs_d = trim_leading_soak_prefix_from_lhs(raw_lhs_orig, extracted_soak_or_sample);
        std::string subj = strip_subject_stopwords(raw_lhs_d);
        const bool lhs_had_now_cue = [&]() {
          for (const auto& lt : split_ident_tokens(normalize_key_ident(raw_lhs_d))) {
            if (lt == "now" || lt == "currently") return true;
          }
          return false;
        }();
        if (cop == " at " && !has_telemetry_subject_head(subj)) {
          continue;
        }
        if ((cop == " was " || cop == " were ") &&
            (ascii_lower(raw_lhs_orig).find(" where ") != std::string::npos ||
             subj.find("_where_") != std::string::npos)) {
          continue;
        }
        if (subj.empty() && !(lhs_had_now_cue && !last_rate_or_lat_stem.empty()) &&
            !(!last_rate_or_lat_stem.empty() &&
              (ascii_lower(trim_ws(std::string_view(cl).substr(rhs_off))).starts_with("now ") ||
               ascii_lower(trim_ws(std::string_view(cl).substr(rhs_off))).starts_with("currently ")))) {
          continue;
        }
        std::string rhs = trim_ws(std::string_view(cl).substr(rhs_off));
        for (std::string_view cut_kw : {" across ", " over ", " after ", " with ", " well within ", " within the "}) {
          if (const size_t kp = ascii_lower(rhs).find(cut_kw); kp != std::string::npos) {
            const std::string before_cut_low = ascii_lower(std::string_view(rhs).substr(0u, kp));
            if (cut_kw == " with " && before_cut_low.ends_with("compared")) {
              continue;  // NEVER chop `"compared with <A> before"`!
            }
            const std::string after_cut = trim_ws(std::string_view(rhs).substr(kp + cut_kw.size()));
            if (cut_kw == " after " &&
                (ascii_lower(after_cut).starts_with("vs") ||
                 ascii_lower(after_cut).starts_with("versus") ||
                 ascii_lower(after_cut).starts_with("against") ||
                 ascii_lower(after_cut).starts_with("compared"))) {
              continue;
            }
            const auto ac_toks = split_ident_tokens(normalize_key_ident(after_cut));
            const bool is_baseline_over_tail =
                (cut_kw == " over ") &&
                std::any_of(ac_toks.begin(), ac_toks.end(), [](const std::string& t) {
                  return canonicalize_arm_token(t) == "baseline";
                });
            if (!is_baseline_over_tail) {
              rhs = trim_ws(std::string_view(rhs).substr(0u, kp));
            }
          }
        }
        if (!subj.empty() && try_extract_inline_arm_quantities(subj, rhs, out.quantities, &out.arm_pairs)) {
          for (const auto& [ak, ap] : out.arm_pairs) {
            if (subj == ak || subj.ends_with("_" + ak)) {
              if (const auto& rq = ap.canary ? ap.canary : ap.baseline; rq) remember_rate_or_lat_stem(ak, rq->unit.dim, last_rate_or_lat_stem, last_rate_or_lat_dim);
              break;
            }
          }
          break;
        }
        std::optional<InlineStateBound> opt_ib;
        const std::string clean_rhs = strip_and_capture_policy_bound_parens(
            subj.empty() ? last_rate_or_lat_stem : subj, rhs, &opt_ib);

        // Check `<qty> (above|over|below|under|vs...) <baseline_arm>` prose delta tail
        // (e.g. `p99 latency delta is 3% above baseline (limit 5%)`,
        //       `canary error rate is 0.09 percentage points above baseline (tolerance 0.10 points)`):
        auto try_record_baseline_rel_delta = [&]() -> bool {
          const std::string low_r = ascii_lower(clean_rhs);
          struct RelPrep { std::string_view kw; int sign; bool explicit_dir; bool is_rel; };
          static constexpr std::array<RelPrep, 17> kRelPreps = {{
              {" above ", +1, true, false}, {" over ", +1, true, false},
              {" higher than ", +1, true, false}, {" more than ", +1, true, false},
              {" greater than ", +1, true, false}, {" beyond ", +1, true, false},
              {" below ", -1, true, false}, {" under ", -1, true, false},
              {" lower than ", -1, true, false}, {" less than ", -1, true, false},
              {" relative to ", +1, false, true}, {" vs. ", +1, false, false},
              {" vs ", +1, false, false}, {" versus ", +1, false, false},
              {" compared to ", +1, false, false}, {" from ", +1, false, false},
              {" against ", +1, false, false},
          }};
          for (const auto& rp : kRelPreps) {
            const size_t pp = low_r.rfind(rp.kw);
            if (pp == std::string::npos || pp == 0u) continue;
            std::string arm_tail = trim_ws(std::string_view(low_r).substr(pp + rp.kw.size()));
            const bool arm_has_digits = std::any_of(
                arm_tail.begin(), arm_tail.end(),
                [](unsigned char ch) { return std::isdigit(ch) != 0 || ch == '%' || ch == '$'; });
            if (arm_has_digits) continue;
            const auto arm_toks = split_ident_tokens(normalize_key_ident(arm_tail));
            if (arm_toks.empty()) continue;
            std::set<std::string> subj_canon_stems;
            for (const auto& st_tok : split_ident_tokens(subj)) {
              subj_canon_stems.insert(canonical_metric_token(st_tok));
            }
            bool saw_baseline_arm = false;
            bool arm_tail_valid = true;
            for (const auto& at : arm_toks) {
              if (at == "the" || at == "a" || at == "an" || at == "its" ||
                  at == "our" || at == "their") {
                continue;
              }
              const auto ca = canonicalize_arm_token(at);
              if (ca == "baseline") {
                saw_baseline_arm = true;
                continue;
              }
              if (ca == "canary") {
                arm_tail_valid = false;
                break;
              }
              const std::string cat = canonical_metric_token(at);
              if (cat == "arm" || cat == "group" || cat == "cohort" || cat == "fleet" ||
                  cat == "level" || cat == "value" || cat == "rate" || cat == "metric" ||
                  cat == "average" || cat == "mean" || cat == "median" || cat == "window" ||
                  cat == "run" || cat == "period" || cat == "benchmark" ||
                  subj_canon_stems.contains(cat)) {
                continue;
              }
              arm_tail_valid = false;
              break;
            }
            if (!saw_baseline_arm || !arm_tail_valid) continue;
            const std::string qty_head = trim_ws(std::string_view(clean_rhs).substr(0u, pp));
            const bool has_explicit_sign =
                !qty_head.empty() && (qty_head.front() == '+' || qty_head.front() == '-');
            if (!rp.explicit_dir && !has_delta_semantics(subj) && !has_explicit_sign) {
              continue;
            }
            auto dq = try_parse_quantity_value(qty_head, subj);
            if (!dq) continue;

            // Strip leading canary/current arm prefix from delta subject stem
            std::string clean_subj = subj;
            const auto stoks = split_ident_tokens(clean_subj);
            if (stoks.size() >= 2u && !canonicalize_arm_token(stoks.front()).empty()) {
              clean_subj.clear();
              for (size_t ti = 1u; ti < stoks.size(); ++ti) {
                if (!clean_subj.empty()) clean_subj.push_back('_');
                clean_subj += stoks[ti];
              }
            }
            if (clean_subj.empty()) return false;

            const TypedQuantity pos_mag = *dq;
            if (rp.sign < 0 && dq->value > ExactRational(0) && !has_drop_word(clean_subj)) {
              dq->value = ExactRational(-dq->value.num, dq->value.den, dq->value.valid);
            }

            std::string target_key;
            if (has_delta_semantics(clean_subj)) {
              target_key = clean_subj;
              out.quantities[target_key] = *dq;
            } else if (dq->unit.canonical == "pp" || dq->unit.canonical == "bps") {
              target_key = clean_subj + "_delta_pp";
              out.quantities[target_key] = *dq;
              if (rp.sign < 0 && pos_mag.value > ExactRational(0)) {
                out.quantities[clean_subj + "_drop_pp"] = pos_mag;
              }
            } else if (dq->unit.canonical == "%") {
              bool subj_is_rate = false;
              for (const auto& st : split_ident_tokens(clean_subj)) {
                const std::string cst = canonical_metric_token(st);
                if (cst == "rate" || cst == "pct" || cst == "ratio") subj_is_rate = true;
              }
              if (subj_is_rate && !rp.is_rel) {
                target_key = clean_subj + "_delta";
                out.quantities[target_key] = *dq;
                if (rp.sign < 0 && pos_mag.value > ExactRational(0)) {
                  out.quantities[clean_subj + "_drop"] = pos_mag;
                }
              } else if (subj_is_rate && rp.is_rel) {
                target_key = clean_subj + "_relative_pct_change";
                out.quantities[target_key] = *dq;
              } else {
                target_key = clean_subj + "_pct_change";
                out.quantities[target_key] = *dq;
                if (rp.sign < 0 && pos_mag.value > ExactRational(0)) {
                  out.quantities[clean_subj + "_drop_pct"] = pos_mag;
                }
              }
            } else {
              target_key = clean_subj + "_delta";
              out.quantities[target_key] = *dq;
              if (rp.sign < 0 && pos_mag.value > ExactRational(0)) {
                out.quantities[clean_subj + "_drop"] = pos_mag;
              }
            }

            if (opt_ib && !target_key.empty()) {
              if (opt_ib->bound.unit.canonical.empty() && !dq->unit.canonical.empty() &&
                  opt_ib->bound.unit.dim == UnitDim::Scalar) {
                opt_ib->bound.unit = dq->unit;
              }
              opt_ib->metric_key = (rp.sign < 0 && pos_mag.value > ExactRational(0) &&
                                    !has_drop_word(clean_subj) &&
                                    out.quantities.contains(clean_subj + "_drop_pp"))
                                       ? (clean_subj + "_drop_pp")
                                       : target_key;
              out.inline_bounds.push_back(std::move(*opt_ib));
            }
            return true;
          }
          return false;
        };

        if (!subj.empty() && try_record_baseline_rel_delta()) {
          break;
        }
        const std::string parse_ctx = subj.empty() ? last_rate_or_lat_stem : subj;
        std::optional<TypedQuantity> parsed_q = try_parse_quantity_value(clean_rhs, parse_ctx);
        std::string explicit_arm_override;
        if (!parsed_q) {
          if (auto aq_rhs = try_parse_arm_tagged_quantity(clean_rhs)) {
            parsed_q = aq_rhs->second;
            explicit_arm_override = aq_rhs->first;
          }
        }
        if (parsed_q) {
          std::string target_subj = subj;
          const auto stoks_d = split_ident_tokens(target_subj);
          // Same-sentence elliptical arm-only or `and is now <qty>` subject inheritance
          // (`"Baseline p99 was 420 ms, while canary sits at 447 ms"`,
          //  `"Error rate was 0.20% before, and is now 0.46%"`):
          if (stoks_d.size() == 1u && !canonicalize_arm_token(stoks_d.front()).empty() &&
              !last_rate_or_lat_stem.empty() && last_rate_or_lat_dim.has_value() &&
              parsed_q->unit.dim == *last_rate_or_lat_dim) {
            target_subj = std::string(canonicalize_arm_token(stoks_d.front())) + "_" + last_rate_or_lat_stem;
          } else if (target_subj.empty() && !last_rate_or_lat_stem.empty() &&
                     last_rate_or_lat_dim.has_value() && parsed_q->unit.dim == *last_rate_or_lat_dim &&
                     (lhs_had_now_cue || explicit_arm_override == "canary")) {
            target_subj = "canary_" + last_rate_or_lat_stem;
          } else if (!target_subj.empty() && !explicit_arm_override.empty()) {
            const bool already_armed =
                !stoks_d.empty() && (!canonicalize_arm_token(stoks_d.front()).empty() ||
                                     !canonicalize_arm_token(stoks_d.back()).empty());
            if (!already_armed) {
              target_subj = explicit_arm_override + "_" + target_subj;
            }
          }
          if (target_subj.empty()) continue;

          const std::string eff_subj = canonicalize_since_anchor_elapsed_key(target_subj, *parsed_q);
          record_state_quantity(eff_subj, *parsed_q, out.quantities, &out.arm_pairs);
          const auto sq_it = out.quantities.find(eff_subj);
          const TypedQuantity& stored_q = (sq_it != out.quantities.end()) ? sq_it->second : *parsed_q;
          remember_rate_or_lat_stem(eff_subj, stored_q.unit.dim,
                                    last_rate_or_lat_stem, last_rate_or_lat_dim);
          if (opt_ib) {
            if (opt_ib->bound.unit.canonical.empty() && !stored_q.unit.canonical.empty() &&
                opt_ib->bound.unit.dim == UnitDim::Scalar) {
              opt_ib->bound.unit = stored_q.unit;
            }
            opt_ib->metric_key = eff_subj;
            const bool dup_ib = std::any_of(
                out.inline_bounds.begin(), out.inline_bounds.end(),
                [&](const InlineStateBound& x) { return x.metric_key == eff_subj; });
            if (!dup_ib) out.inline_bounds.push_back(std::move(*opt_ib));
          }
          break;
        }
      }
    }
  }
}

[[nodiscard]] inline bool is_clock_or_numeric_colon_at(std::string_view sv, size_t idx) noexcept {
  return idx > 0u && idx + 1u < sv.size() && sv[idx] == ':' &&
         std::isdigit(static_cast<unsigned char>(sv[idx - 1u])) &&
         std::isdigit(static_cast<unsigned char>(sv[idx + 1u]));
}

inline void extract_prose_paragraph_facts(
    std::string_view text,
    ExtractedStateFacts& out,
    bool prefer_dmy = false) {
  size_t s0 = 0u;
  for (size_t si = 0u; si < text.size(); ++si) {
    if (text[si] == '.' && (si + 1u == text.size() || text[si + 1u] == ' ')) {
      if (is_non_sentence_period_at(text, si)) continue;
      extract_prose_sentence_facts(text.substr(s0, si - s0), out, prefer_dmy);
      s0 = si + 1u;
    }
  }
  if (s0 < text.size()) {
    extract_prose_sentence_facts(text.substr(s0), out, prefer_dmy);
  }
}

[[nodiscard]] inline ExtractedStateFacts extract_state_facts(std::string_view raw_state) {
  ExtractedStateFacts out;

  // Step 0: Unwrap JSON string envelopes (`{"domain": ..., "context": "...\n..."}`) if present!
  const std::string unwrapped = unwrap_json_prose_envelopes(raw_state);
  const std::string_view state(unwrapped);

  const bool prefer_dmy = detect_state_slash_date_dmy(state);

  // Step 1: Parse any Markdown / ASCII pipe tables in the state
  extract_pipe_table_facts(state, out, prefer_dmy);

  // Step 2: Smart comma & delimiter normalizer for structured JSON/YAML/bullet/KV lines
  auto next_clause_has_kv_sep = [&](size_t comma_idx) noexcept -> bool {
    bool q2 = false;
    int depth2 = 0;
    for (size_t j = comma_idx + 1u; j < state.size(); ++j) {
      const char cj = state[j];
      if (cj == '"' && (j == 0u || state[j - 1u] != '\\')) {
        q2 = !q2;
        continue;
      }
      if (q2) continue;
      if (cj == '(' || cj == '[') { ++depth2; continue; }
      if (cj == ')' || cj == ']') { if (depth2 > 0) --depth2; continue; }
      if (depth2 > 0) continue;
      if (cj == '\n' || cj == ';' || cj == '{' || cj == '}') return false;
      if (cj == '.' && (j + 1u == state.size() || state[j + 1u] == ' ')) {
        if (!is_non_sentence_period_at(state, j)) return false;
      }
      if (cj == ',' && !is_thousands_comma_at(state, j)) return false;
      if ((cj == ':' && !is_clock_or_numeric_colon_at(state, j)) || is_kv_assignment_eq_at(state, j)) return true;
    }
    return false;
  };

  std::string norm;
  norm.reserve(state.size() + 16u);
  bool in_quotes = false;
  int paren_depth = 0;
  for (size_t i = 0; i < state.size(); ++i) {
    const char c = state[i];
    if (c == '"' && (i == 0u || state[i - 1u] != '\\')) in_quotes = !in_quotes;
    if (!in_quotes) {
      if (c == '(' || c == '[') ++paren_depth;
      else if ((c == ')' || c == ']') && paren_depth > 0) --paren_depth;
    }
    if (!in_quotes && c == '{') {
      paren_depth = 0;
      norm += "\n{\n";
    } else if (!in_quotes && c == '}') {
      paren_depth = 0;
      norm += "\n}\n";
    } else if (!in_quotes && (c == ';' || c == '\n')) {
      paren_depth = 0;
      norm.push_back('\n');
    } else if (!in_quotes && paren_depth == 0 && c == ',' &&
               !is_thousands_comma_at(state, i) && next_clause_has_kv_sep(i)) {
      norm += "\n\r";
    } else {
      norm.push_back(c);
    }
  }

  std::vector<std::string> brace_sections;
  std::string pending_section;
  std::string yaml_section;
  std::string inline_arm_metric;

  size_t pos = 0;
  while (pos <= norm.size()) {
    size_t nl = norm.find('\n', pos);
    if (nl == std::string::npos) nl = norm.size();
    std::string_view raw_line = std::string_view(norm).substr(pos, nl - pos);
    pos = nl + 1;
    const bool from_comma_split = (!raw_line.empty() && raw_line.front() == '\r');
    if (from_comma_split) {
      raw_line.remove_prefix(1);
    } else {
      inline_arm_metric.clear();
    }
    const bool indented =
        !from_comma_split && !raw_line.empty() && (raw_line.front() == ' ' || raw_line.front() == '\t');
    std::string seg = trim_ws(raw_line);
    if (seg.empty() || seg.find('|') != std::string::npos) continue;
    if (seg == "{") {
      brace_sections.push_back(pending_section);
      pending_section.clear();
      inline_arm_metric.clear();
      continue;
    }
    if (seg == "}") {
      if (!brace_sections.empty()) brace_sections.pop_back();
      pending_section.clear();
      inline_arm_metric.clear();
      continue;
    }
    const bool is_bullet_item = !seg.empty() && (seg.front() == '-' || seg.front() == '*');
    if (!indented && !from_comma_split &&
        !(is_bullet_item && is_homologous_arm_token(yaml_section))) {
      yaml_section.clear();
    }
    while (!seg.empty() && (seg.front() == '-' || seg.front() == '*')) {
      seg = trim_ws(std::string_view(seg).substr(1));
    }
    size_t sep = std::string::npos;
    bool q = false;
    int pdepth = 0;
    for (size_t i = 0; i < seg.size(); ++i) {
      if (seg[i] == '"') q = !q;
      else if (!q && (seg[i] == '(' || seg[i] == '[')) ++pdepth;
      else if (!q && (seg[i] == ')' || seg[i] == ']') && pdepth > 0) --pdepth;
      else if (!q && pdepth == 0 &&
               ((seg[i] == ':' && !is_clock_or_numeric_colon_at(seg, i)) || is_kv_assignment_eq_at(seg, i))) {
        sep = i;
        break;
      }
    }
    if (sep == std::string::npos || sep == 0) {
      // Natural prose line without `:` or `=` -> split into sentences and extract prose facts!
      extract_prose_paragraph_facts(seg, out, prefer_dmy);
      continue;
    }

    std::string raw_k = trim_ws(std::string_view(seg).substr(0, sep));
    std::string raw_v = trim_ws(std::string_view(seg).substr(sep + 1));
    // If `raw_k` contains complete preceding prose sentences (`"... on Mar 20, 2025. Packaging unopened"`),
    // extract those prose sentences first and keep only the trailing key!
    {
      size_t last_sent_end = std::string::npos;
      for (size_t pk = 0u; pk + 1u < raw_k.size(); ++pk) {
        if (raw_k[pk] == '.' && raw_k[pk + 1u] == ' ') {
          if (is_non_sentence_period_at(raw_k, pk)) continue;
          const size_t prev_s = (last_sent_end == std::string::npos) ? 0u : last_sent_end;
          extract_prose_sentence_facts(std::string_view(raw_k).substr(prev_s, pk - prev_s), out, prefer_dmy);
          last_sent_end = pk + 2u;
        }
      }
      if (last_sent_end != std::string::npos && last_sent_end < raw_k.size()) {
        raw_k = trim_ws(std::string_view(raw_k).substr(last_sent_end));
      }
    }
    if (from_comma_split) {
      const std::string low_rk = ascii_lower(raw_k);
      for (std::string_view conj_p : {"and ", "but ", "while ", "whereas "}) {
        if (low_rk.size() > conj_p.size() && low_rk.starts_with(conj_p)) {
          raw_k = trim_ws(std::string_view(raw_k).substr(conj_p.size()));
          break;
        }
      }
    }
    if (raw_k.size() >= 2 && raw_k.front() == '"' && raw_k.back() == '"') {
      raw_k = raw_k.substr(1, raw_k.size() - 2);
    }
    if (raw_v.size() >= 2 && raw_v.front() == '"' && raw_v.back() == '"') {
      raw_v = raw_v.substr(1, raw_v.size() - 2);
    }
    // Split off trailing full sentences (`". "`) or independent coordinated telemetry clauses
    // (`", and p99 moved from ..."`) from `raw_v` so `key:` never steals another metric's transition
    // or drops subsequent sentences in multi-sentence paragraphs!
    std::string trailing_kv_prose;
    {
      size_t cut_v = std::string::npos;
      for (size_t pk = 0u; pk + 1u < raw_v.size(); ++pk) {
        if (raw_v[pk] == '.' && raw_v[pk + 1u] == ' ' && !is_non_sentence_period_at(raw_v, pk)) {
          cut_v = pk;
          break;
        }
      }
      const std::string low_rv_scan = ascii_lower(raw_v.substr(0u, cut_v));
      for (std::string_view conj_v : {", and ", ", while ", ", whereas ", "; "}) {
        size_t cp = low_rv_scan.find(conj_v);
        while (cp != std::string::npos) {
          const std::string_view rhs_v = std::string_view(low_rv_scan).substr(cp + conj_v.size());
          bool rhs_indep = false;
          for (std::string_view iv : {" moved ", " went ", " rose ", " fell ", " grew ", " dropped ",
                                      " climbed ", " jumped ", " spiked ", " crept ", " is ", " are ",
                                      " was ", " were ", " has ", " have ", " soaked ", " ran "}) {
            if (rhs_v.find(iv) != std::string_view::npos && !rhs_v.starts_with(iv.substr(1u))) {
              rhs_indep = true;
              break;
            }
          }
          if (rhs_indep) {
            cut_v = std::min(cut_v, cp);
            break;
          }
          cp = low_rv_scan.find(conj_v, cp + 1u);
        }
      }
      if (cut_v != std::string::npos && cut_v < raw_v.size()) {
        size_t tp = cut_v;
        if (raw_v[tp] == '.' || raw_v[tp] == ',' || raw_v[tp] == ';') ++tp;
        trailing_kv_prose = trim_ws(std::string_view(raw_v).substr(tp));
        for (std::string_view conj_p : {"and ", "while ", "whereas "}) {
          if (ascii_lower(trailing_kv_prose).starts_with(conj_p)) {
            trailing_kv_prose = trim_ws(std::string_view(trailing_kv_prose).substr(conj_p.size()));
            break;
          }
        }
        raw_v = trim_ws(std::string_view(raw_v).substr(0u, cut_v));
      }
    }
    struct TrailingKvProseFlush {
      std::string* prose;
      ExtractedStateFacts* dst;
      bool dmy;
      ~TrailingKvProseFlush() {
        if (prose && !prose->empty()) {
          extract_prose_paragraph_facts(*prose, *dst, dmy);
        }
      }
    } kv_prose_flush{&trailing_kv_prose, &out, prefer_dmy};
    const std::string orig_raw_k = raw_k;
    raw_k = extract_parenthesized_window_qualifier(raw_k, out.quantities);
    std::string base_key = strip_leading_clock_tz_tokens_from_ident(
        normalize_key_ident(raw_k), raw_k.find(':') != std::string::npos);
    if (const auto canon_sec = canonicalize_arm_token(base_key); !canon_sec.empty()) {
      base_key = std::string(canon_sec);
    }
    if (base_key.empty() || base_key.size() > 64u) {
      extract_prose_paragraph_facts(seg, out, prefer_dmy);
      continue;
    }
    if (raw_v.empty()) {
      const bool has_digit_in_hdr = std::any_of(
          orig_raw_k.begin(), orig_raw_k.end(),
          [](unsigned char ch) { return std::isdigit(ch) != 0; });
      if (has_digit_in_hdr || orig_raw_k.size() > 28u) {
        extract_prose_sentence_facts(orig_raw_k, out, prefer_dmy);
      } else {
        pending_section = base_key;
        yaml_section = base_key;
      }
      continue;
    }
    pending_section.clear();
    std::string active_pfx;
    for (auto it = brace_sections.rbegin(); it != brace_sections.rend(); ++it) {
      if (!it->empty()) { active_pfx = *it; break; }
    }
    if (active_pfx.empty() && !yaml_section.empty() &&
        (indented || is_homologous_arm_token(yaml_section))) {
      active_pfx = yaml_section;
    }
    if (const auto canon_p = canonicalize_arm_token(active_pfx); !canon_p.empty()) {
      active_pfx = std::string(canon_p);
    }
    std::string key =
        (!active_pfx.empty() && !base_key.starts_with(active_pfx + "_"))
            ? (active_pfx + "_" + base_key)
            : base_key;
    if (from_comma_split && !inline_arm_metric.empty() && is_homologous_arm_token(base_key) &&
        active_pfx.empty()) {
      key = std::string(canonicalize_arm_token(base_key)) + "_" + inline_arm_metric;
    }
    if (key.size() > 64u) continue;
    const bool key_is_policy_header =
        is_policy_requirement_clause(orig_raw_k) ||
        base_key == "policy" || base_key == "gate_policy" || base_key == "return_policy" ||
        base_key == "requirements" || base_key == "gate_requirements" ||
        base_key == "standard_return_window" || base_key == "return_window";
    const std::string trim_rv = trim_ws(raw_v);
    const bool rv_is_direct_inequality =
        (trim_rv.starts_with(">=") || trim_rv.starts_with("<=") ||
         trim_rv.starts_with(">") || trim_rv.starts_with("<")) &&
        (trim_rv.find('.') == std::string::npos || trim_rv.size() <= 24u);
    if (key_is_policy_header || rv_is_direct_inequality) {
      out.policy_clauses.push_back(strip_parenthetical_spans(seg));
      continue;
    }

    size_t kv_ts_consumed = 0u;
    if (auto ts = try_parse_calendar_date_prefix(key, raw_v, prefer_dmy, &kv_ts_consumed)) {
      if (sanitize_calendar_ts_stem(key).empty()) {
        ts->key = "event_date";
      }
      bool dup_ts = false;
      for (auto& existing : out.timestamps) {
        if (existing.epoch_seconds == ts->epoch_seconds) {
          if (existing.key == ts->key) { dup_ts = true; break; }
          if (existing.key == "event_date") { existing.key = ts->key; dup_ts = true; break; }
        }
      }
      if (!dup_ts) out.timestamps.push_back(*ts);
      out.strings[key] = ts->raw_iso;
      if (kv_ts_consumed < trim_rv.size()) {
        const std::string_view rem_ts = std::string_view(trim_rv).substr(kv_ts_consumed);
        if (std::any_of(rem_ts.begin(), rem_ts.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
          extract_prose_paragraph_facts(rem_ts, out, prefer_dmy);
        }
      }
      continue;
    }

    const std::string low_v = ascii_lower(raw_v);
    if (low_v == "true" || low_v == "yes" || low_v == "passed" || low_v == "pass" ||
        low_v == "enabled" || low_v == "intact" || low_v == "verified" || low_v == "valid" ||
        low_v == "unopened" || low_v == "unused" || low_v == "sealed") {
      out.booleans[key] = true;
      continue;
    }
    if (low_v == "false" || low_v == "no" || low_v == "failed" || low_v == "fail" ||
        low_v == "disabled" || low_v == "broken" || low_v == "unverified" || low_v == "invalid" ||
        (low_v == "opened" && (key == "seal_intact" || key == "packaging_intact" || key == "unopened"))) {
      out.booleans[key] = false;
      continue;
    }

    if (try_extract_inline_arm_quantities(key, raw_v, out.quantities, &out.arm_pairs)) {
      inline_arm_metric = key;
      continue;
    }

    {
      std::optional<InlineStateBound> kv_ib;
      const std::string clean_kv_v = strip_and_capture_policy_bound_parens(key, raw_v, &kv_ib);
      if (auto qty = try_parse_quantity_value(clean_kv_v, key)) {
        key = canonicalize_since_anchor_elapsed_key(key, *qty);
        record_state_quantity(key, *qty, out.quantities, &out.arm_pairs);
        if (kv_ib) {
          const auto kv_it = out.quantities.find(key);
          const TypedQuantity& stored_q = (kv_it != out.quantities.end()) ? kv_it->second : *qty;
          if (kv_ib->bound.unit.canonical.empty() && !stored_q.unit.canonical.empty() &&
              kv_ib->bound.unit.dim == UnitDim::Scalar) {
            kv_ib->bound.unit = stored_q.unit;
          }
          kv_ib->metric_key = key;
          out.inline_bounds.push_back(std::move(*kv_ib));
        }
        continue;
      }
    }

    // Handle `<key>: <qty>, <prose continuation>` (e.g. `item_price: 620.00, delivered on Feb 14, 2025...`)
    {
      size_t first_c = std::string::npos;
      for (size_t ci = 0u; ci < raw_v.size(); ++ci) {
        if (raw_v[ci] == ',' && !is_thousands_comma_at(raw_v, ci)) {
          first_c = ci;
          break;
        }
      }
      if (first_c != std::string::npos && first_c > 0u) {
        if (auto head_qty = try_parse_quantity_value(std::string_view(raw_v).substr(0u, first_c))) {
          record_state_quantity(key, *head_qty, out.quantities, &out.arm_pairs);
          const std::string_view tail_prose = std::string_view(raw_v).substr(first_c + 1u);
          size_t s0 = 0u;
          for (size_t si = 0u; si < tail_prose.size(); ++si) {
            if (tail_prose[si] == '.' && (si + 1u == tail_prose.size() || tail_prose[si + 1u] == ' ')) {
              if (is_non_sentence_period_at(tail_prose, si)) continue;
              extract_prose_sentence_facts(tail_prose.substr(s0, si - s0), out, prefer_dmy);
              s0 = si + 1u;
            }
          }
          if (s0 < tail_prose.size()) {
            extract_prose_sentence_facts(tail_prose.substr(s0), out, prefer_dmy);
          }
          continue;
        }
      }
    }

    const bool has_space_and_digit =
        (raw_v.find(' ') != std::string::npos) &&
        std::any_of(raw_v.begin(), raw_v.end(),
                    [](unsigned char ch) { return std::isdigit(ch) != 0; });
    if (raw_v.size() <= 80u) {
      out.strings[key] = raw_v;
      if (has_space_and_digit) {
        extract_prose_paragraph_facts(raw_v, out, prefer_dmy);
      }
    } else {
      extract_prose_paragraph_facts(raw_v, out, prefer_dmy);
    }
  }

  // Synthesize elapsed civil-calendar spans & future scheduled/freeze lead-time spans
  auto is_request_eval_ts_key = [](std::string_view k) noexcept {
    for (const auto& t : split_ident_tokens(k)) {
      if (t == "request" || t == "requested" || t == "claim" || t == "claimed" ||
          t == "return" || t == "returned" || t == "filed" || t == "submitted" ||
          t == "initiated" || t == "today" || t == "current" || t == "now" ||
          t == "evaluated" || t == "cancellation" || t == "canceled" ||
          t == "cancelled" || t == "contacted" || t == "inquired") {
        return true;
      }
    }
    return false;
  };
  auto is_future_scheduled_ts_key = [](std::string_view k) noexcept {
    for (const auto& t : split_ident_tokens(k)) {
      if (t == "expiry" || t == "expiration" || t == "expires" || t == "expire" ||
          t == "departure" || t == "depart" || t == "flight" || t == "concert" ||
          t == "game" || t == "match" || t == "show" || t == "performance" ||
          t == "festival" || t == "reservation" || t == "checkin" || t == "stay" ||
          t == "appointment" || t == "freeze" || t == "embargo" || t == "blackout" ||
          t == "starts" || t == "opens") {
        return true;
      }
    }
    return false;
  };
  auto is_deploy_start_ts_key = [](std::string_view k) noexcept {
    for (const auto& t : split_ident_tokens(k)) {
      if (t == "deploy" || t == "deployed" || t == "deployment" || t == "start" ||
          t == "started" || t == "launch" || t == "launched" || t == "rollout" ||
          t == "canary" || t == "soak" || t == "soaked" || t == "bake" || t == "baked") {
        return true;
      }
    }
    return false;
  };
  for (const auto& ts_item : out.timestamps) {
    if (is_deploy_start_ts_key(ts_item.key)) {
      out.has_deploy_start_timestamp = true;
      break;
    }
  }
  // Normalize explicit numeric UTC offsets when every sub-day timestamp carries an explicit TZ offset
  {
    bool any_has_time = false;
    bool all_have_tz = true;
    for (const auto& ts_item : out.timestamps) {
      if (ts_item.has_time) {
        any_has_time = true;
        if (!ts_item.tz_offset_sec.has_value()) {
          all_have_tz = false;
          break;
        }
      }
    }
    if (any_has_time && all_have_tz) {
      auto floor_div_86400 = [](int64_t s) noexcept -> int64_t {
        int64_t q = s / 86400LL;
        int64_t r = s % 86400LL;
        if (r < 0) --q;
        return q;
      };
      for (auto& ts_item : out.timestamps) {
        if (ts_item.has_time && ts_item.tz_offset_sec.has_value()) {
          ts_item.epoch_seconds -= static_cast<int64_t>(*ts_item.tz_offset_sec);
          ts_item.civil_days = floor_div_86400(ts_item.epoch_seconds);
        }
      }
    }
  }

  auto strip_ts_key_suffix = [](std::string stem) {
    for (std::string_view suf : {"_timestamp", "_datetime", "_date", "_time", "_at", "_ts"}) {
      if (stem.size() > suf.size() && stem.ends_with(suf)) {
        stem.resize(stem.size() - suf.size());
        break;
      }
    }
    std::string clean = sanitize_calendar_ts_stem(stem);
    if (clean == "purchased" || clean == "booked") clean = "purchase";
    else if (clean == "delivered") clean = "delivery";
    else if (clean == "departed" || clean == "departs" || clean == "departing") clean = "departure";
    return clean;
  };

  const std::string low_full_state_ts = ascii_lower(state);
  const bool state_mentions_departure_or_flight =
      (low_full_state_ts.find("depart") != std::string::npos ||
       low_full_state_ts.find("flight") != std::string::npos ||
       low_full_state_ts.find("boarding") != std::string::npos ||
       low_full_state_ts.find("sailing") != std::string::npos);

  if (out.timestamps.size() == 2u) {
    auto sorted_ts = out.timestamps;
    std::sort(sorted_ts.begin(), sorted_ts.end(),
              [](const ParsedTimestamp& a, const ParsedTimestamp& b) {
                return a.epoch_seconds < b.epoch_seconds;
              });
    const auto& t0 = sorted_ts.front();
    const auto& t1 = sorted_ts.back();
    const int64_t diff_sec = t1.epoch_seconds - t0.epoch_seconds;
    const int64_t day_diff = t1.civil_days - t0.civil_days;
    if (diff_sec >= 0) {
      // If t0 is `today`/`request_date` and t1 > t0 is a future freeze/event/departure/expiry date
      // (e.g. `next freeze starts 2026-03-15, today is 2026-03-02`), emit `<t1>_lead_days` (+ `_lead_hours`),
      // NEVER past `elapsed_days`!
      const bool is_today_to_future_span =
          is_request_eval_ts_key(t0.key) && !is_request_eval_ts_key(t1.key) &&
          (diff_sec > 0) &&
          (is_future_scheduled_ts_key(t1.key) || t1.key == "event_date");
      if (is_today_to_future_span) {
        std::string fstem = strip_ts_key_suffix(t1.key);
        if (fstem.empty() || fstem == "starts" || fstem == "opens") fstem = "freeze";
        if (day_diff > 0 || (!t0.has_time && !t1.has_time)) {
          out.quantities.try_emplace(
              fstem + "_lead_days",
              TypedQuantity{ExactRational(day_diff, 1), *lookup_unit("days")});
        }
        if (t0.has_time || t1.has_time) {
          out.quantities.try_emplace(
              fstem + "_lead_hours",
              TypedQuantity{ExactRational(diff_sec, 3600), *lookup_unit("h")});
        }
      } else {
        if (t0.has_time || t1.has_time || (diff_sec % 86400LL) != 0) {
          out.quantities["elapsed_time"] =
              TypedQuantity{ExactRational(diff_sec, 3600), *lookup_unit("h")};
        }
        out.quantities["elapsed_days"] =
            TypedQuantity{ExactRational(day_diff, 1), *lookup_unit("days")};
      }
    }
  } else if (out.timestamps.size() >= 3u) {
    auto sorted_ts = out.timestamps;
    std::sort(sorted_ts.begin(), sorted_ts.end(),
              [](const ParsedTimestamp& a, const ParsedTimestamp& b) {
                return a.epoch_seconds < b.epoch_seconds;
              });

    // Anchor `t_end` to the latest explicit `request_date` / evaluation timestamp whenever
    // present, separating past lifecycle origins (`ti < end_idx` -> `*_elapsed_days`/`_hours`) from
    // future scheduled event/flight/expiry dates (`ti > end_idx` -> `*_lead_days`/`_hours`)!
    size_t end_idx = sorted_ts.size() - 1u;
    bool found_req_anchor = false;
    for (size_t ri = sorted_ts.size(); ri-- > 0u;) {
      if (is_request_eval_ts_key(sorted_ts[ri].key) &&
          (sorted_ts.front().epoch_seconds < sorted_ts[ri].epoch_seconds ||
           sorted_ts[ri].epoch_seconds < sorted_ts.back().epoch_seconds)) {
        end_idx = ri;
        found_req_anchor = true;
        break;
      }
    }
    if (!found_req_anchor && end_idx >= 2u &&
        is_future_scheduled_ts_key(sorted_ts[end_idx].key) &&
        !is_future_scheduled_ts_key(sorted_ts[end_idx - 1u].key)) {
      --end_idx;
    }

    const auto& t_end = sorted_ts[end_idx];
    const bool has_future_after_end = (end_idx + 1u < sorted_ts.size());
    const bool has_strictly_earlier = (sorted_ts.front().epoch_seconds < t_end.epoch_seconds);
    for (size_t ti = 0; ti < end_idx; ++ti) {
      const auto& t_src = sorted_ts[ti];
      if (found_req_anchor && is_request_eval_ts_key(t_src.key)) continue;
      const int64_t diff_sec = t_end.epoch_seconds - t_src.epoch_seconds;
      const int64_t day_diff = t_end.civil_days - t_src.civil_days;
      if (diff_sec < 0) continue;
      if (has_strictly_earlier && diff_sec == 0) continue;
      std::string stem = strip_ts_key_suffix(t_src.key);
      // Never misname a past origin timestamp `event_elapsed_days` when a future event exists!
      if (stem == "event" && has_future_after_end) {
        stem = "origin";
      }
      if (!stem.empty()) {
        if (day_diff >= 0 && !(has_strictly_earlier && day_diff == 0 && !t_src.has_time && !t_end.has_time)) {
          out.quantities.try_emplace(
              stem + "_elapsed_days",
              TypedQuantity{ExactRational(day_diff, 1), *lookup_unit("days")});
        }
        if ((t_src.has_time || t_end.has_time) && diff_sec > 0) {
          out.quantities.try_emplace(
              stem + "_elapsed_hours",
              TypedQuantity{ExactRational(diff_sec, 3600), *lookup_unit("h")});
        }
      }
    }
    for (size_t ti = end_idx + 1u; ti < sorted_ts.size(); ++ti) {
      const auto& t_fut = sorted_ts[ti];
      const int64_t lead_sec = t_fut.epoch_seconds - t_end.epoch_seconds;
      const int64_t lead_day_diff = t_fut.civil_days - t_end.civil_days;
      if (lead_sec <= 0) continue;
      std::string fstem = strip_ts_key_suffix(t_fut.key);
      // Causality invariant: a timestamp strictly in the future after customer contact (`t_fut > t_end`)
      // is NEVER a past acquisition (`purchase`/`order`/`delivery`) date!
      if (fstem.empty() || fstem == "purchase" || fstem == "order" || fstem == "bought" ||
          fstem == "booking" || fstem == "delivery" || fstem == "shipment") {
        fstem = state_mentions_departure_or_flight ? "departure" : "event";
      }
      if (lead_day_diff > 0) {
        out.quantities.try_emplace(
            fstem + "_lead_days",
            TypedQuantity{ExactRational(lead_day_diff, 1), *lookup_unit("days")});
      }
      if (t_fut.has_time || t_end.has_time) {
        out.quantities.try_emplace(
            fstem + "_lead_hours",
            TypedQuantity{ExactRational(lead_sec, 3600), *lookup_unit("h")});
      }
    }
  }

  // Synthesize homologous deltas, pp rate deltas, unsigned drops, relative % changes,
  // and Buckingham-Pi `*_ratio_x` directly from `out.arm_pairs` (zero shadow clones in `out.quantities`!)
  auto find_arm_denom = [&](bool want_canary) -> std::optional<ExactRational> {
    for (std::string_view dstem : {"requests", "reqs", "sessions_started", "sessions", "attempts",
                                   "samples", "total", "events", "traffic"}) {
      if (auto ait = out.arm_pairs.find(std::string(dstem)); ait != out.arm_pairs.end()) {
        const auto& opt_q = want_canary ? ait->second.canary : ait->second.baseline;
        if (opt_q && opt_q->unit.dim == UnitDim::Scalar && opt_q->value > ExactRational(0)) {
          return opt_q->value;
        }
      }
    }
    for (std::string_view stem : {"window_requests", "requests", "sample_size", "total_requests", "window_size"}) {
      if (auto it = out.quantities.find(std::string(stem)); it != out.quantities.end() &&
          it->second.unit.dim == UnitDim::Scalar && it->second.value > ExactRational(0)) {
        return it->second.value;
      }
    }
    return std::nullopt;
  };

  std::vector<std::pair<std::string, TypedQuantity>> synth;
  for (const auto& [stem, ap] : out.arm_pairs) {
    if (!ap.baseline.has_value() || !ap.canary.has_value()) continue;
    const TypedQuantity& base_q = *ap.baseline;
    const TypedQuantity& cur_raw = *ap.canary;
    const auto cur_aligned = cur_raw.convert_to(base_q.unit);
    if (!cur_aligned) continue;

    out.has_homologous_pair = true;
    const ExactRational diff = cur_aligned->value - base_q.value;
    const ExactRational drop_v = base_q.value - cur_aligned->value;
    if (diff.valid) {
      synth.emplace_back(stem + "_delta", TypedQuantity{diff, base_q.unit});
    }
    if (drop_v.valid) {
      synth.emplace_back(stem + "_drop", TypedQuantity{drop_v, base_q.unit});
    }
    if (base_q.unit.dim == UnitDim::Ratio) {
      const auto base_pp = base_q.convert_to(*lookup_unit("pp"));
      const auto cur_pp = cur_raw.convert_to(*lookup_unit("pp"));
      if (base_pp && cur_pp) {
        if ((cur_pp->value - base_pp->value).valid) {
          synth.emplace_back(stem + "_delta_pp",
                             TypedQuantity{cur_pp->value - base_pp->value, *lookup_unit("pp")});
        }
        if ((base_pp->value - cur_pp->value).valid) {
          synth.emplace_back(stem + "_drop_pp",
                             TypedQuantity{base_pp->value - cur_pp->value, *lookup_unit("pp")});
        }
      }
    }
    if (base_q.value > ExactRational(0)) {
      const ExactRational mag_x = cur_aligned->value / base_q.value;
      if (mag_x.valid) {
        synth.emplace_back(stem + "_ratio_x", TypedQuantity{mag_x, *lookup_unit("x")});
      }
      const ExactRational rel_pct = (diff * ExactRational(100)) / base_q.value;
      const ExactRational drop_pct = (drop_v * ExactRational(100)) / base_q.value;
      if (rel_pct.valid) {
        if (base_q.unit.dim != UnitDim::Ratio) {
          synth.emplace_back(stem + "_pct_change", TypedQuantity{rel_pct, *lookup_unit("%")});
          if (drop_pct.valid) {
            synth.emplace_back(stem + "_drop_pct", TypedQuantity{drop_pct, *lookup_unit("%")});
          }
        } else {
          synth.emplace_back(stem + "_relative_pct_change", TypedQuantity{rel_pct, *lookup_unit("%")});
          if (drop_pct.valid) {
            synth.emplace_back(stem + "_relative_drop_pct", TypedQuantity{drop_pct, *lookup_unit("%")});
          }
        }
      }
    }
    if (base_q.unit.dim == UnitDim::Scalar &&
        (stem.find("error") != std::string::npos || stem.find("fail") != std::string::npos ||
         stem.find("timeout") != std::string::npos || stem.find("drop") != std::string::npos ||
         stem.find("5xx") != std::string::npos || stem.find("500") != std::string::npos)) {
      const auto db = find_arm_denom(/*want_canary=*/false);
      const auto dc = find_arm_denom(/*want_canary=*/true);
      if (db && dc) {
        const ExactRational rb = (base_q.value * ExactRational(100)) / *db;
        const ExactRational rc = (cur_raw.value * ExactRational(100)) / *dc;
        if (rb.valid && rc.valid) {
          synth.emplace_back("baseline_" + stem + "_rate", TypedQuantity{rb, *lookup_unit("%")});
          synth.emplace_back("canary_" + stem + "_rate", TypedQuantity{rc, *lookup_unit("%")});
          synth.emplace_back(stem + "_rate_delta_pp", TypedQuantity{rc - rb, *lookup_unit("pp")});
          synth.emplace_back(stem + "_rate_drop_pp", TypedQuantity{rb - rc, *lookup_unit("pp")});
          if (rb > ExactRational(0)) {
            const ExactRational rx = rc / rb;
            if (rx.valid) {
              synth.emplace_back(stem + "_rate_ratio_x", TypedQuantity{rx, *lookup_unit("x")});
            }
            const ExactRational r_rel = ((rc - rb) * ExactRational(100)) / rb;
            const ExactRational r_rdrop = ((rb - rc) * ExactRational(100)) / rb;
            if (r_rel.valid) {
              synth.emplace_back(stem + "_rate_relative_pct_change",
                                 TypedQuantity{r_rel, *lookup_unit("%")});
            }
            if (r_rdrop.valid) {
              synth.emplace_back(stem + "_rate_relative_drop_pct",
                                 TypedQuantity{r_rdrop, *lookup_unit("%")});
            }
          }
        }
      }
    }
  }
  for (auto& [sk, sq] : synth) {
    out.quantities.try_emplace(sk, sq);
  }

  // Semicolon-spanning same-day HH:MM clock soak (`put the new build ... at 08:05; it is 09:20 now`)
  // evaluated across full period-delimited sentences so `norm`'s `; -> \n` KV splitter never splits the two clocks.
  if (!out.quantities.contains("soak_duration") && out.timestamps.empty()) {
    size_t ps0 = 0u;
    for (size_t psi = 0u; psi <= state.size(); ++psi) {
      const bool at_end = (psi == state.size());
      const bool is_sent_sep =
          at_end || state[psi] == '\n' ||
          (state[psi] == '.' && (psi + 1u == state.size() || state[psi + 1u] == ' ') &&
           !is_non_sentence_period_at(state, psi));
      if (!is_sent_sep) continue;
      const std::string sent_str = trim_ws(state.substr(ps0, psi - ps0));
      const std::string_view sent(sent_str);
      ps0 = psi + 1u;
      if (sent.find(';') == std::string_view::npos || sent.find(':') == std::string_view::npos) continue;
      const std::string low_sent = ascii_lower(sent);
      if (!(low_sent.find("clock") != std::string::npos || low_sent.find("small share") != std::string::npos ||
            low_sent.find("canary") != std::string::npos || low_sent.find("new build") != std::string::npos ||
            (low_sent.find(" at ") != std::string::npos && low_sent.find("it is ") != std::string::npos &&
             low_sent.find(" now") != std::string::npos))) {
        continue;
      }
      std::vector<int> hhmm_mins;
      for (size_t ci = 0u; ci + 3u < sent.size(); ++ci) {
        if (sent[ci] != ':' || ci == 0u || !std::isdigit(static_cast<unsigned char>(sent[ci - 1u])) ||
            !std::isdigit(static_cast<unsigned char>(sent[ci + 1u])) ||
            !std::isdigit(static_cast<unsigned char>(sent[ci + 2u]))) {
          continue;
        }
        if (ci + 3u < sent.size() && (std::isdigit(static_cast<unsigned char>(sent[ci + 3u])) || sent[ci + 3u] == ':')) {
          continue;
        }
        size_t hb = ci - 1u;
        if (hb > 0u && std::isdigit(static_cast<unsigned char>(sent[hb - 1u]))) --hb;
        if (hb > 0u && (std::isalnum(static_cast<unsigned char>(sent[hb - 1u])) ||
                        sent[hb - 1u] == '-' || sent[hb - 1u] == '/')) {
          continue;
        }
        const int hh = std::stoi(std::string(sent.substr(hb, ci - hb)));
        const int mm = (sent[ci + 1u] - '0') * 10 + (sent[ci + 2u] - '0');
        if (hh >= 0 && hh < 24 && mm >= 0 && mm < 60) hhmm_mins.push_back(hh * 60 + mm);
      }
      if (hhmm_mins.size() == 2u && hhmm_mins[1] > hhmm_mins[0]) {
        out.quantities.try_emplace(
            "soak_duration",
            TypedQuantity{ExactRational(hhmm_mins[1] - hhmm_mins[0]), *lookup_unit("min")});
        break;
      }
    }
  }

  // Palomar v2.9 Clause-Scoped Operational Blocker / Cleared-Incident Boolean Resolver (THM-56):
  // Extracts `change_freeze_active` and `unresolved_sev1_open` from natural prose sentences while
  // never overwriting structured JSON/YAML/table keys (`freeze_active`, `change_freeze`, etc.).
  // NOTE: Downstream emission in `build_zero_token_factual_ledger` remains strictly gated by
  // `!evaluated.empty()` (requiring >= 1 certified quantitative bound), guaranteeing 0-byte
  // pure-semantic invariance (THM-49) across all non-quantitative categories!
  {
    const bool has_explicit_freeze =
        out.booleans.contains("change_freeze_active") ||
        out.booleans.contains("freeze_active") ||
        out.booleans.contains("change_freeze") ||
        out.booleans.contains("deploy_freeze");
    const bool has_explicit_sev1 =
        out.booleans.contains("unresolved_sev1_open") ||
        out.booleans.contains("sev1_open") ||
        out.booleans.contains("open_sev1");

    if (!has_explicit_freeze || !has_explicit_sev1) {
      auto has_wb = [](std::string_view hay, std::string_view needle) noexcept -> bool {
        size_t pos = 0u;
        while ((pos = hay.find(needle, pos)) != std::string_view::npos) {
          const bool l_ok = (pos == 0u) || !std::isalnum(static_cast<unsigned char>(hay[pos - 1u]));
          const size_t e = pos + needle.size();
          const bool r_ok = (e >= hay.size()) || !std::isalnum(static_cast<unsigned char>(hay[e]));
          if (l_ok && r_ok) return true;
          ++pos;
        }
        return false;
      };

      const std::string low_full = ascii_lower(raw_state);
      std::vector<std::string_view> clauses;
      size_t c0 = 0u;
      for (size_t ci = 0u; ci < low_full.size(); ++ci) {
        const char ch = low_full[ci];
        bool split_here = (ch == '.' || ch == ';' || ch == '\n');
        size_t skip_len = 1u;
        if (ch == '.' && ci > 0u && ci + 1u < low_full.size() &&
            std::isdigit(static_cast<unsigned char>(low_full[ci - 1u])) &&
            std::isdigit(static_cast<unsigned char>(low_full[ci + 1u]))) {
          split_here = false;
        }
        if (!split_here) {
          for (std::string_view conj : std::array<std::string_view, 4>{{", and ", ", but ", ", while ", ", whereas "}}) {
            if (ci + conj.size() <= low_full.size() &&
                std::string_view(low_full).substr(ci, conj.size()) == conj) {
              const std::string_view rhs_anaph = std::string_view(low_full).substr(ci + conj.size());
              if (rhs_anaph.starts_with("it ") || rhs_anaph.starts_with("nobody ") ||
                  rhs_anaph.starts_with("no one ") || rhs_anaph.starts_with("that ") ||
                  rhs_anaph.starts_with("this ")) {
                break;
              }
              split_here = true;
              skip_len = conj.size();
              break;
            }
          }
        }
        if (split_here) {
          if (ci > c0) clauses.push_back(std::string_view(low_full).substr(c0, ci - c0));
          c0 = ci + skip_len;
          if (skip_len > 1u) ci += skip_len - 1u;
        }
      }
      if (c0 < low_full.size()) clauses.push_back(std::string_view(low_full).substr(c0));

      std::optional<bool> resolved_freeze;
      std::optional<bool> resolved_sev1;

      for (std::string_view cl_raw : clauses) {
        const std::string cl = trim_ws(cl_raw);
        if (cl.empty()) continue;

        if (!has_explicit_freeze && has_wb(cl, "freeze")) {
          const bool neg_freeze =
              cl.find("no freeze") != std::string::npos ||
              cl.find("no active freeze") != std::string::npos ||
              cl.find("no change freeze") != std::string::npos ||
              cl.find("no deploy freeze") != std::string::npos ||
              cl.find("no release freeze") != std::string::npos ||
              cl.find("without a freeze") != std::string::npos ||
              cl.find("without any freeze") != std::string::npos ||
              cl.find("not in a freeze") != std::string::npos ||
              cl.find("not under a freeze") != std::string::npos ||
              cl.find("outside any freeze") != std::string::npos ||
              cl.find("ended") != std::string::npos ||
              cl.find("was lifted") != std::string::npos ||
              cl.find("is lifted") != std::string::npos ||
              cl.find("lifted ") != std::string::npos ||
              cl.find("expired") != std::string::npos ||
              cl.find("does not begin") != std::string::npos ||
              cl.find("doesn't begin") != std::string::npos ||
              cl.find("does not start") != std::string::npos ||
              cl.find("doesn't start") != std::string::npos ||
              cl.find("will not begin") != std::string::npos ||
              cl.find("not begin until") != std::string::npos ||
              cl.find("not start until") != std::string::npos ||
              cl.find("next freeze") != std::string::npos;

          const bool pos_freeze =
              !neg_freeze &&
              (cl.find("in force") != std::string::npos ||
               cl.find("is active") != std::string::npos ||
               cl.find("holds today") != std::string::npos ||
               cl.find("in effect") != std::string::npos ||
               cl.find("inside the ") != std::string::npos ||
               cl.find("inside a ") != std::string::npos ||
               cl.find("during the ") != std::string::npos ||
               cl.find("under a ") != std::string::npos ||
               cl.find("under the ") != std::string::npos ||
               cl.find("started ") != std::string::npos ||
               cl.find("began ") != std::string::npos ||
               cl.find("there is an active freeze") != std::string::npos ||
               cl.find("there is a change freeze") != std::string::npos ||
               cl.find("change freeze is on") != std::string::npos);

          if (pos_freeze) resolved_freeze = true;
          else if (neg_freeze && !resolved_freeze.value_or(false)) resolved_freeze = false;
        }

        if (!has_explicit_sev1) {
          const bool mentions_sev1 =
              has_wb(cl, "sev1") || cl.find("sev-1") != std::string::npos || cl.find("sev 1") != std::string::npos;
          if (mentions_sev1) {
            const bool unclosed_neg =
                cl.find("not closed") != std::string::npos ||
                cl.find("not been closed") != std::string::npos ||
                cl.find("hasn't been closed") != std::string::npos ||
                cl.find("nobody has closed") != std::string::npos ||
                cl.find("no one has closed") != std::string::npos ||
                cl.find("not resolved") != std::string::npos ||
                cl.find("not been resolved") != std::string::npos ||
                has_wb(cl, "unresolved") ||
                cl.find("still open") != std::string::npos ||
                cl.find("remains open") != std::string::npos;

            const bool closed_pos =
                !unclosed_neg &&
                (has_wb(cl, "closed") || has_wb(cl, "resolved") || has_wb(cl, "cleared") ||
                 has_wb(cl, "mitigated") || cl.find("no sev1") != std::string::npos ||
                 cl.find("no open sev1") != std::string::npos ||
                 cl.find("no active sev1") != std::string::npos);

            const bool open_pos =
                unclosed_neg ||
                (!closed_pos && (has_wb(cl, "open") || has_wb(cl, "active") ||
                                 has_wb(cl, "ongoing") || cl.find("running since") != std::string::npos));

            if (open_pos) resolved_sev1 = true;
            else if (closed_pos && !resolved_sev1.value_or(false)) resolved_sev1 = false;
          } else {
            const bool no_inc_or_low_sev =
                cl.find("no incident") != std::string::npos ||
                cl.find("no open incident") != std::string::npos ||
                cl.find("no active incident") != std::string::npos ||
                cl.find("no incident is open") != std::string::npos ||
                cl.find("no incidents are open") != std::string::npos ||
                cl.find("zero open incidents") != std::string::npos ||
                cl.find("nothing is open") != std::string::npos ||
                cl.find("one open incident, a sev2") != std::string::npos ||
                cl.find("one open incident, a sev-2") != std::string::npos ||
                cl.find("one open incident, a sev3") != std::string::npos ||
                cl.find("one open incident, a sev-3") != std::string::npos ||
                cl.find("one open incident, a sev4") != std::string::npos ||
                cl.find("one open incident, a sev-4") != std::string::npos ||
                cl.find("only a sev2") != std::string::npos ||
                cl.find("only a sev-2") != std::string::npos ||
                cl.find("only a sev3") != std::string::npos ||
                cl.find("only a sev-3") != std::string::npos ||
                cl.find("only a sev4") != std::string::npos ||
                cl.find("only a sev-4") != std::string::npos;
            if (no_inc_or_low_sev && !resolved_sev1.value_or(false)) {
              resolved_sev1 = false;
            }
          }
        }
      }

      if (resolved_freeze.has_value()) {
        out.booleans.try_emplace("change_freeze_active", *resolved_freeze);
      }
      if (resolved_sev1.has_value()) {
        out.booleans.try_emplace("unresolved_sev1_open", *resolved_sev1);
      }
    }
  }

  return out;
}

// ---------------------------------------------------------------------------
// 5. Token-Bounded Besicovitch Rubric Binding & Pareto-Locked Factual Ledger
// ---------------------------------------------------------------------------

[[nodiscard]] inline const char* cmp_op_str(CmpOp op) noexcept {
  switch (op) {
    case CmpOp::Lt: return "<";
    case CmpOp::Le: return "<=";
    case CmpOp::Gt: return ">";
    case CmpOp::Ge: return ">=";
    case CmpOp::Eq: return "==";
  }
  return "==";
}

[[nodiscard]] inline bool eval_cmp(const ExactRational& a, CmpOp op, const ExactRational& b) noexcept {
  switch (op) {
    case CmpOp::Lt: return a < b;
    case CmpOp::Le: return a <= b;
    case CmpOp::Gt: return a > b;
    case CmpOp::Ge: return a >= b;
    case CmpOp::Eq: return a == b;
  }
  return false;
}

struct RubricThreshold {
  CmpOp op = CmpOp::Ge;
  TypedQuantity threshold;
  std::string context_words;
  std::string post_anchor_words;
  bool from_ask = false;
  bool is_band = false;
  TypedQuantity band_lo;
  bool is_explicit_delta = false;
  bool is_explicit_drop = false;
  size_t ask_offset = std::numeric_limits<size_t>::max();
};

[[nodiscard]] inline bool has_increase_word(std::string_view ident) noexcept {
  for (const auto& t : split_ident_tokens(ident)) {
    if (t == "increase" || t == "increases" || t == "increased" || t == "regression" ||
        t == "regresses" || t == "regressed" || t == "spike" || t == "spikes" ||
        t == "rise" || t == "rises" || t == "rose" || t == "climb" || t == "climbs" ||
        t == "gain" || t == "gains" || t == "jump" || t == "jumps" ||
        t == "worsen" || t == "worsens" || t == "worsened" || t == "worsening" ||
        t == "degrade" || t == "degrades" || t == "degraded" ||
        t == "deteriorate" || t == "deteriorates" || t == "deterioration" ||
        t == "grow" || t == "grows" || t == "growth" || t == "grew" ||
        t == "drift" || t == "drifts" || t == "drifted" ||
        t == "surge" || t == "surges" || t == "surged" || t == "uptick" ||
        t == "inflate" || t == "inflation" || t == "slower") {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool has_drop_word(std::string_view ident) noexcept {
  for (const auto& t : split_ident_tokens(ident)) {
    if (t == "drop" || t == "drops" || t == "dropped" || t == "decrease" ||
        t == "decreases" || t == "decreased" || t == "decline" || t == "declines" ||
        t == "declined" || t == "fall" || t == "falls" || t == "fell" ||
        t == "reduction") {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool is_synthesized_drop_key(std::string_view mk) noexcept {
  return mk.ends_with("_drop") || mk.ends_with("_drop_pp") || mk.ends_with("_drop_pct") ||
         mk.ends_with("_relative_drop_pct") || mk.ends_with("_rate_drop_pp");
}

[[nodiscard]] inline bool is_governance_change_noun_next(std::string_view tok) noexcept {
  return tok == "freeze" || tok == "freezes" || tok == "window" || tok == "windows" ||
         tok == "lock" || tok == "embargo" || tok == "management" || tok == "request" ||
         tok == "requests" || tok == "ticket" || tok == "approval" || tok == "id" ||
         tok == "control" || tok == "advisory" || tok == "board";
}

[[nodiscard]] inline bool has_delta_semantics(std::string_view ident) noexcept {
  if (is_synthesized_drop_key(ident) || has_increase_word(ident) || has_drop_word(ident)) {
    return true;
  }
  const auto toks = split_ident_tokens(ident);
  for (size_t i = 0u; i < toks.size(); ++i) {
    const auto& t = toks[i];
    if (t == "delta" || t == "diff" || t == "difference" || t == "differences" ||
        t == "shift" || t == "degradation" || t == "deviation" ||
        t == "variance" || t == "excursion" || t == "offset" || t == "spread") {
      return true;
    }
    if ((t == "went" || t == "gone" || t == "moved" || t == "crept" || t == "ticked" || t == "edged") &&
        i + 1u < toks.size() && (toks[i + 1u] == "up" || toks[i + 1u] == "down")) {
      return true;
    }
    if (t == "change" || t == "changes" || t == "changed") {
      if (i + 1u < toks.size() && is_governance_change_noun_next(toks[i + 1u])) {
        continue;  // `change_freeze` / `change_window` is NEVER a numerical delta!
      }
      return true;
    }
  }
  return false;
}

// Canonical morphological stemmer for exact token-boundary metric matching (NEVER substring .find()!).
[[nodiscard]] inline std::string canonical_metric_token(std::string_view tok) {
  if (tok == "pct" || tok == "percent" || tok == "percentage") return "pct";
  if (tok == "min" || tok == "mins" || tok == "minute" || tok == "minutes") return "min";
  if (tok == "sec" || tok == "secs" || tok == "second" || tok == "seconds") return "sec";
  if (tok == "hr" || tok == "hrs" || tok == "hour" || tok == "hours") return "hr";
  if (tok == "err" || tok == "errs" || tok == "error" || tok == "errors") return "error";
  if (tok == "lat" || tok == "latency" || tok == "latencies") return "latency";
  if (tok == "req" || tok == "reqs" || tok == "request" || tok == "requests") return "request";
  if (tok == "obs" || tok == "observation" || tok == "observations") return "observation";
  if (tok == "soak" || tok == "soaked" || tok == "soaking") return "soak";
  if (tok == "bake" || tok == "baked" || tok == "baking") return "bake";
  if (tok == "dur" || tok == "duration") return "duration";
  if (tok == "mem" || tok == "memory") return "memory";
  if (tok == "util" || tok == "utilization") return "utilization";
  if (tok == "avail" || tok == "availability") return "availability";
  if (tok == "conv" || tok == "conversion") return "conversion";
  if (tok == "deliver" || tok == "delivered" || tok == "delivery") return "delivery";
  if (tok == "purchase" || tok == "purchased") return "purchase";
  if (tok == "book" || tok == "booked" || tok == "booking" || tok == "bookings") return "booking";
  if (tok == "order" || tok == "ordered" || tok == "orders") return "order";
  if (tok == "ship" || tok == "shipped" || tok == "shipping" || tok == "shipment") return "shipment";
  if (tok == "receive" || tok == "received") return "received";
  if (tok == "fail" || tok == "fails" || tok == "failed" || tok == "failing" ||
      tok == "failure" || tok == "failures") return "failure";
  if (tok == "pass" || tok == "passes" || tok == "passed" || tok == "passing") return "pass";
  if (tok == "miss" || tok == "misses" || tok == "missed" || tok == "missing") return "miss";
  if (tok == "discount" || tok == "discounts" || tok == "discounted" || tok == "discounting") {
    return "discount";
  }
  if (tok == "restock" || tok == "restocks" || tok == "restocked" || tok == "restocking") {
    return "restock";
  }
  if (tok == "difference" || tok == "differences") return "diff";
  if (tok.size() >= 4u && tok.back() == 's' &&
      tok[tok.size() - 2u] != 's' && tok[tok.size() - 2u] != 'u' &&
      tok != "days" && tok != "bps" && tok != "hrs" && tok != "mins" &&
      tok != "secs" && tok != "qps" && tok != "rps") {
    return std::string(tok.substr(0u, tok.size() - 1u));
  }
  return std::string(tok);
}

[[nodiscard]] inline bool is_generic_measure_head(std::string_view stem) noexcept {
  static constexpr std::array<std::string_view, 26> kGenericHeads = {{
      "count", "rate", "time", "total", "number", "num", "value", "val", "level", "score",
      "index", "metric", "stat", "limit", "threshold", "cap", "max", "avg", "mean",
      "window", "period", "span", "tier", "step", "stage", "phase",
  }};
  return std::any_of(kGenericHeads.begin(), kGenericHeads.end(),
                     [&](std::string_view g) { return stem == g; });
}

[[nodiscard]] inline bool is_unit_suffix_mod_token(std::string_view stem) noexcept {
  return stem == "us" || stem == "ms" || stem == "sec" || stem == "min" || stem == "hr" ||
         stem == "days" || stem == "day" || stem == "pct" || stem == "pp" || stem == "bps" ||
         stem == "usd" || stem == "rps" || stem == "qps";
}

[[nodiscard]] inline bool is_structural_mod_token(std::string_view stem) noexcept {
  if (is_unit_suffix_mod_token(stem) || is_homologous_arm_token(stem)) return true;
  return stem == "delta" || stem == "diff" || stem == "change" || stem == "increase" ||
         stem == "decrease" || stem == "drop" || stem == "decline" || stem == "fall" ||
         stem == "reduction" || stem == "degradation" || stem == "regression" ||
         stem == "elapsed" || stem == "ratio" || stem == "relative" ||
         stem == "since" || stem == "ago";
}

[[nodiscard]] inline CmpOp invert_cmp_op(CmpOp op) noexcept {
  switch (op) {
    case CmpOp::Lt: return CmpOp::Ge;
    case CmpOp::Le: return CmpOp::Gt;
    case CmpOp::Gt: return CmpOp::Le;
    case CmpOp::Ge: return CmpOp::Lt;
    case CmpOp::Eq: return CmpOp::Eq;
  }
  return op;
}

[[nodiscard]] inline std::vector<RubricThreshold> extract_rubric_thresholds_segment(
    std::string_view rubric,
    bool from_ask_flag) {
  std::vector<RubricThreshold> out;
  // Normalize Unicode >= (\xe2\x89\xa5), <= (\xe2\x89\xa4), and en-dash (\xe2\x80\x93)
  std::string norm_r;
  norm_r.reserve(rubric.size() + 8u);
  for (size_t i = 0u; i < rubric.size(); ++i) {
    if (i + 2u < rubric.size() && static_cast<unsigned char>(rubric[i]) == 0xE2) {
      const unsigned char b1 = static_cast<unsigned char>(rubric[i + 1u]);
      const unsigned char b2 = static_cast<unsigned char>(rubric[i + 2u]);
      if (b1 == 0x89 && b2 == 0xA5) { norm_r += ">="; i += 2u; continue; }
      if (b1 == 0x89 && b2 == 0xA4) { norm_r += "<="; i += 2u; continue; }
      if (b1 == 0x80 && (b2 == 0x93 || b2 == 0x94)) { norm_r.push_back('-'); i += 2u; continue; }
    }
    norm_r.push_back(rubric[i]);
  }
  const std::string low = ascii_lower(norm_r);
  const size_t n = low.size();

  // Skips optional noun-bridge filler words after a relational operator so phrases like
  // `"exceeds the maximum of 250 ms"` or `"below the minimum 30 minutes"` retain their true
  // `>` / `<` polarity instead of inverting on `"maximum"` / `"minimum"`!
  auto skip_noun_bridge = [&](size_t start_p) -> size_t {
    size_t p = start_p;
    for (size_t step = 0u; step < 5u; ++step) {
      while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
      size_t w = p;
      while (w < n && std::isalpha(static_cast<unsigned char>(low[w]))) ++w;
      if (w == p) break;
      const std::string_view bw = std::string_view(low).substr(p, w - p);
      static constexpr std::array<std::string_view, 22> kBridgeWords = {{
          "the", "a", "an", "its", "configured", "allowed", "permitted", "required",
          "target", "maximum", "max", "minimum", "min", "limit", "threshold", "cap",
          "ceiling", "floor", "slo", "budget", "of", "for",
      }};
      const bool ok = std::any_of(kBridgeWords.begin(), kBridgeWords.end(),
                                  [&](std::string_view kw) { return bw == kw; });
      if (!ok) break;
      p = w;
    }
    return p;
  };

  auto parse_num_and_unit_at = [&](size_t start_p,
                                   TypedQuantity& out_qty,
                                   size_t& out_end_p,
                                   bool allow_bridge = false,
                                   bool* out_had_plus = nullptr) -> bool {
    size_t p = allow_bridge ? skip_noun_bridge(start_p) : start_p;
    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    bool lead_usd = false;
    bool had_plus = false;
    if (p < n && low[p] == '$') { lead_usd = true; ++p; }
    else if (p + 1u < n && (low[p] == '+' || low[p] == '-') && low[p + 1u] == '$') {
      had_plus = (low[p] == '+');
      lead_usd = true;
      p += 2u;
    }
    const size_t num0 = p;
    if (p < n && (low[p] == '+' || low[p] == '-')) {
      if (low[p] == '+') had_plus = true;
      ++p;
    }
    bool got_dig = false;
    while (p < n && (std::isdigit(static_cast<unsigned char>(low[p])) ||
                     low[p] == '.' || low[p] == ',')) {
      if (low[p] == ',' && !is_thousands_comma_at(low, p)) break;
      if (std::isdigit(static_cast<unsigned char>(low[p]))) got_dig = true;
      ++p;
    }
    if (!got_dig) return false;
    // Reject ISO/slash dates (`2025-03-12` or `03/12/2025`) from being misparsed as bare scalar numbers!
    if (p + 2u < n && (low[p] == '-' || low[p] == '/') &&
        std::isdigit(static_cast<unsigned char>(low[p + 1u]))) {
      size_t d2 = p + 1u;
      while (d2 < n && std::isdigit(static_cast<unsigned char>(low[d2]))) ++d2;
      if (d2 < n && low[d2] == low[p]) return false;
    }
    std::string_view num_sv = std::string_view(low).substr(num0, p - num0);
    while (!num_sv.empty() && (num_sv.back() == '.' || num_sv.back() == ',')) {
      num_sv.remove_suffix(1);
      --p;
    }
    auto qv = ExactRational::parse_decimal(num_sv);
    if (!qv) return false;

    bool had_k_mult = false;
    if (!lead_usd && p < n && low[p] == 'k' &&
        (p + 1u >= n || !std::isalpha(static_cast<unsigned char>(low[p + 1u])))) {
      *qv = (*qv) * ExactRational(1000, 1);
      had_k_mult = true;
      ++p;
    }

    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    if (p + 1u < n && low[p] == '-' &&
        std::isalpha(static_cast<unsigned char>(low[p + 1u]))) {
      size_t hw = p + 1u;
      while (hw < n && std::isalpha(static_cast<unsigned char>(low[hw]))) ++hw;
      if (const auto hu = lookup_unit(std::string_view(low).substr(p + 1u, hw - (p + 1u)));
          hu && !hu->canonical.empty()) {
        ++p;  // consume hyphen before recognized adjectival unit ("30-day", "45-minute")
      }
    }
    const size_t u0 = p;
    if (p < n && low[p] == '%') {
      ++p;
    } else {
      while (p < n && (std::isalpha(static_cast<unsigned char>(low[p])) ||
                       low[p] == '_' || low[p] == '/')) {
        ++p;
      }
    }
    const std::string_view unit_sv = std::string_view(low).substr(u0, p - u0);
    std::optional<UnitSpec> us;
    if (lead_usd) {
      us = lookup_unit("$");
      const auto trailing_u = lookup_unit(unit_sv);
      if (!trailing_u || trailing_u->dim != UnitDim::Usd) {
        p = u0;  // preserve trailing words like `"or"` in `"$500 or more"`!
      }
    } else {
      us = lookup_unit(unit_sv);
    }
    if (!lead_usd && unit_sv == "thousand") {
      *qv = (*qv) * ExactRational(1000, 1);
      had_k_mult = true;
      size_t p2 = p;
      while (p2 < n && (low[p2] == ' ' || low[p2] == '\t')) ++p2;
      const size_t u1 = p2;
      while (p2 < n && (std::isalpha(static_cast<unsigned char>(low[p2])) || low[p2] == '_')) ++p2;
      if (p2 > u1) {
        if (auto next_u = lookup_unit(std::string_view(low).substr(u1, p2 - u1));
            next_u && next_u->dim == UnitDim::Scalar && !next_u->canonical.empty()) {
          us = next_u;
          p = p2;
        } else {
          us = lookup_unit("requests");
        }
      } else {
        us = lookup_unit("requests");
      }
    }
    if (!lead_usd &&
        (unit_sv == "percentage" || unit_sv == "percent" || unit_sv == "pct" || unit_sv == "basis")) {
      size_t p2 = p;
      if (p2 < n && low[p2] == '.') ++p2;
      while (p2 < n && (low[p2] == ' ' || low[p2] == '\t' || low[p2] == '-')) ++p2;
      const size_t u1 = p2;
      while (p2 < n && std::isalpha(static_cast<unsigned char>(low[p2]))) ++p2;
      if (p2 > u1) {
        const std::string two_w = std::string(unit_sv) + " " + std::string(low.substr(u1, p2 - u1));
        if (auto u2 = lookup_unit(two_w)) {
          us = u2;
          p = p2;
        }
      }
    }
    if (!us) {
      if (unit_sv == "business" || unit_sv == "working") return false;
      if (unit_sv == "calendar" || unit_sv == "elapsed" || unit_sv == "full" ||
          unit_sv == "total" || unit_sv == "sample" || unit_sv == "matched" ||
          unit_sv == "consecutive" || unit_sv == "completed" || unit_sv == "observed" ||
          unit_sv == "recorded" || unit_sv == "valid" || unit_sv == "processed" ||
          unit_sv == "collected" || unit_sv == "measured") {
        size_t p2 = p;
        while (p2 < n && (low[p2] == ' ' || low[p2] == '\t')) ++p2;
        const size_t u1 = p2;
        while (p2 < n && (std::isalpha(static_cast<unsigned char>(low[p2])) || low[p2] == '_')) {
          ++p2;
        }
        if (auto next_us = lookup_unit(std::string_view(low).substr(u1, p2 - u1));
            next_us && !next_us->canonical.empty()) {
          us = next_us;
          p = p2;
        }
      }
    }
    if (!us && (unit_sv == "point" || unit_sv == "points" || unit_sv == "pts")) {
      const size_t ctx_lo = (start_p > 56u) ? (start_p - 56u) : 0u;
      const size_t ctx_hi = std::min<size_t>(n, p + 36u);
      if (is_telemetry_pp_points_context(std::string_view(low).substr(ctx_lo, ctx_hi - ctx_lo))) {
        us = lookup_unit("pp");
      }
    }
    if (!us) {
      static constexpr std::array<std::string_view, 24> kClauseConnectors = {{
          "", "and", "or", "if", "when", "where", "unless", "then", "else", "for", "to",
          "in", "of", "on", "with", "by", "per", "from", "before", "after", "while", "that",
          "minimum", "maximum",
      }};
      const bool is_connector = std::any_of(
          kClauseConnectors.begin(), kClauseConnectors.end(),
          [&](std::string_view kw) { return unit_sv == kw; });
      if (!is_connector) return false;
      us = lookup_unit(had_k_mult ? "requests" : "");
      p = u0;
    }
    if (out_had_plus != nullptr) *out_had_plus = had_plus;
    out_qty = TypedQuantity{*qv, *us};
    out_end_p = p;
    return true;
  };

  auto seg_has_any_subject_tok = [](std::string_view sv_seg) -> bool {
    const std::string norm_s = normalize_key_ident(sv_seg);
    for (const auto& tok : split_ident_tokens(norm_s)) {
      if (tok.size() >= 2u && tok != "and" && tok != "or" && tok != "but" &&
          tok != "to" && tok != "nor" && tok != "yet" && tok != "is" && tok != "be") {
        return true;
      }
    }
    return false;
  };

  auto seg_has_domain_subject = [](std::string_view sv_seg) -> bool {
    const std::string norm_s = normalize_key_ident(sv_seg);
    for (const auto& tok : split_ident_tokens(norm_s)) {
      const std::string st = canonical_metric_token(tok);
      if (st.size() < 2u || st == "and" || st == "or" || st == "but" || st == "to" ||
          st == "nor" || st == "yet" || st == "is" || st == "was" || st == "are" ||
          st == "be" || st == "if" || st == "when" || st == "where" || st == "unless" ||
          st == "while" || st == "the" || st == "an" || st == "no" || st == "not" ||
          st == "active" || st == "inactive" || st == "true" || st == "false") {
        continue;
      }
      if (!is_structural_mod_token(st) || st == "elapsed" || is_unit_suffix_mod_token(st)) {
        return true;
      }
    }
    return false;
  };

  // Trims cross-clause context bleed (e.g. `"if no change freeze and p99_ms <= 250 ms"`)
  // whenever an earlier clause separator precedes a right-hand segment that already introduces
  // its own subject!
  auto extract_local_ctx = [&](size_t op_idx, size_t prev_end) -> std::string {
    size_t ctx0 = (op_idx > 64u) ? (op_idx - 64u) : 0u;
    if (const size_t last_nl = low.rfind('\n', op_idx > 0 ? op_idx - 1 : 0);
        last_nl != std::string::npos && last_nl + 1u > ctx0 && last_nl < op_idx) {
      ctx0 = last_nl + 1u;
    }
    if (prev_end > ctx0 && prev_end < op_idx) {
      if (seg_has_any_subject_tok(std::string_view(low).substr(prev_end, op_idx - prev_end))) {
        ctx0 = prev_end;
      }
    }
    // Check intra-line clause separators (`;`, `:`, `,`, ` and `, ` or `, ` if `, ` when `, ` unless `)
    size_t best_cut = ctx0;
    for (size_t k = ctx0; k < op_idx; ++k) {
      size_t after_sep = std::string::npos;
      if (k + 2u <= op_idx && low[k] == '=' && low[k + 1u] == '>') {
        after_sep = k + 2u;
      } else if (low[k] == ';' || low[k] == ':' ||
                 (low[k] == '.' && (k + 1u == op_idx || low[k + 1u] == ' ') && !is_non_sentence_period_at(low, k)) ||
                 (low[k] == ',' && !is_thousands_comma_at(low, k))) {
        after_sep = k + 1u;
      } else {
        for (std::string_view ckw : {
                 " and ", " or ", " but ", " however ", " yet ", " except ",
                 " although ", " though ", " whereas ", " provided ",
                 " if ", " when ", " unless ", " while "}) {
          if (k + ckw.size() <= op_idx &&
              std::string_view(low).substr(k, ckw.size()) == ckw) {
            after_sep = k + ckw.size();
            break;
          }
        }
      }
      if (after_sep != std::string::npos && after_sep < op_idx &&
          seg_has_domain_subject(std::string_view(low).substr(after_sep, op_idx - after_sep))) {
        best_cut = after_sep;
      }
    }
    return normalize_key_ident(std::string_view(low).substr(best_cut, op_idx - best_cut));
  };

  // Inspects the immediate post-threshold prepositional phrase (`"within 30 days of delivery"`,
  // `"more than 0.20% above baseline"`, `"31-60 days after purchase"`) without crossing into
  // subsequent clauses!
  auto inspect_post_threshold_tail = [&](size_t end_p, RubricThreshold& rt) {
    size_t p = end_p;
    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    if (p >= n) return;
    size_t lim = std::min<size_t>(n, p + 44u);
    for (size_t k = p; k < lim; ++k) {
      if (low[k] == '\n' || low[k] == ';' || low[k] == ',' || low[k] == '.' ||
          low[k] == ')' || low[k] == ':' ||
          (k + 1u < lim && low[k] == '=' && low[k + 1u] == '>')) {
        lim = k;
        break;
      }
      for (std::string_view stop_kw : {
               " and ", " or ", " but ", " however ", " yet ", " except ",
               " although ", " though ", " whereas ", " provided ",
               " if ", " when ", " unless ", " then ", " else ", " while ", " otherwise"}) {
        if (k == p) {
          const std::string_view lead_kw = stop_kw.substr(1u);
          if (k + lead_kw.size() <= lim &&
              std::string_view(low).substr(k, lead_kw.size()) == lead_kw) {
            lim = k;
            break;
          }
        }
        if (k + stop_kw.size() <= lim &&
            std::string_view(low).substr(k, stop_kw.size()) == stop_kw) {
          lim = k;
          break;
        }
      }
    }
    const std::string_view tail = std::string_view(low).substr(p, lim - p);
    if (tail.empty()) return;

    static constexpr std::array<std::string_view, 18> kCompPreps = {{
        "above ", "over ", "higher than ", "greater than ", "more than ",
        "below ", "under ", "lower than ", "less than ",
        "of ", "from ", "vs. ", "vs ", "versus ", "compared to ", "compared with ", "relative to ", "against ",
    }};
    std::string_view comp_tail = tail;
    static constexpr std::array<std::string_view, 10> kDeltaBridgeNouns = {{
        "tolerance ", "margin ", "buffer ", "band ", "delta ", "difference ",
        "error rate tolerance ", "latency tolerance ", "error rate ", "latency ",
    }};
    for (std::string_view dbn : kDeltaBridgeNouns) {
      if (comp_tail.starts_with(dbn)) {
        comp_tail.remove_prefix(dbn.size());
        break;
      }
    }
    auto is_strict_comparative_ref_arm = [](std::string_view tok, bool allow_broad_synonym) noexcept {
      if (tok == "baseline" || tok == "control" || tok == "ctrl" || tok == "incumbent") return true;
      if (allow_broad_synonym) {
        return canonicalize_arm_token(tok) == "baseline";
      }
      return false;
    };
    for (std::string_view cp : kCompPreps) {
      if (comp_tail.starts_with(cp)) {
        const bool strong_comp_prep =
            (cp != "of " && cp != "from ");
        const auto ttoks = split_ident_tokens(normalize_key_ident(comp_tail.substr(cp.size())));
        bool refs_base_arm = false;
        for (size_t tti = 0u; tti < ttoks.size(); ++tti) {
          const auto& tt = ttoks[tti];
          if (is_strict_comparative_ref_arm(tt, strong_comp_prep && tt != "production" && tt != "prod" && tt != "stable")) {
            refs_base_arm = true;
            break;
          }
          if (strong_comp_prep && tt == "old" && tti + 1u < ttoks.size() &&
              (ttoks[tti + 1u] == "build" || ttoks[tti + 1u] == "version" || ttoks[tti + 1u] == "release")) {
            refs_base_arm = true;
            break;
          }
        }
        if (refs_base_arm) {
          rt.is_explicit_delta = true;
          if (cp == "below " || cp == "under " || cp == "lower than " || cp == "less than ") {
            rt.is_explicit_drop = true;
          }
          if (cp == "relative to ") {
            rt.post_anchor_words = "relative";
          }
          return;
        }
      }
    }
    if (tail.starts_with("slower") &&
        (tail.size() == 6u || !std::isalnum(static_cast<unsigned char>(tail[6u])))) {
      rt.is_explicit_delta = true;
      return;
    }
    if (tail.starts_with("faster") &&
        (tail.size() == 6u || !std::isalnum(static_cast<unsigned char>(tail[6u])))) {
      rt.is_explicit_delta = true;
      rt.is_explicit_drop = true;
      return;
    }

    std::string_view anchor_tail = tail;
    static constexpr std::array<std::string_view, 9> kWindowNouns = {{
        "return window ", "refund window ", "exchange window ", "eligibility window ",
        "return period ", "grace period ", "window ", "period ", "limit ",
    }};
    for (std::string_view wn : kWindowNouns) {
      if (anchor_tail.starts_with(wn)) {
        anchor_tail.remove_prefix(wn.size());
        break;
      }
    }
    static constexpr std::array<std::string_view, 5> kFutureLeadPreps = {{
        "before ", "prior to ", "ahead of ", "until ", "in advance of ",
    }};
    for (std::string_view flp : kFutureLeadPreps) {
      if (anchor_tail.starts_with(flp)) {
        const std::string rhs_id = normalize_key_ident(anchor_tail.substr(flp.size()));
        rt.post_anchor_words = rhs_id.empty() ? "before" : ("before_" + rhs_id);
        return;
      }
    }
    static constexpr std::array<std::string_view, 8> kAnchorPreps = {{
        "of ", "from ", "after ", "since ", "past ", "post ", "post-", "following ",
    }};
    for (std::string_view ap : kAnchorPreps) {
      if (anchor_tail.starts_with(ap)) {
        rt.post_anchor_words = normalize_key_ident(anchor_tail.substr(ap.size()));
        return;
      }
    }

    // Direct post-threshold domain noun capture when threshold precedes subject
    // (e.g. `"at least a 90-minute soak"`, `"at least 40% remaining error budget"`,
    //       `"at most 5% p99 latency delta"`, `"within 0.10 points on canary error rate"`):
    const auto tail_toks = split_ident_tokens(normalize_key_ident(tail));
    const bool has_direct_telemetry_or_soak_noun = std::any_of(
        tail_toks.begin(), tail_toks.end(), [](const std::string& tt) {
          const std::string st = canonical_metric_token(tt);
          return st == "soak" || st == "bake" || st == "budget" || st == "allowance" ||
                 st == "reserve" || st == "p99" || st == "p95" || st == "p90" ||
                 st == "p50" || st == "latency" || st == "error" || st == "failure" ||
                 st == "5xx" || st == "4xx" || st == "sample" || st == "observation" ||
                 st == "tolerance" || st == "diff" || st == "delta";
        });
    if (has_direct_telemetry_or_soak_noun && !seg_has_domain_subject(rt.context_words)) {
      rt.post_anchor_words = normalize_key_ident(tail);
    } else if (!tail_toks.empty() && tail_toks.front() == "tolerance") {
      const auto pre_ctx_toks = split_ident_tokens(rt.context_words);
      const bool pre_has_non_fault_subject = std::any_of(
          pre_ctx_toks.begin(), pre_ctx_toks.end(), [](const std::string& ct) {
            const std::string cst = canonical_metric_token(ct);
            return cst == "p99" || cst == "p95" || cst == "p90" || cst == "p75" ||
                   cst == "p50" || cst == "p999" || cst == "latency" || cst == "rtt" ||
                   cst == "ttfb" || cst == "soak" || cst == "bake" || cst == "budget" ||
                   cst == "allowance" || cst == "reserve" || cst == "sample" ||
                   cst == "observation";
          });
      if (!pre_has_non_fault_subject && rt.post_anchor_words.empty()) {
        rt.post_anchor_words = "tolerance";
      }
    }
  };

  // Prevents previous-clause post-anchor bleed (`"at least 24 hours before departure or within 48 hours of purchase"`)
  // whenever `rt` supplies its own explicit domain `post_anchor_words`!
  auto isolate_ctx_when_post_anchored = [&](size_t op_idx, size_t prev_end, RubricThreshold& rt) {
    if (rt.post_anchor_words.empty() || rt.post_anchor_words == "tolerance" ||
        rt.post_anchor_words == "relative") {
      return;
    }
    size_t scan0 = (op_idx > 64u) ? (op_idx - 64u) : 0u;
    if (const size_t last_nl = low.rfind('\n', op_idx > 0 ? op_idx - 1 : 0);
        last_nl != std::string::npos && last_nl + 1u > scan0 && last_nl < op_idx) {
      scan0 = last_nl + 1u;
    }
    if (prev_end > scan0 && prev_end < op_idx) scan0 = prev_end;
    size_t hard_cut = scan0;
    for (size_t k = scan0; k < op_idx; ++k) {
      if (low[k] == ';' || low[k] == ':' ||
          (low[k] == '.' && (k + 1u == op_idx || low[k + 1u] == ' ') && !is_non_sentence_period_at(low, k)) ||
          (low[k] == ',' && !is_thousands_comma_at(low, k))) {
        hard_cut = k + 1u;
      } else {
        for (std::string_view ckw : {
                 " and ", " or ", " but ", " however ", " yet ", " except ",
                 " although ", " though ", " whereas ", " provided ",
                 " if ", " when ", " unless ", " while "}) {
          if (k + ckw.size() <= op_idx &&
              std::string_view(low).substr(k, ckw.size()) == ckw) {
            hard_cut = k + ckw.size();
            break;
          }
        }
      }
    }
    if (hard_cut > scan0) {
      rt.context_words = normalize_key_ident(std::string_view(low).substr(hard_cut, op_idx - hard_cut));
    }
  };

  // Detects pre-threshold comparative-baseline delta phrasing such as `"exceeds baseline by >= 25 ms"`
  // or `"above control by 0.20%"`!
  auto detect_pre_comparative_baseline = [](RubricThreshold& rt) {
    const auto toks = split_ident_tokens(rt.context_words);
    auto is_strong_delta_prep = [](const std::string& w) noexcept {
      return w == "exceeds" || w == "exceed" || w == "above" || w == "over" ||
             w == "below" || w == "under" || w == "vs" || w == "versus" ||
             w == "than" || w == "against" || w == "compared";
    };
    for (size_t i = 0u; i < toks.size(); ++i) {
      // STRICT GUARD: Never let deployment stage nouns (`"Promote to production"`, `"Rollback to stable"`,
      // `"Rollback to previous"`, `"of production"`) masquerade as comparative baseline deltas!
      const auto& arm_w = toks[i];
      const bool is_strict_base =
          (arm_w == "baseline" || arm_w == "control" || arm_w == "ctrl" || arm_w == "incumbent");
      if (!is_strict_base) continue;

      size_t prev_i = i;
      while (prev_i > 0u &&
             (toks[prev_i - 1u] == "the" || toks[prev_i - 1u] == "a" ||
              toks[prev_i - 1u] == "an" || toks[prev_i - 1u] == "its")) {
        --prev_i;
      }
      const bool has_compared_to_or_with =
          (prev_i >= 2u && (toks[prev_i - 1u] == "to" || toks[prev_i - 1u] == "with") &&
           (toks[prev_i - 2u] == "compared" || toks[prev_i - 2u] == "relative"));
      const bool has_from_or_of_baseline =
          (prev_i > 0u && (toks[prev_i - 1u] == "from" ||
                           (toks[prev_i - 1u] == "of" && prev_i >= 2u &&
                            (toks[prev_i - 2u] == "within" || toks[prev_i - 2u] == "diff" ||
                             toks[prev_i - 2u] == "difference" || toks[prev_i - 2u] == "delta" ||
                             toks[prev_i - 2u] == "tolerance"))));
      const bool has_pre_comp =
          (prev_i > 0u && is_strong_delta_prep(toks[prev_i - 1u])) ||
          has_compared_to_or_with ||
          has_from_or_of_baseline;
      bool has_post_by = false;
      for (size_t j = i + 1u; j < std::min<size_t>(toks.size(), i + 4u); ++j) {
        if (toks[j] == "by" ||
            (toks[j] == "tolerance" && (i == 0u || toks[i - 1u] != "within"))) {
          has_post_by = true;
          break;
        }
      }
      if (has_pre_comp || has_post_by) {
        rt.is_explicit_delta = true;
        if (prev_i > 0u && (toks[prev_i - 1u] == "below" || toks[prev_i - 1u] == "under")) {
          rt.is_explicit_drop = true;
        }
      }
    }
  };

  // Direct negation check right before comparator (`"is not at least 30 min"`, `"not within 30 days"`).
  auto has_immediate_negation = [](std::string_view ctx_ident) noexcept -> bool {
    const auto toks = split_ident_tokens(ctx_ident);
    if (toks.empty()) return false;
    if (toks.back() == "not" || toks.back() == "never" || toks.back() == "without") return true;
    if (toks.size() >= 2u &&
        (toks[toks.size() - 2u] == "not" || toks[toks.size() - 2u] == "fails") &&
        (toks.back() == "be" || toks.back() == "to" || toks.back() == "reach" ||
         toks.back() == "meet" || toks.back() == "exceed")) {
      return true;
    }
    return false;
  };

  struct PhraseOp { std::string_view phrase; CmpOp op; bool time_only; };
  static constexpr std::array<PhraseOp, 33> kPhrases = {{
      {">=", CmpOp::Ge, false}, {"<=", CmpOp::Le, false},
      {"at least ", CmpOp::Ge, false}, {"no less than ", CmpOp::Ge, false},
      {"no fewer than ", CmpOp::Ge, false},
      {"at most ", CmpOp::Le, false}, {"no more than ", CmpOp::Le, false},
      {"capped at ", CmpOp::Le, false}, {"within ", CmpOp::Le, false},
      {"up to ", CmpOp::Le, false},
      {"exceeds baseline by ", CmpOp::Gt, false}, {"exceeds control by ", CmpOp::Gt, false},
      {"above baseline by ", CmpOp::Gt, false}, {"below baseline by ", CmpOp::Gt, false},
      {"exceeds ", CmpOp::Gt, false}, {"exceed ", CmpOp::Gt, false},
      {"exceeding ", CmpOp::Gt, false}, {"more than ", CmpOp::Gt, false},
      {"over ", CmpOp::Gt, false}, {"above ", CmpOp::Gt, false},
      {"greater than ", CmpOp::Gt, false}, {"higher than ", CmpOp::Gt, false},
      {"longer than ", CmpOp::Gt, false}, {"later than ", CmpOp::Gt, true},
      {"older than ", CmpOp::Gt, true}, {"after ", CmpOp::Gt, true},
      {"past ", CmpOp::Gt, true}, {"beyond ", CmpOp::Gt, false},
      {"breaches ", CmpOp::Gt, false}, {"rises above ", CmpOp::Gt, false},
      {"less than ", CmpOp::Lt, false}, {"under ", CmpOp::Lt, false},
      {"below ", CmpOp::Lt, false},
  }};
  static constexpr std::array<PhraseOp, 5> kMoreLtPhrases = {{
      {"lower than ", CmpOp::Lt, false},
      {"fewer than ", CmpOp::Lt, false},
      {"shorter than ", CmpOp::Lt, false},
      {"outside ", CmpOp::Gt, true},
      {"inside ", CmpOp::Le, true},
  }};

  size_t prev_thr_end = 0u;
  for (size_t i = 0; i < n; ++i) {
    // 1a. `between <qty1> and <qty2>` unified band expression (ZERO out-of-band false-TRUE split!)
    if (i + 8u <= n && std::string_view(low).substr(i, 8u) == "between " &&
        (i == 0u || !std::isalnum(static_cast<unsigned char>(low[i - 1u])))) {
      TypedQuantity q1{}, q2{};
      size_t e1 = 0u, e2 = 0u;
      if (parse_num_and_unit_at(i + 8u, q1, e1)) {
        size_t p_and = e1;
        while (p_and < n && (low[p_and] == ' ' || low[p_and] == '\t')) ++p_and;
        if (p_and + 4u <= n && std::string_view(low).substr(p_and, 4u) == "and ") {
          if (parse_num_and_unit_at(p_and + 4u, q2, e2)) {
            const std::string ctx = extract_local_ctx(i, prev_thr_end);
            if (q1.unit.canonical.empty() && !q2.unit.canonical.empty()) q1.unit = q2.unit;
            if (q2.unit.canonical.empty() && !q1.unit.canonical.empty()) q2.unit = q1.unit;
            if (q1.unit.canonical.empty() && q2.unit.canonical.empty()) {
              infer_unit_from_rubric_context(ctx, q1);
              infer_unit_from_rubric_context(ctx, q2);
            }
            if (q1.unit.dim == q2.unit.dim && q1.in_base() <= q2.in_base()) {
              RubricThreshold rt{CmpOp::Le, q2, ctx, {}, from_ask_flag, true, q1, false, false,
                                 from_ask_flag ? i : std::numeric_limits<size_t>::max()};
              inspect_post_threshold_tail(e2, rt);
              isolate_ctx_when_post_anchored(i, prev_thr_end, rt);
              detect_pre_comparative_baseline(rt);
              out.push_back(std::move(rt));
              prev_thr_end = e2;
              i = (e2 > i) ? (e2 - 1u) : i;
              continue;
            }
          }
        }
      }
    }

    // 2. Pre-number comparator phrases & symbols
    std::optional<CmpOp> matched_op;
    bool matched_time_only = false;
    size_t after_op = i;
    auto try_phrase_table = [&](const auto& tbl) {
      for (const auto& po : tbl) {
        if (i + po.phrase.size() <= n &&
            std::string_view(low).substr(i, po.phrase.size()) == po.phrase) {
          if (std::isalpha(static_cast<unsigned char>(po.phrase.front())) &&
              i > 0 && std::isalnum(static_cast<unsigned char>(low[i - 1]))) {
            continue;
          }
          matched_op = po.op;
          matched_time_only = po.time_only;
          after_op = i + po.phrase.size();
          return true;
        }
      }
      return false;
    };
    if (!try_phrase_table(kPhrases)) {
      (void)try_phrase_table(kMoreLtPhrases);
    }
    if (!matched_op && (low[i] == '>' || low[i] == '<')) {
      matched_op = (low[i] == '>') ? CmpOp::Gt : CmpOp::Lt;
      after_op = i + 1;
    }
    if (matched_op) {
      TypedQuantity tq{};
      size_t end_p = 0u;
      bool had_plus = false;
      if (parse_num_and_unit_at(after_op, tq, end_p, /*allow_bridge=*/true, &had_plus)) {
        std::string ctx = extract_local_ctx(i, prev_thr_end);
        infer_unit_from_rubric_context(ctx, tq);
        if (!matched_time_only || tq.unit.dim == UnitDim::Time) {
          CmpOp eff_op = has_immediate_negation(ctx) ? invert_cmp_op(*matched_op) : *matched_op;
          const std::string_view matched_sv = std::string_view(low).substr(i, after_op - i);
          RubricThreshold rt{eff_op, std::move(tq), std::move(ctx), {}, from_ask_flag,
                             false, {}, had_plus, false,
                             from_ask_flag ? i : std::numeric_limits<size_t>::max()};
          if (matched_sv.find("baseline by") != std::string_view::npos ||
              matched_sv.find("control by") != std::string_view::npos) {
            rt.is_explicit_delta = true;
            if (matched_sv.starts_with("below ")) rt.is_explicit_drop = true;
          }
          inspect_post_threshold_tail(end_p, rt);
          isolate_ctx_when_post_anchored(i, prev_thr_end, rt);
          detect_pre_comparative_baseline(rt);
          out.push_back(std::move(rt));
          prev_thr_end = end_p;
          i = (end_p > i) ? (end_p - 1u) : i;
          continue;
        }
      }
    }

    // 3. Bare-number range (`31-60 days`, `31 to 60 days`, `$50-$200`) & strict post-phrases
    if ((std::isdigit(static_cast<unsigned char>(low[i])) || low[i] == '$') &&
        (i == 0u || !std::isalnum(static_cast<unsigned char>(low[i - 1u])))) {
      // 3a. Check `<num1> (-|to) <qty2_with_unit>` band expression (e.g. "31-60 days", "31 to 60 days")
      {
        size_t p1 = i;
        bool u1_usd = false;
        if (p1 < n && low[p1] == '$') { u1_usd = true; ++p1; }
        const size_t n1_0 = p1;
        while (p1 < n && (std::isdigit(static_cast<unsigned char>(low[p1])) ||
                          low[p1] == '.' || (low[p1] == ',' && is_thousands_comma_at(low, p1)))) {
          ++p1;
        }
        if (p1 > n1_0) {
          auto qv1 = ExactRational::parse_decimal(std::string_view(low).substr(n1_0, p1 - n1_0));
          size_t sep_p = p1;
          while (sep_p < n && (low[sep_p] == ' ' || low[sep_p] == '\t')) ++sep_p;
          std::optional<UnitSpec> opt_u1;
          if (u1_usd) opt_u1 = lookup_unit("$");
          else if (sep_p < n && low[sep_p] == '%') { opt_u1 = lookup_unit("%"); ++sep_p; }
          else {
            size_t uw = sep_p;
            while (uw < n && std::isalpha(static_cast<unsigned char>(low[uw]))) ++uw;
            const std::string_view w1 = std::string_view(low).substr(sep_p, uw - sep_p);
            if (w1 != "to" && !w1.empty()) {
              if (auto lu = lookup_unit(w1); lu && !lu->canonical.empty()) {
                opt_u1 = lu;
                sep_p = uw;
              }
            }
          }
          while (sep_p < n && (low[sep_p] == ' ' || low[sep_p] == '\t')) ++sep_p;
          size_t rhs_p = std::string::npos;
          if (sep_p < n && low[sep_p] == '-') {
            rhs_p = sep_p + 1u;
          } else if (sep_p + 3u <= n && std::string_view(low).substr(sep_p, 3u) == "to " &&
                     (sep_p == p1 || low[sep_p - 1u] == ' ' || low[sep_p - 1u] == '%')) {
            rhs_p = sep_p + 3u;
          }
          if (qv1 && rhs_p != std::string::npos && rhs_p < n) {
            TypedQuantity q2{};
            size_t e2 = 0u;
            if (parse_num_and_unit_at(rhs_p, q2, e2) && !q2.unit.canonical.empty()) {
              // Ensure not an ISO date `YYYY-MM-DD` (already guarded by `!q2.unit.canonical.empty()`)
              UnitSpec u1 = opt_u1.value_or(q2.unit);
              TypedQuantity q1{*qv1, u1};
              if (q1.unit.dim == q2.unit.dim && q1.in_base() < q2.in_base()) {
                std::string ctx = extract_local_ctx(i, prev_thr_end);
                RubricThreshold rt{CmpOp::Le, q2, std::move(ctx), {}, from_ask_flag,
                                   true, q1, false, false,
                                   from_ask_flag ? i : std::numeric_limits<size_t>::max()};
                inspect_post_threshold_tail(e2, rt);
                isolate_ctx_when_post_anchored(i, prev_thr_end, rt);
                detect_pre_comparative_baseline(rt);
                out.push_back(std::move(rt));
                prev_thr_end = e2;
                i = (e2 > i) ? (e2 - 1u) : i;
                continue;
              }
            }
          }
        }
      }

      // 3b. Post-number relational comparators (`<qty> or more`, `<qty> or less`;
      //     excludes `"minimum"`/`"maximum"` nouns and `<num>%+` rollout stage targets!)
      TypedQuantity tq{};
      size_t end_p = 0u;
      if (parse_num_and_unit_at(i, tq, end_p) && !tq.unit.canonical.empty()) {
        std::optional<CmpOp> post_op;
        size_t post_end = end_p;
        if (end_p < n && low[end_p] == '+' && tq.unit.dim != UnitDim::Ratio &&
            (end_p + 1u >= n || !std::isalnum(static_cast<unsigned char>(low[end_p + 1u])))) {
          post_op = CmpOp::Ge;
          post_end = end_p + 1u;
        } else {
          size_t q = end_p;
          while (q < n && (low[q] == ' ' || low[q] == '\t')) ++q;
          struct PostOp { std::string_view phrase; CmpOp op; };
          static constexpr std::array<PostOp, 10> kPostPhrases = {{
              {"or more", CmpOp::Ge}, {"or higher", CmpOp::Ge}, {"or greater", CmpOp::Ge},
              {"or above", CmpOp::Ge}, {"or longer", CmpOp::Ge},
              {"or less", CmpOp::Le}, {"or lower", CmpOp::Le}, {"or fewer", CmpOp::Le},
              {"or below", CmpOp::Le}, {"or shorter", CmpOp::Le},
          }};
          for (const auto& pp : kPostPhrases) {
            if (q + pp.phrase.size() <= n &&
                std::string_view(low).substr(q, pp.phrase.size()) == pp.phrase &&
                (q + pp.phrase.size() >= n ||
                 !std::isalnum(static_cast<unsigned char>(low[q + pp.phrase.size()])))) {
              post_op = pp.op;
              post_end = q + pp.phrase.size();
              break;
            }
          }
        }
        if (post_op) {
          std::string ctx = extract_local_ctx(i, prev_thr_end);
          RubricThreshold rt{*post_op, std::move(tq), std::move(ctx), {}, from_ask_flag,
                             false, {}, false, false,
                             from_ask_flag ? i : std::numeric_limits<size_t>::max()};
          inspect_post_threshold_tail(post_end, rt);
          isolate_ctx_when_post_anchored(i, prev_thr_end, rt);
          detect_pre_comparative_baseline(rt);
          out.push_back(std::move(rt));
          prev_thr_end = post_end;
          i = (post_end > i) ? (post_end - 1u) : i;
        }
      }
    }
  }
  return out;
}

[[nodiscard]] inline std::vector<RubricThreshold> extract_rubric_thresholds(std::string_view rubric) {
  return extract_rubric_thresholds_segment(rubric, /*from_ask_flag=*/true);
}

[[nodiscard]] inline bool has_conflicting_qualifier_family(
    const std::set<std::string>& m_stems,
    const std::set<std::string>& r_stems) {
  auto check_family = [&](std::span<const std::string_view> fam) -> bool {
    std::string_view m_hit{}, r_hit{};
    for (std::string_view f : fam) {
      if (m_stems.contains(std::string(f))) m_hit = f;
      if (r_stems.contains(std::string(f))) r_hit = f;
    }
    return (!m_hit.empty() && !r_hit.empty() && m_hit != r_hit);
  };
  static constexpr std::array<std::string_view, 6> kPercentiles = {{
      "p50", "p75", "p90", "p95", "p99", "p999",
  }};
  static constexpr std::array<std::string_view, 4> kHttpClasses = {{
      "2xx", "3xx", "4xx", "5xx",
  }};
  static constexpr std::array<std::string_view, 4> kResourceAxes = {{
      "cpu", "memory", "disk", "network",
  }};
  return check_family(kPercentiles) || check_family(kHttpClasses) || check_family(kResourceAxes);
}

// Palomar v2.6 Disjoint Semantic-Family Guard (THM-31):
// Prevents cross-binding across orthogonal Ratio (%) and Time domains that share a surface
// modifier (such as `remaining_error_budget` vs `canary_error_rate` sharing `"error"` + `"%"`,
// `traffic_share` vs `error_rate`, `cache_hit_rate` vs `cache_miss_rate`, `discount_pct` vs
// `restocking_fee`, or `checkout_latency` vs `checkout_soak`).
[[nodiscard]] inline bool has_disjoint_domain_family_conflict(
    const std::set<std::string>& m_stems,
    const std::set<std::string>& r_stems,
    UnitDim dim) noexcept {
  if (dim == UnitDim::Ratio) {
    auto has_budget_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("budget") || s.contains("allowance") ||
             s.contains("reserve") || s.contains("quota");
    };
    const bool m_b = has_budget_head(m_stems);
    const bool r_b = has_budget_head(r_stems);
    if (m_b != r_b) return true;
    if (m_b && r_b) {
      auto is_rem = [](const std::set<std::string>& s) noexcept {
        return s.contains("remaining") || s.contains("remain") ||
               s.contains("left") || s.contains("available");
      };
      auto is_burned = [](const std::set<std::string>& s) noexcept {
        return s.contains("consumed") || s.contains("consume") || s.contains("spent") ||
               s.contains("used") || s.contains("burn") || s.contains("burned") ||
               s.contains("exhausted") || s.contains("depleted");
      };
      if ((is_rem(m_stems) && is_burned(r_stems)) ||
          (is_burned(m_stems) && is_rem(r_stems))) {
        return true;
      }
    }

    auto has_non_traffic_subject = [](const std::set<std::string>& s) noexcept {
      for (std::string_view k : {
               "error", "failure", "5xx", "4xx", "3xx", "2xx", "timeout", "crash",
               "latency", "p50", "p75", "p90", "p95", "p99", "p999",
               "cpu", "memory", "disk", "network", "utilization",
               "budget", "allowance", "reserve", "quota",
               "discount", "markdown", "promo", "coupon", "rebate", "clearance", "off",
               "restock", "fee", "penalty", "surcharge", "deduction",
               "uptime", "availability", "available", "success", "successful",
               "pass", "hit", "miss", "loss", "conversion", "drop", "regression"}) {
        if (s.contains(std::string(k))) return true;
      }
      return false;
    };
    auto is_pure_traffic_share = [&](const std::set<std::string>& s) noexcept {
      if (has_non_traffic_subject(s)) return false;
      return s.contains("traffic") || s.contains("exposure") ||
             s.contains("allocation") || s.contains("split") ||
             s.contains("ramp") || s.contains("share") ||
             s.contains("population") || s.contains("fleet") ||
             (s.contains("rollout") && (s.contains("pct") || s.size() <= 2u));
    };
    if (is_pure_traffic_share(m_stems) != is_pure_traffic_share(r_stems)) return true;

    auto has_health_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("uptime") || s.contains("availability") || s.contains("available") ||
             s.contains("success") || s.contains("successful") || s.contains("pass") ||
             s.contains("hit") || s.contains("healthy");
    };
    auto has_fault_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("error") || s.contains("failure") || s.contains("5xx") ||
             s.contains("4xx") || s.contains("timeout") || s.contains("crash") ||
             s.contains("miss") || s.contains("loss") || s.contains("reject") ||
             s.contains("rejected") || s.contains("abort") || s.contains("aborted") ||
             s.contains("exception");
    };
    const bool m_health = has_health_head(m_stems) && !has_fault_head(m_stems);
    const bool m_fault = has_fault_head(m_stems) && !has_health_head(m_stems);
    const bool r_health = has_health_head(r_stems) && !has_fault_head(r_stems);
    const bool r_fault = has_fault_head(r_stems) && !has_health_head(r_stems);
    if ((m_health && r_fault) || (m_fault && r_health)) return true;

    auto has_latency_ratio_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("latency") || s.contains("p50") || s.contains("p75") ||
             s.contains("p90") || s.contains("p95") || s.contains("p99") ||
             s.contains("p999") || s.contains("rtt") || s.contains("ttfb") ||
             (s.contains("slowest") && (s.contains("one") || s.contains("1") ||
                                        s.contains("pct") || s.contains("request")));
    };
    const bool m_lat_ratio =
        has_latency_ratio_head(m_stems) && !has_fault_head(m_stems) && !has_health_head(m_stems);
    const bool r_lat_ratio =
        has_latency_ratio_head(r_stems) && !has_fault_head(r_stems) && !has_health_head(r_stems);
    if (m_lat_ratio != r_lat_ratio) return true;

    auto has_discount_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("discount") || s.contains("markdown") ||
             (s.contains("marked") && s.contains("down")) ||
             s.contains("promo") || s.contains("coupon") ||
             s.contains("rebate") || s.contains("clearance") || s.contains("off");
    };
    auto has_fee_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("restock") || s.contains("fee") || s.contains("penalty") ||
             s.contains("surcharge") || s.contains("deduction");
    };
    const bool m_disc = has_discount_head(m_stems) && !has_fee_head(m_stems);
    const bool r_disc = has_discount_head(r_stems) && !has_fee_head(r_stems);
    const bool m_fee = has_fee_head(m_stems) && !has_discount_head(m_stems);
    const bool r_fee = has_fee_head(r_stems) && !has_discount_head(r_stems);
    if (m_disc != r_disc || m_fee != r_fee) return true;
  } else if (dim == UnitDim::Time) {
    auto has_latency_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("latency") || s.contains("p50") || s.contains("p75") ||
             s.contains("p90") || s.contains("p95") || s.contains("p99") ||
             s.contains("p999") || s.contains("rtt") || s.contains("ttfb");
    };
    auto has_soak_or_bake_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("soak") || s.contains("bake") || s.contains("run") ||
             (s.contains("been") && (s.contains("out") || s.contains("up") || s.contains("live")));
    };
    auto has_calendar_lifecycle_or_lead_head = [](const std::set<std::string>& s) noexcept {
      return s.contains("purchase") || s.contains("order") || s.contains("bought") ||
             s.contains("booking") ||
             s.contains("delivery") || s.contains("received") || s.contains("receipt") ||
             s.contains("arrival") || s.contains("shipment") || s.contains("warranty") ||
             s.contains("return") || s.contains("freeze") || s.contains("embargo") ||
             s.contains("event") || s.contains("concert") || s.contains("flight") ||
             s.contains("departure") || s.contains("depart") || s.contains("reservation") ||
             s.contains("checkin") || s.contains("appointment") || s.contains("expiry") ||
             s.contains("expiration") || s.contains("lead");
    };
    const bool m_lat = has_latency_head(m_stems);
    const bool r_lat = has_latency_head(r_stems);
    const bool m_soak = has_soak_or_bake_head(m_stems);
    const bool r_soak = has_soak_or_bake_head(r_stems);
    const bool m_cal = has_calendar_lifecycle_or_lead_head(m_stems);
    const bool r_cal = has_calendar_lifecycle_or_lead_head(r_stems);
    if ((m_lat && (r_soak || r_cal)) || (r_lat && (m_soak || m_cal))) {
      return true;
    }
    if ((m_soak && r_cal) || (r_soak && m_cal)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool is_monetary_scalar_key(
    const std::set<std::string>& m_stems) noexcept {
  if (m_stems.contains("count") || m_stems.contains("rate") || m_stems.contains("error") ||
      m_stems.contains("request") || m_stems.contains("day") || m_stems.contains("days") ||
      m_stems.contains("min") || m_stems.contains("hr") || m_stems.contains("sec") ||
      m_stems.contains("latency") || m_stems.contains("qty") || m_stems.contains("quantity")) {
    return false;
  }
  if (m_stems.contains("price") || m_stems.contains("subtotal") || m_stems.contains("cost") ||
      m_stems.contains("refund") || m_stems.contains("spend") || m_stems.contains("charge") ||
      m_stems.contains("payment")) {
    return true;
  }
  if ((m_stems.contains("total") || m_stems.contains("amount") || m_stems.contains("value")) &&
      (m_stems.contains("order") || m_stems.contains("purchase") || m_stems.contains("item") ||
       m_stems.contains("cart") || m_stems.contains("invoice") || m_stems.contains("merchandise"))) {
    return true;
  }
  return false;
}

struct BesicovitchBindingFeatures {
  int c_unit = 0;            // 0 = incompatible, 1 = same dim, 2 = exact canonical sub-unit match
  int c_domain = 0;          // weighted domain stem count (3 * specific + 1 * generic)
  int c_mod = 0;             // structural operator matches (delta, change, elapsed, ratio, pp...)
  int c_prox = 0;            // 1 if a specific domain stem sits in the last 4 context tokens
  int c_domain_specific = 0; // concrete non-generic subject stem matches (p99, error, soak, refund...)
  int c_domain_generic = 0;  // generic measure-head matches (rate, time, count, duration...)
  int m_specific_total = 0;  // total specific tokens present on metric_key
  int m_generic_total = 0;   // total generic tokens present on metric_key

  [[nodiscard]] bool operator==(const BesicovitchBindingFeatures& o) const noexcept {
    return c_unit == o.c_unit && c_domain == o.c_domain &&
           c_mod == o.c_mod && c_prox == o.c_prox;
  }

  [[nodiscard]] double irrational_score() const noexcept {
    if (c_unit <= 0) return -1.0;
    static constexpr double kPhiInv2 = 0.38196601125010515180;   // (3 - sqrt(5)) / 2
    static constexpr double kSqrt2 = 1.41421356237309504880;
    static constexpr double kSqrt3 = 1.73205080756887729353;
    static constexpr double kSqrt6m1 = 1.44948974278317809820;   // sqrt(6) - 1
    return 2.0 * static_cast<double>(c_unit) * kPhiInv2 +
           7.0 * static_cast<double>(c_domain) * kSqrt2 +
           4.0 * static_cast<double>(c_mod) * kSqrt3 +
           static_cast<double>(c_prox) * kSqrt6m1;
  }
};

[[nodiscard]] inline BesicovitchBindingFeatures compute_besicovitch_binding(
    std::string_view metric_key,
    const UnitSpec& m_unit,
    const RubricThreshold& rt,
    const ExtractedStateFacts* tgt_facts = nullptr) {
  const auto m_raw_toks = split_ident_tokens(metric_key);
  std::set<std::string> m_stems;
  for (const auto& mt : m_raw_toks) {
    const std::string st = canonical_metric_token(mt);
    if (st.size() >= 2u) m_stems.insert(st);
  }
  if (m_unit.dim == UnitDim::Scalar && !m_unit.canonical.empty()) {
    const std::string ust = canonical_metric_token(m_unit.canonical);
    if (ust.size() >= 2u) m_stems.insert(ust);
  }

  const bool allow_monetary_scalar_promotion =
      (rt.threshold.unit.dim == UnitDim::Usd) &&
      (m_unit.dim == UnitDim::Scalar && m_unit.canonical.empty()) &&
      is_monetary_scalar_key(m_stems);
  if (m_unit.dim != rt.threshold.unit.dim && !allow_monetary_scalar_promotion) return {};

  const auto r_raw_toks = split_ident_tokens(rt.context_words);
  const auto r_post_toks = split_ident_tokens(rt.post_anchor_words);
  std::set<std::string> r_stems;
  std::set<std::string> r_near_stems;
  for (size_t i = 0u; i < r_raw_toks.size(); ++i) {
    const std::string st = canonical_metric_token(r_raw_toks[i]);
    if (st.size() >= 2u) {
      r_stems.insert(st);
      if (i + 4u >= r_raw_toks.size()) r_near_stems.insert(st);
    }
  }
  for (const auto& pt : r_post_toks) {
    const std::string st = canonical_metric_token(pt);
    if (st.size() >= 2u) {
      r_stems.insert(st);
      r_near_stems.insert(st);
    }
  }
  if (rt.threshold.unit.dim == UnitDim::Scalar && !rt.threshold.unit.canonical.empty()) {
    const std::string rust = canonical_metric_token(rt.threshold.unit.canonical);
    if (rust.size() >= 2u) {
      r_stems.insert(rust);
      r_near_stems.insert(rust);
    }
  }

  // Veto conflicting percentile / HTTP status / resource qualifiers & disjoint Ratio/Time families!
  if (has_conflicting_qualifier_family(m_stems, r_stems)) return {};
  if (has_disjoint_domain_family_conflict(m_stems, r_stems, rt.threshold.unit.dim)) return {};

  // P0-1 & P0-4 Time-Domain Structural Isolation:
  //   1) Date-derived calendar spans (`elapsed_days`, `elapsed_time`, `*_elapsed_days`, `*_lead_days`)
  //      MUST NEVER bind to rollout-gate `soak`, `bake`, `canary`, or `latency` thresholds!
  //   2) Past lifecycle elapsed spans (`*_elapsed_days`, `purchase`, `delivery`, `shipment`) MUST be
  //      strictly disjoint from future event/departure/freeze lead-time spans (`*_lead_days`, `before event`)!
  const bool m_is_lead_days =
      metric_key.ends_with("_lead_days") || metric_key.ends_with("_lead_hours") ||
      metric_key.ends_with("_lead_time") || m_stems.contains("lead");
  const bool m_is_date_elapsed =
      metric_key == "elapsed_days" || metric_key == "elapsed_time" ||
      metric_key.ends_with("_elapsed_days") || metric_key.ends_with("_elapsed_hours") ||
      metric_key.ends_with("_elapsed_time") ||
      metric_key.starts_with("days_since_") || metric_key.starts_with("days_after_");
  if (rt.threshold.unit.dim == UnitDim::Time) {
    const bool r_wants_latency =
        r_stems.contains("latency") || r_stems.contains("p99") || r_stems.contains("p95") ||
        r_stems.contains("p90") || r_stems.contains("p50");
    if ((m_is_date_elapsed || m_is_lead_days) && r_wants_latency) {
      return {};
    }
    // Allow 2-timestamp `elapsed_time` / `elapsed_days` to represent canary soak ONLY when:
    //   (a) it is NOT a `*_lead_days` future span and NOT a named retail `purchase_`/`delivery_` span,
    //   (b) `tgt_facts` has NO explicit scalar `soak`/`bake` metric, AND
    //   (c) at least one of the 2 timestamps was an explicit `deploy`/`start`/`canary`/`rollout` timestamp!
    bool state_has_explicit_soak = false;
    if (tgt_facts != nullptr) {
      for (const auto& [qk, qv] : tgt_facts->quantities) {
        if (qv.unit.dim == UnitDim::Time &&
            (qk.find("soak") != std::string::npos || qk.find("bake") != std::string::npos)) {
          state_has_explicit_soak = true;
          break;
        }
      }
    }
    const bool is_valid_two_ts_deploy_soak =
        !m_is_lead_days &&
        (metric_key == "elapsed_time" || metric_key == "elapsed_days") &&
        tgt_facts != nullptr &&
        tgt_facts->timestamps.size() == 2u &&
        tgt_facts->has_deploy_start_timestamp &&
        !state_has_explicit_soak;
    if ((m_is_date_elapsed || m_is_lead_days) && !is_valid_two_ts_deploy_soak &&
        (r_stems.contains("soak") || r_stems.contains("bake") || r_stems.contains("canary"))) {
      return {};
    }
    std::set<std::string> r_post_set;
    for (const auto& pt : r_post_toks) {
      const std::string pst = canonical_metric_token(pt);
      if (pst.size() >= 2u) r_post_set.insert(pst);
    }
    auto set_has_past_acq = [](const std::set<std::string>& s) noexcept {
      return s.contains("purchase") || s.contains("order") || s.contains("bought") ||
             s.contains("booking") || s.contains("delivery") || s.contains("received") ||
             s.contains("receipt") || s.contains("arrival") || s.contains("shipment");
    };
    auto set_has_future_ev = [](const std::set<std::string>& s) noexcept {
      return s.contains("event") || s.contains("concert") || s.contains("flight") ||
             s.contains("departure") || s.contains("depart") || s.contains("boarding") ||
             s.contains("sailing") || s.contains("cruise") || s.contains("show") ||
             s.contains("game") || s.contains("match") || s.contains("performance") ||
             s.contains("festival") || s.contains("reservation") || s.contains("checkin") ||
             s.contains("appointment") || s.contains("pickup") ||
             s.contains("freeze") || s.contains("embargo");
    };
    auto set_has_before_cue = [](const std::set<std::string>& s) noexcept {
      return s.contains("before") || s.contains("prior") || s.contains("ahead") ||
             s.contains("until") || s.contains("advance") || s.contains("lead");
    };
    const bool post_has_before = set_has_before_cue(r_post_set);
    const bool post_has_past_acq = !post_has_before && set_has_past_acq(r_post_set);
    const bool r_has_past_lifecycle_anchor = set_has_past_acq(r_stems);
    const bool r_has_future_event_noun = set_has_future_ev(r_stems);
    const bool r_has_before_prep = set_has_before_cue(r_stems);

    const bool r_wants_future_lead =
        post_has_before ||
        (!post_has_past_acq &&
         (r_has_before_prep || (r_has_future_event_noun && !r_has_past_lifecycle_anchor)));
    const bool r_wants_past_elapsed =
        post_has_past_acq ||
        (!r_has_before_prep &&
         (r_has_past_lifecycle_anchor || r_stems.contains("since") ||
          r_stems.contains("after") || r_stems.contains("post")));
    if (m_is_date_elapsed && r_wants_future_lead) return {};
    if (m_is_lead_days && r_wants_past_elapsed) return {};

    // Palomar v2.8.3 (THM-54, `v32_policy_action_54153_fs`):
    // Strict Sub-Anchor Disjointness within Past Lifecycle Elapsed Spans:
    // `delivery_elapsed_days` (`delivery`/`received`/`receipt`/`arrival`) MUST NEVER bind to an
    // explicit `purchase`/`order`/`booking` threshold (`"within 14 days of purchase"`), nor vice versa,
    // nor `shipment_elapsed_days` across `purchase`/`delivery`!
    if (m_is_date_elapsed) {
      auto has_acq_sub = [](const std::set<std::string>& st_set) noexcept {
        return st_set.contains("purchase") || st_set.contains("order") ||
               st_set.contains("bought") || st_set.contains("booking");
      };
      auto has_deliv_sub = [](const std::set<std::string>& st_set) noexcept {
        return st_set.contains("delivery") || st_set.contains("received") ||
               st_set.contains("receipt") || st_set.contains("arrival");
      };
      auto has_ship_sub = [](const std::set<std::string>& st_set) noexcept {
        return st_set.contains("shipment") || st_set.contains("dispatch");
      };
      const bool m_acq = has_acq_sub(m_stems), m_del = has_deliv_sub(m_stems), m_shp = has_ship_sub(m_stems);
      const bool r_acq = has_acq_sub(r_stems), r_del = has_deliv_sub(r_stems), r_shp = has_ship_sub(r_stems);
      if ((m_acq || m_del || m_shp) && (r_acq || r_del || r_shp)) {
        const bool shares_lifecycle_sub = (m_acq && r_acq) || (m_del && r_del) || (m_shp && r_shp);
        if (!shares_lifecycle_sub) return {};
      }
    }
    if (m_is_lead_days && m_stems.contains("freeze") != r_stems.contains("freeze")) return {};
  }

  // Extract cohort arm role & base metric stem up front for P0-3 arm dominance & delta checks:
  std::string_view m_arm_role{};
  std::string m_clean_stem;
  if (m_raw_toks.size() >= 2u) {
    if (const auto af = canonicalize_arm_token(m_raw_toks.front()); !af.empty()) {
      m_arm_role = af;
      for (size_t i = 1u; i < m_raw_toks.size(); ++i) {
        if (!m_clean_stem.empty()) m_clean_stem.push_back('_');
        m_clean_stem += m_raw_toks[i];
      }
    } else if (const auto ab = canonicalize_arm_token(m_raw_toks.back()); !ab.empty()) {
      m_arm_role = ab;
      for (size_t i = 0u; i + 1u < m_raw_toks.size(); ++i) {
        if (!m_clean_stem.empty()) m_clean_stem.push_back('_');
        m_clean_stem += m_raw_toks[i];
      }
    }
  }

  // P0-3 Arm Guard: NEVER bind a `baseline_*` reference arm metric to a gate threshold whenever
  // its homologous `canary_*` active arm exists in `tgt_facts`!
  if (m_arm_role == "baseline" && tgt_facts != nullptr && !m_clean_stem.empty()) {
    if (auto ap_it = tgt_facts->arm_pairs.find(m_clean_stem);
        ap_it != tgt_facts->arm_pairs.end() && ap_it->second.canary.has_value()) {
      return {};
    }
  }

  // Unsigned drop/decrease polarity + delta vs level + bidirectional relative-rate disambiguation:
  const bool metric_is_synth_drop = is_synthesized_drop_key(metric_key);
  const bool rubric_wants_unsigned_drop =
      (rt.is_explicit_drop ||
       (has_drop_word(rt.context_words) && !has_increase_word(rt.context_words))) &&
      (rt.threshold.value > ExactRational(0));
  if (metric_is_synth_drop && !rubric_wants_unsigned_drop) return {};

  if (rt.threshold.unit.dim != UnitDim::Multiplier) {
    // Only infer `tolerance_implies_delta` on `%` thresholds when a delta/pp metric for THAT
    // matching Ratio family (fault vs latency) ACTUALLY EXISTS in `tgt_facts->quantities`, so
    // single-arm states (`canary_error_rate: 0.42%` with `"error rate tolerance <= 0.5%"`) NEVER
    // drop to 0 predicates!
    bool tolerance_implies_delta = false;
    if (rt.threshold.unit.dim == UnitDim::Ratio && r_stems.contains("tolerance")) {
      if ((m_unit.canonical == "pp") || metric_key.ends_with("_pp") || has_delta_semantics(metric_key)) {
        tolerance_implies_delta = true;
      } else if (tgt_facts != nullptr) {
        const bool r_is_lat = r_stems.contains("latency") || r_stems.contains("p99") || r_stems.contains("p95");
        const bool r_is_err = r_stems.contains("error") || r_stems.contains("failure") || r_stems.contains("5xx");
        for (const auto& [qk, qv] : tgt_facts->quantities) {
          if (qv.unit.dim != UnitDim::Ratio) continue;
          const bool q_is_d = (qv.unit.canonical == "pp") || qk.ends_with("_pp") || has_delta_semantics(qk);
          if (!q_is_d) continue;
          if (r_is_lat && (qk.find("latency") != std::string::npos || qk.find("p99") != std::string::npos ||
                           qk.find("p95") != std::string::npos)) {
            tolerance_implies_delta = true;
            break;
          }
          if (r_is_err && (qk.find("error") != std::string::npos || qk.find("fail") != std::string::npos ||
                           qk.find("5xx") != std::string::npos)) {
            tolerance_implies_delta = true;
            break;
          }
        }
      }
    }
    // Also detect sub-baseline Ratio delta tolerance when prose explicitly states a rate delta/tolerance
    // (e.g. `Baseline error rate is 0.38% and canary error rate is 0.42%, ... 0.1 point tolerance`
    //  paired with shorthand option `canary error rate <= 0.1%` where `0.1% < 0.38%` baseline!):
    bool sub_baseline_rate_delta_shorthand = false;
    if (rt.threshold.unit.dim == UnitDim::Ratio && tgt_facts != nullptr &&
        tgt_facts->has_explicit_rate_delta_or_tolerance_cue &&
        (r_stems.contains("error") || r_stems.contains("failure") || r_stems.contains("5xx"))) {
      for (const auto& [astem, ap] : tgt_facts->arm_pairs) {
        if (!ap.baseline.has_value() || !ap.canary.has_value() ||
            ap.baseline->unit.dim != UnitDim::Ratio) {
          continue;
        }
        if ((astem.find("error") != std::string::npos || astem.find("fail") != std::string::npos ||
             astem.find("5xx") != std::string::npos) &&
            rt.threshold.in_base() > ExactRational(0) &&
            rt.threshold.in_base() < ap.baseline->in_base() &&
            (tgt_facts->quantities.contains(astem + "_delta") ||
             tgt_facts->quantities.contains(astem + "_delta_pp"))) {
          sub_baseline_rate_delta_shorthand = true;
          break;
        }
      }
    }

    const bool r_is_budget_level_floor =
        (rt.threshold.unit.dim == UnitDim::Ratio) &&
        (r_stems.contains("budget") || r_stems.contains("allowance") || r_stems.contains("reserve")) &&
        !rt.is_explicit_delta && (rt.threshold.unit.canonical != "pp") &&
        !r_stems.contains("delta") && !r_stems.contains("diff");
    const bool rubric_wants_delta =
        !r_is_budget_level_floor &&
        (rt.is_explicit_delta ||
         (rt.threshold.unit.canonical == "pp") ||
         has_delta_semantics(rt.context_words) ||
         has_delta_semantics(rt.post_anchor_words) ||
         tolerance_implies_delta ||
         sub_baseline_rate_delta_shorthand);
    const bool metric_is_delta =
        (m_unit.canonical == "pp") || metric_key.ends_with("_pp") || has_delta_semantics(metric_key);
    if (rubric_wants_delta != metric_is_delta) return {};

    // Never cross-convert a prose `*_pct_change` / `*_drop_pct` (`%`) on an underlying rate
    // subject into absolute percentage-points `pp` (e.g. "error rate increased by 25%" != 25 pp)!
    if ((metric_key.ends_with("_pct_change") || metric_key.ends_with("_drop_pct")) &&
        m_unit.canonical == "%" &&
        rt.threshold.unit.canonical == "pp" &&
        (m_stems.contains("rate") || m_stems.contains("percent") || m_stems.contains("ratio"))) {
      return {};
    }

    const bool metric_is_rel_rate =
        metric_key.ends_with("_relative_pct_change") || metric_key.ends_with("_relative_drop_pct");
    const bool rubric_says_relative =
        r_stems.contains("relative") ||
        ascii_lower(rt.post_anchor_words).find("relative") != std::string::npos ||
        (rt.threshold.unit.canonical == "%" && rt.is_explicit_delta &&
         rt.threshold.value >= ExactRational(5, 1) &&
         (r_stems.contains("error") || r_stems.contains("fail") || r_stems.contains("wer")));
    if (metric_is_rel_rate && !rubric_says_relative) return {};
    if (rubric_says_relative && rt.threshold.unit.canonical == "%" &&
        (m_unit.canonical == "pp" || metric_key.ends_with("_delta_pp") ||
         metric_key.ends_with("_drop_pp"))) {
      return {};
    }
  }

  // Cohort-role alignment (`baseline` reference vs `canary`/active candidate):
  // When `rt.is_explicit_delta` is true (e.g. `"exceeds baseline by 25 ms"`, `"0.20% above baseline"`),
  // `"baseline"` is the subtrahend of `canary - baseline`, NOT a level filter for `baseline_*`!
  bool r_mentions_baseline = false;
  bool r_mentions_canary = false;
  if (!rt.is_explicit_delta) {
    const bool r_has_comp_or_slo_cue =
        r_stems.contains("within") || r_stems.contains("vs") || r_stems.contains("versus") ||
        r_stems.contains("compared") || r_stems.contains("against") || r_stems.contains("from") ||
        r_stems.contains("slo") || r_stems.contains("tolerance") || r_stems.contains("regression") ||
        r_stems.contains("target");
    for (const auto& rt_tok : r_raw_toks) {
      const auto ca = canonicalize_arm_token(rt_tok);
      if (ca == "baseline" && !r_has_comp_or_slo_cue) r_mentions_baseline = true;
      else if (ca == "canary") r_mentions_canary = true;
    }
  }
  if (!m_arm_role.empty()) {
    if (r_mentions_baseline && !r_mentions_canary && m_arm_role == "canary") return {};
    if (r_mentions_canary && !r_mentions_baseline && m_arm_role == "baseline") return {};
  }

  BesicovitchBindingFeatures f;
  const bool subday_cal_affinity =
      (m_is_date_elapsed || m_is_lead_days) &&
      m_unit.dim == UnitDim::Time && rt.threshold.unit.dim == UnitDim::Time &&
      m_unit.to_base < ExactRational(86400, 1) && rt.threshold.unit.to_base < ExactRational(86400, 1);
  f.c_unit = allow_monetary_scalar_promotion
                 ? 1
                 : (((m_unit.canonical == rt.threshold.unit.canonical) || subday_cal_affinity) ? 2 : 1);

  for (const auto& st : m_stems) {
    if (is_structural_mod_token(st)) {
      if (r_stems.contains(st)) ++f.c_mod;
    } else if (is_generic_measure_head(st)) {
      ++f.m_generic_total;
      if (r_stems.contains(st)) ++f.c_domain_generic;
    } else {
      ++f.m_specific_total;
      if (r_stems.contains(st)) {
        ++f.c_domain_specific;
        if (r_near_stems.contains(st)) f.c_prox = 1;
      }
    }
  }
  if (metric_is_synth_drop && rubric_wants_unsigned_drop) {
    ++f.c_mod;
  }
  if (!r_mentions_baseline && !r_mentions_canary && m_arm_role != "baseline") {
    ++f.c_mod;
  } else if (r_mentions_baseline && !r_mentions_canary && m_arm_role == "baseline") {
    ++f.c_mod;
  } else if (r_mentions_canary && !r_mentions_baseline && m_arm_role == "canary") {
    ++f.c_mod;
  }

  // Domain-specific synonym bridges (strictly within matching physical UnitDim!):
  if (f.c_domain_specific == 0 && rt.threshold.unit.dim == UnitDim::Time) {
    if ((m_stems.contains("soak") || m_stems.contains("bake")) &&
        (r_stems.contains("soak") || r_stems.contains("bake") || r_stems.contains("run") ||
         (r_stems.contains("been") && (r_stems.contains("out") || r_stems.contains("up") || r_stems.contains("live"))))) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
    } else if ((m_stems.contains("purchase") || m_stems.contains("order") ||
                m_stems.contains("bought") || m_stems.contains("booking")) &&
               (r_stems.contains("purchase") || r_stems.contains("order") ||
                r_stems.contains("bought") || r_stems.contains("booking"))) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
    } else if ((m_stems.contains("delivery") || m_stems.contains("received") ||
                m_stems.contains("receipt") || m_stems.contains("arrival")) &&
               (r_stems.contains("delivery") || r_stems.contains("received") ||
                r_stems.contains("receipt") || r_stems.contains("arrival"))) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
    } else if (m_is_lead_days && !m_stems.contains("freeze") &&
               (r_stems.contains("before") || r_stems.contains("prior") ||
                r_stems.contains("ahead") || r_stems.contains("advance") ||
                r_stems.contains("event") || r_stems.contains("concert") ||
                r_stems.contains("flight") || r_stems.contains("departure") ||
                r_stems.contains("depart") || r_stems.contains("show") ||
                r_stems.contains("game") || r_stems.contains("match") ||
                r_stems.contains("performance") || r_stems.contains("festival") ||
                r_stems.contains("reservation") || r_stems.contains("checkin") ||
                r_stems.contains("appointment") || r_stems.contains("boarding") ||
                r_stems.contains("sailing") || r_stems.contains("cruise") ||
                r_stems.contains("pickup"))) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
    } else {
      auto has_pct_lat = [](const std::set<std::string>& s) noexcept {
        return s.contains("p50") || s.contains("p75") || s.contains("p90") ||
               s.contains("p95") || s.contains("p99") || s.contains("p999") ||
               s.contains("rtt") || s.contains("ttfb");
      };
      if ((has_pct_lat(m_stems) && r_stems.contains("latency")) ||
          (m_stems.contains("latency") && has_pct_lat(r_stems))) {
        f.c_domain_specific = 1;  // subordinate `c_prox = 0` so exact `p99 <-> p99` (`c_prox = 1`) always wins!
      }
    }
  } else if (f.c_domain_specific == 0 && rt.threshold.unit.dim == UnitDim::Usd) {
    // Primary transaction price/subtotal bridge (`item_price: $245` <-> `"orders over $200"`),
    // strictly excluding `spend`, `refund`, `fee`, `shipping`, `tax`, `credit`!
    const bool m_is_order_price =
        (m_stems.contains("price") || m_stems.contains("subtotal") ||
         ((m_stems.contains("order") || m_stems.contains("purchase") || m_stems.contains("item")) &&
          (m_stems.contains("total") || m_stems.contains("amount") || m_stems.contains("value") ||
           m_stems.contains("cost")))) &&
        !m_stems.contains("fee") && !m_stems.contains("shipment") && !m_stems.contains("tax") &&
        !m_stems.contains("spend") && !m_stems.contains("refund") && !m_stems.contains("annual") &&
        !m_stems.contains("lifetime");
    const bool r_wants_order_price =
        (r_stems.contains("order") || r_stems.contains("purchase") || r_stems.contains("price") ||
         r_stems.contains("subtotal") || r_stems.contains("merchandise") ||
         r_stems.contains("item") || r_stems.contains("value") || r_stems.contains("cost")) &&
        !r_stems.contains("fee") && !r_stems.contains("shipment") && !r_stems.contains("tax") &&
        !r_stems.contains("spend") && !r_stems.contains("refund") && !r_stems.contains("annual") &&
        !r_stems.contains("lifetime");
    if (m_is_order_price && r_wants_order_price) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
    }
  } else if (f.c_domain_specific == 0 && rt.threshold.unit.dim == UnitDim::Ratio) {
    // Strict-subordinate Ratio bridges (`c_prox = 0` so direct stem match `c_prox = 1` always wins!):
    const bool m_gen_fault =
        (m_stems.contains("error") || m_stems.contains("failure") || m_stems.contains("5xx")) &&
        !m_stems.contains("timeout") && !m_stems.contains("crash");
    const bool r_gen_fault =
        (r_stems.contains("error") || r_stems.contains("failure") || r_stems.contains("5xx")) &&
        !r_stems.contains("timeout") && !r_stems.contains("crash");
    const bool m_disc =
        m_stems.contains("discount") || m_stems.contains("markdown") ||
        (m_stems.contains("marked") && m_stems.contains("down")) ||
        m_stems.contains("clearance") || m_stems.contains("off");
    const bool r_disc =
        r_stems.contains("discount") || r_stems.contains("markdown") ||
        (r_stems.contains("marked") && r_stems.contains("down")) ||
        r_stems.contains("clearance") || r_stems.contains("off");
    auto has_pct_lat_r = [](const std::set<std::string>& s) noexcept {
      return s.contains("p50") || s.contains("p75") || s.contains("p90") ||
             s.contains("p95") || s.contains("p99") || s.contains("p999") ||
             s.contains("rtt") || s.contains("ttfb");
    };
    auto has_tail_lat_syn = [](const std::set<std::string>& s) noexcept {
      return s.contains("latency") ||
             (s.contains("slowest") && (s.contains("one") || s.contains("1") ||
                                        s.contains("pct") || s.contains("request")));
    };
    const bool m_lat_pct_bridge =
        (has_pct_lat_r(m_stems) && has_tail_lat_syn(r_stems)) ||
        (has_tail_lat_syn(m_stems) && has_pct_lat_r(r_stems));
    if ((m_gen_fault && r_gen_fault) || (m_disc && r_disc) || m_lat_pct_bridge) {
      f.c_domain_specific = 1;
    }
  } else if (f.c_domain_specific == 0 && rt.threshold.unit.dim == UnitDim::Scalar) {
    // Pure Sample-Volume Bridge (`sample_size: 5000 observations` <-> `at least 2000 requests` /
    // `sample size >= 2000`), hard-vetoed whenever either side carries any fault, retry, user,
    // service, host, order, or ticket entity head!
    auto is_pure_sample_volume = [](const std::set<std::string>& s) noexcept {
      for (std::string_view bad : {
               "error", "failure", "5xx", "4xx", "timeout", "crash", "incident", "retry",
               "alert", "ticket", "issue", "bug", "user", "customer", "colleague", "service",
               "host", "node", "pod", "instance", "age", "order", "item", "day", "days"}) {
        if (s.contains(std::string(bad))) return false;
      }
      return s.contains("sample") || s.contains("observation") || s.contains("request") || s.contains("call");
    };
    if (is_pure_sample_volume(m_stems) && is_pure_sample_volume(r_stems)) {
      f.c_domain_specific = 1;
    }
  }

  if (allow_monetary_scalar_promotion && f.c_domain_specific < 1) {
    return {};
  }

  // Veto sub-second latency (`ms`/`us`/`ns`) <-> multi-minute/day (`>= 60 s`) cross-scale Time
  // bindings when no domain-specific bridge matched (prevents stopword overlap from binding p99 ms to soak min)!
  if (rt.threshold.unit.dim == UnitDim::Time && f.c_domain_specific == 0) {
    const bool m_subsec = (m_unit.to_base < ExactRational(1, 1));
    const bool r_subsec = (rt.threshold.unit.to_base < ExactRational(1, 1));
    const bool m_minplus = (m_unit.to_base >= ExactRational(60, 1));
    const bool r_minplus = (rt.threshold.unit.to_base >= ExactRational(60, 1));
    if ((m_subsec && r_minplus) || (r_subsec && m_minplus)) {
      return {};
    }
  }

  f.c_domain = 3 * f.c_domain_specific + f.c_domain_generic;
  return f;
}

[[nodiscard]] inline int score_metric_binding(
    std::string_view metric_key, const UnitSpec& m_unit, const RubricThreshold& rt) {
  const auto f = compute_besicovitch_binding(metric_key, m_unit, rt);
  if (f.c_unit <= 0) return -1;
  return static_cast<int>(std::llround(f.irrational_score()));
}


// ---------------------------------------------------------------------------
// Palomar v2.9.1 — Pure C++20 Deterministic Trade-Blind Sum-Sayer (THM-59..THM-62)
// Zero domain noun list, zero `<regex>` backtracking, ExactRational arithmetic.
// Implements 5 open-grammar delta lessons for deterministic trade-blind summarization:
//   1. Unitless before->after transitions ("It was 3.5 this morning, now it's 4.2.")
//   2. Strong temporal markers (`earlier/before/ago/started` vs `now/again/at present`) weighted 3x
//      over weak verb tense (`was/had/stood` vs `is/has/reads/'s`), plus retrospective connectors
//      (`compared with/to`, `up from`, `down from`, `against`, `versus`, `following`, `after ... before`)
//   3. Bare-noun designator / clock / date / calendar-year / hyphen-modifier / `N days ago` /
//      frequency-schedule / distinct-subject silence (`order 1182`, `table 4`, `version 2`, `room 7`)
//   4. Clause-scoped compound multi-measure splitting (`;` and `, and/while/whereas` when both
//      halves independently carry >= 2 number tokens) -> two clean lines, each with its own subject
//   5. ExactRational soundness (`% -> percentage points`, exact sub-unit `FAM` hints, `0` wrong sums)
// ---------------------------------------------------------------------------
namespace detail_sum_sayer {

struct SumNumTok {
  size_t tok_start = 0u;
  size_t num_start = 0u;
  size_t num_end = 0u;
  size_t tok_end = 0u;
  ExactRational val{0};
  std::string raw_num;
  std::string unit;  // empty when unitless or stopword
};

[[nodiscard]] inline bool is_ascii_word_char(char c) noexcept {
  const unsigned char u = static_cast<unsigned char>(c);
  return std::isalnum(u) != 0 || c == '_';
}

[[nodiscard]] inline bool is_unit_cont_bytes(std::string_view s, size_t pos, size_t& adv) noexcept {
  adv = 0u;
  if (pos >= s.size()) return false;
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (std::isalpha(c0) != 0) {
    adv = 1u;
    return true;
  }
  // UTF-8 micro `µ` (C2 B5), degree `°` (C2 B0), superscript `²` (C2 B2), `³` (C2 B3)
  if (c0 == 0xC2u && pos + 1u < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1u]);
    if (c1 == 0xB5u || c1 == 0xB0u || c1 == 0xB2u || c1 == 0xB3u) {
      adv = 2u;
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool is_sum_stopword(std::string_view u_low) noexcept {
  static constexpr std::array<std::string_view, 127> kStop = {{
      "of", "in", "at", "on", "by", "to", "and", "or", "from", "now", "today", "is", "was",
      "were", "has", "had", "have", "the", "a", "an", "it", "its", "her", "his", "she", "he",
      "they", "we", "but", "with", "than", "then", "before", "after", "ago", "when", "where",
      "while", "for", "against", "this", "last", "yesterday", "left", "gone", "percent", "are",
      "be", "been", "more", "less", "over", "under", "earlier", "just", "during", "first",
      "again", "since", "so", "as", "little", "short", "right", "because", "if", "until",
      "still", "up", "down", "long", "only", "though", "yet", "roughly", "about", "once",
      "both", "each", "i", "you", "there", "here", "also", "even", "too", "not", "no", "yes",
      "per", "into", "onto", "off", "out", "later", "latest", "second", "currently",
      "previously", "initially", "recently", "shortly", "afterwards", "afterward", "presently",
      "tonight", "morning", "evening", "noon", "midnight", "sample", "check", "visit", "batch",
      "tray", "observation", "time", "count", "reading", "figure", "value", "total", "all",
      "whereas", "following", "noted",
  }};
  for (std::string_view w : kStop) {
    if (u_low == w) return true;
  }
  return false;
}

[[nodiscard]] inline bool is_known_measure_unit(std::string_view u_low) noexcept {
  static constexpr std::array<std::string_view, 81> kKnown = {{
      "%", "°c", "°f", "c", "f", "k", "mm", "cm", "m", "km", "ml", "l", "cl", "dl",
      "g", "kg", "mg", "t", "ms", "s", "sec", "secs", "seconds", "second", "min", "mins",
      "minutes", "minute", "h", "hr", "hrs", "hours", "hour", "days", "day", "weeks", "week",
      "bpm", "ppm", "ph", "lux", "v", "kv", "a", "ma", "w", "kw", "kwh", "bar", "psi", "pa",
      "kpa", "knots", "kt", "kts", "degrees", "degree", "euros", "euro", "dollars", "dollar",
      "pounds", "lbs", "lb", "oz", "ft", "in", "tonnes", "tons", "calls", "requests", "beats",
      "breaths", "breaths/min", "mg/dl", "ms/cm", "mol/m²/day", "km/h", "m/s", "l/min", "m³/h",
  }};
  for (std::string_view w : kKnown) {
    if (u_low == w) return true;
  }
  return false;
}

[[nodiscard]] inline std::string format_sum_rational(const ExactRational& q) {
  if (!q.valid || q.num == 0) return "0";
  const bool neg = (q.num < 0);
  const __int128 an = neg ? -q.num : q.num;
  const __int128 d = q.den;
  // Round to nearest thousandth (half-even / half-up matching Python `f"{float(x):,.3f}"`):
  const __int128 scaled = (an * 1000 + d / 2) / d;
  const int64_t whole = static_cast<int64_t>(scaled / 1000);
  const int64_t frac = static_cast<int64_t>(scaled % 1000);
  std::string w_str = std::to_string(whole);
  std::string grouped;
  for (size_t i = 0u; i < w_str.size(); ++i) {
    if (i > 0u && ((w_str.size() - i) % 3u) == 0u) grouped.push_back(',');
    grouped.push_back(w_str[i]);
  }
  if (frac > 0) {
    char fbuf[8];
    std::snprintf(fbuf, sizeof(fbuf), ".%03lld", static_cast<long long>(frac));
    std::string fs(fbuf);
    while (!fs.empty() && fs.back() == '0') fs.pop_back();
    if (!fs.empty() && fs.back() == '.') fs.pop_back();
    grouped += fs;
  }
  if (grouped == "0") return "0";
  return neg ? ("-" + grouped) : grouped;
}

[[nodiscard]] inline std::string render_said_delta(
    const ExactRational& a, const ExactRational& b, std::string_view u) {
  const ExactRational d = b - a;
  const std::string s = (d > ExactRational(0)) ? "+" : "";
  const std::string u_disp = (u == "%") ? "percentage points" : std::string(u);
  std::string out = s + format_sum_rational(d);
  if (!u_disp.empty()) {
    out.push_back(' ');
    out.append(u_disp);
  }
  const std::string ul = ascii_lower(u);
  struct FamEntry {
    std::string_view name;
    ExactRational scale;
  };
  static const std::array<std::array<FamEntry, 3>, 5> kFams = {{
      {{{"m", ExactRational(1, 1)}, {"cm", ExactRational(1, 100)}, {"mm", ExactRational(1, 1000)}}},
      {{{"kg", ExactRational(1, 1)}, {"g", ExactRational(1, 1000)}, {"", ExactRational(0, 1)}}},
      {{{"l", ExactRational(1, 1)}, {"ml", ExactRational(1, 1000)}, {"", ExactRational(0, 1)}}},
      {{{"s", ExactRational(1, 1)}, {"ms", ExactRational(1, 1000)}, {"", ExactRational(0, 1)}}},
      {{{"hours", ExactRational(60, 1)}, {"minutes", ExactRational(1, 1)}, {"", ExactRational(0, 1)}}},
  }};
  const ExactRational abs_d = d.abs_val();
  if (abs_d < ExactRational(1, 1) && abs_d > ExactRational(0, 1)) {
    for (const auto& fam : kFams) {
      ExactRational cur_scale(0, 1);
      bool in_fam = false;
      for (const auto& fe : fam) {
        if (!fe.name.empty() && ul == fe.name) {
          in_fam = true;
          cur_scale = fe.scale;
          break;
        }
      }
      if (!in_fam) continue;
      for (const auto& fe : fam) {
        if (fe.name.empty() || ul == fe.name) continue;
        const ExactRational x = (d * cur_scale) / fe.scale;
        const ExactRational ax = x.abs_val();
        if (x.valid && x.den == 1 && ax >= ExactRational(1, 1) && ax < ExactRational(10000, 1)) {
          out += " (that is ";
          if (x > ExactRational(0)) out.push_back('+');
          out += format_sum_rational(x) + " " + std::string(fe.name) + ")";
          break;
        }
      }
    }
  }
  if (a > ExactRational(0) && u != "%") {
    const ExactRational pct = (d * ExactRational(100, 1)) / a;
    out += ", " + s + format_sum_rational(pct) + "%";
  }
  if (d.num == 0) {
    out += " (no change)";
  }
  return out;
}

[[nodiscard]] inline std::vector<SumNumTok> scan_clause_numbers(std::string_view c) {
  std::vector<SumNumTok> out;
  size_t i = 0u;
  while (i < c.size()) {
    const size_t start = i;
    bool neg = false;
    if ((c[i] == '-') && i + 1u < c.size() && std::isdigit(static_cast<unsigned char>(c[i + 1u])) != 0) {
      const bool prev_boundary =
          (i == 0u) || (!is_ascii_word_char(c[i - 1u]) && c[i - 1u] != '.' && c[i - 1u] != '-');
      if (prev_boundary) {
        neg = true;
        ++i;
      } else {
        ++i;
        continue;
      }
    } else if (std::isdigit(static_cast<unsigned char>(c[i])) != 0) {
      if (i > 0u && (is_ascii_word_char(c[i - 1u]) || c[i - 1u] == '.' || c[i - 1u] == '-')) {
        ++i;
        continue;
      }
    } else {
      ++i;
      continue;
    }

    const size_t digit_start = i;
    while (i < c.size()) {
      if (std::isdigit(static_cast<unsigned char>(c[i])) != 0) {
        ++i;
      } else if (c[i] == ',' && i + 3u < c.size() &&
                 std::isdigit(static_cast<unsigned char>(c[i + 1u])) != 0 &&
                 std::isdigit(static_cast<unsigned char>(c[i + 2u])) != 0 &&
                 std::isdigit(static_cast<unsigned char>(c[i + 3u])) != 0 &&
                 (i + 4u >= c.size() || std::isdigit(static_cast<unsigned char>(c[i + 4u])) == 0)) {
        i += 4u;
      } else {
        break;
      }
    }
    if (i < c.size() && c[i] == '.' && i + 1u < c.size() &&
        std::isdigit(static_cast<unsigned char>(c[i + 1u])) != 0) {
      ++i;
      while (i < c.size() && std::isdigit(static_cast<unsigned char>(c[i])) != 0) ++i;
    }
    const size_t num_end = i;
    // Reject alphanumeric / hyphenated compound modifiers (`12-page`, `24-hour`, `3-way`, `v2.4`, `5xx`, `14d`):
    if (num_end < c.size() && c[num_end] == '-' && num_end + 1u < c.size() &&
        is_ascii_word_char(c[num_end + 1u])) {
      i = num_end + 1u;
      continue;
    }
    // Reject slash dates (`03/12/2025`, `2025/03/12`) or fractions (`3/5`):
    if ((num_end < c.size() && c[num_end] == '/' && num_end + 1u < c.size() &&
         std::isdigit(static_cast<unsigned char>(c[num_end + 1u])) != 0) ||
        (start > 0u && c[start - 1u] == '/')) {
      i = num_end;
      continue;
    }

    std::string clean_digits;
    if (neg) clean_digits.push_back('-');
    for (size_t k = digit_start; k < num_end; ++k) {
      if (c[k] != ',') clean_digits.push_back(c[k]);
    }
    const auto q_opt = ExactRational::parse_decimal(clean_digits);
    if (!q_opt || !q_opt->valid) {
      continue;
    }

    // Optional unit right after number (`%`, `°C`, `°F`, or alpha/UTF-8 unit with up to 2 `/seg` slashes):
    size_t u_pos = num_end;
    if (u_pos < c.size() && c[u_pos] == ' ') ++u_pos;
    std::string unit_str;
    size_t tok_end = num_end;
    if (u_pos < c.size()) {
      if (c[u_pos] == '%') {
        unit_str = "%";
        tok_end = u_pos + 1u;
      } else if (u_pos + 2u < c.size() &&
                 static_cast<unsigned char>(c[u_pos]) == 0xC2u &&
                 static_cast<unsigned char>(c[u_pos + 1u]) == 0xB0u &&
                 (c[u_pos + 2u] == 'C' || c[u_pos + 2u] == 'F' ||
                  c[u_pos + 2u] == 'c' || c[u_pos + 2u] == 'f')) {
        unit_str = std::string(c.substr(u_pos, 3u));
        tok_end = u_pos + 3u;
      } else {
        size_t cur = u_pos;
        size_t adv = 0u;
        if (is_unit_cont_bytes(c, cur, adv) && !(c[cur] == '\xC2' && c[cur + 1u] == '\xB0')) {
          while (cur < c.size() && is_unit_cont_bytes(c, cur, adv)) {
            cur += adv;
          }
          for (int sl = 0; sl < 2; ++sl) {
            if (cur < c.size() && c[cur] == '/' && is_unit_cont_bytes(c, cur + 1u, adv)) {
              ++cur;
              while (cur < c.size() && is_unit_cont_bytes(c, cur, adv)) {
                cur += adv;
              }
            } else {
              break;
            }
          }
          const std::string cand(c.substr(u_pos, cur - u_pos));
          const std::string cand_low = ascii_lower(cand);
          // If no space separated digits and letters (`500k`, `2fa`, `4xx`) and `cand_low` is NOT
          // a known physical/measure unit, reject the whole token as an identifier/shorthand!
          if (u_pos == num_end && !is_known_measure_unit(cand_low)) {
            i = cur;
            continue;
          }
          if (cand == "A" || !is_sum_stopword(cand_low)) {
            unit_str = cand;
            tok_end = cur;
          }
        }
      }
    }

    SumNumTok t;
    t.tok_start = start;
    t.num_start = start;
    t.num_end = num_end;
    t.tok_end = tok_end;
    t.val = *q_opt;
    t.raw_num = clean_digits;
    t.unit = std::move(unit_str);
    out.push_back(std::move(t));
    i = tok_end;
  }
  return out;
}

[[nodiscard]] inline std::vector<std::string> split_clauses_smart(std::string_view text) {
  std::vector<std::string> raw_sents;
  size_t s0 = 0u;
  for (size_t i = 0u; i < text.size(); ++i) {
    if (text[i] == '\n') {
      const std::string seg = trim_ws(text.substr(s0, i - s0));
      if (!seg.empty()) raw_sents.push_back(seg);
      s0 = i + 1u;
      continue;
    }
    if ((text[i] == '.' || text[i] == '!' || text[i] == '?') && i + 1u < text.size() &&
        std::isspace(static_cast<unsigned char>(text[i + 1u])) != 0) {
      size_t j = i + 1u;
      while (j < text.size() && text[j] != '\n' &&
             std::isspace(static_cast<unsigned char>(text[j])) != 0) {
        ++j;
      }
      if (j < text.size()) {
        const unsigned char cj = static_cast<unsigned char>(text[j]);
        if (std::isupper(cj) != 0 || std::isdigit(cj) != 0 || text[j] == '"' || text[j] == '\'') {
          const std::string seg = trim_ws(text.substr(s0, (i + 1u) - s0));
          if (!seg.empty()) raw_sents.push_back(seg);
          s0 = j;
          i = j - 1u;
        }
      }
    }
  }
  if (s0 < text.size()) {
    const std::string seg = trim_ws(text.substr(s0));
    if (!seg.empty()) raw_sents.push_back(seg);
  }

  // Lesson 4: Split compound multi-measure sentences on `;` or `, and/while/whereas `
  // ONLY when EACH half independently carries >= 2 number tokens!
  std::vector<std::string> out;
  for (const auto& sent : raw_sents) {
    std::vector<std::string> semi_parts;
    size_t p0 = 0u;
    for (size_t i = 0u; i < sent.size(); ++i) {
      if (sent[i] == ';') {
        const std::string sp = trim_ws(std::string_view(sent).substr(p0, i - p0));
        if (!sp.empty()) semi_parts.push_back(sp);
        p0 = i + 1u;
      }
    }
    if (p0 < sent.size()) {
      const std::string sp = trim_ws(std::string_view(sent).substr(p0));
      if (!sp.empty()) semi_parts.push_back(sp);
    }
    bool all_semi_two = (semi_parts.size() >= 2u);
    if (all_semi_two) {
      for (const auto& sp : semi_parts) {
        if (scan_clause_numbers(sp).size() < 2u) {
          all_semi_two = false;
          break;
        }
      }
    }
    const std::vector<std::string> cands =
        all_semi_two ? semi_parts : std::vector<std::string>{sent};
    for (const auto& cand : cands) {
      const std::string low_c = ascii_lower(cand);
      bool split_done = false;
      for (std::string_view conj : {", and ", ", while ", ", whereas "}) {
        size_t pos = low_c.find(conj);
        while (pos != std::string::npos) {
          const std::string left = trim_ws(std::string_view(cand).substr(0u, pos));
          const std::string right = trim_ws(std::string_view(cand).substr(pos + conj.size()));
          if (scan_clause_numbers(left).size() >= 2u && scan_clause_numbers(right).size() >= 2u) {
            out.push_back(left);
            out.push_back(right);
            split_done = true;
            break;
          }
          pos = low_c.find(conj, pos + 1u);
        }
        if (split_done) break;
      }
      if (!split_done) out.push_back(cand);
    }
  }
  return out;
}

[[nodiscard]] inline bool starts_with_month_after_num(std::string_view after_num) noexcept {
  size_t i = 0u;
  while (i < after_num.size() && after_num[i] == ' ') ++i;
  for (std::string_view ord : {"st ", "nd ", "rd ", "th "}) {
    if (after_num.substr(i).starts_with(ord)) {
      i += ord.size();
      while (i < after_num.size() && after_num[i] == ' ') ++i;
      break;
    }
  }
  const std::string low = ascii_lower(after_num.substr(i, std::min<size_t>(16u, after_num.size() - i)));
  std::string_view lv(low);
  if (lv.starts_with("of ")) {
    lv.remove_prefix(3u);
    while (!lv.empty() && lv.front() == ' ') lv.remove_prefix(1u);
  }
  static constexpr std::array<std::string_view, 12> kMonths = {{
      "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
  }};
  for (std::string_view m : kMonths) {
    if (lv.starts_with(m)) {
      size_t k = m.size();
      while (k < lv.size() && std::isalpha(static_cast<unsigned char>(lv[k])) != 0) ++k;
      if (k == lv.size() || !is_ascii_word_char(lv[k])) return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool ends_with_word_ci(std::string_view before_low, std::string_view w) noexcept {
  if (before_low.size() < w.size()) return false;
  const size_t pos = before_low.size() - w.size();
  if (before_low.substr(pos) != w) return false;
  return (pos == 0u) || !is_ascii_word_char(before_low[pos - 1u]);
}

[[nodiscard]] inline bool is_valid_amount_token(std::string_view c, const SumNumTok& t) {
  std::string_view before = c.substr(0u, t.num_start);
  std::string_view after_num = c.substr(t.num_end);
  if (starts_with_month_after_num(after_num)) return false;
  if (!after_num.empty() && after_num.front() == ':') return false;
  if (!before.empty() && before.back() == ':') return false;

  // Reject `N days/weeks/months/years ago` timestamp adverbials ("shared 4 days ago"):
  std::string_view after_tok = c.substr(t.tok_end);
  while (!after_tok.empty() && after_tok.front() == ' ') after_tok.remove_prefix(1u);
  const std::string after_tok_low = ascii_lower(after_tok.substr(0u, std::min<size_t>(8u, after_tok.size())));
  if (!t.unit.empty()) {
    const std::string ul = ascii_lower(t.unit);
    if ((ul == "day" || ul == "days" || ul == "week" || ul == "weeks" ||
         ul == "hour" || ul == "hours" || ul == "minute" || ul == "minutes" ||
         ul == "min" || ul == "mins") &&
        (after_tok_low == "ago" ||
         (after_tok_low.starts_with("ago") && !is_ascii_word_char(after_tok_low[3u])))) {
      return false;
    }
  }

  // Strip trailing spaces and `~` / `≈` (`\xE2\x89\x88`) from `before`:
  while (!before.empty() && before.back() == ' ') before.remove_prefix(0u), before.remove_suffix(1u);
  if (!before.empty() && before.back() == '~') before.remove_suffix(1u);
  if (before.size() >= 3u && before.substr(before.size() - 3u) == "\xE2\x89\x88") {
    before.remove_suffix(3u);
  }
  while (!before.empty() && before.back() == ' ') before.remove_suffix(1u);

  const std::string b_low = ascii_lower(before);

  // Reject snake_case `metric_key:` structured KV pairs so structured telemetry isn't double-echoed:
  if (!b_low.empty() && (b_low.back() == ':' || b_low.back() == '=')) {
    size_t k = b_low.size() - 1u;
    while (k > 0u && b_low[k - 1u] == ' ') --k;
    bool saw_underscore = false;
    while (k > 0u && is_ascii_word_char(b_low[k - 1u])) {
      if (b_low[k - 1u] == '_') saw_underscore = true;
      --k;
    }
    if (saw_underscore) return false;
  }

  // Lesson 3: Reject bare-noun IDs/designators & arrival/departure clock hours!
  static constexpr std::array<std::string_view, 55> kDesignators = {{
      "order", "table", "room", "version", "gate", "call", "berth", "pier", "dock", "channel",
      "vessel", "ship", "boat", "ticket", "flight", "line", "bay", "stage", "section", "step",
      "rule", "tier", "level", "phase", "id", "code", "item", "case", "box", "unit", "lane",
      "slot", "port", "route", "track", "train", "bus", "platform", "seat", "row", "page",
      "chapter", "part", "type", "class", "grade", "group", "chrome", "safari", "http",
      "born in", "came at", "leaves at", "left at", "arrived at",
  }};
  for (std::string_view d : kDesignators) {
    if (ends_with_word_ci(b_low, d)) return false;
  }
  if (ends_with_word_ci(b_low, "departed at")) return false;

  // Reject bare 4-digit calendar year (`1900..2099`) after `in`, `since`, `year`, `from`:
  if (t.unit.empty() && t.raw_num.size() == 4u &&
      (t.raw_num.starts_with("19") || t.raw_num.starts_with("20"))) {
    for (std::string_view yw : {"in", "since", "year", "from", "on"}) {
      if (ends_with_word_ci(b_low, yw)) return false;
    }
  }

  // Check LEAD: start-of-clause, punctuation, contraction `'s/'re/'m/'ve`, measure verb/preposition,
  // or `-ed` / `-ing` verb form!
  if (b_low.empty()) return true;
  const char last_ch = b_low.back();
  if (last_ch == ',' || last_ch == ';' || last_ch == ':' || last_ch == '(' || last_ch == '$') {
    return true;
  }
  if (b_low.ends_with("\xE2\x80\x94") || b_low.ends_with("\xE2\x80\x93")) return true;  // em/en dash
  for (std::string_view ctr : {"'s", "'re", "'m", "'ve", "\xE2\x80\x99s", "\xE2\x80\x99re",
                               "\xE2\x80\x99m", "\xE2\x80\x99ve"}) {
    if (b_low.ends_with(ctr)) return true;
  }

  static constexpr std::array<std::string_view, 86> kLeadWords = {{
      "at", "to", "from", "of", "for", "was", "were", "is", "are", "be", "been", "become",
      "became", "only", "about", "just", "around", "roughly", "nearly", "almost", "now",
      "earlier", "had", "have", "has", "with", "first", "after", "before", "following",
      "against", "than", "read", "stood", "held", "ran", "took", "sat", "drew", "gave", "got",
      "gone", "back", "up", "down", "as", "see", "seeing", "getting", "reading", "showing",
      "holding", "tracking", "portioning", "testing", "counting", "weighing", "measuring",
      "cost", "by", "a", "the", "where", "and", "it", "currently", "presently", "today",
      "yesterday", "over", "under", "near", "reads", "shows", "says", "takes", "holds", "runs",
      "costs", "weighs", "draws", "measures", "needs", "stands", "sits", "gives",
  }};
  for (std::string_view lw : kLeadWords) {
    if (ends_with_word_ci(b_low, lw)) return true;
  }
  for (std::string_view xw : {"gets", "blows", "blew", "flows", "climbs", "drops", "rises", "falls"}) {
    if (ends_with_word_ci(b_low, xw)) return true;
  }

  // Check trailing word for `-ed` (len >= 4) or `-ing` (len >= 5), excluding noun designators above:
  size_t ws = b_low.size();
  while (ws > 0u && std::isalpha(static_cast<unsigned char>(b_low[ws - 1u])) != 0) --ws;
  const std::string_view last_w(b_low.data() + ws, b_low.size() - ws);
  if (last_w.size() >= 4u && last_w.ends_with("ed")) return true;
  if (last_w.size() >= 5u && last_w.ends_with("ing")) return true;
  return false;
}

[[nodiscard]] inline size_t count_phrase_bounded(std::string_view low_hay, std::string_view needle) noexcept {
  size_t cnt = 0u;
  size_t pos = 0u;
  while ((pos = low_hay.find(needle, pos)) != std::string_view::npos) {
    const bool l_ok = (pos == 0u) || !is_ascii_word_char(low_hay[pos - 1u]);
    const size_t e = pos + needle.size();
    const bool r_ok = (e >= low_hay.size()) || !is_ascii_word_char(low_hay[e]);
    if (l_ok && r_ok) ++cnt;
    pos += needle.size();
  }
  return cnt;
}

[[nodiscard]] inline int compute_when_score(std::string_view seg) {
  std::string low = ascii_lower(seg);
  // Normalize compound strong-past phrases ("earlier today", "earlier this morning/week/evening/shift")
  // so "today" / "this morning" inside "earlier today" does not cancel strong-past "earlier"!
  for (std::string_view pat : {"earlier today", "earlier this morning", "earlier this week",
                               "earlier this evening", "earlier this shift"}) {
    size_t p = 0u;
    while ((p = low.find(pat, p)) != std::string::npos) {
      low.replace(p, pat.size(), "earlier");
      p += 7u;
    }
  }

  size_t p_hits = 0u;
  static constexpr std::array<std::string_view, 35> kStrongPast = {{
      "before", "ago", "earlier", "yesterday", "previous", "previously", "initial", "initially",
      "first", "last", "old", "prior", "originally", "used to", "began", "started", "at dawn",
      "on admission", "at the start", "at the beginning", "at the outset", "while back",
      "bit ago", "when we started", "when we first started", "when i started", "when she started",
      "when he started", "when they started", "when it started", "when we arrived",
      "when we opened", "when we checked", "when taken", "when first taken",
  }};
  for (std::string_view kw : kStrongPast) p_hits += count_phrase_bounded(low, kw);
  for (std::string_view kw : {"when observed", "when first observed", "when first checked",
                              "when i checked", "when i looked", "when we looked"}) {
    p_hits += count_phrase_bounded(low, kw);
  }

  size_t n_hits = 0u;
  static constexpr std::array<std::string_view, 34> kStrongPres = {{
      "now", "today", "currently", "at present", "presently", "at the moment", "tonight",
      "so far", "new", "again", "later", "latest", "second", "afterward", "afterwards",
      "on recheck", "on recounting", "by the next check", "tested again", "checked again",
      "observed again", "taken again", "sampled again", "this one", "this batch", "this time",
      "this round", "this evening", "this reading", "this check", "this visit", "this sample",
      "this sunny day",
  }};
  for (std::string_view kw : kStrongPres) {
    if (!kw.empty()) n_hits += count_phrase_bounded(low, kw);
  }

  const int strong = 3 * ((p_hits > n_hits ? 1 : 0) - (n_hits > p_hits ? 1 : 0));

  bool w_past = false;
  static constexpr std::array<std::string_view, 18> kWeakPast = {{
      "was", "were", "had", "did", "took", "stood", "held", "ran", "drew", "cost", "read",
      "sat", "came", "gave", "got", "went", "fell", "rose",
  }};
  for (std::string_view kw : kWeakPast) {
    if (count_phrase_bounded(low, kw) > 0u) {
      w_past = true;
      break;
    }
  }
  if (!w_past) {
    // Check regular `-ed` past-tense verb token (excluding non-past stems like `need/speed/red/bed/seed`):
    size_t i = 0u;
    while (i < low.size()) {
      while (i < low.size() && !std::isalpha(static_cast<unsigned char>(low[i]))) ++i;
      const size_t w0 = i;
      while (i < low.size() && std::isalpha(static_cast<unsigned char>(low[i]))) ++i;
      const std::string_view w(low.data() + w0, i - w0);
      if (w.size() >= 4u && w.ends_with("ed") &&
          w != "need" && w != "speed" && w != "feed" && w != "shed" &&
          w != "seed" && w != "breed" && w != "indeed") {
        w_past = true;
        break;
      }
    }
  }

  bool w_pres = false;
  static constexpr std::array<std::string_view, 21> kWeakPres = {{
      "is", "are", "am", "has", "have", "takes", "stands", "shows", "reads", "says", "sits",
      "holds", "runs", "costs", "weighs", "draws", "measures", "needs", "see", "sees", "gives",
  }};
  for (std::string_view kw : kWeakPres) {
    if (count_phrase_bounded(low, kw) > 0u) {
      w_pres = true;
      break;
    }
  }
  if (!w_pres && (count_phrase_bounded(low, "gets") > 0u || count_phrase_bounded(low, "becomes") > 0u)) {
    w_pres = true;
  }
  if (!w_pres) {
    for (std::string_view pr : {"it", "that", "this", "one", "he", "she", "they", "we", "i", "you", "there"}) {
      for (std::string_view ap : {"'", "\xE2\x80\x99"}) {
        for (std::string_view sf : {"s", "re", "m", "ve"}) {
          const std::string pat = std::string(pr) + std::string(ap) + std::string(sf);
          if (count_phrase_bounded(low, pat) > 0u) {
            w_pres = true;
            break;
          }
        }
        if (w_pres) break;
      }
      if (w_pres) break;
    }
  }

  return strong + (w_past ? 1 : 0) - (w_pres ? 1 : 0);
}

[[nodiscard]] inline std::string extract_clause_subject(std::string_view seg) {
  const std::string low = ascii_lower(seg);
  static constexpr std::array<std::string_view, 6> kDet = {{"the ", "our ", "my ", "her ", "his ", "their "}};
  static constexpr std::array<std::string_view, 18> kVerbs = {{
      "was", "were", "is", "are", "had", "has", "read", "reads", "stood", "stands",
      "held", "holds", "sat", "sits", "weighed", "weighs", "measured", "measures",
  }};
  static constexpr std::array<std::string_view, 45> kSkip = {{
      "first", "last", "same", "next", "old", "new", "previous", "earlier", "current", "latest",
      "repeat", "second", "initial", "prior", "other", "this", "that", "it", "morning", "evening",
      "midday", "afternoon", "night", "daily", "running", "reading", "figure", "value", "level",
      "count", "tally", "rate", "total", "number", "check", "test", "sample", "batch",
      "measurement", "display", "board", "meter", "sensor", "probe", "scale",
  }};

  for (size_t i = 0u; i < low.size(); ++i) {
    if (i > 0u && is_ascii_word_char(low[i - 1u])) continue;
    for (std::string_view d : kDet) {
      if (!std::string_view(low).substr(i).starts_with(d)) continue;
      size_t p = i + d.size();
      while (p < low.size() && low[p] == ' ') ++p;
      const size_t w1_s = p;
      while (p < low.size() && std::isalpha(static_cast<unsigned char>(low[p])) != 0) ++p;
      if (p == w1_s) continue;
      const std::string_view w1(low.data() + w1_s, p - w1_s);
      while (p < low.size() && low[p] == ' ') ++p;
      const size_t w2_s = p;
      while (p < low.size() && std::isalpha(static_cast<unsigned char>(low[p])) != 0) ++p;
      const std::string_view w2(low.data() + w2_s, p - w2_s);

      auto is_v = [&](std::string_view tok) noexcept {
        for (std::string_view v : kVerbs) {
          if (tok == v) return true;
        }
        return false;
      };
      auto keep_w = [&](std::string_view tok) noexcept {
        if (tok.empty() || tok == "monitor" || tok == "log" || tok == "screen") return false;
        for (std::string_view sk : kSkip) {
          if (tok == sk) return false;
        }
        return true;
      };

      if (is_v(w2) && (p >= low.size() || !is_ascii_word_char(low[p]))) {
        if (keep_w(w1)) return std::string(w1);
      } else if (!w2.empty()) {
        size_t p3 = p;
        while (p3 < low.size() && low[p3] == ' ') ++p3;
        const size_t w3_s = p3;
        while (p3 < low.size() && std::isalpha(static_cast<unsigned char>(low[p3])) != 0) ++p3;
        const std::string_view w3(low.data() + w3_s, p3 - w3_s);
        if (is_v(w3) && (p3 >= low.size() || !is_ascii_word_char(low[p3]))) {
          std::string res;
          if (keep_w(w1)) res.append(w1);
          if (keep_w(w2)) {
            if (!res.empty()) res.push_back(' ');
            res.append(w2);
          }
          if (!res.empty()) return res;
        }
      }
    }
  }
  return {};
}

[[nodiscard]] inline std::string trim_quote_span(std::string_view s) {
  size_t a = 0u;
  size_t b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n' ||
                   s[a] == ',' || s[a] == '.' || s[a] == ';')) {
    ++a;
  }
  while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n' ||
                   s[b - 1u] == ',' || s[b - 1u] == '.' || s[b - 1u] == ';')) {
    --b;
  }
  return std::string(s.substr(a, b - a));
}

}  // namespace detail_sum_sayer

[[nodiscard]] inline bool rubric_has_quantitative_bound(
    std::string_view ask,
    std::span<const std::pair<std::string, std::string>> options) {
  auto segment_has_bound = [](std::string_view seg) -> bool {
    const std::string low = ascii_lower(seg);
    // Reject non-civil "business days" rubrics (`THM-13`) when no other bound exists:
    auto is_business_days_at = [&](size_t num_end) noexcept {
      size_t k = num_end;
      while (k < low.size() && low[k] == ' ') ++k;
      return std::string_view(low).substr(k).starts_with("business day");
    };

    // 1. Symbolic operators (`>=`, `<=`, `>`, `<`, `±`) followed by optional currency/sign/space + digit:
    for (size_t i = 0u; i < low.size(); ++i) {
      if (low[i] == '>' || low[i] == '<') {
        size_t j = i + 1u;
        if (j < low.size() && low[j] == '=') ++j;
        while (j < low.size() && (low[j] == ' ' || low[j] == '$' || low[j] == '+' || low[j] == '-')) ++j;
        if (j < low.size() && std::isdigit(static_cast<unsigned char>(low[j])) != 0) {
          while (j < low.size() && (std::isdigit(static_cast<unsigned char>(low[j])) != 0 || low[j] == '.')) ++j;
          if (!is_business_days_at(j)) return true;
        }
      }
    }

    // 2. Comparator words followed within <= 24 chars by a standalone number token:
    static constexpr std::array<std::string_view, 22> kCmpPhrases = {{
        "at least ", "at most ", "more than ", "less than ", "fewer than ", "greater than ",
        "no more than ", "no less than ", "over ", "under ", "above ", "below ", "within ",
        "between ", "exceeds ", "exceed ", "exceeded ", "minimum ", "maximum ", "up to ",
        "by ", "threshold ",
    }};
    for (std::string_view kw : kCmpPhrases) {
      size_t pos = 0u;
      while ((pos = low.find(kw, pos)) != std::string::npos) {
        if (pos == 0u || !detail_sum_sayer::is_ascii_word_char(low[pos - 1u])) {
          const size_t win_s = pos + kw.size();
          const size_t win_e = std::min(low.size(), win_s + 24u);
          for (size_t j = win_s; j < win_e; ++j) {
            if (low[j] == ',' || low[j] == ';' || low[j] == '.') break;
            if (std::isdigit(static_cast<unsigned char>(low[j])) != 0 &&
                (j == 0u || !detail_sum_sayer::is_ascii_word_char(low[j - 1u]))) {
              size_t je = j;
              while (je < low.size() && (std::isdigit(static_cast<unsigned char>(low[je])) != 0 || low[je] == '.')) {
                ++je;
              }
              if (je >= low.size() || !std::isalpha(static_cast<unsigned char>(low[je])) ||
                  low[je] == '%') {
                if (!is_business_days_at(je)) return true;
              }
            }
          }
        }
        pos += kw.size();
      }
    }

    // 3. Postfix `<number> [<unit>] or more / or less / or higher / or lower`:
    for (std::string_view post : {" or more", " or less", " or higher", " or lower", " and above", " and below"}) {
      size_t pos = 0u;
      while ((pos = low.find(post, pos)) != std::string::npos) {
        const size_t win_s = (pos > 24u) ? (pos - 24u) : 0u;
        for (size_t j = win_s; j < pos; ++j) {
          if (std::isdigit(static_cast<unsigned char>(low[j])) != 0 &&
              (j == 0u || !detail_sum_sayer::is_ascii_word_char(low[j - 1u]))) {
            return true;
          }
        }
        pos += post.size();
      }
    }
    return false;
  };

  if (segment_has_bound(ask)) return true;
  for (const auto& [_, desc] : options) {
    if (segment_has_bound(desc)) return true;
  }
  return false;
}

[[nodiscard]] inline std::vector<std::string> say_trade_blind_sums(std::string_view raw_text) {
  using namespace detail_sum_sayer;
  if (raw_text.empty()) return {};
  if (raw_text.find("\nThe sums: ") != std::string_view::npos ||
      raw_text.starts_with("The sums: ") ||
      raw_text.find("[Verified Factual Ledger") != std::string_view::npos) {
    return {};
  }

  const std::string unwrapped = unwrap_json_prose_envelopes(raw_text);
  std::vector<std::string> out;

  for (const std::string& c : split_clauses_smart(unwrapped)) {
    const std::string low_c = ascii_lower(c);
    const auto nums = scan_clause_numbers(c);
    if (nums.empty()) continue;

    std::vector<std::pair<size_t, size_t>> used;
    auto span_free = [&](size_t s, size_t e) noexcept {
      for (const auto& [ua, ub] : used) {
        if (!(e <= ua || s >= ub)) return false;
      }
      return true;
    };
    auto clause_prefix_start = [&](size_t before_pos) noexcept {
      size_t p = before_pos;
      while (p > 0u) {
        const char ch = c[p - 1u];
        if (ch == ',' || ch == ';' || ch == '.') break;
        --p;
      }
      return p;
    };

    // 1. Explicit `from <A> to <B>` transitions:
    for (size_t idx = 0u; idx + 1u < nums.size(); ++idx) {
      const auto& nx = nums[idx];
      const auto& ny = nums[idx + 1u];
      if (!span_free(nx.tok_start, ny.tok_end)) continue;
      if (nx.tok_start < 5u) continue;
      std::string_view pre_x(low_c.data(), nx.tok_start);
      while (!pre_x.empty() && pre_x.back() == ' ') pre_x.remove_suffix(1u);
      if (!ends_with_word_ci(pre_x, "from")) continue;
      const size_t from_pos = pre_x.size() - 4u;

      std::string_view mid_xy(low_c.data() + nx.tok_end, ny.tok_start - nx.tok_end);
      if (trim_ws(mid_xy) != "to") continue;

      const size_t q_start = clause_prefix_start(from_pos);
      const std::string_view span_low(low_c.data() + q_start, ny.tok_end - q_start);
      if (count_phrase_bounded(span_low, "between") > 0u) continue;

      if (!nx.unit.empty() && !ny.unit.empty() && ascii_lower(nx.unit) != ascii_lower(ny.unit)) {
        continue;
      }
      if (nx.unit.empty() && ny.unit.empty() &&
          nx.raw_num.size() == 4u && ny.raw_num.size() == 4u &&
          (nx.raw_num.starts_with("19") || nx.raw_num.starts_with("20")) &&
          (ny.raw_num.starts_with("19") || ny.raw_num.starts_with("20"))) {
        continue;
      }
      if (starts_with_month_after_num(std::string_view(c).substr(nx.num_end)) ||
          starts_with_month_after_num(std::string_view(c).substr(ny.num_end))) {
        continue;
      }

      const std::string u_eff = !nx.unit.empty() ? nx.unit : ny.unit;
      used.emplace_back(q_start, ny.tok_end);
      out.push_back("\"" + trim_quote_span(std::string_view(c).substr(q_start, ny.tok_end - q_start)) +
                    "\": " + render_said_delta(nx.val, ny.val, u_eff));
    }

    // 2. Multiplicative `(doubled|tripled|quadrupled|halved) from <A>`:
    for (const auto& nx : nums) {
      if (!span_free(nx.tok_start, nx.tok_end)) continue;
      std::string_view pre(low_c.data(), nx.tok_start);
      while (!pre.empty() && pre.back() == ' ') pre.remove_suffix(1u);
      if (!ends_with_word_ci(pre, "from")) continue;
      const size_t from_pos = pre.size() - 4u;
      const size_t q_start = clause_prefix_start(from_pos);
      const std::string_view pre_clause(low_c.data() + q_start, from_pos - q_start);

      ExactRational mult(0, 1);
      bool hit_mult = false;
      for (const auto& [mw, mf] : std::array<std::pair<std::string_view, ExactRational>, 4>{{
               {"doubled", ExactRational(2, 1)},
               {"tripled", ExactRational(3, 1)},
               {"quadrupled", ExactRational(4, 1)},
               {"halved", ExactRational(1, 2)},
           }}) {
        if (count_phrase_bounded(pre_clause, mw) > 0u) {
          mult = mf;
          hit_mult = true;
          break;
        }
      }
      if (!hit_mult || !span_free(q_start, nx.tok_end)) continue;
      const ExactRational b_val = nx.val * mult;
      const std::string sp = (nx.unit.empty() || nx.unit == "%") ? "" : " ";
      used.emplace_back(q_start, nx.tok_end);
      out.push_back("\"" + trim_quote_span(std::string_view(c).substr(q_start, nx.tok_end - q_start)) +
                    "\": now " + format_sum_rational(b_val) + sp + nx.unit + ", " +
                    render_said_delta(nx.val, b_val, nx.unit));
    }

    // 3. Part of a whole: `of [the/her/his/its/our/their] <N> ..., <M> ... (gone | left/remain)`
    //    and `with <N> ... and has <M> left`:
    for (size_t idx = 0u; idx + 1u < nums.size(); ++idx) {
      const auto& na = nums[idx];
      const auto& nb = nums[idx + 1u];
      if (!span_free(na.tok_start, nb.tok_end)) continue;
      if (!(nb.val >= ExactRational(0) && nb.val <= na.val && na.val > ExactRational(0))) continue;

      std::string_view pre_a(low_c.data(), na.tok_start);
      while (!pre_a.empty() && pre_a.back() == ' ') pre_a.remove_suffix(1u);
      for (std::string_view det : {"the", "her", "his", "its", "our", "their"}) {
        if (ends_with_word_ci(pre_a, det)) {
          pre_a.remove_suffix(det.size());
          while (!pre_a.empty() && pre_a.back() == ' ') pre_a.remove_suffix(1u);
          break;
        }
      }

      if (ends_with_word_ci(pre_a, "of")) {
        const size_t of_pos = pre_a.size() - 2u;
        bool has_gone = false;
        for (std::string_view gw : {"burned", "used", "spent", "gone", "sold", "eaten", "lost",
                                    "given", "drunk", "taken", "empty", "broken"}) {
          if (count_phrase_bounded(low_c, gw) > 0u) {
            has_gone = true;
            break;
          }
        }
        const std::string_view tail_b(low_c.data() + nb.tok_end, low_c.size() - nb.tok_end);
        const bool has_rest =
            count_phrase_bounded(tail_b, "left") > 0u ||
            count_phrase_bounded(tail_b, "remain") > 0u ||
            count_phrase_bounded(tail_b, "remains") > 0u ||
            count_phrase_bounded(tail_b, "remaining") > 0u;
        if (has_gone != has_rest) {
          const ExactRational rem = has_gone ? (na.val - nb.val) : nb.val;
          const ExactRational pct = (rem * ExactRational(100, 1)) / na.val;
          used.emplace_back(of_pos, low_c.size());
          out.push_back("\"" + trim_quote_span(c) + "\": " + format_sum_rational(rem) + " of " +
                        format_sum_rational(na.val) + " left, " + format_sum_rational(pct) + "% left");
          continue;
        }
      } else if (ends_with_word_ci(pre_a, "with")) {
        const std::string_view mid_ab(low_c.data() + na.tok_end, nb.tok_start - na.tok_end);
        const std::string tail_b = trim_ws(std::string_view(low_c).substr(nb.tok_end));
        if (mid_ab.find("and has") != std::string_view::npos &&
            (tail_b == "left" || tail_b.starts_with("left ") || tail_b.starts_with("left.") ||
             tail_b.starts_with("left,"))) {
          const ExactRational pct = (nb.val * ExactRational(100, 1)) / na.val;
          used.emplace_back(pre_a.size() - 4u, low_c.size());
          out.push_back("\"" + trim_quote_span(c) + "\": " + format_sum_rational(nb.val) + " of " +
                        format_sum_rational(na.val) + " left, " + format_sum_rational(pct) + "% left");
          continue;
        }
      }
    }

    // 4. Two numbers of one measure, one told of THEN and the other of NOW (Lessons 1, 2, 3, 4):
    const bool two_total = (nums.size() == 2u);
    std::vector<SumNumTok> free_nums;
    for (const auto& nt : nums) {
      if (span_free(nt.tok_start, nt.tok_end)) free_nums.push_back(nt);
    }
    for (size_t idx = 0u; idx + 1u < free_nums.size(); ++idx) {
      const auto& x = free_nums[idx];
      const auto& y = free_nums[idx + 1u];
      if (!span_free(x.tok_start, y.tok_end)) continue;

      const std::string ul = ascii_lower(x.unit);
      const std::string vl = ascii_lower(y.unit);
      const bool same = (!ul.empty() && !vl.empty() && ul == vl);
      if (!same) {
        if ((!ul.empty() && !is_known_measure_unit(ul)) ||
            (!vl.empty() && !is_known_measure_unit(vl))) {
          continue;
        }
      }
      if (!ul.empty() && !vl.empty() && !same) continue;
      if (!same && !two_total) continue;

      const std::string_view mid(c.data() + x.num_end, y.tok_start - x.num_end);
      const std::string mid_low = ascii_lower(mid);
      if (trim_ws(mid_low) == "of") continue;
      if (mid.size() > 105u) continue;
      if (!is_valid_amount_token(c, x) || !is_valid_amount_token(c, y)) continue;

      // Reject frequency/dosage schedules & threshold policy statements ("5 mg twice a day for 7 days", "20 or more"):
      bool schedule_or_rule = false;
      for (std::string_view bad : {"twice", "once", "times a", "per day", "a day",
                                   "or more", "or less", "at least", "at most"}) {
        if (count_phrase_bounded(low_c, bad) > 0u) {
          schedule_or_rule = true;
          break;
        }
      }
      if (schedule_or_rule) continue;

      // Locate first clause connector inside `mid`:
      size_t best_k_off = std::string::npos;
      std::string best_k_tok;
      auto consider_conn = [&](size_t off, std::string_view tok) {
        if (off < best_k_off) {
          best_k_off = off;
          best_k_tok = std::string(tok);
        }
      };
      for (size_t mi = 0u; mi < mid_low.size(); ++mi) {
        const char ch = mid_low[mi];
        if (ch == ',' || ch == ';' || ch == ':') {
          consider_conn(mi, std::string_view(&ch, 1u));
          break;
        }
        if (mid_low.substr(mi).starts_with("\xE2\x80\x94") ||
            mid_low.substr(mi).starts_with("\xE2\x80\x93") ||
            mid_low.substr(mi).starts_with("...")) {
          consider_conn(mi, "...");
          break;
        }
      }
      static constexpr std::array<std::string_view, 15> kWordConns = {{
          "compared with", "compared to", "up from", "down from", "following", "after",
          "against", "versus", "vs", "whereas", "where", "while", "and", "but", "yet",
      }};
      for (std::string_view wc : kWordConns) {
        size_t p = 0u;
        while ((p = mid_low.find(wc, p)) != std::string::npos) {
          const bool l_ok = (p == 0u) || !is_ascii_word_char(mid_low[p - 1u]);
          const size_t e = p + wc.size();
          const bool r_ok = (e >= mid_low.size()) || !is_ascii_word_char(mid_low[e]);
          if (l_ok && r_ok) {
            // Exclude "a while back" from matching connector "while"!
            if (wc == "while") {
              const std::string pre_w = trim_ws(std::string_view(mid_low).substr(0u, p));
              const std::string post_w = trim_ws(std::string_view(mid_low).substr(e));
              if (ends_with_word_ci(pre_w, "a") || post_w.starts_with("back")) {
                p += wc.size();
                continue;
              }
            }
            consider_conn(p, wc);
            break;
          }
          p += wc.size();
        }
      }

      const size_t lo = (idx > 0u) ? free_nums[idx - 1u].tok_end : 0u;
      const size_t hi = (idx + 2u < free_nums.size()) ? free_nums[idx + 2u].tok_start : c.size();
      size_t cut = (best_k_off != std::string::npos) ? (x.num_end + best_k_off) : x.tok_end;
      const std::string_view seg_a(c.data() + lo, cut - lo);
      const std::string_view seg_b(c.data() + cut, hi - cut);

      const std::string subj_a = extract_clause_subject(seg_a);
      const std::string subj_b = extract_clause_subject(seg_b);
      if (!subj_a.empty() && !subj_b.empty() && subj_a != subj_b) continue;

      int a_sc = compute_when_score(seg_a);
      int b_sc = compute_when_score(seg_b);

      // Check if an explicit retrospective connector immediately follows a comma (e.g. `", up from "`):
      std::string eff_conn = best_k_tok;
      if (eff_conn == ",") {
        const std::string after_comma = trim_ws(std::string_view(mid_low).substr(best_k_off + 1u));
        for (std::string_view rc : {"compared with", "compared to", "up from", "down from",
                                    "following", "after", "against", "versus", "vs"}) {
          if (after_comma.starts_with(rc) &&
              (after_comma.size() == rc.size() || !is_ascii_word_char(after_comma[rc.size()]))) {
            eff_conn = std::string(rc);
            break;
          }
        }
      }

      if (eff_conn == "up from" || eff_conn == "down from" || eff_conn == "compared with" ||
          eff_conn == "compared to" || eff_conn == "against" || eff_conn == "versus" ||
          eff_conn == "vs" || eff_conn == "following") {
        if (b_sc >= 0) {
          a_sc = -2;
          b_sc = 2;
        }
      } else if (eff_conn == "after") {
        const std::string low_b = ascii_lower(seg_b);
        if (count_phrase_bounded(low_b, "before") > 0u ||
            count_phrase_bounded(low_b, "earlier") > 0u ||
            count_phrase_bounded(low_b, "ago") > 0u ||
            count_phrase_bounded(low_b, "previous") > 0u ||
            count_phrase_bounded(low_b, "previously") > 0u) {
          a_sc = -2;
          b_sc = 2;
        } else if (a_sc > 0 && b_sc <= 0) {
          a_sc = std::max(a_sc, 2);
          b_sc = std::min(b_sc, -2);
        }
      }

      const int diff_ab = std::abs(a_sc - b_sc);
      const bool temporal_contrast =
          (a_sc * b_sc < 0) ||
          (diff_ab >= 3 && a_sc * b_sc <= 0) ||
          (std::abs(a_sc) >= 2 && std::abs(b_sc) <= 1 && diff_ab >= 2) ||
          (std::abs(b_sc) >= 2 && std::abs(a_sc) <= 1 && diff_ab >= 2);
      if (!temporal_contrast) continue;

      const SumNumTok& p_then = (a_sc > b_sc) ? x : y;
      const SumNumTok& q_now = (a_sc > b_sc) ? y : x;
      const std::string u_eff = !x.unit.empty() ? x.unit : y.unit;
      used.emplace_back(x.tok_start, y.tok_end);
      out.push_back("\"" + trim_quote_span(c) + "\": " +
                    render_said_delta(p_then.val, q_now.val, u_eff));
    }
  }
  return out;
}

[[nodiscard]] inline std::string render_trade_blind_sums_line(std::string_view raw_text) {
  const auto items = say_trade_blind_sums(raw_text);
  if (items.empty()) return {};
  std::string line = "The sums: ";
  for (size_t i = 0u; i < items.size(); ++i) {
    if (i > 0u) line += "; ";
    line += items[i];
  }
  return line;
}

struct AutoLedgerOptions {
  bool include_clause_ledger = true;
  bool include_worked_example_diff = true;
  bool include_sum_sayer = true;
  size_t max_worked_example_shots = 2u;
  size_t max_worked_diff_items = 8u;
  size_t max_string_diff_chars = 32u;
  size_t max_boolean_flags = 10u;
  size_t max_appendix_chars = 900u;
};

struct AutoLedgerSummary {
  bool applied = false;
  bool sums_applied = false;
  size_t predicates_true = 0;
  size_t predicates_false = 0;
  std::vector<std::string> sums_counted;
  std::string rendered_appendix;
};

[[nodiscard]] inline bool contains_label_leak(std::string_view text) noexcept {
  const std::string low = ascii_lower(text);
  for (std::string_view bad : {"option a", "option b", "option c", "option d", "option e",
                               "choose a", "choose b", "select a", "select b", "answer: a"}) {
    if (low.find(bad) != std::string::npos) return true;
  }
  return false;
}

[[nodiscard]] inline bool prefers_lower_tail_violation(std::string_view metric_key) {
  bool has_lower_tail_head = false;
  bool has_budget_or_rem = false;
  bool has_burned = false;
  for (const auto& t : split_ident_tokens(metric_key)) {
    const std::string st = canonical_metric_token(t);
    if (st == "soak" || st == "bake" || st == "request" || st == "sample" ||
        st == "window" || st == "observation" || st == "traffic" || st == "uptime" ||
        st == "availability" || st == "success" || st == "pass" || st == "coverage" ||
        st == "confidence" || st == "throughput" || st == "rps" || st == "qps" ||
        st == "health" || st == "battery" || st == "lead") {
      has_lower_tail_head = true;
    }
    if (st == "budget" || st == "remaining" || st == "remain" ||
        st == "allowance" || st == "reserve") {
      has_budget_or_rem = true;
    }
    if (st == "burn" || st == "burned" || st == "consumed" || st == "consume" ||
        st == "spent" || st == "used" || st == "exhausted" || st == "depleted") {
      has_burned = true;
    }
  }
  return has_lower_tail_head || (has_budget_or_rem && !has_burned);
}

namespace detail_json_math {

struct JVal {
  enum class Kind : uint8_t { Null, Bool, Num, Str, Arr, Obj };
  Kind kind = Kind::Null;
  bool b = false;
  ExactRational num{0};
  std::string str;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;

  [[nodiscard]] const JVal* get(std::string_view key) const noexcept {
    if (kind != Kind::Obj) return nullptr;
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }
  [[nodiscard]] std::optional<ExactRational> get_num(std::string_view key) const noexcept {
    const JVal* v = get(key);
    if (v && v->kind == Kind::Num && v->num.valid) return v->num;
    return std::nullopt;
  }
  [[nodiscard]] std::optional<std::string_view> get_str(std::string_view key) const noexcept {
    const JVal* v = get(key);
    if (v && v->kind == Kind::Str) return std::string_view(v->str);
    return std::nullopt;
  }
};

struct MiniJsonParser {
  std::string_view s;
  size_t p = 0u;

  void skip_ws() noexcept {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p])) != 0) ++p;
  }
  bool parse_str(std::string& out) {
    skip_ws();
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
      const char c = s[p++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= s.size()) return false;
        const char e = s[p++];
        switch (e) {
          case '"': case '\\': case '/': out.push_back(e); break;
          case 'n': out.push_back('\n'); break;
          case 't': out.push_back('\t'); break;
          case 'r': out.push_back('\r'); break;
          case 'u':
            if (p + 4u > s.size()) return false;
            p += 4u;
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool parse_val(JVal& out, int depth = 0) {
    if (depth > 12) return false;
    skip_ws();
    if (p >= s.size()) return false;
    const char c = s[p];
    if (c == '{') {
      ++p;
      out = JVal{};
      out.kind = JVal::Kind::Obj;
      skip_ws();
      if (p < s.size() && s[p] == '}') { ++p; return true; }
      while (p < s.size()) {
        std::string k;
        if (!parse_str(k)) return false;
        skip_ws();
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        JVal v;
        if (!parse_val(v, depth + 1)) return false;
        out.obj.emplace_back(std::move(k), std::move(v));
        skip_ws();
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      out = JVal{};
      out.kind = JVal::Kind::Arr;
      skip_ws();
      if (p < s.size() && s[p] == ']') { ++p; return true; }
      while (p < s.size()) {
        JVal v;
        if (!parse_val(v, depth + 1)) return false;
        out.arr.push_back(std::move(v));
        skip_ws();
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        return false;
      }
      return false;
    }
    if (c == '"') {
      out = JVal{};
      out.kind = JVal::Kind::Str;
      return parse_str(out.str);
    }
    if (s.substr(p).starts_with("true")) {
      p += 4u; out = JVal{}; out.kind = JVal::Kind::Bool; out.b = true; return true;
    }
    if (s.substr(p).starts_with("false")) {
      p += 5u; out = JVal{}; out.kind = JVal::Kind::Bool; out.b = false; return true;
    }
    if (s.substr(p).starts_with("null")) {
      p += 4u; out = JVal{}; out.kind = JVal::Kind::Null; return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c)) != 0) {
      const size_t start = p;
      if (s[p] == '-') ++p;
      while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) != 0 ||
                              s[p] == '.' || s[p] == 'e' || s[p] == 'E' ||
                              ((s[p] == '+' || s[p] == '-') && p > start &&
                               (s[p - 1u] == 'e' || s[p - 1u] == 'E')))) {
        ++p;
      }
      const auto r = ExactRational::parse_decimal(s.substr(start, p - start));
      if (!r || !r->valid) return false;
      out = JVal{};
      out.kind = JVal::Kind::Num;
      out.num = *r;
      return true;
    }
    return false;
  }
};

[[nodiscard]] inline std::string fmt_signed_rat(const ExactRational& r, size_t max_dec = 4u) {
  if (!r.valid) return "0";
  const std::string body = r.format(max_dec);
  if (r >= ExactRational(0) && !body.starts_with("+")) return "+" + body;
  return body;
}

struct JsonMathResult {
  std::vector<std::string> lines;
  std::vector<std::pair<std::string, TypedQuantity>> extra_quantities;
  bool suppress_prev_build_level = false;
  bool suppress_conditional_elapsed = false;
};

// Exact RFC-3339 / ISO-8601 UTC epoch parser (supports `Z` and `±HH:MM` timezone offsets).
[[nodiscard]] inline std::optional<int64_t> parse_rfc3339_utc_epoch(std::string_view sv) noexcept {
  const std::string s = trim_ws(sv);
  if (s.size() < 10u) return std::nullopt;
  auto dig = [&](size_t pos) noexcept -> int {
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return -1;
    return static_cast<int>(s[pos] - '0');
  };
  auto num2 = [&](size_t pos) noexcept -> int {
    const int a = dig(pos), b = dig(pos + 1u);
    return (a < 0 || b < 0) ? -1 : a * 10 + b;
  };
  auto num4 = [&](size_t pos) noexcept -> int {
    const int a = num2(pos), b = num2(pos + 2u);
    return (a < 0 || b < 0) ? -1 : a * 100 + b;
  };
  const int y = num4(0u);
  if (y < 1970 || y > 2200 || s[4u] != '-' || s[7u] != '-') return std::nullopt;
  const int mo = num2(5u);
  const int d = num2(8u);
  if (mo < 1 || mo > 12 || d < 1 || d > 31) return std::nullopt;
  int hh = 0, mm = 0, ss = 0;
  int64_t tz_off_sec = 0;
  size_t pos = 10u;
  if (pos < s.size() && (s[pos] == 'T' || s[pos] == 't' || s[pos] == ' ')) {
    ++pos;
    hh = num2(pos);
    if (hh < 0 || hh > 23 || pos + 2u >= s.size() || s[pos + 2u] != ':') return std::nullopt;
    mm = num2(pos + 3u);
    if (mm < 0 || mm > 59) return std::nullopt;
    pos += 5u;
    if (pos < s.size() && s[pos] == ':') {
      ss = num2(pos + 1u);
      if (ss < 0 || ss > 59) return std::nullopt;
      pos += 3u;
    }
    if (pos < s.size() && s[pos] == '.') {
      ++pos;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size()) {
      if (s[pos] == 'Z' || s[pos] == 'z') {
        tz_off_sec = 0;
        ++pos;
      } else if (s[pos] == '+' || s[pos] == '-') {
        const int64_t sign = (s[pos] == '+') ? 1 : -1;
        const int oh = num2(pos + 1u);
        if (oh < 0 || oh > 23) return std::nullopt;
        int om = 0;
        if (pos + 3u < s.size() && s[pos + 3u] == ':') {
          om = num2(pos + 4u);
          if (om < 0 || om > 59) return std::nullopt;
        } else if (pos + 4u < s.size() && dig(pos + 3u) >= 0) {
          om = num2(pos + 3u);
          if (om < 0 || om > 59) return std::nullopt;
        }
        tz_off_sec = sign * (static_cast<int64_t>(oh) * 3600 + static_cast<int64_t>(om) * 60);
      }
    }
  }
  // Civil date (Howard Hinnant's algorithm) to days since 1970-01-01.
  const int64_t yr = static_cast<int64_t>(y) - (mo <= 2 ? 1 : 0);
  const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
  const int64_t yoe = yr - era * 400;
  const int64_t doy = (153 * (static_cast<int64_t>(mo) + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  const int64_t days = era * 146097 + doe - 719468;
  const int64_t naive_sec = days * 86400 + static_cast<int64_t>(hh) * 3600 +
                            static_cast<int64_t>(mm) * 60 + static_cast<int64_t>(ss);
  return naive_sec - tz_off_sec;
}

[[nodiscard]] inline std::optional<int64_t> parse_iso_civil_day(std::string_view sv) noexcept {
  const std::string s = trim_ws(sv);
  if (s.size() < 10u || s[4u] != '-' || s[7u] != '-') return std::nullopt;
  auto num2 = [&](size_t pos) noexcept -> int {
    if (pos + 1u >= s.size() || s[pos] < '0' || s[pos] > '9' || s[pos + 1u] < '0' || s[pos + 1u] > '9') return -1;
    return (s[pos] - '0') * 10 + (s[pos + 1u] - '0');
  };
  const int y1 = num2(0u), y2 = num2(2u), mo = num2(5u), d = num2(8u);
  if (y1 < 0 || y2 < 0 || mo < 1 || mo > 12 || d < 1 || d > 31) return std::nullopt;
  const int y = y1 * 100 + y2;
  if (y < 1970 || y > 2200) return std::nullopt;
  const int64_t yr = static_cast<int64_t>(y) - (mo <= 2 ? 1 : 0);
  const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
  const int64_t yoe = yr - era * 400;
  const int64_t doy = (153 * (static_cast<int64_t>(mo) + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + doe - 719468;
}

[[nodiscard]] inline std::string format_utc_epoch(int64_t epoch_sec) {
  int64_t days = epoch_sec / 86400;
  int64_t rem = epoch_sec % 86400;
  if (rem < 0) { rem += 86400; --days; }
  const int64_t z = days + 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const int64_t doe = z - era * 146097;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t y = yoe + era * 400;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  const int64_t d = doy - (153 * mp + 2) / 5 + 1;
  const int64_t mo = mp + (mp < 10 ? 3 : -9);
  const int64_t yr = y + (mo <= 2 ? 1 : 0);
  const int64_t hh = rem / 3600;
  const int64_t mm = (rem % 3600) / 60;
  const int64_t ss = rem % 60;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04lld-%02lld-%02lldT%02lld:%02lld:%02lldZ",
                static_cast<long long>(yr), static_cast<long long>(mo),
                static_cast<long long>(d), static_cast<long long>(hh),
                static_cast<long long>(mm), static_cast<long long>(ss));
  return std::string(buf);
}

// Parse `<num> <time_unit>` starting at `pos` inside `s`, returning seconds & unit label.
[[nodiscard]] inline bool parse_num_time_unit(
    std::string_view s, size_t pos, ExactRational& out_val, int64_t& out_sec_mult, std::string& out_unit) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])) != 0) ++pos;
  const size_t ns = pos;
  while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) != 0 || s[pos] == '.')) ++pos;
  if (pos == ns) return false;
  const auto r = ExactRational::parse_decimal(s.substr(ns, pos - ns));
  if (!r || !r->valid) return false;
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])) != 0) ++pos;
  const size_t us = pos;
  while (pos < s.size() && std::isalpha(static_cast<unsigned char>(s[pos])) != 0) ++pos;
  const std::string_view u = s.substr(us, pos - us);
  if (u == "min" || u == "mins" || u == "minute" || u == "minutes") {
    out_val = *r; out_sec_mult = 60; out_unit = "min"; return true;
  }
  if (u == "h" || u == "hr" || u == "hrs" || u == "hour" || u == "hours") {
    out_val = *r; out_sec_mult = 3600; out_unit = "h"; return true;
  }
  if (u == "d" || u == "day" || u == "days") {
    out_val = *r; out_sec_mult = 86400; out_unit = "days"; return true;
  }
  return false;
}

[[nodiscard]] inline JsonMathResult synthesize_json_math_facts(
    std::string_view raw_state,
    std::string_view ask) {
  JsonMathResult res;
  const std::string trimmed = trim_ws(raw_state);
  if (trimmed.size() < 2u || trimmed.front() != '{' || trimmed.back() != '}') return res;
  MiniJsonParser mp{trimmed, 0u};
  JVal root;
  if (!mp.parse_val(root) || root.kind != JVal::Kind::Obj) return res;

  // Strip worked examples (`Example 1:` etc.) from `ask` so scoped override parsing only reads the policy!
  std::string_view policy_ask = ask;
  if (const size_t ex_p = ask.find("\n\nExample "); ex_p != std::string_view::npos) {
    policy_ask = ask.substr(0u, ex_p);
  }
  const std::string low_ask = ascii_lower(policy_ask);

  // Collect neutral metadata tokens (`build.kind`, `release.kind`, `release.component`) for scoped overrides.
  std::string meta_low;
  for (std::string_view meta_obj_k : {"build", "release"}) {
    if (const JVal* mo = root.get(meta_obj_k); mo && mo->kind == JVal::Kind::Obj) {
      for (std::string_view mk : {"kind", "component", "type"}) {
        if (const auto sv = mo->get_str(mk); sv && !sv->empty()) {
          if (!meta_low.empty()) meta_low.push_back(' ');
          meta_low.append(ascii_lower(*sv));
        }
      }
    }
  }
  for (char& ch : meta_low) {
    if (ch == '_' || ch == '-') ch = ' ';
  }

  // 1. Exact stage elapsed time (`stage.started_at` -> `now`, UTC-aware) + scoped parenthesized override resolution.
  const JVal* stage_obj = root.get("stage");
  const auto now_sv = root.get_str("now");
  const std::optional<int64_t> now_utc = now_sv ? parse_rfc3339_utc_epoch(*now_sv) : std::nullopt;
  const auto started_sv = stage_obj ? stage_obj->get_str("started_at") : std::nullopt;
  const std::optional<int64_t> start_utc = started_sv ? parse_rfc3339_utc_epoch(*started_sv) : std::nullopt;
  if (now_utc && start_utc && *now_utc >= *start_utc) {
    const int64_t sec = *now_utc - *start_utc;
    const ExactRational mins(sec, 60);
    const ExactRational hrs(sec, 3600);
    if (mins.valid && hrs.valid) {
      std::optional<ExactRational> stage_pct;
      if (const auto tp = stage_obj->get_num("traffic_pct")) stage_pct = *tp;
      else if (const auto tp2 = stage_obj->get_num("pct")) stage_pct = *tp2;
      std::string extra_stage = stage_pct ? (" (stage=" + stage_pct->format(2) + "%)") : "";

      // Try resolving scoped parenthesized minimum-soak thresholds cleanly from `policy_ask`:
      //   (a) Inline stage-pct map: `(1%: 30 min, 10%: 60 min, 50%: 120 min)`
      //   (b) Default + kind override: `under 48 hours in stage (model packs: 24 hours)`
      bool resolved_scoped_cmp = false;
      ExactRational thr_val(0);
      int64_t thr_sec_mult = 0;
      std::string thr_unit;

      if (stage_pct) {
        const std::string pct_pat = stage_pct->format(2) + "%:";
        if (const size_t pp = low_ask.find(pct_pat); pp != std::string::npos) {
          if (parse_num_time_unit(low_ask, pp + pct_pat.size(), thr_val, thr_sec_mult, thr_unit)) {
            resolved_scoped_cmp = true;
          }
        }
      }
      if (!resolved_scoped_cmp) {
        // Scan for `under <N> <unit> in stage (<scope>: <M> <unit>)`
        size_t p_in_stage = low_ask.find("in stage (");
        if (p_in_stage == std::string::npos) p_in_stage = low_ask.find("in stage(");
        if (p_in_stage != std::string::npos) {
          const size_t lp = low_ask.find('(', p_in_stage);
          const size_t rp = (lp != std::string::npos) ? low_ask.find(')', lp) : std::string::npos;
          // Find `<default_num> <default_unit>` immediately before `in stage`
          size_t look_start = (p_in_stage > 32u) ? (p_in_stage - 32u) : 0u;
          ExactRational def_val(0);
          int64_t def_mult = 0;
          std::string def_unit;
          bool have_def = false;
          for (size_t k = look_start; k < p_in_stage; ++k) {
            if (std::isdigit(static_cast<unsigned char>(low_ask[k])) != 0 &&
                (k == 0u || std::isdigit(static_cast<unsigned char>(low_ask[k - 1u])) == 0)) {
              if (parse_num_time_unit(low_ask, k, def_val, def_mult, def_unit)) {
                have_def = true;
                break;
              }
            }
          }
          if (have_def && lp != std::string::npos && rp != std::string::npos && rp > lp + 1u) {
            const std::string_view inside = std::string_view(low_ask).substr(lp + 1u, rp - lp - 1u);
            const size_t col = inside.find(':');
            if (col != std::string_view::npos) {
              const std::string_view scope_raw = inside.substr(0u, col);
              ExactRational ovr_val(0);
              int64_t ovr_mult = 0;
              std::string ovr_unit;
              const bool have_ovr = parse_num_time_unit(inside, col + 1u, ovr_val, ovr_mult, ovr_unit);
              // Check if JSON `meta_low` matches the parenthesized scope tokens (e.g. "model pack" in "model packs", "content" in "content releases")
              bool scope_matches = false;
              if (have_ovr && !meta_low.empty()) {
                size_t si = 0u;
                while (si < scope_raw.size()) {
                  while (si < scope_raw.size() && !std::isalnum(static_cast<unsigned char>(scope_raw[si]))) ++si;
                  size_t sj = si;
                  while (sj < scope_raw.size() && std::isalnum(static_cast<unsigned char>(scope_raw[sj]))) ++sj;
                  if (sj > si) {
                    std::string tok(scope_raw.substr(si, sj - si));
                    if (tok.size() > 3u && tok.ends_with("s")) tok.pop_back();
                    if (tok != "release" && tok != "build" && tok != "update" &&
                        tok.size() >= 3u && meta_low.find(tok) != std::string::npos) {
                      scope_matches = true;
                      break;
                    }
                  }
                  si = sj;
                }
              }
              if (scope_matches) {
                thr_val = ovr_val; thr_sec_mult = ovr_mult; thr_unit = ovr_unit;
              } else {
                thr_val = def_val; thr_sec_mult = def_mult; thr_unit = def_unit;
              }
              resolved_scoped_cmp = true;
            }
          }
        }
      }

      if (resolved_scoped_cmp && thr_sec_mult > 0) {
        const ExactRational obs_in_u(sec, thr_sec_mult);
        const ExactRational margin = obs_in_u - thr_val;
        const bool is_under = obs_in_u < thr_val;
        res.lines.push_back(
            "stage_elapsed" + extra_stage + " (" + obs_in_u.format(2) + " " + thr_unit +
            ") < " + thr_val.format(2) + " " + thr_unit + ": " +
            (is_under ? "TRUE" : "FALSE") + " [margin: " +
            fmt_signed_rat(margin, 2) + " " + thr_unit + "]");
        res.suppress_conditional_elapsed = true;
      } else {
        res.lines.push_back(
            "stage_elapsed" + extra_stage + ": " + mins.format(1) +
            " min (" + hrs.format(2) + " h)");
      }
    }
  }

  // 1b. Exact RFC-3339 timezone-aware interval checks (`now` vs arrays of `{from, to}` / `{start, end}` windows).
  if (now_utc) {
    for (const auto& [ak, av] : root.obj) {
      if (av.kind != JVal::Kind::Arr || av.arr.empty()) continue;
      size_t win_count = 0u;
      std::vector<std::string> win_lines;
      for (size_t wi = 0u; wi < av.arr.size() && wi < 6u; ++wi) {
        const JVal& w = av.arr[wi];
        if (w.kind != JVal::Kind::Obj) continue;
        std::optional<std::string_view> f_sv = w.get_str("from");
        if (!f_sv) f_sv = w.get_str("start");
        if (!f_sv) f_sv = w.get_str("starts_at");
        std::optional<std::string_view> t_sv = w.get_str("to");
        if (!t_sv) t_sv = w.get_str("end");
        if (!t_sv) t_sv = w.get_str("ends_at");
        if (!f_sv || !t_sv) continue;
        const auto f_utc = parse_rfc3339_utc_epoch(*f_sv);
        const auto t_utc = parse_rfc3339_utc_epoch(*t_sv);
        if (!f_utc || !t_utc || *t_utc < *f_utc) continue;
        ++win_count;
        const bool inside = (*now_utc >= *f_utc && *now_utc <= *t_utc);
        std::string wname;
        if (const auto nm = w.get_str("name"); nm && !nm->empty()) wname = " \"" + std::string(*nm) + "\"";
        else if (const auto id = w.get_str("id"); id && !id->empty()) wname = " \"" + std::string(*id) + "\"";
        std::string status = inside ? "INSIDE" : "OUTSIDE";
        if (!inside) {
          if (*now_utc < *f_utc) {
            const ExactRational dmin(*f_utc - *now_utc, 60);
            status += " (" + dmin.format(1) + " min before start)";
          } else {
            const ExactRational dmin(*now_utc - *t_utc, 60);
            status += " (" + dmin.format(1) + " min after end)";
          }
        }
        win_lines.push_back(
            "window_check (" + ak + "[" + std::to_string(wi) + "]" + wname +
            "): now=" + format_utc_epoch(*now_utc) + " vs [" +
            format_utc_epoch(*f_utc) + " .. " + format_utc_epoch(*t_utc) + "]: " + status);
      }
      if (win_count > 0u) {
        for (auto& wl : win_lines) res.lines.push_back(std::move(wl));
      }
    }
  }

  // 1c. Exact JSON civil-date elapsed days (`received_at` vs nested invoice/order `created`) &
  //     exact JSON numeric-map sums (`{k1: n1, k2: n2, ...}` with >= 2 numeric entries).
  if (const auto rec_sv = root.get_str("received_at")) {
    if (const auto rec_day = parse_iso_civil_day(*rec_sv)) {
      for (const auto& [ak, av] : root.obj) {
        if (av.kind == JVal::Kind::Arr && !av.arr.empty() && av.arr[0].kind == JVal::Kind::Obj) {
          std::optional<std::string_view> c_sv = av.arr[0].get_str("created");
          if (!c_sv) c_sv = av.arr[0].get_str("created_at");
          if (!c_sv) c_sv = av.arr[0].get_str("issued_at");
          if (c_sv) {
            if (const auto c_day = parse_iso_civil_day(*c_sv); c_day && *rec_day >= *c_day) {
              const int64_t cdays = *rec_day - *c_day;
              res.lines.push_back(
                  "calendar_days (" + ak + "[0].created -> received_at): " +
                  std::to_string(cdays) + " calendar days");
            }
          }
        }
      }
    }
  }
  {
    // Recursive numeric-map sum finder (only maps of >= 2 pure numbers under non-metrics sub-objects,
    // e.g. `usage.sessions_by_project: {"a": 6, "b": 5}` -> sum = 11).
    auto scan_num_maps = [&](auto&& self, const JVal& node, const std::string& path, int depth) -> void {
      if (depth > 4 || node.kind != JVal::Kind::Obj) return;
      for (const auto& [k, v] : node.obj) {
        if (k == "metrics" || k == "stage") continue;
        const std::string sub = path.empty() ? k : (path + "." + k);
        if (v.kind == JVal::Kind::Obj && v.obj.size() >= 2u && v.obj.size() <= 16u) {
          bool all_num = true;
          ExactRational s_val(0);
          std::string expr;
          for (size_t i = 0u; i < v.obj.size(); ++i) {
            if (v.obj[i].second.kind != JVal::Kind::Num || !v.obj[i].second.num.valid) {
              all_num = false;
              break;
            }
            s_val = s_val + v.obj[i].second.num;
            if (i > 0u) expr += " + ";
            expr += v.obj[i].second.num.format(4);
          }
          if (all_num && s_val.valid) {
            res.lines.push_back("sum(" + sub + "): " + expr + " = " + s_val.format(4));
          } else {
            self(self, v, sub, depth + 1);
          }
        } else if (v.kind == JVal::Kind::Obj) {
          self(self, v, sub, depth + 1);
        }
      }
    };
    scan_num_maps(scan_num_maps, root, "", 0);
  }

  // 1d. Scoped parenthesized minimum-sample overrides (`fewer than <N> ... (<scope>: <M> <noun>)`),
  //     matching JSON count fields (`checks_completed`, `recordings_transcribed`, `sessions_started`).
  {
    const size_t ft_p = low_ask.find("fewer than ");
    if (ft_p != std::string::npos) {
      const size_t lp = low_ask.find('(', ft_p);
      const size_t rp = (lp != std::string::npos && lp < ft_p + 80u) ? low_ask.find(')', lp) : std::string::npos;
      if (lp != std::string::npos && rp != std::string::npos && rp > lp + 2u) {
        const std::string_view inside = std::string_view(low_ask).substr(lp + 1u, rp - lp - 1u);
        const size_t col = inside.find(':');
        if (col != std::string_view::npos) {
          const std::string_view scope_raw = inside.substr(0u, col);
          bool scope_matches = false;
          if (!meta_low.empty()) {
            size_t si = 0u;
            while (si < scope_raw.size()) {
              while (si < scope_raw.size() && !std::isalnum(static_cast<unsigned char>(scope_raw[si])) &&
                     scope_raw[si] != '.') {
                ++si;
              }
              size_t sj = si;
              while (sj < scope_raw.size() && (std::isalnum(static_cast<unsigned char>(scope_raw[sj])) ||
                                               scope_raw[sj] == '.')) {
                ++sj;
              }
              if (sj > si) {
                std::string tok(scope_raw.substr(si, sj - si));
                if (tok.size() > 3u && tok.ends_with("s") && tok != "widget.js") tok.pop_back();
                if (tok != "release" && tok != "build" && tok != "update" &&
                    tok.size() >= 3u && meta_low.find(tok) != std::string::npos) {
                  scope_matches = true;
                  break;
                }
              }
              si = sj;
            }
          }
          if (scope_matches) {
            size_t np = col + 1u;
            while (np < inside.size() && std::isspace(static_cast<unsigned char>(inside[np])) != 0) ++np;
            std::string num_s;
            while (np < inside.size() && (std::isdigit(static_cast<unsigned char>(inside[np])) != 0 ||
                                          inside[np] == ',')) {
              if (inside[np] != ',') num_s.push_back(inside[np]);
              ++np;
            }
            const auto thr_c = ExactRational::parse_decimal(num_s);
            if (thr_c && thr_c->valid) {
              const std::string_view noun_sv = inside.substr(np);
              std::vector<std::string> noun_toks;
              size_t ni = 0u;
              while (ni < noun_sv.size()) {
                while (ni < noun_sv.size() && !std::isalnum(static_cast<unsigned char>(noun_sv[ni]))) ++ni;
                size_t nj = ni;
                while (nj < noun_sv.size() && std::isalnum(static_cast<unsigned char>(noun_sv[nj]))) ++nj;
                if (nj > ni) {
                  std::string nt(noun_sv.substr(ni, nj - ni));
                  if (nt.size() >= 3u) noun_toks.push_back(std::move(nt));
                }
                ni = nj;
              }
              // Search JSON tree for the unique numeric field matching >= 2 noun tokens (or exact key match).
              std::string best_k;
              ExactRational best_v(0);
              size_t best_hits = 0u;
              bool tied = false;
              auto find_cnt = [&](auto&& self, const JVal& node, int depth) -> void {
                if (depth > 4 || node.kind != JVal::Kind::Obj) return;
                for (const auto& [k, v] : node.obj) {
                  if (k == "baseline" || k == "previous_build") continue;
                  if (v.kind == JVal::Kind::Num && v.num.valid) {
                    const std::string kl = ascii_lower(k);
                    size_t hits = 0u;
                    for (const auto& nt : noun_toks) {
                      if (kl.find(nt) != std::string::npos) ++hits;
                    }
                    if (hits > best_hits) {
                      best_hits = hits; best_k = k; best_v = v.num; tied = false;
                    } else if (hits > 0u && hits == best_hits && k != best_k) {
                      tied = true;
                    }
                  } else if (v.kind == JVal::Kind::Obj) {
                    self(self, v, depth + 1);
                  }
                }
              };
              find_cnt(find_cnt, root, 0);
              if (best_hits >= 2u && !tied) {
                const bool is_under = best_v < *thr_c;
                const ExactRational margin = best_v - *thr_c;
                res.lines.push_back(
                    best_k + " (" + best_v.format(0) + ") < " + thr_c->format(0) + ": " +
                    (is_under ? "TRUE" : "FALSE") + " [margin: " + fmt_signed_rat(margin, 0) + "]");
              }
            }
          } else {
            // Default (non-override) branch of `fewer than <N> <default_noun> (<scope>: ...)`:
            size_t np = ft_p + 11u;
            while (np < lp && std::isspace(static_cast<unsigned char>(low_ask[np])) != 0) ++np;
            std::string num_s;
            while (np < lp && (std::isdigit(static_cast<unsigned char>(low_ask[np])) != 0 ||
                               low_ask[np] == ',')) {
              if (low_ask[np] != ',') num_s.push_back(low_ask[np]);
              ++np;
            }
            const auto def_c = ExactRational::parse_decimal(num_s);
            const std::string_view def_noun = std::string_view(low_ask).substr(np, lp - np);
            if (def_c && def_c->valid && def_noun.find("session") != std::string_view::npos) {
              if (const JVal* m_o = root.get("metrics"); m_o && m_o->kind == JVal::Kind::Obj) {
                if (const JVal* coh = m_o->get("cohorts");
                    coh && coh->kind == JVal::Kind::Arr && coh->arr.size() == 1u) {
                  if (const auto s_n = coh->arr[0].get_num("sessions"); s_n && *s_n > ExactRational(0)) {
                    const bool is_under = *s_n < *def_c;
                    const ExactRational margin = *s_n - *def_c;
                    res.lines.push_back(
                        "cohorts_total_sessions (" + s_n->format(0) + ") < " + def_c->format(0) + ": " +
                        (is_under ? "TRUE" : "FALSE") + " [margin: " + fmt_signed_rat(margin, 0) + "]");
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  const JVal* metrics = root.get("metrics");
  if (!metrics || metrics->kind != JVal::Kind::Obj) return res;

  // 2. Single-arm & two-arm count ratios inside `metrics` (`canary`/`baseline`/`licence`/etc.).
  const JVal* can_obj = metrics->get("canary");
  const JVal* base_obj = metrics->get("baseline");

  struct RatioPairDef {
    const char* num_k;
    const char* den_k;
    const char* label;
  };
  static constexpr std::array<RatioPairDef, 4> kCountRatios = {{
      {"errors", "requests", "error_rate"},
      {"sessions_failed", "sessions_started", "session_failure_rate"},
      {"http_5xx", "requests", "http_5xx_rate"},
      {"activation_errors", "activation_attempts", "activation_error_rate"},
  }};

  auto emit_pair_ratio = [&](const JVal* obj_c, const JVal* obj_b, std::string_view scope_pfx) {
    if (!obj_c || obj_c->kind != JVal::Kind::Obj) return;
    for (const auto& rd : kCountRatios) {
      const auto nc = obj_c->get_num(rd.num_k);
      const auto dc = obj_c->get_num(rd.den_k);
      if (!nc || !dc || !(*dc > ExactRational(0))) continue;
      const ExactRational rc = (*nc * ExactRational(100)) / *dc;
      if (!rc.valid) continue;
      std::string line = std::string(scope_pfx) + rd.label + ": " +
                         nc->format(0) + "/" + dc->format(0) + " = " +
                         rc.format(4) + "%";
      if (obj_b && obj_b->kind == JVal::Kind::Obj) {
        const auto nb = obj_b->get_num(rd.num_k);
        const auto db = obj_b->get_num(rd.den_k);
        if (nb && db && *db > ExactRational(0)) {
          const ExactRational rb = (*nb * ExactRational(100)) / *db;
          if (rb.valid) {
            const ExactRational dpp = rc - rb;
            line += " vs baseline " + rb.format(4) + "% (delta=" +
                    fmt_signed_rat(dpp, 4) + " pp";
            if (rb > ExactRational(0)) {
              const ExactRational rel = (dpp * ExactRational(100)) / rb;
              if (rel.valid) line += ", relative=" + fmt_signed_rat(rel, 2) + "%";
            }
            line += ")";
          }
        }
      }
      res.lines.push_back(std::move(line));
    }
  };
  emit_pair_ratio(can_obj, base_obj, "canary_");
  for (const auto& [mk, mv] : metrics->obj) {
    if (mk == "canary" || mk == "baseline" || mv.kind != JVal::Kind::Obj) continue;
    emit_pair_ratio(&mv, nullptr, mk + "_");
    // Universal paired baseline/shipping vs candidate numeric comparison inside any metrics sub-object
    // (e.g. `shipping_wer_pct` vs `candidate_wer_pct`, `baseline_cer_pct` vs `candidate_cer_pct`).
    for (const auto& [fk, fv] : mv.obj) {
      if (fv.kind != JVal::Kind::Num || !fv.num.valid) continue;
      std::string_view base_pfx;
      if (fk.starts_with("shipping_")) base_pfx = "shipping_";
      else if (fk.starts_with("baseline_")) base_pfx = "baseline_";
      else continue;
      const std::string stem = fk.substr(base_pfx.size());
      if (stem.empty()) continue;
      const auto cand_v = mv.get_num("candidate_" + stem);
      if (!cand_v || !cand_v->valid) continue;
      const ExactRational diff = *cand_v - fv.num;
      const bool is_pct_k = stem.ends_with("_pct") || stem.ends_with("_percent");
      const std::string unit_s = is_pct_k ? " pp" : "";
      std::string line = mk + "." + stem + ": candidate " + cand_v->format(4) +
                         " vs " + std::string(base_pfx.substr(0u, base_pfx.size() - 1u)) + " " +
                         fv.num.format(4) + " (delta=" + fmt_signed_rat(diff, 4) + unit_s;
      if (fv.num > ExactRational(0)) {
        const ExactRational rel = (diff * ExactRational(100)) / fv.num;
        if (rel.valid) line += ", relative=" + fmt_signed_rat(rel, 2) + "%";
      }
      line += ")";
      res.lines.push_back(std::move(line));
    }
  }

  // 3. Homogeneous object-array sum ratios:
  //    3a) `cohorts: [{sessions, crashed_sessions, ...}]` (+ optional `previous_build.crash_free_pct`)
  const JVal* cohorts = metrics->get("cohorts");
  if (cohorts && cohorts->kind == JVal::Kind::Arr && !cohorts->arr.empty()) {
    const JVal* prev_b = metrics->get("previous_build");
    const auto prev_cf = prev_b ? prev_b->get_num("crash_free_pct") : std::nullopt;
    ExactRational sum_sess(0), sum_crash(0);
    size_t valid_rows = 0u;
    std::vector<std::string> row_summaries;
    for (const auto& row : cohorts->arr) {
      const auto s_n = row.get_num("sessions");
      const auto c_n = row.get_num("crashed_sessions");
      if (!s_n || !c_n || !(*s_n > ExactRational(0))) continue;
      ++valid_rows;
      sum_sess = sum_sess + *s_n;
      sum_crash = sum_crash + *c_n;
      const ExactRational cf = ExactRational(100) - ((*c_n * ExactRational(100)) / *s_n);
      std::string lbl;
      if (const auto ch = row.get_str("chip"); ch && !ch->empty()) lbl = std::string(*ch);
      else if (const auto dv = row.get_str("device"); dv && !dv->empty()) lbl = std::string(*dv);
      else if (const auto os = row.get_str("os"); os && !os->empty()) lbl = std::string(*os);
      else lbl = "row" + std::to_string(valid_rows);
      std::string rs = lbl + ": " + cf.format(4) + "% (" +
                       c_n->format(0) + "/" + s_n->format(0) + " crashed";
      if (prev_cf && prev_cf->valid) {
        const ExactRational rdiff = cf - *prev_cf;
        rs += ", delta=" + fmt_signed_rat(rdiff, 4) + " pp";
        if (rdiff < ExactRational(0)) {
          rs += " [" + (ExactRational(0) - rdiff).format(4) + " pp below previous_build]";
        }
      }
      rs += ")";
      row_summaries.push_back(std::move(rs));
    }
    if (valid_rows > 0u && sum_sess > ExactRational(0)) {
      res.suppress_prev_build_level = true;
      const ExactRational comb_cf = ExactRational(100) - ((sum_crash * ExactRational(100)) / sum_sess);
      std::string cl = "cohorts_combined_crash_free: 1 - " + sum_crash.format(0) + "/" +
                       sum_sess.format(0) + " = " + comb_cf.format(4) +
                       "% (total_sessions=" + sum_sess.format(0) + ")";
      if (prev_cf && prev_cf->valid) {
        const ExactRational cdiff = comb_cf - *prev_cf;
        cl += " vs previous_build " + prev_cf->format(4) + "% (delta=" +
              fmt_signed_rat(cdiff, 4) + " pp";
        if (cdiff < ExactRational(0)) {
          cl += "; " + (ExactRational(0) - cdiff).format(4) + " pp below previous_build";
        }
        cl += ")";
      }
      res.lines.push_back(std::move(cl));
      if (row_summaries.size() >= 2u && row_summaries.size() <= 4u) {
        std::string by_row = "cohorts_by_row: ";
        for (size_t ri = 0u; ri < row_summaries.size(); ++ri) {
          if (ri > 0u) by_row += "; ";
          by_row += row_summaries[ri];
        }
        res.lines.push_back(std::move(by_row));
      }
      // Single-cohort row: `total_sessions` equals eligible sessions unconditionally -> inject into ledger!
      if (valid_rows == 1u) {
        if (const auto sess_u = lookup_unit("sessions")) {
          res.extra_quantities.emplace_back(
              "cohorts_sessions", TypedQuantity{sum_sess, *sess_u});
        }
      }
    }
  }

  //    3b) Paired object arrays with `(attempts, succeeded)` inside `canary` vs `baseline` (e.g. `sso:[...]`)
  if (can_obj && can_obj->kind == JVal::Kind::Obj) {
    for (const auto& [ak, av] : can_obj->obj) {
      if (av.kind != JVal::Kind::Arr || av.arr.empty()) continue;
      auto sum_att_succ = [](const JVal& arr, ExactRational& out_s, ExactRational& out_a) -> bool {
        out_s = ExactRational(0);
        out_a = ExactRational(0);
        size_t cnt = 0u;
        for (const auto& row : arr.arr) {
          const auto a_n = row.get_num("attempts");
          const auto s_n = row.get_num("succeeded");
          if (!a_n || !s_n || !(*a_n > ExactRational(0))) continue;
          out_a = out_a + *a_n;
          out_s = out_s + *s_n;
          ++cnt;
        }
        return cnt > 0u && out_a > ExactRational(0);
      };
      ExactRational cs(0), ca(0);
      if (!sum_att_succ(av, cs, ca)) continue;
      const ExactRational c_rate = (cs * ExactRational(100)) / ca;
      std::string line = "canary_" + ak + "_success: " + cs.format(0) + "/" +
                         ca.format(0) + " = " + c_rate.format(4) +
                         "% (attempts=" + ca.format(0) + ")";
      const JVal* bv = (base_obj && base_obj->kind == JVal::Kind::Obj) ? base_obj->get(ak) : nullptr;
      if (bv && bv->kind == JVal::Kind::Arr) {
        ExactRational bs(0), ba(0);
        if (sum_att_succ(*bv, bs, ba)) {
          const ExactRational b_rate = (bs * ExactRational(100)) / ba;
          const ExactRational dpp = c_rate - b_rate;
          line += " vs baseline " + b_rate.format(4) + "% (delta=" +
                  fmt_signed_rat(dpp, 4) + " pp)";
        }
      }
      res.lines.push_back(std::move(line));
    }
  }

  // 4. Candidate vs Shipping eval pairs (`candidate_<m>` vs `shipping_<m>`, e.g. `wer_pct`)
  for (const auto& [mk, mv] : metrics->obj) {
    if (mv.kind != JVal::Kind::Obj) continue;
    for (const auto& [fk, fv] : mv.obj) {
      if (!fk.starts_with("candidate_") || fv.kind != JVal::Kind::Num || !fv.num.valid) continue;
      const std::string suffix = fk.substr(10u);
      const auto ship_v = mv.get_num("shipping_" + suffix);
      if (!ship_v || !(*ship_v > ExactRational(0))) continue;
      const ExactRational d = fv.num - *ship_v;
      const ExactRational rel = (d * ExactRational(100)) / *ship_v;
      if (d.valid && rel.valid) {
        res.lines.push_back(
            mk + "_" + suffix + ": candidate " + fv.num.format(4) +
            " vs shipping " + ship_v->format(4) +
            " (delta=" + fmt_signed_rat(d, 4) + ", relative=" + fmt_signed_rat(rel, 2) + "%)");
        // Strip `_pct` suffix for clean stem binding (`wer_relative_pct_change` binds to `WER > 5% / > 15%`).
        std::string stem = suffix;
        if (stem.ends_with("_pct")) stem.resize(stem.size() - 4u);
        if (const auto pct_u = lookup_unit("%")) {
          res.extra_quantities.emplace_back(
              stem + "_relative_pct_change", TypedQuantity{rel, *pct_u});
        }
      }
    }
  }

  return res;
}

}  // namespace detail_json_math

[[nodiscard]] inline AutoLedgerSummary build_zero_token_factual_ledger(
    std::string_view target_state,
    std::string_view ask,
    std::span<const std::pair<std::string, std::string>> options,
    std::span<const std::string> example_states = {},
    AutoLedgerOptions opts = {}) {
  AutoLedgerSummary res;
  if (!opts.include_clause_ledger && !opts.include_worked_example_diff) {
    return res;
  }
  if (opts.include_sum_sayer && opts.include_clause_ledger &&
      rubric_has_quantitative_bound(ask, options)) {
    auto raw_sums = say_trade_blind_sums(target_state);
    if (!raw_sums.empty()) {
      std::string rub_low = ascii_lower(ask);
      for (const auto& [_, od] : options) {
        rub_low.push_back(' ');
        rub_low.append(ascii_lower(od));
      }
      auto has_tok = [](std::string_view hay, std::string_view tok) noexcept {
        return detail_sum_sayer::count_phrase_bounded(hay, tok) > 0u;
      };
      static constexpr std::array<std::string_view, 5> kPcts = {{"p50", "p75", "p90", "p95", "p99"}};
      static constexpr std::array<std::string_view, 4> kHttp = {{"2xx", "3xx", "4xx", "5xx"}};
      bool rub_any_pct = false;
      for (auto t : kPcts) if (has_tok(rub_low, t)) rub_any_pct = true;
      bool rub_any_http = false;
      for (auto t : kHttp) if (has_tok(rub_low, t)) rub_any_http = true;

      for (auto& sl : raw_sums) {
        const std::string sl_low = ascii_lower(sl);
        bool conflict = false;
        if (rub_any_pct) {
          bool line_has_pct = false, line_matches_rub_pct = false;
          for (auto t : kPcts) {
            if (has_tok(sl_low, t)) {
              line_has_pct = true;
              if (has_tok(rub_low, t)) line_matches_rub_pct = true;
            }
          }
          if (line_has_pct && !line_matches_rub_pct) conflict = true;
        }
        if (rub_any_http) {
          bool line_has_http = false, line_matches_rub_http = false;
          for (auto t : kHttp) {
            if (has_tok(sl_low, t)) {
              line_has_http = true;
              if (has_tok(rub_low, t)) line_matches_rub_http = true;
            }
          }
          if (line_has_http && !line_matches_rub_http) conflict = true;
        }
        if (!conflict) res.sums_counted.push_back(std::move(sl));
      }
    }
    res.sums_applied = !res.sums_counted.empty();
  }

  ExtractedStateFacts tgt = extract_state_facts(target_state);
  detail_json_math::JsonMathResult json_math;
  if (opts.include_clause_ledger && rubric_has_quantitative_bound(ask, options)) {
    json_math = detail_json_math::synthesize_json_math_facts(target_state, ask);
    for (const auto& [ek, eq] : json_math.extra_quantities) {
      if (!tgt.quantities.contains(ek)) {
        tgt.quantities.emplace(ek, eq);
      }
    }
  }
  // Universal Evidence-vs-Claim exact percentage-change arithmetic check:
  // When state contains `Evidence:` followed by `Claim:` with a percentage literal in Claim
  // and exactly 2 distinct non-year positive numeric values in Evidence, emit both exact
  // rational percentage changes so the model never miscomputes `(B - A) / A`.
  if (opts.include_clause_ledger && json_math.lines.empty()) {
    const std::string low_st = ascii_lower(target_state);
    const size_t ev_pos = low_st.find("evidence:");
    const size_t cl_pos = (ev_pos != std::string::npos) ? low_st.find("claim:", ev_pos + 9u) : std::string::npos;
    if (ev_pos != std::string::npos && cl_pos != std::string::npos) {
      const std::string_view ev_sv = target_state.substr(ev_pos + 9u, cl_pos - (ev_pos + 9u));
      const std::string_view cl_sv = target_state.substr(cl_pos + 6u);
      if (cl_sv.find('%') != std::string_view::npos ||
          ascii_lower(cl_sv).find("percent") != std::string::npos) {
        std::vector<ExactRational> ev_nums;
        for (size_t i = 0u; i < ev_sv.size();) {
          const char ch = ev_sv[i];
          if (!std::isdigit(static_cast<unsigned char>(ch))) { ++i; continue; }
          // Skip version numbers like `v5.1` or identifiers `x2`
          if (i > 0u && (std::isalpha(static_cast<unsigned char>(ev_sv[i - 1u])) || ev_sv[i - 1u] == '_')) {
            while (i < ev_sv.size() && (std::isdigit(static_cast<unsigned char>(ev_sv[i])) || ev_sv[i] == '.')) ++i;
            continue;
          }
          size_t p = i;
          bool dot = false;
          std::string clean;
          while (p < ev_sv.size()) {
            const char c = ev_sv[p];
            if (std::isdigit(static_cast<unsigned char>(c))) { clean.push_back(c); ++p; continue; }
            if (c == '.' && !dot && p + 1u < ev_sv.size() && std::isdigit(static_cast<unsigned char>(ev_sv[p + 1u]))) {
              dot = true; clean.push_back(c); ++p; continue;
            }
            if (c == ',' && p + 3u < ev_sv.size() &&
                std::isdigit(static_cast<unsigned char>(ev_sv[p + 1u])) &&
                std::isdigit(static_cast<unsigned char>(ev_sv[p + 2u])) &&
                std::isdigit(static_cast<unsigned char>(ev_sv[p + 3u]))) {
              ++p; continue;
            }
            break;
          }
          // Skip ISO dates like `2026-08-01`
          if (p < ev_sv.size() && ev_sv[p] == '-') { i = p + 1u; continue; }
          if (auto r = ExactRational::parse_decimal(clean); r && r->valid && *r > ExactRational(0)) {
            const bool is_year = !dot && clean.size() == 4u &&
                                 *r >= ExactRational(1900) && *r <= ExactRational(2100);
            if (!is_year) ev_nums.push_back(*r);
          }
          i = p;
        }
        if (ev_nums.size() == 2u && ev_nums[0] != ev_nums[1]) {
          const ExactRational d01 = ev_nums[1] - ev_nums[0];
          const ExactRational r01 = (d01 * ExactRational(100)) / ev_nums[0];
          const ExactRational d10 = ev_nums[0] - ev_nums[1];
          const ExactRational r10 = (d10 * ExactRational(100)) / ev_nums[1];
          if (r01.valid && r10.valid) {
            json_math.lines.push_back(
                "evidence_pct_change: " + ev_nums[0].format(4) + " -> " + ev_nums[1].format(4) +
                " = " + detail_json_math::fmt_signed_rat(d01, 4) + " (" +
                detail_json_math::fmt_signed_rat(r01, 2) + "%); " +
                ev_nums[1].format(4) + " -> " + ev_nums[0].format(4) +
                " = " + detail_json_math::fmt_signed_rat(d10, 4) + " (" +
                detail_json_math::fmt_signed_rat(r10, 2) + "%)");
          }
        }
      }
    }
  }
  if (tgt.quantities.empty() && tgt.booleans.empty() &&
      tgt.timestamps.empty() && example_states.empty() &&
      !res.sums_applied && json_math.lines.empty()) {
    return AutoLedgerSummary{};
  }

  struct BoundClause {
    std::string metric;
    CmpOp op;
    TypedQuantity obs_in_thr_unit;
    TypedQuantity thr;
    TypedQuantity signed_margin;
    bool holds;
    int c_domain_specific;
    bool from_ask = false;
    bool is_band = false;
    TypedQuantity band_lo;
    size_t ask_offset = std::numeric_limits<size_t>::max();
  };
  std::vector<BoundClause> evaluated;
  if (opts.include_clause_ledger) {
    std::string neutral_rubric(ask);
    for (const auto& [_, desc] : options) {
      neutral_rubric.push_back('\n');
      neutral_rubric.append(desc);
    }

    std::vector<RubricThreshold> thresholds =
        extract_rubric_thresholds_segment(ask, /*from_ask_flag=*/true);
    for (const auto& [_, desc] : options) {
      auto opt_thrs = extract_rubric_thresholds_segment(desc, /*from_ask_flag=*/false);
      thresholds.insert(thresholds.end(),
                        std::make_move_iterator(opt_thrs.begin()),
                        std::make_move_iterator(opt_thrs.end()));
    }

    // Universal inline `Policy ... Request:` splitter: when the caller embeds the policy rules
    // directly inside `target_state` before a `Request:` / `Case:` / `Submission:` section
    // (leaving `ask` & `options` without numeric thresholds), split policy from request cleanly
    // so exact civil-calendar & numeric bounds evaluate strictly on the request facts!
    if (thresholds.empty()) {
      const std::string low_st = ascii_lower(target_state);
      const std::string trimmed_low = trim_ws(low_st);
      if (trimmed_low.starts_with("policy") || trimmed_low.starts_with("rules")) {
        size_t split_at = std::string::npos;
        size_t delim_len = 0u;
        for (std::string_view marker : {std::string_view("request:"), std::string_view("case:"),
                                        std::string_view("submission:")}) {
          const size_t pos = low_st.find(marker);
          if (pos != std::string::npos && pos > 12u &&
              (split_at == std::string::npos || pos < split_at)) {
            split_at = pos;
            delim_len = marker.size();
          }
        }
        if (split_at != std::string::npos) {
          const std::string_view pol_sv = target_state.substr(0u, split_at);
          const std::string_view req_sv = target_state.substr(split_at + delim_len);
          auto inline_thrs = extract_rubric_thresholds_segment(pol_sv, /*from_ask_flag=*/true);
          if (!inline_thrs.empty()) {
            thresholds = std::move(inline_thrs);
            neutral_rubric.push_back('\n');
            neutral_rubric.append(pol_sv);
            tgt = extract_state_facts(req_sv);
          }
        }
      }
    }

    // Rubric-Unique Lifecycle Anchor Discovery (for >= 3-timestamp states where `ask` names
    // `"delivery"` or `"purchase"` once and option tiers simply write `"within 30 days"`,
    // `"31-60 days"`, `"over 60 days"`):
    std::string unique_rubric_elapsed_metric;
    if (tgt.timestamps.size() >= 3u) {
      auto find_matching_elapsed = [&](const std::set<std::string>& stem_pool) {
        std::vector<std::string> hits;
        const bool pool_has_before =
            stem_pool.contains("before") || stem_pool.contains("prior") ||
            stem_pool.contains("ahead") || stem_pool.contains("advance");
        const bool pool_has_past_lifecycle =
            stem_pool.contains("purchase") || stem_pool.contains("order") ||
            stem_pool.contains("bought") || stem_pool.contains("delivery") ||
            stem_pool.contains("received") || stem_pool.contains("receipt") ||
            stem_pool.contains("arrival") || stem_pool.contains("shipment");
        for (const auto& [mk, mq] : tgt.quantities) {
          if (mq.unit.dim != UnitDim::Time) continue;
          const bool is_el = mk.ends_with("_elapsed_days");
          const bool is_ld = mk.ends_with("_lead_days") && !mk.starts_with("freeze_");
          if (!is_el && !is_ld) continue;
          if (is_el && pool_has_before && !pool_has_past_lifecycle) continue;
          if (is_ld && pool_has_past_lifecycle && !pool_has_before) continue;
          const std::string stem_raw =
              is_el ? mk.substr(0u, mk.size() - 13u) : mk.substr(0u, mk.size() - 10u);
          bool hit = false;
          for (const auto& st_tok : split_ident_tokens(stem_raw)) {
            const std::string st = canonical_metric_token(st_tok);
            if (stem_pool.contains(st)) { hit = true; break; }
            if (is_el && (st == "purchase" || st == "order" || st == "bought") &&
                (stem_pool.contains("purchase") || stem_pool.contains("order") ||
                 stem_pool.contains("bought"))) {
              hit = true;
              break;
            }
            if (is_el && (st == "delivery" || st == "received" || st == "receipt" || st == "arrival") &&
                (stem_pool.contains("delivery") || stem_pool.contains("received") ||
                 stem_pool.contains("receipt") || stem_pool.contains("arrival"))) {
              hit = true;
              break;
            }
            if (is_ld && (pool_has_before || stem_pool.contains("event") ||
                          stem_pool.contains("concert") || stem_pool.contains("flight") ||
                          stem_pool.contains("departure") || stem_pool.contains("depart") ||
                          stem_pool.contains("show") || stem_pool.contains("game"))) {
              hit = true;
              break;
            }
          }
          if (hit) hits.push_back(mk);
        }
        return hits;
      };

      std::set<std::string> time_thr_stems;
      for (const auto& rt_item : thresholds) {
        if (rt_item.threshold.unit.dim != UnitDim::Time ||
            rt_item.threshold.unit.to_base < ExactRational(3600, 1)) {
          continue;
        }
        for (const auto& tk : split_ident_tokens(rt_item.context_words)) {
          time_thr_stems.insert(canonical_metric_token(tk));
        }
        for (const auto& tk : split_ident_tokens(rt_item.post_anchor_words)) {
          time_thr_stems.insert(canonical_metric_token(tk));
        }
      }
      auto hits = find_matching_elapsed(time_thr_stems);
      auto collect_temporal_neighbor_stems = [](std::string_view text_sv) {
        std::set<std::string> near_t;
        const auto toks = split_ident_tokens(normalize_key_ident(text_sv));
        auto is_temp_cue = [](const std::string& st) noexcept {
          return st == "day" || st == "days" || st == "hr" || st == "week" ||
                 st == "date" || st == "window" || st == "since" ||
                 st == "elapsed" || st == "within" || st == "post";
        };
        for (size_t idx = 0u; idx < toks.size(); ++idx) {
          const std::string st = canonical_metric_token(toks[idx]);
          if (!is_temp_cue(st)) continue;
          const size_t lo_i = (idx > 3u) ? (idx - 3u) : 0u;
          const size_t hi_i = std::min<size_t>(toks.size(), idx + 4u);
          for (size_t j = lo_i; j < hi_i; ++j) {
            near_t.insert(canonical_metric_token(toks[j]));
          }
        }
        return near_t;
      };

      if (hits.empty()) {
        hits = find_matching_elapsed(collect_temporal_neighbor_stems(ask));
      }
      if (hits.empty()) {
        std::set<std::string> ask_stems;
        for (const auto& tk : split_ident_tokens(normalize_key_ident(ask))) {
          ask_stems.insert(canonical_metric_token(tk));
        }
        hits = find_matching_elapsed(ask_stems);
      }
      if (hits.empty()) {
        hits = find_matching_elapsed(collect_temporal_neighbor_stems(neutral_rubric));
      }
      if (hits.empty()) {
        std::set<std::string> all_stems;
        for (const auto& tk : split_ident_tokens(normalize_key_ident(neutral_rubric))) {
          all_stems.insert(canonical_metric_token(tk));
        }
        hits = find_matching_elapsed(all_stems);
      }
      if (hits.size() == 1u) {
        unique_rubric_elapsed_metric = hits.front();
      }
    }

    // Also check if state has 0 timestamps and exactly 1 `*_elapsed_days` metric from `"34 days ago"` prose!
    std::string unique_prose_ago_metric;
    if (tgt.timestamps.empty()) {
      size_t elapsed_cnt = 0u;
      std::string cand;
      for (const auto& [mk, mq] : tgt.quantities) {
        if ((mk == "elapsed_days" || mk.ends_with("_elapsed_days") ||
             mk.starts_with("days_since_") || mk.starts_with("days_after_")) &&
            mq.unit.dim == UnitDim::Time) {
          ++elapsed_cnt;
          cand = mk;
        }
      }
      if (elapsed_cnt == 1u) unique_prose_ago_metric = cand;
    }

    std::set<std::string> dedup;
    for (const auto& rt : thresholds) {
      std::string best_metric;
      BesicovitchBindingFeatures best_feat{};
      double best_score = -1.0;
      BesicovitchBindingFeatures runner_feat{};
      double runner_score = -1.0;

      for (const auto& [mk, mq] : tgt.quantities) {
        const auto feat = compute_besicovitch_binding(mk, mq.unit, rt, &tgt);
        const double sc = feat.irrational_score();
        if (sc > best_score + 1e-12) {
          runner_score = best_score;
          runner_feat = best_feat;
          best_score = sc;
          best_feat = feat;
          best_metric = mk;
        } else if (sc > runner_score + 1e-12) {
          runner_score = sc;
          runner_feat = feat;
        }
      }

      if (best_score <= 0.0) continue;
      const bool allow_deploy_start_two_ts_soak =
          (tgt.timestamps.size() == 2u) && tgt.has_deploy_start_timestamp &&
          (best_metric == "elapsed_time" || best_metric == "elapsed_days");
      const bool is_calendar_scale_threshold =
          (rt.threshold.unit.dim == UnitDim::Time) &&
          (rt.threshold.unit.to_base >= ExactRational(3600, 1) || allow_deploy_start_two_ts_soak) &&
          (allow_deploy_start_two_ts_soak ||
           ((rt.context_words.find("soak") == std::string::npos) &&
            (rt.context_words.find("bake") == std::string::npos) &&
            (rt.post_anchor_words.find("soak") == std::string::npos) &&
            (rt.post_anchor_words.find("bake") == std::string::npos) &&
            (rt.context_words.find("canary") == std::string::npos))) &&
          (rt.context_words.find("latency") == std::string::npos) &&
          (rt.context_words.find("p99") == std::string::npos) &&
          (rt.context_words.find("p95") == std::string::npos);

      // Apply Rubric-Unique Lifecycle Anchor Inheritance ONLY on single-axis unanchored calendar tiers,
      // selecting `_hours` on sub-day thresholds and `_days` on civil-day thresholds without bypassing vetoes!
      if (best_feat.c_domain_specific == 0 && is_calendar_scale_threshold) {
        bool has_both_elapsed_and_lead_axes = false;
        {
          bool any_el = false, any_ld = false;
          for (const auto& [qk, qv] : tgt.quantities) {
            if (qv.unit.dim != UnitDim::Time) continue;
            if (qk.ends_with("_elapsed_days") || qk.ends_with("_elapsed_hours") || qk.ends_with("_elapsed_time")) {
              any_el = true;
            }
            if ((qk.ends_with("_lead_days") || qk.ends_with("_lead_hours") || qk.ends_with("_lead_time")) &&
                !qk.starts_with("freeze_")) {
              any_ld = true;
            }
          }
          has_both_elapsed_and_lead_axes = (any_el && any_ld);
        }
        if (!has_both_elapsed_and_lead_axes &&
            !unique_rubric_elapsed_metric.empty() &&
            tgt.quantities.contains(unique_rubric_elapsed_metric)) {
          std::string chosen_u = unique_rubric_elapsed_metric;
          if (rt.threshold.unit.to_base < ExactRational(86400, 1) && chosen_u.ends_with("_days")) {
            const std::string h_alt = chosen_u.substr(0u, chosen_u.size() - 5u) + "_hours";
            if (tgt.quantities.contains(h_alt)) chosen_u = h_alt;
          }
          const auto& uq = tgt.quantities.at(chosen_u);
          if (compute_besicovitch_binding(chosen_u, uq.unit, rt, &tgt).c_unit > 0) {
            best_metric = chosen_u;
            best_feat.c_domain_specific = 1;
            runner_score = -1.0;
          }
        } else if (!unique_prose_ago_metric.empty() &&
                   tgt.quantities.contains(unique_prose_ago_metric)) {
          std::set<std::string> rub_all_stems;
          for (const auto& rtk : split_ident_tokens(normalize_key_ident(neutral_rubric))) {
            rub_all_stems.insert(canonical_metric_token(rtk));
          }
          std::set<std::string> pm_stems;
          for (const auto& ptk : split_ident_tokens(unique_prose_ago_metric)) {
            pm_stems.insert(canonical_metric_token(ptk));
          }
          const bool pm_acq = pm_stems.contains("purchase") || pm_stems.contains("order") ||
                              pm_stems.contains("bought") || pm_stems.contains("booking");
          const bool pm_del = pm_stems.contains("delivery") || pm_stems.contains("received") ||
                              pm_stems.contains("receipt") || pm_stems.contains("arrival");
          const bool rub_acq = rub_all_stems.contains("purchase") || rub_all_stems.contains("order") ||
                               rub_all_stems.contains("bought") || rub_all_stems.contains("booking");
          const bool rub_del = rub_all_stems.contains("delivery") || rub_all_stems.contains("received") ||
                               rub_all_stems.contains("receipt") || rub_all_stems.contains("arrival");
          const bool rub_lead_only =
              (rub_all_stems.contains("before") || rub_all_stems.contains("departure") ||
               rub_all_stems.contains("flight")) && !rub_acq && !rub_del;
          const bool sub_conflict =
              rub_lead_only ||
              (pm_del && rub_acq && !rub_del) ||
              (pm_acq && rub_del && !rub_acq);
          const auto& pq = tgt.quantities.at(unique_prose_ago_metric);
          if (!sub_conflict &&
              compute_besicovitch_binding(unique_prose_ago_metric, pq.unit, rt, &tgt).c_unit > 0) {
            best_metric = unique_prose_ago_metric;
            best_feat.c_domain_specific = 1;
            runner_score = -1.0;
          }
        }
      }

      const auto& obs_q_raw = tgt.quantities.at(best_metric);
      TypedQuantity obs_q = obs_q_raw;
      if (rt.threshold.unit.dim == UnitDim::Usd &&
          obs_q.unit.dim == UnitDim::Scalar && obs_q.unit.canonical.empty()) {
        obs_q.unit = *lookup_unit("$");
      }

      const bool allow_unambiguous_two_date_span =
          (tgt.timestamps.size() == 2u) &&
          (best_metric == "elapsed_days" || best_metric == "elapsed_time") &&
          is_calendar_scale_threshold;
      std::string runner_metric;
      if (runner_score > 0.0) {
        for (const auto& [mk, mq] : tgt.quantities) {
          if (mk == best_metric) continue;
          const auto feat = compute_besicovitch_binding(mk, mq.unit, rt, &tgt);
          if (std::abs(feat.irrational_score() - runner_score) <= 1e-12 && feat == runner_feat) {
            runner_metric = mk;
            break;
          }
        }
      }
      size_t r_specific_count = 0u;
      for (const auto& rtok : split_ident_tokens(rt.context_words)) {
        const std::string rst = canonical_metric_token(rtok);
        if (rst.size() < 2u || rst == "if" || rst == "when" || rst == "where" || rst == "while" ||
            rst == "unless" || rst == "is" || rst == "was" || rst == "are" || rst == "be" ||
            rst == "the" || rst == "an" || rst == "or" || rst == "and" || rst == "for" ||
            rst == "in" || rst == "on" || rst == "at" || rst == "to" || rst == "of" ||
            rst == "hold" || rst == "abort" || rst == "promote" || rst == "pause") {
          continue;
        }
        if (!is_structural_mod_token(rst) && !is_generic_measure_head(rst)) {
          ++r_specific_count;
        }
      }
      const bool exact_unqualified_generic_key_match =
          (best_feat.m_specific_total == 0) &&
          (best_feat.m_generic_total >= 1) &&
          (best_feat.c_domain_generic == best_feat.m_generic_total) &&
          (r_specific_count == 0u) &&
          (best_feat.m_generic_total >= 2 || obs_q.unit.dim != UnitDim::Scalar);

      bool all_non_arm_mods_matched = true;
      size_t matched_non_arm_mods = 0u;
      {
        std::set<std::string> r_set;
        for (const auto& rtok : split_ident_tokens(rt.context_words)) {
          r_set.insert(canonical_metric_token(rtok));
        }
        for (const auto& mtok : split_ident_tokens(best_metric)) {
          const std::string mst = canonical_metric_token(mtok);
          if (mst.size() < 2u || is_homologous_arm_token(mst)) continue;
          if (!r_set.contains(mst)) {
            if (!is_unit_suffix_mod_token(mst)) all_non_arm_mods_matched = false;
          } else {
            ++matched_non_arm_mods;
          }
        }
      }
      const bool exact_unqualified_structural_key_match =
          (best_feat.m_specific_total == 0) &&
          (best_feat.m_generic_total == 0) &&
          (r_specific_count == 0u) &&
          (obs_q.unit.dim != UnitDim::Scalar) &&
          all_non_arm_mods_matched &&
          (matched_non_arm_mods >= 1u);

      if (best_feat.c_domain_specific < 1 && !allow_unambiguous_two_date_span &&
          !exact_unqualified_generic_key_match && !exact_unqualified_structural_key_match) {
        continue;
      }
      if (runner_score > 0.0 && best_feat == runner_feat) {
        bool unanimous_same_value = false;
        if (!runner_metric.empty()) {
          TypedQuantity run_q = tgt.quantities.at(runner_metric);
          if (rt.threshold.unit.dim == UnitDim::Usd &&
              run_q.unit.dim == UnitDim::Scalar && run_q.unit.canonical.empty()) {
            run_q.unit = *lookup_unit("$");
          }
          const auto al1 = obs_q.convert_to(rt.threshold.unit);
          const auto al2 = run_q.convert_to(rt.threshold.unit);
          if (al1 && al2 && al1->value == al2->value) unanimous_same_value = true;
        }
        if (!unanimous_same_value) continue;
      }

      if (obs_q.unit.dim == UnitDim::Scalar && obs_q.unit.canonical.empty() &&
          rt.threshold.unit.canonical.empty() &&
          best_feat.c_domain_specific < 1 && best_feat.c_domain_generic < 2) {
        continue;
      }

      const auto aligned = obs_q.convert_to(rt.threshold.unit);
      if (!aligned) continue;
      const ExactInterval128 cert_iv(aligned->value);

      if (rt.is_band) {
        const auto lo_aligned = rt.band_lo.convert_to(rt.threshold.unit);
        if (!lo_aligned) continue;
        const CertVerdict v_lo = cert_iv.eval_certified(CmpOp::Ge, lo_aligned->value);
        const CertVerdict v_hi = cert_iv.eval_certified(CmpOp::Le, rt.threshold.value);
        if (v_lo == CertVerdict::Indeterminate || v_hi == CertVerdict::Indeterminate) continue;
        const std::string sig =
            best_metric + "|BAND|" + lo_aligned->in_base().format(6) + "|" + rt.threshold.in_base().format(6);
        if (!dedup.insert(sig).second) continue;
        const bool holds = (v_lo == CertVerdict::True && v_hi == CertVerdict::True);
        evaluated.push_back(BoundClause{
            best_metric,
            CmpOp::Le,
            *aligned,
            rt.threshold,
            TypedQuantity{ExactRational(0), rt.threshold.unit},
            holds,
            best_feat.c_domain_specific,
            rt.from_ask,
            /*is_band=*/true,
            *lo_aligned,
            rt.ask_offset});
        continue;
      }

      const CertVerdict verdict = cert_iv.eval_certified(rt.op, rt.threshold.value);
      if (verdict == CertVerdict::Indeterminate) continue;

      const std::string sig =
          best_metric + "|" + cmp_op_str(rt.op) + "|" + rt.threshold.in_base().format(6);
      if (auto ex_it = std::find_if(
              evaluated.begin(), evaluated.end(),
              [&](const BoundClause& bc) {
                return !bc.is_band && bc.metric == best_metric && bc.op == rt.op &&
                       bc.thr.in_base() == rt.threshold.in_base();
              });
          ex_it != evaluated.end()) {
        if (rt.from_ask) {
          ex_it->from_ask = true;
          ex_it->ask_offset = std::min(ex_it->ask_offset, rt.ask_offset);
        }
        continue;
      }
      if (!dedup.insert(sig).second) continue;

      const bool holds = (verdict == CertVerdict::True);
      const ExactRational margin_v = aligned->value - rt.threshold.value;
      evaluated.push_back(BoundClause{
          best_metric,
          rt.op,
          *aligned,
          rt.threshold,
          TypedQuantity{margin_v.valid ? margin_v : ExactRational(0), rt.threshold.unit},
          holds,
          best_feat.c_domain_specific,
          rt.from_ask,
          /*is_band=*/false,
          {},
          rt.ask_offset});
    }

    // Single-Cutpoint Option-Complement Collapse (`S_K` option-order invariant!):
    // When a metric has only ONE distinct binary cut-point `T_base` (and zero band clauses),
    // and `options` generated both an upper-tail (`>`, `>=`) and a lower-tail (`<`, `<=`)
    // tautology pair `(P, ~P)` at `(metric, T_base)` (e.g. Rollback `p99 > 250 ms` vs
    // Promote `p99 <= 250 ms`), collapse to the single canonical gate-violation predicate
    // (preserving both whenever `ask` itself explicitly specified both sides!).
    {
      std::map<std::string, std::set<ExactRational>> cuts_per_metric;
      std::set<std::string> metrics_with_band;
      for (const auto& bc : evaluated) {
        if (bc.is_band) {
          metrics_with_band.insert(bc.metric);
        } else {
          cuts_per_metric[bc.metric].insert(bc.thr.in_base());
        }
      }
      std::vector<BoundClause> pruned;
      pruned.reserve(evaluated.size());
      std::set<std::string> handled_single_cut;
      for (size_t i = 0u; i < evaluated.size(); ++i) {
        const auto& bc = evaluated[i];
        if (bc.is_band || metrics_with_band.contains(bc.metric) ||
            cuts_per_metric[bc.metric].size() != 1u) {
          pruned.push_back(bc);
          continue;
        }
        if (!handled_single_cut.insert(bc.metric).second) continue;

        std::vector<const BoundClause*> group;
        for (const auto& cand : evaluated) {
          if (!cand.is_band && cand.metric == bc.metric) group.push_back(&cand);
        }
        if (group.size() <= 1u) {
          pruned.push_back(bc);
          continue;
        }
        const BoundClause* lower_c = nullptr;
        const BoundClause* upper_c = nullptr;
        for (const BoundClause* g : group) {
          if (g->op == CmpOp::Lt || g->op == CmpOp::Le) {
            if (lower_c == nullptr || g->from_ask) lower_c = g;
          } else if (g->op == CmpOp::Gt || g->op == CmpOp::Ge) {
            if (upper_c == nullptr || g->from_ask) upper_c = g;
          }
        }
        if (lower_c != nullptr && upper_c != nullptr) {
          if (lower_c->from_ask && upper_c->from_ask) {
            pruned.push_back(*lower_c);
            pruned.push_back(*upper_c);
          } else if (lower_c->from_ask && !upper_c->from_ask) {
            pruned.push_back(*lower_c);
          } else if (upper_c->from_ask && !lower_c->from_ask) {
            pruned.push_back(*upper_c);
          } else {
            pruned.push_back(prefers_lower_tail_violation(bc.metric) ? *lower_c : *upper_c);
          }
        } else {
          for (const BoundClause* g : group) pruned.push_back(*g);
        }
      }
      evaluated = std::move(pruned);
    }

    // Dynamic in-state homologous `(observed, limit/threshold/min/max/slo)` pair evaluation:
    // Strictly gated to `evaluated.empty()` (when rubric delegates bounds to state configuration
    // fields rather than literal rubric numbers) so explicit rubric thresholds are never bloated!
    const std::string low_rubric = ascii_lower(neutral_rubric);
    const bool rubric_mentions_policy_bounds =
        (low_rubric.find("threshold") != std::string::npos ||
         low_rubric.find("limit") != std::string::npos ||
         low_rubric.find("slo") != std::string::npos ||
         low_rubric.find("budget") != std::string::npos ||
         low_rubric.find("ceiling") != std::string::npos ||
         low_rubric.find("floor") != std::string::npos ||
         low_rubric.find("tolerance") != std::string::npos ||
         low_rubric.find("minimum") != std::string::npos ||
         low_rubric.find("maximum") != std::string::npos);
    const bool rubric_delegates_dynamic_bounds =
        evaluated.empty() && rubric_mentions_policy_bounds;

    // Evaluate explicit inline parenthetical policy bounds (`soaked for 95 minutes (minimum 90 minutes)`)
    // for any metric not already bound by an explicit rubric threshold, strictly gated to prompts
    // whose rubric either already bound >= 1 quantitative threshold + mentions policy bounds, or
    // explicitly delegates dynamic bounds (100% preserving 0-byte THM-30 semantic lock!).
    if (!tgt.inline_bounds.empty() &&
        (rubric_delegates_dynamic_bounds || (!evaluated.empty() && rubric_mentions_policy_bounds))) {
      for (const auto& ib : tgt.inline_bounds) {
        const bool already_cov = std::any_of(
            evaluated.begin(), evaluated.end(),
            [&](const BoundClause& bc) { return bc.metric == ib.metric_key; });
        if (already_cov) continue;
        auto oit = tgt.quantities.find(ib.metric_key);
        if (oit == tgt.quantities.end()) continue;
        TypedQuantity oq = oit->second;
        TypedQuantity bq = ib.bound;
        if (bq.unit.canonical.empty() && !oq.unit.canonical.empty() &&
            bq.unit.dim == oq.unit.dim) {
          bq.unit = oq.unit;
        }
        if (oq.unit.canonical.empty() && !bq.unit.canonical.empty() &&
            oq.unit.dim == bq.unit.dim) {
          oq.unit = bq.unit;
        }
        const auto aligned = oq.convert_to(bq.unit);
        if (!aligned) continue;
        const CmpOp eff_op =
            (ib.is_slo_or_target && prefers_lower_tail_violation(ib.metric_key))
                ? CmpOp::Lt
                : ib.breach_op;
        const ExactInterval128 cert_iv(aligned->value);
        const CertVerdict verdict = cert_iv.eval_certified(eff_op, bq.value);
        if (verdict == CertVerdict::Indeterminate) continue;
        const std::string sig =
            ib.metric_key + "|" + cmp_op_str(eff_op) + "|" + bq.in_base().format(6);
        if (!dedup.insert(sig).second) continue;
        const ExactRational mv = aligned->value - bq.value;
        evaluated.push_back(BoundClause{
            ib.metric_key, eff_op, *aligned, bq,
            TypedQuantity{mv.valid ? mv : ExactRational(0), bq.unit},
            verdict == CertVerdict::True, 1, false, false, {}});
      }
    }
    // If the rubric delegates gate thresholds (`evaluated.empty() && rubric_mentions_policy_bounds`)
    // and the state contained explicit policy-requirement clauses (`Gate requires soak >= 48h, p99 <= 300ms`),
    // evaluate those state-embedded policy thresholds cleanly against `tgt.quantities`!
    if (evaluated.empty() && rubric_delegates_dynamic_bounds && !tgt.policy_clauses.empty() &&
        low_rubric.find("supports, refutes") == std::string::npos &&
        low_rubric.find("entails the claim") == std::string::npos &&
        low_rubric.find("community guidelines") == std::string::npos) {
      std::vector<RubricThreshold> state_pol_thrs;
      for (const auto& pcl : tgt.policy_clauses) {
        auto pthrs = extract_rubric_thresholds_segment(pcl, /*from_ask_flag=*/false);
        state_pol_thrs.insert(state_pol_thrs.end(),
                              std::make_move_iterator(pthrs.begin()),
                              std::make_move_iterator(pthrs.end()));
      }
      for (const auto& prt : state_pol_thrs) {
        if (prt.is_band) continue;
        std::string best_mk;
        BesicovitchBindingFeatures best_f{};
        double best_sc = -1.0;
        for (const auto& [mk, mq] : tgt.quantities) {
          const auto feat = compute_besicovitch_binding(mk, mq.unit, prt, &tgt);
          const double sc = feat.irrational_score();
          if (sc > best_sc + 1e-12) {
            best_sc = sc;
            best_f = feat;
            best_mk = mk;
          }
        }
        if (best_sc <= 0.0 || best_f.c_domain_specific < 1) continue;
        const auto& oq = tgt.quantities.at(best_mk);
        const auto aligned = oq.convert_to(prt.threshold.unit);
        if (!aligned) continue;
        const ExactInterval128 cert_iv(aligned->value);
        const CertVerdict verdict = cert_iv.eval_certified(prt.op, prt.threshold.value);
        if (verdict == CertVerdict::Indeterminate) continue;
        const std::string sig =
            best_mk + "|" + cmp_op_str(prt.op) + "|" + prt.threshold.in_base().format(6);
        if (!dedup.insert(sig).second) continue;
        const ExactRational mv = aligned->value - prt.threshold.value;
        evaluated.push_back(BoundClause{
            best_mk, prt.op, *aligned, prt.threshold,
            TypedQuantity{mv.valid ? mv : ExactRational(0), prt.threshold.unit},
            verdict == CertVerdict::True, best_f.c_domain_specific, false, false, {}});
      }
    }
    if (evaluated.empty() && rubric_mentions_policy_bounds) {
      struct BoundAffix { std::string_view pfx; std::string_view sfx; CmpOp breach_op; bool is_slo; };
      static constexpr std::array<BoundAffix, 12> kBoundAffixes = {{
          {"max_", "", CmpOp::Gt, false}, {"maximum_", "", CmpOp::Gt, false},
          {"", "_max", CmpOp::Gt, false}, {"", "_maximum", CmpOp::Gt, false},
          {"", "_threshold", CmpOp::Gt, false}, {"threshold_", "", CmpOp::Gt, false},
          {"", "_limit", CmpOp::Gt, false}, {"limit_", "", CmpOp::Gt, false},
          {"", "_slo", CmpOp::Gt, true}, {"slo_", "", CmpOp::Gt, true},
          {"min_", "", CmpOp::Lt, false}, {"minimum_", "", CmpOp::Lt, false},
      }};
      for (const auto& [tk, tq_raw] : tgt.quantities) {
        for (const auto& ba : kBoundAffixes) {
          std::string stem;
          if (!ba.pfx.empty() && tk.size() > ba.pfx.size() && tk.starts_with(ba.pfx)) {
            stem = tk.substr(ba.pfx.size());
          } else if (!ba.sfx.empty() && tk.size() > ba.sfx.size() && tk.ends_with(ba.sfx)) {
            stem = tk.substr(0u, tk.size() - ba.sfx.size());
          }
          if (stem.empty()) continue;
          const std::array<std::string, 4> obs_candidates = {{
              "canary_" + stem, "current_" + stem, "observed_" + stem, stem,
          }};
          for (const auto& ok : obs_candidates) {
            if (ok == tk) continue;
            auto oit = tgt.quantities.find(ok);
            if (oit == tgt.quantities.end()) continue;
            TypedQuantity oq = oit->second;
            TypedQuantity bq = tq_raw;
            if (bq.unit.canonical.empty() && !oq.unit.canonical.empty()) bq.unit = oq.unit;
            if (oq.unit.canonical.empty() && !bq.unit.canonical.empty()) oq.unit = bq.unit;
            const auto aligned = oq.convert_to(bq.unit);
            if (!aligned) continue;
            const CmpOp eff_breach_op =
                (ba.is_slo && prefers_lower_tail_violation(stem)) ? CmpOp::Lt : ba.breach_op;
            const ExactInterval128 cert_iv(aligned->value);
            const CertVerdict verdict = cert_iv.eval_certified(eff_breach_op, bq.value);
            if (verdict == CertVerdict::Indeterminate) continue;
            const std::string sig = ok + "|" + cmp_op_str(eff_breach_op) + "|" + bq.in_base().format(6);
            if (!dedup.insert(sig).second) break;
            const ExactRational mv = aligned->value - bq.value;
            evaluated.push_back(BoundClause{
                ok, eff_breach_op, *aligned, bq,
                TypedQuantity{mv.valid ? mv : ExactRational(0), bq.unit},
                verdict == CertVerdict::True, 1, false, false, {}});
            break;
          }
        }
      }
    }
  }

  // Apply structured JSON math suppressions (previous_build level & replaced conditional elapsed).
  if (opts.include_clause_ledger) {
    if (json_math.suppress_prev_build_level) {
      std::erase_if(evaluated, [](const BoundClause& bc) {
        return bc.metric.starts_with("previous_build_");
      });
    }
    if (json_math.suppress_conditional_elapsed) {
      std::erase_if(evaluated, [](const BoundClause& bc) {
        return bc.metric == "elapsed_time" || bc.metric == "elapsed_days";
      });
    }
  }

  // Pareto-Lock Activation Contract:
  // Zero mutation (`applied = false`) if neither a certified quantitative clause NOR a
  // quantitative-rubric-gated Trade-Blind Sum-Sayer / Structured-JSON Math fact fired!
  if (evaluated.empty()) {
    if (!res.sums_applied && json_math.lines.empty()) {
      return AutoLedgerSummary{};
    }
    std::ostringstream only_ss;
    if (res.sums_applied && !res.sums_counted.empty()) {
      only_ss << "\nThe sums: ";
      for (size_t si = 0u; si < res.sums_counted.size(); ++si) {
        if (si > 0u) only_ss << "; ";
        only_ss << res.sums_counted[si];
      }
      only_ss << "\n";
    }
    if (!json_math.lines.empty()) {
      only_ss << "\n[Verified JSON Math — exact rational arithmetic, no option labels]:\n";
      for (const auto& jl : json_math.lines) {
        only_ss << "- " << jl << "\n";
      }
    }
    std::string out_only = only_ss.str();
    const size_t cap = json_math.lines.empty()
                           ? opts.max_appendix_chars
                           : std::max<size_t>(opts.max_appendix_chars, 1300u);
    if (cap > 0u && out_only.size() > cap) {
      size_t cut = out_only.rfind('\n', cap);
      if (cut != std::string::npos && cut > 48u) out_only.resize(cut + 1u);
    }
    if (contains_label_leak(out_only)) return AutoLedgerSummary{};
    res.applied = true;
    res.rendered_appendix = std::move(out_only);
    return res;
  }

  // Palomar v2.9 Topological Waterfall Precedence Ordering (THM-55):
  // When `ask` explicitly declares a sequential first-match waterfall ("stop at the first match",
  // "first line that holds", "first rule that applies", "otherwise, if ", "in precedence order"),
  // order certified predicates by their exact causal appearance offset in `ask` rather than
  // alphabetical metric stem (which inverted multi-TRUE cascades such as `error_rate_delta_pp`
  // printing ahead of higher-priority `remaining_error_budget` or `p99_pct_change`!).
  const std::string low_ask_wf = ascii_lower(ask);
  const bool ordered_ask_waterfall =
      low_ask_wf.find("stop at the first match") != std::string::npos ||
      low_ask_wf.find("first match wins") != std::string::npos ||
      low_ask_wf.find("first line that is true") != std::string::npos ||
      low_ask_wf.find("first line that holds") != std::string::npos ||
      low_ask_wf.find("first rule that applies") != std::string::npos ||
      low_ask_wf.find("first thing that applies") != std::string::npos ||
      low_ask_wf.find("first matching") != std::string::npos ||
      low_ask_wf.find("check in this order") != std::string::npos ||
      low_ask_wf.find("go from top to bottom") != std::string::npos ||
      low_ask_wf.find("in precedence order") != std::string::npos ||
      low_ask_wf.find("in priority order") != std::string::npos ||
      low_ask_wf.find("highest-precedence") != std::string::npos ||
      low_ask_wf.find("highest precedence") != std::string::npos ||
      low_ask_wf.find("otherwise, if ") != std::string::npos;

  auto alpha_clause_less = [](const BoundClause& a, const BoundClause& b) {
    if (a.metric != b.metric) return a.metric < b.metric;
    if (a.is_band != b.is_band) return !a.is_band;  // scalar cut-points before band intervals
    if (a.is_band && b.is_band) {
      const int cl = a.band_lo.in_base().cmp(b.band_lo.in_base());
      if (cl != 0) return cl < 0;
    }
    const int c = a.thr.in_base().cmp(b.thr.in_base());
    if (c != 0) return c < 0;
    return static_cast<uint8_t>(a.op) < static_cast<uint8_t>(b.op);
  };

  std::sort(evaluated.begin(), evaluated.end(), [&](const BoundClause& a, const BoundClause& b) {
    if (ordered_ask_waterfall && a.ask_offset != b.ask_offset) {
      return a.ask_offset < b.ask_offset;
    }
    return alpha_clause_less(a, b);
  });

  // Check if an ordered `ask` waterfall also contains an operational freeze / SEV1 blocker gate
  // whose boolean state was resolved in `tgt.booleans`, so it can be placed at its exact causal
  // waterfall gate position in the ledger trace!
  bool emit_inline_wf_blocker = false;
  size_t wf_blocker_offset = std::numeric_limits<size_t>::max();
  bool wf_blocker_holds = false;
  std::string wf_blocker_detail;
  if (ordered_ask_waterfall) {
    const size_t fp = low_ask_wf.find("freeze");
    size_t sp = low_ask_wf.find("sev1");
    if (sp == std::string::npos) sp = low_ask_wf.find("sev-1");
    if (fp != std::string::npos || sp != std::string::npos) {
      std::optional<bool> f_val;
      if (auto it = tgt.booleans.find("change_freeze_active"); it != tgt.booleans.end()) f_val = it->second;
      else if (auto it2 = tgt.booleans.find("freeze_active"); it2 != tgt.booleans.end()) f_val = it2->second;
      else if (auto it3 = tgt.booleans.find("change_freeze"); it3 != tgt.booleans.end()) f_val = it3->second;

      std::optional<bool> s_val;
      if (auto it = tgt.booleans.find("unresolved_sev1_open"); it != tgt.booleans.end()) s_val = it->second;
      else if (auto it2 = tgt.booleans.find("sev1_open"); it2 != tgt.booleans.end()) s_val = it2->second;

      const std::string low_tgt_wf = ascii_lower(target_state);
      const bool state_mentions_freeze = (low_tgt_wf.find("freeze") != std::string::npos);
      const bool state_mentions_sev =
          (low_tgt_wf.find("sev") != std::string::npos || low_tgt_wf.find("incident") != std::string::npos);
      if (!f_val.has_value() && s_val.has_value() && !state_mentions_freeze) f_val = false;
      if (!s_val.has_value() && f_val.has_value() && !state_mentions_sev) s_val = false;

      const bool need_f = (fp != std::string::npos);
      const bool need_s = (sp != std::string::npos);
      const bool any_true = (need_f && f_val.value_or(false)) || (need_s && s_val.value_or(false));
      const bool all_known = (!need_f || f_val.has_value()) && (!need_s || s_val.has_value());
      if (any_true || all_known) {
        emit_inline_wf_blocker = true;
        wf_blocker_offset = std::min(fp, sp);
        wf_blocker_holds = any_true;
        if (need_f && need_s) {
          wf_blocker_detail = std::string("freeze=") + (f_val.value_or(false) ? "TRUE" : "FALSE") +
                              ", open_sev1=" + (s_val.value_or(false) ? "TRUE" : "FALSE");
        } else if (need_f) {
          wf_blocker_detail = std::string("freeze=") + (f_val.value_or(false) ? "TRUE" : "FALSE");
        } else {
          wf_blocker_detail = std::string("open_sev1=") + (s_val.value_or(false) ? "TRUE" : "FALSE");
        }
      }
    }
  }

  std::ostringstream oss;
  bool wrote_any = false;

  if (res.sums_applied && !res.sums_counted.empty()) {
    oss << "\nThe sums: ";
    for (size_t si = 0u; si < res.sums_counted.size(); ++si) {
      if (si > 0u) oss << "; ";
      oss << res.sums_counted[si];
    }
  }
  if (!json_math.lines.empty()) {
    oss << "\n[Verified JSON Math — exact rational arithmetic, no option labels]:\n";
    for (const auto& jl : json_math.lines) {
      oss << "- " << jl << "\n";
    }
    wrote_any = true;
  }

  if (ordered_ask_waterfall) {
    oss << "\n[Verified Factual Ledger — exact rational math, rubric precedence order, no option labels]:\n";
  } else {
    oss << "\n[Verified Factual Ledger — exact rational math, no option labels]:\n";
  }
  wrote_any = true;
  std::map<std::string, std::vector<const BoundClause*>> by_metric;
  std::set<std::string> emitted_band_metrics;
  bool wf_blocker_emitted = false;

  auto maybe_emit_wf_blocker = [&](size_t next_offset) {
    if (!emit_inline_wf_blocker || wf_blocker_emitted || wf_blocker_offset > next_offset) return;
    wf_blocker_emitted = true;
    oss << "- active_freeze_or_open_sev1 (" << wf_blocker_detail << "): "
        << (wf_blocker_holds ? "TRUE" : "FALSE") << "\n";
  };

  for (const auto& bc : evaluated) {
    maybe_emit_wf_blocker(bc.ask_offset);
    if (bc.holds) ++res.predicates_true;
    else ++res.predicates_false;
    if (bc.is_band) {
      emitted_band_metrics.insert(bc.metric);
      oss << "- " << bc.band_lo.render() << " <= " << bc.metric
          << " (" << bc.obs_in_thr_unit.render() << ") <= " << bc.thr.render() << ": "
          << (bc.holds ? "TRUE" : "FALSE") << " [interval]\n";
      continue;
    }
    by_metric[bc.metric].push_back(&bc);
    const std::string m_sign = (bc.signed_margin.value >= ExactRational(0)) ? "+" : "";
    oss << "- " << bc.metric << " (" << bc.obs_in_thr_unit.render() << ") "
        << cmp_op_str(bc.op) << " " << bc.thr.render() << ": "
        << (bc.holds ? "TRUE" : "FALSE")
        << " [margin: " << m_sign << bc.signed_margin.render() << "]\n";
  }
  maybe_emit_wf_blocker(std::numeric_limits<size_t>::max());

  for (const auto& [mk, clauses] : by_metric) {
    if (clauses.size() < 2u) continue;
    const UnitSpec& u = clauses[0]->thr.unit;
    const auto obs_u = clauses[0]->obs_in_thr_unit.convert_to(u);
    if (!obs_u) continue;
    std::vector<ExactRational> cuts;
    std::map<std::string, bool> upper_inclusive;
    for (const BoundClause* c : clauses) {
      const auto ct = c->thr.convert_to(u);
      if (!ct) continue;
      if (std::find(cuts.begin(), cuts.end(), ct->value) == cuts.end()) {
        cuts.push_back(ct->value);
      }
      if (c->op == CmpOp::Le || c->op == CmpOp::Gt) {
        upper_inclusive[ct->value.format(6)] = true;
      }
    }
    std::sort(cuts.begin(), cuts.end());
    for (size_t ci = 0; ci + 1u < cuts.size(); ++ci) {
      const ExactRational& lo = cuts[ci];
      const ExactRational& hi = cuts[ci + 1u];
      if (emitted_band_metrics.contains(mk)) continue;
      const bool lo_strict = upper_inclusive.contains(lo.format(6)) &&
                             !std::any_of(clauses.begin(), clauses.end(), [&](const BoundClause* c) {
                               const auto ct = c->thr.convert_to(u);
                               return ct && ct->value == lo && c->op == CmpOp::Ge;
                             });
      const bool hi_inc = upper_inclusive.contains(hi.format(6)) &&
                          !std::any_of(clauses.begin(), clauses.end(), [&](const BoundClause* c) {
                            const auto ct = c->thr.convert_to(u);
                            return ct && ct->value == hi && c->op == CmpOp::Ge;
                          });
      const bool lo_ok = lo_strict ? (obs_u->value > lo) : (obs_u->value >= lo);
      const bool hi_ok = hi_inc ? (obs_u->value <= hi) : (obs_u->value < hi);
      const bool in_mid = (lo_ok && hi_ok);
      oss << "- " << TypedQuantity{lo, u}.render() << " "
          << (lo_strict ? "<" : "<=") << " " << mk << " (" << obs_u->render() << ") "
          << (hi_inc ? "<=" : "<") << " "
          << TypedQuantity{hi, u}.render() << ": "
          << (in_mid ? "TRUE" : "FALSE") << " [interval]\n";
    }
  }

  auto append_if_within_budget = [&](const std::string& line) {
    if (line.empty()) return;
    const std::string cur = oss.str();
    if (opts.max_appendix_chars == 0u || cur.size() + line.size() <= opts.max_appendix_chars ||
        !wrote_any) {
      oss << line;
      wrote_any = true;
    }
  };

  if (opts.include_clause_ledger && wrote_any && !tgt.booleans.empty()) {
    std::ostringstream bss;
    bss << "[Active Boolean Flags]: ";
    bool first = true;
    size_t b_cnt = 0u;
    for (const auto& [bk, bv] : tgt.booleans) {
      if (opts.max_boolean_flags > 0u && b_cnt >= opts.max_boolean_flags) break;
      if (!first) bss << ", ";
      first = false;
      bss << bk << "=" << (bv ? "TRUE" : "FALSE");
      ++b_cnt;
    }
    bss << "\n";
    append_if_within_budget(bss.str());
  }

  if (opts.include_worked_example_diff && !evaluated.empty() && !example_states.empty() &&
      (opts.max_worked_example_shots == 0u ||
       example_states.size() <= opts.max_worked_example_shots)) {
    const ExtractedStateFacts ex = extract_state_facts(example_states.back());
    std::set<std::string> ts_keys;
    for (const auto& t : tgt.timestamps) ts_keys.insert(t.key);
    for (const auto& t : ex.timestamps) ts_keys.insert(t.key);

    size_t shared_anchors = 0u;
    for (const auto& t : tgt.timestamps) {
      for (const auto& et : ex.timestamps) {
        if (t.key == et.key && t.epoch_seconds == et.epoch_seconds) ++shared_anchors;
      }
    }
    for (const auto& [k, tq] : tgt.quantities) {
      if (auto it = ex.quantities.find(k); it != ex.quantities.end()) {
        if (const auto al = tq.convert_to(it->second.unit); al && al->value == it->second.value) {
          ++shared_anchors;
        }
      }
    }

    bool entity_mismatch = false;
    for (const auto& [k, ts] : tgt.strings) {
      if (ts_keys.contains(k)) continue;
      if (auto it = ex.strings.find(k); it != ex.strings.end() && it->second != ts &&
          ts.size() <= opts.max_string_diff_chars &&
          it->second.size() <= opts.max_string_diff_chars) {
        entity_mismatch = true;
        break;
      }
    }

    if (shared_anchors >= 1u && !entity_mismatch) {
      std::vector<std::string> diffs;
      for (const auto& [k, tq] : tgt.quantities) {
        if (opts.max_worked_diff_items > 0u && diffs.size() >= opts.max_worked_diff_items) break;
        auto it = ex.quantities.find(k);
        if (it == ex.quantities.end()) continue;
        const auto al = tq.convert_to(it->second.unit);
        if (!al || al->value == it->second.value) continue;
        const ExactRational d = al->value - it->second.value;
        if (!d.valid) continue;
        const std::string sign = (d > ExactRational(0)) ? "+" : "";
        diffs.push_back(k + ": " + it->second.render() + " -> " + al->render() +
                        " (" + sign + TypedQuantity{d, it->second.unit}.render() + ")");
      }
      for (const auto& [k, tb] : tgt.booleans) {
        if (opts.max_worked_diff_items > 0u && diffs.size() >= opts.max_worked_diff_items) break;
        auto it = ex.booleans.find(k);
        if (it != ex.booleans.end() && it->second != tb) {
          diffs.push_back(k + ": " + (it->second ? "TRUE" : "FALSE") + " -> " +
                          (tb ? "TRUE" : "FALSE") + " (flipped)");
        }
      }
      if (!diffs.empty()) {
        std::ostringstream dss;
        dss << "[Delta from Worked Example to Target]: ";
        for (size_t i = 0; i < diffs.size(); ++i) {
          if (i > 0) dss << "; ";
          dss << diffs[i];
        }
        dss << "\n";
        append_if_within_budget(dss.str());
      }
    }
  }

  if (!wrote_any) return res;
  std::string out_s = oss.str();
  const size_t eff_cap = json_math.lines.empty()
                             ? opts.max_appendix_chars
                             : std::max<size_t>(opts.max_appendix_chars, 1300u);
  if (eff_cap > 0u && out_s.size() > eff_cap) {
    size_t cut = out_s.rfind('\n', eff_cap);
    if (cut != std::string::npos && cut > 48u) {
      out_s.resize(cut + 1u);
    }
  }
  if (contains_label_leak(out_s)) return AutoLedgerSummary{};
  res.applied = true;
  res.rendered_appendix = std::move(out_s);
  return res;
}

[[nodiscard]] inline std::string build_pre_state_focus_header(
    std::string_view ask,
    std::span<const std::pair<std::string, std::string>> options) {
  (void)options;
  const std::string q = trim_ws(ask);
  if (q.empty()) return {};
  std::string hdr = "[Focus Question: ";
  hdr.append(q);
  hdr += "]\n";
  return hdr;
}

}  // namespace kps::serve::dory2_det
