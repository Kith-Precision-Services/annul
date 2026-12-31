// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Palomar v2.3 Pareto-Locked 128-Bit Interval, Buckingham-Pi & Besicovitch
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
//      - Fires ONLY when >= 1 certified threshold binds under the Pareto Activation Contract;
//        100% bitwise no-op (`applied == false`, `0` bytes mutated) on pure semantic prompts!

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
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
  if (u.empty() || u == "count" || u == "items" || u == "requests" || u == "request" ||
      u == "reqs" || u == "req" || u == "errors" || u == "error" || u == "events" ||
      u == "event" || u == "samples" || u == "sample" || u == "users" || u == "user" ||
      u == "hosts" || u == "host" || u == "nodes" || u == "pods" || u == "incidents" ||
      u == "calls" || u == "checks" || u == "probes" || u == "sessions" || u == "orders") {
    const std::string canon =
        (u == "request" || u == "req") ? "requests"
        : (u == "sample") ? "samples"
        : (u == "event") ? "events"
        : (u == "user") ? "users"
        : (u == "error") ? "errors"
        : u;
    return UnitSpec{UnitDim::Scalar, ExactRational(1, 1), canon};
  }
  if (u == "%" || u == "pct" || u == "percent" || u == "percentage") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "%"};
  }
  if (u == "pp" || u == "percentage_points" || u == "percentage_point" ||
      u == "pct_pts" || u == "pct_pt" || u == "percentage points" || u == "percentage point") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "pp"};
  }
  if (u == "bps" || u == "bp" || u == "basis_points" || u == "basis_point" ||
      u == "basis points" || u == "basis point") {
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
};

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

  int64_t sec = days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d)) * 86400LL;
  bool has_t = false;
  size_t raw_len = 10u;
  if (sv.size() >= 16u && (sv[10] == 'T' || sv[10] == 't' || sv[10] == ' ') && sv[13] == ':') {
    const int h1 = dig(11), h2 = dig(12), m1 = dig(14), m2 = dig(15);
    if (h1 >= 0 && h2 >= 0 && m1 >= 0 && m2 >= 0) {
      const int hh = h1 * 10 + h2;
      const int mm = m1 * 10 + m2;
      int ss = 0;
      raw_len = 16u;
      if (sv.size() >= 19u && sv[16] == ':' && dig(17) >= 0 && dig(18) >= 0) {
        ss = dig(17) * 10 + dig(18);
        raw_len = 19u;
      }
      if (hh <= 23 && mm <= 59 && ss <= 59) {
        sec += hh * 3600LL + mm * 60LL + ss;
        has_t = true;
        if (raw_len < sv.size() && (sv[raw_len] == 'Z' || sv[raw_len] == 'z')) ++raw_len;
      }
    }
  } else if (sv.size() > 10u && std::isalnum(static_cast<unsigned char>(sv[10]))) {
    return std::nullopt;
  }
  return ParsedTimestamp{std::string(key), std::string(sv.substr(0, raw_len)), sec, has_t};
}

// ---------------------------------------------------------------------------
// 4. Multi-Format Realistic-Prose, JSON-Envelope, & Pipe-Table Fact Extractor
// ---------------------------------------------------------------------------

struct HomologousArmPair {
  std::optional<TypedQuantity> baseline;
  std::optional<TypedQuantity> canary;
};

struct ExtractedStateFacts {
  std::map<std::string, TypedQuantity> quantities;
  std::map<std::string, HomologousArmPair> arm_pairs;
  std::map<std::string, bool> booleans;
  std::map<std::string, std::string> strings;
  std::vector<ParsedTimestamp> timestamps;
  bool has_homologous_pair = false;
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

[[nodiscard]] inline std::optional<TypedQuantity> try_parse_quantity_value(std::string_view raw) {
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

  if (lead_usd && unit_tail.empty()) {
    return TypedQuantity{*qv, *lookup_unit("$")};
  }
  const auto us = lookup_unit(unit_tail);
  if (!us) return std::nullopt;
  return TypedQuantity{*qv, *us};
}

// Canonicalizes diverse prose/table arm names into `"baseline"` vs `"canary"` (or `""` if not an arm).
[[nodiscard]] inline std::string_view canonicalize_arm_token(std::string_view tok) noexcept {
  if (tok == "baseline" || tok == "base" || tok == "control" || tok == "ctrl" ||
      tok == "prev" || tok == "previous" || tok == "prior" || tok == "before" ||
      tok == "prod" || tok == "production" || tok == "incumbent" || tok == "reference" ||
      tok == "stable") {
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
    const std::string& key,
    TypedQuantity qty,
    std::map<std::string, TypedQuantity>& out_quantities,
    std::map<std::string, HomologousArmPair>* out_arm_pairs = nullptr) {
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

// Extracts `<arm> [=:]? <qty>` OR `<qty> [on|in|for]? <arm>` (e.g. "baseline 140" or "0.35% baseline").
[[nodiscard]] inline std::optional<std::pair<std::string, TypedQuantity>>
try_parse_arm_tagged_quantity(std::string_view clause) {
  std::string s = trim_ws(clause);
  while (!s.empty() && (s.front() == '(' || s.front() == '[')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ')' || s.back() == ']' || s.back() == ',' || s.back() == ';')) {
    s.pop_back();
  }
  s = trim_ws(s);
  const std::string low_s = ascii_lower(s);
  for (std::string_view lead : {"vs. ", "vs ", "versus ", "compared to ", "against "}) {
    if (low_s.starts_with(lead)) {
      s = trim_ws(std::string_view(s).substr(lead.size()));
      break;
    }
  }
  if (s.empty()) return std::nullopt;

  // Form 1: `<arm> [:|=|is|at|of]? <qty>`
  {
    size_t p = 0u;
    while (p < s.size() && std::isalpha(static_cast<unsigned char>(s[p]))) ++p;
    if (p > 0u) {
      const std::string arm_raw = ascii_lower(std::string_view(s).substr(0u, p));
      const auto canon = canonicalize_arm_token(arm_raw);
      if (!canon.empty()) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == ':' || s[p] == '=')) ++p;
        const std::string rem_low = ascii_lower(std::string_view(s).substr(p));
        for (std::string_view cop : {"is ", "was ", "at ", "of "}) {
          if (rem_low.starts_with(cop)) {
            p += cop.size();
            break;
          }
        }
        if (p < s.size()) {
          if (auto qty = try_parse_quantity_value(std::string_view(s).substr(p))) {
            return std::make_pair(std::string(canon), *qty);
          }
        }
      }
    }
  }

  // Form 2: `<qty> [on|in|for]? <arm>` (e.g. "0.35% baseline", "210 ms on control")
  {
    size_t e = s.size();
    while (e > 0u && std::isalpha(static_cast<unsigned char>(s[e - 1u]))) --e;
    if (e < s.size() && e > 0u) {
      const std::string tail_tok = ascii_lower(std::string_view(s).substr(e));
      const auto canon = canonicalize_arm_token(tail_tok);
      if (!canon.empty()) {
        std::string head = trim_ws(std::string_view(s).substr(0u, e));
        const std::string low_h = ascii_lower(head);
        for (std::string_view prep : {" on", " in", " for", " at"}) {
          if (low_h.size() > prep.size() && low_h.ends_with(prep)) {
            head.resize(head.size() - prep.size());
            head = trim_ws(head);
            break;
          }
        }
        if (auto qty = try_parse_quantity_value(head)) {
          return std::make_pair(std::string(canon), *qty);
        }
      }
    }
  }
  return std::nullopt;
}

// Parses comparative values on a metric stem:
//   - "baseline 140, canary 215" / "baseline 0.25 s vs canary 272 ms"
//   - "210 ms -> 268 ms" / "210 ms → 268 ms" / "from 0.35% to 0.58%"
//   - "268 ms (baseline 210 ms)" / "0.58% (vs. 0.35% control)" / "0.58% vs 0.35% baseline"
[[nodiscard]] inline bool try_extract_inline_arm_quantities(
    std::string_view metric_key,
    std::string_view raw_v,
    std::map<std::string, TypedQuantity>& out_quantities,
    std::map<std::string, HomologousArmPair>* out_arm_pairs = nullptr) {
  std::string sv_str = trim_ws(raw_v);
  if (sv_str.empty()) return false;

  // Strip a known leading arm prefix on metric_key if value has `(baseline ...)` so stem stays clean!
  std::string clean_stem(metric_key);
  {
    const auto m_toks = split_ident_tokens(metric_key);
    if (m_toks.size() >= 2u) {
      if (const auto af = canonicalize_arm_token(m_toks.front()); !af.empty()) {
        clean_stem.clear();
        for (size_t i = 1u; i < m_toks.size(); ++i) {
          if (!clean_stem.empty()) clean_stem.push_back('_');
          clean_stem += m_toks[i];
        }
      } else if (const auto ab = canonicalize_arm_token(m_toks.back()); !ab.empty()) {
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
      auto qc = try_parse_quantity_value(rhs);
      if (qb && qc) {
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
        auto qc = try_parse_quantity_value(rhs);
        if (qb && qc) {
          record_state_quantity("baseline_" + clean_stem, *qb, out_quantities, out_arm_pairs);
          record_state_quantity("canary_" + clean_stem, *qc, out_quantities, out_arm_pairs);
          return true;
        }
      }
    }
  }

  // 3. Parenthetical comparison: `<qty_primary> (baseline <qty_ref>)` or `<qty_primary> (vs. <qty_ref> control)`
  if (const size_t lp = sv_str.find('('); lp != std::string::npos) {
    const size_t rp = sv_str.find(')', lp + 1u);
    if (rp != std::string::npos && rp > lp + 1u) {
      const std::string head = trim_ws(std::string_view(sv_str).substr(0u, lp));
      const std::string inside = trim_ws(std::string_view(sv_str).substr(lp + 1u, rp - lp - 1u));
      auto q_head = try_parse_quantity_value(head);
      auto aq_in = try_parse_arm_tagged_quantity(inside);
      if (q_head && aq_in) {
        const std::string other_arm = (aq_in->first == "baseline") ? "canary" : "baseline";
        record_state_quantity(aq_in->first + "_" + clean_stem, aq_in->second, out_quantities, out_arm_pairs);
        record_state_quantity(other_arm + "_" + clean_stem, *q_head, out_quantities, out_arm_pairs);
        return true;
      }
    }
  }

  // 4. `vs` / `versus` / `compared to` two-arm inline form:
  //    e.g. "268 ms vs 210 ms baseline" or "baseline 210 ms vs canary 268 ms"
  {
    const std::string low_v = ascii_lower(sv_str);
    for (std::string_view sep_kw : {" vs. ", " vs ", " versus ", " compared to ", " / "}) {
      if (const size_t sp = low_v.find(sep_kw); sp != std::string::npos) {
        const std::string_view lhs = std::string_view(sv_str).substr(0u, sp);
        const std::string_view rhs = std::string_view(sv_str).substr(sp + sep_kw.size());
        const auto a1 = try_parse_arm_tagged_quantity(lhs);
        const auto a2 = try_parse_arm_tagged_quantity(rhs);
        if (a1 && a2 && a1->first != a2->first) {
          record_state_quantity(a1->first + "_" + clean_stem, a1->second, out_quantities, out_arm_pairs);
          record_state_quantity(a2->first + "_" + clean_stem, a2->second, out_quantities, out_arm_pairs);
          return true;
        }
        if (!a1 && a2) {
          if (auto q1 = try_parse_quantity_value(lhs)) {
            const std::string other_arm = (a2->first == "baseline") ? "canary" : "baseline";
            record_state_quantity(other_arm + "_" + clean_stem, *q1, out_quantities, out_arm_pairs);
            record_state_quantity(a2->first + "_" + clean_stem, a2->second, out_quantities, out_arm_pairs);
            return true;
          }
        }
        if (a1 && !a2) {
          if (auto q2 = try_parse_quantity_value(rhs)) {
            const std::string other_arm = (a1->first == "baseline") ? "canary" : "baseline";
            record_state_quantity(a1->first + "_" + clean_stem, a1->second, out_quantities, out_arm_pairs);
            record_state_quantity(other_arm + "_" + clean_stem, *q2, out_quantities, out_arm_pairs);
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
           low_k == "situation" || low_k == "description" || low_k == "record") &&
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
inline void extract_pipe_table_facts(std::string_view text, ExtractedStateFacts& out) {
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

      // 2-Column Key-Value table (`| Soak Duration | 38 minutes |`)
      if (row.size() == 2u) {
        if (auto ts = try_parse_iso_date_prefix(k0, row[1])) {
          out.timestamps.push_back(*ts);
          out.strings[k0] = ts->raw_iso;
        } else if (auto q = try_parse_quantity_value(row[1])) {
          record_state_quantity(k0, *q, out.quantities, &out.arm_pairs);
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
inline void extract_prose_sentence_facts(std::string_view sentence, ExtractedStateFacts& out) {
  std::string s = trim_ws(sentence);
  while (!s.empty() && (s.front() == '-' || s.front() == '*')) {
    s = trim_ws(std::string_view(s).substr(1u));
  }
  if (s.size() < 6u || s.find('|') != std::string::npos) return;

  // 1. Scan for inline ISO-8601 dates (`YYYY-MM-DD`) preceded by an anchor word (`delivered on`, `purchased`, etc.)
  for (size_t i = 0u; i + 10u <= s.size(); ++i) {
    if (std::isdigit(static_cast<unsigned char>(s[i])) && s[i + 4u] == '-' && s[i + 7u] == '-') {
      if (i > 0u && std::isalnum(static_cast<unsigned char>(s[i - 1u]))) continue;
      const size_t ctx0 = (i > 36u) ? (i - 36u) : 0u;
      const auto prev_toks = split_ident_tokens(normalize_key_ident(std::string_view(s).substr(ctx0, i - ctx0)));
      std::string anchor = "event_date";
      for (auto it = prev_toks.rbegin(); it != prev_toks.rend(); ++it) {
        if (*it == "on" || *it == "at" || *it == "was" || *it == "is" || *it == "date") continue;
        anchor = *it + "_date";
        break;
      }
      if (auto ts = try_parse_iso_date_prefix(anchor, std::string_view(s).substr(i))) {
        const bool dup = std::any_of(out.timestamps.begin(), out.timestamps.end(),
                                     [&](const ParsedTimestamp& e) {
                                       return e.raw_iso == ts->raw_iso && e.key == ts->key;
                                     });
        if (!dup) out.timestamps.push_back(*ts);
        i += ts->raw_iso.size() - 1u;
      }
    }
  }

  // Split compound prose sentence on clause connectors (`, while `, `; `, `, and `, ` while `, ` across `)
  std::vector<std::string> clauses;
  {
    const std::string low = ascii_lower(s);
    size_t start = 0u;
    for (size_t i = 0u; i < s.size(); ++i) {
      if (s[i] == ',' && !is_thousands_comma_at(s, i)) {
        // Keep `(baseline ...)` or `, canary 215` intact if followed by arm token!
        const std::string after_c = trim_ws(std::string_view(s).substr(i + 1u));
        const auto first_sp = after_c.find(' ');
        const std::string first_w = ascii_lower(
            first_sp == std::string::npos ? std::string_view(after_c)
                                          : std::string_view(after_c).substr(0u, first_sp));
        if (is_homologous_arm_token(first_w)) continue;
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + 1u;
      } else if (low.substr(i).starts_with(" while ") || low.substr(i).starts_with(" whereas ")) {
        const size_t wlen = low.substr(i).starts_with(" whereas ") ? 9u : 7u;
        clauses.push_back(trim_ws(std::string_view(s).substr(start, i - start)));
        start = i + wlen;
        i += wlen - 1u;
      }
    }
    if (start < s.size()) clauses.push_back(trim_ws(std::string_view(s).substr(start)));
    // Also surface parenthesized prose clauses (e.g. "(soaked for 50 minutes across 30k requests)")
    // when they are not pure `<arm> <qty>` comparative baselines!
    const size_t base_n = clauses.size();
    for (size_t ci = 0u; ci < base_n; ++ci) {
      const std::string& cc = clauses[ci];
      const size_t lp = cc.find('(');
      const size_t rp = (lp != std::string::npos) ? cc.find(')', lp + 1u) : std::string::npos;
      if (lp != std::string::npos && rp != std::string::npos && rp > lp + 1u) {
        const std::string inside = trim_ws(std::string_view(cc).substr(lp + 1u, rp - lp - 1u));
        if (!try_parse_arm_tagged_quantity(inside)) {
          clauses.push_back("canary " + inside);
        }
      }
    }
  }

  auto strip_subject_stopwords = [](std::string_view raw_subj) -> std::string {
    const auto toks = split_ident_tokens(normalize_key_ident(raw_subj));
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

  for (const auto& cl : clauses) {
    if (cl.empty()) continue;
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

    // A. `<subject> (rose|increased|climbed|moved|dropped|fell|went|shifted|regressed) from <q1> to <q2>`
    struct TransVerb { std::string_view kw; };
    static constexpr std::array<TransVerb, 10> kTransVerbs = {{
        {" rose from "}, {" increased from "}, {" climbed from "}, {" moved from "},
        {" went from "}, {" shifted from "}, {" regressed from "}, {" dropped from "},
        {" fell from "}, {" decreased from "},
    }};
    bool matched_clause = false;
    for (const auto& tv : kTransVerbs) {
      if (const size_t vp = low_c.find(tv.kw); vp != std::string::npos) {
        const std::string subj = strip_subject_stopwords(std::string_view(cl).substr(0u, vp));
        const std::string rhs = "from " + std::string(std::string_view(cl).substr(vp + tv.kw.size()));
        if (!subj.empty() && try_extract_inline_arm_quantities(subj, rhs, out.quantities, &out.arm_pairs)) {
          matched_clause = true;
          break;
        }
      }
    }
    if (matched_clause) continue;

    // B. Signed delta verb: `<subject> (increased|rose|regressed|climbed|decreased|dropped|fell) by <qty>`
    struct DeltaVerb { std::string_view kw; int sign; };
    static constexpr std::array<DeltaVerb, 8> kDeltaVerbs = {{
        {" increased by ", +1}, {" rose by ", +1}, {" regressed by ", +1}, {" climbed by ", +1},
        {" jumped by ", +1}, {" decreased by ", -1}, {" dropped by ", -1}, {" fell by ", -1},
    }};
    for (const auto& dv : kDeltaVerbs) {
      if (const size_t vp = low_c.find(dv.kw); vp != std::string::npos) {
        std::string subj = strip_subject_stopwords(std::string_view(cl).substr(0u, vp));
        // Strip leading canary/current arm token from delta subject stem
        const auto stoks = split_ident_tokens(subj);
        if (stoks.size() >= 2u && !canonicalize_arm_token(stoks.front()).empty()) {
          subj.clear();
          for (size_t ti = 1u; ti < stoks.size(); ++ti) {
            if (!subj.empty()) subj.push_back('_');
            subj += stoks[ti];
          }
        }
        std::string val_part = trim_ws(std::string_view(cl).substr(vp + dv.kw.size()));
        if (const size_t lp = val_part.find('('); lp != std::string::npos) {
          val_part = trim_ws(std::string_view(val_part).substr(0u, lp));
        }
        if (!subj.empty()) {
          if (auto dq = try_parse_quantity_value(val_part)) {
            const TypedQuantity pos_mag = *dq;
            if (dv.sign < 0 && dq->value > ExactRational(0)) {
              dq->value = ExactRational(-dq->value.num, dq->value.den, dq->value.valid);
            }
            if (dq->unit.canonical == "pp" || dq->unit.canonical == "bps") {
              out.quantities[subj + "_delta_pp"] = *dq;
              if (dv.sign < 0 && pos_mag.value > ExactRational(0)) {
                out.quantities[subj + "_drop_pp"] = pos_mag;
              }
            } else if (dq->unit.canonical == "%") {
              out.quantities[subj + "_pct_change"] = *dq;
              out.quantities.try_emplace(subj + "_delta_pp", *dq);
              if (dv.sign < 0 && pos_mag.value > ExactRational(0)) {
                out.quantities[subj + "_drop_pct"] = pos_mag;
                out.quantities.try_emplace(subj + "_drop_pp", pos_mag);
              }
            } else {
              out.quantities[subj + "_delta"] = *dq;
              if (dv.sign < 0 && pos_mag.value > ExactRational(0)) {
                out.quantities[subj + "_drop"] = pos_mag;
              }
            }
            matched_clause = true;
            break;
          }
        }
      }
    }
    if (matched_clause) continue;

    // C. Soak / bake duration verbs: `soaked for 38 minutes`, `baked for 1.5 hours`
    for (std::string_view skw : {" soaked for ", " baked for ", " baking for ", " soaking for "}) {
      if (const size_t sp = low_c.find(skw); sp != std::string::npos) {
        std::string val_part = trim_ws(std::string_view(cl).substr(sp + skw.size()));
        for (std::string_view cut_kw : {" across ", " over ", " with ", " at "}) {
          if (const size_t cp = ascii_lower(val_part).find(cut_kw); cp != std::string::npos) {
            val_part = trim_ws(std::string_view(val_part).substr(0u, cp));
          }
        }
        if (auto sq = try_parse_quantity_value(val_part); sq && sq->unit.dim == UnitDim::Time) {
          const std::string key_name =
              (skw.find("bak") != std::string_view::npos) ? "bake_duration" : "soak_duration";
          out.quantities.try_emplace(key_name, *sq);
          matched_clause = true;
          break;
        }
      }
    }
    if (matched_clause) continue;

    // D. Copula measurements: `<subject> (is|was|stands at|sits at|measured at|observed at|reached) <val>`
    static constexpr std::array<std::string_view, 7> kCopulas = {{
        " stands at ", " sits at ", " measured at ", " observed at ", " reached ", " is ", " was ",
    }};
    for (std::string_view cop : kCopulas) {
      if (const size_t cp = low_c.find(cop); cp != std::string::npos) {
        const std::string subj = strip_subject_stopwords(std::string_view(cl).substr(0u, cp));
        if (subj.empty()) continue;
        std::string rhs = trim_ws(std::string_view(cl).substr(cp + cop.size()));
        for (std::string_view cut_kw : {" across ", " over ", " after "}) {
          if (const size_t kp = ascii_lower(rhs).find(cut_kw); kp != std::string::npos) {
            rhs = trim_ws(std::string_view(rhs).substr(0u, kp));
          }
        }
        if (try_extract_inline_arm_quantities(subj, rhs, out.quantities, &out.arm_pairs)) {
          break;
        }
        if (auto q = try_parse_quantity_value(rhs)) {
          record_state_quantity(subj, *q, out.quantities, &out.arm_pairs);
          break;
        }
      }
    }
  }
}

[[nodiscard]] inline ExtractedStateFacts extract_state_facts(std::string_view raw_state) {
  ExtractedStateFacts out;

  // Step 0: Unwrap JSON string envelopes (`{"domain": ..., "context": "...\n..."}`) if present!
  const std::string unwrapped = unwrap_json_prose_envelopes(raw_state);
  const std::string_view state(unwrapped);

  // Step 1: Parse any Markdown / ASCII pipe tables in the state
  extract_pipe_table_facts(state, out);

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
      if (cj == ',' && !is_thousands_comma_at(state, j)) return false;
      if (cj == ':' || cj == '=') return true;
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
      else if (!q && pdepth == 0 && (seg[i] == ':' || seg[i] == '=')) { sep = i; break; }
    }
    if (sep == std::string::npos || sep == 0) {
      // Natural prose line without `:` or `=` -> split into sentences and extract prose facts!
      size_t s0 = 0u;
      for (size_t si = 0u; si < seg.size(); ++si) {
        if (seg[si] == '.' && (si + 1u == seg.size() || seg[si + 1u] == ' ')) {
          // Do not split "vs."!
          const std::string tail3 =
              (si >= 2u) ? ascii_lower(std::string_view(seg).substr(si - 2u, 3u)) : "";
          if (tail3 == "vs.") continue;
          extract_prose_sentence_facts(std::string_view(seg).substr(s0, si - s0), out);
          s0 = si + 1u;
        }
      }
      if (s0 < seg.size()) {
        extract_prose_sentence_facts(std::string_view(seg).substr(s0), out);
      }
      continue;
    }

    std::string raw_k = trim_ws(std::string_view(seg).substr(0, sep));
    std::string raw_v = trim_ws(std::string_view(seg).substr(sep + 1));
    if (raw_k.size() >= 2 && raw_k.front() == '"' && raw_k.back() == '"') {
      raw_k = raw_k.substr(1, raw_k.size() - 2);
    }
    if (raw_v.size() >= 2 && raw_v.front() == '"' && raw_v.back() == '"') {
      raw_v = raw_v.substr(1, raw_v.size() - 2);
    }
    const std::string orig_raw_k = raw_k;
    raw_k = extract_parenthesized_window_qualifier(raw_k, out.quantities);
    std::string base_key = normalize_key_ident(raw_k);
    if (const auto canon_sec = canonicalize_arm_token(base_key); !canon_sec.empty()) {
      base_key = std::string(canon_sec);
    }
    if (base_key.empty() || base_key.size() > 64u) {
      extract_prose_sentence_facts(seg, out);
      continue;
    }
    if (raw_v.empty()) {
      const bool has_digit_in_hdr = std::any_of(
          orig_raw_k.begin(), orig_raw_k.end(),
          [](unsigned char ch) { return std::isdigit(ch) != 0; });
      if (has_digit_in_hdr || orig_raw_k.size() > 28u) {
        extract_prose_sentence_facts(orig_raw_k, out);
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

    if (auto ts = try_parse_iso_date_prefix(key, raw_v)) {
      out.timestamps.push_back(*ts);
      out.strings[key] = ts->raw_iso;
      continue;
    }

    const std::string low_v = ascii_lower(raw_v);
    if (low_v == "true" || low_v == "yes" || low_v == "passed" || low_v == "pass" ||
        low_v == "enabled" || low_v == "intact" || low_v == "verified" || low_v == "valid") {
      out.booleans[key] = true;
      continue;
    }
    if (low_v == "false" || low_v == "no" || low_v == "failed" || low_v == "fail" ||
        low_v == "disabled" || low_v == "broken" || low_v == "unverified" || low_v == "invalid") {
      out.booleans[key] = false;
      continue;
    }

    if (try_extract_inline_arm_quantities(key, raw_v, out.quantities, &out.arm_pairs)) {
      inline_arm_metric = key;
      continue;
    }

    if (auto qty = try_parse_quantity_value(raw_v)) {
      record_state_quantity(key, *qty, out.quantities, &out.arm_pairs);
      continue;
    }

    if (raw_v.size() <= 80u) {
      out.strings[key] = raw_v;
    } else {
      // Long prose value on a generic header key (e.g. "Summary: Canary p99 latency is 268 ms...")
      size_t s0 = 0u;
      for (size_t si = 0u; si < raw_v.size(); ++si) {
        if (raw_v[si] == '.' && (si + 1u == raw_v.size() || raw_v[si + 1u] == ' ')) {
          const std::string tail3 =
              (si >= 2u) ? ascii_lower(std::string_view(raw_v).substr(si - 2u, 3u)) : "";
          if (tail3 == "vs.") continue;
          extract_prose_sentence_facts(std::string_view(raw_v).substr(s0, si - s0), out);
          s0 = si + 1u;
        }
      }
      if (s0 < raw_v.size()) {
        extract_prose_sentence_facts(std::string_view(raw_v).substr(s0), out);
      }
    }
  }

  // Synthesize elapsed civil-calendar spans across ordered timestamp pairs
  if (out.timestamps.size() == 2u) {
    auto sorted_ts = out.timestamps;
    std::sort(sorted_ts.begin(), sorted_ts.end(),
              [](const ParsedTimestamp& a, const ParsedTimestamp& b) {
                return a.epoch_seconds < b.epoch_seconds;
              });
    const auto& t0 = sorted_ts.front();
    const auto& t1 = sorted_ts.back();
    const int64_t diff_sec = t1.epoch_seconds - t0.epoch_seconds;
    if (diff_sec >= 0) {
      if (t0.has_time || t1.has_time || (diff_sec % 86400LL) != 0) {
        out.quantities["elapsed_time"] =
            TypedQuantity{ExactRational(diff_sec, 3600), *lookup_unit("h")};
      }
      out.quantities["elapsed_days"] =
          TypedQuantity{ExactRational(diff_sec, 86400), *lookup_unit("days")};
    }
  } else if (out.timestamps.size() >= 3u) {
    auto sorted_ts = out.timestamps;
    std::sort(sorted_ts.begin(), sorted_ts.end(),
              [](const ParsedTimestamp& a, const ParsedTimestamp& b) {
                return a.epoch_seconds < b.epoch_seconds;
              });
    const auto& t_end = sorted_ts.back();
    for (size_t ti = 0; ti + 1u < sorted_ts.size(); ++ti) {
      const auto& t_src = sorted_ts[ti];
      const int64_t diff_sec = t_end.epoch_seconds - t_src.epoch_seconds;
      if (diff_sec < 0) continue;
      std::string stem = t_src.key;
      for (std::string_view suf : {"_timestamp", "_datetime", "_date", "_time", "_at", "_ts"}) {
        if (stem.size() > suf.size() && stem.ends_with(suf)) {
          stem.resize(stem.size() - suf.size());
          break;
        }
      }
      if (!stem.empty()) {
        out.quantities.try_emplace(
            stem + "_elapsed_days",
            TypedQuantity{ExactRational(diff_sec, 86400), *lookup_unit("days")});
      }
    }
  }

  // Synthesize homologous deltas, pp rate deltas, unsigned drops, relative % changes,
  // and Buckingham-Pi `*_ratio_x` directly from `out.arm_pairs` (zero shadow clones in `out.quantities`!)
  auto find_arm_denom = [&](bool want_canary) -> std::optional<ExactRational> {
    for (std::string_view dstem : {"requests", "reqs", "samples", "total", "events", "traffic"}) {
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
          }
        }
      }
    }
  }
  for (auto& [sk, sq] : synth) {
    out.quantities.try_emplace(sk, sq);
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
};

[[nodiscard]] inline std::vector<RubricThreshold> extract_rubric_thresholds(std::string_view rubric) {
  std::vector<RubricThreshold> out;
  // Normalize Unicode ≥ (\xe2\x89\xa5) and ≤ (\xe2\x89\xa4) to ASCII `>=` and `<=` first
  std::string norm_r;
  norm_r.reserve(rubric.size() + 8u);
  for (size_t i = 0u; i < rubric.size(); ++i) {
    if (i + 2u < rubric.size() &&
        static_cast<unsigned char>(rubric[i]) == 0xE2 &&
        static_cast<unsigned char>(rubric[i + 1u]) == 0x89) {
      const unsigned char b2 = static_cast<unsigned char>(rubric[i + 2u]);
      if (b2 == 0xA5) { norm_r += ">="; i += 2u; continue; }
      if (b2 == 0xA4) { norm_r += "<="; i += 2u; continue; }
    }
    norm_r.push_back(rubric[i]);
  }
  const std::string low = ascii_lower(norm_r);
  const size_t n = low.size();

  auto parse_num_and_unit_at = [&](size_t start_p, TypedQuantity& out_qty, size_t& out_end_p) -> bool {
    size_t p = start_p;
    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    bool lead_usd = false;
    if (p < n && low[p] == '$') { lead_usd = true; ++p; }
    const size_t num0 = p;
    if (p < n && (low[p] == '+' || low[p] == '-')) ++p;
    bool got_dig = false;
    while (p < n && (std::isdigit(static_cast<unsigned char>(low[p])) ||
                     low[p] == '.' || low[p] == ',')) {
      if (low[p] == ',' && !is_thousands_comma_at(low, p)) break;
      if (std::isdigit(static_cast<unsigned char>(low[p]))) got_dig = true;
      ++p;
    }
    if (!got_dig) return false;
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
    std::optional<UnitSpec> us = lead_usd ? lookup_unit("$") : lookup_unit(unit_sv);
    if (!us && (unit_sv == "percentage" || unit_sv == "basis")) {
      size_t p2 = p;
      while (p2 < n && (low[p2] == ' ' || low[p2] == '\t')) ++p2;
      const size_t u1 = p2;
      while (p2 < n && std::isalpha(static_cast<unsigned char>(low[p2]))) ++p2;
      const std::string two_w = std::string(unit_sv) + " " + std::string(low.substr(u1, p2 - u1));
      if (auto u2 = lookup_unit(two_w)) {
        us = u2;
        p = p2;
      }
    }
    if (!us) {
      if (unit_sv == "business" || unit_sv == "working") return false;
      if (unit_sv == "calendar" || unit_sv == "elapsed" || unit_sv == "full" ||
          unit_sv == "total" || unit_sv == "sample" || unit_sv == "matched" ||
          unit_sv == "consecutive") {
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
    out_qty = TypedQuantity{*qv, *us};
    out_end_p = p;
    return true;
  };

  auto extract_local_ctx = [&](size_t op_idx, size_t prev_end) -> std::string {
    size_t ctx0 = (op_idx > 64u) ? (op_idx - 64u) : 0u;
    if (const size_t last_nl = low.rfind('\n', op_idx > 0 ? op_idx - 1 : 0);
        last_nl != std::string::npos && last_nl + 1u > ctx0 && last_nl < op_idx) {
      ctx0 = last_nl + 1u;
    }
    if (prev_end > ctx0 && prev_end < op_idx) {
      const std::string local_seg =
          normalize_key_ident(std::string_view(low).substr(prev_end, op_idx - prev_end));
      bool has_subject_tok = false;
      for (const auto& tok : split_ident_tokens(local_seg)) {
        if (tok.size() >= 2u && tok != "and" && tok != "or" && tok != "but" &&
            tok != "to" && tok != "nor" && tok != "yet" && tok != "is" && tok != "be") {
          has_subject_tok = true;
          break;
        }
      }
      if (has_subject_tok) ctx0 = prev_end;
    }
    return normalize_key_ident(std::string_view(low).substr(ctx0, op_idx - ctx0));
  };

  struct PhraseOp { std::string_view phrase; CmpOp op; };
  static constexpr std::array<PhraseOp, 34> kPhrases = {{
      {">=", CmpOp::Ge}, {"<=", CmpOp::Le},
      {"at least ", CmpOp::Ge}, {"no less than ", CmpOp::Ge}, {"no fewer than ", CmpOp::Ge},
      {"minimum of ", CmpOp::Ge}, {"minimum ", CmpOp::Ge}, {"min of ", CmpOp::Ge},
      {"at most ", CmpOp::Le}, {"no more than ", CmpOp::Le}, {"maximum of ", CmpOp::Le},
      {"maximum ", CmpOp::Le}, {"max of ", CmpOp::Le}, {"capped at ", CmpOp::Le},
      {"within ", CmpOp::Le}, {"up to ", CmpOp::Le},
      {"exceeds ", CmpOp::Gt}, {"exceed ", CmpOp::Gt}, {"exceeding ", CmpOp::Gt},
      {"more than ", CmpOp::Gt}, {"over ", CmpOp::Gt}, {"above ", CmpOp::Gt},
      {"greater than ", CmpOp::Gt}, {"higher than ", CmpOp::Gt}, {"longer than ", CmpOp::Gt},
      {"beyond ", CmpOp::Gt}, {"breaches ", CmpOp::Gt}, {"rises above ", CmpOp::Gt},
      {"less than ", CmpOp::Lt}, {"under ", CmpOp::Lt}, {"below ", CmpOp::Lt},
      {"lower than ", CmpOp::Lt}, {"fewer than ", CmpOp::Lt}, {"shorter than ", CmpOp::Lt},
  }};

  size_t prev_thr_end = 0u;
  for (size_t i = 0; i < n; ++i) {
    // 1. Check `between <qty1> and <qty2>` band expression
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
            if (q1.unit.canonical.empty() && q2.unit.canonical.empty()) {
              infer_unit_from_rubric_context(ctx, q1);
              infer_unit_from_rubric_context(ctx, q2);
            }
            if (q1.unit.dim == q2.unit.dim) {
              out.push_back(RubricThreshold{CmpOp::Ge, q1, ctx});
              out.push_back(RubricThreshold{CmpOp::Le, q2, ctx});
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
    size_t after_op = i;
    for (const auto& po : kPhrases) {
      if (i + po.phrase.size() <= n &&
          std::string_view(low).substr(i, po.phrase.size()) == po.phrase) {
        if (std::isalpha(static_cast<unsigned char>(po.phrase.front())) &&
            i > 0 && std::isalnum(static_cast<unsigned char>(low[i - 1]))) {
          continue;
        }
        matched_op = po.op;
        after_op = i + po.phrase.size();
        break;
      }
    }
    if (!matched_op && (low[i] == '>' || low[i] == '<')) {
      matched_op = (low[i] == '>') ? CmpOp::Gt : CmpOp::Lt;
      after_op = i + 1;
    }
    if (matched_op) {
      TypedQuantity tq{};
      size_t end_p = 0u;
      if (parse_num_and_unit_at(after_op, tq, end_p)) {
        std::string ctx = extract_local_ctx(i, prev_thr_end);
        infer_unit_from_rubric_context(ctx, tq);
        out.push_back(RubricThreshold{*matched_op, std::move(tq), std::move(ctx)});
        prev_thr_end = end_p;
        i = (end_p > i) ? (end_p - 1u) : i;
        continue;
      }
    }

    // 3. Post-number comparator phrases: `<qty> or more`, `<qty> or higher`, `<qty> or less`, `<qty>+`
    if ((std::isdigit(static_cast<unsigned char>(low[i])) || low[i] == '$') &&
        (i == 0u || !std::isalnum(static_cast<unsigned char>(low[i - 1u])))) {
      TypedQuantity tq{};
      size_t end_p = 0u;
      if (parse_num_and_unit_at(i, tq, end_p) && !tq.unit.canonical.empty()) {
        std::optional<CmpOp> post_op;
        size_t post_end = end_p;
        if (end_p < n && low[end_p] == '+' &&
            (end_p + 1u >= n || !std::isalnum(static_cast<unsigned char>(low[end_p + 1u])))) {
          post_op = CmpOp::Ge;
          post_end = end_p + 1u;
        } else {
          size_t q = end_p;
          while (q < n && (low[q] == ' ' || low[q] == '\t')) ++q;
          static constexpr std::array<PhraseOp, 12> kPostPhrases = {{
              {"or more", CmpOp::Ge}, {"or higher", CmpOp::Ge}, {"or greater", CmpOp::Ge},
              {"or above", CmpOp::Ge}, {"or longer", CmpOp::Ge}, {"minimum", CmpOp::Ge},
              {"or less", CmpOp::Le}, {"or lower", CmpOp::Le}, {"or fewer", CmpOp::Le},
              {"or below", CmpOp::Le}, {"or shorter", CmpOp::Le}, {"maximum", CmpOp::Le},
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
          out.push_back(RubricThreshold{*post_op, std::move(tq), std::move(ctx)});
          prev_thr_end = post_end;
          i = (post_end > i) ? (post_end - 1u) : i;
        }
      }
    }
  }
  return out;
}

[[nodiscard]] inline bool has_increase_word(std::string_view ident) noexcept {
  for (const auto& t : split_ident_tokens(ident)) {
    if (t == "increase" || t == "increases" || t == "increased" || t == "regression" ||
        t == "regresses" || t == "regressed" || t == "spike" || t == "spikes" ||
        t == "rise" || t == "rises" || t == "rose" || t == "climb" || t == "climbs" ||
        t == "gain" || t == "gains" || t == "jump" || t == "jumps") {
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
        t == "reduction" || t == "degradation") {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool is_synthesized_drop_key(std::string_view mk) noexcept {
  return mk.ends_with("_drop") || mk.ends_with("_drop_pp") || mk.ends_with("_drop_pct") ||
         mk.ends_with("_relative_drop_pct") || mk.ends_with("_rate_drop_pp");
}

[[nodiscard]] inline bool has_delta_semantics(std::string_view ident) noexcept {
  if (is_synthesized_drop_key(ident) || has_increase_word(ident) || has_drop_word(ident)) {
    return true;
  }
  for (const auto& t : split_ident_tokens(ident)) {
    if (t == "delta" || t == "diff" || t == "change" || t == "shift") {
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
  if (tok == "soak" || tok == "soaked" || tok == "soaking") return "soak";
  if (tok == "bake" || tok == "baked" || tok == "baking") return "bake";
  if (tok == "dur" || tok == "duration") return "duration";
  if (tok == "mem" || tok == "memory") return "memory";
  if (tok == "util" || tok == "utilization") return "utilization";
  if (tok == "avail" || tok == "availability") return "availability";
  if (tok == "conv" || tok == "conversion") return "conversion";
  if (tok == "deliver" || tok == "delivered" || tok == "delivery") return "delivery";
  if (tok == "purchase" || tok == "purchased") return "purchase";
  if (tok.size() >= 4u && tok.back() == 's' && tok != "days" && tok != "bps" &&
      tok != "hrs" && tok != "mins" && tok != "secs" && tok != "qps" && tok != "rps") {
    return std::string(tok.substr(0u, tok.size() - 1u));
  }
  return std::string(tok);
}

// Generic measure-head nouns that MUST NOT count as standalone domain-specific subject grounding
// (e.g. `retry_count` must NEVER bind to `affected_user_count` merely on `"count"`!).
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
         stem == "elapsed" || stem == "ratio" || stem == "relative";
}

// Mutually-exclusive qualifier families: if BOTH metric_key and rubric context explicitly name
// members of a qualifier family (e.g. `p95` vs `p99`, `4xx` vs `5xx`, `cpu` vs `memory`),
// they MUST match or binding is strictly vetoed!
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
    std::string_view metric_key, const UnitSpec& m_unit, const RubricThreshold& rt) {
  if (m_unit.dim != rt.threshold.unit.dim) return {};

  const auto r_raw_toks = split_ident_tokens(rt.context_words);
  std::set<std::string> r_stems;
  std::set<std::string> r_near_stems;
  for (size_t i = 0u; i < r_raw_toks.size(); ++i) {
    const std::string st = canonical_metric_token(r_raw_toks[i]);
    if (st.size() >= 2u) {
      r_stems.insert(st);
      if (i + 4u >= r_raw_toks.size()) r_near_stems.insert(st);
    }
  }

  const auto m_raw_toks = split_ident_tokens(metric_key);
  std::set<std::string> m_stems;
  for (const auto& mt : m_raw_toks) {
    const std::string st = canonical_metric_token(mt);
    if (st.size() >= 2u) m_stems.insert(st);
  }

  // Veto conflicting percentile / HTTP status / resource qualifiers (`p95` != `p99`, `4xx` != `5xx`)!
  if (has_conflicting_qualifier_family(m_stems, r_stems)) return {};

  // Unsigned drop/decrease polarity + delta vs level + bidirectional relative-rate disambiguation:
  const bool metric_is_synth_drop = is_synthesized_drop_key(metric_key);
  const bool rubric_wants_unsigned_drop =
      has_drop_word(rt.context_words) && !has_increase_word(rt.context_words) &&
      (rt.threshold.value > ExactRational(0));
  if (metric_is_synth_drop && !rubric_wants_unsigned_drop) return {};

  if (m_unit.dim != UnitDim::Multiplier) {
    const bool rubric_wants_delta =
        (rt.threshold.unit.canonical == "pp") || has_delta_semantics(rt.context_words);
    const bool metric_is_delta =
        (m_unit.canonical == "pp") || metric_key.ends_with("_pp") || has_delta_semantics(metric_key);
    if (rubric_wants_delta != metric_is_delta) return {};

    const bool metric_is_rel_rate =
        metric_key.ends_with("_relative_pct_change") || metric_key.ends_with("_relative_drop_pct");
    const bool rubric_says_relative = r_stems.contains("relative");
    if (metric_is_rel_rate && !rubric_says_relative) return {};
    if (rubric_says_relative && rt.threshold.unit.canonical == "%" &&
        (m_unit.canonical == "pp" || metric_key.ends_with("_delta_pp") ||
         metric_key.ends_with("_drop_pp"))) {
      return {};
    }
  }

  // Cohort-role alignment (`baseline` reference vs `canary`/active candidate):
  std::string_view m_arm_role{};
  if (m_raw_toks.size() >= 2u) {
    m_arm_role = canonicalize_arm_token(m_raw_toks.front());
    if (m_arm_role.empty()) m_arm_role = canonicalize_arm_token(m_raw_toks.back());
  }
  bool r_mentions_baseline = false;
  bool r_mentions_canary = false;
  for (const auto& rt_tok : r_raw_toks) {
    const auto ca = canonicalize_arm_token(rt_tok);
    if (ca == "baseline") r_mentions_baseline = true;
    else if (ca == "canary") r_mentions_canary = true;
  }
  if (!m_arm_role.empty()) {
    if (r_mentions_baseline && !r_mentions_canary && m_arm_role == "canary") return {};
    if (r_mentions_canary && !r_mentions_baseline && m_arm_role == "baseline") return {};
  }

  BesicovitchBindingFeatures f;
  f.c_unit = (m_unit.canonical == rt.threshold.unit.canonical) ? 2 : 1;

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
    ++f.c_mod;  // strictly prefer unsigned positive drop over signed negative delta!
  }
  if (!r_mentions_baseline && !r_mentions_canary && m_arm_role != "baseline") {
    // Unqualified level threshold ("error rate > 0.50%") evaluates the active/candidate arm
    // rather than historical baseline when both arms are present in state.
    ++f.c_mod;
  } else if (r_mentions_baseline && !r_mentions_canary && m_arm_role == "baseline") {
    ++f.c_mod;
  } else if (r_mentions_canary && !r_mentions_baseline && m_arm_role == "canary") {
    ++f.c_mod;
  }

  // Synonym bridge: `soak_duration` / `bake_duration` <-> `soaked` / `soak_time` / `baking_window`
  if (f.c_domain_specific == 0 && m_unit.dim == UnitDim::Time) {
    if ((m_stems.contains("soak") || m_stems.contains("bake")) &&
        (r_stems.contains("soak") || r_stems.contains("bake"))) {
      f.c_domain_specific = 1;
      f.c_prox = 1;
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

struct AutoLedgerOptions {
  bool include_clause_ledger = true;
  bool include_worked_example_diff = true;
  size_t max_worked_example_shots = 2u;
  size_t max_worked_diff_items = 8u;
  size_t max_string_diff_chars = 32u;
  size_t max_boolean_flags = 10u;
  size_t max_appendix_chars = 900u;
};

struct AutoLedgerSummary {
  bool applied = false;
  size_t predicates_true = 0;
  size_t predicates_false = 0;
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
  const ExtractedStateFacts tgt = extract_state_facts(target_state);
  if (tgt.quantities.empty() && tgt.booleans.empty() &&
      tgt.timestamps.empty() && example_states.empty()) {
    return res;
  }

  struct BoundClause {
    std::string metric;
    CmpOp op;
    TypedQuantity obs_in_thr_unit;
    TypedQuantity thr;
    TypedQuantity signed_margin;
    bool holds;
    int c_domain_specific;
  };
  std::vector<BoundClause> evaluated;
  if (opts.include_clause_ledger) {
    std::string neutral_rubric(ask);
    for (const auto& [_, desc] : options) {
      neutral_rubric.push_back('\n');
      neutral_rubric.append(desc);
    }
    const auto thresholds = extract_rubric_thresholds(neutral_rubric);

    std::set<std::string> dedup;
    for (const auto& rt : thresholds) {
      std::string best_metric;
      BesicovitchBindingFeatures best_feat{};
      double best_score = -1.0;
      BesicovitchBindingFeatures runner_feat{};
      double runner_score = -1.0;

      for (const auto& [mk, mq] : tgt.quantities) {
        const auto feat = compute_besicovitch_binding(mk, mq.unit, rt);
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
      const auto& obs_q = tgt.quantities.at(best_metric);
      const bool is_calendar_scale_threshold =
          (rt.threshold.unit.dim == UnitDim::Time) &&
          (rt.threshold.unit.to_base >= ExactRational(3600, 1)) &&
          (rt.context_words.find("latency") == std::string::npos) &&
          (rt.context_words.find("p99") == std::string::npos) &&
          (rt.context_words.find("p95") == std::string::npos);
      const bool allow_unambiguous_two_date_span =
          (tgt.timestamps.size() == 2u) &&
          (best_metric == "elapsed_days" || best_metric == "elapsed_time") &&
          is_calendar_scale_threshold;
      std::string runner_metric;
      for (const auto& [mk, mq] : tgt.quantities) {
        if (mk == best_metric) continue;
        const auto feat = compute_besicovitch_binding(mk, mq.unit, rt);
        if (std::abs(feat.irrational_score() - runner_score) <= 1e-12 && feat == runner_feat) {
          runner_metric = mk;
          break;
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
      // Exact generic-only identifier match (e.g. `metric_val: 50 ms`, `window_min: 20` <-> `window < 30 min`):
      const bool exact_unqualified_generic_key_match =
          (best_feat.m_specific_total == 0) &&
          (best_feat.m_generic_total >= 1) &&
          (best_feat.c_domain_generic == best_feat.m_generic_total) &&
          (best_feat.m_generic_total >= 2 ||
           (obs_q.unit.dim != UnitDim::Scalar && r_specific_count == 0u));
      // Exact structural-modifier time/rate identifier match (e.g. `canary_minutes < 30`, `elapsed_min < 30 min`):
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
          const auto& run_q = tgt.quantities.at(runner_metric);
          const auto al1 = obs_q.convert_to(rt.threshold.unit);
          const auto al2 = run_q.convert_to(rt.threshold.unit);
          if (al1 && al2 && al1->value == al2->value) unanimous_same_value = true;
        }
        if (!unanimous_same_value) continue;
      }

      // Pareto-Lock Guard B: Unitless generic-only Scalar metrics require >= 2 matched tokens
      // (`metric_val`), whereas concrete specific domain nouns (`requests < 1000`, `c_domain_specific >= 1`)
      // bind cleanly when domain-grounded!
      if (obs_q.unit.dim == UnitDim::Scalar && obs_q.unit.canonical.empty() &&
          rt.threshold.unit.canonical.empty() &&
          best_feat.c_domain_specific < 1 && best_feat.c_domain_generic < 2) {
        continue;
      }

      const auto aligned = obs_q.convert_to(rt.threshold.unit);
      if (!aligned) continue;

      const ExactInterval128 cert_iv(aligned->value);
      const CertVerdict verdict = cert_iv.eval_certified(rt.op, rt.threshold.value);
      if (verdict == CertVerdict::Indeterminate) continue;

      const std::string sig = best_metric + "|" + cmp_op_str(rt.op) + "|" + rt.threshold.render();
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
          best_feat.c_domain_specific});
    }

    // Dynamic in-state homologous `(observed, limit/threshold/min/max/slo)` pair evaluation:
    const std::string low_rubric = ascii_lower(neutral_rubric);
    const bool rubric_mentions_dynamic_bounds =
        !evaluated.empty() ||
        low_rubric.find("threshold") != std::string::npos ||
        low_rubric.find("limit") != std::string::npos ||
        low_rubric.find("slo") != std::string::npos ||
        low_rubric.find("budget") != std::string::npos ||
        low_rubric.find("ceiling") != std::string::npos ||
        low_rubric.find("minimum") != std::string::npos ||
        low_rubric.find("maximum") != std::string::npos;
    if (rubric_mentions_dynamic_bounds) {
      struct BoundAffix { std::string_view pfx; std::string_view sfx; CmpOp breach_op; };
      static constexpr std::array<BoundAffix, 12> kBoundAffixes = {{
          {"max_", "", CmpOp::Gt}, {"maximum_", "", CmpOp::Gt},
          {"", "_max", CmpOp::Gt}, {"", "_maximum", CmpOp::Gt},
          {"", "_threshold", CmpOp::Gt}, {"threshold_", "", CmpOp::Gt},
          {"", "_limit", CmpOp::Gt}, {"limit_", "", CmpOp::Gt},
          {"", "_slo", CmpOp::Gt}, {"slo_", "", CmpOp::Gt},
          {"min_", "", CmpOp::Lt}, {"minimum_", "", CmpOp::Lt},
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
            const ExactInterval128 cert_iv(aligned->value);
            const CertVerdict verdict = cert_iv.eval_certified(ba.breach_op, bq.value);
            if (verdict == CertVerdict::Indeterminate) continue;
            const std::string sig = ok + "|" + cmp_op_str(ba.breach_op) + "|" + bq.render();
            if (!dedup.insert(sig).second) break;
            const ExactRational mv = aligned->value - bq.value;
            evaluated.push_back(BoundClause{
                ok, ba.breach_op, *aligned, bq,
                TypedQuantity{mv.valid ? mv : ExactRational(0), bq.unit},
                verdict == CertVerdict::True, 1});
            break;
          }
        }
      }
    }
  }

  // Pareto-Lock Activation Contract:
  // Zero mutation (`applied = false`) if no certified quantitative threshold bound!
  if (evaluated.empty()) {
    return res;
  }

  std::sort(evaluated.begin(), evaluated.end(), [](const BoundClause& a, const BoundClause& b) {
    if (a.metric != b.metric) return a.metric < b.metric;
    const int c = a.thr.in_base().cmp(b.thr.in_base());
    if (c != 0) return c < 0;
    return static_cast<uint8_t>(a.op) < static_cast<uint8_t>(b.op);
  });

  std::ostringstream oss;
  bool wrote_any = false;

  oss << "\n[Verified Factual Ledger — exact rational math, no option labels]:\n";
  wrote_any = true;
  std::map<std::string, std::vector<const BoundClause*>> by_metric;
  for (const auto& bc : evaluated) {
    by_metric[bc.metric].push_back(&bc);
    if (bc.holds) ++res.predicates_true;
    else ++res.predicates_false;
    const std::string m_sign = (bc.signed_margin.value >= ExactRational(0)) ? "+" : "";
    oss << "- " << bc.metric << " (" << bc.obs_in_thr_unit.render() << ") "
        << cmp_op_str(bc.op) << " " << bc.thr.render() << ": "
        << (bc.holds ? "TRUE" : "FALSE")
        << " [margin: " << m_sign << bc.signed_margin.render() << "]\n";
  }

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
  if (opts.max_appendix_chars > 0u && out_s.size() > opts.max_appendix_chars) {
    size_t cut = out_s.rfind('\n', opts.max_appendix_chars);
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
