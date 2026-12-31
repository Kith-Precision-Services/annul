// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — v2 Certified 128-Bit Interval, Buckingham-Pi & Besicovitch-Irrational
// Zero-Token Determinists for Tetractys v4 (Dory 2.0):
//
//   1. Overflow-Free ExactRational (__int128 gcd-normalized p/q with Euclid continued-fraction
//      zero-overflow 256-bit-equivalent comparison) + ExactInterval128 ([lo, hi] outward-rounded
//      rigorous interval certificates with 3-valued CertVerdict::True / False / Indeterminate,
//      cf. Alpoge-Buckmaster Nov 2026 128-bit interval certificate verification).
//   2. Dimensional Unit & Buckingham-Pi Normalizer:
//      Scalar, Ratio (%/pp/bps), Time (ms..weeks), Bytes (B..TB), Currency ($/cents), and
//      Buckingham-Pi Magnification Multipliers (`UnitDim::Multiplier`, canonical `"x"`, e.g. `2.5x`).
//   3. Besicovitch Q(sqrt(2), sqrt(3), sqrt(5)) Irrational Linear-Form Metric Binding:
//      Injective map Z_{\ge 0}^4 -> R over Q-linearly independent algebraic irrationals
//      {phi^-2, sqrt(2), sqrt(3), sqrt(6)-1} eliminating accidental integer-score collisions
//      while failing closed on true semantic ties (identical feature vectors).
//   4. Track A/B/D Determinist Ledgers:
//      Homologous baseline-vs-current deltas, pp rate deltas, Buckingham-Pi `*_ratio_x`,
//      exact signed threshold boundary margins, complete interior partition intervals `[t_i, t_{i+1})`,
//      Howard Hinnant proleptic Gregorian civil-calendar spans, Worked-Example -> Target structural
//      deltas, and order-invariant pre-state causal focus headers (100% label-free, fail-closed).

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
  bool valid = true;  // false ONLY if an arithmetic step overflowed 128-bit signed range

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

  // Euclid continued-fraction exact comparison on positive rationals a/b vs c/d (a,b,c,d > 0):
  // ZERO multiplications — mathematically immune to __int128 cross-multiply overflow!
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
      // 1 / (r1/b) = b/r1 and 1 / (r2/d) = d/r2 -> inequality reverses!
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
    // Both strictly negative: -|a|/b vs -|c|/d -> reverse of |a|/b vs |c|/d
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

    // Overflow-safe integer + fractional extraction: whole = anum / den, rem = anum % den!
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

// Rigorous 128-Bit Interval Enclosure [lo, hi] (lo <= x_true <= hi).
// Exact point rationals satisfy lo == hi; outward-rounded bounds fail closed to Indeterminate
// whenever a strict threshold falls inside (lo, hi)!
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

  // Outward-rounded decimal interval enclosure at 10^-scale resolution (guaranteed lo <= x <= hi)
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
  if (u.empty() || u == "count" || u == "items" || u == "requests" || u == "reqs" ||
      u == "errors" || u == "events" || u == "samples" || u == "users" || u == "hosts") {
    return UnitSpec{UnitDim::Scalar, ExactRational(1, 1), u.empty() ? "" : u};
  }
  if (u == "%" || u == "pct" || u == "percent") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "%"};
  }
  if (u == "pp" || u == "percentage_points" || u == "pct_pts") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 1), "pp"};
  }
  if (u == "bps") {
    return UnitSpec{UnitDim::Ratio, ExactRational(1, 100), "bps"};
  }
  if (u == "x" || u == "times" || u == "fold") {
    return UnitSpec{UnitDim::Multiplier, ExactRational(1, 1), "x"};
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
// 3. Howard Hinnant Exact Civil-Calendar & ISO-8601 Timestamp Math (Track B)
// ---------------------------------------------------------------------------

[[nodiscard]] inline constexpr int64_t days_from_civil(int32_t y, uint32_t m, uint32_t d) noexcept {
  y -= (m <= 2);
  const int32_t era = (y >= 0 ? y : y - 399) / 400;
  const uint32_t yoe = static_cast<uint32_t>(y - era * 400);
  const uint32_t doy = (153u * (m + (m > 2 ? static_cast<uint32_t>(-3) : 9u)) + 2u) / 5u + d - 1u;
  const uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return static_cast<int64_t>(era) * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

// Exact inverse bijection civil_from_days (verifies proleptic Gregorian round-trip isomorphism).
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
// 4. Schema-Agnostic Fact, Buckingham-Pi Ratio, & Rubric Inequality Extractor
// ---------------------------------------------------------------------------

struct ExtractedStateFacts {
  std::map<std::string, TypedQuantity> quantities;
  std::map<std::string, bool> booleans;
  std::map<std::string, std::string> strings;
  std::vector<ParsedTimestamp> timestamps;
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

[[nodiscard]] inline std::optional<TypedQuantity> try_parse_quantity_value(std::string_view raw) {
  std::string s = trim_ws(raw);
  while (!s.empty() && (s.back() == ',' || s.back() == ';')) s.pop_back();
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
    if (std::isdigit(static_cast<unsigned char>(s[i]))) got_dig = true;
    ++i;
  }
  if (!got_dig) return std::nullopt;
  const std::string_view num_sv = std::string_view(s).substr(lead_usd && s[0] == '$' ? 1 : 0,
                                                              i - (lead_usd && s[0] == '$' ? 1 : 0));
  const auto qv = ExactRational::parse_decimal(num_sv);
  if (!qv) return std::nullopt;

  const std::string unit_tail = trim_ws(std::string_view(s).substr(i));
  if (lead_usd && unit_tail.empty()) {
    return TypedQuantity{*qv, *lookup_unit("$")};
  }
  const auto us = lookup_unit(unit_tail);
  if (!us) return std::nullopt;
  return TypedQuantity{*qv, *us};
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

[[nodiscard]] inline bool is_homologous_arm_token(std::string_view tok) noexcept {
  return tok == "baseline" || tok == "canary" || tok == "current" ||
         tok == "control" || tok == "treatment" || tok == "prev" ||
         tok == "before" || tok == "after";
}

inline void infer_unit_from_key_suffix(std::string_view key, TypedQuantity& qty) {
  if (!qty.unit.canonical.empty()) return;
  if (key.size() > 3u && key.ends_with("_ms")) qty.unit = *lookup_unit("ms");
  else if (key.size() > 2u && key.ends_with("_s")) qty.unit = *lookup_unit("s");
  else if (key.size() > 4u && (key.ends_with("_sec") || key.ends_with("_secs"))) qty.unit = *lookup_unit("s");
  else if ((key.size() > 4u && (key.ends_with("_min") || key.ends_with("_mins") || key.ends_with("_minutes"))) ||
           key.starts_with("minutes_")) {
    qty.unit = *lookup_unit("min");
  } else if ((key.size() > 3u && (key.ends_with("_hr") || key.ends_with("_hrs") || key.ends_with("_hours"))) ||
             key.starts_with("hours_")) {
    qty.unit = *lookup_unit("h");
  } else if ((key.size() > 5u && key.ends_with("_days")) || key.starts_with("days_")) {
    qty.unit = *lookup_unit("days");
  } else if ((key.size() > 6u && key.ends_with("_weeks")) || key.starts_with("weeks_")) {
    qty.unit = *lookup_unit("weeks");
  } else if (key.size() > 4u && (key.ends_with("_pct") || key.ends_with("_rate_pct"))) {
    qty.unit = *lookup_unit("%");
  } else if (key.size() > 4u && key.ends_with("_bps")) {
    qty.unit = *lookup_unit("bps");
  } else if ((key.size() > 4u && (key.ends_with("_usd") || key.ends_with("_dollars"))) ||
             key.starts_with("usd_")) {
    qty.unit = *lookup_unit("$");
  } else if (key.size() > 2u && key.ends_with("_x")) {
    qty.unit = *lookup_unit("x");
  }
}

// Extracts an optional `<arm> [=:]? <qty>` clause (e.g. "baseline 140" or "canary 272 ms").
[[nodiscard]] inline std::optional<std::pair<std::string, TypedQuantity>>
try_parse_arm_prefixed_quantity(std::string_view clause) {
  std::string s = trim_ws(clause);
  while (!s.empty() && (s.back() == ',' || s.back() == ';')) s.pop_back();
  s = trim_ws(s);
  if (s.empty()) return std::nullopt;

  size_t p = 0u;
  while (p < s.size() && std::isalpha(static_cast<unsigned char>(s[p]))) ++p;
  if (p == 0u) return std::nullopt;
  const std::string arm = ascii_lower(std::string_view(s).substr(0u, p));
  if (!is_homologous_arm_token(arm)) return std::nullopt;

  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == ':' || s[p] == '=')) ++p;
  if (p >= s.size()) return std::nullopt;
  auto qty = try_parse_quantity_value(std::string_view(s).substr(p));
  if (!qty) return std::nullopt;
  return std::make_pair(arm, *qty);
}

// Parses inline multi-arm comparison values such as:
//   "baseline 140, canary 215" or "baseline 0.25 s, canary 272 ms"
[[nodiscard]] inline bool try_extract_inline_arm_quantities(
    std::string_view metric_key,
    std::string_view raw_v,
    std::map<std::string, TypedQuantity>& out_quantities) {
  std::vector<std::pair<std::string, TypedQuantity>> parsed;
  size_t i = 0u;
  while (i < raw_v.size()) {
    size_t j = i;
    while (j < raw_v.size()) {
      if ((raw_v[j] == ',' || raw_v[j] == ';') && !is_thousands_comma_at(raw_v, j)) {
        break;
      }
      ++j;
    }
    const std::string_view part = raw_v.substr(i, j - i);
    const auto aq = try_parse_arm_prefixed_quantity(part);
    if (!aq) return false;
    parsed.push_back(*aq);
    i = j + 1u;
  }
  if (parsed.empty()) return false;
  for (auto& [arm, q] : parsed) {
    const std::string full_k = arm + "_" + std::string(metric_key);
    if (full_k.size() <= 64u) {
      infer_unit_from_key_suffix(full_k, q);
      out_quantities[full_k] = q;
    }
  }
  return true;
}

// Strips an embedded parenthesized sample/window count qualifier from a metric header, e.g.:
//   "Matched-window errors (50,000 requests each)" -> "Matched-window errors"
// and records `window_requests = 50000` when the parenthesized quantity carries a request/sample unit.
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
  for (std::string_view tail : {" each", " per arm", " per group", " per side", " per bucket", " apiece"}) {
    if (low_in.size() > tail.size() && low_in.ends_with(tail)) {
      inside.resize(inside.size() - tail.size());
      inside = trim_ws(inside);
      break;
    }
  }
  if (auto q = try_parse_quantity_value(inside)) {
    const std::string_view u = q->unit.canonical;
    if ((u == "requests" || u == "reqs" || u == "samples" || u == "events" || u == "users") &&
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

[[nodiscard]] inline std::string unwrap_single_json_prose_envelope(std::string_view state) {
  const std::string t = trim_ws(state);
  if (t.size() < 12u || t.front() != '{' || t.back() != '}') return {};
  size_t k0 = t.find('"');
  if (k0 == std::string::npos) return {};
  size_t k1 = t.find('"', k0 + 1u);
  if (k1 == std::string::npos) return {};
  const std::string key = ascii_lower(std::string_view(t).substr(k0 + 1u, k1 - k0 - 1u));
  if (key != "context" && key != "record" && key != "facts" && key != "text") return {};
  size_t colon = t.find(':', k1 + 1u);
  if (colon == std::string::npos) return {};
  size_t v0 = colon + 1u;
  while (v0 < t.size() && (t[v0] == ' ' || t[v0] == '\t' || t[v0] == '\n' || t[v0] == '\r')) ++v0;
  if (v0 >= t.size() || t[v0] != '"') return {};
  std::string inner;
  inner.reserve(t.size());
  size_t i = v0 + 1u;
  bool closed = false;
  for (; i < t.size(); ++i) {
    if (t[i] == '\\' && i + 1u < t.size()) {
      const char nxt = t[++i];
      if (nxt == 'n') inner.push_back('\n');
      else if (nxt == 'r') inner.push_back('\n');
      else if (nxt == 't') inner.push_back(' ');
      else inner.push_back(nxt);
    } else if (t[i] == '"') {
      closed = true;
      ++i;
      break;
    } else {
      inner.push_back(t[i]);
    }
  }
  if (!closed) return {};
  while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
  if (i + 1u != t.size() || t[i] != '}') return {};
  if (inner.find('\n') == std::string::npos && inner.find(':') == std::string::npos) return {};
  return inner;
}

[[nodiscard]] inline ExtractedStateFacts extract_state_facts(std::string_view state) {
  ExtractedStateFacts out;
  const std::string unwrapped_buf = unwrap_single_json_prose_envelope(state);
  if (!unwrapped_buf.empty()) state = unwrapped_buf;

  // Smart comma & delimiter normalizer (Palomar v2.1):
  //   1. Never splits thousands-grouped numbers (`50,000`, `$1,250.00`),
  //   2. Never splits commas inside `(...)` or `[...]`,
  //   3. Splits top-level commas ONLY when the following clause up to the next top-level
  //      delimiter contains an unquoted `:` or `=` (keeping inline values like
  //      `baseline 140, canary 215` intact on one key-value line!).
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
      // Mark synthetic comma-split newlines with a trailing '\r' marker so bare arm continuations
      // like "p99 latency: baseline=250ms, canary=272ms" can inherit the inline metric stem!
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
    if (seg.empty()) continue;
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
    if (!indented && !from_comma_split) yaml_section.clear();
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
    if (sep == std::string::npos || sep == 0) continue;

    std::string raw_k = trim_ws(std::string_view(seg).substr(0, sep));
    std::string raw_v = trim_ws(std::string_view(seg).substr(sep + 1));
    if (raw_k.size() >= 2 && raw_k.front() == '"' && raw_k.back() == '"') {
      raw_k = raw_k.substr(1, raw_k.size() - 2);
    }
    if (raw_v.size() >= 2 && raw_v.front() == '"' && raw_v.back() == '"') {
      raw_v = raw_v.substr(1, raw_v.size() - 2);
    }
    raw_k = extract_parenthesized_window_qualifier(raw_k, out.quantities);
    const std::string base_key = normalize_key_ident(raw_k);
    if (base_key.empty() || base_key.size() > 64u) continue;
    if (raw_v.empty()) {
      pending_section = base_key;
      yaml_section = base_key;
      continue;
    }
    pending_section.clear();
    std::string active_pfx;
    for (auto it = brace_sections.rbegin(); it != brace_sections.rend(); ++it) {
      if (!it->empty()) { active_pfx = *it; break; }
    }
    if (active_pfx.empty() && indented && !yaml_section.empty()) {
      active_pfx = yaml_section;
    }
    std::string key =
        (!active_pfx.empty() && !base_key.starts_with(active_pfx + "_"))
            ? (active_pfx + "_" + base_key)
            : base_key;
    if (from_comma_split && !inline_arm_metric.empty() && is_homologous_arm_token(base_key) &&
        active_pfx.empty()) {
      key = base_key + "_" + inline_arm_metric;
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

    if (!is_homologous_arm_token(base_key) &&
        try_extract_inline_arm_quantities(key, raw_v, out.quantities)) {
      inline_arm_metric = key;
      continue;
    }

    if (auto qty = try_parse_quantity_value(raw_v)) {
      infer_unit_from_key_suffix(key, *qty);
      out.quantities[key] = *qty;
      continue;
    }

    if (raw_v.size() <= 80u) {
      out.strings[key] = raw_v;
    }
  }

  // Synthesize elapsed civil-calendar spans across ordered timestamp pairs (Track B):
  //   - Exact 2-timestamp state (`timestamps.size() == 2u`): unambiguous span -> `elapsed_days`
  //   - Multi-timestamp state (`timestamps.size() >= 3u`, e.g. member_since + order_date +
  //     delivery_date + request_date): NEVER collapse `max - min` into generic `elapsed_days`;
  //     instead synthesize anchor-qualified `<anchor>_elapsed_days` against the latest event date
  //     so rubric clauses ("within 30 days of delivery") bind only to the named anchor!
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

  // Synthesize homologous deltas, pp rate deltas, AND Buckingham-Pi dimensionless magnification ratios!
  struct PrefixPair { std::string_view base_p; std::string_view cur_p; };
  static constexpr std::array<PrefixPair, 5> kPairs = {{
      {"baseline_", "canary_"},
      {"baseline_", "current_"},
      {"control_", "treatment_"},
      {"prev_", "current_"},
      {"before_", "after_"},
  }};

  auto find_denom = [&](std::string_view pfx) -> std::optional<ExactRational> {
    for (std::string_view stem : {"requests", "reqs", "samples", "total", "events", "traffic"}) {
      const std::string k1 = std::string(pfx) + std::string(stem);
      if (auto it = out.quantities.find(k1); it != out.quantities.end() &&
          it->second.unit.dim == UnitDim::Scalar && it->second.value > ExactRational(0)) {
        return it->second.value;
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
  for (const auto& [bp, cp] : kPairs) {
    for (const auto& [k, base_q] : out.quantities) {
      if (!k.starts_with(bp)) continue;
      const std::string stem = k.substr(bp.size());
      const std::string ck = std::string(cp) + stem;
      auto cit = out.quantities.find(ck);
      if (cit == out.quantities.end()) continue;
      const auto cur_aligned = cit->second.convert_to(base_q.unit);
      if (!cur_aligned) continue;

      const ExactRational diff = cur_aligned->value - base_q.value;
      if (diff.valid) {
        synth.emplace_back(stem + "_delta", TypedQuantity{diff, base_q.unit});
      }
      if (base_q.unit.dim == UnitDim::Ratio) {
        const auto base_pp = base_q.convert_to(*lookup_unit("pp"));
        const auto cur_pp = cit->second.convert_to(*lookup_unit("pp"));
        if (base_pp && cur_pp && (cur_pp->value - base_pp->value).valid) {
          synth.emplace_back(stem + "_delta_pp",
                             TypedQuantity{cur_pp->value - base_pp->value, *lookup_unit("pp")});
        }
      }
      // Buckingham-Pi dimensionless magnification factor M = x_cur / x_base (in "x") & % change
      if (base_q.value > ExactRational(0)) {
        const ExactRational mag_x = cur_aligned->value / base_q.value;
        if (mag_x.valid) {
          synth.emplace_back(stem + "_ratio_x", TypedQuantity{mag_x, *lookup_unit("x")});
        }
        if (base_q.unit.dim != UnitDim::Ratio) {
          const ExactRational rel_pct = (diff * ExactRational(100)) / base_q.value;
          if (rel_pct.valid) {
            synth.emplace_back(stem + "_pct_change", TypedQuantity{rel_pct, *lookup_unit("%")});
          }
        }
      }
      if (base_q.unit.dim == UnitDim::Scalar &&
          (stem.find("error") != std::string::npos || stem.find("fail") != std::string::npos ||
           stem.find("timeout") != std::string::npos || stem.find("drop") != std::string::npos)) {
        const auto db = find_denom(bp);
        const auto dc = find_denom(cp);
        if (db && dc) {
          const ExactRational rb = (base_q.value * ExactRational(100)) / *db;
          const ExactRational rc = (cit->second.value * ExactRational(100)) / *dc;
          if (rb.valid && rc.valid) {
            synth.emplace_back(std::string(bp) + stem + "_rate", TypedQuantity{rb, *lookup_unit("%")});
            synth.emplace_back(std::string(cp) + stem + "_rate", TypedQuantity{rc, *lookup_unit("%")});
            synth.emplace_back(stem + "_rate_delta_pp", TypedQuantity{rc - rb, *lookup_unit("pp")});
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
  }
  for (auto& [sk, sq] : synth) {
    out.quantities.try_emplace(sk, sq);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 5. Besicovitch Irrational Linear-Form Rubric Binding & Certified Clause Ledger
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
  std::string context_words;  // local lowercased words preceding threshold (NEVER option letters!)
};

[[nodiscard]] inline std::vector<RubricThreshold> extract_rubric_thresholds(std::string_view rubric) {
  std::vector<RubricThreshold> out;
  const std::string low = ascii_lower(rubric);
  const size_t n = low.size();

  struct PhraseOp { std::string_view phrase; CmpOp op; };
  static constexpr std::array<PhraseOp, 14> kPhrases = {{
      {">=", CmpOp::Ge}, {"<=", CmpOp::Le},
      {"at least ", CmpOp::Ge}, {"no less than ", CmpOp::Ge},
      {"at most ", CmpOp::Le}, {"no more than ", CmpOp::Le}, {"within ", CmpOp::Le},
      {"up to ", CmpOp::Le}, {"exceeds ", CmpOp::Gt}, {"exceed ", CmpOp::Gt},
      {"more than ", CmpOp::Gt}, {"over ", CmpOp::Gt}, {"greater than ", CmpOp::Gt},
      {"less than ", CmpOp::Lt},
  }};

  size_t prev_thr_end = 0u;
  for (size_t i = 0; i < n; ++i) {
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
    if (!matched_op && i + 6 <= n && std::string_view(low).substr(i, 6) == "under " &&
        (i == 0 || !std::isalnum(static_cast<unsigned char>(low[i - 1])))) {
      matched_op = CmpOp::Lt;
      after_op = i + 6;
    }
    if (!matched_op) continue;

    size_t p = after_op;
    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    bool lead_usd = false;
    if (p < n && low[p] == '$') { lead_usd = true; ++p; }
    const size_t num0 = p;
    if (p < n && (low[p] == '+' || low[p] == '-')) ++p;
    bool got_dig = false;
    while (p < n && (std::isdigit(static_cast<unsigned char>(low[p])) ||
                     low[p] == '.' || low[p] == ',')) {
      if (std::isdigit(static_cast<unsigned char>(low[p]))) got_dig = true;
      ++p;
    }
    if (!got_dig) continue;
    std::string_view num_sv = std::string_view(low).substr(num0, p - num0);
    while (!num_sv.empty() && (num_sv.back() == '.' || num_sv.back() == ',')) {
      num_sv.remove_suffix(1);
      --p;
    }
    const auto qv = ExactRational::parse_decimal(num_sv);
    if (!qv) continue;

    while (p < n && (low[p] == ' ' || low[p] == '\t')) ++p;
    const size_t u0 = p;
    if (p < n && low[p] == '%') {
      ++p;
    } else {
      while (p < n && (std::isalpha(static_cast<unsigned char>(low[p])) || low[p] == '_')) ++p;
    }
    const std::string_view unit_sv = std::string_view(low).substr(u0, p - u0);
    std::optional<UnitSpec> us = lead_usd ? lookup_unit("$") : lookup_unit(unit_sv);
    if (!us) {
      // Fail-closed on business/working day qualifiers (civil elapsed_days != holiday calendar,
      // and NEVER coerce "14 business days" into unitless Scalar 14!).
      if (unit_sv == "business" || unit_sv == "working") {
        i = (p > i) ? (p - 1) : i;
        continue;
      }
      // Unwrap exact civil/total qualifiers ("30 calendar days", "1000 total requests").
      if (unit_sv == "calendar" || unit_sv == "elapsed" || unit_sv == "full" ||
          unit_sv == "total" || unit_sv == "sample") {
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
      // Only treat bare numbers followed by punctuation or clause connectors as unitless Scalar;
      // fail closed on unrecognized physical/domain units ("18 knots", "2.2 metres", "3 tiers").
      static constexpr std::array<std::string_view, 22> kClauseConnectors = {{
          "", "and", "or", "if", "when", "where", "unless", "then", "else", "for", "to",
          "in", "of", "on", "with", "by", "per", "from", "before", "after", "while", "that",
      }};
      const bool is_connector = std::any_of(
          kClauseConnectors.begin(), kClauseConnectors.end(),
          [&](std::string_view kw) { return unit_sv == kw; });
      if (!is_connector) {
        i = (p > i) ? (p - 1) : i;
        continue;
      }
      us = lookup_unit("");
      p = u0;
    }

    // Never cross '\n' line boundaries backwards, and never bleed across an earlier inequality
    // on the same line when the intervening clause introduces its own subject tokens!
    size_t ctx0 = (i > 56u) ? (i - 56u) : 0u;
    if (const size_t last_nl = low.rfind('\n', i > 0 ? i - 1 : 0);
        last_nl != std::string::npos && last_nl + 1u > ctx0 && last_nl < i) {
      ctx0 = last_nl + 1u;
    }
    if (prev_thr_end > ctx0 && prev_thr_end < i) {
      const std::string local_seg =
          normalize_key_ident(std::string_view(low).substr(prev_thr_end, i - prev_thr_end));
      bool has_subject_tok = false;
      size_t sp = 0u;
      while (sp < local_seg.size()) {
        size_t us_pos = local_seg.find('_', sp);
        if (us_pos == std::string::npos) us_pos = local_seg.size();
        const std::string_view tok = std::string_view(local_seg).substr(sp, us_pos - sp);
        sp = us_pos + 1u;
        if (tok.size() >= 2u && tok != "and" && tok != "or" && tok != "but" &&
            tok != "to" && tok != "nor" && tok != "yet" && tok != "is" && tok != "be") {
          has_subject_tok = true;
          break;
        }
      }
      if (has_subject_tok) ctx0 = prev_thr_end;
    }
    std::string ctx = normalize_key_ident(std::string_view(low).substr(ctx0, i - ctx0));
    out.push_back(RubricThreshold{*matched_op, TypedQuantity{*qv, *us}, std::move(ctx)});
    prev_thr_end = p;
    i = (p > i) ? (p - 1) : i;
  }
  return out;
}

[[nodiscard]] inline bool has_delta_semantics(std::string_view ident) noexcept {
  for (std::string_view kw : {"delta", "diff", "change", "increase", "decrease",
                              "regression", "shift", "spike", "drop"}) {
    if (ident.find(kw) != std::string_view::npos) return true;
  }
  return false;
}

// Besicovitch Q-Linearly Independent Algebraic Irrational Feature Vector & Score:
// By Besicovitch's Theorem (1940), {1, sqrt(5), sqrt(2), sqrt(3), sqrt(6)} are linearly
// independent over Q. Mapping integer feature counts (c_unit, c_domain, c_mod, c_prox) via:
//   S_KPS(c) = 2 * c_unit * phi^-2 + 7 * c_domain * sqrt(2) + 4 * c_mod * sqrt(3) + c_prox * (sqrt(6) - 1)
// is strictly INJECTIVE on Z^4: two metrics tie iff they have identical (c_unit, c_domain, c_mod, c_prox)!
struct BesicovitchBindingFeatures {
  int c_unit = 0;    // 0 = incompatible, 1 = same dim, 2 = exact canonical sub-unit match
  int c_domain = 0;  // domain stem token matches (e.g. error, latency, p99, requests, refund)
  int c_mod = 0;     // structural operator matches (delta, change, elapsed, days, ratio, pct)
  int c_prox = 0;    // 1 if primary domain stem sits in the immediate 18-char suffix before op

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
  // Fail-closed guard: NEVER bind an absolute rate/level (e.g. 1.30%) to a delta/pp rubric clause!
  if (m_unit.dim != UnitDim::Multiplier) {
    const bool rubric_wants_delta =
        (rt.threshold.unit.canonical == "pp") || has_delta_semantics(rt.context_words);
    const bool metric_is_delta =
        (m_unit.canonical == "pp") || metric_key.ends_with("_pp") || has_delta_semantics(metric_key);
    if (rubric_wants_delta != metric_is_delta) return {};
  }

  BesicovitchBindingFeatures f;
  f.c_unit = (m_unit.canonical == rt.threshold.unit.canonical) ? 2 : 1;
  const std::string_view near_suffix =
      (rt.context_words.size() > 18u)
          ? std::string_view(rt.context_words).substr(rt.context_words.size() - 18u)
          : std::string_view(rt.context_words);

  size_t pos = 0;
  while (pos < metric_key.size()) {
    size_t us = metric_key.find('_', pos);
    if (us == std::string_view::npos) us = metric_key.size();
    const std::string_view tok = metric_key.substr(pos, us - pos);
    pos = us + 1;
    if (tok.size() < 2u) continue;
    const std::string_view stem =
        (tok.size() >= 4u && tok.back() == 's' && tok != "days" && tok != "bps" && tok != "ms")
            ? tok.substr(0, tok.size() - 1u)
            : tok;
    const bool matched = (rt.context_words.find(tok) != std::string::npos) ||
                         (stem != tok && rt.context_words.find(stem) != std::string::npos);
    if (matched) {
      const bool is_mod = (tok == "delta" || tok == "change" || tok == "elapsed" ||
                           tok == "days" || tok == "ratio" || tok == "pct" || tok == "pp");
      if (is_mod) {
        ++f.c_mod;
      } else {
        ++f.c_domain;
        if (near_suffix.find(tok) != std::string_view::npos ||
            (stem != tok && near_suffix.find(stem) != std::string_view::npos)) {
          f.c_prox = 1;
        }
      }
    }
  }
  return f;
}

// Legacy integer-compatible wrapper (retained for external caller compatibility).
[[nodiscard]] inline int score_metric_binding(
    std::string_view metric_key, const UnitSpec& m_unit, const RubricThreshold& rt) {
  const auto f = compute_besicovitch_binding(metric_key, m_unit, rt);
  if (f.c_unit <= 0) return -1;
  return static_cast<int>(std::llround(f.irrational_score()));
}

struct AutoLedgerOptions {
  bool include_clause_ledger = true;
  bool include_worked_example_diff = true;
  size_t max_worked_example_shots = 2u;  // v2 (#72008): true 1-2 shot contrast only; skip 5-shot noise!
  size_t max_worked_diff_items = 8u;     // cap structural diff entries
  size_t max_string_diff_chars = 32u;    // skip free-text prose/log strings in structural diffs
  size_t max_boolean_flags = 10u;        // cap active boolean flags line
  size_t max_appendix_chars = 900u;      // hard <= ~220-token ceiling so Pass-1 delta stays fast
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

// Builds a 100% label-free, 128-bit interval-certified factual verification appendix from raw
// `state`, `ask`, `options`, and optional `example_states` (fail-closed empty string on no-match).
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
      // Fail-closed ambiguity guard:
      //   1. Must have compatible dimension (best_score > 0),
      //   2. If two distinct metrics produce the EXACT same feature vector (best_feat == runner_feat)
      //      without domain token disambiguation (c_domain == 0 && c_mod == 0), fail closed!
      // Fail-closed domain-grounding & ambiguity guard (#72033):
      //   1. Must have compatible dimension (best_score > 0),
      //   2. Must share >= 1 domain stem token (c_domain >= 1), EXCEPT unambiguous 2-timestamp
      //      civil-calendar elapsed_days / elapsed_time spans when no explicit time metric ties,
      //   3. Strict tie on Besicovitch feature vector (best_feat == runner_feat) fails closed!
      if (best_score <= 0.0) continue;
      const bool allow_unambiguous_two_date_span =
          (tgt.timestamps.size() == 2u) &&
          (best_metric == "elapsed_days" || best_metric == "elapsed_time");
      if (best_feat.c_domain < 1 && !allow_unambiguous_two_date_span) continue;
      if (runner_score > 0.0 && best_feat == runner_feat) continue;

      const auto& obs_q = tgt.quantities.at(best_metric);
      const auto aligned = obs_q.convert_to(rt.threshold.unit);
      if (!aligned) continue;

      // Certified 128-bit interval evaluation: fail closed if Indeterminate!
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
          holds});
    }
  }
  // Canonically sort evaluated predicates so rendered_appendix is 100% byte-invariant to option order!
  std::sort(evaluated.begin(), evaluated.end(), [](const BoundClause& a, const BoundClause& b) {
    if (a.metric != b.metric) return a.metric < b.metric;
    const int c = a.thr.in_base().cmp(b.thr.in_base());
    if (c != 0) return c < 0;
    return static_cast<uint8_t>(a.op) < static_cast<uint8_t>(b.op);
  });

  std::ostringstream oss;
  bool wrote_any = false;

  if (!evaluated.empty()) {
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
    // Synthesize complete, pairwise-disjoint interior partition intervals `[t_i, t_{i+1})`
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

  // Emit boolean flags ONLY when at least one mathematical clause bound (`wrote_any`),
  // never mutating zero-clause states or flooding state with ungrounded `predicate_tally: X FALSE`!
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

  // Palomar v2.1 Counterfactual Twin Verification Guard (#72128):
  // Emit `[Delta from Worked Example to Target]` ONLY when:
  //   1. At least one verified quantitative rubric clause bound (`!evaluated.empty()`),
  //   2. Target and Worked Example share >= 1 identical anchor timestamp or quantity (proving
  //      Target is a counterfactual perturbation of the same base case rather than an unrelated
  //      random 1-shot example), AND
  //   3. Zero short non-timestamp entity/identifier strings (`<= max_string_diff_chars`, e.g.
  //      order_id, sku, category, service) disagree between Example and Target!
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
