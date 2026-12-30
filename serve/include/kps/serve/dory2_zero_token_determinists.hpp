// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Schema-Agnostic, Label-Free Zero-Token Determinists for Tetractys v4 (Dory 2.0):
//   1. ExactRational (__int128 gcd-normalized p/q) + Dimensional Unit Normalizer
//      (scalar, ratio %/pp/bps, time ms..weeks, bytes B..TB, currency $/cents)
//   2. Track A — AutoClauseLedger: schema-agnostic KV/prose observation scanner, homologous
//      baseline-vs-current delta & rate-delta (pp / %) synthesizer, rubric threshold evaluator
//      across ask + option descriptions, unnamed middle complement-interval synthesizer, and
//      aggregate TRUE/FALSE predicate counter (strictly label-free, fail-closed bitwise no-op).
//   3. Track B — TemporalAndDiffLedger: Howard Hinnant civil-calendar ISO-8601 date & timestamp
//      span extractor (exact leap-year / month-length day & hour arithmetic), polarity/negation
//      flag extractor, and schema-agnostic Worked-Example -> Target structural delta renderer.
//   4. Track D — MessageFocusNormalizer: quoted-thread vs latest-turn structural tagging and
//      opt-in pre-state decision focus header for causal linear-attention (GDP) conditioning.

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
// 1. Exact 128-Bit Rational Arithmetic (Zero Float Boundary Drift on < vs <=)
// ---------------------------------------------------------------------------

struct ExactRational {
  __int128 num = 0;
  __int128 den = 1;

  constexpr ExactRational() noexcept = default;
  ExactRational(__int128 n, __int128 d = 1) noexcept {
    if (d == 0) {
      num = 0;
      den = 1;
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
    constexpr __int128 kMaxAcc = (static_cast<__int128>(1) << 100);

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
    return ExactRational(num * o.den + o.num * den, den * o.den);
  }
  [[nodiscard]] ExactRational operator-(const ExactRational& o) const noexcept {
    return ExactRational(num * o.den - o.num * den, den * o.den);
  }
  [[nodiscard]] ExactRational operator*(const ExactRational& o) const noexcept {
    return ExactRational(num * o.num, den * o.den);
  }
  [[nodiscard]] ExactRational operator/(const ExactRational& o) const noexcept {
    return ExactRational(num * o.den, den * o.num);
  }
  [[nodiscard]] ExactRational abs_val() const noexcept {
    return ExactRational(num < 0 ? -num : num, den);
  }

  [[nodiscard]] int cmp(const ExactRational& o) const noexcept {
    const __int128 lhs = num * o.den;
    const __int128 rhs = o.num * den;
    return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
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
    if (den == 1) return i128_to_str(num);
    // Check if terminating decimal with <= 6 places; otherwise render rounded decimal (~4dp)
    __int128 d = den;
    size_t twos = 0, fives = 0;
    while ((d % 2) == 0 && twos <= 8) { d /= 2; ++twos; }
    while ((d % 5) == 0 && fives <= 8) { d /= 5; ++fives; }
    const bool neg = (num < 0);
    const __int128 anum = neg ? -num : num;
    const size_t places = (d == 1 && std::max(twos, fives) <= 6) ? std::max(twos, fives) : max_dec_places;
    __int128 scale = 1;
    for (size_t i = 0; i < places; ++i) scale *= 10;
    // Half-up rounding when non-terminating
    const __int128 scaled = (d == 1 && std::max(twos, fives) <= 6)
                                ? ((anum * scale) / den)
                                : ((anum * scale + den / 2) / den);
    const __int128 whole = scaled / scale;
    const __int128 frac = scaled % scale;
    std::string out = (neg && scaled > 0 ? "-" : "") + i128_to_str(whole);
    if (places > 0 && frac > 0) {
      std::string fs = i128_to_str(frac);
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

enum class UnitDim : uint8_t {
  Scalar = 0,
  Ratio = 1,   // base = 1% (1 pp = 1, 100 bps = 1, ratio 0.01 = 1)
  Time = 2,    // base = 1 second
  Bytes = 3,   // base = 1 byte (binary 1024)
  Usd = 4,     // base = 1 USD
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
    if (unit.dim != dst.dim) return std::nullopt;
    return TypedQuantity{in_base() / dst.to_base, dst};
  }

  [[nodiscard]] std::string render() const {
    const std::string ns = value.format();
    if (unit.canonical.empty()) return ns;
    if (unit.canonical == "%") return ns + "%";
    if (unit.canonical == "$") {
      if (!ns.empty() && ns.front() == '-') return "-$" + ns.substr(1);
      return "$" + ns;
    }
    return ns + " " + unit.canonical;
  }
};

// ---------------------------------------------------------------------------
// 2. Howard Hinnant Exact Civil-Calendar & ISO-8601 Timestamp Math (Track B)
// ---------------------------------------------------------------------------

// Exact days since 1970-01-01 across all proleptic Gregorian leap years & month boundaries.
[[nodiscard]] inline constexpr int64_t days_from_civil(int32_t y, uint32_t m, uint32_t d) noexcept {
  y -= (m <= 2);
  const int32_t era = (y >= 0 ? y : y - 399) / 400;
  const uint32_t yoe = static_cast<uint32_t>(y - era * 400);
  const uint32_t doy = (153u * (m + (m > 2 ? static_cast<uint32_t>(-3) : 9u)) + 2u) / 5u + d - 1u;
  const uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return static_cast<int64_t>(era) * 146097LL + static_cast<int64_t>(doe) - 719468LL;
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
// 3. Schema-Agnostic Fact, Quantity, Polarity & Rubric Inequality Extractor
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
  size_t num_start = i;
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
  (void)num_start;
  return TypedQuantity{*qv, *us};
}

// Extracts structured key:value / key=value / JSON pairs from semi-structured or prose state.
[[nodiscard]] inline ExtractedStateFacts extract_state_facts(std::string_view state) {
  ExtractedStateFacts out;

  // Tokenize line-by-line & comma/semicolon/brace segments while tracking nested JSON/YAML
  // section prefixes (e.g. {"baseline":{"error_rate":"1.20%"},"canary":{"error_rate":"1.36%"}}).
  std::string norm;
  norm.reserve(state.size() + 16);
  bool in_quotes = false;
  for (size_t i = 0; i < state.size(); ++i) {
    const char c = state[i];
    if (c == '"' && (i == 0 || state[i - 1] != '\\')) in_quotes = !in_quotes;
    if (!in_quotes && c == '{') {
      norm += "\n{\n";
    } else if (!in_quotes && c == '}') {
      norm += "\n}\n";
    } else if (!in_quotes && (c == ';' || c == '\n' || c == ',')) {
      norm.push_back('\n');
    } else {
      norm.push_back(c);
    }
  }

  std::vector<std::string> brace_sections;
  std::string pending_section;
  std::string yaml_section;

  size_t pos = 0;
  while (pos <= norm.size()) {
    size_t nl = norm.find('\n', pos);
    if (nl == std::string::npos) nl = norm.size();
    const std::string_view raw_line = std::string_view(norm).substr(pos, nl - pos);
    const bool indented = !raw_line.empty() && (raw_line.front() == ' ' || raw_line.front() == '\t');
    std::string seg = trim_ws(raw_line);
    pos = nl + 1;
    if (seg.empty()) continue;
    if (seg == "{") {
      brace_sections.push_back(pending_section);
      pending_section.clear();
      continue;
    }
    if (seg == "}") {
      if (!brace_sections.empty()) brace_sections.pop_back();
      pending_section.clear();
      continue;
    }
    if (!indented) yaml_section.clear();
    while (!seg.empty() && (seg.front() == '-' || seg.front() == '*')) {
      seg = trim_ws(std::string_view(seg).substr(1));
    }
    // Find first ':' or '=' separator outside quotes
    size_t sep = std::string::npos;
    bool q = false;
    for (size_t i = 0; i < seg.size(); ++i) {
      if (seg[i] == '"') q = !q;
      else if (!q && (seg[i] == ':' || seg[i] == '=')) { sep = i; break; }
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
    const std::string key =
        (!active_pfx.empty() && !base_key.starts_with(active_pfx + "_"))
            ? (active_pfx + "_" + base_key)
            : base_key;
    if (key.size() > 64u) continue;

    // 1. Check ISO-8601 date / timestamp
    if (auto ts = try_parse_iso_date_prefix(key, raw_v)) {
      out.timestamps.push_back(*ts);
      out.strings[key] = ts->raw_iso;
      continue;
    }

    // 2. Check boolean / polarity literals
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

    // 3. Check numeric / unit quantity
    if (auto qty = try_parse_quantity_value(raw_v)) {
      // Automatically infer unit from key suffix if value was unitless!
      if (qty->unit.canonical.empty()) {
        if (key.size() > 3 && key.ends_with("_ms")) qty->unit = *lookup_unit("ms");
        else if (key.size() > 2 && key.ends_with("_s")) qty->unit = *lookup_unit("s");
        else if (key.size() > 4 && key.ends_with("_sec")) qty->unit = *lookup_unit("s");
        else if (key.size() > 4 && key.ends_with("_min")) qty->unit = *lookup_unit("min");
        else if (key.size() > 6 && key.ends_with("_hours")) qty->unit = *lookup_unit("h");
        else if (key.size() > 5 && key.ends_with("_days")) qty->unit = *lookup_unit("days");
        else if (key.size() > 4 && (key.ends_with("_pct") || key.ends_with("_rate_pct"))) {
          qty->unit = *lookup_unit("%");
        } else if (key.size() > 4 && key.ends_with("_bps")) {
          qty->unit = *lookup_unit("bps");
        } else if (key.size() > 4 && key.ends_with("_usd")) {
          qty->unit = *lookup_unit("$");
        }
      }
      out.quantities[key] = *qty;
      continue;
    }

    if (raw_v.size() <= 80u) {
      out.strings[key] = raw_v;
    }
  }

  // Synthesize elapsed civil-calendar spans across ordered timestamp pairs (Track B)!
  if (out.timestamps.size() >= 2u) {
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
  }

  // Synthesize homologous baseline-vs-current deltas & count/total rates (Track A)!
  struct PrefixPair { std::string_view base_p; std::string_view cur_p; };
  static constexpr std::array<PrefixPair, 5> kPairs = {{
      {"baseline_", "canary_"},
      {"baseline_", "current_"},
      {"control_", "treatment_"},
      {"prev_", "current_"},
      {"before_", "after_"},
  }};

  // First synthesize event rates `*_errors / *_requests` or `*_failures / *_total`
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
      synth.emplace_back(stem + "_delta", TypedQuantity{diff, base_q.unit});
      if (base_q.unit.dim == UnitDim::Ratio) {
        const auto base_pp = base_q.convert_to(*lookup_unit("pp"));
        const auto cur_pp = cit->second.convert_to(*lookup_unit("pp"));
        if (base_pp && cur_pp) {
          synth.emplace_back(stem + "_delta_pp",
                             TypedQuantity{cur_pp->value - base_pp->value, *lookup_unit("pp")});
        }
      }
      if (base_q.value > ExactRational(0) && base_q.unit.dim != UnitDim::Ratio) {
        const ExactRational rel_pct = (diff * ExactRational(100)) / base_q.value;
        synth.emplace_back(stem + "_pct_change", TypedQuantity{rel_pct, *lookup_unit("%")});
      }
      // If scalar event count (e.g. baseline_errors vs canary_errors) with request denominator:
      if (base_q.unit.dim == UnitDim::Scalar &&
          (stem.find("error") != std::string::npos || stem.find("fail") != std::string::npos ||
           stem.find("timeout") != std::string::npos || stem.find("drop") != std::string::npos)) {
        const auto db = find_denom(bp);
        const auto dc = find_denom(cp);
        if (db && dc) {
          const ExactRational rb = (base_q.value * ExactRational(100)) / *db;
          const ExactRational rc = (cit->second.value * ExactRational(100)) / *dc;
          synth.emplace_back(std::string(bp) + stem + "_rate", TypedQuantity{rb, *lookup_unit("%")});
          synth.emplace_back(std::string(cp) + stem + "_rate", TypedQuantity{rc, *lookup_unit("%")});
          synth.emplace_back(stem + "_rate_delta_pp", TypedQuantity{rc - rb, *lookup_unit("pp")});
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
// 4. Rubric Threshold Scanner & Label-Free Clause Ledger Renderer (Tracks A & B)
// ---------------------------------------------------------------------------

enum class CmpOp : uint8_t { Lt = 0, Le = 1, Gt = 2, Ge = 3, Eq = 4 };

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

// Scans rubric text (`ask` + option descriptions, stripped of option labels) for inequalities
// such as `>= 0.15 pp`, `< 1000 requests`, `> 30 days`, `within 14 days`, `at least 500ms`,
// `exceeds 2.5%`, `under $50`.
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
      us = lookup_unit("");
      p = u0;
    }

    // Grab ~48 chars of preceding context words to bind the threshold to the right state metric!
    const size_t ctx0 = (i > 48u) ? (i - 48u) : 0u;
    std::string ctx = normalize_key_ident(std::string_view(low).substr(ctx0, i - ctx0));
    out.push_back(RubricThreshold{*matched_op, TypedQuantity{*qv, *us}, std::move(ctx)});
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

// Token overlap score between a normalized metric key (`error_rate_delta_pp`) and rubric context.
[[nodiscard]] inline int score_metric_binding(
    std::string_view metric_key, const UnitSpec& m_unit, const RubricThreshold& rt) {
  if (m_unit.dim != rt.threshold.unit.dim) return -1;
  // Fail-closed guard: NEVER bind an absolute rate/level (e.g. 1.30%) to a delta/pp rubric clause!
  const bool rubric_wants_delta =
      (rt.threshold.unit.canonical == "pp") || has_delta_semantics(rt.context_words);
  const bool metric_is_delta =
      (m_unit.canonical == "pp") || metric_key.ends_with("_pp") || has_delta_semantics(metric_key);
  if (rubric_wants_delta != metric_is_delta) return -1;
  // Prefer exact pp-to-pp and %-to-% sub-unit match inside Ratio dimension
  int score = (m_unit.canonical == rt.threshold.unit.canonical) ? 4 : 2;

  size_t pos = 0;
  while (pos < metric_key.size()) {
    size_t us = metric_key.find('_', pos);
    if (us == std::string_view::npos) us = metric_key.size();
    const std::string_view tok = metric_key.substr(pos, us - pos);
    pos = us + 1;
    if (tok.size() >= 2 && rt.context_words.find(tok) != std::string::npos) {
      score += (tok == "delta" || tok == "change" || tok == "elapsed" || tok == "days") ? 6 : 10;
    }
  }
  return score;
}

struct AutoLedgerOptions {
  bool include_clause_ledger = true;
  bool include_worked_example_diff = true;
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

// Builds a 100% label-free factual verification appendix from raw `state`, `ask`, `options`,
// and optional `example_states` (fail-closed empty string when no quantitative/diff facts match).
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
    bool holds;
  };
  std::vector<BoundClause> evaluated;
  if (opts.include_clause_ledger) {
    // Strip option keys/letters entirely — scan ONLY neutral rubric condition prose!
    std::string neutral_rubric(ask);
    for (const auto& [_, desc] : options) {
      neutral_rubric.push_back('\n');
      neutral_rubric.append(desc);
    }
    const auto thresholds = extract_rubric_thresholds(neutral_rubric);

    std::set<std::string> dedup;
    for (const auto& rt : thresholds) {
      std::string best_metric;
      int best_score = -1;
      int runner_up = -1;
      for (const auto& [mk, mq] : tgt.quantities) {
        const int sc = score_metric_binding(mk, mq.unit, rt);
        if (sc > best_score) {
          runner_up = best_score;
          best_score = sc;
          best_metric = mk;
        } else if (sc > runner_up) {
          runner_up = sc;
        }
      }
      // Fail-closed ambiguity guard: bind ONLY when a single metric wins or there is 1 metric of that dimension!
      if (best_score < 2 || (best_score == runner_up && best_score < 12)) continue;

      const auto& obs_q = tgt.quantities.at(best_metric);
      const auto aligned = obs_q.convert_to(rt.threshold.unit);
      if (!aligned) continue;
      const std::string sig = best_metric + "|" + cmp_op_str(rt.op) + "|" + rt.threshold.render();
      if (!dedup.insert(sig).second) continue;

      const bool holds = eval_cmp(aligned->value, rt.op, rt.threshold.value);
      evaluated.push_back(BoundClause{best_metric, rt.op, *aligned, rt.threshold, holds});
    }
  }

  std::ostringstream oss;
  bool wrote_any = false;

  // Section 1: Synthesized spans/deltas & verified threshold clauses (Tracks A & B)
  if (!evaluated.empty()) {
    oss << "\n[Verified Factual Ledger — exact rational math, no option labels]:\n";
    wrote_any = true;
    std::map<std::string, std::vector<const BoundClause*>> by_metric;
    for (const auto& bc : evaluated) {
      by_metric[bc.metric].push_back(&bc);
      if (bc.holds) ++res.predicates_true;
      else ++res.predicates_false;
      oss << "- " << bc.metric << " (" << bc.obs_in_thr_unit.render() << ") "
          << cmp_op_str(bc.op) << " " << bc.thr.render() << ": "
          << (bc.holds ? "TRUE" : "FALSE") << "\n";
    }
    // Synthesize canonical interior partition intervals `[t_i, t_{i+1})` across all sorted
    // distinct threshold cutpoints `{t_0 < t_1 < ... < t_{m-1}}` on each multi-threshold metric!
    // Solves BOTH unnamed middle complement gaps (`< 35%` and `>= 55%`) AND cumulative precedence
    // ladders (`>= 0.50 pp` else `>= 0.15 pp` else `< 0.15 pp`).
    for (const auto& [mk, clauses] : by_metric) {
      if (clauses.size() < 2u) continue;
      const UnitSpec& u = clauses[0]->thr.unit;
      const auto obs_u = clauses[0]->obs_in_thr_unit.convert_to(u);
      if (!obs_u) continue;
      std::vector<ExactRational> cuts;
      std::map<std::string, bool> upper_inclusive;  // true if an explicit `<= cut` tail exists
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
        const bool lo_strict = upper_inclusive.contains(lo.format(6));  // lower tail took `<= lo`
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
    oss << "- predicate_tally: " << res.predicates_true << " TRUE, "
        << res.predicates_false << " FALSE\n";
  } else if (opts.include_clause_ledger && tgt.quantities.contains("elapsed_days")) {
    // Even if rubric phrased window in words ("thirty-day"), surface exact civil day span!
    oss << "\n[Verified Calendar Span]: elapsed_days = "
        << tgt.quantities.at("elapsed_days").render();
    if (tgt.quantities.contains("elapsed_time")) {
      oss << " (" << tgt.quantities.at("elapsed_time").render() << ")";
    }
    oss << "\n";
    wrote_any = true;
  }

  // Section 2: Polarity / Exception Flag Summary (Track B & Track C)
  if (opts.include_clause_ledger && !tgt.booleans.empty() &&
      (wrote_any || tgt.booleans.size() >= 2u)) {
    oss << "[Active Boolean Flags]: ";
    bool first = true;
    for (const auto& [bk, bv] : tgt.booleans) {
      if (!first) oss << ", ";
      first = false;
      oss << bk << "=" << (bv ? "TRUE" : "FALSE");
    }
    oss << "\n";
    wrote_any = true;
  }

  // Section 3: Auto-Extracted Worked-Example -> Target Structural Delta (Track B / 1-Example!)
  if (opts.include_worked_example_diff && !example_states.empty()) {
    const ExtractedStateFacts ex = extract_state_facts(example_states.back());
    std::vector<std::string> diffs;
    for (const auto& [k, tq] : tgt.quantities) {
      auto it = ex.quantities.find(k);
      if (it == ex.quantities.end()) continue;
      const auto al = tq.convert_to(it->second.unit);
      if (!al || al->value == it->second.value) continue;
      const ExactRational d = al->value - it->second.value;
      const std::string sign = (d > ExactRational(0)) ? "+" : "";
      diffs.push_back(k + ": " + it->second.render() + " -> " + al->render() +
                      " (" + sign + TypedQuantity{d, it->second.unit}.render() + ")");
    }
    for (const auto& [k, tb] : tgt.booleans) {
      auto it = ex.booleans.find(k);
      if (it != ex.booleans.end() && it->second != tb) {
        diffs.push_back(k + ": " + (it->second ? "TRUE" : "FALSE") + " -> " +
                        (tb ? "TRUE" : "FALSE") + " (flipped)");
      }
    }
    for (const auto& [k, ts] : tgt.strings) {
      auto it = ex.strings.find(k);
      if (it != ex.strings.end() && it->second != ts) {
        diffs.push_back(k + ": " + it->second + " -> " + ts + " (changed)");
      }
    }
    if (!diffs.empty()) {
      oss << "[Delta from Worked Example to Target]: ";
      for (size_t i = 0; i < diffs.size(); ++i) {
        if (i > 0) oss << "; ";
        oss << diffs[i];
      }
      oss << "\n";
      wrote_any = true;
    }
  }

  if (!wrote_any) return res;
  std::string out_s = oss.str();
  if (contains_label_leak(out_s)) return AutoLedgerSummary{};  // Strict label-free invariant!
  res.applied = true;
  res.rendered_appendix = std::move(out_s);
  return res;
}

// Track D: Builds compact pre-state causal focus line for wide-fanout (K >= 6) or long states
// so Dory 2.0's 36 decayed GDP linear-attention layers know the discriminating axes upfront.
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
