// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve -- THE LISTENING EDGE (implementation). Annul-owned, zero external HTTP dependency.
//
// WHAT LINKS HERE. This translation unit deliberately depends on only three siblings --
// serve_slots.cpp, batch_pack.cpp and edge_workers.cpp -- because the accept loop puts every
// connection through a real ServeSlot admit. It does NOT link openai_parse/openai_format: the
// edge frames bytes and never formats a chat reply, and its own refusals are FRAMING refusals
// that must still be emittable on a build where no chat handler exists at all.
//
// THE REFUSALS ARE THE DOCUMENTATION. Every unsupported feature is named in
// the response. Chunked request framing is decoded under the same body bound
// as Content-Length; ambiguous TE/CL, unknown codings and pipelining refuse.
#include "kps/keel/annul_commit.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/vellum_hop_identity.hpp"
#include "kps/serve/http_edge_diagnostics.hpp"
#include "kps/serve/peer_reset_watch.hpp"

#include "kps/serve/batch_pack.hpp"
#include "kps/serve/edge_workers.hpp"
#include "kps/serve/serve_slots.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <exception>
#include <vector>

namespace kps::serve {
namespace {
bool interweave_route(std::string_view target) {
  return target=="/v1/annul/interweave" || target=="/v1/annul/describe" || target=="/interweave" || target=="/describe";
}

// A header block larger than this is refused rather than buffered. An edge that grows its read
// buffer for as long as a client keeps typing has handed out its own memory as a weapon.
constexpr std::size_t kMaxHeaderBytes = 64u * 1024u;

// Accept-loop poll tick. stop() only flips an atomic: HttpEdge's member set is fixed by the
// header this leaf implements, so there is no self-pipe fd to wake poll() with, and a hidden
// file-static pipe would be global state nobody declared. A short tick is prompt (<= one tick)
// and has no fd-reuse race, which closing the listening fd from another thread would have.
constexpr int kAcceptPollTickMs = 50;

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (const unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

// The edge's own error shape. It mirrors openai_format's {"error":{message,type,code}} on purpose
// so a caller parses one shape, but it is built here so this file links nothing to say "no".
std::string edge_error_json(const std::string& message, const std::string& code,
                            bool unstarted_overload = false) {
  return std::string("{\"error\":{\"message\":\"") + json_escape(message) +
         "\",\"type\":\"kps_edge_refusal\",\"code\":\"" + json_escape(code) + "\"" +
         (unstarted_overload ? ",\"admission\":{\"version\":1,\"state\":\"rejected\",\"model_started\":false,\"retryable\":true}" : "") + "}}";
}

// Codes are derived from the status so a client can branch without string-matching prose. The
// prose still carries the specific missing feature; this is the coarse bucket only.
const char* code_for_status(int status) {
  switch (status) {
    case 400: return "bad_request";
    case 404: return "unknown_route";
    case 405: return "method_not_allowed";
    case 408: return "request_timeout";
    case 411: return "length_required";
    case 413: return "body_too_large";
    case 415: return "unsupported_media_type";
    case 417: return "expectation_failed";
    case 431: return "header_fields_too_large";
    case 501: return "not_implemented";
    case 503: return "no_capacity";
    case 505: return "http_version_not_supported";
    default: return "edge_error";
  }
}

std::string ascii_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string trim_ows(const std::string& s) {
  std::size_t b = 0;
  std::size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
  return s.substr(b, e - b);
}

// Everything parse_http_request and the socket loop both need. The socket loop uses it to learn
// how many body bytes to read; the free parser uses it to reach a verdict. One scanner, so the
// wire framing and the tested framing can never drift apart.
struct HeaderView {
  bool have_terminator{false};
  std::size_t body_offset{0};
  std::string method;
  std::string target;
  std::string version;
  bool connection_close{false};
  std::string transfer_encoding;   // only single chunked can frame a body
  bool has_transfer_encoding{false};
  bool chunked{false};
  std::string content_encoding;
  std::string content_type;
  bool has_expect{false};
  bool expect_continue{false};
  bool has_freeform_header{false};
  bool freeform_raw{false};
  bool has_caller_request_id{false};
  bool has_vellum_hop_envelope{false};
  std::string vellum_hop_envelope;
  bool has_adapter_header{false};
  std::string adapter_header;
  std::string caller_request_id;
  bool has_content_length{false};
  bool content_length_bad{false};
  std::string content_length_raw;
  std::uint64_t content_length{0};
  std::string error;               // non-empty => refuse with error_status
  int error_status{400};
};

void fail(HeaderView& h, std::string why, int status) {
  if (h.error.empty()) {
    h.error = std::move(why);
    h.error_status = status;
  }
}

HeaderView scan_headers(std::string_view raw) {
  HeaderView h;

  const std::size_t term = raw.find("\r\n\r\n");
  if (term == std::string::npos) {
    // A bare-LF client is not "almost right". CRLF is the framing, and a hop that guesses at line
    // endings is exactly how one request gets framed two different ways by two different hops.
    if (raw.find("\n\n") != std::string::npos) {
      fail(h, "bare-LF line endings are not accepted: HTTP/1.1 header lines must end with CRLF",
           400);
    }
    return h;  // have_terminator stays false: the caller decides "incomplete" vs "read more".
  }
  h.have_terminator = true;
  h.body_offset = term + 4;

  // Keep the CRLF on the final field line so every line splits identically.
  const std::string head(raw.substr(0, term + 2));
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < head.size()) {
    const std::size_t eol = head.find("\r\n", pos);
    if (eol == std::string::npos) break;
    lines.push_back(head.substr(pos, eol - pos));
    pos = eol + 2;
  }
  for (const std::string& line : lines) {
    if (line.find('\n') != std::string::npos || line.find('\r') != std::string::npos) {
      fail(h, "bare CR or LF inside a header line: HTTP/1.1 header lines must end with CRLF", 400);
      return h;
    }
  }

  if (lines.empty() || lines.front().empty()) {
    fail(h, "malformed request line: the request line is empty", 400);
    return h;
  }

  // Request line: exactly METHOD SP TARGET SP VERSION. A target containing a space is malformed,
  // not something to be helpfully re-joined.
  {
    const std::string& rl = lines.front();
    const std::size_t sp1 = rl.find(' ');
    const std::size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : rl.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos ||
        rl.find(' ', sp2 + 1) != std::string::npos) {
      fail(h, "malformed request line: expected exactly \"METHOD TARGET HTTP/1.1\", received \"" +
                  rl + "\"",
           400);
      return h;
    }
    h.method = rl.substr(0, sp1);
    h.target = rl.substr(sp1 + 1, sp2 - sp1 - 1);
    h.version = rl.substr(sp2 + 1);
    if (h.method.empty() || h.target.empty() || h.version.empty()) {
      fail(h, "malformed request line: empty method, target or version in \"" + rl + "\"", 400);
      return h;
    }
    for (const unsigned char c : h.method) {
      if (c < 'A' || c > 'Z') {
        fail(h, "malformed request line: method \"" + h.method +
                    "\" is not an uppercase HTTP token",
             400);
        return h;
      }
    }
  }

  for (std::size_t i = 1; i < lines.size(); ++i) {
    const std::string& line = lines[i];
    if (line.empty()) {
      fail(h, "malformed header block: an empty line appeared before the CRLFCRLF terminator", 400);
      return h;
    }
    if (line[0] == ' ' || line[0] == '\t') {
      fail(h, "obsolete header line folding (a continuation line beginning with whitespace) is not "
              "implemented; send each header field on one line",
           400);
      return h;
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos || colon == 0) {
      fail(h, "malformed header field: no field name before ':' in \"" + line + "\"", 400);
      return h;
    }
    const std::string name_raw = line.substr(0, colon);
    if (name_raw.find(' ') != std::string::npos || name_raw.find('\t') != std::string::npos) {
      // Whitespace between the field name and the colon is a classic smuggling vector.
      fail(h, "malformed header field: whitespace between the field name and ':' in \"" + line +
                  "\"",
           400);
      return h;
    }
    const std::string name = ascii_lower(name_raw);
    const std::string value = trim_ows(line.substr(colon + 1));

    if (name == "content-length") {
      if (h.has_content_length && value != h.content_length_raw) {
        // Two different lengths is not ambiguity to resolve, it is a request to refuse.
        fail(h, "conflicting Content-Length headers (\"" + h.content_length_raw + "\" and \"" +
                    value + "\"): the KPS Serve edge refuses rather than choose a framing",
             400);
        return h;
      }
      h.has_content_length = true;
      h.content_length_raw = value;
      if (value.empty()) {
        h.content_length_bad = true;
      } else {
        std::uint64_t n = 0;
        bool digits = true;
        for (const unsigned char c : value) {
          if (c < '0' || c > '9') { digits = false; break; }
          if (n > (~0ull - static_cast<std::uint64_t>(c - '0')) / 10ull) {
            digits = false;  // overflow: refuse, never wrap
            break;
          }
          n = n * 10ull + static_cast<std::uint64_t>(c - '0');
        }
        h.content_length_bad = !digits;
        h.content_length = digits ? n : 0;
      }
    } else if (name == "transfer-encoding") {
      if (h.has_transfer_encoding) {
        fail(h, "multiple Transfer-Encoding fields are ambiguous", 400);
        return h;
      }
      h.has_transfer_encoding = true;
      h.transfer_encoding = value;
    } else if (name == "connection") {
      const std::string options = ascii_lower(value);
      std::size_t start = 0;
      while (start < options.size()) {
        const auto comma = options.find(',', start);
        if (trim_ows(options.substr(start, comma == std::string::npos ? comma : comma-start)) == "close")
          h.connection_close = true;
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    } else if (name == "content-encoding") {
      h.content_encoding = value;
    } else if (name == "content-type") {
      h.content_type = value;
    } else if (name == "x-kps-freeform") {
      if(h.has_freeform_header){fail(h,"duplicate x-kps-freeform header is ambiguous",400);return h;}
      h.has_freeform_header=true;
      if(ascii_lower(value)!="raw"){fail(h,"x-kps-freeform supports only raw",400);return h;}
      h.freeform_raw=true;
#define ANNUL_HTTP_STR_IMPL(x) #x
#define ANNUL_HTTP_STR(x) ANNUL_HTTP_STR_IMPL(x)
#ifdef ANNUL_CACHE_NAMESPACE_HEADER_TOKEN
    } else if (name == ANNUL_HTTP_STR(ANNUL_CACHE_NAMESPACE_HEADER_TOKEN)) {
#else
    } else if (name == "x-annul-cache-namespace") {
#endif
      // Invalid or duplicated cache authority strips the envelope; it
      // does not change HTTP admission or make a cold request fail.
      if (h.has_vellum_hop_envelope || value.size()>vellum_hop_header_max) {
        h.vellum_hop_envelope.clear();
      } else {
        h.vellum_hop_envelope = value;
      }
      h.has_vellum_hop_envelope = true;
#ifdef ANNUL_WARN_UNEXPECTED_CACHE_HEADER_TOKEN
    } else if (name == ANNUL_HTTP_STR(ANNUL_WARN_UNEXPECTED_CACHE_HEADER_TOKEN)) {
      static std::atomic<bool> warned_unexpected_hop{false};
      if (!warned_unexpected_hop.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "HTTP_EDGE_WARN ignored cache namespace header '%s'; build expects '%s'\n",
                     ANNUL_HTTP_STR(ANNUL_WARN_UNEXPECTED_CACHE_HEADER_TOKEN),
#ifdef ANNUL_CACHE_NAMESPACE_HEADER_TOKEN
                     ANNUL_HTTP_STR(ANNUL_CACHE_NAMESPACE_HEADER_TOKEN)
#else
                     "x-annul-cache-namespace"
#endif
                     );
        std::fflush(stderr);
      }
#endif
#undef ANNUL_HTTP_STR
#undef ANNUL_HTTP_STR_IMPL
    } else if (name == "x-annul-adapter") {
      if (h.has_adapter_header) {
        fail(h, "duplicate X-Annul-Adapter header is ambiguous", 400);
        return h;
      }
      if (value.size() > 64 || std::any_of(value.begin(), value.end(), [](unsigned char c) { return c < 0x20 || c == 0x7f; })) {
        fail(h, "X-Annul-Adapter must be at most 64 printable bytes", 400);
        return h;
      }
      h.has_adapter_header = true;
      h.adapter_header = value;
    } else if (name == "x-request-id") {
      if (h.has_caller_request_id) { fail(h, "duplicate X-Request-ID correlation header is ambiguous", 400); return h; }
      if (value.empty() || value.size() > 256 || std::any_of(value.begin(), value.end(), [](unsigned char c) { return c < 0x20 || c == 0x7f; })) {
        fail(h, "X-Request-ID must be a non-empty correlation value of at most 256 printable bytes", 400); return h;
      }
      h.has_caller_request_id = true;
      h.caller_request_id = value;
    } else if (name == "expect") {
      if (h.has_expect) {
        fail(h, "multiple Expect fields are ambiguous; send exactly one 100-continue field", 417);
        return h;
      }
      h.has_expect = true;
      if (ascii_lower(value) != "100-continue") {
        fail(h, "Expect: " + value + " is not supported; only 100-continue is implemented", 417);
        return h;
      }
      h.expect_continue = true;
    }
  }
  if (h.has_transfer_encoding) {
    if (h.has_content_length) {
      fail(h, "Content-Length and Transfer-Encoding cannot both frame this request", 400);
    } else {
      const std::string coding = ascii_lower(trim_ows(h.transfer_encoding));
      const std::size_t comma = coding.rfind(',');
      const std::string final = trim_ows(coding.substr(comma == std::string::npos ? 0 : comma + 1));
      if (final != "chunked") {
        fail(h, "request Transfer-Encoding must end in chunked for reliable framing", 400);
      } else if (coding != "chunked") {
        fail(h, "Transfer-Encoding: " + h.transfer_encoding +
                    " includes a transfer coding this edge cannot decode", 501);
      } else if (h.version != "HTTP/1.1") {
        fail(h, "chunked Transfer-Encoding requires HTTP/1.1 on this edge", 400);
      } else {
        h.chunked = true;
      }
    }
  }
  return h;
}

struct ChunkFrame {
  enum class State { NeedMore, Complete, Error } state{State::NeedMore};
  std::string error;
  int status{400};
};

struct BodyBuffer {
  std::shared_ptr<IngressPayload> payload;
  std::string legacy;
  explicit BodyBuffer(const std::shared_ptr<IngressBacking>& backing)
      : payload(backing ? std::make_shared<IngressPayload>(backing) : nullptr) {}
  void append(std::string_view part) {
    if (payload) payload->bytes.append(part);
    else legacy.append(part);
  }
  void publish(HttpRequest& request) {
    request.payload = std::move(payload);
    request.body = std::move(legacy);
  }
};

// One bounded decoder for both the socket loop and the free parser. The
// terminating zero chunk and its trailer CRLF, not peer close, end the body.
ChunkFrame scan_chunked(std::string_view raw, std::size_t start,
                        std::uint64_t max_body_bytes, BodyBuffer* body = nullptr) {
  ChunkFrame out;
  const auto fail_chunk = [&out](std::string why, int status) {
    out.state = ChunkFrame::State::Error;
    out.error = std::move(why);
    out.status = status;
  };
  if (start > raw.size()) return out;
  const std::uint64_t wire_limit = max_body_bytes > (~std::uint64_t{0} - 65536u)
                                       ? ~std::uint64_t{0} : max_body_bytes + 65536u;
  if (static_cast<std::uint64_t>(raw.size() - start) > wire_limit) {
    fail_chunk("chunked wire body exceeds decoded limit plus 65536 framing byte(s)", 413);
    return out;
  }
  std::size_t pos = start;
  std::uint64_t decoded = 0;
  while (true) {
    const std::size_t eol = raw.find("\r\n", pos);
    if (eol == std::string::npos) {
      if (raw.size() - pos > 4096u)
        fail_chunk("chunk-size line exceeds 4096 byte(s)", 431);
      return out;
    }
    if (eol - pos > 4096u) {
      fail_chunk("chunk-size line exceeds 4096 byte(s)", 431);
      return out;
    }
    const std::size_t semi = raw.find(';', pos);
    const std::size_t digits_end = (semi != std::string::npos && semi < eol) ? semi : eol;
    if (digits_end == pos) {
      fail_chunk("chunk-size must contain hexadecimal digits", 400);
      return out;
    }
    std::uint64_t size = 0;
    for (std::size_t i = pos; i < digits_end; ++i) {
      const unsigned char c = static_cast<unsigned char>(raw[i]);
      const unsigned digit = c >= '0' && c <= '9' ? c - '0'
                           : c >= 'a' && c <= 'f' ? c - 'a' + 10u
                           : c >= 'A' && c <= 'F' ? c - 'A' + 10u : 16u;
      if (digit == 16u || size > (~std::uint64_t{0} - digit) / 16u) {
        fail_chunk("invalid or overflowing hexadecimal chunk-size", 400);
        return out;
      }
      size = size * 16u + digit;
    }
    for (std::size_t i = digits_end; i < eol; ++i) {
      const unsigned char c = static_cast<unsigned char>(raw[i]);
      if (c < 0x20u || c == 0x7fu) {
        fail_chunk("invalid control byte in chunk extension", 400);
        return out;
      }
    }
    pos = eol + 2u;
    if (size > max_body_bytes - decoded) {
      fail_chunk("decoded chunked body exceeds max_body_bytes", 413);
      return out;
    }
    if (size != 0) {
      if (size > ~std::uint64_t{0} - 2u) {
        fail_chunk("chunk-size cannot include its CRLF without overflowing", 400);
        return out;
      }
      if (static_cast<std::uint64_t>(raw.size() - pos) < size + 2u) return out;
      const std::size_t n = static_cast<std::size_t>(size);
      if (raw[pos + n] != '\r' || raw[pos + n + 1u] != '\n') {
        fail_chunk("chunk-data is not followed by CRLF", 400);
        return out;
      }
      decoded += size;
      if (body) body->append(raw.substr(pos, n));
      pos += n + 2u;
      continue;
    }
    const std::size_t trailer_start = pos;
    while (true) {
      const std::size_t end = raw.find("\r\n", pos);
      if (end == std::string::npos) {
        if (raw.size() - trailer_start > 16384u)
          fail_chunk("chunked trailer section exceeds 16384 byte(s)", 431);
        return out;
      }
      if (end - trailer_start > 16384u) {
        fail_chunk("chunked trailer section exceeds 16384 byte(s)", 431);
        return out;
      }
      if (end == pos) {
        pos = end + 2u;
        if (pos != raw.size()) {
          fail_chunk("HTTP pipelining after chunked body is not implemented", 501);
        } else {
          out.state = ChunkFrame::State::Complete;
        }
        return out;
      }
      const std::string line(raw.substr(pos, end - pos));
      const std::size_t colon = line.find(':');
      if (colon == std::string::npos || colon == 0 ||
          line[0] == ' ' || line[0] == '\t') {
        fail_chunk("malformed chunked trailer field", 400);
        return out;
      }
      for (std::size_t i = 0; i < line.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (c < 0x20u && c != '\t') {
          fail_chunk("invalid control byte in chunked trailer", 400);
          return out;
        }
        if (i < colon && !(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z') &&
            !(c >= '0' && c <= '9') && c != '-') {
          fail_chunk("invalid chunked trailer field name", 400);
          return out;
        }
      }
      const std::string name = ascii_lower(line.substr(0, colon));
      if (name == "content-length" || name == "transfer-encoding" ||
          name == "host" || name == "trailer" || name == "connection" || name == "x-kps-freeform" ||
          name == "x-annul-adapter" || name == "x-request-id") {
        fail_chunk("framing or routing field is forbidden in chunked trailer", 400);
        return out;
      }
      pos = end + 2u;
    }
  }
}

bool method_carries_body(const std::string& method) {
  return method == "POST" || method == "PUT" || method == "PATCH";
}

const char* reason_phrase(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 417: return "Expectation Failed";
    case 431: return "Request Header Fields Too Large";
    case 499: return "Request Cancelled";
    case 500: return "Internal Server Error";
    case 504: return "Gateway Timeout";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    default: return "Unspecified";
  }
}

// ---- socket helpers ---------------------------------------------------------------------------

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;  // macOS: SO_NOSIGPIPE is set per-socket instead.
#endif

enum class ReadOutcome { Data, PeerClosed, TimedOut, Failed, BackingBusy };

ReadOutcome read_some(int fd, std::pmr::string& into, std::size_t want) {
  char buf[4096];
  const std::size_t n_want = want < sizeof(buf) ? want : sizeof(buf);
  while (true) {
    const ssize_t n = ::recv(fd, buf, n_want, 0);
    if (n > 0) {
      try { into.append(buf, static_cast<std::size_t>(n)); }
      catch (const IngressCapacity&) { return ReadOutcome::BackingBusy; }
      return ReadOutcome::Data;
    }
    if (n == 0) return ReadOutcome::PeerClosed;
    if (errno == EINTR) continue;  // a signal is not a client
    if (errno == EAGAIN || errno == EWOULDBLOCK) return ReadOutcome::TimedOut;
    return ReadOutcome::Failed;
  }
}

bool send_all(int fd, const std::string& data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, kSendFlags);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;  // includes EPIPE: the caller left, and that is not our error to retry
  }
  return true;
}

bool send_chunk(int fd, const std::string& data) {
  char size[32];
  const int n = std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
  if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(size)) return false;
  return send_all(fd, std::string(size, static_cast<std::size_t>(n))) &&
         send_all(fd, data) && send_all(fd, "\r\n");
}

void set_fd_timeout(int fd, int ms, int optname) {
  if (ms <= 0) return;
  struct timeval tv {};
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  (void)::setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
}

// Deliver the refusal before closing unread request bytes. An immediate close
// can reset TCP while a client is still sending its body, hiding the typed503.
// This is bounded wire disposal, never waiting for generation capacity.
void finish_refused_connection(int fd, std::uint64_t max_body_bytes) {
  (void)::shutdown(fd, SHUT_WR);
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(kAcceptPollTickMs);
  const auto limit=std::min<std::uint64_t>(max_body_bytes,UINT64_MAX-kMaxHeaderBytes)+kMaxHeaderBytes;
  std::uint64_t drained=0;
  char discard[4096];
  while(drained<limit) {
    const auto left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
    if(left<=0) return;
    struct pollfd input{fd,POLLIN,0};
    const auto ready=::poll(&input,1,int(left));
    if(ready<0 && errno==EINTR) continue;
    if(ready<=0) return;
    const auto n=::recv(fd,discard,std::min<std::uint64_t>(sizeof(discard),limit-drained),MSG_DONTWAIT);
    if(n>0) {drained+=std::uint64_t(n);continue;}
    if(n<0 && (errno==EINTR || errno==EAGAIN || errno==EWOULDBLOCK)) continue;
    return;
  }
}

}  // namespace

// ---- framing (testable without a socket) -------------------------------------------------------

static HttpRequest parse_ingress(std::string_view raw, std::uint64_t max_body_bytes,
                                const std::shared_ptr<IngressBacking>& backing) {
  HttpRequest req;
  const HeaderView h = scan_headers(raw);
  req.method = h.method;
  req.target = h.target;
  req.content_type = h.content_type;
  req.freeform_raw = h.freeform_raw;
  req.caller_request_id = h.caller_request_id;
  req.vellum_hop_envelope = h.vellum_hop_envelope;
  req.adapter_header = h.adapter_header;

  const auto refuse = [&req](std::string why, int status) {
    req.ok = false;
    req.refusal = std::move(why);
    req.refusal_status = status;
  };

  if (!h.error.empty()) {
    refuse(h.error, h.error_status);
    return req;
  }
  if (!h.have_terminator) {
    refuse("incomplete request: no CRLFCRLF header terminator found in " +
               std::to_string(raw.size()) + " received byte(s)",
           400);
    return req;
  }
  if (h.version.rfind("HTTP/1.", 0) != 0) {
    refuse("HTTP version \"" + h.version +
               "\" is not supported: the KPS Serve edge speaks HTTP/1.1 only -- no HTTP/2, no "
               "HTTP/3, no TLS, no protocol upgrade",
           505);
    return req;
  }
  if (!h.content_encoding.empty() && ascii_lower(h.content_encoding) != "identity") {
    refuse("Content-Encoding: " + h.content_encoding +
               " is not implemented by the KPS Serve edge -- no compression is supported. Send an "
               "identity-encoded body.",
           415);
    return req;
  }
  if (h.chunked) {
    BodyBuffer body(backing);
    ChunkFrame frame = scan_chunked(raw, h.body_offset, max_body_bytes, &body);
    if (frame.state == ChunkFrame::State::Error) {
      refuse(frame.error, frame.status);
      return req;
    }
    if (frame.state != ChunkFrame::State::Complete) {
      refuse("truncated chunked body: terminating zero chunk and trailer CRLF not received", 400);
      return req;
    }
    body.publish(req);
    req.ok = true;
    return req;
  }
  if (!h.has_content_length) {
    if (method_carries_body(h.method)) {
      refuse("Content-Length is required for a " + h.method +
                 " request: the KPS Serve edge does not implement chunked transfer-encoding and "
                 "will never guess a body length",
             411);
      return req;
    }
  } else if (h.content_length_bad) {
    refuse("Content-Length value \"" + h.content_length_raw +
               "\" is not a non-negative decimal integer that fits 64 bits",
           400);
    return req;
  }

  if (h.content_length > max_body_bytes) {
    refuse("declared Content-Length of " + std::to_string(h.content_length) +
               " byte(s) exceeds this edge's max_body_bytes limit of " +
               std::to_string(max_body_bytes) + " byte(s)",
           413);
    return req;
  }

  const std::uint64_t available = static_cast<std::uint64_t>(raw.size() - h.body_offset);
  if (available < h.content_length) {
    refuse("truncated body: Content-Length declared " + std::to_string(h.content_length) +
               " byte(s) but only " + std::to_string(available) + " byte(s) were received",
           400);
    return req;
  }
  if (available > h.content_length) {
    refuse("HTTP pipelining is not implemented by the KPS Serve edge: " +
               std::to_string(available - h.content_length) +
               " byte(s) followed the framed request. Send one request per connection.",
           501);
    return req;
  }

  if (h.content_length) {
    BodyBuffer body(backing);
    body.append(raw.substr(h.body_offset, static_cast<std::size_t>(h.content_length)));
    body.publish(req);
  }
  req.ok = true;
  return req;
}

HttpRequest parse_http_request(std::string_view raw, std::uint64_t max_body_bytes) {
  return parse_ingress(raw, max_body_bytes, {});
}

std::string format_http_response(int status, const std::string& body,
                                 const std::string& content_type,const ResponseHeaders& headers,
                                 bool keep_alive) {
  std::string out;
  out.reserve(body.size() + 160);
  out += "HTTP/1.1 ";
  out += std::to_string(status);
  out += ' ';
  out += reason_phrase(status);
  out += "\r\nContent-Type: ";
  out += content_type;
  out += "\r\nContent-Length: ";
  out += std::to_string(body.size());
  out += keep_alive ? "\r\nConnection: keep-alive\r\n" : "\r\nConnection: close\r\n";
  out += response_header_wire(headers);
  out += "\r\n";
  out += body;
  return out;
}

// ---- the edge ----------------------------------------------------------------------------------

HttpEdge::HttpEdge(HttpEdgeConfig cfg) : cfg_(std::move(cfg)),
    ingress_(cfg_.max_wire_heap_bytes ? std::make_shared<IngressBacking>(cfg_.max_wire_heap_bytes) : nullptr) {}

HttpEdge::~HttpEdge() {
  stop_.store(true);
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

bool HttpEdge::start(std::string* err) {
  const auto set_err = [err](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  if (listen_fd_ >= 0) return set_err("http edge already started");

  struct in_addr addr4 {};
  if (cfg_.host.empty() || ::inet_pton(AF_INET, cfg_.host.c_str(), &addr4) != 1) {
    // No DNS. A serving edge that resolves names has a dependency on the network to answer the
    // question "what am I bound to", and the answer must be knowable offline.
    return set_err("host \"" + cfg_.host +
                   "\" is not a numeric IPv4 address; hostname resolution is not implemented");
  }

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return set_err(std::string("socket() failed: ") + std::strerror(errno));

  const int one = 1;
  if (::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
    const std::string m = std::string("setsockopt(SO_REUSEADDR) failed: ") + std::strerror(errno);
    ::close(fd);
    return set_err(m);
  }

  struct sockaddr_in sa {};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(cfg_.port);
  sa.sin_addr = addr4;
  if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&sa), sizeof(sa)) != 0) {
    const std::string m = "bind(" + cfg_.host + ":" + std::to_string(cfg_.port) +
                          ") failed: " + std::strerror(errno);
    ::close(fd);
    return set_err(m);
  }
  if (::listen(fd, cfg_.backlog > 0 ? cfg_.backlog : 1) != 0) {
    const std::string m = std::string("listen() failed: ") + std::strerror(errno);
    ::close(fd);
    return set_err(m);
  }

  // Port 0 means "the kernel picks"; the caller (and every test) must be told which one, so the
  // bound port is read back rather than echoed from the config.
  struct sockaddr_in bound {};
  socklen_t bound_len = sizeof(bound);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &bound_len) != 0) {
    const std::string m = std::string("getsockname() failed: ") + std::strerror(errno);
    ::close(fd);
    return set_err(m);
  }
  bound_port_ = ntohs(bound.sin_port);
  listen_fd_ = fd;
  stop_.store(false);
  if (cfg_.control_port) {
    auto private_cfg = cfg_;
    private_cfg.host = "127.0.0.1";
    private_cfg.port = *cfg_.control_port;
    private_cfg.control_port.reset();
    private_cfg.workers = 2;
    private_cfg.backlog = 8;
    private_cfg.max_body_bytes = std::min<std::uint64_t>(cfg_.max_body_bytes, 16384);
    private_cfg.read_timeout_ms = 2000;
    control_ = std::make_unique<HttpEdge>(private_cfg);
    control_->control_only_ = true;
    control_->parent_stop_ = &stop_;
    control_->slots_ = slots_;
    control_->props_ = props_;
    control_->interweave_ = interweave_;
    control_->model_utility_ = model_utility_;
    control_->health_ = health_;
    control_->health_note_ = health_note_;
    std::string control_error;
    if (!control_->start(&control_error)) {
      control_.reset();
      ::close(listen_fd_);
      listen_fd_ = -1;
      bound_port_ = 0;
      return set_err("private control listener: " + control_error);
    }
  }
  if (err) err->clear();
  return true;
}

void HttpEdge::stop() {
  // Only an atomic store, so this is safe from another thread AND from a signal handler
  // (std::atomic<bool> is lock-free on every platform we serve). The accept loop notices within
  // one poll tick; the listening fd is closed by the destructor, never from another thread, so a
  // freshly-accepted connection can never inherit a recycled descriptor number mid-close.
  stop_.store(true);
}

void HttpEdge::serve_forever() {
  if (listen_fd_ < 0) return;
  struct ControlJoin {
    std::atomic<bool>& stop;
    std::thread thread;
    ~ControlJoin() { stop.store(true); if (thread.joinable()) thread.join(); }
  } control_join{stop_, {}};
  if (control_) control_join.thread = std::thread([this] { control_->serve_forever(); });

  // Slot admission is REAL, not bypassed: every accepted connection acquires a ServeSlot before a
  // A ready request needs a real worker; idle persistent sockets do not.
  const std::uint64_t n_workers = cfg_.workers == 0 ? 1 : cfg_.workers;
  struct Socket {
    explicit Socket(int value) : fd(value) {}
    ~Socket() { ::close(fd); }
    int fd;
  };
  struct ActiveCount {
    explicit ActiveCount(std::atomic<std::uint64_t>& value) : count(value) {
      count.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ActiveCount() { count.fetch_sub(1, std::memory_order_acq_rel); }
    std::atomic<std::uint64_t>& count;
  };
  struct Wake {
    int fds[2]{-1,-1};
    ~Wake() { for (int fd : fds) if (fd >= 0) ::close(fd); }
    bool start() {
      if (::pipe(fds) != 0) return false;
      for (int fd : fds) {
        if (::fcntl(fd, F_SETFL, O_NONBLOCK) < 0 ||
            ::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) return false;
      }
      return true;
    }
  } wake;
  using Clock = std::chrono::steady_clock;
  struct Parked {
    std::shared_ptr<Socket> wire;
    Clock::time_point until;
    unsigned turns;
  };
  const bool persistent = cfg_.keep_alive_idle_ms > 0 && wake.start();
  const auto idle_limit = std::min<std::uint64_t>(n_workers, 32) * 2;
  constexpr unsigned max_turns = 32;
  std::mutex idle_mutex;
  std::vector<Parked> idle;
  ServeSlotPool slots(n_workers);
  EdgeWorkerPool pool(&slots, n_workers);

  const auto submit = [&](std::shared_ptr<Socket> wire, unsigned turns) {
    const auto reusable = std::make_shared<bool>(false);
    auto active = std::make_shared<ActiveCount>(inflight_connections_);
    const bool may_reuse = persistent && turns > 1;
    if (pool.submit([this, wire, reusable, may_reuse] {
          handle_conn(wire->fd, may_reuse, *reusable);
        }, 0, [&, wire, reusable, turns, active=std::move(active)]() mutable {
          active.reset();
          if (!*reusable || stop_requested()) return;
          {
            std::lock_guard<std::mutex> lock(idle_mutex);
            if (idle.size() >= idle_limit) return;
            idle.push_back({wire, Clock::now()+std::chrono::milliseconds(cfg_.keep_alive_idle_ms), turns-1});
          }
          const unsigned char byte = 1;
          (void)::write(wake.fds[1], &byte, 1);  // full pipe is already a wake
        })) return;
    const std::string body = edge_error_json(
        "no serve slot is available: all " + std::to_string(slots.size()) +
            " KPS Serve edge slots are busy (" + std::to_string(n_workers) +
            " worker(s)). Gateway owns queueing; this edge does not wait for capacity.",
        code_for_status(503), true);
    (void)send_all(wire->fd, format_http_response(503, body));
    finish_refused_connection(wire->fd,cfg_.max_body_bytes);
  };

  while (!stop_requested()) {
    std::vector<pollfd> watched{{listen_fd_, POLLIN, 0}};
    std::vector<Parked> snapshot;
    if (persistent) {
      watched.push_back({wake.fds[0], POLLIN, 0});
      std::lock_guard<std::mutex> lock(idle_mutex);
      const auto now = Clock::now();
      idle.erase(std::remove_if(idle.begin(), idle.end(),
          [now](const Parked& item) { return item.until <= now; }), idle.end());
      snapshot = idle;
      for (const auto& item : snapshot) watched.push_back({item.wire->fd, POLLIN, 0});
    }
    const int pr = ::poll(watched.data(), watched.size(), kAcceptPollTickMs);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0 || stop_requested()) continue;
    if (persistent) {
      if (watched[1].revents & POLLIN) {
        char bytes[64];
        while (::read(wake.fds[0], bytes, sizeof(bytes)) > 0) {}
      }
      for (std::size_t i=0; i<snapshot.size(); ++i) {
        const auto events = watched[i+2].revents;
        if (!events) continue;
        auto& item = snapshot[i];
        {
          std::lock_guard<std::mutex> lock(idle_mutex);
          idle.erase(std::remove_if(idle.begin(), idle.end(), [&](const Parked& candidate) {
            return item.wire == candidate.wire;
          }), idle.end());
        }
        if ((events & POLLIN) && !(events & (POLLERR|POLLNVAL)) && Clock::now()<item.until) {
          char byte;
          if (::recv(item.wire->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) > 0)
            submit(std::move(item.wire), item.turns);
        }
      }
    }
    if (!(watched[0].revents & POLLIN)) continue;
    const int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK ||
          errno == EMFILE || errno == ENFILE) continue;
      break;
    }
    std::shared_ptr<Socket> wire;
    try { wire=std::make_shared<Socket>(cfd); }
    catch (...) { ::close(cfd); continue; }
    set_fd_timeout(cfd, cfg_.read_timeout_ms, SO_RCVTIMEO);
    set_fd_timeout(cfd, cfg_.read_timeout_ms, SO_SNDTIMEO);
    {
      const int one = 1;
      (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
      (void)::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    }
    submit(std::move(wire), max_turns);
  }

  stop_.store(true);
  pool.stop();  // drain in-flight work before the loop-local slots/pool die
}

void HttpEdge::handle_conn(int fd, bool may_reuse, bool& reusable) {
  if (fd < 0) return;

  bool keep_alive = false;
  const auto quiet_wire = [fd] {
    char byte;
    const auto n=::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
  };
  const auto send_reply = [&](int status, const std::string& body,
                             const std::string& type = "application/json",
                             const ResponseHeaders& headers = ResponseHeaders{}) {
    const bool keep = keep_alive && status >= 200 && status < 300 && quiet_wire();
    reusable = send_all(fd, format_http_response(status, body, type, headers, keep)) && keep;
  };
  const auto reply = [&](int status, const std::string& message) {
    send_reply(status, edge_error_json(message, code_for_status(status)));
  };

  // 1) Read until the header terminator. Bounded, so a client cannot make us buffer forever.
  std::pmr::string raw(ingress_ ? ingress_.get() : std::pmr::new_delete_resource());
  const auto read_wire = [&](std::size_t want) {
    const auto outcome = read_some(fd, raw, want);
    if (outcome == ReadOutcome::BackingBusy) reply(503, "request wire backing is busy; retry after another request drains");
    return outcome;
  };
  while (raw.find("\r\n\r\n") == std::string::npos) {
    if (raw.size() > kMaxHeaderBytes) {
      reply(431, "header block exceeds this edge's limit of " + std::to_string(kMaxHeaderBytes) +
                     " byte(s) before the CRLFCRLF terminator");
      return;
    }
    const ReadOutcome r = read_wire(4096);
    if (r == ReadOutcome::Data) continue;
    if (r == ReadOutcome::PeerClosed) {
      // A bare connect-and-close is a liveness probe, not a request. Answering it with a refusal
      // body would be noise; there is nothing to refuse.
      if (raw.empty()) return;
      reply(400, "connection closed before the CRLFCRLF header terminator was received (" +
                     std::to_string(raw.size()) + " byte(s) read)");
      return;
    }
    if (r == ReadOutcome::TimedOut) {
      reply(408, "no complete request header received within read_timeout_ms=" +
                     std::to_string(cfg_.read_timeout_ms));
      return;
    }
    return;  // socket failed; nothing can be said on it
  }

  // 2) Learn body framing from the SAME scanners the free parser uses. A
  // refusal-worthy header is never read past, and chunked ends only at its
  // terminating zero chunk plus trailer CRLF, never at peer close.
  const HeaderView head = scan_headers(raw);
  if (head.error.empty() && head.chunked) {
    if (head.expect_continue &&
        scan_chunked(raw, head.body_offset, cfg_.max_body_bytes).state ==
            ChunkFrame::State::NeedMore &&
        !send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return;
    while (true) {
      const ChunkFrame frame = scan_chunked(raw, head.body_offset, cfg_.max_body_bytes);
      if (frame.state == ChunkFrame::State::Complete ||
          frame.state == ChunkFrame::State::Error) break;
      const ReadOutcome r = read_wire(4096);
      if (r == ReadOutcome::Data) continue;
      if (r == ReadOutcome::BackingBusy) return;
      if (r == ReadOutcome::TimedOut) {
        reply(408, "chunked body was not fully received within read_timeout_ms=" +
                       std::to_string(cfg_.read_timeout_ms));
        return;
      }
      break;  // parser names a truncated body after peer close or read failure
    }
  } else if (head.error.empty() && !head.content_length_bad && head.has_content_length &&
      head.content_length <= cfg_.max_body_bytes && head.transfer_encoding.empty()) {
    const std::uint64_t need = static_cast<std::uint64_t>(head.body_offset) + head.content_length;
    // A client may wait for this interim response before sending any body bytes.
    // Refuse malformed/oversize framing first; never invite a body we will reject.
    if (head.expect_continue && static_cast<std::uint64_t>(raw.size()) < need &&
        !send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return;
    while (static_cast<std::uint64_t>(raw.size()) < need) {
      const std::size_t remaining = static_cast<std::size_t>(need - raw.size());
      const ReadOutcome r = read_wire(remaining);
      if (r == ReadOutcome::Data) continue;
      if (r == ReadOutcome::BackingBusy) return;
      if (r == ReadOutcome::TimedOut) {
        reply(408, "body of " + std::to_string(head.content_length) +
                       " byte(s) was not fully received within read_timeout_ms=" +
                       std::to_string(cfg_.read_timeout_ms));
        return;
      }
      break;  // peer closed or failed: let the parser name it as a truncated body
    }
  }

  // 3) One verdict, from the free function that tests exercise without a socket.
  HttpRequest req;
  try {
    req = parse_ingress(raw, cfg_.max_body_bytes, ingress_);
  } catch (const IngressCapacity&) {
    reply(503, "request wire backing is busy while decoding the body; retry after another request drains");
    return;
  }
  std::pmr::string(raw.get_allocator()).swap(raw); // Wire custody ends before provider or SSE lifetime.
  if (!req.ok) {
    reply(req.refusal_status, req.refusal);
    return;
  }
  keep_alive = may_reuse && !stop_requested() && head.version == "HTTP/1.1" && !head.connection_close;
  if (control_only_ && req.target != "/health" && req.target != "/slots" && req.target != "/props" &&
          req.target != "/slots/evict" && req.target != "/cache/reclaim" && !interweave_route(req.target)) {
    reply(403, "private control listener does not admit generation or other routes");
    return;
  }
  const bool observer = interweave_route(req.target);
  req.request_id = (control_only_ || observer) ? 0 : allocate_request_id();
  if (!req.request_id && !control_only_ && !observer) {
    reply(503, "Annul edge request identity space exhausted for this serve generation; restart under a new explicit generation");
    return;
  }

  if (req.target == "/v1/audio/voices") {
    if (req.method != "GET") { reply(405, req.method + " is not allowed on /v1/audio/voices; GET is required"); return; }
    if (!audio_voices_) { reply(503, "Biweave voice shelf is not configured"); return; }
    send_reply(200, audio_voices_(), "application/json");
    return;
  }

  if (req.target == "/v1/audio/speech") {
    if (req.method != "POST") { reply(405, req.method + " is not allowed on /v1/audio/speech; POST is required"); return; }
    if (!audio_speech_) { reply(503, "Biweave TTS sidecar is not configured (--biweave-tts-url)"); return; }
    PeerResetWatch peer(fd);
    req.transport_cancelled = peer.probe();
    try {
      const HttpRouteResponse result = audio_speech_(std::move(req));
      if (result.status < 200 || result.status > 599 || result.content_type.empty()) {
        reply(500, "audio speech handler returned an invalid HTTP response"); return;
      }
      send_reply(result.status, result.body, result.content_type);
    } catch (const std::exception&) {
      reply(502, "Biweave TTS sidecar synthesis failed");
    } catch (...) {
      reply(503, "audio speech handler unavailable");
    }
    return;
  }

  if (req.target == "/v1/audio/transcriptions") {
    if (req.method != "POST") { reply(405, req.method + " is not allowed on /v1/audio/transcriptions; POST is required"); return; }
    if (!audio_transcriptions_) { reply(503, "Biweave audio transcription handler is not configured"); return; }
    PeerResetWatch peer(fd);
    req.transport_cancelled = peer.probe();
    try {
      const HttpRouteResponse result = audio_transcriptions_(std::move(req));
      if (result.status < 200 || result.status > 599 || result.content_type.empty()) {
        reply(500, "audio transcription handler returned an invalid HTTP response"); return;
      }
      send_reply(result.status, result.body, result.content_type);
    } catch (const std::exception&) {
      reply(500, "audio transcription handler failed");
    } catch (...) {
      reply(503, "audio transcription handler unavailable");
    }
    return;
  }

  if (req.target == "/tokenize" || req.target == "/apply-template" ||
      req.target == "/cache/reclaim" || req.target == "/slots/evict") {
    if (req.method != "POST") { reply(405, req.target + " requires POST"); return; }
    if ((req.target == "/cache/reclaim" || req.target == "/slots/evict") &&
            (cfg_.host != "127.0.0.1" || control_)) {
      reply(403, "mutating native controls require a dedicated loopback-native listener"); return;
    }
    if (!model_utility_) { reply(503, "model utility handler is not wired into this edge"); return; }
    try {
      const auto result = model_utility_(std::move(req));
      if (result.status < 200 || result.status > 599 || result.content_type.empty()) {
        reply(500, "model utility handler returned an invalid HTTP response"); return;
      }
      send_reply(result.status, result.body, result.content_type);
    } catch (...) { reply(503, "model utility unavailable"); }
    return;
  }

  if (req.target.starts_with("/v1/dory/")) {
    if (req.method != "POST") {
      reply(405, req.method + " is not allowed on " + req.target + "; POST is required");
      return;
    }
    if (!dory_request_) {
      reply(404, "Dory route \"" + req.target + "\" is not enabled on this Serve profile");
      return;
    }
    PeerResetWatch peer(fd);
    req.transport_cancelled = peer.probe();
    try {
      const auto result = dory_request_(std::move(req));
      if (result.status < 200 || result.status > 599 || result.content_type.empty()) {
        reply(500, "Dory request handler returned an invalid HTTP response");
        return;
      }
      send_reply(result.status, result.body, result.content_type);
    } catch (...) {
      reply(503, "Dory request handler unavailable");
    }
    return;
  }

  if (req.target == "/v1/chat/completions" || req.target == "/v1/completions" ||
      req.target == "/completion" ||
      req.target == "/v1/systemone" || req.target == "/v1/decisions" ||
      req.target == "/v1/embeddings" || req.target == "/v1/rerank" ||
      req.target == "/rerank") {
    const bool is_completion = (req.target == "/completion" || req.target == "/v1/completions");
    const bool is_systemone = (req.target == "/v1/systemone");
    const bool is_decisions = (req.target == "/v1/decisions");
    const bool is_embeddings = (req.target == "/v1/embeddings");
    const bool is_rerank = (req.target == "/v1/rerank" || req.target == "/rerank");
    const auto& handler = is_completion ? completion_request_
                        : is_systemone  ? systemone_request_
                        : is_decisions  ? decisions_request_
                        : is_embeddings ? embeddings_request_
                        : is_rerank     ? rerank_request_
                                        : chat_request_;
    const bool has_compat_chat = (!is_completion && !is_systemone && !is_decisions && !is_embeddings && !is_rerank && static_cast<bool>(chat_));
    if (req.method != "POST") {
      reply(405, req.method + " is not allowed on " + req.target + "; POST is the only method "
                              "this edge implements for it");
      return;
    }
    if (!handler && !has_compat_chat) {
      reply(503, "no handler is wired into this KPS Serve edge for " + req.target);
      return;
    }
    http_edge_chat_admitted(req.body_view().size());
    PeerResetWatch peer(fd);
    req.transport_cancelled = peer.probe();
    // Verbatim: the edge frames bytes and never edits a policy decision, including a 409 refuse.
    const ChatPathResult r = handler ? handler(std::move(req)) :
        (req.payload ? chat_(std::string(req.body_view())) : chat_(req.body));
    req.payload.reset(); // Compatibility handlers may observe rather than take the payload.
    http_edge_chat_completed(r.http_status, r.body.size());
    if (r.stream) {
      if (r.http_status != 200) {
        r.stream->cancel();
        reply(500, "stream handler returned a non-200 start status");
        return;
      }
      std::string decision_headers;
      try {decision_headers=response_header_wire(r.response_headers);}
      catch(...) {r.stream->cancel();reply(500,"invalid response decision headers");return;}
      const bool keep_stream = keep_alive && quiet_wire();
      const std::string head =
          "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
          "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n"
          + std::string(keep_stream ? "Connection: keep-alive\r\n" : "Connection: close\r\n")
          + decision_headers + "\r\n";
      if (!send_all(fd, head)) { r.stream->cancel(); return; }
      std::string event;
      while (r.stream->next(&event)) {
        if (event.empty()) continue;
        if (!send_chunk(fd, event)) { r.stream->cancel(); return; }
      }
      const bool keep_after_terminal = keep_stream && quiet_wire();
      reusable = send_all(fd, "0\r\n\r\n") && keep_after_terminal;
      return;
    }
    try {send_reply(r.http_status,r.body,"application/json",r.response_headers);}
    catch(...) {reply(500,"invalid response decision headers");}
    return;
  }

  if(req.target=="/v1/models"){
    if(req.method!="GET"){reply(405,"/v1/models is read-only; GET is the only supported method");return;}
    if(!models_){reply(503,"loaded-model discovery is not wired into this edge");return;}
    const auto body=models_();if(body.empty()){reply(503,"loaded-model discovery returned no snapshot");return;}
    send_reply(200,body);return;
  }

  if (req.target == "/lora-adapters") {
    if (!lora_adapters_) { reply(404, "LoRA discovery is not enabled on this Serve profile"); return; }
    if (req.method != "GET") { reply(405, "LoRA defaults are startup-owned; use request lora for activation"); return; }
    const auto body = lora_adapters_();
    if (body.empty()) { reply(503, "LoRA discovery returned no snapshot"); return; }
    send_reply(200, body); return;
  }

  if (req.target == "/v1/annul/qualification/runtime" ||
      req.target == "/v1/annul/qualification/requests") {
    const auto & handler = req.target == "/v1/annul/qualification/runtime"
        ? qualification_.runtime : qualification_.requests;
    if (!handler) { reply(404, "qualification-only route is not enabled on this Serve profile"); return; }
    if (req.method != "GET") { reply(405, "qualification runtime/requests routes are read-only; GET is required"); return; }
    try {
      const HttpRouteResponse response = handler();
      if (response.status < 200 || response.status > 599 || response.content_type.empty()) {
        reply(500, "qualification read-only handler returned an invalid HTTP response");
        return;
      }
      send_reply(response.status, response.body, response.content_type);
    } catch (...) {
      reply(503, "qualification snapshot failed; no runtime census was accepted");
    }
    return;
  }

  if (req.target == "/v1/annul/qualification/cancel") {
    if (!qualification_.cancel) { reply(404, "qualification-only route is not enabled on this Serve profile"); return; }
    if (req.method != "POST") { reply(405, "qualification cancellation requires POST"); return; }
    try {
      const HttpRouteResponse response = qualification_.cancel(req);
      if (response.status < 200 || response.status > 599 || response.content_type.empty()) {
        reply(500, "qualification cancellation handler returned an invalid HTTP response");
        return;
      }
      send_reply(response.status, response.body, response.content_type);
    } catch (...) {
      reply(503, "qualification cancellation could not establish a producer terminal; custody is unknown");
    }
    return;
  }
  if (interweave_route(req.target)) {
    if (req.method != "GET") {
      reply(405, req.method + " is not allowed on /v1/annul/interweave; GET is the only method "
                              "this edge implements for runtime sight");
      return;
    }
    if (!interweave_) {
      reply(503, "Interweave sight is not wired into this KPS Serve edge");
      return;
    }
    const std::string body = interweave_();
    if (body.empty()) {
      reply(503, "Interweave sight returned no snapshot");
      return;
    }
    send_reply(200, body);
    return;
  }

  if (req.target == "/slots" || req.target == "/props") {
    const auto& snapshot = req.target == "/props" ? props_ : slots_;
    const std::string subject = req.target == "/props" ? "native serving properties" : "native slot ownership";
    if (req.method != "GET") { reply(405, req.target + " is read-only; GET is the only supported method"); return; }
    if (!snapshot) { reply(503, subject + " is not wired into this edge"); return; }
    try {
      const auto body = snapshot();
      if (body.empty()) { reply(503, subject + " returned no snapshot"); return; }
      send_reply(200, body);
    } catch (const std::exception&) { reply(503, subject + " snapshot unavailable"); }
    return;
  }

  if (req.target == "/health") {
    if (req.method != "GET") {
      reply(405, req.method + " is not allowed on /health; GET is the only method this edge "
                              "implements for it (HEAD is not implemented)");
      return;
    }
    if (health_) {
      try {
        std::string custom = health_();
        if (!custom.empty()) {
          if (const size_t end = custom.find_last_not_of(" \r\n\t"); end != std::string::npos && custom[end] == '}') {
            const bool bare = custom.find_first_not_of(" \r\n\t", custom.find('{') + 1) == end;
            custom.insert(end, std::string(bare ? "" : ",") + "\"commit\":\"" + std::string(keel::annul_commit()) + "\"");
          }
          send_reply(200, custom);
          return;
        }
      } catch (const std::exception&) {
        reply(503, "health handler unavailable");
        return;
      }
    }
    std::string body = "{\"service\":\"kps_serve\",\"status\":\"listening\",\"port\":" +
                       std::to_string(bound_port_);
    if (!health_note_.empty()) {
      // The edge reports the note; it does not invent one. An absent note is reported as absent.
      body += ",\"note\":\"" + json_escape(health_note_) + "\"";
    }
    body += ",\"commit\":\"" + std::string(keel::annul_commit()) + "\"}";
    send_reply(200, body);
    return;
  }

  reply(404, "unknown route \"" + req.target +
                 "\"; this edge serves POST /v1/chat/completions, POST /completion, POST /v1/audio/speech, POST /v1/audio/transcriptions, POST /v1/systemone, POST /v1/decisions, POST /v1/embeddings, POST /v1/rerank, POST /rerank, POST /tokenize, POST /apply-template, GET /health, and GET "
                 "/v1/annul/interweave, GET /slots, GET /props and GET /v1/models");
}

std::uint64_t HttpEdge::allocate_request_id() noexcept {
  auto current = next_request_id_.load(std::memory_order_relaxed);
  for (;;) {
    if (current == 0) return 0;
    const auto next = current == std::numeric_limits<std::uint64_t>::max() ? 0 : current + 1;
    if (next_request_id_.compare_exchange_weak(current, next, std::memory_order_relaxed)) return current;
  }
}

}  // namespace kps::serve
