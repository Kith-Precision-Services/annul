// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include "mini_wide_draft_geometry.hpp"
#include "mini_wide_paired_span.hpp"
#include "mini_wide_ready_prefix.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace kps::serve::borrowed::tool_tape {
// Private same-machine witness, not a public provider ABI. A readiness
// frame is unbound; the prompt establishes the generation's request ID.
inline constexpr uint64_t generation = 0x57494445;
inline constexpr uint64_t request = 1;
inline constexpr unsigned managed_lane_ceiling=64;
[[nodiscard]] inline unsigned managed_lane_limit() {
    const auto* flag=std::getenv("ANNUL_WIDE_ELASTIC_LANES");
    return flag && std::string_view(flag)=="on" ? managed_lane_ceiling : 2u;
}
enum class Kind : uint32_t { prompt=1, logits, token, done, released, ready, proposals, verify_rows,
                             keep, settled, plain_token, shutdown, closed, prefill_begin, prefill_more,
                             prefill_last, prefix_ready, cohort, cache_prompt, cache_info, park_request, prefill_seal,
                             settle_token, sampled_proposals, proposal_support, mapped_verify_rows,
                             paired_prefix, ready_prefix_pull, ready_prefix_cursor, multi_draft };
inline constexpr int32_t ready_prefix_version=1;
inline constexpr int32_t mixed_gpu_frame_version=2;
inline bool ready_prefix_requested() {
    const auto* flag=std::getenv("ANNUL_WIDE_HEARTH_READY_PREFIX");
    return flag && std::string_view(flag)=="on";
}
inline bool mixed_gpu_frame_requested() {
    const auto* flag=std::getenv("ANNUL_WIDE_MIXA_MIXED_GPU_FRAME");
    return flag && std::string_view(flag)=="on";
}
struct CohortToken {
    uint64_t request_id;
    int32_t token;
    uint32_t reserved;
};
static_assert(sizeof(CohortToken)==16);

// A paired frame has two owner identities and two exact real-token spans.
// Fixed shape for the first controlled 2x2048 prefix witness; no implicit pad.
inline constexpr std::size_t paired_prefix_rows=2048;
inline constexpr std::size_t paired_prefix_header_words=8;
inline constexpr std::size_t paired_prefix_words=paired_prefix_header_words+2*paired_prefix_rows;

[[nodiscard]] constexpr bool paired_prefix_prompt(std::size_t prompt, std::size_t reused,
                                                  bool return_pairing) {
    if (reused == 0) return prompt >= 32768 && prompt <= wide_pair_cold_end;
    return return_pairing && reused >= 32767 && prompt > wide_pair_cold_end &&
           prompt <= wide_pair_return_end &&
           reused < prompt && prompt - reused > paired_prefix_rows;
}
struct PairedPrefixSpan {
    uint64_t request_id;
    uint32_t position;
    std::span<const int32_t> tokens;
};

inline std::optional<std::array<PairedPrefixSpan,2>> decode_paired_prefix(
    std::span<const int32_t> words,uint64_t leading_request) {
    if (words.size()!=paired_prefix_words || !leading_request) return std::nullopt;
    const auto u=[&](std::size_t i) { return std::bit_cast<uint32_t>(words[i]); };
    std::array<PairedPrefixSpan,2> out{};
    constexpr uint32_t max_context=1048576;
    for (std::size_t i=0;i<out.size();++i) {
        const auto h=i*4;
        const auto id=uint64_t(u(h)) | (uint64_t(u(h+1))<<32);
        const auto pos=u(h+2);
        if (!id || u(h+3)!=paired_prefix_rows || pos>=max_context-paired_prefix_rows)
            return std::nullopt;
        out[i]={id,pos,words.subspan(paired_prefix_header_words+i*paired_prefix_rows,paired_prefix_rows)};
    }
    if (out[0].request_id!=leading_request || out[0].request_id==out[1].request_id)
        return std::nullopt;
    return out;
}

inline std::optional<std::vector<int32_t>> encode_paired_prefix(
    const std::array<PairedPrefixSpan,2>& parts) {
    std::vector<int32_t> words;
    words.reserve(paired_prefix_words);
    for (const auto& part:parts) {
        if (part.tokens.size()!=paired_prefix_rows) return std::nullopt;
        words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(part.request_id)));
        words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(part.request_id>>32)));
        words.push_back(std::bit_cast<int32_t>(part.position));
        words.push_back(static_cast<int32_t>(part.tokens.size()));
    }
    for (const auto& part:parts)
        words.insert(words.end(),part.tokens.begin(),part.tokens.end());
    if (!decode_paired_prefix(words,parts[0].request_id)) return std::nullopt;
    return words;
}

// One normalized support row for each sampled proposal, in proposal order.
// Only actual vocabulary IDs travel on the wire (no screen sentinel).
struct ProposalMass {
    int32_t token;
    float probability;
};
static_assert(sizeof(ProposalMass)==8);
inline constexpr std::size_t max_proposal_support=512;

// A physical slot is placement only. The separately verified namespace
// owns the retained KV, even when different callers reuse the same slot.
struct CacheAddress {
    uint32_t lane;
    uint64_t scope;
};
inline constexpr std::size_t cache_address_words=3;
inline std::array<int32_t,cache_address_words> encode_cache_address(CacheAddress a) {
    return {std::bit_cast<int32_t>(a.lane),
            std::bit_cast<int32_t>(static_cast<uint32_t>(a.scope)),
            std::bit_cast<int32_t>(static_cast<uint32_t>(a.scope>>32))};
}
inline CacheAddress decode_cache_address(const int32_t* words) {
    return {std::bit_cast<uint32_t>(words[0]),std::uint64_t(std::bit_cast<uint32_t>(words[1])) |
            (std::uint64_t(std::bit_cast<uint32_t>(words[2]))<<32)};
}
struct Header {
    uint64_t generation_id;
    uint64_t request_id;
    uint32_t kind;
    uint32_t count;
};
static_assert(sizeof(Header)==24);
inline constexpr std::size_t max_elements=1u<<20;
inline constexpr std::size_t max_verify_elements=(wide_max_proposals+1)*wide_mini_vocab;
inline constexpr std::size_t frame_limit(Kind kind) noexcept {
    if (kind==Kind::paired_prefix) return paired_prefix_words;
    if (kind==Kind::ready_prefix_pull) return 2;
    if (kind==Kind::ready_prefix_cursor) return 1;
    if (kind==Kind::multi_draft) return managed_lane_ceiling;
    return kind==Kind::verify_rows ? max_verify_elements : max_elements;
}
inline constexpr int tool_draw_limit=512;
inline constexpr int managed_draw_limit_max=32768;

// A bounded lab-only witness: accumulate without logging in the hot path.
struct DecodeTime {
    using Clock=std::chrono::steady_clock;
    using Duration=std::chrono::duration<double,std::milli>;
    Duration total{};
    std::size_t calls{};

    static bool enabled() {
        static const bool on=[] {
            const auto* value=std::getenv("ANNUL_WIDE_DECODE_COST");
            return value && std::string_view(value)=="on";
        }();
        return on;
    }

    struct Scope {
        explicit Scope(DecodeTime& owner)
            : target(enabled() ? &owner : nullptr), began(target ? Clock::now() : Clock::time_point{}) {}
        ~Scope() {
            if (target) {
                target->total+=Clock::now()-began;
                ++target->calls;
            }
        }
        Scope(const Scope&)=delete;
        Scope& operator=(const Scope&)=delete;
    private:
        DecodeTime* target;
        Clock::time_point began;
    };
};

inline void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

using File=std::unique_ptr<FILE,decltype(&fclose)>;
inline File binary_output() {
    // Guard the binary tape even if a vendor runtime logs to stdout.
    const int fd=dup(STDOUT_FILENO);
    require(fd>=0,"tool tape dup");
    if (dup2(STDERR_FILENO,STDOUT_FILENO)<0) {
        close(fd);
        throw std::runtime_error("tool tape logging redirect");
    }
    auto* output=fdopen(fd,"wb");
    if (!output) {
        close(fd);
        throw std::runtime_error("tool tape fdopen");
    }
    return File(output,fclose);
}

inline Header header(uint64_t expected_request = request) {
    Header h{};
    require(fread(&h,sizeof(h),1,stdin)==1,"tool tape short header");
    require(h.generation_id==generation && h.request_id &&
            (!expected_request || h.request_id==expected_request) &&
            h.count<=frame_limit(static_cast<Kind>(h.kind)),"tool tape foreign request");
    return h;
}

template<class T>
std::vector<T> read(Header h, Kind expected,std::size_t limit) {
    require(h.kind==uint32_t(expected) && h.count<=limit,"tool tape unexpected frame");
    std::vector<T> out(h.count);
    require(out.empty() || fread(out.data(),sizeof(T),out.size(),stdin)==out.size(),"tool tape short frame");
    return out;
}

template<class T>
void write(FILE* f,Kind kind,const T* input,std::size_t n,uint64_t request_id = request) {
    require(n<=frame_limit(kind) && request_id,"tool tape invalid output frame");
    Header h{generation,request_id,uint32_t(kind),uint32_t(n)};
    require(fwrite(&h,sizeof(h),1,f)==1 &&
            (!n || fwrite(input,sizeof(T),n,f)==n) && fflush(f)==0,
            "tool tape write failed");
}

inline std::vector<ProposalMass> read_proposal_support(uint64_t request_id) {
    auto q=read<ProposalMass>(header(request_id),Kind::proposal_support,max_proposal_support);
    require(!q.empty(),"missing sampled proposal support");
    return q;
}

inline void write_sampled_proposals(FILE* f,const std::vector<int32_t>& ids,
        const std::vector<std::vector<ProposalMass>>& support,uint64_t request_id) {
    require(!ids.empty() && ids.size()==support.size(),"sampled proposal and support counts disagree");
    for (const auto& row : support)
        require(!row.empty() && row.size()<=max_proposal_support,"invalid sampled proposal support extent");
    write(f,Kind::sampled_proposals,ids.data(),ids.size(),request_id);
    for (const auto& row : support)
        write(f,Kind::proposal_support,row.data(),row.size(),request_id);
}
inline void empty(FILE* f,Kind kind,uint64_t request_id = request) {
    write<uint8_t>(f,kind,nullptr,0,request_id);
}
} // namespace kps::serve::borrowed::tool_tape
