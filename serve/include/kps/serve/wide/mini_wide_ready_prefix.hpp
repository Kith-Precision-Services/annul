// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace kps::serve::borrowed {

// One bounded work descriptor on an already admitted lane, not an admission queue.
// Cursor is the session's actual fenced frontier. A decoder may buy at most one
// contiguous step ahead of the prefix owner's last receipt; no speculative KV.
class WideReadyPrefix {
public:
    static constexpr std::uint32_t quantum=1024; // existing C2 mixed, single-owner path
    static constexpr std::uint32_t window=4*quantum;
    static constexpr std::uint32_t mixed_window=8*quantum;
    static constexpr std::uint32_t mixed_align=128;
    static constexpr std::uint32_t max_context=1048576;
    bool open() const noexcept { return end_!=0; }
    std::uint32_t reported() const noexcept { return reported_; }
    std::uint32_t end() const noexcept { return end_; }

    // Non-executing mixed GPU frame offer/poll/close:
    //   known == end  -> close any open offer and return actual fenced cursor
    //   known < end   -> open/refresh aligned window [cursor, end] and return fenced cursor
    std::uint32_t offer_mixed(std::uint32_t known,std::uint32_t end,std::uint32_t cursor,
                              std::size_t prompt_size) {
        if (prompt_size>max_context || known>cursor || cursor>=prompt_size)
            throw std::invalid_argument("mixed ready prefix crossed its reported or sealed frontier");
        if (known==end) {
            if (open() && (known!=reported_ || cursor>end_))
                throw std::invalid_argument("mixed ready prefix close crossed its frontier");
            reported_=cursor;
            end_=0;
            return cursor;
        }
        if (known>=end || end>=prompt_size || end-known>mixed_window || cursor>end ||
            (end%mixed_align)!=0 || (open() ? (known!=reported_ || end!=end_) : known!=cursor))
            throw std::invalid_argument("mixed ready prefix span invalid");
        reported_=cursor;
        end_=(cursor<end) ? end : 0;
        return cursor;
    }

    // Compute the next aligned mixed prefill slice [cursor, cursor+n) inside the open offer.
    std::uint32_t next_mixed_slice(std::uint32_t cursor,std::uint32_t max_slice) const noexcept {
        if (!open() || cursor>=end_ || (cursor%mixed_align)!=0) return 0;
        const std::uint32_t rem=end_-cursor;
        if (rem<mixed_align) return 0;
        const std::uint32_t capped=std::min(rem,max_slice);
        return (capped/mixed_align)*mixed_align;
    }

    void commit_mixed(std::uint32_t /*new_cursor*/) noexcept {
        // Keep end_ open until the owning thread harvests the receipt via offer_mixed()
        // so unreported progress stays accounted and the next poll validates cleanly.
    }

    template<class Fence>
    std::uint32_t pull(std::uint32_t known,std::uint32_t end,std::uint32_t cursor,
                       std::size_t prompt_size,Fence fence) {
        if (known>=end || end>=prompt_size || prompt_size>max_context ||
            end-known>window || known>cursor || cursor>end || cursor-known>quantum ||
            (open() ? known!=reported_ || end!=end_ : known!=cursor))
            throw std::invalid_argument("ready prefix crossed its reported or sealed frontier");
        if (!open()) { reported_=known; end_=end; }
        // No ready sibling is required for liveness. If a decoder already advanced
        // this owner, return that receipt without charging another GPU turn.
        cursor+=advance(cursor,fence);
        reported_=cursor;
        if (cursor==end_) end_=0;
        return cursor;
    }

    template<class Fence>
    std::uint32_t advance(std::uint32_t cursor,Fence fence) const {
        if (!open() || cursor!=reported_ || cursor>=end_) return 0;
        const auto n=std::min(quantum,end_-cursor);
        // Must throw on failure; neither the reported frontier nor a receipt advances.
        fence(cursor,n);
        return n;
    }
private:
    std::uint32_t reported_{},end_{};
};

} // namespace kps::serve::borrowed
