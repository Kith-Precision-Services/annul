// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mini_wide_tool_tape.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace kps::serve::borrowed {

// One bounded rendezvous for two already-admitted owners. A
// missing peer falls back to a plain turn; it does not wait for admission.
template<class Packet,class Reply>
class WideTurnPair {
    struct Turn {
        Packet token;
        std::shared_ptr<Turn> partner;
        Reply row{};
        std::exception_ptr error;
        bool complete{};
    };
    std::mutex mu_;
    std::condition_variable signal_;
    std::shared_ptr<Turn> waiting_;

public:
    template<class Exchange>
    std::optional<Reply> submit(Packet token, Exchange exchange) {
        auto own=std::make_shared<Turn>();
        own->token=token;
        std::unique_lock lock(mu_);
        if (waiting_) {
            if (waiting_->partner || waiting_->token.request_id==token.request_id) return std::nullopt;
            waiting_->partner=own;
            signal_.notify_all();
            signal_.wait(lock,[&]{return own->complete;});
            if (own->error) std::rethrow_exception(own->error);
            return std::move(own->row);
        }
        waiting_=own;
        signal_.wait_for(lock,std::chrono::milliseconds(4),[&]{return bool(own->partner);});
        waiting_.reset();
        auto mate=std::move(own->partner);
        if (!mate) return std::nullopt;
        lock.unlock();
        std::array<Reply,2> rows;
        try {
            rows=exchange(std::array<Packet,2>{own->token,mate->token});
        } catch (...) {
            lock.lock();
            mate->error=std::current_exception();
            mate->complete=true;
            signal_.notify_all();
            throw;
        }
        lock.lock();
        mate->row=std::move(rows[1]);
        mate->complete=true;
        signal_.notify_all();
        return std::move(rows[0]);
    }

    template<class TapeLock,class Exchange>
    std::optional<Reply> submit_coalesced(Packet token,TapeLock& tape,Exchange exchange,
                                          std::chrono::milliseconds wait_ms=std::chrono::milliseconds(10)) {
        auto own=std::make_shared<Turn>();
        own->token=token;
        std::unique_lock lock(mu_);
        if (waiting_) {
            if (waiting_->partner || waiting_->token.request_id==token.request_id) return std::nullopt;
            waiting_->partner=own;
            signal_.notify_all();
            signal_.wait(lock,[&]{return own->complete;});
            if (own->error) std::rethrow_exception(own->error);
            return std::move(own->row);
        }
        waiting_=own;
        signal_.wait_for(lock,wait_ms,[&]{return bool(own->partner);});
        lock.unlock();
        // Acquire tape while waiting_ stays open so any peer arriving while GPU is busy joins!
        std::unique_lock tlock(tape);
        lock.lock();
        if (waiting_==own) waiting_.reset();
        auto mate=std::move(own->partner);
        lock.unlock();
        if (!mate) return std::nullopt;
        std::array<Reply,2> rows;
        try {
            rows=exchange(std::array<Packet,2>{own->token,mate->token});
        } catch (...) {
            tlock.unlock();
            lock.lock();
            mate->error=std::current_exception();
            mate->complete=true;
            signal_.notify_all();
            throw;
        }
        tlock.unlock();
        lock.lock();
        mate->row=std::move(rows[1]);
        mate->complete=true;
        signal_.notify_all();
        return std::move(rows[0]);
    }

    };

    using WideDecodePair=WideTurnPair<tool_tape::CohortToken,std::vector<float>>;
using WidePrefixPair=WideTurnPair<tool_tape::PairedPrefixSpan,bool>;

// General bounded N-owner rendezvous for already-admitted decode owners (K=1..8).
// Never blocks when only one decoder is active; keeps the batch open while waiting
// for the tape lock so every decoder that becomes ready while the GPU is busy joins
// the next single GPU dispatch (lock order strictly tape -> mu_).
template<class Packet,class Reply>
class WideDecodeCohort {
    struct Batch {
        std::vector<Packet> packets;
        std::vector<Reply> replies;
        std::exception_ptr error;
        bool complete{};
    };
    std::mutex mu_;
    std::condition_variable signal_;
    std::shared_ptr<Batch> open_;

public:
    template<class Exchange>
    Reply submit(Packet token,unsigned target,unsigned max_batch,Exchange exchange) {
        if (target<=1 || max_batch<=1) {
            std::vector<Packet> single{std::move(token)};
            auto out=exchange(single);
            return std::move(out.front());
        }
        const unsigned goal=std::min(target,max_batch);
        std::unique_lock lock(mu_);
        if (open_ && open_->packets.size()<max_batch) {
            const bool dup=std::any_of(open_->packets.begin(),open_->packets.end(),
                [&](const auto& p){ return p.request_id==token.request_id; });
            if (!dup) {
                auto batch=open_;
                const std::size_t idx=batch->packets.size();
                batch->packets.push_back(std::move(token));
                if (batch->packets.size()>=goal) signal_.notify_all();
                signal_.wait(lock,[&]{ return batch->complete; });
                if (batch->error) std::rethrow_exception(batch->error);
                return std::move(batch->replies[idx]);
            }
        }
        auto batch=std::make_shared<Batch>();
        batch->packets.reserve(goal);
        batch->packets.push_back(std::move(token));
        open_=batch;
        signal_.wait_for(lock,std::chrono::milliseconds(8),[&]{ return batch->packets.size()>=goal; });
        if (open_==batch) open_.reset();
        lock.unlock();
        std::vector<Reply> replies;
        try {
            replies=exchange(batch->packets);
        } catch (...) {
            lock.lock();
            batch->error=std::current_exception();
            batch->complete=true;
            signal_.notify_all();
            throw;
        }
        lock.lock();
        batch->replies=std::move(replies);
        batch->complete=true;
        signal_.notify_all();
        return std::move(batch->replies[0]);
    }

    void notify_target_change() {
        std::lock_guard lock(mu_);
        signal_.notify_all();
    }

    template<class TargetFn,class TapeLock,class Exchange>
    Reply submit_coalesced_live(Packet token,TargetFn&& target_fn,unsigned max_batch,TapeLock& tape,
                                Exchange exchange,
                                std::chrono::milliseconds pre_wait_ms=std::chrono::milliseconds(8),
                                std::chrono::milliseconds post_tape_wait_ms=std::chrono::milliseconds(8)) {
        const auto live_goal=[&]() -> unsigned {
            return std::min(static_cast<unsigned>(target_fn()),max_batch);
        };
        if (live_goal()<=1 || max_batch<=1) {
            std::lock_guard tlock(tape);
            std::vector<Packet> single{std::move(token)};
            auto out=exchange(single);
            return std::move(out.front());
        }
        std::unique_lock lock(mu_);
        if (open_ && open_->packets.size()<max_batch) {
            const bool dup=std::any_of(open_->packets.begin(),open_->packets.end(),
                [&](const auto& p){ return p.request_id==token.request_id; });
            if (!dup) {
                auto batch=open_;
                const std::size_t idx=batch->packets.size();
                batch->packets.push_back(std::move(token));
                if (batch->packets.size()>=live_goal()) signal_.notify_all();
                signal_.wait(lock,[&]{ return batch->complete; });
                if (batch->error) std::rethrow_exception(batch->error);
                return std::move(batch->replies[idx]);
            }
        }
        auto batch=std::make_shared<Batch>();
        batch->packets.reserve(max_batch);
        batch->packets.push_back(std::move(token));
        open_=batch;
        if (pre_wait_ms.count()>0) {
            signal_.wait_for(lock,pre_wait_ms,[&]{ return batch->packets.size()>=live_goal(); });
        }
        lock.unlock();
        // Acquire tape while open_ stays open so any decoder finishing during the current GPU op joins!
        std::unique_lock tlock(tape);
        lock.lock();
        if (open_==batch && post_tape_wait_ms.count()>0 && batch->packets.size()<live_goal()) {
            // Give the decoder(s) that just released the tape a brief bounded window to finish
            // CPU sampling and join this batch, breaking 1-by-1 ping-pong desynchronization.
            signal_.wait_for(lock,post_tape_wait_ms,[&]{ return batch->packets.size()>=live_goal(); });
        }
        if (open_==batch) open_.reset();
        const auto packets=batch->packets;
        lock.unlock();
        std::vector<Reply> replies;
        try {
            replies=exchange(packets);
        } catch (...) {
            tlock.unlock();
            lock.lock();
            batch->error=std::current_exception();
            batch->complete=true;
            signal_.notify_all();
            throw;
        }
        tlock.unlock();
        lock.lock();
        batch->replies=std::move(replies);
        batch->complete=true;
        signal_.notify_all();
        return std::move(batch->replies[0]);
    }

    template<class TapeLock,class Exchange>
    Reply submit_coalesced(Packet token,unsigned target,unsigned max_batch,TapeLock& tape,Exchange exchange) {
        return submit_coalesced_live(
            std::move(token),[target]{ return target; },max_batch,tape,std::move(exchange),
            std::chrono::milliseconds(8),std::chrono::milliseconds(8));
    }
};

// Compact sealed-span multi-prefill envelopes carried inside Kind::paired_prefix
// (10..34 int32 words << paired_prefix_words == 4104; legacy 4104-word 2x2048
// token payloads remain 100% intact).
inline constexpr int32_t multi_prefill_magic = 0x4D505246;       // "MPRF" (128-aligned chunks)
inline constexpr int32_t multi_prefill_tail_magic = 0x4D505254;  // "MPRT" (arbitrary pure prefill tails)
inline constexpr int32_t multi_prefill_last_magic = 0x4D50524C;  // "MPRL" (coalesced final prompt token + logits)

struct MultiPrefixSpan {
    uint64_t request_id{};
    uint32_t position{};
    uint32_t rows{};
};

inline std::optional<std::vector<int32_t>> encode_multi_prefill_with_magic(
    std::span<const MultiPrefixSpan> spans, int32_t magic, bool require_aligned) {
    if (spans.size() < 2 || spans.size() > 8) return std::nullopt;
    std::vector<int32_t> out;
    out.reserve(2 + spans.size() * 4);
    out.push_back(magic);
    out.push_back(static_cast<int32_t>(spans.size()));
    for (const auto& s : spans) {
        if (!s.request_id || s.rows < 1 || s.rows > 2048) return std::nullopt;
        if (require_aligned && (s.rows < 128 || (s.rows % 128) != 0 || (s.position % 128) != 0))
            return std::nullopt;
        out.push_back(static_cast<int32_t>(static_cast<uint32_t>(s.request_id & 0xFFFFFFFFu)));
        out.push_back(static_cast<int32_t>(static_cast<uint32_t>(s.request_id >> 32)));
        out.push_back(static_cast<int32_t>(s.position));
        out.push_back(static_cast<int32_t>(s.rows));
    }
    return out;
}

inline std::optional<std::vector<int32_t>> encode_multi_prefill(
    std::span<const MultiPrefixSpan> spans) {
    return encode_multi_prefill_with_magic(spans, multi_prefill_magic, /*require_aligned=*/true);
}

inline std::optional<std::vector<int32_t>> encode_multi_prefill_tail(
    std::span<const MultiPrefixSpan> spans) {
    return encode_multi_prefill_with_magic(spans, multi_prefill_tail_magic, /*require_aligned=*/false);
}

inline std::optional<std::vector<int32_t>> encode_multi_prefill_last(
    std::span<const MultiPrefixSpan> spans) {
    for (const auto& s : spans) {
        if (s.rows != 1) return std::nullopt;
    }
    return encode_multi_prefill_with_magic(spans, multi_prefill_last_magic, /*require_aligned=*/false);
}

inline std::optional<std::vector<MultiPrefixSpan>> decode_multi_prefill(
    std::span<const int32_t> words, uint64_t expected_first) {
    if (words.size() < 10 || words[0] != multi_prefill_magic) return std::nullopt;
    const auto k = static_cast<std::size_t>(words[1]);
    if (k < 2 || k > 8 || words.size() != 2 + k * 4) return std::nullopt;
    std::vector<MultiPrefixSpan> out;
    out.reserve(k);
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t base = 2 + i * 4;
        const uint64_t lo = static_cast<uint32_t>(words[base]);
        const uint64_t hi = static_cast<uint32_t>(words[base + 1]);
        const uint64_t rid = lo | (hi << 32);
        const uint32_t pos = static_cast<uint32_t>(words[base + 2]);
        const uint32_t rows = static_cast<uint32_t>(words[base + 3]);
        if (!rid || rows < 128 || rows > 2048 || (rows % 128) != 0 || (pos % 128) != 0)
            return std::nullopt;
        for (const auto& prev : out) {
            if (prev.request_id == rid) return std::nullopt;
        }
        out.push_back({rid, pos, rows});
    }
    if (out[0].request_id != expected_first) return std::nullopt;
    return out;
}

// General bounded N-owner prefill coalescer (K_p in 2..8, total rows <= max_total_rows).
// Keeps the open batch open while waiting on the tape lock so sibling prefillers
// arriving during the current GPU op coalesce cleanly (lock order strictly tape -> mu_).
class WidePrefixCohort {
    struct Batch {
        std::vector<MultiPrefixSpan> spans;
        uint32_t total_rows{};
        unsigned goal_owners{2};
        unsigned max_owners{8};
        uint32_t max_total_rows{4096};
        std::exception_ptr error;
        bool executed{};
        bool complete{};
    };
    std::mutex mu_;
    std::condition_variable signal_;
    std::shared_ptr<Batch> open_;

public:
    template<class TapeLock, class Exchange>
    bool submit_coalesced(MultiPrefixSpan span, unsigned goal_owners, unsigned max_owners,
                          uint32_t max_total_rows, TapeLock& tape, Exchange exchange,
                          std::chrono::milliseconds wait_ms = std::chrono::milliseconds(12)) {
        if (max_owners < 2 || span.rows == 0 || span.rows > max_total_rows) return false;
        const unsigned capped_max = std::min(max_owners, 8u);
        const unsigned goal = std::clamp(goal_owners, 2u, capped_max);
        std::unique_lock lock(mu_);
        if (open_ && open_->spans.size() < open_->max_owners &&
            open_->total_rows + span.rows <= open_->max_total_rows) {
            const bool dup = std::any_of(open_->spans.begin(), open_->spans.end(),
                [&](const auto& s) { return s.request_id == span.request_id; });
            if (!dup) {
                auto batch = open_;
                batch->spans.push_back(span);
                batch->total_rows += span.rows;
                if (batch->spans.size() >= batch->goal_owners ||
                    batch->spans.size() >= batch->max_owners ||
                    batch->total_rows + 128u > batch->max_total_rows) {
                    signal_.notify_all();
                }
                signal_.wait(lock, [&] { return batch->complete; });
                if (batch->error) std::rethrow_exception(batch->error);
                return batch->executed;
            }
        }
        auto batch = std::make_shared<Batch>();
        batch->spans.reserve(capped_max);
        batch->spans.push_back(span);
        batch->total_rows = span.rows;
        batch->goal_owners = goal;
        batch->max_owners = capped_max;
        batch->max_total_rows = max_total_rows;
        open_ = batch;
        signal_.wait_for(lock, wait_ms, [&] {
            return batch->spans.size() >= batch->goal_owners ||
                   batch->spans.size() >= batch->max_owners ||
                   batch->total_rows + 128u > batch->max_total_rows;
        });
        lock.unlock();
        // Acquire tape while open_ stays open so any sibling prefiller finishing
        // during the current GPU dispatch joins this batch!
        std::unique_lock tlock(tape);
        lock.lock();
        if (open_ == batch && batch->spans.size() < batch->goal_owners &&
            batch->spans.size() < batch->max_owners &&
            batch->total_rows + 128u <= batch->max_total_rows) {
            signal_.wait_for(lock, std::chrono::milliseconds(4), [&] {
                return batch->spans.size() >= batch->goal_owners ||
                       batch->spans.size() >= batch->max_owners ||
                       batch->total_rows + 128u > batch->max_total_rows;
            });
        }
        if (open_ == batch) open_.reset();
        const auto spans = batch->spans;
        lock.unlock();
        if (spans.size() < 2) {
            tlock.unlock();
            lock.lock();
            batch->executed = false;
            batch->complete = true;
            signal_.notify_all();
            return false;
        }
        try {
            exchange(spans);
        } catch (...) {
            tlock.unlock();
            lock.lock();
            batch->error = std::current_exception();
            batch->complete = true;
            signal_.notify_all();
            throw;
        }
        tlock.unlock();
        lock.lock();
        batch->executed = true;
        batch->complete = true;
        signal_.notify_all();
        return true;
    }
};
}
