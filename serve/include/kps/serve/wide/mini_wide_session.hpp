// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include "mini_wide_draft_geometry.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kps::serve::borrowed {

// One private target slot. No operation may publish output or consume another
// owner's state. Errors may leave work in flight until fence() succeeds.
class MiniWideTarget {
public:
    virtual ~MiniWideTarget() = default;
    virtual bool reset() = 0;
    virtual bool forward(std::size_t position, std::span<const int32_t> ids,
                         std::vector<float>* last_logits) = 0;
    virtual bool fence() = 0;
    virtual bool save(std::size_t position) = 0;
    virtual bool restore(std::size_t position) = 0;
    virtual bool propose(std::size_t, int32_t, std::size_t, std::vector<int32_t>& out) {
        out.clear();
        return true;
    }
    virtual bool verify(std::size_t, std::span<const int32_t>, std::vector<float>&) { return false; }
    virtual bool keep_verified(std::size_t) { return false; }
    // A verified draft may invalidate a generic checkpoint. Only the
    // explicit resident-return path on a backend with separate storage
    // can keep its prompt checkpoint alive through speculation.
    virtual bool separates_return_from_verify() const noexcept { return false; }
};

enum class WideCode { ok, busy, stale, invalid, cancelled, fault, poisoned };

struct WideCheckpoint {
    uint64_t owner{};
    uint64_t nonce{};
    bool operator==(const WideCheckpoint&) const = default;
};

// Issued by a trusted seat, never populated from an unverified HTTP field.
struct WideReturnScope {
    uint64_t generation{}, principal{};
    bool operator==(const WideReturnScope&) const = default;
};
struct WideReply {
    WideCode code{WideCode::invalid};
    std::size_t cursor{};
    std::vector<float> logits;
    std::optional<WideCheckpoint> checkpoint;
};

struct WideDraft {
    WideCode code{WideCode::invalid};
    std::vector<int32_t> proposals;
    std::vector<float> logits;
};
// Synchronous, single-owner and serialized by design. A cancellation callback
// must not reenter the session. Destroy the target only after this session.
class MiniWideSession {
public:
    MiniWideSession(MiniWideTarget& target, std::size_t capacity,
                    std::size_t chunk, std::size_t vocab)
        : target_(target), capacity_(capacity), chunk_(chunk), vocab_(vocab) {
        if (!capacity || !chunk || !vocab) throw std::invalid_argument("invalid wide target geometry");
    }
    MiniWideSession(const MiniWideSession&) = delete;
    MiniWideSession& operator=(const MiniWideSession&) = delete;

    WideCode begin(uint64_t& owner) {
        std::lock_guard lock(mu_);
        owner=0;
        if (poisoned_) return WideCode::poisoned;
        if (owner_) return WideCode::busy;
        retained_.reset();
        if (generation_==std::numeric_limits<uint64_t>::max() || !clear_target()) {
            poisoned_=true;
            return WideCode::poisoned;
        }
        owner_=owner=++generation_;
        cursor_=0;
        return WideCode::ok;
    }

    WideReply append(uint64_t owner, std::span<const int32_t> ids,
                     bool save_before_last=false, const std::function<bool()>& cancelled={},
                     std::optional<WideReturnScope> scope={}) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return error(status);
        if (pending_) return error(WideCode::busy);
        if (ids.empty() || ids.size()>capacity_-cursor_ ||
            std::any_of(ids.begin(),ids.end(),[this](int32_t id) {
                return id<0 || static_cast<std::size_t>(id)>=vocab_;
            })) return error(WideCode::invalid);
        if (scope && (!scope->generation || !scope->principal || cursor_ || !save_before_last || ids.size()<2))
            return error(WideCode::invalid);
        if (save_before_last && checkpoint_nonce_==std::numeric_limits<uint64_t>::max()) {
            return retire(WideCode::fault);
        }
        try {
            auto stop=[&] { return cancelled && cancelled(); };
            const auto prefix=ids.size()-1;
            for (std::size_t i=0; i<prefix;) {
                if (stop()) return retire(WideCode::cancelled);
                const auto n=std::min(prefix-i,chunk_);
                if (!target_.forward(cursor_+i,ids.subspan(i,n),nullptr)) return retire(WideCode::fault);
                i+=n;
            }
            if (stop()) return retire(WideCode::cancelled);
            std::optional<WideCheckpoint> ticket;
            if (save_before_last) {
                if (!target_.fence() || !target_.save(cursor_+prefix)) return retire(WideCode::fault);
                checkpoint_cursor_=cursor_+prefix;
                checkpoint_=WideCheckpoint{owner_,++checkpoint_nonce_};
                ticket=checkpoint_;
                retained_.reset();
                if (scope) retained_=ReturnPrefix{*scope,std::vector<int32_t>(ids.begin(),ids.end()-1),{}};
                if (stop()) return retire(WideCode::cancelled);
            }
            std::vector<float> logits;
            if (!target_.forward(cursor_+prefix,ids.last(1),&logits) || !target_.fence() ||
                logits.size()!=vocab_ || std::any_of(logits.begin(),logits.end(),
                    [](float x) { return !std::isfinite(x); })) return retire(WideCode::fault);
            if (stop()) return retire(WideCode::cancelled);
            cursor_+=ids.size();
            return {WideCode::ok,cursor_,std::move(logits),ticket};
        } catch (...) {
            return retire(WideCode::fault);
        }
    }

    WideCode prefix(uint64_t owner, std::span<const int32_t> ids) {
        std::lock_guard lock(mu_);
        if (const auto status=check_prefix(owner,ids);status!=WideCode::ok) return status;
        try {
            if (!target_.forward(cursor_,ids,nullptr) || !target_.fence())
                return retire(WideCode::fault).code;
            commit_prefix(ids.size());
            return WideCode::ok;
        } catch (...) { return retire(WideCode::fault).code; }
    }

    struct PrefixRows {
        std::size_t position;
        std::span<const int32_t> tokens;
    };
    using PrefixPairForward = std::function<bool(PrefixRows,PrefixRows)>;

    // Only publish the two logical cursors after the common forward and both
    // fences. The caller validates sealed wire subsequences before entry.
    static WideCode pair_prefix(MiniWideSession& a,uint64_t ao,std::span<const int32_t> ai,
                                MiniWideSession& b,uint64_t bo,std::span<const int32_t> bi,
                                const PrefixPairForward& forward,
                                const std::function<bool()>& cancelled = {}) {
        if (&a==&b || &a.target_==&b.target_ || !forward) return WideCode::invalid;
        std::scoped_lock lock(a.mu_,b.mu_);
        if (const auto x=a.check_prefix(ao,ai);x!=WideCode::ok) return x;
        if (const auto y=b.check_prefix(bo,bi);y!=WideCode::ok) return y;
        // A pre-submit cancel is a refusal, preserving both existing owners.
        try {
            if (cancelled && cancelled()) return WideCode::cancelled;
        } catch (...) { return WideCode::fault; }
        const auto retire_both=[&](WideCode why) {
            const auto ax=a.retire(why).code;
            const auto by=b.retire(why).code;
            return ax==WideCode::poisoned || by==WideCode::poisoned ? WideCode::poisoned : why;
        };
        try {
            if (!forward({a.cursor_,ai},{b.cursor_,bi})) return retire_both(WideCode::fault);
            const bool a_fenced=a.target_.fence();
            const bool b_fenced=b.target_.fence();
            if (!a_fenced || !b_fenced) return retire_both(WideCode::fault);
            if (cancelled && cancelled()) return retire_both(WideCode::cancelled);
            a.commit_prefix(ai.size());
            b.commit_prefix(bi.size());
            return WideCode::ok;
        } catch (...) { return retire_both(WideCode::fault); }
    }

    using PairForward = std::function<bool(std::size_t,std::size_t,std::vector<float>&,std::vector<float>&)>;

    static std::pair<WideReply,WideReply> pair(MiniWideSession& a,uint64_t ao,int32_t ai,
                                              MiniWideSession& b,uint64_t bo,int32_t bi,
                                              const PairForward& forward) {
        const auto both=[](WideCode code) { return std::make_pair(error(code),error(code)); };
        if (&a==&b || !forward) return both(WideCode::invalid);
        std::scoped_lock lock(a.mu_,b.mu_);
        const auto validate=[](const MiniWideSession& seat,uint64_t owner,int32_t id) {
            if (const auto status=seat.check_owner(owner);status!=WideCode::ok) return status;
            if (seat.pending_) return WideCode::busy;
            if (id<0 || static_cast<std::size_t>(id)>=seat.vocab_ || seat.cursor_>=seat.capacity_)
                return WideCode::invalid;
            return WideCode::ok;
        };
        if (const auto x=validate(a,ao,ai);x!=WideCode::ok) return both(x);
        if (const auto y=validate(b,bo,bi);y!=WideCode::ok) return both(y);
        const auto fault=[&] {
            auto ax=a.retire(WideCode::fault);
            auto by=b.retire(WideCode::fault);
            return std::make_pair(std::move(ax),std::move(by));
        };
        try {
            std::vector<float> ar,br;
            const auto finite=[](const auto& row) {
                return std::all_of(row.begin(),row.end(),[](float f){return std::isfinite(f);});
            };
            if (!forward(a.cursor_,b.cursor_,ar,br) || !a.target_.fence() || !b.target_.fence() ||
                ar.size()!=a.vocab_ || br.size()!=b.vocab_ || !finite(ar) || !finite(br)) return fault();
            return {WideReply{WideCode::ok,++a.cursor_,std::move(ar),{}},
                    WideReply{WideCode::ok,++b.cursor_,std::move(br),{}}};
        } catch (...) { return fault(); }
    }
    using MixedDraftForward = std::function<bool(std::size_t,std::span<const int32_t>,
                                                 PrefixRows,std::vector<float>&)>;
    struct MultiDecodeItem {
        MiniWideSession* session{};
        uint64_t owner{};
        int32_t anchor{};
    };
    struct MultiDecodeVerifySpan {
        std::size_t position{};
        std::span<const int32_t> verify_ids;
    };
    using MultiDraftForward = std::function<bool(std::span<const MultiDecodeVerifySpan>,
                                                 std::optional<PrefixRows>,
                                                 std::vector<float>&)>;

    // Atomic mixed DSpark-verify + sibling prefill transaction under BOTH locks.
    // Publishes decode.pending_ and prefill.cursor_ ONLY after both target fences.
    static WideDraft draft_with_prefix(MiniWideSession& dec,uint64_t dec_owner,int32_t anchor,std::size_t limit,
                                       MiniWideSession& pre,uint64_t pre_owner,std::span<const int32_t> pre_ids,
                                       const MixedDraftForward& forward) {
        if (&dec==&pre || &dec.target_==&pre.target_ || !forward) return {WideCode::invalid,{},{}};
        std::scoped_lock lock(dec.mu_,pre.mu_);
        if (const auto s=dec.check_owner(dec_owner); s!=WideCode::ok) return {s,{},{}};
        if (dec.pending_) return {WideCode::busy,{},{}};
        if (anchor<0 || static_cast<std::size_t>(anchor)>=dec.vocab_ || dec.cursor_>=dec.capacity_ ||
            !limit || limit>wide_max_proposals)
            return {};
        if (const auto p=pre.check_prefix(pre_owner,pre_ids); p!=WideCode::ok) return {p,{},{}};
        const auto max_proposals=std::min(limit,dec.capacity_-dec.cursor_-1);
        if (!max_proposals) return {WideCode::ok,{},{}};
        const auto retire_both=[&] {
            const auto dx=dec.retire(WideCode::fault).code;
            const auto px=pre.retire(WideCode::fault).code;
            return WideDraft{dx==WideCode::poisoned || px==WideCode::poisoned ? WideCode::poisoned : WideCode::fault,{},{}};
        };
        try {
            WideDraft out{WideCode::ok,{},{}};
            if (!dec.target_.propose(dec.cursor_,anchor,max_proposals,out.proposals)) return retire_both();
            if (out.proposals.empty()) return out;
            if (out.proposals.size()>max_proposals ||
                std::any_of(out.proposals.begin(),out.proposals.end(),[&](auto id) {
                    return id<0 || static_cast<std::size_t>(id)>=dec.vocab_;
                })) return retire_both();
            std::vector<int32_t> ids{anchor};
            ids.insert(ids.end(),out.proposals.begin(),out.proposals.end());
            if (!forward(dec.cursor_,ids,{pre.cursor_,pre_ids},out.logits) ||
                !dec.target_.fence() || !pre.target_.fence() ||
                out.logits.size()!=ids.size()*dec.vocab_ ||
                !std::all_of(out.logits.begin(),out.logits.end(),[](float f){return std::isfinite(f);}))
                return retire_both();
            dec.pending_=ids.size();
            if (!dec.retained_ || !dec.target_.separates_return_from_verify()) dec.checkpoint_.reset();
            pre.commit_prefix(pre_ids.size());
            return out;
        } catch (...) { return retire_both(); }
    }

    // Multi-owner DSpark verify (K=2..8 decode owners + optional aligned prefill owner)
    // in one single GPU dispatch. Locks all participating sessions in pointer-address order.
    // Returns WideCode::ok when all K owners commit; WideCode::busy if proposal widths differ
    // (no session mutated so caller may fall back); fault/poisoned if target fails.
    static WideCode draft_many(std::span<const MultiDecodeItem> items,std::size_t limit,
                               MiniWideSession* pre_session,uint64_t pre_owner,
                               std::span<const int32_t> pre_ids,
                               const MultiDraftForward& forward,
                               std::vector<WideDraft>& out) {
        out.clear();
        if (items.size()<2 || items.size()>8 || !limit || limit>wide_max_proposals || !forward)
            return WideCode::invalid;
        if ((pre_session!=nullptr) != (!pre_ids.empty())) return WideCode::invalid;
        std::vector<MiniWideSession*> uniq;
        uniq.reserve(items.size()+(pre_session ? 1u : 0u));
        for (const auto& it:items) {
            if (!it.session) return WideCode::invalid;
            uniq.push_back(it.session);
        }
        if (pre_session) uniq.push_back(pre_session);
        std::sort(uniq.begin(),uniq.end());
        if (std::adjacent_find(uniq.begin(),uniq.end())!=uniq.end()) return WideCode::invalid;

        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(uniq.size());
        for (auto* s:uniq) locks.emplace_back(s->mu_);

        const std::size_t vocab=items[0].session->vocab_;
        for (const auto& it:items) {
            auto& s=*it.session;
            if (const auto st=s.check_owner(it.owner); st!=WideCode::ok) return st;
            if (s.pending_) return WideCode::busy;
            if (s.vocab_!=vocab || it.anchor<0 || static_cast<std::size_t>(it.anchor)>=vocab ||
                s.cursor_>=s.capacity_ || s.capacity_-s.cursor_-1<limit)
                return WideCode::invalid;
        }
        if (pre_session) {
            if (const auto st=pre_session->check_prefix(pre_owner,pre_ids); st!=WideCode::ok)
                return st;
        }

        const auto retire_all=[&]() -> WideCode {
            bool poisoned=false;
            for (auto* s:uniq) {
                if (s->retire(WideCode::fault).code==WideCode::poisoned) poisoned=true;
            }
            return poisoned ? WideCode::poisoned : WideCode::fault;
        };

        try {
            const std::size_t K=items.size();
            out.assign(K,WideDraft{WideCode::ok,{},{}});
            std::vector<std::vector<int32_t>> verify_ids(K);
            std::vector<MultiDecodeVerifySpan> spans(K);
            std::size_t prop_n=0;
            for (std::size_t i=0;i<K;++i) {
                auto& s=*items[i].session;
                if (!s.target_.propose(s.cursor_,items[i].anchor,limit,out[i].proposals))
                    return retire_all();
                if (out[i].proposals.size()>limit ||
                    std::any_of(out[i].proposals.begin(),out[i].proposals.end(),[&](auto id) {
                        return id<0 || static_cast<std::size_t>(id)>=vocab;
                    }))
                    return retire_all();
                if (i==0) prop_n=out[i].proposals.size();
                if (out[i].proposals.empty() || out[i].proposals.size()!=prop_n) {
                    out.clear();
                    return WideCode::busy;
                }
                verify_ids[i].reserve(1+prop_n);
                verify_ids[i].push_back(items[i].anchor);
                verify_ids[i].insert(verify_ids[i].end(),out[i].proposals.begin(),out[i].proposals.end());
                spans[i]={s.cursor_,verify_ids[i]};
            }
            const std::optional<PrefixRows> pre_rows=pre_session
                ? std::optional<PrefixRows>{{pre_session->cursor_,pre_ids}} : std::nullopt;
            std::vector<float> flat_logits;
            const std::size_t L=1+prop_n;
            if (!forward(spans,pre_rows,flat_logits)) return retire_all();
            for (auto* s:uniq) {
                if (!s->target_.fence()) return retire_all();
            }
            if (flat_logits.size()!=K*L*vocab ||
                !std::all_of(flat_logits.begin(),flat_logits.end(),[](float f){ return std::isfinite(f); }))
                return retire_all();
            const std::size_t stride=L*vocab;
            for (std::size_t i=0;i<K;++i) {
                auto& s=*items[i].session;
                out[i].logits.assign(flat_logits.begin()+i*stride,flat_logits.begin()+(i+1)*stride);
                s.pending_=L;
                if (!s.retained_ || !s.target_.separates_return_from_verify()) s.checkpoint_.reset();
            }
            if (pre_session) pre_session->commit_prefix(pre_ids.size());
            return WideCode::ok;
        } catch (...) {
            out.clear();
            return retire_all();
        }
    }

    // Stage the anchor and a bounded proposal frame. The published cursor
    // does not advance until the sampler has settled the accepted prefix.
    WideDraft draft(uint64_t owner, int32_t anchor, std::size_t limit=wide_default_proposals) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return {status,{},{}};
        if (pending_) return {WideCode::busy,{},{}};
        if (anchor<0 || static_cast<std::size_t>(anchor)>=vocab_ || cursor_>=capacity_ ||
            !limit || limit>wide_max_proposals)
            return {};
        const auto max_proposals=std::min(limit,capacity_-cursor_-1);
        if (!max_proposals) return {WideCode::ok,{},{}};
        const auto fault=[&] { return WideDraft{retire(WideCode::fault).code,{},{}}; };
        try {
            WideDraft out{WideCode::ok,{},{}};
            if (!target_.propose(cursor_,anchor,max_proposals,out.proposals)) return fault();
            if (out.proposals.empty()) return out;
            if (out.proposals.size()>max_proposals ||
                std::any_of(out.proposals.begin(),out.proposals.end(),[this](auto id) {
                    return id<0 || static_cast<std::size_t>(id)>=vocab_;
                })) return fault();
            std::vector<int32_t> ids{anchor};
            ids.insert(ids.end(),out.proposals.begin(),out.proposals.end());
            if (!target_.verify(cursor_,ids,out.logits) || !target_.fence() ||
                out.logits.size()!=ids.size()*vocab_ ||
                !std::all_of(out.logits.begin(),out.logits.end(),[](float f){return std::isfinite(f);}))
                return fault();
            pending_=ids.size();
            if (!retained_ || !target_.separates_return_from_verify()) checkpoint_.reset();
            return out;
        } catch (...) { return fault(); }
    }

    WideCode settle(uint64_t owner, std::size_t keep) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return status;
        if (!keep || keep>pending_) return WideCode::invalid;
        try {
            if (!target_.keep_verified(cursor_+keep) || !target_.fence())
                return retire(WideCode::fault).code;
            pending_=0;
            cursor_+=keep;
            return WideCode::ok;
        } catch (...) { return retire(WideCode::fault).code; }
    }
    WideCode restore(uint64_t owner, WideCheckpoint ticket) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return status;
        if (pending_) return WideCode::busy;
        if (!checkpoint_ || ticket!=*checkpoint_) return WideCode::stale;
        try {
            if (!target_.fence() || !target_.restore(checkpoint_cursor_) || !target_.fence()) {
                return retire(WideCode::fault).code;
            }
            cursor_=checkpoint_cursor_;
            return WideCode::ok;
        } catch (...) {
            return retire(WideCode::fault).code;
        }
    }

    WideReply seal_return_prefix(uint64_t owner,WideReturnScope scope,std::span<const int32_t> prefix) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner);status!=WideCode::ok) return error(status);
        if (pending_ || !scope.generation || !scope.principal || !cursor_ || prefix.size()!=cursor_ ||
            checkpoint_nonce_==std::numeric_limits<uint64_t>::max())
            return error(WideCode::invalid);
        try {
            if (!target_.fence() || !target_.save(cursor_)) return retire(WideCode::fault);
            checkpoint_cursor_=cursor_;
            checkpoint_=WideCheckpoint{owner_,++checkpoint_nonce_};
            retained_=ReturnPrefix{scope,std::vector<int32_t>(prefix.begin(),prefix.end()),{}};
            return {WideCode::ok,cursor_,{},checkpoint_};
        } catch (...) { return retire(WideCode::fault); }
    }

    WideCode park(uint64_t owner, WideCheckpoint ticket) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return status;
        if ((pending_ && !target_.separates_return_from_verify()) ||
            !checkpoint_ || *checkpoint_!=ticket || !retained_ ||
            retained_->tokens.size()!=checkpoint_cursor_) return WideCode::invalid;
        try {
            // Publish the idle prefix only after the continuation and the
            // rewind are both fenced. No old owner handle survives parking.
            if (!target_.fence() || !target_.restore(checkpoint_cursor_) || !target_.fence())
                return retire(WideCode::fault).code;
            pending_=0;
            retained_->expires=std::chrono::steady_clock::now()+std::chrono::hours(2);
            cursor_=checkpoint_cursor_;
            checkpoint_.reset();
            owner_=0;
            return WideCode::ok;
        } catch (...) { return retire(WideCode::fault).code; }
    }

    WideCode begin_return(WideReturnScope scope, std::span<const int32_t> prompt,
                          uint64_t& owner,std::size_t& reused) {
        std::lock_guard lock(mu_);
        owner=0;
        reused=0;
        if (poisoned_) return WideCode::poisoned;
        if (owner_) return WideCode::busy;
        if (!retained_) return WideCode::stale;
        if (retained_->expires<=std::chrono::steady_clock::now())
            return retire(WideCode::stale).code;
        const auto n=retained_->tokens.size();
        if (scope!=retained_->scope || prompt.size()<=n || prompt.size()>capacity_ ||
            !std::equal(retained_->tokens.begin(),retained_->tokens.end(),prompt.begin()) ||
            std::any_of(prompt.begin()+n,prompt.end(),[this](int32_t id) {
                return id<0 || static_cast<std::size_t>(id)>=vocab_;
            })) return WideCode::stale;
        if (generation_==std::numeric_limits<uint64_t>::max()) return retire(WideCode::fault).code;
        retained_.reset(); // one transfer, no replayable bearer ticket
        reused=cursor_=n;
        owner_=owner=++generation_;
        return WideCode::ok;
    }
    WideCode release(uint64_t owner) {
        std::lock_guard lock(mu_);
        if (const auto status=check_owner(owner); status!=WideCode::ok) return status;
        return retire(WideCode::ok).code;
    }

private:
    WideCode check_owner(uint64_t owner) const {
        if (poisoned_) return WideCode::poisoned;
        return owner && owner==owner_ ? WideCode::ok : WideCode::stale;
    }

    WideCode check_prefix(uint64_t owner,std::span<const int32_t> ids) const {
        if (const auto status=check_owner(owner);status!=WideCode::ok) return status;
        if (pending_) return WideCode::busy;
        if (ids.empty() || ids.size()>chunk_ || ids.size()>=capacity_-cursor_ ||
            std::any_of(ids.begin(),ids.end(),[this](auto id){return id<0 || static_cast<std::size_t>(id)>=vocab_;}))
            return WideCode::invalid;
        return WideCode::ok;
    }

    void commit_prefix(std::size_t rows) {
        cursor_+=rows;
        // A sealed return prefix has its own fenced backing. Later plain
        // suffix rows cannot invalidate that earlier snapshot.
        if (!retained_) checkpoint_.reset();
    }

    static WideReply error(WideCode code) { return {code,0,{},std::nullopt}; }

    bool clear_target() noexcept {
        try {
            // Never reset or hand off storage after a failed completion fence.
            return target_.fence() && target_.reset() && target_.fence();
        } catch (...) {
            return false;
        }
    }

    WideReply retire(WideCode status) noexcept {
        owner_=0;
        pending_=0;
        cursor_=0;
        checkpoint_.reset();
        retained_.reset();
        if (!clear_target()) {
            poisoned_=true;
            return error(WideCode::poisoned);
        }
        return error(status);
    }

    MiniWideTarget& target_;
    const std::size_t capacity_,chunk_,vocab_;
    std::mutex mu_;
    uint64_t generation_{0},owner_{0},checkpoint_nonce_{0};
    std::size_t cursor_{0},checkpoint_cursor_{0},pending_{0};
    std::optional<WideCheckpoint> checkpoint_;
    struct ReturnPrefix {
        WideReturnScope scope;
        std::vector<int32_t> tokens;
        std::chrono::steady_clock::time_point expires;
    };
    std::optional<ReturnPrefix> retained_;
    bool poisoned_{false};
};

// Physical slot placement + strictly monotonic 64-bit cache scope.
// Separating `lane` (1..capacity physical GPU slot) from `scope` (never-reused
// monotonic id) lets idle slots be recycled via LRU while guaranteeing that
// MiniWideSession::begin_return always mismatches (reused=0) and fences+resets
// any evicted slot before a single token of the new owner runs.
struct WideCachePlacement {
    uint32_t lane{0};   // 0 = legacy unplaced cold; 1..capacity = exact physical GPU slot
    uint64_t scope{0};  // 0 = legacy unplaced cold; >=1 = strictly monotonic unique scope
    bool park{false};   // true = retain KV on clean exit (park_request); false = wipe (done)
    bool operator==(const WideCachePlacement&) const = default;
};

using WideNamespaceKey = std::array<uint8_t, 32>;

// Compact deterministic prefix fingerprint for prefix-aware slot placement.
// Hashes 64-byte chunks (up to 256 KiB) with FNV-1a plus an exact 64-byte head
// so sequential unrelated short calls within a shared namespace never displace
// an idle long-prefix conversation when another lane is available.
struct WidePrefixFingerprint {
    static constexpr std::size_t kChunkBytes = 64;
    static constexpr std::size_t kMaxChunks = 4096;  // 256 KiB prefix window
    static constexpr std::size_t kLongPrefixBytes = 4096;

    std::size_t total_bytes{0};
    std::vector<uint64_t> chunk_hashes;
    std::string head;

    [[nodiscard]] bool empty() const noexcept { return total_bytes == 0; }

    static WidePrefixFingerprint from_parts(std::string_view part1, std::string_view part2 = {}) {
        WidePrefixFingerprint fp{};
        while (!part2.empty() && (part2.back() == ' ' || part2.back() == '\n' ||
                                  part2.back() == '\r' || part2.back() == '\t')) {
            part2.remove_suffix(1);
        }
        // Strip trailing ']' on JSON message arrays so Turn 1 `[...,{m1}]`
        // shares a byte-exact prefix with Turn 2 `[...,{m1},{m2}]`.
        if (!part2.empty() && part2.back() == ']') part2.remove_suffix(1);

        std::string combined;
        combined.reserve(part1.size() + (part1.empty() ? 0u : 1u) + part2.size());
        if (!part1.empty()) {
            combined.append(part1);
            combined.push_back('\x1f');
        }
        combined.append(part2);
        fp.total_bytes = combined.size();
        fp.head = combined.substr(0, std::min(combined.size(), kChunkBytes));

        const std::size_t full_chunks = std::min(combined.size() / kChunkBytes, kMaxChunks);
        fp.chunk_hashes.reserve(full_chunks);
        uint64_t h = 14695981039346656037ull;
        for (std::size_t c = 0; c < full_chunks; ++c) {
            const char* p = combined.data() + c * kChunkBytes;
            for (std::size_t i = 0; i < kChunkBytes; ++i) {
                h ^= static_cast<uint8_t>(p[i]);
                h *= 1099511628211ull;
            }
            fp.chunk_hashes.push_back(h);
        }
        return fp;
    }

    static std::size_t shared_prefix_bytes(const WidePrefixFingerprint& a,
                                           const WidePrefixFingerprint& b) noexcept {
        if (a.empty() || b.empty()) return 0;
        const std::size_t n_chunks = std::min(a.chunk_hashes.size(), b.chunk_hashes.size());
        std::size_t matched_chunks = 0;
        while (matched_chunks < n_chunks &&
               a.chunk_hashes[matched_chunks] == b.chunk_hashes[matched_chunks]) {
            ++matched_chunks;
        }
        if (matched_chunks > 0) return matched_chunks * kChunkBytes;
        const std::size_t lim = std::min(a.head.size(), b.head.size());
        std::size_t m = 0;
        while (m < lim && a.head[m] == b.head[m]) ++m;
        return m;
    }

    static bool is_warm_continuation(const WidePrefixFingerprint& parked,
                                     const WidePrefixFingerprint& req) noexcept {
        if (parked.empty() || req.empty()) return true;
        const std::size_t compared_bytes =
            std::min<std::size_t>(parked.total_bytes, kMaxChunks * kChunkBytes);
        const std::size_t shared = shared_prefix_bytes(parked, req);
        const std::size_t min_bytes = std::min<std::size_t>(kChunkBytes, compared_bytes);
        if (shared < min_bytes) return false;
        const std::size_t effective_shared = std::min(compared_bytes, shared + (kChunkBytes - 1));
        return effective_shared * 4u >= compared_bytes * 3u;
    }
};

// Unified mutex-guarded lane admission and fenced idle-slot LRU namespace table.
// Holding one lock for both active-lane reservation and LRU eviction prevents
// TOCTOU races: an in-flight slot is NEVER evicted, a failed/refused admission
// mutates zero state, concurrent same-namespace callers fall back cleanly to an
// idle lane as a cold non-publishing independent sibling (refusing with Result::full
// only when all lanes are genuinely active), and prefix-aware placement protects
// idle long-prefix conversations from unrelated short calls.
class WideNamespaceLruAdmission {
public:
    static constexpr unsigned max_lanes = 64;

    enum class Result { admitted, full, exhausted };

    struct Lease {
        unsigned slot_index{0};
        unsigned legacy_principal{0};
        WideCachePlacement placement{};
        bool evicted{false};
        bool cold_sibling{false};
    };

    struct SlotSnapshot {
        unsigned id{0};
        uint64_t request_id{0};
        bool has_namespace{false};
        uint64_t scope{0};
        std::size_t prefix_bytes{0};
    };

    WideNamespaceLruAdmission(unsigned capacity, unsigned limit)
        : capacity_(capacity), limit_(limit) {
        if (!capacity_ || capacity_ > max_lanes)
            throw std::invalid_argument("invalid wide admission lane capacity");
    }

    Result admit_signed(const std::optional<WideNamespaceKey>& ns, uint64_t request_id, Lease& out,
                        const WidePrefixFingerprint& prefix = {}) {
        out = {};
        if (!request_id) return Result::full;
        std::lock_guard lock(mu_);

        bool any_active_ns = false;
        bool active_same_prefix = false;
        unsigned best_idle_warm = capacity_;
        std::size_t best_warm_shared = 0;
        uint64_t best_warm_lru = 0;

        if (ns) {
            for (unsigned i = 0; i < capacity_; ++i) {
                if (!slots_[i].ns || *slots_[i].ns != *ns) continue;
                if (slots_[i].active_request_id != 0) {
                    any_active_ns = true;
                    const auto& active_fp =
                        !slots_[i].pending_prefix.empty() ? slots_[i].pending_prefix : slots_[i].prefix;
                    if (WidePrefixFingerprint::is_warm_continuation(active_fp, prefix)) {
                        active_same_prefix = true;
                    }
                    continue;
                }
                if (!WidePrefixFingerprint::is_warm_continuation(slots_[i].prefix, prefix)) {
                    continue;
                }
                const std::size_t shared =
                    prefix.empty() ? 1u : WidePrefixFingerprint::shared_prefix_bytes(slots_[i].prefix, prefix);
                if (best_idle_warm == capacity_ || shared > best_warm_shared ||
                    (shared == best_warm_shared && slots_[i].last_used_seq > best_warm_lru)) {
                    best_idle_warm = i;
                    best_warm_shared = shared;
                    best_warm_lru = slots_[i].last_used_seq;
                }
            }
            if (best_idle_warm < capacity_) {
                if (limit_ && issued_ == limit_) return Result::exhausted;
                auto& s = slots_[best_idle_warm];
                s.active_request_id = request_id;
                s.last_used_seq = ++lru_clock_;
                s.pending_prefix = prefix;
                ++active_;
                if (limit_) ++issued_;
                out.slot_index = best_idle_warm;
                out.placement = WideCachePlacement{best_idle_warm + 1u, s.scope, true};
                out.evicted = false;
                out.cold_sibling = false;
                return Result::admitted;
            }
        }

        if (active_ == capacity_) return Result::full;
        if (limit_ && issued_ == limit_) return Result::exhausted;
        if (next_scope_ == std::numeric_limits<uint64_t>::max()) return Result::exhausted;

        // Prefix-aware 3-tier victim selection among idle lanes:
        //   Tier 0: empty idle lane (!ns)
        //   Tier 1: short-prefix idle lane (< kLongPrefixBytes), oldest LRU first
        //   Tier 2: long-prefix idle lane (>= kLongPrefixBytes), oldest LRU first
        unsigned victim = capacity_;
        unsigned victim_tier = 3;
        for (unsigned i = 0; i < capacity_; ++i) {
            if (slots_[i].active_request_id != 0) continue;
            unsigned tier = 0;
            if (slots_[i].ns) {
                tier = (slots_[i].prefix.total_bytes >= WidePrefixFingerprint::kLongPrefixBytes) ? 2u : 1u;
            }
            if (victim == capacity_ || tier < victim_tier ||
                (tier == victim_tier && slots_[i].last_used_seq < slots_[victim].last_used_seq)) {
                victim = i;
                victim_tier = tier;
                if (tier == 0) break;
            }
        }
        if (victim == capacity_) return Result::full;

        const bool is_long_req = (prefix.total_bytes >= WidePrefixFingerprint::kLongPrefixBytes);
        // Concurrent same-namespace request with a distinct long prefix landing on a
        // free (Tier 0) or short-prefix (Tier 1) lane publishes warm on its own lane
        // and monotonic scope so two concurrent long sessions of one house both stay warm.
        // Short concurrent bursts, duplicate-prefix concurrent retries, and Tier-2
        // spillovers remain cold non-publishing siblings (park=false).
        const bool is_cold_sibling =
            ns.has_value() && any_active_ns &&
            (!is_long_req || active_same_prefix || victim_tier >= 2u);
        const bool was_evicted = slots_[victim].ns.has_value();
        const uint64_t fresh_scope = ++next_scope_;
        slots_[victim].active_request_id = request_id;
        if (ns && !is_cold_sibling) {
            slots_[victim].ns = *ns;
            slots_[victim].scope = fresh_scope;
            slots_[victim].last_used_seq = ++lru_clock_;
            slots_[victim].prefix = {};
            slots_[victim].pending_prefix = prefix;
            out.placement = WideCachePlacement{victim + 1u, fresh_scope, true};
            out.cold_sibling = false;
        } else {
            // Unsigned cold caller OR concurrent signed same-namespace sibling:
            // independent cold lane with fresh monotonic scope, non-publishing (park=false).
            slots_[victim].ns.reset();
            slots_[victim].scope = 0;
            slots_[victim].last_used_seq = 0;
            slots_[victim].prefix = {};
            slots_[victim].pending_prefix = {};
            out.placement = WideCachePlacement{victim + 1u, fresh_scope, false};
            out.cold_sibling = is_cold_sibling;
        }
        ++active_;
        if (limit_) ++issued_;
        out.slot_index = victim;
        out.evicted = was_evicted;
        return Result::admitted;
    }

    Result admit_legacy(unsigned principal, uint64_t request_id, Lease& out) {
        out = {};
        if (!request_id) return Result::full;
        std::lock_guard lock(mu_);
        if (active_ == capacity_ || (principal && (legacy_marks_ & (1ull << principal)))) return Result::full;
        if (limit_ && issued_ == limit_) return Result::exhausted;
        unsigned slot = 0;
        if (principal && capacity_ > 1 && principal <= capacity_) {
            slot = principal - 1u;
            if (slots_[slot].active_request_id != 0) return Result::full;
        } else {
            while (slot < capacity_ && slots_[slot].active_request_id != 0) ++slot;
            if (slot == capacity_) return Result::full;
        }
        slots_[slot].active_request_id = request_id;
        if (principal) legacy_marks_ |= (1ull << principal);
        ++active_;
        if (limit_) ++issued_;
        out.slot_index = slot;
        out.legacy_principal = principal;
        out.placement = principal
            ? WideCachePlacement{capacity_ > 1 ? principal : 1u, principal, true}
            : WideCachePlacement{0u, 0u, false};
        out.evicted = false;
        out.cold_sibling = false;
        return Result::admitted;
    }

    bool solo() {
        std::lock_guard lock(mu_);
        return active_ == 1;
    }

    unsigned active_count() {
        std::lock_guard lock(mu_);
        return active_;
    }

    bool release(bool succeeded, const Lease& lease) {
        std::lock_guard lock(mu_);
        auto& slot = slots_[lease.slot_index];
        slot.active_request_id = 0;
        if (lease.legacy_principal) {
            legacy_marks_ &= ~(1ull << lease.legacy_principal);
        } else if (slot.ns) {
            if (succeeded && lease.placement.park) {
                slot.last_used_seq = ++lru_clock_;
                if (!slot.pending_prefix.empty()) {
                    slot.prefix = std::move(slot.pending_prefix);
                }
                slot.pending_prefix = {};
            } else {
                // Failed/cancelled request wiped GPU KV via Kind::done; drop
                // resident metadata so this now-empty idle slot is chosen first.
                slot.ns.reset();
                slot.scope = 0;
                slot.last_used_seq = 0;
                slot.prefix = {};
                slot.pending_prefix = {};
            }
        } else {
            slot.pending_prefix = {};
        }
        if (limit_ && succeeded) ++succeeded_;
        --active_;
        return limit_ && issued_ == limit_ && active_ == 0;
    }

    std::vector<SlotSnapshot> snapshot() {
        std::lock_guard lock(mu_);
        std::vector<SlotSnapshot> rows;
        rows.reserve(capacity_);
        for (unsigned i = 0; i < capacity_; ++i) {
            rows.push_back({i, slots_[i].active_request_id, slots_[i].ns.has_value(),
                            slots_[i].scope, slots_[i].prefix.total_bytes});
        }
        return rows;
    }

    bool passed() {
        std::lock_guard lock(mu_);
        return succeeded_ == limit_ && active_ == 0;
    }

private:
    struct Slot {
        uint64_t active_request_id{0};
        std::optional<WideNamespaceKey> ns;
        uint64_t scope{0};
        uint64_t last_used_seq{0};
        WidePrefixFingerprint prefix{};
        WidePrefixFingerprint pending_prefix{};
    };

    std::mutex mu_;
    const unsigned capacity_, limit_;
    unsigned active_{}, issued_{}, succeeded_{};
    uint64_t legacy_marks_{};
    uint64_t next_scope_{0}, lru_clock_{0};
    std::array<Slot, max_lanes> slots_{};
};

} // namespace kps::serve::borrowed
