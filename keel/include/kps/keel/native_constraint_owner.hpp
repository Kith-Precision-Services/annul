// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_required_tool.hpp"
#include "kps/keel/native_required_tool_choice.hpp"
#include "kps/keel/native_harmony_json.hpp"
#include <mutex>
namespace kps::keel {
// Exact decoded byte pieces. nullopt means a control token, never ordinary text.
// EOS is explicit and legal only after an accepting JSON object. No display
// token conversion, replacement Unicode, or grammar state stored in KV cache.
struct NativeConstraintVocabulary {
  std::vector<std::optional<std::string>> pieces;
  std::uint32_t eos{UINT32_MAX};
};
class NativeJsonConstraintOwner {
  // Pure allowed-row memo, scoped to one immutable request vocabulary/spec.
  // Hypothetical snapshots share computation, never grammar state/revisions.
  struct MaskMemo {
    mutable std::mutex mutex;
    std::optional<std::vector<std::uint32_t>> analysis;
    std::map<std::string,std::vector<std::uint32_t>> body;
    std::uint64_t builds{0},hits{0};
  };
 public:
  struct MaskMemoStats {std::uint64_t builds{},hits{};std::size_t body_entries{};bool analysis_cached{};};
  MaskMemoStats mask_memo_stats()const{std::lock_guard<std::mutex> lock(memo_->mutex);return {memo_->builds,memo_->hits,memo_->body.size(),bool(memo_->analysis)};}
  struct Binding { std::string model;std::uint64_t request{0},lease{0}; };
  class Trial {
    friend class NativeJsonConstraintOwner;
    std::uint64_t owner_{0},revision_{0};
    NativeJsonObjectState state_;std::optional<NativeRequiredToolChoiceState> tool_;std::optional<NativeHarmonyJsonState> harmony_;bool ended_{false};
   public: Trial()=default;
  };
  class MaskPlan {
    friend class NativeJsonConstraintOwner;
    std::uint64_t owner_{0},revision_{0};
    std::vector<std::uint32_t> draft_,words_;
    unsigned vocabulary_{0};
   public:
    const std::vector<std::uint32_t>& draft()const{return draft_;}
    const std::vector<std::uint32_t>& words()const{return words_;}
    unsigned vocabulary_size()const{return vocabulary_;}
    std::size_t rows()const{return draft_.size()+1;}
  };
  NativeJsonConstraintOwner(Binding binding,const NativeConstraintVocabulary& vocabulary)
      :NativeJsonConstraintOwner(std::move(binding),std::make_shared<const NativeConstraintVocabulary>(vocabulary)) {}
  NativeJsonConstraintOwner(Binding binding,std::shared_ptr<const NativeConstraintVocabulary> vocabulary)
      :binding_(std::move(binding)),vocabulary_(std::move(vocabulary)),owner_(next_owner()) {
    if(!vocabulary_||binding_.model.empty()||!binding_.request||!binding_.lease||vocabulary_->pieces.empty()||
        vocabulary_->pieces.size()>UINT32_MAX||vocabulary_->eos>=vocabulary_->pieces.size()||
        vocabulary_->pieces[vocabulary_->eos])throw std::invalid_argument("constraint owner/vocabulary identity invalid");
  }
  NativeJsonConstraintOwner(Binding binding,std::shared_ptr<const NativeConstraintVocabulary> vocabulary,
      const NativeRequiredTool& tool):NativeJsonConstraintOwner(std::move(binding),std::move(vocabulary)) {tool_.emplace(tool);}
  NativeJsonConstraintOwner(Binding binding,std::shared_ptr<const NativeConstraintVocabulary> vocabulary,
      NativeHarmonyJson):NativeJsonConstraintOwner(std::move(binding),std::move(vocabulary)){harmony_.emplace();}
  NativeJsonConstraintOwner(const NativeJsonConstraintOwner&)=delete;
  NativeJsonConstraintOwner& operator=(const NativeJsonConstraintOwner&)=delete;
  unsigned vocabulary_size()const{return static_cast<unsigned>(vocabulary_->pieces.size());}
  std::uint64_t revision()const{return revision_;}
  bool accepting()const{return tool_?tool_->accepting():harmony_?harmony_->accepting():state_.accepting();}
  bool ended()const{return ended_;}
  std::string tool_analysis()const{return tool_?tool_->analysis():std::string{};}
  std::string tool_arguments()const{return tool_?tool_->arguments():std::string{};}
  std::string tool_name()const{return tool_?tool_->name():std::string{};}
  std::string json_analysis()const{return harmony_?harmony_->analysis():std::string{};}
  std::string json_content()const{return harmony_?harmony_->content():std::string{};}
  const Binding& binding()const{return binding_;}
  // A bounded, immutable hypothetical prefix. Row i predicts after draft[0..i).
  // Never advance this owner or include EOS as an input followed by a bonus row.
  std::optional<MaskPlan> plan_masks(const std::vector<std::uint32_t>& proposal,
      std::size_t remaining_output,unsigned max_queries=48)const {
    if(ended_||!remaining_output||!max_queries||max_queries>48||revision_==UINT64_MAX)return {};
    NativeJsonConstraintOwner snapshot(*this,Snapshot{});
    MaskPlan out;out.owner_=owner_;out.revision_=revision_;out.vocabulary_=vocabulary_size();
    out.words_=snapshot.allowed_words();
    const auto limit=std::min<std::size_t>(proposal.size(),std::min<std::size_t>(max_queries-1,remaining_output-1));
    for(std::size_t i=0;i<limit;++i){
      const auto id=proposal[i];if(id==vocabulary_->eos)break;
      auto t=snapshot.prepare({id});if(!t||!snapshot.commit(*t))break;
      out.draft_.push_back(id);const auto row=snapshot.allowed_words();
      out.words_.insert(out.words_.end(),row.begin(),row.end());
    }
    return out;
  }
  bool owns(const MaskPlan& plan)const {
    return !ended_&&revision_!=UINT64_MAX&&plan.owner_==owner_&&plan.revision_==revision_&&
      plan.vocabulary_==vocabulary_size()&&plan.rows()<=48&&
      plan.words_.size()==plan.rows()*((std::size_t(plan.vocabulary_)+31)/32);
  }
  // GPU target acceptance is checked by the verifier; this independently binds
  // its accepted prefix plus final target token to the same grammar revision.
  std::optional<Trial> prepare_verified(const MaskPlan& plan,
      const std::vector<std::uint32_t>& output)const {
    if(!owns(plan)||output.empty()||output.size()>plan.rows())return {};
    for(std::size_t i=0;i+1<output.size();++i)if(output[i]!=plan.draft_[i])return {};
    return prepare(output);
  }
  // Prepare a speculative prefix without advancing durable state. A failed
  // piece rolls back the entire proposed prefix, not just its last byte.
  std::optional<Trial> prepare(const std::vector<std::uint32_t>& ids)const {
    if(ids.empty()||ended_)return {};
    Trial t;t.owner_=owner_;t.revision_=revision_;t.state_=state_;t.tool_=tool_;t.harmony_=harmony_;
    for(auto id:ids){
      if(t.ended_||id>=vocabulary_->pieces.size())return {};
      if(id==vocabulary_->eos){if(!(t.tool_?t.tool_->accepting():t.harmony_?t.harmony_->accepting():t.state_.accepting()))return {};if(t.tool_)t.tool_->seal();t.ended_=true;}
      else {
        if(!vocabulary_->pieces[id])return {};
        const auto& piece=*vocabulary_->pieces[id];
        if(t.harmony_&&t.harmony_->in_final()&&(piece=="<|start|>"||piece=="<|end|>"||piece=="<|channel|>"||piece=="<|message|>"))return {};
        if(!(t.tool_?t.tool_->advance(piece):t.harmony_?t.harmony_->advance(piece):t.state_.advance(piece)))return {};
      }
    }
    return t;
  }
  bool commit(Trial& t){
    if(t.owner_!=owner_||t.revision_!=revision_||ended_||revision_==UINT64_MAX)return false;
    state_=std::move(t.state_);tool_=std::move(t.tool_);harmony_=std::move(t.harmony_);ended_=t.ended_;t.owner_=0;++revision_;return true;
  }
  std::vector<std::uint32_t> allowed_words()const {
    std::vector<std::uint32_t> out((vocabulary_->pieces.size()+31)/32,0);
    if(ended_)return out;
    std::lock_guard<std::mutex> lock(memo_->mutex);
    const bool stable=(harmony_&&harmony_->stable_analysis_mask())||(tool_&&tool_->stable_analysis_mask());
    if(stable&&memo_->analysis){++memo_->hits;return *memo_->analysis;}
    const auto key=tool_?tool_->word_cache_key():std::string{};
    if(!key.empty()){const auto found=memo_->body.find(key);if(found!=memo_->body.end()){++memo_->hits;return found->second;}}
    ++memo_->builds;
    for(std::uint32_t id=0;id<vocabulary_->pieces.size();++id){
      bool legal=false;
      if(harmony_){
        if(id==vocabulary_->eos)legal=harmony_->accepting();
        else if(vocabulary_->pieces[id]){
          const auto& piece=*vocabulary_->pieces[id];
          const bool control=piece=="<|start|>"||piece=="<|end|>"||piece=="<|channel|>"||piece=="<|message|>";
          legal=!(harmony_->in_final()&&control)&&harmony_->can_advance(piece);
        }
      }else if(tool_){
        if(id==vocabulary_->eos)legal=tool_->accepting();
        else if(vocabulary_->pieces[id])legal=tool_->can_advance(*vocabulary_->pieces[id]);
      }else legal=bool(prepare({id}));
      if(legal)out[id/32]|=1u<<(id%32);
    }
    if(stable)memo_->analysis=out;
    if(!key.empty()&&(key.compare(0,9,"typed-v1:")!=0||memo_->body.size()<64))memo_->body[key]=out;
    return out;
  }
 private:
  struct Snapshot {};
  NativeJsonConstraintOwner(const NativeJsonConstraintOwner& source,Snapshot)
      :binding_(source.binding_),vocabulary_(source.vocabulary_),memo_(source.memo_),owner_(next_owner()),revision_(source.revision_),
       state_(source.state_),tool_(source.tool_),harmony_(source.harmony_),ended_(source.ended_) {}
  static std::uint64_t next_owner(){static std::atomic<std::uint64_t> n{1};return n.fetch_add(1);}
  Binding binding_;std::shared_ptr<const NativeConstraintVocabulary> vocabulary_;
  std::shared_ptr<MaskMemo> memo_{std::make_shared<MaskMemo>()};
  std::uint64_t owner_,revision_{1};NativeJsonObjectState state_;std::optional<NativeRequiredToolChoiceState> tool_;std::optional<NativeHarmonyJsonState> harmony_;bool ended_{false};
};
}
