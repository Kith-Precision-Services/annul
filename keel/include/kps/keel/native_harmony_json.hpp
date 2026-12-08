// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_json_constraint.hpp"
namespace kps::keel {
struct NativeHarmonyJson {}; // explicit analysis-first mode, never a global flag
// Starts after the already-prefilled <|start|>assistant. Analysis is mandatory,
// UTF8-valid and separate from the final JSON bytes. Return/EOS belongs to the
// request owner and is legal only once the final object accepts.
class NativeHarmonyJsonState {
 public:
  NativeHarmonyJsonState(){analysis_validator_.advance("{\"v\":\"");}
  bool accepting()const{return phase_==Phase::Json&&json_.accepting();}
  bool in_final()const{return phase_==Phase::Json;}
  bool stable_analysis_mask()const{return phase_==Phase::Analysis&&nonspace_&&pending_.empty()&&analysis_validator_.utf8_complete();}
  const std::string& analysis()const{return analysis_;}
  const std::string& content()const{return content_;}
  bool can_advance(std::string_view piece)const{
    if(piece.empty())return false;
    NativeHarmonyJsonState next;
    next.phase_=phase_;next.offset_=offset_;next.nonspace_=nonspace_;
    next.literal_=literal_;next.pending_=pending_;
    next.analysis_validator_=analysis_validator_;next.json_=json_;
    // Probe grammar only, not accumulated output. Large-vocabulary masks must
    // not copy the growing reasoning/final payload for every candidate token.
    for(unsigned char c:piece)if(!next.byte(c))return false;return true;
  }
  bool advance(std::string_view piece){
    if(piece.empty())return false;auto next=*this;
    for(unsigned char c:piece)if(!next.byte(c))return false;
    *this=std::move(next);return true;
  }
 private:
  enum class Phase{AnalysisPrefix,Analysis,FinalHeader,Json};
  Phase phase_{Phase::AnalysisPrefix};std::size_t offset_{0};bool nonspace_{false};
  std::string literal_{"<|channel|>analysis<|message|>"},analysis_,content_,pending_;
  NativeJsonObjectState analysis_validator_,json_;
  bool analysis_byte(unsigned char c){
    std::string encoded(1,char(c));
    if(c=='"')encoded="\\\"";else if(c=='\\')encoded="\\\\";
    else if(c=='\n')encoded="\\n";else if(c=='\r')encoded="\\r";else if(c=='\t')encoded="\\t";
    else if(c<32)return false;
    if(!analysis_validator_.advance(encoded))return false;
    analysis_+=char(c);if(c!=' '&&c!='\n'&&c!='\r'&&c!='\t')nonspace_=true;return true;
  }
  bool byte(unsigned char c){
    if(phase_==Phase::Json){if(!json_.advance(std::string(1,char(c))))return false;content_+=char(c);return true;}
    if(phase_==Phase::Analysis){
      if(pending_.empty()&&c!='<')return analysis_byte(c);
      pending_+=char(c);const std::string end="<|end|>";
      if(end.compare(0,pending_.size(),pending_)==0){
        if(pending_!=end)return true;
        auto check=analysis_validator_;
        if(!nonspace_||!check.advance("\"}")||!check.accepting())return false;
        pending_.clear();phase_=Phase::FinalHeader;offset_=0;
        literal_="<|start|>assistant<|channel|>final<|message|>";return true;
      }
      if(pending_.size()>=2&&pending_[1]=='|')return false;
      auto text=std::move(pending_);pending_.clear();
      // A literal '<' immediately before the structural end token must not
      // swallow the next '<' and turn that typed end into analysis text.
      if(!text.empty()&&text.back()=='<'){text.pop_back();pending_="<";}
      for(unsigned char b:text)if(!analysis_byte(b))return false;return true;
    }
    if(offset_>=literal_.size()||c!=static_cast<unsigned char>(literal_[offset_]))return false;
    if(++offset_==literal_.size()){phase_=phase_==Phase::AnalysisPrefix?Phase::Analysis:Phase::Json;offset_=0;}
    return true;
  }
};
}
