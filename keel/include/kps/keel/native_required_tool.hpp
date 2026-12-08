// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_tool_schema_state.hpp"
#include "kps/keel/native_freeform_state.hpp"
#include <set>
namespace kps::keel {
struct NativeRequiredTool {
  std::string name,description;
  std::vector<std::string> required_strings{};
  std::vector<std::string> property_descriptions{};
  // One request's offered functions. The first remains here for compatibility;
  // alternatives carry the other recipients, never another request's state.
  std::vector<NativeRequiredTool> alternatives{};
  std::shared_ptr<const NativeToolSchema> schema{};
  std::string schema_json{};
  std::string freeform_kind{};
  bool raw_output{false};
};
inline const NativeRequiredTool* native_required_tool_find(const NativeRequiredTool& offered,const std::string& name){
  if(offered.name==name)return &offered;
  for(const auto& tool:offered.alternatives)if(tool.name==name)return &tool;
  return nullptr;
}
inline bool native_tool_identifier(const std::string& s){
  if(s.empty()||s.size()>64)return false;
  for(unsigned char c:s)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-'))return false;
  return true;
}
// One function's Harmony envelope and request-owned argument grammar. The
// legacy closed/all-required-string path keeps its exact declared wire order;
// typed schemas carry optional/nested constraints before token selection.
// Harmony starts AFTER the already-prefilled <|start|>assistant.
class NativeRequiredToolState {
 public:
  explicit NativeRequiredToolState(NativeRequiredTool spec):spec_(std::make_shared<const NativeRequiredTool>(std::move(spec))){
    // Existing pre-admission callers construct this state as a validator; check
    // the whole offer there, before any GPU or KV owner is granted.
    if(spec_->alternatives.size()>=128)throw std::invalid_argument("too many offered native functions");
    std::set<std::string> names{spec_->name};
    for(const auto& alternative:spec_->alternatives){
      if(!alternative.alternatives.empty()||!names.insert(alternative.name).second)
        throw std::invalid_argument("nested/duplicate native function recipient");
      (void)NativeRequiredToolState(alternative);
    }
    if(!native_tool_identifier(spec_->name)||spec_->required_strings.size()>16)throw std::invalid_argument("tool schema/name outside native subset");
    std::set<std::string> keys;
    for(const auto& key:spec_->required_strings)if(!native_tool_identifier(key)||!keys.insert(key).second)throw std::invalid_argument("invalid/duplicate tool property");
    if(spec_->schema)(void)NativeToolSchemaState(spec_->schema);
    if(!spec_->freeform_kind.empty()){
      if(!spec_->schema||spec_->schema->types!=NativeToolSchema::Object||spec_->schema->additional||
          spec_->schema->properties.size()!=1||spec_->schema->required!=std::set<std::string>{"input"}||
          !spec_->schema->properties.count("input"))throw std::invalid_argument("freeform requires closed sole input:string schema");
      const auto& input=*spec_->schema->properties.at("input");
      if(input.types!=NativeToolSchema::String||input.min_length||input.max_length!=SIZE_MAX)
        throw std::invalid_argument("freeform input:string constraints unsupported");
      (void)NativeFreeformState(spec_->freeform_kind);
    }
    analysis_validator_.advance("{\"v\":\"");
    literal_="<|channel|>analysis<|message|>";
  }
  bool accepting()const{return freeform_?freeform_->accepting():phase_==Phase::Complete;}
  void seal(){if(freeform_)freeform_->seal();}
  std::string word_cache_key()const{
    if(freeform_)return freeform_->word_cache_key();
    if(phase_!=Phase::Typed||!typed_)return {};
    auto key=typed_->word_cache_key();
    if(key.empty())return {};
    return "typed-v1:"+std::to_string(reinterpret_cast<std::uintptr_t>(spec_.get()))+":"+key;
  }
  std::string analysis()const{return analysis_.substr(0,native_json_wire::utf8_complete_prefix(analysis_));}
  std::string arguments()const{return freeform_?freeform_->project(arguments_,spec_->raw_output):arguments_.substr(0,native_json_wire::utf8_complete_prefix(arguments_));}
  const std::string& name()const{return spec_->name;}
  bool stable_analysis_mask()const{return phase_==Phase::Analysis&&nonspace_&&pending_.empty()&&analysis_validator_.utf8_complete();}
  bool can_advance(std::string_view piece)const{
    if(piece.empty())return false;
    NativeRequiredToolState next(*this,GrammarProbe{});
    if(!next.consume(piece))return false;
    return true;
  }
  bool advance(std::string_view piece){
    if(piece.empty())return false;auto next=*this;
    if(!next.consume(piece))return false;
    *this=std::move(next);return true;
  }
 private:
  enum class Phase{AnalysisPrefix,Analysis,Header,Key,Value,Typed,Freeform,Close,Complete};
  std::shared_ptr<const NativeRequiredTool> spec_;Phase phase_{Phase::AnalysisPrefix};
  std::string literal_,analysis_,arguments_,pending_;
  std::size_t offset_{0},property_{0};bool nonspace_{false},string_started_{false},escaped_{false};
  NativeJsonObjectState analysis_validator_,value_validator_;
  std::optional<NativeToolSchemaState> typed_;
  std::optional<NativeFreeformState> freeform_;
  struct GrammarProbe {};
  NativeRequiredToolState(const NativeRequiredToolState& source,GrammarProbe)
      :spec_(source.spec_),phase_(source.phase_),literal_(source.literal_),pending_(source.pending_),
       offset_(source.offset_),property_(source.property_),nonspace_(source.nonspace_),
       string_started_(source.string_started_),escaped_(source.escaped_),
       analysis_validator_(source.analysis_validator_),value_validator_(source.value_validator_),typed_(source.typed_),freeform_(source.freeform_){}
  bool consume(std::string_view piece){
    for(std::size_t i=0;i<piece.size();++i){
      if(phase_==Phase::Freeform){const auto bytes=piece.substr(i);if(!freeform_->advance(bytes))return false;arguments_.append(bytes);return true;}
      if(phase_==Phase::Typed){
        const auto bytes=piece.substr(i);if(!typed_->advance(bytes))return false;
        arguments_.append(bytes);if(typed_->accepting())phase_=Phase::Complete;return true;
      }
      if(!byte(static_cast<unsigned char>(piece[i])))return false;
    }return true;
  }
  void literal(Phase phase,std::string text){phase_=phase;literal_=std::move(text);offset_=0;}
  bool analysis_byte(unsigned char c){
    std::string encoded(1,char(c));
    if(c=='"')encoded="\\\"";else if(c=='\\')encoded="\\\\";
    else if(c=='\n')encoded="\\n";else if(c=='\r')encoded="\\r";else if(c=='\t')encoded="\\t";
    else if(c<32)return false;
    if(!analysis_validator_.advance(encoded))return false;
    analysis_+=char(c);if(c!=' '&&c!='\n'&&c!='\r'&&c!='\t')nonspace_=true;return true;
  }
  bool byte(unsigned char c){
    if(phase_==Phase::Complete)return false;
    if(phase_==Phase::Analysis){
      if(pending_.empty()&&c!='<')return analysis_byte(c);
      pending_+=char(c);const std::string end="<|end|>";
      if(end.compare(0,pending_.size(),pending_)==0){
        if(pending_!=end)return true;
        auto check=analysis_validator_;
        if(!nonspace_||!check.advance("\"}")||!check.accepting())return false;
        pending_.clear();literal(Phase::Header,"<|start|>assistant to=functions."+spec_->name+"<|channel|>commentary<|message|>");return true;
      }
      if(pending_.size()>=2&&pending_[1]=='|')return false; // no foreign Harmony control in analysis
      const auto text=std::move(pending_);pending_.clear();for(unsigned char b:text)if(!analysis_byte(b))return false;return true;
    }
    if(phase_==Phase::Value){
      if(!string_started_){if(c!='"')return false;string_started_=true;}
      else if(c=='"'&&!escaped_){
        if(!value_validator_.advance("\"}")||!value_validator_.accepting())return false;
        arguments_+='"';++property_;
        if(property_==spec_->required_strings.size())literal(Phase::Close,"}");
        else literal(Phase::Key,",\""+spec_->required_strings[property_]+"\":");
        return true;
      }
      if(!value_validator_.advance(std::string(1,char(c))))return false;
      arguments_+=char(c);if(escaped_)escaped_=false;else if(c=='\\')escaped_=true;return true;
    }
    if(offset_>=literal_.size()||c!=static_cast<unsigned char>(literal_[offset_]))return false;
    if(phase_==Phase::Key||phase_==Phase::Close)arguments_+=char(c);
    if(++offset_!=literal_.size())return true;
    switch(phase_){
      case Phase::AnalysisPrefix:phase_=Phase::Analysis;break;
      case Phase::Header:
        if(!spec_->freeform_kind.empty()){freeform_.emplace(spec_->freeform_kind);phase_=Phase::Freeform;}
        else if(spec_->schema){typed_.emplace(spec_->schema);phase_=Phase::Typed;}
        else if(spec_->required_strings.empty())literal(Phase::Close,"{}");
        else literal(Phase::Key,"{\""+spec_->required_strings.front()+"\":");break;
      case Phase::Key:phase_=Phase::Value;string_started_=escaped_=false;value_validator_=NativeJsonObjectState{};value_validator_.advance("{\"v\":");break;
      case Phase::Close:phase_=Phase::Complete;break;
      default:return false;
    }return true;
  }
};
}
