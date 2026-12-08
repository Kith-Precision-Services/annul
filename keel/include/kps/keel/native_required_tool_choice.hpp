// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_required_tool.hpp"

namespace kps::keel {
// The mask is the union of the request's still-legal recipients. Committing a
// token eliminates incompatible branches transactionally; a shared prefix is
// not a selected recipient. Existing per-function argument grammars stay exact.
class NativeRequiredToolChoiceState {
 public:
  explicit NativeRequiredToolChoiceState(const NativeRequiredTool& offered){
    if(offered.alternatives.size()>=128)throw std::invalid_argument("too many offered native functions");
    std::set<std::string> names;
    const auto add=[&](const NativeRequiredTool& tool){
      if(!names.insert(tool.name).second)throw std::invalid_argument("duplicate native function recipient");
      NativeRequiredTool single=tool;single.alternatives.clear();states_.emplace_back(std::move(single));
    };
    add(offered);
    for(const auto& tool:offered.alternatives){
      if(!tool.alternatives.empty())throw std::invalid_argument("nested native function catalogue");
      add(tool);
    }
  }
  bool accepting()const{return states_.size()==1&&states_.front().accepting();}
  void seal(){if(!accepting())throw std::logic_error("tool handoff has no selected complete recipient");states_.front().seal();}
  std::string word_cache_key()const{return states_.size()==1?states_.front().word_cache_key():std::string{};}
  std::string analysis()const{return states_.front().analysis();}
  std::string arguments()const{return states_.front().arguments();}
  std::string name()const{return states_.size()==1?states_.front().name():std::string{};}
  bool stable_analysis_mask()const{
    for(const auto& state:states_)if(!state.stable_analysis_mask())return false;
    return true;
  }
  bool can_advance(std::string_view piece)const{
    for(const auto& state:states_)if(state.can_advance(piece))return true;
    return false;
  }
  bool advance(std::string_view piece){
    std::vector<NativeRequiredToolState> next;next.reserve(states_.size());
    for(const auto& state:states_){auto branch=state;if(branch.advance(piece))next.push_back(std::move(branch));}
    if(next.empty())return false;
    states_=std::move(next);return true;
  }
 private:
  std::vector<NativeRequiredToolState> states_;
};
} // namespace kps::keel
