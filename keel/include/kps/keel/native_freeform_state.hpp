// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_tool_schema.hpp"

namespace kps::keel {
// One JSON string's incremental unescape. The native JSON syntax engine owns
// validation; only complete escapes/codepoints reach the client projection.
class NativeInputStringDecoder {
 public:
  bool pending()const{return !bytes_.empty();}
  std::size_t pending_bytes()const{return bytes_.size();}
  std::string feed(unsigned char c){
    if(bytes_.empty()){
      if(c=='\\'){bytes_='\\';need_=2;return {};}
      if(c<128)return std::string(1,char(c));
      bytes_=char(c);need_=c<0xe0?2:c<0xf0?3:4;return {};
    }
    bytes_+=char(c);
    if(bytes_[0]=='\\'){
      if(bytes_.size()==2&&c=='u')need_=6;
      if(bytes_.size()==6&&bytes_[1]=='u'){
        const auto first=static_cast<unsigned>(std::stoul(bytes_.substr(2),nullptr,16));
        if(first>=0xd800&&first<=0xdbff)need_=12;
      }
      if(bytes_.size()!=need_)return {};
      auto out=native_json_wire::string("\""+bytes_+"\"");bytes_.clear();return out;
    }
    if(bytes_.size()!=need_)return {};auto out=std::move(bytes_);bytes_.clear();return out;
  }
 private:std::string bytes_;std::size_t need_{};
};

class NativeFreeformState {
 public:
  explicit NativeFreeformState(const std::string& kind){if(kind!="patch"&&kind!="file")throw std::invalid_argument("unknown freeform projection");}
  bool accepting()const{return phase_==Phase::Done&&json_.accepting();}
  std::string word_cache_key()const{
    if(!sealed_&&phase_==Phase::Value&&!decoder_.pending()&&json_.utf8_complete())return "json-input-string";
    return {};
  }
  void seal(){if(!accepting())throw std::logic_error("freeform handoff before complete JSON arguments");sealed_=true;}
  bool advance(std::string_view piece){
    if(piece.empty()||sealed_)return false;auto next=*this;
    if(!next.json_.advance(piece))return false;
    for(unsigned char c:piece)if(!next.json_byte(c))return false;
    *this=std::move(next);return true;
  }
  std::string project(const std::string& source,bool raw)const{
    if(!raw)return source.substr(0,native_json_wire::utf8_complete_prefix(source));
    if(!value_begin_)return {};
    const auto end=value_end_.value_or(visible_end_);
    return native_json_wire::string("\""+source.substr(*value_begin_,end-*value_begin_)+"\"");
  }
 private:
  enum class Phase{Open,KeyOpen,Key,Colon,ValueOpen,Value,End,Done};
  Phase phase_{Phase::Open};std::size_t consumed_{0},visible_end_{0};std::string key_;
  std::optional<std::size_t> value_begin_,value_end_;bool sealed_{false};
  NativeJsonObjectState json_;NativeInputStringDecoder decoder_;
  bool json_byte(unsigned char c){
    const auto at=consumed_++;
    if(phase_!=Phase::Key&&phase_!=Phase::Value&&native_json_wire::space(char(c)))return true;
    switch(phase_){
      case Phase::Open:if(c!='{')return false;phase_=Phase::KeyOpen;break;
      case Phase::KeyOpen:if(c!='"')return false;phase_=Phase::Key;break;
      case Phase::Key:
        if(c=='"'&&!decoder_.pending()){if(key_!="input")return false;phase_=Phase::Colon;}
        else{key_+=decoder_.feed(c);if(std::string("input").compare(0,key_.size(),key_)!=0)return false;}
        break;
      case Phase::Colon:if(c!=':')return false;phase_=Phase::ValueOpen;break;
      case Phase::ValueOpen:if(c!='"')return false;value_begin_=consumed_;visible_end_=consumed_;phase_=Phase::Value;break;
      case Phase::Value:
        if(c=='"'&&!decoder_.pending()){
          value_end_=at;phase_=Phase::End;break;
        }else{
          (void)decoder_.feed(c);
          visible_end_=consumed_-decoder_.pending_bytes();
        }break;
      case Phase::End:if(c!='}')return false;phase_=Phase::Done;break;
      case Phase::Done:return false;
    }return true;
  }
};
} // namespace kps::keel
