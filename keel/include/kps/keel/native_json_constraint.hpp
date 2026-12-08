// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
// Native incremental JSON-object grammar. No regex, llama, or schema fallback.
// This recognizes JSON syntax, NOT JSON Schema or Harmony/tool envelopes.
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel {
class NativeJsonObjectState {
 public:
  bool utf8_complete() const { return utf_left_==0; } // grammar metadata, never output bytes
  bool accepting() const { return root_done_ && stack_.empty() && lex_==Lex::None; }
  // Exact request-local parser metadata; no emitted value bytes are stored here.
  std::string mask_state_key() const {
    std::string out;
    const auto put=[&](std::uint64_t n){for(unsigned i=0;i<8;++i){out+=char(n&255);n>>=8;}};
    put(stack_.size());for(auto w:stack_)put(static_cast<unsigned>(w));
    put(static_cast<unsigned>(lex_));put(static_cast<unsigned>(number_));
    put(root_started_);put(root_done_);put(key_);put(low_);
    put(unicode_);put(digits_);put(utf_left_);put(utf_min_);put(utf_max_);
    put(literal_.size());out+=literal_;put(literal_cursor_);return out;
  }
  // Transactional even across multi-byte/multi-terminal token pieces.
  bool advance(std::string_view bytes) {
    if(bytes.empty())return false;
    auto next=*this;
    for(unsigned char c:bytes)if(!next.byte(c))return false;
    *this=std::move(next);return true;
  }
 private:
  enum class Want { KeyOrEnd, Key, Colon, Value, ValueOrEnd, ArrayValue, ObjectComma, ArrayComma };
  enum class Lex { None, String, Escape, Unicode, LowSlash, LowU, Literal, Number };
  enum class Num { Minus, Zero, Integer, Dot, Fraction, Exp, ExpSign, ExpDigits };
  std::vector<Want> stack_;
  Lex lex_{Lex::None};Num number_{Num::Zero};
  bool root_started_{false},root_done_{false},key_{false},low_{false};
  unsigned unicode_{0},digits_{0},utf_left_{0},utf_min_{0x80},utf_max_{0xbf};
  std::string literal_;std::size_t literal_cursor_{0};
  static bool ws(unsigned char c){return c==' '||c=='\t'||c=='\n'||c=='\r';}
  static int hex(unsigned char c){return c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:-1;}
  bool finish_value(){
    if(stack_.empty()){root_done_=true;return true;}
    auto& w=stack_.back();
    if(w==Want::Value)w=Want::ObjectComma;
    else if(w==Want::ValueOrEnd||w==Want::ArrayValue)w=Want::ArrayComma;
    else return false;
    return true;
  }
  bool push(Want w){if(stack_.size()>=64)return false;stack_.push_back(w);return true;}
  bool start_value(unsigned char c){
    if(c=='{')return push(Want::KeyOrEnd);
    if(c=='[')return push(Want::ValueOrEnd);
    if(c=='"'){lex_=Lex::String;key_=false;return true;}
    if(c=='t'||c=='f'||c=='n'){
      literal_=c=='t'?"true":c=='f'?"false":"null";literal_cursor_=1;lex_=Lex::Literal;return true;
    }
    if(c=='-'||(c>='0'&&c<='9')){
      lex_=Lex::Number;number_=c=='-'?Num::Minus:c=='0'?Num::Zero:Num::Integer;return true;
    }
    return false;
  }
  bool byte(unsigned char c){
    if(lex_==Lex::String){
      if(utf_left_){
        if(c<utf_min_||c>utf_max_)return false;
        --utf_left_;utf_min_=0x80;utf_max_=0xbf;return true;
      }
      if(c=='"'){lex_=Lex::None;if(key_){stack_.back()=Want::Colon;return true;}return finish_value();}
      if(c=='\\'){lex_=Lex::Escape;return true;}
      if(c<0x20)return false;
      if(c<0x80)return true;
      if(c>=0xc2&&c<=0xdf)utf_left_=1;
      else if(c>=0xe0&&c<=0xef){utf_left_=2;if(c==0xe0)utf_min_=0xa0;if(c==0xed)utf_max_=0x9f;}
      else if(c>=0xf0&&c<=0xf4){utf_left_=3;if(c==0xf0)utf_min_=0x90;if(c==0xf4)utf_max_=0x8f;}
      else return false;
      return true;
    }
    if(lex_==Lex::Escape){
      if(c=='u'){lex_=Lex::Unicode;unicode_=digits_=0;low_=false;return true;}
      if(c=='"'||c=='\\'||c=='/'||c=='b'||c=='f'||c=='n'||c=='r'||c=='t'){lex_=Lex::String;return true;}
      return false;
    }
    if(lex_==Lex::LowSlash){if(c!='\\')return false;lex_=Lex::LowU;return true;}
    if(lex_==Lex::LowU){if(c!='u')return false;lex_=Lex::Unicode;unicode_=digits_=0;low_=true;return true;}
    if(lex_==Lex::Unicode){
      int h=hex(c);if(h<0)return false;unicode_=unicode_*16+unsigned(h);
      if(++digits_!=4)return true;
      if(low_){if(unicode_<0xdc00||unicode_>0xdfff)return false;lex_=Lex::String;low_=false;}
      else if(unicode_>=0xd800&&unicode_<=0xdbff)lex_=Lex::LowSlash;
      else if(unicode_>=0xdc00&&unicode_<=0xdfff)return false;
      else lex_=Lex::String;
      return true;
    }
    if(lex_==Lex::Literal){
      if(c!=static_cast<unsigned char>(literal_[literal_cursor_]))return false;
      if(++literal_cursor_==literal_.size()){lex_=Lex::None;return finish_value();}
      return true;
    }
    if(lex_==Lex::Number){
      const bool digit=c>='0'&&c<='9';
      switch(number_){
        case Num::Minus:if(!digit)return false;number_=c=='0'?Num::Zero:Num::Integer;return true;
        case Num::Zero:if(digit)return false;break;
        case Num::Integer:if(digit)return true;break;
        case Num::Dot:if(!digit)return false;number_=Num::Fraction;return true;
        case Num::Fraction:if(digit)return true;break;
        case Num::Exp:if(c=='+'||c=='-'){number_=Num::ExpSign;return true;}[[fallthrough]];
        case Num::ExpSign:if(!digit)return false;number_=Num::ExpDigits;return true;
        case Num::ExpDigits:if(digit)return true;break;
      }
      if((number_==Num::Zero||number_==Num::Integer)&&c=='.'){number_=Num::Dot;return true;}
      if((number_==Num::Zero||number_==Num::Integer||number_==Num::Fraction)&&(c=='e'||c=='E')){number_=Num::Exp;return true;}
      lex_=Lex::None;if(!finish_value())return false;
      // Delimiter belongs to the enclosing grammar, not to the number.
    }
    if(ws(c))return true;
    if(!root_started_){if(c!='{')return false;root_started_=true;return push(Want::KeyOrEnd);}
    if(root_done_||stack_.empty())return false;
    auto w=stack_.back();
    if(w==Want::KeyOrEnd||w==Want::Key){
      if(c=='}'&&w==Want::KeyOrEnd){stack_.pop_back();return finish_value();}
      if(c!='"')return false;
      key_=true;lex_=Lex::String;return true;
    }
    if(w==Want::Colon){if(c!=':')return false;stack_.back()=Want::Value;return true;}
    if(w==Want::Value)return start_value(c);
    if(w==Want::ArrayValue)return start_value(c);
    if(w==Want::ValueOrEnd){
      if(c==']'){stack_.pop_back();return finish_value();}
      return start_value(c);
    }
    if(w==Want::ObjectComma){
      if(c==','){stack_.back()=Want::Key;return true;}
      if(c=='}'){stack_.pop_back();return finish_value();}return false;
    }
    if(w==Want::ArrayComma){
      if(c==','){
        stack_.back()=Want::ArrayValue;return true;
      }
      if(c==']'){stack_.pop_back();return finish_value();}return false;
    }
    return false;
  }
};
}
