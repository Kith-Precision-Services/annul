// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_tool_schema.hpp"

namespace kps::keel {
// Syntax and typed ownership advance together. Probe copies contain parser
// metadata, keys and numeric prefixes, never previously emitted string bodies.
class NativeToolSchemaState {
 public:
  explicit NativeToolSchemaState(std::shared_ptr<const NativeToolSchema> root):root_(std::move(root)){
    if(!root_||!(root_->types&NativeToolSchema::Object))throw std::invalid_argument("tool arguments require an object schema");
  }
  static constexpr std::size_t kMaxWsStreak = 16;
  bool accepting()const{return done_&&syntax_.accepting();}
  std::size_t ws_remaining()const noexcept{return ws_streak_<kMaxWsStreak?(kMaxWsStreak-ws_streak_):0;}
  const char* diagnostic_lex()const noexcept{
    switch(lex_){
      case Lex::None: return "none";
      case Lex::String: return key_ ? "key" : "string";
      case Lex::Number: return "number";
      case Lex::Literal: return "literal";
    }
    return "unknown";
  }
  std::size_t ws_streak()const noexcept{return ws_streak_;}
  // True when inside an unbounded JSON string (value string with no enum/length
  // caps, OR object key when additionalProperties is true), at a clean UTF-8/escape
  // boundary: every plain non-quote, non-backslash, non-control UTF-8 token is
  // unconditionally legal in O(1)!
  bool is_unbounded_string_body()const noexcept{
    if(done_||lex_!=Lex::String||escape_!=Escape::None||!syntax_.utf8_complete())return false;
    if(key_){
      return !frames_.empty()&&frames_.back().schema->additional;
    }
    return scalar_&&scalar_->enum_literals.empty()&&scalar_->min_length==0&&scalar_->max_length==SIZE_MAX;
  }
  // True when positioned between JSON tokens (leading whitespace is skipped so
  // masks can index by first non-whitespace byte instead of scanning 100K space tokens!).
  bool is_lex_none()const noexcept{
    return !done_&&lex_==Lex::None;
  }
  bool may_accept_first_non_ws_byte(unsigned char c)const{
    if(done_||lex_!=Lex::None||ws(c))return false;
    if(!started_)return c=='{';
    if(frames_.empty())return false;
    const auto& frame=frames_.back();
    switch(frame.want){
      case Want::KeyOrEnd: return c=='"'||(c=='}'&&object_complete(frame));
      case Want::Key: return c=='"';
      case Want::Colon: return c==':';
      case Want::ObjectComma: return (c==','&&more_keys(frame))||(c=='}'&&object_complete(frame));
      case Want::ArrayComma: return c==','||c==']';
      case Want::Value:
      case Want::ArrayValueOrEnd:
      case Want::ArrayValue: {
        if(frame.want==Want::ArrayValueOrEnd&&c==']')return true;
        const auto& sc=(frame.want==Want::Value)?frame.current:(frame.schema->items?frame.schema->items:native_any_tool_schema());
        if(!sc)return true;
        if(!sc->enum_literals.empty()){
          for(const auto& lit:sc->enum_literals)if(!lit.empty()&&static_cast<unsigned char>(lit[0])==c)return true;
          return false;
        }
        if(c=='{')return (sc->types&Schema::Object)!=0;
        if(c=='[')return (sc->types&Schema::Array)!=0;
        if(c=='"')return (sc->types&Schema::String)!=0;
        if(c=='t'||c=='f')return (sc->types&Schema::Boolean)!=0;
        if(c=='n')return (sc->types&Schema::Null)!=0;
        if(c=='-'||(c>='0'&&c<='9'))return (sc->types&(Schema::Integer|Schema::Number))!=0;
        return false;
      }
    }
    return false;
  }
  bool may_accept_first_byte(unsigned char c)const{
    if(done_)return false;
    if(lex_==Lex::String){
      if(key_){
        const std::size_t n=key_bytes_.size();
        const auto& frame=frames_.back();
        if(frame.schema->additional)return true;
        for(const auto& [name,unused]:frame.schema->properties){
          if(frame.seen.count(name))continue;
          const auto enc=native_schema_quote(name);
          if(n<enc.size()&&enc.compare(0,n,key_bytes_)==0&&static_cast<unsigned char>(enc[n])==c)return true;
        }
        return false;
      }
      if(!scalar_->enum_literals.empty()){
        const std::size_t n=value_bytes_.size();
        for(const auto& lit:scalar_->enum_literals){
          if(n<lit.size()&&lit.compare(0,n,value_bytes_)==0&&static_cast<unsigned char>(lit[n])==c)return true;
        }
        return false;
      }
      return c>=0x20;
    }
    if(lex_==Lex::Literal){
      return literal_at_<literal_.size()&&c==static_cast<unsigned char>(literal_[literal_at_]);
    }
    if(lex_==Lex::Number){
      return (c>='0'&&c<='9')||c=='-'||c=='+'||c=='.'||c=='e'||c=='E'||ws(c)||c==','||c=='}'||c==']';
    }
    if(ws(c))return ws_streak_<kMaxWsStreak;
    return may_accept_first_non_ws_byte(c);
  }
  std::string word_cache_key()const{
    // Cache ALL stable states (structural Lex::None, unbounded strings, open keys,
    // closed keys, enums, literals, numbers) while erasing irrelevant array counts
    // so every element in an array of objects hits the mask cache in O(1)!
    if(done_)return {};
    if(lex_==Lex::String&&(escape_!=Escape::None||!syntax_.utf8_complete()))return {};
    if(lex_==Lex::String&&!key_&&scalar_&&(scalar_->min_length||scalar_->max_length!=SIZE_MAX))return {};
    // Open additional key strings share one mask once started if seen set is identical,
    // except if a closing '"' could duplicate an already-seen key (keep key_bytes_ when short).
    if(lex_==Lex::String&&key_&&key_bytes_.size()>32)return {};
    if(lex_==Lex::Number&&number_.size()>16)return {};
    std::string out="typed-v2";
    const auto put=[&](std::uint64_t n){for(unsigned i=0;i<8;++i){out+=char(n&255);n>>=8;}};
    const auto text=[&](const std::string& s){put(s.size());out+=s;};
    const auto node=[&](const Node& n){put(reinterpret_cast<std::uintptr_t>(n.get()));};
    node(root_);node(scalar_);put(frames_.size());
    for(const auto& f:frames_){
      node(f.schema);node(f.current);put(static_cast<unsigned>(f.want));
      if(f.schema->min_items||f.schema->max_items!=SIZE_MAX)put(f.count);
      put(f.seen.size());for(const auto& s:f.seen)text(s);
    }
    put(static_cast<unsigned>(lex_));put(static_cast<unsigned>(escape_));
    put(started_);put(done_);put(key_);
    if(lex_==Lex::None)put(ws_streak_);
    if(lex_==Lex::String&&key_)text(key_bytes_);
    if(lex_==Lex::String&&!key_&&scalar_&&!scalar_->enum_literals.empty())text(value_bytes_);
    if(lex_==Lex::Number)text(number_);
    if(lex_==Lex::Literal){text(literal_);put(literal_at_);}
    text(syntax_.mask_state_key());return out;
  }
  bool advance(std::string_view piece){
    if(piece.empty())return false;auto next=*this;
    if(!next.syntax_.advance(piece))return false;
    for(unsigned char c:piece)if(!next.byte(c))return false;
    *this=std::move(next);return true;
  }
 private:
  using Schema=NativeToolSchema;
  using Node=std::shared_ptr<const Schema>;
  enum class Want {KeyOrEnd,Key,Colon,Value,ObjectComma,ArrayValueOrEnd,ArrayValue,ArrayComma};
  enum class Lex {None,String,Number,Literal};
  enum class Escape {None,Slash,Unicode,LowSlash,LowU,LowUnicode};
  struct Frame {Node schema,current;Want want;std::set<std::string> seen;std::size_t count{0};};
  Node root_,scalar_;std::vector<Frame> frames_;NativeJsonObjectState syntax_;
  Lex lex_{Lex::None};Escape escape_{Escape::None};
  bool started_{false},done_{false},key_{false};std::size_t characters_{0},ws_streak_{0};
  std::string key_bytes_,value_bytes_,number_,literal_;std::size_t literal_at_{0};unsigned unicode_{0},digits_{0};
  static bool ws(unsigned char c){return native_json_wire::space(char(c));}
  bool enum_prefix(std::string_view prefix)const{
    if(!scalar_||scalar_->enum_literals.empty())return true;
    for(const auto& lit:scalar_->enum_literals){
      if(lit.compare(0,prefix.size(),prefix)==0)return true;
    }
    return false;
  }
  bool enum_exact(std::string_view value)const{
    if(!scalar_||scalar_->enum_literals.empty())return true;
    for(const auto& lit:scalar_->enum_literals){
      if(lit==value)return true;
    }
    return false;
  }
  bool finish_value(){
    if(frames_.empty()){done_=true;return true;}
    auto& frame=frames_.back();
    if(frame.want==Want::Value)frame.want=Want::ObjectComma;
    else if(frame.want==Want::ArrayValue||frame.want==Want::ArrayValueOrEnd){frame.want=Want::ArrayComma;++frame.count;}
    else return false;return true;
  }
  bool object_complete(const Frame& frame)const{
    for(const auto& key:frame.schema->required)if(!frame.seen.count(key))return false;return true;
  }
  bool more_keys(const Frame& frame)const{
    if(frame.schema->additional)return true;
    for(const auto& [name,unused]:frame.schema->properties)if(!frame.seen.count(name))return true;return false;
  }
  bool key_prefix()const{
    const auto& frame=frames_.back();if(frame.schema->additional)return true;
    for(const auto& [name,unused]:frame.schema->properties)if(!frame.seen.count(name)){
      const auto encoded=native_schema_quote(name);
      if(encoded.compare(0,key_bytes_.size(),key_bytes_)==0)return true;
    }
    return false;
  }
  bool integer_prefix()const{
    if((scalar_->types&Schema::Number)||!(scalar_->types&Schema::Integer))return true;
    const long double low=scalar_->minimum?std::ceil(*scalar_->minimum):-std::numeric_limits<double>::max();
    const long double high=scalar_->maximum?std::floor(*scalar_->maximum):std::numeric_limits<double>::max();
    if(number_=="-")return low<=0;
    const bool negative=number_.front()=='-';const auto digits=number_.substr(unsigned(negative));
    if(digits=="0")return low<=0&&high>=0;
    char* end=nullptr;const long double prefix=std::strtold(digits.c_str(),&end);
    if(!std::isfinite(prefix)||end!=digits.c_str()+digits.size())return false;
    long double scale=1;
    for(unsigned i=0;i<=308;++i){
      const auto a=prefix*scale,b=(prefix+1)*scale-1;
      if(negative){if(-b<=high&&-a>=low)return true;if(-a<low)return false;}
      else{if(a<=high&&b>=low)return true;if(a>high)return false;}
      scale*=10;
    }return false;
  }
  bool number_complete()const{
    if(!enum_exact(number_))return false;
    try{const auto value=native_json_wire::number(number_,"tool number");
      if(!(scalar_->types&Schema::Number)&&std::floor(value)!=value)return false;
      return (!scalar_->minimum||value>=*scalar_->minimum)&&(!scalar_->maximum||value<=*scalar_->maximum);
    }catch(const std::exception&){return false;}
  }
  bool start_string(bool key,Node schema){
    key_=key;scalar_=std::move(schema);lex_=Lex::String;escape_=Escape::None;characters_=0;
    key_bytes_=key?"\"":"";
    value_bytes_=(!key&&!scalar_->enum_literals.empty())?"\"":"";
    if(key)return key_prefix();
    return scalar_->enum_literals.empty()||enum_prefix(value_bytes_);
  }
  bool start_value(Node schema,unsigned char c){
    scalar_=std::move(schema);
    if(c=='{'){
      if(!(scalar_->types&Schema::Object)||!scalar_->enum_literals.empty())return false;
      frames_.push_back({scalar_,{},Want::KeyOrEnd,{}});return true;
    }
    if(c=='['){
      if(!(scalar_->types&Schema::Array)||!scalar_->enum_literals.empty())return false;
      frames_.push_back({scalar_,{},Want::ArrayValueOrEnd,{}});return true;
    }
    if(c=='"')return (scalar_->types&Schema::String)&&start_string(false,scalar_);
    if(c=='t'||c=='f'||c=='n'){
      if(!(scalar_->types&(c=='n'?Schema::Null:Schema::Boolean)))return false;
      literal_=c=='t'?"true":c=='f'?"false":"null";
      if(!enum_exact(literal_))return false;
      literal_at_=1;lex_=Lex::Literal;return true;
    }
    if(c=='-'||(c>='0'&&c<='9')){
      if(!(scalar_->types&(Schema::Integer|Schema::Number)))return false;
      number_=char(c);lex_=Lex::Number;
      return enum_prefix(number_)&&integer_prefix();
    }return false;
  }
  bool string_byte(unsigned char c){
    if(key_){key_bytes_+=char(c);if(!key_prefix())return false;}
    else if(!scalar_->enum_literals.empty()){value_bytes_+=char(c);if(!enum_prefix(value_bytes_))return false;}
    if(escape_==Escape::None){
      if(c=='"'){
        lex_=Lex::None;
        if(key_){
          auto& frame=frames_.back();const auto name=native_json_wire::string(key_bytes_);
          if(!frame.seen.insert(name).second)return false;
          const auto found=frame.schema->properties.find(name);
          if(found==frame.schema->properties.end()&&!frame.schema->additional)return false;
          frame.current=found!=frame.schema->properties.end()?found->second:frame.schema->additional_schema?frame.schema->additional_schema:native_any_tool_schema();
          frame.want=Want::Colon;return true;
        }
        if(!scalar_->enum_literals.empty()&&!enum_exact(value_bytes_))return false;
        return characters_>=scalar_->min_length&&finish_value();
      }
      if(!key_&&characters_>=scalar_->max_length&&(c&0xc0)!=0x80)return false;
      if(c=='\\'){escape_=Escape::Slash;return true;}
      if((c&0xc0)!=0x80)++characters_;
    }else if(escape_==Escape::Slash){
      if(c=='u'){escape_=Escape::Unicode;unicode_=digits_=0;}
      else{++characters_;escape_=Escape::None;}
    }else if(escape_==Escape::LowSlash){escape_=Escape::LowU;}
    else if(escape_==Escape::LowU){escape_=Escape::LowUnicode;unicode_=digits_=0;}
    else{
      const unsigned value=c<='9'?c-'0':c<='F'?c-'A'+10:c-'a'+10;unicode_=unicode_*16+value;
      if(++digits_==4){
        if(escape_==Escape::Unicode&&unicode_>=0xd800&&unicode_<=0xdbff)escape_=Escape::LowSlash;
        else{++characters_;escape_=Escape::None;}
      }
    }
    return key_||characters_<=scalar_->max_length;
  }
  bool byte(unsigned char c){
    if(lex_==Lex::String)return string_byte(c);
    if(lex_==Lex::Literal){
      if(literal_at_>=literal_.size()||c!=static_cast<unsigned char>(literal_[literal_at_++]))return false;
      if(literal_at_==literal_.size()){lex_=Lex::None;return finish_value();}return true;
    }
    if(lex_==Lex::Number){
      if((c>='0'&&c<='9')||c=='-'||c=='+'||c=='.'||c=='e'||c=='E'){
        if(!(scalar_->types&Schema::Number)&&(c=='.'||c=='e'||c=='E'||c=='+'))return false;
        number_+=char(c);return enum_prefix(number_)&&integer_prefix();
      }
      if(!number_complete())return false;lex_=Lex::None;if(!finish_value())return false;
      // The same delimiter now belongs to the enclosing typed frame. The JSON
      // syntax engine already consumed it once; do not advance syntax twice.
    }
    if(ws(c)){if(ws_streak_>=kMaxWsStreak)return false;++ws_streak_;return true;}
    ws_streak_=0;
    if(done_)return false;
    if(!started_){started_=true;return c=='{'&&start_value(root_,c);}
    if(frames_.empty())return false;auto& frame=frames_.back();
    switch(frame.want){
      case Want::KeyOrEnd:case Want::Key:
        if(c=='}'&&frame.want==Want::KeyOrEnd&&object_complete(frame)){frames_.pop_back();return finish_value();}
        return c=='"'&&more_keys(frame)&&start_string(true,native_any_tool_schema());
      case Want::Colon:if(c!=':')return false;frame.want=Want::Value;return true;
      case Want::Value:return start_value(frame.current,c);
      case Want::ObjectComma:
        if(c==','&&more_keys(frame)){frame.want=Want::Key;return true;}
        if(c=='}'&&object_complete(frame)){frames_.pop_back();return finish_value();}return false;
      case Want::ArrayValueOrEnd:case Want::ArrayValue:
        if(c==']'&&frame.want==Want::ArrayValueOrEnd&&frame.count>=frame.schema->min_items){frames_.pop_back();return finish_value();}
        if(frame.count>=frame.schema->max_items)return false;
        return start_value(frame.schema->items?frame.schema->items:native_any_tool_schema(),c);
      case Want::ArrayComma:
        if(c==','&&frame.count<frame.schema->max_items){frame.want=Want::ArrayValue;return true;}
        if(c==']'&&frame.count>=frame.schema->min_items){frames_.pop_back();return finish_value();}return false;
    }return false;
  }
};
} // namespace kps::keel
