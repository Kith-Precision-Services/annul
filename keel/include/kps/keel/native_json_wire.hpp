// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include <map>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#include <string>
#include <string_view>
#include <vector>
#include <stdexcept>
namespace kps::keel {
namespace native_json_wire {
inline bool space(char c){return c==' '||c=='\r'||c=='\n'||c=='\t';}
inline void skip(std::string_view s,std::size_t& p){while(p<s.size()&&space(s[p]))++p;}
// Input has already passed the native UTF8-prefix validator. A partial BPE piece
// may end inside its last codepoint; an SSE JSON frame must not expose that tail.
inline std::size_t utf8_complete_prefix(std::string_view text){
  if(text.empty())return 0;std::size_t lead=text.size();
  while(lead&&(static_cast<unsigned char>(text[lead-1])&0xc0)==0x80)--lead;
  if(!lead)return 0;--lead;const auto c=static_cast<unsigned char>(text[lead]);
  const unsigned need=c<0x80?1:c<0xe0?2:c<0xf0?3:4;
  return text.size()-lead<need?lead:text.size();
}
inline std::string string(std::string_view s){
  if(s.size()<2||s.front()!='"'||s.back()!='"')throw std::runtime_error("JSON string required");
  std::string out;
  auto utf=[&](unsigned n){
    if(n<128)out+=char(n);
    else if(n<2048){out+=char(0xc0|(n>>6));out+=char(0x80|(n&63));}
    else if(n<65536){out+=char(0xe0|(n>>12));out+=char(0x80|((n>>6)&63));out+=char(0x80|(n&63));}
    else {out+=char(0xf0|(n>>18));out+=char(0x80|((n>>12)&63));out+=char(0x80|((n>>6)&63));out+=char(0x80|(n&63));}
  };
  auto hex4=[&](std::size_t& i){unsigned n=0;for(unsigned j=0;j<4;++j){
    if(++i>=s.size()-1)throw std::runtime_error("short unicode escape");
    char c=s[i];unsigned d=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:16;
    if(d==16)throw std::runtime_error("invalid unicode escape");n=n*16+d;}return n;};
  for(std::size_t i=1;i+1<s.size();++i){
    char c=s[i];if(c!='\\'){out+=c;continue;}
    if(++i>=s.size()-1)throw std::runtime_error("short escape");c=s[i];
    switch(c){
      case '"':case '\\':case '/':out+=c;break;
      case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;
      case 'b':out+='\b';break;case 'f':out+='\f';break;
      case 'u':{unsigned n=hex4(i);
        if(n>=0xd800&&n<=0xdbff){
          if(i+2>=s.size()-1||s[++i]!='\\'||s[++i]!='u')throw std::runtime_error("unpaired surrogate");
          unsigned low=hex4(i);if(low<0xdc00||low>0xdfff)throw std::runtime_error("invalid low surrogate");
          n=0x10000+((n-0xd800)<<10)+(low-0xdc00);
        }else if(n>=0xdc00&&n<=0xdfff)throw std::runtime_error("lone surrogate");
        utf(n);break;}
      default:throw std::runtime_error("invalid escape");
    }
  }return out;
}
inline std::uint64_t unsigned_integer(std::string_view raw,const char* name){
  if(raw.empty()||raw.front()=='"')throw std::runtime_error(std::string("invalid ")+name);
  std::uint64_t value=0;auto [end,error]=std::from_chars(raw.data(),raw.data()+raw.size(),value);
  if(error!=std::errc{}||end!=raw.data()+raw.size())throw std::runtime_error(std::string("invalid ")+name);
  return value;
}
inline double number(std::string_view raw,const char* name){
  const std::string text(raw);char* end=nullptr;errno=0;const double value=std::strtod(text.c_str(),&end);
  if(text.empty()||text.front()=='"'||errno==ERANGE||end!=text.c_str()+text.size()||!std::isfinite(value))
    throw std::runtime_error(std::string("invalid ")+name);
  return value;
}
// Called only after the whole document passed the native JSON syntax engine.
inline std::size_t end(std::string_view s,std::size_t p){
  bool quoted=false,escaped=false;unsigned depth=0;
  for(;p<s.size();++p){char c=s[p];
    if(quoted){if(escaped)escaped=false;else if(c=='\\')escaped=true;else if(c=='"')quoted=false;continue;}
    if(c=='"'){quoted=true;continue;}
    if(c=='{'||c=='['){++depth;continue;}
    if(c=='}'||c==']'){if(!depth)break;--depth;continue;}
    if(!depth&&(c==','||space(c)))break;
  }return p;
}
inline std::map<std::string,std::string_view> object(std::string_view s){
  while(!s.empty()&&space(s.front()))s.remove_prefix(1);
  while(!s.empty()&&space(s.back()))s.remove_suffix(1);
  if(s.size()<2||s.front()!='{'||s.back()!='}')throw std::runtime_error("JSON object required");
  std::map<std::string,std::string_view> fields;std::size_t p=1;
  while(true){skip(s,p);if(p>=s.size()-1)break;
    const auto begin=p;bool escaped=false;++p;
    for(;p<s.size();++p){char c=s[p];if(escaped)escaped=false;else if(c=='\\')escaped=true;else if(c=='"'){++p;break;}}
    auto key=string(s.substr(begin,p-begin));skip(s,p);
    if(p>=s.size()||s[p++]!=':')throw std::runtime_error("field lacks colon");skip(s,p);
    auto finish=end(s,p);if(!fields.emplace(key,s.substr(p,finish-p)).second)throw std::runtime_error("duplicate JSON field: "+key);
    p=finish;skip(s,p);if(p<s.size()&&s[p]==',')++p;else break;
  }return fields;
}
inline std::vector<std::string_view> array(std::string_view s){
  if(s.size()<2||s.front()!='['||s.back()!=']')throw std::runtime_error("array required");
  std::vector<std::string_view> values;std::size_t p=1;
  while(true){skip(s,p);if(p>=s.size()-1)break;auto finish=end(s,p);values.push_back(s.substr(p,finish-p));p=finish;skip(s,p);if(s[p]==',')++p;else break;}return values;
}
}
}
