// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
// Unicode pre-tokenization only. PCRE2 is generic regex infrastructure, not an
// inference/backend dependency. Patterns follow OpenAI's published tokenizers:
// https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace kps::keel::tokenizer_regex {
inline bool supported(const std::string& pre){return pre.empty()||pre=="gpt2"||pre=="gpt-2"||pre=="gpt-4o"||pre=="qwen2"||pre=="tekken"||pre=="tekken-v15"||pre=="tekken-num3"||pre=="tekken-v13";}
class Pattern {
 pcre2_code* code_{};
 public:
 explicit Pattern(const char* source){int error=0;PCRE2_SIZE offset=0;
  code_=pcre2_compile(reinterpret_cast<PCRE2_SPTR>(source),PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&error,&offset,nullptr);
  if(!code_)throw std::runtime_error("native tokenizer regex compile refused code="+std::to_string(error)+" offset="+std::to_string(offset));
 }
 ~Pattern(){pcre2_code_free(code_);}Pattern(const Pattern&)=delete;Pattern& operator=(const Pattern&)=delete;
 std::vector<std::string> split(const std::string& text)const{
  std::unique_ptr<pcre2_match_data,decltype(&pcre2_match_data_free)> data(pcre2_match_data_create_from_pattern(code_,nullptr),pcre2_match_data_free);
  if(!data)throw std::bad_alloc();std::vector<std::string> out;PCRE2_SIZE offset=0;
  while(offset<text.size()){
   // First match validates the entire immutable UTF-8 subject. Subsequent
   // matches begin at proven boundaries and must not rescan UTF-8 quadratically.
   const auto options=PCRE2_ANCHORED|(offset?PCRE2_NO_UTF_CHECK:0);
   const int rc=pcre2_match(code_,reinterpret_cast<PCRE2_SPTR>(text.data()),text.size(),offset,options,data.get(),nullptr);
   if(rc<1)throw std::invalid_argument("native tokenizer UTF-8/pattern match refused code="+std::to_string(rc));
   const auto* span=pcre2_get_ovector_pointer(data.get());
   if(span[0]!=offset||span[1]<=offset||span[1]>text.size())throw std::runtime_error("native tokenizer regex lost byte coverage");
   out.emplace_back(text.substr(offset,span[1]-offset));offset=span[1];
  }return out;
 }
};
inline std::vector<std::string> split(const std::string& text,const std::string& pre){
 if(!supported(pre))throw std::invalid_argument("unsupported native tokenizer pre-tokenizer: "+pre);
 if(pre=="tekken-v15"||pre=="tekken-num3"){
  // Official Mistral Tekken v15 pre-tokenization pattern (right-aligned 3-digit numbers).
  static const Pattern pattern(R"rx([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)rx");
  return pattern.split(text);
 }
 if(pre=="tekken"||pre=="tekken-v13"){
  static const Pattern pattern(R"rx([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)rx");
  return pattern.split(text);
 }
 if(pre=="qwen2"){
  static const Pattern pattern(R"rx((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)rx");
  return pattern.split(text);
 }
 if(pre=="gpt-4o"){
  static const Pattern pattern(R"rx([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)rx");
  return pattern.split(text);
 }
 static const Pattern pattern(R"rx('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)rx");
 return pattern.split(text);
}
inline std::string runtime(){char version[128]{},unicode[128]{};pcre2_config(PCRE2_CONFIG_VERSION,version);pcre2_config(PCRE2_CONFIG_UNICODE_VERSION,unicode);return std::string("PCRE2 ")+version+" Unicode "+unicode;}
}
