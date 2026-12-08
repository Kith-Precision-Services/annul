// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"
#include <algorithm>
#include <limits>
#include <set>

namespace kps::keel {
struct NativeToolSchema {
  enum Type:unsigned {Object=1,Array=2,String=4,Integer=8,Number=16,Boolean=32,Null=64,Any=127};
  unsigned types{Any};
  std::map<std::string,std::shared_ptr<const NativeToolSchema>> properties;
  std::set<std::string> required;
  bool additional{true};
  std::shared_ptr<const NativeToolSchema> additional_schema,items;
  std::optional<double> minimum,maximum;
  std::size_t min_length{0},max_length{SIZE_MAX},min_items{0},max_items{SIZE_MAX};
};
inline std::shared_ptr<const NativeToolSchema> native_any_tool_schema(){
  static const auto any=std::make_shared<const NativeToolSchema>();return any;
}
inline std::string native_schema_quote(const std::string& text){
  const char* hex="0123456789abcdef";std::string out="\"";
  for(unsigned char c:text){if(c=='"'||c=='\\'){out+='\\';out+=char(c);}
    else if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}else out+=char(c);}
  return out+'"';
}
// Compile only implemented keywords. Unknown constraints refuse before grant;
// annotations are retained by the caller in the original prompt schema bytes.
inline std::shared_ptr<const NativeToolSchema> native_compile_tool_schema(std::string_view raw,unsigned depth=0,unsigned* budget=nullptr){
  using namespace native_json_wire;
  unsigned local=0;if(!budget)budget=&local;
  if(depth==0){NativeJsonObjectState syntax;const auto document="{\"schema\":"+std::string(raw)+"}";
    if(!syntax.advance(document)||!syntax.accepting())throw std::invalid_argument("invalid schema JSON");}
  if(depth>=64||++*budget>4096)throw std::invalid_argument("native schema depth/node bound exceeded");
  if(raw=="true")return native_any_tool_schema();
  if(raw=="false")throw std::invalid_argument("false/unsatisfiable tool schema unsupported");
  const auto fields=object(raw);auto node=std::make_shared<NativeToolSchema>();
  const std::set<std::string> implemented={"type","properties","required","additionalProperties","items","minimum","maximum","minLength","maxLength","minItems","maxItems"};
  const std::set<std::string> annotations={"description","title","default","examples","$schema","$comment"};
  for(const auto& [key,value]:fields)if(!implemented.count(key)&&!annotations.count(key))throw std::invalid_argument("unsupported native schema keyword: "+key);
  if(fields.count("type")){
    auto type=[](const std::string& name)->unsigned{
      if(name=="object")return NativeToolSchema::Object;if(name=="array")return NativeToolSchema::Array;
      if(name=="string")return NativeToolSchema::String;if(name=="integer")return NativeToolSchema::Integer;
      if(name=="number")return NativeToolSchema::Number;if(name=="boolean")return NativeToolSchema::Boolean;
      if(name=="null")return NativeToolSchema::Null;throw std::invalid_argument("unsupported native schema type: "+name);
    };
    const auto value=fields.at("type");node->types=0;
    if(!value.empty()&&value.front()=='['){for(auto item:array(value)){const auto bit=type(string(item));if(node->types&bit)throw std::invalid_argument("duplicate schema type");node->types|=bit;}}
    else node->types=type(string(value));
    if(!node->types)throw std::invalid_argument("empty schema type union");
  }
  if(fields.count("properties"))for(const auto& [key,value]:object(fields.at("properties")))
    node->properties.emplace(key,native_compile_tool_schema(value,depth+1,budget));
  if(fields.count("required"))for(auto value:array(fields.at("required")))
    if(!node->required.insert(string(value)).second)throw std::invalid_argument("duplicate required property");
  if(fields.count("additionalProperties")){
    const auto value=fields.at("additionalProperties");node->additional=value!="false";
    if(value!="true"&&value!="false")node->additional_schema=native_compile_tool_schema(value,depth+1,budget);
  }
  for(const auto& key:node->required)if(!node->properties.count(key)&&!node->additional)
    throw std::invalid_argument("required property forbidden by additionalProperties:false");
  if(fields.count("items"))node->items=native_compile_tool_schema(fields.at("items"),depth+1,budget);
  if(fields.count("minimum"))node->minimum=number(fields.at("minimum"),"schema minimum");
  if(fields.count("maximum"))node->maximum=number(fields.at("maximum"),"schema maximum");
  if(node->minimum&&node->maximum&&*node->minimum>*node->maximum)throw std::invalid_argument("unsatisfiable numeric schema bounds");
  if(node->types==NativeToolSchema::Integer&&node->minimum&&node->maximum&&std::ceil(*node->minimum)>std::floor(*node->maximum))
    throw std::invalid_argument("integer schema has no integral value within bounds");
  auto size=[&](const char* key,std::size_t& target){if(fields.count(key)){
    try{const auto n=unsigned_integer(fields.at(key),key);if(n>SIZE_MAX)throw std::invalid_argument("schema size bound overflow");target=std::size_t(n);return;}
    catch(const std::exception&){const auto n=number(fields.at(key),key);
      if(n<0||std::floor(n)!=n||n>=static_cast<double>(SIZE_MAX))throw std::invalid_argument("schema size bound must be a representable nonnegative integer");
      target=std::size_t(n);}}};
  size("minLength",node->min_length);size("maxLength",node->max_length);size("minItems",node->min_items);size("maxItems",node->max_items);
  if(node->min_length>node->max_length||node->min_items>node->max_items)throw std::invalid_argument("unsatisfiable schema length bounds");
  return node;
}
inline bool native_tool_schema_value(const NativeToolSchema& schema,std::string_view raw,unsigned depth=0){
  using namespace native_json_wire;
  if(depth>=64)return false;
  while(!raw.empty()&&space(raw.front()))raw.remove_prefix(1);while(!raw.empty()&&space(raw.back()))raw.remove_suffix(1);
  if(raw.empty())return false;
  if(raw.front()=='{'){
    if(!(schema.types&NativeToolSchema::Object))return false;const auto fields=object(raw);
    for(const auto& key:schema.required)if(!fields.count(key))return false;
    for(const auto& [key,value]:fields){const auto found=schema.properties.find(key);
      if(found==schema.properties.end()&&!schema.additional)return false;
      const auto child=found!=schema.properties.end()?found->second:schema.additional_schema?schema.additional_schema:native_any_tool_schema();
      if(!native_tool_schema_value(*child,value,depth+1))return false;
    }return true;
  }
  if(raw.front()=='['){
    if(!(schema.types&NativeToolSchema::Array))return false;const auto values=array(raw);
    if(values.size()<schema.min_items||values.size()>schema.max_items)return false;
    const auto child=schema.items?schema.items:native_any_tool_schema();
    for(auto value:values)if(!native_tool_schema_value(*child,value,depth+1))return false;return true;
  }
  if(raw.front()=='"'){
    if(!(schema.types&NativeToolSchema::String))return false;const auto text=string(raw);
    const auto count=std::count_if(text.begin(),text.end(),[](unsigned char c){return (c&0xc0)!=0x80;});
    return std::size_t(count)>=schema.min_length&&std::size_t(count)<=schema.max_length;
  }
  if(raw=="true"||raw=="false")return bool(schema.types&NativeToolSchema::Boolean);
  if(raw=="null")return bool(schema.types&NativeToolSchema::Null);
  const auto value=number(raw,"tool numeric value");
  if(!(schema.types&NativeToolSchema::Number)&&(!(schema.types&NativeToolSchema::Integer)||std::floor(value)!=value))return false;
  return (!schema.minimum||value>=*schema.minimum)&&(!schema.maximum||value<=*schema.maximum);
}
inline bool native_tool_schema_accepts(const NativeToolSchema& schema,const std::string& text){
  NativeJsonObjectState syntax;if(!syntax.advance(text)||!syntax.accepting())return false;
  try{return native_tool_schema_value(schema,text);}catch(const std::exception&){return false;}
}
} // namespace kps::keel
