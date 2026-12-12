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
  // Canonical JSON literals permitted by "enum" or "const" (empty => unconstrained).
  std::vector<std::string> enum_literals;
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
inline std::string native_canonical_scalar_literal(std::string_view raw,unsigned* out_type=nullptr){
  using namespace native_json_wire;
  while(!raw.empty()&&space(raw.front()))raw.remove_prefix(1);
  while(!raw.empty()&&space(raw.back()))raw.remove_suffix(1);
  if(raw.empty())return {};
  if(raw.front()=='"'){
    if(out_type)*out_type=NativeToolSchema::String;
    return native_schema_quote(string(raw));
  }
  if(raw=="true"||raw=="false"){
    if(out_type)*out_type=NativeToolSchema::Boolean;
    return std::string(raw);
  }
  if(raw=="null"){
    if(out_type)*out_type=NativeToolSchema::Null;
    return "null";
  }
  if(raw.front()=='-'||(raw.front()>='0'&&raw.front()<='9')){
    const double v=number(raw,"schema enum number");
    if(out_type)*out_type=(std::floor(v)==v)?(NativeToolSchema::Integer|NativeToolSchema::Number):NativeToolSchema::Number;
    return std::string(raw);
  }
  return {};
}
// Compile JSON Schema into a NativeToolSchema tree ("less is more").
// Enforces what matters for structural tool safety:
//   type, properties, required, additionalProperties, items, enum, const,
//   nullable, simple anyOf/oneOf unions, and numeric minimum/maximum (including
//   integer minimum: 1 for 1-based ask indices).
// Complex or brittle keywords (pattern, format, minLength, maxLength, minItems,
// maxItems, $defs, $ref, unsatisfiable sub-branches) relax cleanly to permissive
// at that node so grammar never dead-ends a real tool call.
inline std::shared_ptr<const NativeToolSchema> native_compile_tool_schema(std::string_view raw,unsigned depth=0,unsigned* budget=nullptr){
  using namespace native_json_wire;
  unsigned local=0;if(!budget)budget=&local;
  while(!raw.empty()&&space(raw.front()))raw.remove_prefix(1);
  while(!raw.empty()&&space(raw.back()))raw.remove_suffix(1);
  if(depth==0){NativeJsonObjectState syntax;const auto document="{\"schema\":"+std::string(raw)+"}";
    if(!syntax.advance(document)||!syntax.accepting())throw std::invalid_argument("invalid schema JSON");}
  if(depth>=64||++*budget>4096)return native_any_tool_schema();
  if(raw=="true"||raw=="false")return native_any_tool_schema();
  const auto fields=object(raw);auto node=std::make_shared<NativeToolSchema>();
  if(fields.count("type")){
    auto type=[](const std::string& name)->unsigned{
      if(name=="object")return NativeToolSchema::Object;if(name=="array")return NativeToolSchema::Array;
      if(name=="string")return NativeToolSchema::String;if(name=="integer")return NativeToolSchema::Integer;
      if(name=="number")return NativeToolSchema::Number;if(name=="boolean")return NativeToolSchema::Boolean;
      if(name=="null")return NativeToolSchema::Null;return NativeToolSchema::Any;
    };
    const auto value=fields.at("type");node->types=0;
    if(!value.empty()&&value.front()=='['){for(auto item:array(value)){node->types|=type(string(item));}}
    else node->types=type(string(value));
    if(!node->types)node->types=NativeToolSchema::Any;
  }
  if(fields.count("nullable")&&fields.at("nullable")=="true"){
    node->types|=NativeToolSchema::Null;
  }
  for(const char* comb:{"anyOf","oneOf"}){
    if(!fields.count(comb))continue;
    try{
      const auto branches=array(fields.at(comb));
      if(branches.empty())continue;
      unsigned merged_types=0;
      bool all_have_enum=true;
      std::vector<std::string> merged_enums;
      for(auto br:branches){
        std::shared_ptr<const NativeToolSchema> sub;
        try{sub=native_compile_tool_schema(br,depth+1,budget);}
        catch(const std::exception&){sub=native_any_tool_schema();}
        merged_types|=sub->types;
        if(sub->enum_literals.empty())all_have_enum=false;
        else for(const auto& lit:sub->enum_literals)merged_enums.push_back(lit);
        if(sub->types&NativeToolSchema::Object){
          for(const auto& [k,v]:sub->properties)node->properties.emplace(k,v);
        }
        if((sub->types&NativeToolSchema::Array)&&sub->items&&!node->items)node->items=sub->items;
      }
      if(merged_types)node->types=merged_types;
      if(all_have_enum&&!merged_enums.empty())node->enum_literals=std::move(merged_enums);
    }catch(const std::exception&){
      node->types=NativeToolSchema::Any;
    }
  }
  if(fields.count("enum")){
    try{
      const auto items=array(fields.at("enum"));
      unsigned enum_types=0;
      bool all_scalar=true;
      std::vector<std::string> lits;
      for(auto it:items){
        unsigned t=0;
        const auto lit=native_canonical_scalar_literal(it,&t);
        if(lit.empty()){all_scalar=false;break;}
        enum_types|=t;
        if(std::find(lits.begin(),lits.end(),lit)==lits.end())lits.push_back(lit);
      }
      if(all_scalar&&!lits.empty()){
        node->enum_literals=std::move(lits);
        if(!fields.count("type"))node->types=enum_types;
        else node->types&=enum_types;
        if(!node->types)node->types=enum_types;
      }
    }catch(const std::exception&){}
  }
  if(fields.count("const")){
    try{
      unsigned t=0;
      const auto lit=native_canonical_scalar_literal(fields.at("const"),&t);
      if(!lit.empty()){
        node->enum_literals={lit};
        if(!fields.count("type"))node->types=t;
      }
    }catch(const std::exception&){}
  }
  if(fields.count("properties")){
    for(const auto& [key,value]:object(fields.at("properties"))){
      try{node->properties.emplace(key,native_compile_tool_schema(value,depth+1,budget));}
      catch(const std::exception&){node->properties.emplace(key,native_any_tool_schema());}
    }
  }
  if(fields.count("required"))for(auto value:array(fields.at("required")))
    node->required.insert(string(value));
  if(fields.count("additionalProperties")){
    const auto value=fields.at("additionalProperties");node->additional=value!="false";
    if(value!="true"&&value!="false"){
      try{node->additional_schema=native_compile_tool_schema(value,depth+1,budget);}
      catch(const std::exception&){node->additional_schema=native_any_tool_schema();}
    }
  } else if(!node->properties.empty()){
    // Close tool-call objects that declare explicit properties when additionalProperties
    // is omitted: prevents models from skipping wrapper keys (e.g. emitting flat item keys
    // instead of {"asks":[...]}) and stalling at '}' because a required key is still missing.
    // Open schemas with empty properties ({}) or explicit additionalProperties:true stay open.
    node->additional=false;
  }
  if(fields.count("items")){
    try{node->items=native_compile_tool_schema(fields.at("items"),depth+1,budget);}
    catch(const std::exception&){node->items=native_any_tool_schema();}
  }
  if(fields.count("minimum")){try{node->minimum=number(fields.at("minimum"),"schema minimum");}catch(const std::exception&){}}
  if(fields.count("maximum")){try{node->maximum=number(fields.at("maximum"),"schema maximum");}catch(const std::exception&){}}
  if(node->minimum&&node->maximum&&*node->minimum>*node->maximum){
    node->minimum.reset();node->maximum.reset();
  }
  if(node->types==NativeToolSchema::Integer&&node->minimum&&node->maximum&&std::ceil(*node->minimum)>std::floor(*node->maximum)){
    node->minimum.reset();node->maximum.reset();
  }
  // minLength/maxLength/minItems/maxItems intentionally relaxed to permissive
  // defaults (0..SIZE_MAX) so length/item counts never dead-end or thrash masks.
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
  if(!schema.enum_literals.empty()){
    const auto lit=native_canonical_scalar_literal(raw);
    if(lit.empty()||std::find(schema.enum_literals.begin(),schema.enum_literals.end(),lit)==schema.enum_literals.end())return false;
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
