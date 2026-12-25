// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A tokenizer for the Muse serve's own tests, needing no model's files.
#pragma once

#include "kps/keel/tokenizer.hpp"

#include <cassert>
#include <cstdint>
#include <string>

namespace {

// One token a byte, and Muse's control tokens.
kps::keel::TokenizerTable byte_tokenizer() {
  kps::keel::TokenizerTable t;
  t.model = "gpt2";
  t.pre = "gpt-4o";
  const auto add = [&](std::string piece, kps::keel::TokenType type) {
    t.tokens.push_back(std::move(piece));
    t.token_types.push_back(static_cast<uint8_t>(type));
  };
  uint32_t extra = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    const uint32_t cp = direct ? b : extra++;
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    add(std::move(s), kps::keel::TokenType::Normal);
  }
  add("th", kps::keel::TokenType::Normal);
  add("\">", kps::keel::TokenType::Normal);  // as her own tokenizer has it: one token closes a name and its tag
  t.bpe_ranks.emplace("t h", 0);
  t.bpe_ranks.emplace("\" >", 1);
  for (const char* c : {"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>",
                        "<|image_start|>", "<|image_end|>", "<|patch|>"}) {
    add(c, kps::keel::TokenType::Control);
  }
  finalize_tokenizer_table(&t);
  assert(t.loaded && t.encode_ready);
  return t;
}

const kps::keel::TokenizerTable& tokenizer() {
  static const auto tok = byte_tokenizer();
  return tok;
}

}  // namespace
