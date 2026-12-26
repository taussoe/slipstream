#include "server/bpe_tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>

#include "core/json.h"

namespace ve::server {

static std::string cp_to_utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back((char)cp);
  } else if (cp < 0x800) {
    s.push_back((char)(0xC0 | (cp >> 6)));
    s.push_back((char)(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back((char)(0xE0 | (cp >> 12)));
    s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back((char)(0x80 | (cp & 0x3F)));
  } else {
    s.push_back((char)(0xF0 | (cp >> 18)));
    s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back((char)(0x80 | (cp & 0x3F)));
  }
  return s;
}

// GPT-2 / Qwen / Llama3 byte-level BPE reversible unicode alphabet (maps all 256 raw bytes to printable UTF-8).
void BpeTokenizer::init_byte_tables() {
  utf8_to_byte_.clear();
  bool direct[256] = {};
  for (int b = 33; b <= 126; b++) direct[b] = true;
  for (int b = 161; b <= 172; b++) direct[b] = true;
  for (int b = 174; b <= 255; b++) direct[b] = true;
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    const uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
    byte_to_utf8_[b] = cp_to_utf8(cp);
    utf8_to_byte_[byte_to_utf8_[b]] = (uint8_t)b;
  }
}

bool BpeTokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  return load_from_json_string(ss.str());
}

bool BpeTokenizer::load_from_json_string(const std::string& json_text) {
  init_byte_tables();
  tok_to_id_.clear();
  id_to_tok_.clear();
  merge_rank_.clear();
  specials_.clear();
  is_special_.clear();
  eos_id_ = -1;
  bos_id_ = -1;

  Json root;
  try {
    root = Json::parse(json_text);
  } catch (...) {
    return false;
  }
  if (root.type != Json::Object || !root.has("model") || root["model"].type != Json::Object) return false;
  const Json& model = root["model"];
  if (!model.has("vocab") || model["vocab"].type != Json::Object) return false;

  int max_id = -1;
  for (const auto& kv : model["vocab"].obj) {
    if (kv.second.type != Json::Number) continue;
    const int id = (int)kv.second.num;
    if (id > max_id) max_id = id;
  }
  if (root.has("added_tokens") && root["added_tokens"].type == Json::Array) {
    for (const auto& at : root["added_tokens"].arr) {
      if (at.type == Json::Object && at.has("id") && at["id"].type == Json::Number)
        max_id = std::max(max_id, (int)at["id"].num);
    }
  }
  if (max_id < 0) return false;
  id_to_tok_.assign((size_t)max_id + 1, "");

  for (const auto& kv : model["vocab"].obj) {
    if (kv.second.type != Json::Number) continue;
    const int id = (int)kv.second.num;
    if (id >= 0 && id <= max_id) {
      id_to_tok_[id] = kv.first;
      tok_to_id_[kv.first] = id;
    }
  }

  // Detect byte-level BPE (presence of GPT-2 'Ġ' = U+0120 in vocab)
  use_byte_level_ = tok_to_id_.count(cp_to_utf8(0x0120)) > 0 ||
                    std::any_of(id_to_tok_.begin(), id_to_tok_.end(),
                                [](const std::string& t) { return t.find("\xC4\xA0") != std::string::npos; });

  if (model.has("merges") && model["merges"].type == Json::Array) {
    int rank = 0;
    for (const auto& m : model["merges"].arr) {
      std::string a, b;
      if (m.type == Json::String) {
        const size_t sp = m.str.find(' ');
        if (sp == std::string::npos) continue;
        a = m.str.substr(0, sp);
        b = m.str.substr(sp + 1);
      } else if (m.type == Json::Array && m.arr.size() >= 2 && m.arr[0].type == Json::String &&
                 m.arr[1].type == Json::String) {
        a = m.arr[0].str;
        b = m.arr[1].str;
      } else {
        continue;
      }
      merge_rank_[a + "\x1f" + b] = rank++;
    }
  }

  if (root.has("added_tokens") && root["added_tokens"].type == Json::Array) {
    for (const auto& at : root["added_tokens"].arr) {
      if (at.type != Json::Object || !at.has("content") || !at.has("id")) continue;
      const std::string& content = at["content"].str;
      const int id = (int)at["id"].num;
      if (id >= 0 && id <= max_id) {
        id_to_tok_[id] = content;
        tok_to_id_[content] = id;
      }
      const bool sp = at.has("special") && at["special"].b;
      if (sp || (!content.empty() && content.front() == '<' && content.back() == '>')) {
        specials_.push_back({content, id});
        is_special_[id] = true;
      }
      if (content == "<|im_end|>" || content == "<|eot_id|>" || content == "</s>" || content == "<|endoftext|>") {
        if (eos_id_ < 0) eos_id_ = id;
      }
      if (content == "<|begin_of_text|>" || content == "<s>") {
        if (bos_id_ < 0) bos_id_ = id;
      }
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }
  return !id_to_tok_.empty();
}

void BpeTokenizer::encode_bpe_piece(const std::string& piece, std::vector<int>& out) const {
  if (piece.empty()) return;
  // Convert bytes to initial symbol sequence
  std::vector<std::string> syms;
  syms.reserve(piece.size());
  if (use_byte_level_) {
    for (unsigned char c : piece) syms.push_back(byte_to_utf8_[c]);
  } else {
    for (size_t i = 0; i < piece.size();) {
      const unsigned char c = (unsigned char)piece[i];
      size_t len = 1;
      if ((c & 0xE0) == 0xC0) len = 2;
      else if ((c & 0xF0) == 0xE0) len = 3;
      else if ((c & 0xF8) == 0xF0) len = 4;
      len = std::min(len, piece.size() - i);
      syms.push_back(piece.substr(i, len));
      i += len;
    }
  }

  // Standard greedy lowest-rank BPE merge loop
  while (syms.size() >= 2) {
    int best_rank = INT_MAX;
    size_t best_idx = 0;
    for (size_t i = 0; i + 1 < syms.size(); i++) {
      auto it = merge_rank_.find(syms[i] + "\x1f" + syms[i + 1]);
      if (it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_rank == INT_MAX) break;
    syms[best_idx] += syms[best_idx + 1];
    syms.erase(syms.begin() + (ptrdiff_t)best_idx + 1);
  }

  for (const auto& s : syms) {
    auto it = tok_to_id_.find(s);
    if (it != tok_to_id_.end()) out.push_back(it->second);
  }
}

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  if (text.empty()) return out;
  size_t pos = 0;
  std::string buf;
  auto flush_buf = [&] {
    if (buf.empty()) return;
    // Lightweight GPT-2/Qwen-style pre-tokenization split on whitespace boundaries
    size_t i = 0;
    while (i < buf.size()) {
      size_t j = i;
      if (buf[j] == '\n' || buf[j] == '\r') {
        j++;
      } else {
        if (buf[j] == ' ' || buf[j] == '\t') j++;
        while (j < buf.size() && buf[j] != ' ' && buf[j] != '\t' && buf[j] != '\n' && buf[j] != '\r') j++;
      }
      encode_bpe_piece(buf.substr(i, j - i), out);
      i = j;
    }
    buf.clear();
  };

  while (pos < text.size()) {
    bool matched_special = false;
    for (const auto& sp : specials_) {
      const size_t len = sp.first.size();
      if (len > 0 && pos + len <= text.size() && text.compare(pos, len, sp.first) == 0) {
        flush_buf();
        out.push_back(sp.second);
        pos += len;
        matched_special = true;
        break;
      }
    }
    if (!matched_special) buf.push_back(text[pos++]);
  }
  flush_buf();
  return out;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string raw;
  for (int id : ids) {
    if (id < 0 || id >= (int)id_to_tok_.size()) continue;
    if (skip_special && is_special_.count(id)) continue;
    raw += id_to_tok_[id];
  }
  if (!use_byte_level_) return raw;
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    const unsigned char c = (unsigned char)raw[i];
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0) len = 4;
    len = std::min(len, raw.size() - i);
    const std::string ch = raw.substr(i, len);
    auto it = utf8_to_byte_.find(ch);
    if (it != utf8_to_byte_.end()) out.push_back((char)it->second);
    else out += ch;
    i += len;
  }
  return out;
}

std::string BpeTokenizer::format_chat(const std::vector<std::pair<std::string, std::string>>& messages) const {
  const bool has_chatml = tok_to_id_.count("<|im_start|>") && tok_to_id_.count("<|im_end|>");
  const bool has_llama3 = tok_to_id_.count("<|start_header_id|>") && tok_to_id_.count("<|eot_id|>");
  std::string out;
  if (has_chatml) {
    for (const auto& m : messages) {
      out += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
  } else if (has_llama3) {
    if (tok_to_id_.count("<|begin_of_text|>")) out += "<|begin_of_text|>";
    for (const auto& m : messages) {
      out += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
    }
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
  } else {
    for (const auto& m : messages) out += m.first + ": " + m.second + "\n";
    out += "assistant: ";
  }
  return out;
}

}  // namespace ve::server
