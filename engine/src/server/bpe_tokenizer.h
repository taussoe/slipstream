#pragma once
// Pure C++17 Hugging Face `tokenizer.json` Byte-Level BPE Tokenizer (zero external dependencies).
// Enables `slipstream-server` to run 100% standalone (< 5 MB RAM overhead, 0 Python) on 1x DGX Spark
// with full support for Qwen / Llama / DeepSeek / GLM / Mistral / Gemma BPE tokenizers.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ve::server {

class BpeTokenizer {
 public:
  bool load(const std::string& tokenizer_json_path);
  bool load_from_json_string(const std::string& json_text);

  bool loaded() const { return !id_to_tok_.empty(); }
  int vocab_size() const { return (int)id_to_tok_.size(); }
  int eos_id() const { return eos_id_; }
  int bos_id() const { return bos_id_; }

  // Encode UTF-8 text (respecting special/added tokens) into token IDs.
  std::vector<int> encode(const std::string& text) const;
  // Decode token IDs back to UTF-8 text.
  std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

  // Format a simple ChatML / Llama3 conversation prompt when serving /v1/chat/completions natively.
  std::string format_chat(const std::vector<std::pair<std::string, std::string>>& messages) const;

 private:
  void init_byte_tables();
  void encode_bpe_piece(const std::string& byte_piece, std::vector<int>& out) const;

  std::unordered_map<std::string, int> tok_to_id_;
  std::vector<std::string> id_to_tok_;
  std::unordered_map<std::string, int> merge_rank_;   // "left\x1fright" -> priority rank
  std::vector<std::pair<std::string, int>> specials_; // sorted longest-first for greedy matching
  std::unordered_map<int, bool> is_special_;
  std::string byte_to_utf8_[256];
  std::unordered_map<std::string, uint8_t> utf8_to_byte_;
  bool use_byte_level_ = true;
  int eos_id_ = -1;
  int bos_id_ = -1;
};

}  // namespace ve::server
