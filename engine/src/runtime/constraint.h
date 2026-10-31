#pragma once
// Grammar-constrained decoding (response_format json_schema / json_object) on top of xgrammar (Apache-2.0,
// engine/third_party/xgrammar, tools/fetch_deps.sh). xgrammar stays behind this header.
//
// One Constraint per request. Phases: WAIT (free text until after_token, e.g. </think>, is generated) -> FIRST (the
// first answer token: the grammar's first tokens or escape_token, e.g. <tool_call>, which turns the constraint off for
// the rest of the request) -> ON (every token follows the grammar; once complete only stop tokens) -> OFF.
// Masks are bitsets over the model vocabulary, bit (t & 31) of word t >> 5 set = token t allowed.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ve {

class Constraint {
 public:
  ~Constraint();
  int words() const;   // 32-bit words per mask row
  bool masking() const;   // the next token is constrained
  // a token the request committed to (picked or accepted): advances the phase and the grammar; false: the grammar
  // rejected it (must not happen for picked tokens, whose logits were masked)
  bool observe(int token);
  // mask of the next token (current state) into bits[0, words()); false: no constraint
  bool fill_next(uint32_t* bits);
  // verify window: rows[0] is already observed, rows[1..] are drafts; row i's mask is the state after rows[1..i].
  // Fills bits [rows][words()] and on[rows] (0: row unconstrained); returns how many rows to keep: a draft the
  // grammar rejects can never be accepted, so the window ends before it. The state is left unchanged.
  int fill_rows(const std::vector<int>& rows, std::vector<uint32_t>& bits, std::vector<char>& on);

 private:
  friend class Grammars;
  struct Impl;
  explicit Constraint(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Per tokenizer: vocabulary for the grammar compiler (from tokenizer.json) and a cache of compiled grammars.
class Grammars {
 public:
  Grammars(const std::string& tokenizer_json_path, int model_vocab);
  ~Grammars();
  // schema empty: any JSON object (json_object); after_token < 0: constrained from the first token; escape_token < 0:
  // no escape. stop_ids end the request once the grammar is complete.
  std::unique_ptr<Constraint> json(const std::string& schema, int after_token, int escape_token,
                                   const std::vector<int>& stop_ids);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ve
