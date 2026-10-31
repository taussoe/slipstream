// Grammar-constrained decoding with xgrammar (see constraint.h).
#include "runtime/constraint.h"

#include <dlpack/dlpack.h>
#include <picojson.h>
#include <xgrammar/xgrammar.h>

#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace ve {

namespace {
enum Phase { WAIT, FIRST, ON, OFF };

DLTensor bitmask_tensor(uint32_t* p, int64_t* shape) {
  DLTensor t{};
  t.data = p;
  t.device = DLDevice{kDLCPU, 0};
  t.ndim = 1;
  t.dtype = DLDataType{kDLInt, 32, 1};
  t.shape = shape;
  t.strides = nullptr;
  t.byte_offset = 0;
  return t;
}
}  // namespace

struct Constraint::Impl {
  xgrammar::GrammarMatcher m;
  int words, vocab, after, escape;
  Phase phase;
  Impl(const xgrammar::CompiledGrammar& g, int vocab, int after, int escape, const std::vector<int>& stops)
      : m(g, stops.empty() ? std::nullopt : std::optional<std::vector<int>>(stops)), words(xgrammar::GetBitmaskSize(vocab)), vocab(vocab), after(after), escape(escape),
        phase(after >= 0 ? WAIT : FIRST) {}

  bool fill(uint32_t* bits) {
    // a terminated matcher (stop token accepted) ends the request: rows after it are never kept
    if (phase == WAIT || phase == OFF || m.IsTerminated()) return false;
    int64_t shape[1] = {words};
    DLTensor t = bitmask_tensor(bits, shape);
    m.FillNextTokenBitmask(&t);
    if (phase == FIRST && escape >= 0 && escape < vocab) bits[escape >> 5] |= 1u << (escape & 31);
    return true;
  }
  // returns false when the grammar rejects the token; *accepted: the matcher took a step (for rollback)
  bool step(int token, bool* accepted) {
    *accepted = false;
    switch (phase) {
      case WAIT:
        if (token == after) phase = FIRST;
        return true;
      case FIRST:
        if (token == escape) { phase = OFF; return true; }
        if (!m.AcceptToken(token)) return false;
        *accepted = true;
        phase = ON;
        return true;
      case ON:
        if (m.IsTerminated()) return true;
        if (!m.AcceptToken(token)) return false;
        *accepted = true;
        return true;
      case OFF:
        return true;
    }
    return true;
  }
};

Constraint::Constraint(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Constraint::~Constraint() = default;
int Constraint::words() const { return impl_->words; }
bool Constraint::masking() const { return impl_->phase == FIRST || impl_->phase == ON; }

bool Constraint::observe(int token) {
  bool acc;
  return impl_->step(token, &acc);
}

bool Constraint::fill_next(uint32_t* bits) { return impl_->fill(bits); }

int Constraint::fill_rows(const std::vector<int>& rows, std::vector<uint32_t>& bits, std::vector<char>& on) {
  Impl& s = *impl_;
  const int R = (int)rows.size();
  bits.assign((size_t)R * s.words, ~0u);
  on.assign(R, 0);
  const Phase saved = s.phase;
  int steps = 0, keep = R;
  for (int i = 0; i < R; i++) {
    if (i > 0) {   // the state after draft rows[i]
      bool acc;
      if (!s.step(rows[i], &acc)) { keep = i; break; }
      steps += acc;
    }
    on[i] = s.fill(bits.data() + (size_t)i * s.words) ? 1 : 0;
  }
  if (steps) s.m.Rollback(steps);
  s.phase = saved;
  bits.resize((size_t)keep * s.words);
  on.resize(keep);
  return keep;
}

struct Grammars::Impl {
  xgrammar::TokenizerInfo info;
  xgrammar::GrammarCompiler compiler;
  int vocab;
  std::mutex mu;   // the compiler cache is shared by concurrent requests
  Impl(xgrammar::TokenizerInfo i, int vocab) : info(std::move(i)), compiler(info, 8, true), vocab(vocab) {}
};

namespace {
// tokenizer.json -> the encoded vocabulary by id (model vocab size; unused ids empty) and xgrammar's metadata
xgrammar::TokenizerInfo tokenizer_info(const std::string& path, int model_vocab) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("constraint: cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  picojson::value root;
  const std::string err = picojson::parse(root, text);
  if (!err.empty()) throw std::runtime_error("constraint: " + path + ": " + err);
  std::vector<std::string> vocab(model_vocab);
  const auto& model = root.get("model");
  if (model.contains("vocab") && model.get("vocab").is<picojson::object>())
    for (const auto& [tok, id] : model.get("vocab").get<picojson::object>()) {
      const int64_t i = id.get<int64_t>();
      if (i >= 0 && i < model_vocab) vocab[i] = tok;
    }
  if (root.contains("added_tokens"))
    for (const auto& t : root.get("added_tokens").get<picojson::array>()) {
      const int64_t i = t.get("id").get<int64_t>();
      if (i >= 0 && i < model_vocab) vocab[i] = t.get("content").get<std::string>();
    }
  picojson::value meta;
  picojson::parse(meta, xgrammar::TokenizerInfo::DetectMetadataFromHF(text));
  const auto type = static_cast<xgrammar::VocabType>(meta.get("vocab_type").get<int64_t>());
  const bool prefix_space = meta.get("add_prefix_space").get<bool>();
  return xgrammar::TokenizerInfo(vocab, type, model_vocab, std::nullopt, prefix_space);
}
}  // namespace

Grammars::Grammars(const std::string& tokenizer_json_path, int model_vocab)
    : impl_(std::make_unique<Impl>(tokenizer_info(tokenizer_json_path, model_vocab), model_vocab)) {}
Grammars::~Grammars() = default;

std::unique_ptr<Constraint> Grammars::json(const std::string& schema, int after_token, int escape_token,
                                           const std::vector<int>& stop_ids) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  // json_object (no schema): a JSON object, as OpenAI's JSON mode
  xgrammar::CompiledGrammar g = impl_->compiler.CompileJSONSchema(schema.empty() ? "{\"type\": \"object\"}" : schema, true);
  return std::unique_ptr<Constraint>(
      new Constraint(std::make_unique<Constraint::Impl>(g, impl_->vocab, after_token, escape_token, stop_ids)));
}

}  // namespace ve
