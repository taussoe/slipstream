// q35run: run token ids through the Qwen3.5-family dense model (models/qwen35.*), and the tensor-parallel follower.
//   q35run <weights_dir> <ids_file> [--gen N] [--no-draft] [--check] [--ppl out.json] [--no-graph] [--top K]
// ids_file: whitespace-separated prompt token ids.
//   default   generate N tokens greedily through the Generator (MTP drafts when the model has them); prints the ids,
//             prefill / decode speed and the draft acceptance
//   --check   also generate serially (no drafts) and compare: speculative greedy output must equal serial
//   --top K   after the prompt: the last row's K best tokens (id, logit) via serial step + logprobs
//   --ppl     teacher-forced perplexity over the ids (tp = 1)
//   --temp T  sample at temperature T (seed 1234, --seed S; --reps N: also seeds S+1 .. S+N-1) instead of greedy
// Weights whose index.json says "qwen4_exp" (Qwen3.8-Flash-Next) open as Qwen4Exp for generate / --check.
// Follower: VE_TP_RANK=1 VE_TP_PEER=<leader ip> q35run <weights_r1> /dev/null
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "comm/comm.h"
#include "core/check.h"
#include "models/qwen35.h"
#include "models/qwen4exp.h"
#include "runtime/generator.h"

using namespace ve;

// generate through the Generator (drafts when the model has them); --check: also serially, output must be equal
template <class M>
static int generate(M& m, const std::vector<int>& ids, int gen, float temp, bool draft, bool check, unsigned long long seed,
                    int reps) {
  Generator g(m);
  g.calibrate();
  auto run = [&](bool d, std::vector<int>& out, unsigned long long sd) {
    GenParams p;
    p.max_new = gen;
    p.draft = d;
    p.ignore_eos = true;
    p.temperature = temp;   // > 0: seeded sampling (coupled MTP drafts keep drafted == serial)
    p.seed = sd;
    out.clear();
    const GenStats st = g.generate(ids, p, [&](const std::vector<int>& t) { out.insert(out.end(), t.begin(), t.end()); return true; });
    std::printf("%s: prompt %d tok in %.3f s (%.0f tok/s), %d new in %.3f s = %.2f tok/s, %d steps, drafted %d accepted %d\n",
                d ? "draft" : "serial", st.prompt_tokens, st.prefill_s, st.prompt_tokens / std::max(st.prefill_s, 1e-9), st.new_tokens,
                st.decode_s, st.new_tokens / std::max(st.decode_s, 1e-9), st.steps, st.drafted, st.accepted);
    std::printf("ids:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
  };
  std::vector<int> a, b;
  for (int r = 1; r < reps; r++) run(draft, a, seed + r);   // --reps: more seeds (temperature > 0), same prompt
  run(draft, a, seed);
  if (check) {
    run(!draft, b, seed);
    const bool same = a == b;
    std::printf("check: draft %s serial%s\n", same ? "==" : "!=", same ? "" : " (MISMATCH)");
    m.stop_follower();
    return same ? 0 : 2;
  }
  m.stop_follower();
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s weights_dir ids_file [--gen N] [--no-draft] [--check] [--ppl out] [--no-graph] [--top K]\n", argv[0]);
    return 1;
  }
  int gen = 32, top = 0;
  float temp = 0.f;
  unsigned long long seed = 1234;
  int reps = 1;
  bool graphs = true, draft = true, check = false;
  const char* ppl_out = nullptr;
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) gen = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-graph")) graphs = false;
    else if (!std::strcmp(argv[i], "--no-draft")) draft = false;
    else if (!std::strcmp(argv[i], "--check")) check = true;
    else if (!std::strcmp(argv[i], "--ppl")) ppl_out = argv[++i];
    else if (!std::strcmp(argv[i], "--top")) top = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--temp")) temp = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
  }
  std::vector<int> ids;
  { std::ifstream f(argv[2]); int t; while (f >> t) ids.push_back(t); }
  std::unique_ptr<Comm> comm;
  if (const char* r = std::getenv("VE_TP_RANK")) {
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    comm = std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555,
                                  Comm::slot_size((size_t)8192 * 2560 * 4));   // as the server (api/capi.cpp)
  }
  const char* ag = std::getenv("VE_ARENA_GB");
  {
    std::ifstream f(std::string(argv[1]) + "/index.json");
    char head[4096] = {};
    f.read(head, sizeof head - 1);
    if (std::string(head).find("\"qwen4_exp\"") != std::string::npos) {
      Qwen4Exp m(argv[1], ag ? std::atof(ag) : 110.0, comm.get());
      m.set_graphs(graphs);
      if (comm && comm->rank() == 1) {
        m.serve_follower();
        std::printf("follower done\n");
        return 0;
      }
      return generate(m, ids, gen, temp, draft, check, seed, reps);
    }
  }
  Qwen35 m(argv[1], ag ? std::atof(ag) : 60.0, comm.get());
  m.set_graphs(graphs);
  if (comm && comm->rank() == 1) {
    m.serve_follower();
    std::printf("follower done\n");
    return 0;
  }
  if (ppl_out) {
    m.set_all_logits(true);
    std::vector<float> nll(ids.size() - 1);
    std::vector<int> top1(ids.size() - 1);
    for (size_t i = 0; i + 1 < ids.size();) {
      const size_t n = ve::prefill_chunk(std::min(ids.size() - 1 - i, (size_t)Qwen35::ALL_LOGITS_ROWS), m.max_rows());
      m.step(std::vector<int>(ids.begin() + i, ids.begin() + i + n), (int)i);
      m.rows_nll(ids.data() + i + 1, nll.data() + i, top1.data() + i);
      i += n;
    }
    double s = 0;
    int hit = 0;
    for (size_t i = 0; i < nll.size(); i++) { s += nll[i]; hit += top1[i] == ids[i + 1]; }
    std::printf("PPL %.4f (mean NLL %.4f), top-1 %.1f %% over %zu predicted tokens\n", std::exp(s / nll.size()), s / nll.size(),
                100.0 * hit / nll.size(), nll.size());
    std::ofstream f(ppl_out);
    f << "{\"nll\": [";
    for (size_t i = 0; i < nll.size(); i++) f << (i ? "," : "") << nll[i];
    f << "], \"top1\": [";
    for (size_t i = 0; i < top1.size(); i++) f << (i ? "," : "") << top1[i];
    f << "]}\n";
    return 0;
  }
  if (top > 0) {   // the last prompt row's best tokens
    for (size_t p = 0; p < ids.size();) {
      const size_t n = ve::prefill_chunk(ids.size() - p, m.max_rows());
      m.step(std::vector<int>(ids.begin() + p, ids.begin() + p + n), (int)p);
      p += n;
    }
    const int R = m.logits_rows();   // the last prompt row is the last logits row
    std::vector<int> pick(R);
    m.argmax_all(R, pick.data());
    std::vector<float> lp(R), tlp((size_t)R * top);
    std::vector<int> tid((size_t)R * top);
    m.row_logprobs(R, pick.data(), top, lp.data(), tid.data(), tlp.data());
    std::printf("top (log-probabilities):");
    for (int k = 0; k < top; k++) std::printf(" %d:%.3f", tid[(size_t)(R - 1) * top + k], tlp[(size_t)(R - 1) * top + k]);
    std::printf("\n");
    m.reset();
  }
  return generate(m, ids, gen, temp, draft, check, seed, reps);
}
