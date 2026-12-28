// ncrun: run token ids through Mistral Large 5 / NemoChonk (models/nemochonk.*), and TP2 follower.
//   ncrun <weights_dir> <ids_file> [--gen N] [--no-draft] [--check] [--top K] [--temp T] [--seed S] [--trace]
#include <algorithm>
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
#include "models/nemochonk.h"
#include "runtime/generator.h"

using namespace ve;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s weights_dir ids_file [--gen N] [--no-draft] [--check] [--top K] [--temp T] [--trace]\n",
                 argv[0]);
    return 1;
  }
  int gen = 32, top = 0;
  float temp = 0.f;
  unsigned long long seed = 1234;
  bool draft = true, check = false, trace = false;
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) gen = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-draft")) draft = false;
    else if (!std::strcmp(argv[i], "--check")) check = true;
    else if (!std::strcmp(argv[i], "--top")) top = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--temp")) temp = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--trace")) trace = true;
  }
  std::vector<int> ids;
  { std::ifstream f(argv[2]); int t; while (f >> t) ids.push_back(t); }

  std::unique_ptr<Comm> comm;
  if (const char* r = std::getenv("VE_TP_RANK")) {
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    comm = std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555,
                                  Comm::slot_size((size_t)8192 * 2560 * 4));
  }
  const char* ag = std::getenv("VE_ARENA_GB");
  const char* mp = std::getenv("VE_MAX_POS");
  NemoChonk m(argv[1], ag ? std::atof(ag) : 80.0, comm.get(), mp ? std::atoi(mp) : 16384);
  m.set_trace(trace);
  if (comm && comm->rank() == 1) {
    m.serve_follower();
    std::printf("follower done\n");
    return 0;
  }
  if (top > 0) {
    for (size_t p = 0; p < ids.size();) {
      const size_t n = std::min<size_t>(ids.size() - p, m.max_rows());
      m.step(std::vector<int>(ids.begin() + p, ids.begin() + p + n), (int)p);
      p += n;
    }
    const int R = m.logits_rows();
    std::vector<int> pick(R);
    m.argmax_all(R, pick.data());
    std::vector<float> lp(R), tlp((size_t)R * top);
    std::vector<int> tid((size_t)R * top);
    m.row_logprobs(R, pick.data(), top, lp.data(), tid.data(), tlp.data());
    std::printf("top (log-probabilities):");
    for (int k = 0; k < top; k++) std::printf(" %d:%.4f", tid[(size_t)(R - 1) * top + k], tlp[(size_t)(R - 1) * top + k]);
    std::printf("\n");
    m.reset();
    if (gen <= 0) { m.stop_follower(); return 0; }
  }
  Generator g(m);
  g.calibrate();
  auto run = [&](bool d, std::vector<int>& out) {
    GenParams p;
    p.max_new = gen;
    p.draft = d;
    p.ignore_eos = true;
    p.temperature = temp;
    p.seed = seed;
    out.clear();
    const GenStats st = g.generate(ids, p, [&](const std::vector<int>& t) {
      out.insert(out.end(), t.begin(), t.end());
      return true;
    });
    std::printf("%s: prompt %d tok in %.3f s (%.0f tok/s), %d new in %.3f s = %.2f tok/s, %d steps, drafted %d accepted %d (%.2f tok/step)\n",
                d ? "draft" : "serial", st.prompt_tokens, st.prefill_s, st.prompt_tokens / std::max(st.prefill_s, 1e-9),
                st.new_tokens, st.decode_s, st.new_tokens / std::max(st.decode_s, 1e-9),
                st.steps, st.drafted, st.accepted, st.steps ? (double)st.new_tokens / st.steps : 0.0);
    std::printf("ids:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
  };
  std::vector<int> a, b;
  run(draft, a);
  if (check) {
    run(!draft, b);
    const bool same = a == b;
    std::printf("check: draft %s serial%s\n", same ? "==" : "!=", same ? "" : " (MISMATCH)");
    m.stop_follower();
    return same ? 0 : 2;
  }
  m.stop_follower();
  return 0;
}
