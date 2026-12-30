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
#include <thread>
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
  int gen = 32, top = 0, multi = 0;
  float temp = 0.f;
  unsigned long long seed = 1234;
  bool draft = true, check = false, trace = false, ppl = false;
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) gen = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-draft")) draft = false;
    else if (!std::strcmp(argv[i], "--check")) check = true;
    else if (!std::strcmp(argv[i], "--top")) top = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--temp")) temp = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--trace")) trace = true;
    else if (!std::strcmp(argv[i], "--multi")) multi = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--ppl")) ppl = true;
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
  if (ppl) {
    VE_CHECK(ids.size() >= 2, "--ppl needs at least 2 tokens");
    double nll_sum = 0.0;
    int top1_ok = 0, total = 0;
    const size_t N = ids.size() - 1;
    for (size_t p = 0; p < N;) {
      const int R = (int)std::min<size_t>(N - p, 8);
      m.step(std::vector<int>(ids.begin() + p, ids.begin() + p + R), (int)p);
      std::vector<int> tgt(ids.begin() + p + 1, ids.begin() + p + 1 + R);
      std::vector<float> lp(R), tlp(R);
      std::vector<int> tid(R);
      m.row_logprobs(R, tgt.data(), 1, lp.data(), tid.data(), tlp.data());
      for (int r = 0; r < R; r++) {
        nll_sum -= (double)lp[r];
        if (tid[r] == tgt[r]) top1_ok++;
        total++;
      }
      p += R;
    }
    const double nll = nll_sum / std::max(1, total);
    std::printf("ppl (%d tokens): nll=%.5f ppl=%.4f top1=%.2f%%\n",
                total, nll, std::exp(nll), 100.0 * top1_ok / std::max(1, total));
    m.reset();
    m.stop_follower();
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
  if (multi > 0) {
    VE_CHECK(multi <= m.slots(), "--multi %d > VE_SLOTS %d", multi, m.slots());
    VE_CHECK((int)ids.size() >= multi * 4, "need at least %d prompt tokens for --multi %d", multi * 4, multi);
    std::vector<std::vector<int>> prompts(multi), alone(multi), batched(multi);
    for (int i = 0; i < multi; i++) {
      const size_t n = std::max<size_t>(4, ids.size() * (i + 1) / multi);
      prompts[i].assign(ids.begin(), ids.begin() + n);
      // Perturb the last token slightly per prompt so each slot diverges and tests distinct paths
      prompts[i].back() = std::max(1, (prompts[i].back() + i * 7) % m.vocab());
    }
    // 1. Serial baseline on slot 0 (no draft)
    {
      Generator g1(m);
      g1.calibrate();
      for (int i = 0; i < multi; i++) {
        GenParams p;
        p.max_new = gen; p.draft = false; p.ignore_eos = true; p.temperature = temp; p.seed = seed + i;
        g1.generate(prompts[i], p, [&](const std::vector<int>& t) { alone[i].insert(alone[i].end(), t.begin(), t.end()); return true; });
      }
    }
    m.seq_clear();
    // 2. Concurrent Scheduler run (exercises step_multi, accept_multi, mtp_run_multi, AND paged KV pool!)
    Generator g2(m);
    g2.calibrate();
    Scheduler sched(m, g2);
    std::vector<GenStats> sts(multi);
    std::vector<std::thread> ths;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < multi; i++) {
      ths.emplace_back([&, i]() {
        GenParams p;
        p.max_new = gen; p.draft = draft; p.ignore_eos = true; p.temperature = temp; p.seed = seed + i;
        sts[i] = sched.submit(prompts[i], p, [&](const std::vector<int>& t) {
          batched[i].insert(batched[i].end(), t.begin(), t.end());
          return true;
        });
      });
    }
    for (auto& t : ths) t.join();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int exact = 0;
    for (int i = 0; i < multi; i++) {
      if (alone[i] == batched[i]) exact++;
      else {
        std::printf("  MISMATCH seq %d:\n    alone  :", i);
        for (int t : alone[i]) std::printf(" %d", t);
        std::printf("\n    batched:");
        for (int t : batched[i]) std::printf(" %d", t);
        std::printf("\n");
      }
    }
    std::printf("multi (%d slots, %s): %d x %d tok in %.3f s (%.1f tok/s aggregate, %.1f/slot), bit-exact=%d/%d\n",
                multi, draft ? "draft" : "no-draft", multi, gen, dt, (multi * gen) / dt, gen / dt, exact, multi);
    // 3. Wave 2: extend every parked prompt by 1 token & verify prefix cache HIT + bit-exact!
    std::vector<std::vector<int>> wave2(multi), ref2(multi);
    std::vector<GenStats> st2(multi);
    std::vector<std::thread> th2;
    for (int i = 0; i < multi; i++) {
      std::vector<int> ext = prompts[i];
      ext.push_back(alone[i][0]);
      th2.emplace_back([&, i, ext]() {
        GenParams p;
        p.max_new = std::max(1, gen - 1); p.draft = draft; p.ignore_eos = true; p.temperature = temp; p.seed = seed + i;
        st2[i] = sched.submit(ext, p, [&](const std::vector<int>& t) {
          wave2[i].insert(wave2[i].end(), t.begin(), t.end());
          return true;
        });
      });
    }
    for (auto& t : th2) t.join();
    int hit = 0, exact2 = 0;
    for (int i = 0; i < multi; i++) {
      if (st2[i].cached_tokens > 0) hit++;
      ref2[i].assign(alone[i].begin() + 1, alone[i].end());
      if (wave2[i] == ref2[i]) exact2++;
      else {
        std::printf("  WAVE2 MISMATCH seq %d (cached=%d):\n    ref  :", i, st2[i].cached_tokens);
        for (int t : ref2[i]) std::printf(" %d", t);
        std::printf("\n    wave2:");
        for (int t : wave2[i]) std::printf(" %d", t);
        std::printf("\n");
      }
    }
    std::printf("pool wave2 (park+restore): cache_hits=%d/%d (cached0=%d/%zu), bit-exact=%d/%d\n",
                hit, multi, st2[0].cached_tokens, prompts[0].size() + 1, exact2, multi);
    m.stop_follower();
    return (exact == multi && exact2 == multi && hit == multi) ? 0 : 2;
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
