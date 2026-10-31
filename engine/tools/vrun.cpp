// vrun: run token ids through the slipstream Qwen3.8-Flash-Next decoder.
//   vrun <weights_dir> <ids_file> [--gen N] [--spec K] [--trace out_dir] [--no-graph]
// ids_file: whitespace-separated prompt token ids. Prefill is token by token (R=1) for now.
// --spec K: prompt-lookup speculative decoding (draft up to K tokens copied from the context after the
//           longest matching suffix, verified in one step of R = 1 + draft rows). Greedy output must be
//           identical to --spec 0 (batch-invariant kernels); this tool prints both the ids and stats.
// --trace writes s{pos}.{name}.f32 raw files for comparison with the numpy reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "comm/comm.h"
#include "core/check.h"
#include "models/qwen4exp.h"
#include "runtime/generator.h"

using namespace ve;

// longest suffix (n = 4..1) of hist that also occurs earlier; returns the up-to-k tokens that followed it
static std::vector<int> lookup_draft(const std::vector<int>& hist, int k) {
  const int n_hist = (int)hist.size();
  for (int n = std::min(4, n_hist - 1); n >= 1; n--) {
    for (int j = n_hist - n - 1; j >= 0; j--) {          // most recent earlier occurrence first
      bool match = true;
      for (int i = 0; i < n && match; i++) match = hist[j + i] == hist[n_hist - n + i];
      if (!match) continue;
      std::vector<int> d;
      for (int i = j + n; i < n_hist && (int)d.size() < k; i++) d.push_back(hist[i]);
      if (!d.empty()) return d;
    }
  }
  return {};
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s weights_dir ids_file [--gen N] [--spec K] [--trace dir] [--no-graph]\n", argv[0]); return 1; }
  int gen = 0, spec = 0, prefill_chunk = 0, first_chunk = 0; std::string trace_dir; bool graphs = true, step_cost = false, warm = false, mtp = false, calib = false;
  const char* ppl_out = nullptr;
  const char* dump_logits = nullptr;
  int trace_row = 0;
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) gen = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--spec")) spec = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--trace")) trace_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--no-graph")) graphs = false;
    else if (!std::strcmp(argv[i], "--step-cost")) step_cost = true;
    else if (!std::strcmp(argv[i], "--prefill-chunk")) prefill_chunk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dump-logits")) dump_logits = argv[++i];
    else if (!std::strcmp(argv[i], "--trace-row")) trace_row = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--warm")) warm = true;
    else if (!std::strcmp(argv[i], "--mtp")) mtp = true;
    else if (!std::strcmp(argv[i], "--calib")) calib = true;
    else if (!std::strcmp(argv[i], "--first-chunk")) first_chunk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--ppl")) ppl_out = argv[++i];
  }
  std::vector<int> ids;
  { std::ifstream f(argv[2]); int t; while (f >> t) ids.push_back(t); }
  // two-node tensor parallelism: VE_TP_RANK=0|1, VE_TP_PEER=<leader ip> (rank 1), VE_TP_IB=<verbs device>
  std::unique_ptr<Comm> comm;
  if (const char* r = std::getenv("VE_TP_RANK")) {
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    comm = std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555,
                                  (size_t)Qwen4Exp::MAX_ROWS / 2 * 2560 * 4);
  }
  // arena cap: VE_ARENA_GB (ctl.sh forwards the server's to the follower; the context window is sized against it)
  const char* ag = std::getenv("VE_ARENA_GB");
  Qwen4Exp m(argv[1], ag ? std::atof(ag) : 110.0, comm.get());
  m.set_graphs(graphs);
  m.trace_row = trace_row;
  int cur_pos = 0;
  if (!trace_dir.empty())
    m.trace = [&](const std::string& name, const float* p, size_t n) {
      std::vector<float> h(n);
      cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost);
      std::ofstream(trace_dir + "/s" + std::to_string(cur_pos) + "." + name + ".f32", std::ios::binary)
          .write(reinterpret_cast<const char*>(h.data()), n * 4);
    };
  if (comm && comm->rank() == 1) {   // follower: mirror the leader's model calls, then exit
    m.serve_follower();
    std::printf("follower done\n");
    return 0;
  }
  if (ppl_out) {   // teacher-forced perplexity over the ids, prefill path (chunks of <= 512 rows)
    m.set_all_logits(true);
    std::vector<float> nll(ids.size() - 1);
    std::vector<int> top1(ids.size() - 1);
    for (size_t i = 0; i + 1 < ids.size();) {
      const size_t n = ve::prefill_chunk(std::min(ids.size() - 1 - i, (size_t)Qwen4Exp::ALL_LOGITS_ROWS), m.max_rows());
      m.step(std::vector<int>(ids.begin() + i, ids.begin() + i + n), (int)i);
      m.rows_nll(ids.data() + i + 1, nll.data() + i, top1.data() + i);
      i += n;
    }
    double s = 0; for (float v : nll) s += v;
    const double ppl = std::exp(s / nll.size());
    std::printf("PPL %.4f over %zu predicted tokens\n", ppl, nll.size());
    m.dump_calib();   // VE_CALIB_EXPERTS
    std::ofstream f(ppl_out);
    f << "{\"ppl\": " << ppl << ", \"nll\": [";
    for (size_t i = 0; i < nll.size(); i++) f << (i ? "," : "") << nll[i];
    f << "], \"top1\": [";
    for (size_t i = 0; i < top1.size(); i++) f << (i ? "," : "") << top1[i];
    f << "]}\n";
    return 0;
  }
  if (calib) { ve::Generator g(m); g.calibrate(); }   // as the server does at start (captures the small graphs)
  if (const char* bv = std::getenv("VE_VRUN_BSTEP")) {   // batched step cost: N identical sequences x k rows
    const int N = std::atoi(bv);
    VE_CHECK(N >= 1 && N <= m.slots(), "VE_VRUN_BSTEP=%d with %d slots", N, m.slots());
    std::vector<int> nx(N);
    for (int i = 0; i < N; i++) {
      m.select_slot(i);
      m.reset();
      for (size_t p = 0; p < ids.size();) {
        const size_t n = ve::prefill_chunk(ids.size() - p, m.max_rows());
        m.step(std::vector<int>(ids.begin() + p, ids.begin() + p + n), (int)p);
        nx[i] = m.argmax_last(m.logits_rows());
        p += n;
      }
    }
    int pos = (int)ids.size();
    for (int k = 1; k * N <= Qwen4Exp::MAX_DEC && k <= Qwen4Exp::MAX_R; k++) {
      std::vector<Qwen4Exp::SeqRows> segs;
      for (int i = 0; i < N; i++) segs.push_back({i, pos, std::vector<int>(k, nx[i])});
      std::vector<int> out(N * k);
      for (int w = 0; w < 2; w++) { m.step_multi(segs); m.argmax_all(N * k, out.data()); m.accept_multi(std::vector<int>(N, 1)); }
      for (auto& sg : segs) sg.pos0 += 2;
      const int it = 10;
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < it; r++) {
        m.step_multi(segs); m.argmax_all(N * k, out.data()); m.accept_multi(std::vector<int>(N, 1));
        for (auto& sg : segs) sg.pos0++;
      }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / it;
      std::printf("bstep: %d sequences x %d rows = %2d rows: %.2f ms/step\n", N, k, N * k, ms);
      pos = segs[0].pos0;
    }
    m.stop_follower();
    return 0;
  }
  if (const char* sv = std::getenv("VE_VRUN_SCHED")) {   // N concurrent requests through the scheduler vs alone
    const int N = std::atoi(sv), G = gen > 0 ? gen : 64;
    ve::Generator g(m);
    g.calibrate();
    std::vector<std::vector<int>> prompts(N), alone(N), conc(N);
    for (int i = 0; i < N; i++) prompts[i].assign(ids.begin(), ids.begin() + (long)ids.size() * (i + 1) / N);
    if (std::getenv("VE_VRUN_SAME"))   // the bench's concurrency cell: the same prompt for every stream
      for (int i = 0; i < N; i++) prompts[i] = ids;
    ve::GenParams p;
    p.max_new = G; p.ignore_eos = true;
    double alone_s = 0;
    for (int i = 0; i < N; i++) {
      const ve::GenStats st = g.generate(prompts[i], p, [&](const std::vector<int>& t) { alone[i].insert(alone[i].end(), t.begin(), t.end()); return true; });
      alone_s += st.decode_s;
    }
    std::vector<ve::GenStats> sts(N);
    {
      ve::Scheduler sch(m, g);
      std::vector<std::thread> th;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < N; i++)
        th.emplace_back([&, i] {
          sts[i] = sch.submit(prompts[i], p, [&, i](const std::vector<int>& t) { conc[i].insert(conc[i].end(), t.begin(), t.end()); return true; });
        });
      for (auto& t : th) t.join();
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      int same = 0, toks = 0;
      for (int i = 0; i < N; i++) { same += alone[i] == conc[i]; toks += (int)conc[i].size(); }
      std::printf("sched: %d requests x %d tokens: wall %.2f s (prefill included), %.1f tok/s aggregate; alone %.1f tok/s "
                  "each (decode); identical to alone: %d/%d\n", N, G, wall, toks / wall, N * G / alone_s, same, N);
      for (int i = 0; i < N; i++)
        std::printf("  req %d: decode %.2f s, %d steps, drafted %d accepted %d, chain %d\n", i, sts[i].decode_s, sts[i].steps,
                    sts[i].drafted, sts[i].accepted, sts[i].chain_steps);
    }
    m.stop_follower();
    return 0;
  }
  if (const char* mv = std::getenv("VE_VRUN_MULTI")) {   // batched decode of N prompts (prefixes of the ids) vs alone
    const int N = std::atoi(mv), G = gen > 0 ? gen : 16;
    VE_CHECK(N >= 1 && N <= m.slots() && N <= Qwen4Exp::MAX_R, "VE_VRUN_MULTI=%d with %d slots", N, m.slots());
    std::vector<std::vector<int>> prompts(N), alone(N), batched(N);
    for (int i = 0; i < N; i++) prompts[i].assign(ids.begin(), ids.begin() + (long)ids.size() * (i + 1) / N);
    auto prefill_slot = [&](int slot, const std::vector<int>& pr) {
      m.select_slot(slot);
      m.reset();
      int nx = -1;
      for (size_t i = 0; i < pr.size();) {
        const size_t n = ve::prefill_chunk(pr.size() - i, m.max_rows());
        m.step(std::vector<int>(pr.begin() + i, pr.begin() + i + n), (int)i);
        nx = m.argmax_last(m.logits_rows());
        i += n;
      }
      return nx;
    };
    for (int i = 0; i < N; i++) {   // alone: slot 0, serial greedy decode
      int nx = prefill_slot(0, prompts[i]);
      int pos = (int)prompts[i].size();
      for (int g = 0; g < G; g++) { alone[i].push_back(nx); m.step({nx}, pos++); nx = m.argmax_last(1); m.accept(1); }
    }
    std::vector<int> nx(N), pos(N);
    for (int i = 0; i < N; i++) { nx[i] = prefill_slot(i, prompts[i]); pos[i] = (int)prompts[i].size(); }
    const auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < G; g++) {   // batched: one row per sequence and step
      std::vector<Qwen4Exp::SeqRows> segs;
      for (int i = 0; i < N; i++) { batched[i].push_back(nx[i]); segs.push_back({i, pos[i]++, {nx[i]}}); }
      m.step_multi(segs);
      std::vector<int> out(N);
      m.argmax_all(N, out.data());
      m.accept_multi(std::vector<int>(N, 1));
      nx = out;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int same = 0;
    for (int i = 0; i < N; i++) same += alone[i] == batched[i];
    m.stop_follower();
    std::printf("multi: %d sequences x %d tokens batched in %.3f s (%.1f tok/s aggregate); identical to alone: %d/%d\n", N, G,
                dt, N * G / dt, same, N);
    for (int i = 0; i < N && same < N; i++)
      if (alone[i] != batched[i]) {
        std::printf("  seq %d alone  :", i); for (int t : alone[i]) std::printf(" %d", t); std::printf("\n");
        std::printf("  seq %d batched:", i); for (int t : batched[i]) std::printf(" %d", t); std::printf("\n");
      }
    return 0;
  }
  if (const char* gd = std::getenv("VE_VRUN_GENERATOR")) {   // the server's generation loop (draft = value)
    ve::Generator g(m);
    g.calibrate();
    ve::GenParams p;
    p.max_new = gen > 0 ? gen : 16; p.ignore_eos = true; p.draft = std::atoi(gd) != 0;
    std::vector<int> out;
    const ve::GenStats st = g.generate(ids, p, [&](const std::vector<int>& t) { out.insert(out.end(), t.begin(), t.end()); return true; });
    std::printf("generator: %d tokens in %d steps (drafted %d, accepted %d), decode %.3f s = %.1f tok/s; main %.0f ms, "
                "catch-up %.0f ms, chain %.0f ms (%d chain steps)\n", st.new_tokens, st.steps, st.drafted, st.accepted,
                st.decode_s, st.new_tokens / st.decode_s, st.main_ms, st.catchup_ms, st.chain_ms, st.chain_steps);
    std::printf("generator: prefill %.3f s:", st.prefill_s);
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    return 0;
  }
  auto t0 = std::chrono::steady_clock::now();
  int next = -1, mtp_draft = -1;
  // prefill in chunks of up to MAX_R rows (same batch-invariant kernels as verify -> identical results);
  // trace mode keeps R=1 so every position is dumped
  // chunks of MAX_ROWS (grouped-MoE prefill path), remainder in chunks of <= MAX_R; --prefill-chunk N caps the size
  auto prefill = [&] {
    for (size_t i = 0; i < ids.size();) {
      const size_t left = ids.size() - i;
      size_t n = ve::prefill_chunk(left, m.max_rows());
      if (!trace_dir.empty()) n = 1;
      if (prefill_chunk > 0) n = ve::prefill_chunk(std::min(left, (size_t)prefill_chunk), m.max_rows());
      if (i == 0 && first_chunk > 0) n = std::min(left, (size_t)first_chunk);   // e.g. a reused prompt prefix
      cur_pos = (int)i;
      m.step(std::vector<int>(ids.begin() + i, ids.begin() + i + n), (int)i);
      next = m.argmax_last(m.logits_rows());
      if (mtp && m.has_mtp()) {   // as the server: MTP over every prompt position (last pair uses the picked token)
        std::vector<int> nt(ids.begin() + i + 1, ids.begin() + i + n);
        nt.push_back(i + n == ids.size() ? next : ids[i + n]);
        mtp_draft = m.mtp_run(nt, (int)i, true);
      }
      i += n;
    }
  };
  if (warm) {   // untimed first pass (graph capture, first-touch), then the timed pass from a reset state
    prefill();
    m.reset();
    cudaDeviceSynchronize();
    t0 = std::chrono::steady_clock::now();
  }
  prefill();
  if (mtp) std::printf("mtp draft after prefill: %d\n", mtp_draft);
  if (dump_logits) {   // logits of the last prompt token, for prefill-path comparisons
    std::vector<float> l(m.vocab_local());
    cudaMemcpy(l.data(), m.last_logits_row(), l.size() * 4, cudaMemcpyDeviceToHost);
    std::ofstream(dump_logits, std::ios::binary).write(reinterpret_cast<const char*>(l.data()), l.size() * 4);
  }
  cudaDeviceSynchronize();
  const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (step_cost) {   // time one decode step for every window size R (state advances; numbers only)
    int pos = (int)ids.size();
    for (int R = 1; R <= Qwen4Exp::MAX_R; R++) {
      std::vector<int> rows(R, next);
      for (int w = 0; w < 3; w++) { m.step(rows, pos); m.argmax_last(R); m.accept(1); pos++; }
      const int n = 20;
      auto a = std::chrono::steady_clock::now();
      for (int i = 0; i < n; i++) { m.step(rows, pos); m.argmax_last(R); m.accept(1); pos++; }
      const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() * 1e3 / n;
      std::printf("R=%d  %.2f ms/step\n", R, ms);
    }
    m.stop_follower();
    return 0;
  }
  std::vector<int> hist = ids, out;
  int pos = (int)ids.size(), steps = 0, drafted = 0, accepted_drafts = 0;
  auto t1 = std::chrono::steady_clock::now();
  while ((int)out.size() < gen) {
    std::vector<int> rows = {next};
    if (spec > 0) {
      hist.push_back(next);   // next is decided; draft continues after it
      std::vector<int> d = lookup_draft(hist, std::min(spec, Qwen4Exp::MAX_R - 1));
      hist.pop_back();
      rows.insert(rows.end(), d.begin(), d.end());
    }
    const int R = (int)rows.size();
    cur_pos = pos;
    m.step(rows, pos);
    int pred[Qwen4Exp::MAX_R];
    m.argmax_all(R, pred);
    int acc = 0;                                          // accepted draft tokens
    while (acc + 1 < R && pred[acc] == rows[acc + 1]) acc++;
    m.accept(1 + acc);
    for (int i = 0; i <= acc; i++) { out.push_back(rows[i]); hist.push_back(rows[i]); }
    next = pred[acc];
    pos += 1 + acc;
    steps++; drafted += R - 1; accepted_drafts += acc;
  }
  cudaDeviceSynchronize();
  const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  out.resize(gen);
  std::printf("prefill %zu tok in %.3f s (%.1f tok/s)", ids.size(), tp, ids.size() / tp);
  if (gen) std::printf("; decode %d tok in %.3f s (%.1f tok/s), %d steps, %.2f tok/step, drafts %d accepted %d",
                       gen, tg, gen / tg, steps, (double)gen / steps, drafted, accepted_drafts);
  std::printf("\ngenerated ids:");
  for (int t : out) std::printf(" %d", t);
  std::printf("\n");
  m.stop_follower();
  return 0;
}
