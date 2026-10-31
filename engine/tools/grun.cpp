// grun: run token ids through the slipstream GLM-5.3-Flash decoder.
//   grun <weights_dir> <ids_file> [--gen N] [--chunk R] [--trace out_dir] [--trace-row r] [--time]
// Prefill in steps of --chunk rows (<= Glm5::MAX_R, default 8), then greedy decode of N tokens (R = 1).
// --trace writes s{pos}.{name}.f32 raw files (row --trace-row of each step) for engine/ref/compare_glm.py.
// Two nodes: VE_TP_RANK=0|1, VE_TP_PEER=<leader ip> (rank 1), VE_TP_IB=<verbs devices>.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "comm/comm.h"
#include "core/check.h"
#include "models/glm5.h"
#include "runtime/generator.h"

using namespace ve;

constexpr int K_MAXTOK = 40 * 16;   // --batch-bench: tokens a sequence may consume

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s weights_dir ids_file [--gen N] [--chunk R] [--trace dir] [--trace-row r]\n", argv[0]); return 1; }
  int gen = 0, chunk = Glm5::MAX_R, trace_row = 0;
  bool dump = false, mtp_test = false, generate = false;
  int dump_from = 0;
  GenParams gp;
  gp.max_new = 128; gp.ignore_eos = true;   // --dump: append every step's logits to $VE_DUMP.r<rank>.f16 (teacher-forced quality eval)
  std::string trace_dir, trace_pos;
  bool prefix_test = false;
  std::string tf_file, dftf_file, multi_file;
  int bb_n = 0, bb_k = 0;   // --batch-bench N K: batched steps of N sequences x K rows (needs VE_SLOTS >= N)
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) gen = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--chunk")) chunk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--trace")) trace_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--trace-row")) trace_row = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--dump-from")) dump_from = std::atoi(argv[++i]);   // first P ids in one prefill step, not dumped
    else if (!std::strcmp(argv[i], "--mtp-test")) mtp_test = true;
    else if (!std::strcmp(argv[i], "--generate")) generate = true;   // production Generator (MTP drafting, sampling)
    else if (!std::strcmp(argv[i], "--prefix-test")) { generate = true; prefix_test = true; }   // needs VE_SLOTS >= 2
    else if (!std::strcmp(argv[i], "--no-draft")) gp.draft = false;
    else if (!std::strcmp(argv[i], "--no-mtp")) gp.use_mtp = false;
    else if (!std::strcmp(argv[i], "--max-draft")) gp.max_draft = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--temp")) gp.temperature = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--top-k")) gp.top_k = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--top-p")) gp.top_p = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-spec-sampling")) gp.spec_sampling = false;
    else if (!std::strcmp(argv[i], "--spec-sampling")) gp.spec_sampling = true;
    else if (!std::strcmp(argv[i], "--seed")) gp.seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--trace-pos")) trace_pos = std::string(",") + argv[++i] + ",";
    else if (!std::strcmp(argv[i], "--tf-test")) tf_file = argv[++i];   // expected greedy output: teacher-forced windows
    else if (!std::strcmp(argv[i], "--df-tf")) dftf_file = argv[++i];   // block drafter accuracy on a fixed continuation
    else if (!std::strcmp(argv[i], "--multi")) { multi_file = argv[++i]; generate = true; }   // prompts file: one per line
    else if (!std::strcmp(argv[i], "--batch-bench")) { bb_n = std::atoi(argv[++i]); bb_k = std::atoi(argv[++i]); }
  }
  // VE_SPIN=1: host threads spin while waiting for the GPU (no sleep / wake-up latency in synchronizations)
  if (const char* e = std::getenv("VE_SPIN"); e && std::atoi(e)) VE_CUDA(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  std::vector<int> ids;
  { std::ifstream f(argv[2]); int t; while (f >> t) ids.push_back(t); }
  std::unique_ptr<Comm> comm;
  if (const char* r = std::getenv("VE_TP_RANK")) {
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    comm = std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555,
                                  (size_t)Model::MAX_ROWS / 2 * 2560 * 4);
  }
  const char* ag = std::getenv("VE_ARENA_GB");
  Glm5 m(argv[1], ag ? std::atof(ag) : 112.0, comm.get());
  m.trace_row = trace_row;
  int cur_pos = 0;
  if (!trace_dir.empty())
    m.trace = [&](const std::string& name, const float* p, size_t n) {
      if (!trace_pos.empty() && trace_pos.find("," + std::to_string(cur_pos) + ",") == std::string::npos) return;
      std::vector<float> h(n);
      cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost);
      std::ofstream(trace_dir + "/s" + std::to_string(cur_pos) + "." + name + ".f32", std::ios::binary)
          .write(reinterpret_cast<const char*>(h.data()), n * 4);
    };
  if (comm && comm->rank() == 1) {
    m.serve_follower();
    std::printf("follower done\n");
    return 0;
  }
  if (bb_n > 0) {
    // batched decode / verify steps in isolation: N sequences (different 1024-token stretches of the ids file, one slot
    // each) prefilled, then steps of N segments x K rows (the text's next tokens), every row accepted; ms per step
    const int P = 1024, iters = 40;
    static const bool same = std::getenv("BB_SAME") != nullptr;   // every sequence the same text (the decode bench's N > 1 cells)
    VE_CHECK(bb_n <= m.slots() && (size_t)bb_n * (P + K_MAXTOK) <= ids.size(), "batch-bench: %d sequences", bb_n);
    std::vector<int> pos(bb_n, P);
    for (int s = 0; s < bb_n; s++) {
      m.select_slot(s);
      m.reset();
      const size_t o = same ? 0 : (size_t)s * (P + K_MAXTOK);
      m.step(std::vector<int>(ids.begin() + o, ids.begin() + o + P), 0);
    }
    std::vector<int> out(Model::MAX_ROWS);
    double tot = 0;
    int n = 0;
    for (int it = 0; it < iters; it++) {
      std::vector<Model::SeqRows> segs;
      for (int s = 0; s < bb_n; s++) {
        const size_t o = (same ? 0 : (size_t)s * (P + K_MAXTOK)) + pos[s];
        segs.push_back({s, pos[s], std::vector<int>(ids.begin() + o, ids.begin() + o + bb_k)});
      }
      const auto t0 = std::chrono::steady_clock::now();
      m.step_multi(segs);
      m.argmax_all(bb_n * bb_k, out.data());
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (it >= 3) { tot += ms; n++; }
      m.accept_multi(std::vector<int>(bb_n, bb_k));
      for (int s = 0; s < bb_n; s++) pos[s] += bb_k;
    }
    std::printf("batch-bench: %d sequences x %d rows = %d rows: %.2f ms/step\n", bb_n, bb_k, bb_n * bb_k, tot / n);
    m.stop_follower();
    return 0;
  }
  if (!dftf_file.empty()) {
    // DFlash2 accuracy on a fixed text: after the prompt's prefill, every round the drafter proposes its block from the
    // reference token E[t]; the matched prefix against E[t+1..] is counted, then the target steps over the reference
    // window E[t..t+7] (teacher forced) and the drafter absorbs it. Only the context (e.g. the prefill precision) varies.
    std::vector<int> E;
    { std::ifstream f(dftf_file); int t; while (f >> t) E.push_back(t); }
    VE_CHECK(m.has_block_drafter(), "--df-tf needs VE_DFLASH");
    m.reset();
    m.step(ids, 0);
    if ((int)ids.size() <= Glm5::MAX_R) m.accept((int)ids.size());
    int pos = (int)ids.size(), rounds = 0;
    long matched = 0, hist[Glm5::MAX_R + 1] = {};
    int out[Glm5::MAX_R];
    float cf[Glm5::MAX_R];
    for (size_t t = 0; t + Glm5::MAX_R < E.size(); t += Glm5::MAX_R) {
      const int n = m.block_draft(E[t], pos, out, cf);
      int k = 0;
      while (k < n && out[k] == E[t + 1 + k]) k++;
      matched += k; hist[k]++; rounds++;
      m.step(std::vector<int>(E.begin() + t, E.begin() + t + Glm5::MAX_R), pos);
      m.accept(Glm5::MAX_R);
      m.block_absorb(Glm5::MAX_R);
      pos += Glm5::MAX_R;
    }
    std::printf("df-tf: %d rounds, %.3f matched drafts per round (tokens per step at full blocks: %.3f); matched k:", rounds,
                (double)matched / rounds, 1.0 + (double)matched / rounds);
    for (int k = 0; k <= Glm5::MAX_R - 1; k++) std::printf(" %ld", hist[k]);
    std::printf("\n");
    m.stop_follower();
    return 0;
  }
  if (!tf_file.empty()) {
    // teacher-forced verify windows: feed the known greedy continuation in windows of R = 1..MAX_R rows (cycling);
    // every row must predict the next known token (rows of any window are bit-identical to serial decoding)
    std::vector<int> E;
    { std::ifstream f(tf_file); int t; while (f >> t) E.push_back(t); }
    std::vector<int> out(Model::MAX_ROWS);
    m.reset();
    m.step(ids, 0);
    const int lr = m.logits_rows();
    m.argmax_all(lr, out.data());
    if ((int)ids.size() <= Glm5::MAX_R) m.accept((int)ids.size());
    std::printf("tf-test: first token %d expected %d %s\n", out[lr - 1], E[0], out[lr - 1] == E[0] ? "ok" : "MISMATCH");
    int checked[Glm5::MAX_R + 1] = {}, bad[Glm5::MAX_R + 1] = {}, steps[Glm5::MAX_R + 1] = {};
    double step_ms[Glm5::MAX_R + 1] = {};   // verify step + argmax per window size (the argmax waits for the GPU)
    size_t t = 0;
    int pos = (int)ids.size(), R = std::getenv("VE_TF_R") ? std::atoi(std::getenv("VE_TF_R")) : 1;
    while (t + R < E.size()) {
      std::vector<int> rows(E.begin() + t, E.begin() + t + R);
      const auto t0 = std::chrono::steady_clock::now();
      m.step(rows, pos);
      m.argmax_all(R, out.data());
      if (t > 0) { step_ms[R] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); steps[R]++; }
      for (int i = 0; i < R; i++) {
        checked[R]++;
        if (out[i] != E[t + i + 1]) {
          if (bad[R]++ < 3) std::printf("tf-test: R %d row %d (t %zu): got %d expected %d\n", R, i, t, out[i], E[t + i + 1]);
        }
      }
      m.accept(R);
      t += R; pos += R;
      static const int fixed_r = [] { const char* e = std::getenv("VE_TF_R"); return e ? std::atoi(e) : 0; }();
      R = fixed_r > 0 ? fixed_r : R % Glm5::MAX_R + 1;   // VE_TF_R: every window that size (profiling)
    }
    for (int r = 1; r <= Glm5::MAX_R; r++)
      std::printf("tf-test R %2d: %d rows, %d mismatches, %.2f ms/step\n", r, checked[r], bad[r], steps[r] ? step_ms[r] / steps[r] : 0.0);
    m.stop_follower();
    return 0;
  }
  if (generate) {
    gp.max_new = gen > 0 ? gen : 128;
    Generator g(m);
    g.calibrate();
    std::printf("calibrated step ms:");
    for (int R = 1; R <= 8; R++) std::printf(" %.2f", g.planner().step_ms[R]);
    std::printf("; MTP step %.2f ms\n", g.planner().mtp_step_ms);
    g.generate(ids, gp, [&](const std::vector<int>&) { return true; });   // warm-up (graph capture)
    if (prefix_test) {   // cold / repeated / extended prompt in slot 0, the extended prompt cold in slot 1
      auto run = [&](int slot, const std::vector<int>& p, const char* what) {
        m.select_slot(slot);
        std::vector<int> o;
        GenStats st = g.generate(p, gp, [&](const std::vector<int>& t) { o.insert(o.end(), t.begin(), t.end()); return true; });
        std::printf("%-22s slot %d: prompt %d, cached %d, ttft %.1f ms, decode %.1f tok/s\n", what, slot, st.prompt_tokens,
                    st.cached_tokens, st.prefill_s * 1e3, st.new_tokens / st.decode_s);
        return o;
      };
      g.prefix_clear();
      const std::vector<int> a = run(0, ids, "cold");
      const std::vector<int> b = run(0, ids, "repeat (full hit)");
      std::vector<int> ext = ids;
      ext.insert(ext.end(), a.begin(), a.begin() + std::min<size_t>(37, a.size()));
      const std::vector<int> c = run(0, ext, "extended (partial hit)");
      const std::vector<int> d = run(1, ext, "extended cold");
      size_t same = 0;
      while (same < c.size() && same < d.size() && c[same] == d[same]) same++;
      std::printf("repeat == cold: %s; extended hit vs cold: %zu of %zu tokens equal\n", a == b ? "yes" : "NO", same, c.size());
      m.stop_follower();
      return 0;
    }
    if (!multi_file.empty()) {   // one prompt per line, each generated after the warm-up; per-prompt and summed stats
      std::ifstream f(multi_file);
      std::string line;
      int n = 0, toks = 0, steps = 0;
      double dec_s = 0, r_ms[Model::MAX_R + 1] = {};
      long r_n[Model::MAX_R + 1] = {};
      while (std::getline(f, line)) {
        std::vector<int> p;
        { std::istringstream ls(line); int t; while (ls >> t) p.push_back(t); }
        if (p.empty()) continue;
        g.prefix_clear();
        GenStats st = g.generate(p, gp, [&](const std::vector<int>&) { return true; });
        std::printf("multi %d: prompt %d, decode %d tok %.1f tok/s, %.2f tok/step\n", n, st.prompt_tokens, st.new_tokens,
                    st.new_tokens / st.decode_s, (double)st.new_tokens / st.steps);
        n++; toks += st.new_tokens; steps += st.steps; dec_s += st.decode_s;
        for (int r = 1; r <= Model::MAX_R; r++) { r_ms[r] += st.r_ms[r]; r_n[r] += st.r_n[r]; }
      }
      std::printf("multi total: %d prompts, decode %d tok %.3f s (%.2f tok/s), %.3f tok/step\n", n, toks, dec_s, toks / dec_s,
                  (double)toks / steps);
      std::printf("multi verify step by R:");
      for (int r = 1; r <= Model::MAX_R; r++) if (r_n[r]) std::printf(" R%d %.2f ms x%ld;", r, r_ms[r] / r_n[r], r_n[r]);
      std::printf("\n");
      m.stop_follower();
      return 0;
    }
    g.prefix_clear();   // the measured run prefills the whole prompt
    std::vector<int> out;
    GenStats st = g.generate(ids, gp, [&](const std::vector<int>& t) { out.insert(out.end(), t.begin(), t.end()); return true; });
    std::printf("prefill %d tok %.3f s (%.0f tok/s); decode %d tok %.3f s (%.1f tok/s); %d steps, %.2f tok/step, drafted %d "
                "accepted %d (%.0f%%)\n", st.prompt_tokens, st.prefill_s, st.prompt_tokens / st.prefill_s, st.new_tokens,
                st.decode_s, st.new_tokens / st.decode_s, st.steps, (double)st.new_tokens / st.steps, st.drafted, st.accepted,
                st.drafted ? 100.0 * st.accepted / st.drafted : 0.0);
    std::printf("time split: main %.1f ms (%.2f ms/step), MTP catch-up %.1f ms, MTP chain %.1f ms (%d steps)\n", st.main_ms,
                st.main_ms / st.steps, st.catchup_ms, st.chain_ms, st.chain_steps);
    std::printf("copy extension: %d rounds, %d rows, %d accepted\n", st.ext_rounds, st.ext_rows, st.ext_acc);
    if (st.df_rounds || st.df_copy)
      std::printf("dflash2: %d rounds, %d drafts, %d accepted (%.2f per round), %.1f ms drafting (%.2f ms/round); %d copy rounds\n",
                  st.df_rounds, st.df_drafted, st.df_acc, st.df_rounds ? (double)st.df_acc / st.df_rounds : 0.0, st.df_ms,
                  st.df_rounds ? st.df_ms / st.df_rounds : 0.0, st.df_copy);
    if (st.df_fused_ms > 0) std::printf("dflash2 fused verify (argmax + absorb + next draft): %.1f ms total, %.2f ms/step\n",
                                        st.df_fused_ms, st.df_fused_ms / st.steps);
    std::printf("verify step by R:");
    for (int r = 1; r <= Model::MAX_R; r++) if (st.r_n[r]) std::printf(" R%d %.2f ms x%d;", r, st.r_ms[r] / st.r_n[r], st.r_n[r]);
    std::printf("\n");
    std::printf("ids:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    m.stop_follower();
    return 0;
  }
  m.reset();
  auto now = [] { return std::chrono::steady_clock::now(); };
  const auto t0 = now();
  size_t i = 0;
  int next = -1;
  while (i < ids.size()) {
    const size_t n = i == 0 && dump_from > 0 ? (size_t)dump_from : std::min<size_t>(chunk, ids.size() - i);
    cur_pos = (int)(i + std::min<size_t>(trace_row, n - 1));
    m.step(std::vector<int>(ids.begin() + i, ids.begin() + i + n), (int)i);
    if (dump && !(i == 0 && dump_from > 0)) m.dump_logits((int)n);
    i += n;
    if (i == ids.size()) next = m.argmax_last(m.logits_rows());
  }
  const auto t1 = now();
  if (mtp_test) {   // MTP acceptance: greedy decode; depth-1 draft vs the main model's next token, depth 2 chained
    const int L = (int)ids.size();
    // catch-up over the prompt: MTP cache entries for positions 0 .. L-2 (row r pairs hidden(r) with ids[r+1])
    // (re-run the prompt so the main hidden rows of every chunk are available)
    m.reset();
    for (size_t j = 0; j < ids.size(); j += chunk) {
      const size_t n = std::min<size_t>(chunk, ids.size() - j);
      m.step(std::vector<int>(ids.begin() + j, ids.begin() + j + n), (int)j);
      const size_t known = std::min(n, ids.size() - 1 - j);
      if (known) m.mtp_run(std::vector<int>(ids.begin() + j + 1, ids.begin() + j + 1 + known), (int)j, true, 0);
      if (j + n == ids.size()) next = m.argmax_last(m.logits_rows());
    }
    int d1 = m.mtp_run({next}, L - 1, true, (L - 1) % chunk);
    int d2 = m.mtp_run({d1}, L, false);
    int n1 = 0, a1 = 0, n2 = 0, a2 = 0, cur = next, prev_d2_of_prev = -1;
    bool last_ok1 = false;
    std::vector<int> gen_ids{next};
    const auto ta = now();
    for (int g = 0; g < gen; g++) {
      const int pos = L + g;
      m.step({cur}, pos);
      const int t = m.argmax_last(1);
      n1++; const bool ok1 = t == d1; a1 += ok1;
      int prev_d2 = d2;
      d1 = m.mtp_run({t}, pos, true, 0);
      d2 = m.mtp_run({d1}, pos + 1, false);
      if (g > 0 && last_ok1) { n2++; a2 += t == prev_d2_of_prev; }
      last_ok1 = ok1; prev_d2_of_prev = prev_d2;
      cur = t; gen_ids.push_back(t);
    }
    const double s = std::chrono::duration<double>(now() - ta).count();
    std::printf("mtp: depth-1 accept %d/%d = %.3f, depth-2 (given depth 1) %d/%d = %.3f; %.2f main+2 mtp steps/s\n", a1, n1,
                (double)a1 / n1, a2, n2, n2 ? (double)a2 / n2 : 0.0, gen / s);
    std::printf("ids:");
    for (int t : gen_ids) std::printf(" %d", t);
    std::printf("\n");
    m.stop_follower();
    return 0;
  }
  std::vector<int> out{next};
  for (int g = 1; g < gen; g++) {
    cur_pos = (int)(ids.size() + g - 1);
    m.step({out.back()}, cur_pos);
    out.push_back(m.argmax_last(1));
  }
  const auto t2 = now();
  const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
  std::printf("ids:");
  for (int t : out) std::printf(" %d", t);
  std::printf("\nprefill %zu tok in %.3f s (%.1f tok/s); decode %d tok in %.3f s (%.2f tok/s)\n", ids.size(), pf,
              ids.size() / pf, gen > 1 ? gen - 1 : 0, dc, gen > 1 ? (gen - 1) / dc : 0.0);
  m.stop_follower();
  return 0;
}
