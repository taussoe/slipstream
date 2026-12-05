// CLI runner / tracer / benchmark for native Inkling-2-Mini (engine/src/models/inkling2.cu).
// Usage:
//   irun <vbin_dir> --tokens 200001,200005,9906,11,200008 [--gen 16] [--dump /tmp/irun_trace] [--no-graphs] [--bench 64]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "core/check.h"
#include "models/inkling2.h"

static std::vector<int> parse_tokens(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <vbin_dir> [--tokens a,b,c] [--gen N] [--dump dir] [--no-graphs] [--bench N] [--arena GB]\n",
                 argv[0]);
    return 1;
  }
  std::string dir = argv[1];
  std::vector<int> tokens = {200001, 200005, 9906, 11, 200008};
  int gen = 8;
  int bench = 0;
  double arena_gb = 42.0;
  bool graphs = true;
  bool test_mtp = false;
  bool test_chunk = false;
  std::string dump_dir;

  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--tokens" && i + 1 < argc) tokens = parse_tokens(argv[++i]);
    else if (a == "--gen" && i + 1 < argc) gen = std::atoi(argv[++i]);
    else if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
    else if (a == "--dump" && i + 1 < argc) dump_dir = argv[++i];
    else if (a == "--arena" && i + 1 < argc) arena_gb = std::atof(argv[++i]);
    else if (a == "--no-graphs") graphs = false;
    else if (a == "--test-mtp") test_mtp = true;
    else if (a == "--test-chunk") test_chunk = true;
  }

  ve::Inkling2 m(dir, arena_gb, nullptr);
  m.set_graphs(graphs);

  if (test_chunk) {
    // Compare token-by-token vs single-step prefill vs graphs=off
    m.reset();
    m.set_graphs(false);
    int n = (int)tokens.size();
    const float* lg_all = m.step(tokens, 0);
    m.accept(n);
    int ref_tok = m.argmax_last(m.logits_rows());
    std::vector<float> ref_lg(m.vocab());
    VE_CUDA(cudaMemcpy(ref_lg.data(), lg_all + (size_t)(m.logits_rows() - 1) * ve::Inkling2::PADDED_VOCAB,
                       (size_t)m.vocab() * 4, cudaMemcpyDeviceToHost));

    m.reset();
    m.set_graphs(true);
    for (int i = 0; i < n; i++) {
      lg_all = m.step({tokens[i]}, i);
      m.accept(1);
    }
    int sbs_tok = m.argmax_last(1);
    std::vector<float> sbs_lg(m.vocab());
    VE_CUDA(cudaMemcpy(sbs_lg.data(), lg_all, (size_t)m.vocab() * 4, cudaMemcpyDeviceToHost));
    float max_diff = 0.f;
    for (int i = 0; i < m.vocab(); i++) max_diff = std::max(max_diff, std::fabs(ref_lg[i] - sbs_lg[i]));
    std::printf("Chunk vs step-by-step (graphs ON vs OFF): tok %d vs %d, max_abs_diff=%.6f\n", ref_tok, sbs_tok, max_diff);
    return 0;
  }

  if (test_mtp) {
    // 1. Serial baseline (greedy `gen` tokens)
    m.reset();
    m.step(tokens, 0);
    m.accept((int)tokens.size());
    std::vector<int> serial_out;
    int cur = m.argmax_last(m.logits_rows());
    serial_out.push_back(cur);
    int pos = (int)tokens.size();
    auto s0 = std::chrono::steady_clock::now();
    for (int i = 1; i < gen; i++) {
      m.step({cur}, pos++);
      m.accept(1);
      cur = m.argmax_last(1);
      serial_out.push_back(cur);
    }
    auto s1 = std::chrono::steady_clock::now();
    double ser_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    std::printf("Serial %d tok: %.2f ms (%.2f tok/s)\n", gen - 1, ser_ms, (gen - 1) * 1000.0 / ser_ms);

    // 2. 8-token MTP block speculative decoding
    VE_CHECK(m.has_block_drafter(), "MTP drafter not loaded");
    m.reset();
    m.step(tokens, 0);
    m.accept((int)tokens.size());
    m.block_absorb(-1);
    std::vector<int> mtp_out;
    cur = m.argmax_last(m.logits_rows());
    mtp_out.push_back(cur);
    pos = (int)tokens.size();
    int rounds = 0, total_drafted = 0, total_acc = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    auto m0 = std::chrono::steady_clock::now();
    while ((int)mtp_out.size() < gen) {
      int drafts[8];
      float confs[8];
      auto td0 = std::chrono::steady_clock::now();
      int nd = m.block_draft(cur, pos, drafts, confs);
      auto td1 = std::chrono::steady_clock::now();
      draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
      if (rounds < 3) {
        std::printf("  round %d (pos=%d, anchor=%d) drafts:", rounds, pos, cur);
        for (int i = 0; i < nd; i++) std::printf(" %d", drafts[i]);
        std::printf("\n");
      }
      int room = gen - (int)mtp_out.size();
      if (nd > room - 1) nd = std::max(0, room - 1);
      std::vector<int> rows;
      rows.push_back(cur);
      for (int i = 0; i < nd; i++) rows.push_back(drafts[i]);
      auto tv0 = std::chrono::steady_clock::now();
      m.step(rows, pos);
      std::vector<int> picks(rows.size());
      m.argmax_all((int)rows.size(), picks.data());
      int acc = 0;
      while (acc < nd && picks[acc] == drafts[acc]) acc++;
      m.accept(1 + acc);
      m.block_absorb(1 + acc);
      auto tv1 = std::chrono::steady_clock::now();
      verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
      for (int i = 0; i < acc && (int)mtp_out.size() < gen; i++) mtp_out.push_back(drafts[i]);
      cur = picks[acc];
      if ((int)mtp_out.size() < gen) mtp_out.push_back(cur);
      pos += 1 + acc;
      rounds++;
      total_drafted += nd;
      total_acc += acc;
    }
    auto m1 = std::chrono::steady_clock::now();
    double mtp_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
    int diffs = 0;
    for (int i = 0; i < gen; i++) {
      if (serial_out[i] != mtp_out[i]) {
        if (diffs < 5) std::printf("  DIFF at %d: serial=%d mtp=%d\n", i, serial_out[i], mtp_out[i]);
        diffs++;
      }
    }
    std::printf("MTP %d tok in %.2f ms (%.2f tok/s, %.2fx speedup): rounds=%d, accepted=%d/%d (%.2f/round, %.1f%%), "
                "draft=%.2f ms/rnd, verify=%.2f ms/rnd, diffs=%d/%d\n",
                gen - 1, mtp_ms, (gen - 1) * 1000.0 / mtp_ms, ser_ms / mtp_ms, rounds, total_acc, total_drafted,
                rounds ? (double)total_acc / rounds : 0.0, total_drafted ? 100.0 * total_acc / total_drafted : 0.0,
                rounds ? draft_ms / rounds : 0.0, rounds ? verify_ms / rounds : 0.0, diffs, gen);
    return diffs == 0 ? 0 : 1;
  }

  if (!dump_dir.empty()) {
    std::string cmd = "mkdir -p " + dump_dir;
    int rc = std::system(cmd.c_str());
    (void)rc;
    m.trace_row = (int)tokens.size() - 1;
    m.trace = [&](const std::string& name, const float* dev, size_t n) {
      std::vector<float> host(n);
      VE_CUDA(cudaMemcpy(host.data(), dev, n * 4, cudaMemcpyDeviceToHost));
      std::ofstream f(dump_dir + "/" + name + ".f32", std::ios::binary);
      f.write(reinterpret_cast<const char*>(host.data()), (std::streamsize)(n * 4));
    };
  }

  auto t0 = std::chrono::steady_clock::now();
  const float* logits = m.step(tokens, 0);
  int n_prefill = (int)tokens.size();
  m.accept(n_prefill);
  int lr = m.logits_rows();
  int first_tok = m.argmax_last(lr);
  auto t1 = std::chrono::steady_clock::now();
  double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Print top-5 of last prefill row
  std::vector<float> hlog(m.vocab());
  VE_CUDA(cudaMemcpy(hlog.data(), logits + (size_t)(lr - 1) * ve::Inkling2::PADDED_VOCAB, (size_t)m.vocab() * 4,
                     cudaMemcpyDeviceToHost));
  std::vector<std::pair<float, int>> top;
  for (int i = 0; i < m.vocab(); i++) {
    if ((int)top.size() < 5 || hlog[i] > top.back().first) {
      top.push_back({hlog[i], i});
      std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
      if (top.size() > 5) top.pop_back();
    }
  }
  std::printf("Prefill %d tok in %.2f ms (%.1f tok/s). Top-5:", n_prefill, pf_ms, n_prefill * 1000.0 / pf_ms);
  for (auto& kv : top) std::printf(" (%d: %.4f)", kv.second, kv.first);
  std::printf("\n");

  m.trace = nullptr;  // stop dumping after prefill
  std::vector<int> seq = tokens;
  int cur_tok = first_tok;
  int pos = n_prefill;
  if (gen > 0) {
    seq.push_back(cur_tok);
    std::printf("gen[0] -> %d (logit=%.4f)\n", cur_tok, hlog[cur_tok]);
    auto d0 = std::chrono::steady_clock::now();
    for (int s = 1; s < gen; s++) {
      const float* lg = m.step({cur_tok}, pos);
      m.accept(1);
      int nxt = m.argmax_last(1);
      float lv = 0.f;
      VE_CUDA(cudaMemcpy(&lv, lg + nxt, 4, cudaMemcpyDeviceToHost));
      std::printf("gen[%d] -> %d (logit=%.4f)\n", s, nxt, lv);
      cur_tok = nxt;
      seq.push_back(cur_tok);
      pos++;
    }
    auto d1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
    if (gen > 1) {
      std::printf("Decode %d tok in %.2f ms (%.2f tok/s)\n", gen - 1, dec_ms, (gen - 1) * 1000.0 / dec_ms);
    }
  }
  std::printf("Full sequence:");
  for (int t : seq) std::printf(" %d", t);
  std::printf("\n");

  if (bench > 0) {
    // Warmup 3 steps (capture CUDA graph), then time `bench` steps
    for (int i = 0; i < 3; i++) {
      m.step({cur_tok}, pos++);
      m.accept(1);
      cur_tok = m.argmax_last(1);
    }
    auto b0 = std::chrono::steady_clock::now();
    for (int i = 0; i < bench; i++) {
      m.step({cur_tok}, pos++);
      m.accept(1);
      cur_tok = m.argmax_last(1);
    }
    auto b1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    std::printf("Bench %d decode steps (graphs=%d): %.2f ms (%.2f ms/tok, %.2f tok/s)\n", bench, graphs ? 1 : 0, ms,
                ms / bench, bench * 1000.0 / ms);
  }
  return 0;
}
