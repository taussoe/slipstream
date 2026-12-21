// DeepSeek-V4.1-Flash teacher-forced runner (research/21): every sequence of an ids file (one per line) through
// Dsv41::step in chunks; writes the logits rows of rank r to <out>.r<r>.f16 (all rows, this rank's vocabulary half,
// glm_kl.py's format) and, with VE_DS_TRACE=<dir> on rank 0, the stream after each block as <dir>/h_L<i>.bf16 [S][4][D]
// (the reference's h_L<i>.pt) for the first sequence; with VE_CALIB_DUMP=<dir> (rank 0) every MoE input row as
// <dir>/L<i>.x16 (f16 [rows][D], all sequences in order) and no logits.
//   dsrun <dense_dir> <x3_dir> <ids_file> <out_prefix> [--rows N] [--max-pos N] [--last]   (--last: a server's logits
//                                 rows only, a long chunk's last row: prefill timing)
//   dsrun <dense_dir> /dev/null   rank 1 behind a server (ctl.sh): follows the leader (EXL3 overlay: VE_EXL3 prefix +
//                                 the dense dir's _r<k>; VE_PF_ROWS, VE_MAX_POS as the server's)
// Two nodes: VE_TP_RANK=0|1, VE_TP_PEER=<rank 0 ip> (rank 1), VE_TP_IB; both ranks read the same ids file.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "comm/comm.h"
#include "core/check.h"
#include "models/dsv41.h"

using namespace ve;

int main(int argc, char** argv) {
  if (argc == 3 && !std::strcmp(argv[2], "/dev/null")) {   // follower of a server
    const char* r = std::getenv("VE_TP_RANK");
    VE_CHECK(r && std::atoi(r) == 1, "follower mode needs VE_TP_RANK=1");
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    Comm comm(1, ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555, Comm::slot_size((size_t)8192 * 2560 * 4));
    const char* ag = std::getenv("VE_ARENA_GB");
    const char* pr = std::getenv("VE_PF_ROWS");
    const char* mp = std::getenv("VE_MAX_POS");
    Dsv41 m(argv[1], Dsv41::overlay_dir(argv[1]), ag ? std::atof(ag) : 112.0, &comm, mp ? std::atoi(mp) : 16384,
            pr ? std::atoi(pr) : 512);
    m.serve_follower();
    std::printf("follower done\n");
    return 0;
  }
  if (argc < 5) {
    std::fprintf(stderr, "usage: dsrun <dense_dir> <x3_dir> <ids_file> <out_prefix> [--rows N] [--max-pos N] [--last]\n");
    return 2;
  }
  int rows = 256, max_pos = 16384;
  bool last = false;   // --last: only the logits rows a server keeps (a long chunk's last row), as for prefill timing
  for (int i = 5; i < argc; i++) {
    if (!std::strcmp(argv[i], "--rows")) rows = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--max-pos")) max_pos = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--last")) last = true;
  }
  std::vector<std::vector<int>> seqs;
  {
    std::ifstream f(argv[3]);
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream ss(line);
      std::vector<int> s;
      int t;
      while (ss >> t) s.push_back(t);
      if (!s.empty()) seqs.push_back(s);
    }
  }
  std::unique_ptr<Comm> comm;
  if (const char* r = std::getenv("VE_TP_RANK")) {
    const char* ib = std::getenv("VE_TP_IB");
    const char* peer = std::getenv("VE_TP_PEER");
    comm = std::make_unique<Comm>(std::atoi(r), ib ? ib : "rocep1s0f1,roceP2p1s0f1", peer ? peer : "", 29555,
                                  Comm::slot_size((size_t)64 << 20));
  }
  const char* ag = std::getenv("VE_ARENA_GB");
  Dsv41 m(argv[1], argv[2], ag ? std::atof(ag) : 112.0, comm.get(), max_pos, rows);
  m.set_all_logits(!last);
  m.set_lockstep(true);
  // VE_DS_PF_ENDS=1: prefill chunks with the sequence's end as their only exact position (bounded prefill, as a
  // server's generator; --last and VE_DS_SPEC). Off: every row of every layer
  const bool pf_ends = std::getenv("VE_DS_PF_ENDS") && std::atoi(std::getenv("VE_DS_PF_ENDS"));
  const std::string out = std::string(argv[4]) + ".r" + std::to_string(m.rank()) + ".f16";
  std::FILE* fo = std::fopen(out.c_str(), "wb");
  VE_CHECK(fo, "open %s", out.c_str());
  const char* trace = m.rank() == 0 ? std::getenv("VE_DS_TRACE") : nullptr;
  // VE_CALIB_DUMP=<dir>: the MoE inputs for expert quantization (rank 0; tools/dsv41_quant.py), no logits written
  const char* calib = m.rank() == 0 ? std::getenv("VE_CALIB_DUMP") : nullptr;
  // VE_CALIB_DENSE=<dir> (both ranks, a dir of their own): the dense-matrix inputs, no logits written
  const char* dcal = std::getenv("VE_CALIB_DENSE");
  const char* dcal_only = std::getenv("VE_CALIB_ONLY");
  // VE_DS_FEAT_DUMP=<prefix> (drafter training, rank 0; needs VE_DS_DSPARK): every row of every sequence appended to
  // <prefix>.mh (the drafter's context rows, bf16 [n][3][5120]) and <prefix>.hd (the head's input, f16 [n][5120]: the
  // target's distribution with the bf16 head), <prefix>.idx a "tokens" line per sequence; no logits written
  const char* feat = m.rank() == 0 ? std::getenv("VE_DS_FEAT_DUMP") : nullptr;
  std::FILE *f_mh = nullptr, *f_hd = nullptr, *f_ix = nullptr;
  std::vector<char> fbuf;
  if (feat) {
    VE_CHECK(m.has_block_drafter(), "VE_DS_FEAT_DUMP needs the drafter (VE_DS_DSPARK)");
    VE_CHECK(!last && !pf_ends, "VE_DS_FEAT_DUMP needs every row (no --last, no VE_DS_PF_ENDS)");
    f_mh = std::fopen((std::string(feat) + ".mh").c_str(), "ab");
    f_hd = std::fopen((std::string(feat) + ".hd").c_str(), "ab");
    f_ix = std::fopen((std::string(feat) + ".idx").c_str(), "a");
    VE_CHECK(f_mh && f_hd && f_ix, "open %s.*", feat);
  }
  // VE_DS_DRAFT_DUMP=<prefix> (the drafter against ref/dsv41_dspark_check.py): sequence 0 prefilled in pieces with
  // the drafter's window absorbed; at every cut p (from 64, every 61 tokens) the block draft from token s[p] at p.
  // <prefix>.mh: the drafter context rows of every position (bf16 [S][3][5120], rank 0), <prefix>.drafts: per cut
  // "p tok d_1 .. d_B c_1 .. c_B"
  if (const char* dp = std::getenv("VE_DS_DRAFT_DUMP")) {
    VE_CHECK(m.has_block_drafter(), "VE_DS_DRAFT_DUMP needs the drafter (VE_DS_DSPARK)");
    m.set_all_logits(false);
    const auto& s = seqs[0];
    const size_t rowb = (size_t)3 * 5120 * 2;
    std::vector<char> mh(s.size() * rowb);
    std::FILE* fd = m.rank() == 0 ? std::fopen((std::string(dp) + ".drafts").c_str(), "w") : nullptr;
    m.reset();
    int p = 0;
    for (int cut = 64; cut < (int)s.size(); cut += 61) {
      while (p < cut) {   // [p, cut) in pieces of <= rows
        const int R = std::min(rows, cut - p);
        m.step(std::vector<int>(s.begin() + p, s.begin() + p + R), p);
        m.block_absorb(-1);
        VE_CUDA(cudaDeviceSynchronize());
        VE_CUDA(cudaMemcpy(mh.data() + (size_t)p * rowb, m.dspark_mh(), (size_t)R * rowb, cudaMemcpyDeviceToHost));
        p += R;
      }
      int dr[32];
      float cf[32];
      const int nd = m.block_draft(s[cut], cut, dr, cf);
      if (fd) {
        std::fprintf(fd, "%d %d", cut, s[cut]);
        for (int k = 0; k < nd; k++) std::fprintf(fd, " %d", dr[k]);
        for (int k = 0; k < nd; k++) std::fprintf(fd, " %.6f", cf[k]);
        std::fprintf(fd, "\n");
      }
    }
    if (fd) {
      std::fclose(fd);
      std::FILE* fm = std::fopen((std::string(dp) + ".mh").c_str(), "wb");
      std::fwrite(mh.data(), 1, (size_t)p * rowb, fm);
      std::fclose(fm);
      std::printf("draft dump: %d positions, %s.drafts / .mh\n", p, dp);
    }
    if (comm) comm->barrier();
    return 0;
  }
  // VE_DS_SPEC=<n>: greedy generation of n tokens after each sequence, plainly and with the DSpark drafter's block
  // drafts (VE_DS_DSPARK; VE_DS_SPEC_K: drafts verified per round, default all): the outputs must be equal.
  // VE_DS_GEN_OUT=<file>: rank 0 appends each sequence + its plain generation as an ids line.
  // VE_DS_FORCE=1: each line is a prompt + a given continuation of n tokens (e.g. another model's VE_DS_GEN_OUT); the
  // drafted pass keeps the drafts that equal the continuation (Dsv41::set_forced): the drafter's acceptance on that text
  if (const char* sp = std::getenv("VE_DS_SPEC")) {
    const int n = std::atoi(sp), kmax = std::getenv("VE_DS_SPEC_K") ? std::atoi(std::getenv("VE_DS_SPEC_K")) : 99;
    VE_CHECK(m.has_block_drafter(), "VE_DS_SPEC needs the drafter (VE_DS_DSPARK)");
    const bool force = std::getenv("VE_DS_FORCE") && std::atoi(std::getenv("VE_DS_FORCE"));
    const char* gen_out = std::getenv("VE_DS_GEN_OUT");
    m.set_all_logits(false);
    for (size_t si = 0; si < seqs.size(); si++) {
      std::vector<int> cont;   // VE_DS_FORCE: the given continuation (+ room for a last block's rows)
      std::vector<int> s = seqs[si];
      if (force) {
        VE_CHECK((int)s.size() > n + 1, "VE_DS_FORCE: sequence %zu has %zu tokens, not prompt + %d", si, s.size(), n);
        cont.assign(s.end() - n, s.end());
        s.resize(s.size() - n);
        cont.resize(n + 16, 0);   // a valid id: the last round drafts from it
      }
      auto prefill = [&](bool absorb) {
        m.reset();
        for (size_t p = 0; p < s.size(); p += rows) {
          const int R = (int)std::min<size_t>(rows, s.size() - p);
          if (pf_ends) m.prefill_ends({(int)s.size()});
          m.step(std::vector<int>(s.begin() + p, s.begin() + p + R), (int)p);
          if (absorb) m.block_absorb(-1);
        }
        std::vector<int> pk(m.logits_rows());   // a long chunk keeps its last row, a short one (<= DEC_R) all
        m.argmax_all((int)pk.size(), pk.data());
        return pk.back();
      };
      std::vector<int> plain, spec;
      int tok = prefill(false), pos = (int)s.size();
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < n; i++) {
        plain.push_back(tok);
        m.step({tok}, pos++);
        m.argmax_all(1, &tok);
      }
      const double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (gen_out && m.rank() == 0) {
        std::ofstream g(gen_out, std::ios::app);
        for (int t : s) g << t << ' ';
        for (int t : plain) g << t << ' ';
        g << '\n';
      }
      tok = prefill(true);
      if (force) tok = cont[0];
      pos = (int)s.size();
      int dr[32], picks[32], nd;
      float cf[32];
      t0 = std::chrono::steady_clock::now();
      nd = m.block_draft(tok, pos, dr, cf);
      int rounds = 0, acc = 0;
      double t_step = 0, t_ver = 0;
      std::vector<int> hist(8, 0);
      while ((int)spec.size() < n) {
        std::vector<int> rws{tok};
        for (int k = 0; k < std::min(nd, kmax); k++) rws.push_back(dr[k]);
        const auto ta = std::chrono::steady_clock::now();
        m.step(rws, pos);
        const auto tb = std::chrono::steady_clock::now();
        if (force) m.set_forced(cont.data() + spec.size() + 1);   // the text's next token after each row
        const int a = m.block_verify(rws, pos, picks, dr, cf, &nd);
        t_step += std::chrono::duration<double, std::milli>(tb - ta).count();
        t_ver += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
        VE_CHECK(a >= 0, "block_verify unsupported");
        for (int k = 0; k <= a; k++) spec.push_back(rws[k]);
        tok = picks[a];
        pos += 1 + a;
        rounds++; acc += a; hist[std::min(a, 7)]++;
      }
      const double tspec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      m.set_forced(nullptr);
      spec.resize(n);
      if (force) plain = std::vector<int>(cont.begin(), cont.begin() + n);
      int same = 0;
      while (same < n && plain[same] == spec[same]) same++;
      std::printf("seq %zu spec: %d tokens, plain %.1f tok/s, drafted %.1f tok/s (%d rounds, %.2f accepted / round; a=0..7:",
                  si, n, n / ts, n / tspec, rounds, (double)acc / rounds);
      for (int k = 0; k < 8; k++) std::printf(" %d", hist[k]);
      std::printf("), equal to plain for %d of %d; per round: step %.1f ms, verify + draft %.1f ms\n", same, n,
                  t_step / rounds, t_ver / rounds);
    }
    if (comm) comm->barrier();
    return 0;
  }
  std::vector<std::vector<uint16_t>> th;   // per layer: [S][4][D] bf16 of the first sequence
  const int V = m.vocab_local();
  std::vector<float> lg((size_t)rows * V);
  std::vector<__half> lh((size_t)rows * V);
  for (size_t si = 0; si < seqs.size(); si++) {
    const auto& s = seqs[si];
    m.reset();
    if (trace && si == 0) {
      th.assign(64, {});
      m.on_layer = [&](int L, const __nv_bfloat16* h, int R) {
        auto& v = th[L];
        const size_t o = v.size(), n = (size_t)R * 4 * 5120;
        v.resize(o + n);
        VE_CUDA(cudaMemcpy(v.data() + o, h, n * 2, cudaMemcpyDeviceToHost));
      };
      m.on_sub = [&](const char* what, int L, const void* p, int R) {
        if (L > 3) return;
        const bool f16 = what[1] == 'x';
        const size_t n = (size_t)R * 5120 * (what[0] == 'e' ? 5 : 1), b = n * (f16 ? 2 : 4);
        std::vector<char> v(b);
        VE_CUDA(cudaMemcpy(v.data(), p, b, cudaMemcpyDeviceToHost));
        std::ofstream(std::string(trace) + "/" + what + "_L" + std::to_string(L) + (f16 ? ".f16" : ".f32"),
                      std::ios::binary | std::ios::app).write(v.data(), b);
      };
    } else if (std::getenv("VE_CALIB_DUMP")) {   // both ranks: a hook changes the step's collectives (see dcal)
      m.on_layer = nullptr;
      m.on_sub = [&](const char* what, int L, const void* p, int R) {
        if (!calib || std::strcmp(what, "fx")) return;
        std::vector<char> v((size_t)R * 5120 * 2);
        VE_CUDA(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost));
        std::ofstream(std::string(calib) + "/L" + std::to_string(L) + ".x16", std::ios::binary | std::ios::app)
            .write(v.data(), v.size());
      };
    } else if (dcal) {   // dense-matrix inputs (f16) for their EXL3 quantization (tools/dsv41_dense_quant.py), per layer
      // (hd: the head's input, as L<layers>.hd; VE_CALIB_ONLY=<what>: that dump alone)
      m.on_layer = nullptr;
      m.on_sub = [&](const char* what, int L, const void* p, int R) {
        const bool r0 = m.rank() == 0;   // ax / aq / fx / hd are the same on both ranks: rank 0 writes them
        if (dcal_only && std::strcmp(what, dcal_only)) return;
        size_t w = 0;
        if (!std::strcmp(what, "ax") || !std::strcmp(what, "fx") || !std::strcmp(what, "hd")) w = r0 ? 5120 : 0;
        else if (!std::strcmp(what, "aq")) w = r0 ? 1280 : 0;
        else if (!std::strcmp(what, "ah")) w = (size_t)m.groups_local() * 1024;
        else if (!std::strcmp(what, "sm")) w = m.inter_local();
        else if (!std::strcmp(what, "ag")) w = (size_t)m.groups_local() * 4096;   // [G][R][4096]: one file per group
        if (!w) return;
        std::vector<char> v((size_t)R * w * 2);
        VE_CUDA(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost));
        const std::string base = std::string(dcal) + "/L" + std::to_string(L) + "." + what;
        if (!std::strcmp(what, "ag")) {
          for (int g = 0; g < m.groups_local(); g++)
            std::ofstream(base + std::to_string(m.rank() * m.groups_local() + g) + ".x16", std::ios::binary | std::ios::app)
                .write(v.data() + (size_t)g * R * 4096 * 2, (size_t)R * 4096 * 2);
        } else {
          std::ofstream(base + (std::strcmp(what, "ah") && std::strcmp(what, "sm") ? "" : ".r" + std::to_string(m.rank())) + ".x16",
                        std::ios::binary | std::ios::app).write(v.data(), v.size());
        }
      };
    } else if (std::getenv("VE_DS_FEAT_DUMP")) {   // both ranks: a hook changes the step's collectives (see dcal)
      m.on_layer = nullptr;
      m.on_sub = [&](const char* what, int L, const void* p, int R) {
        if (!feat || std::strcmp(what, "hd")) return;
        fbuf.resize((size_t)R * 5120 * 2);
        VE_CUDA(cudaMemcpy(fbuf.data(), p, fbuf.size(), cudaMemcpyDeviceToHost));
        std::fwrite(fbuf.data(), 1, fbuf.size(), f_hd);
      };
    } else { m.on_layer = nullptr; m.on_sub = nullptr; }
    auto t0 = std::chrono::steady_clock::now();
    // VE_DS_REPLAY=<P>: the whole sequence first (no output), then the exact replay restore at P (Model::rewind +
    // replay_rows positions with ends {P, REPLAY}, as Generator::prefix_replay) and the rows from P with their logits,
    // to compare with a plain run's rows from P (P a multiple of --rows: the same chunks after it)
    size_t start = 0;
    if (const char* e = std::getenv("VE_DS_REPLAY"); e && std::atoi(e) > 0 && (size_t)std::atoi(e) < s.size()) {
      const int P = std::atoi(e) & ~1, W = m.replay_rows();
      m.set_all_logits(false);
      for (size_t p = 0; p < s.size(); p += rows) {
        const int R = (int)std::min<size_t>(rows, s.size() - p);
        m.prefill_ends({(int)s.size()});
        m.step(std::vector<int>(s.begin() + p, s.begin() + p + R), (int)p);
      }
      const auto tr = std::chrono::steady_clock::now();
      m.rewind(P - W);
      for (int k = 0, i = P - W, nch = (W + rows - 1) / rows; k < nch; k++) {
        const int n = (P - i) / (nch - k);
        m.prefill_ends({P, Model::REPLAY});
        m.step(std::vector<int>(s.begin() + i, s.begin() + i + n), i);
        i += n;
      }
      std::printf("replay to %d: %.2f s\n", P, std::chrono::duration<double>(std::chrono::steady_clock::now() - tr).count());
      m.set_all_logits(!last);
      start = P;
      t0 = std::chrono::steady_clock::now();
    }
    for (size_t p = start; p < s.size(); p += rows) {
      const int R = (int)std::min<size_t>(rows, s.size() - p);
      std::vector<int> tok(s.begin() + p, s.begin() + p + R);
      if (p + R < s.size())   // the next chunk (its Engram rows are read during this one), as a server's generator
        m.step_hint(std::vector<int>(s.begin() + p + R, s.begin() + p + R + std::min<size_t>(rows, s.size() - p - R)),
                    (int)(p + R));
      if (pf_ends && last) m.prefill_ends({(int)s.size()});
      const float* d = m.step(tok, (int)p);
      if (std::getenv("VE_CALIB_DUMP") || dcal) continue;
      if (std::getenv("VE_DS_FEAT_DUMP")) {   // both ranks: no logits
        if (feat) {
          fbuf.resize((size_t)R * 3 * 5120 * 2);
          VE_CUDA(cudaMemcpy(fbuf.data(), m.dspark_mh(), fbuf.size(), cudaMemcpyDeviceToHost));
          std::fwrite(fbuf.data(), 1, fbuf.size(), f_mh);
        }
        continue;
      }
      const size_t kr = m.logits_rows();
      VE_CUDA(cudaMemcpy(lg.data(), d, kr * V * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < kr * V; i++) lh[i] = __float2half(lg[i]);
      std::fwrite(lh.data(), 2, kr * V, fo);
    }
    if (feat) {
      std::fprintf(f_ix, "%zu\n", s.size());
      std::fflush(f_mh); std::fflush(f_hd); std::fflush(f_ix);
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("seq %zu: %zu tokens, %.2f s (%.0f tok/s)\n", si, s.size(), sec, s.size() / sec);
    if (trace && si == 0)
      for (int L = 0; L < 64; L++)
        if (!th[L].empty())
          std::ofstream(std::string(trace) + "/h_L" + std::to_string(L) + ".bf16", std::ios::binary)
              .write(reinterpret_cast<const char*>(th[L].data()), th[L].size() * 2);
  }
  std::fclose(fo);
  if (feat) { std::fclose(f_mh); std::fclose(f_hd); std::fclose(f_ix); }
  if (comm) comm->barrier();
  std::printf("done: %s\n", out.c_str());
  return 0;
}
