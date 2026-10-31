// QSA indexer + sparse attention test (kernels/qsa_sparse.cuh) against a double-precision CPU reference that
// follows engine/ref/qwen4exp.py qsa(). Random inputs. Checks:
//  (a) short context (dense-equivalent): token list = 0..pos, output vs dense CPU attention
//  (b) long context (pos ~5000, ~30000): indexer queries, pooled keys, scores, selected block ids, output error
//  (c) R = 1, 8, 64 consecutive rows; blocks completed inside the call (caches poisoned beyond pos0 first)
//  (d) top-k with heavy ties / +-0 against a stable (score desc, index asc) CPU selection
//  (e) --max-pos 262144: the same checks above 32k positions (nb > 8192 blocks: top-k keys re-read from the scores)
// Then times each kernel at pos 2000, 8000, 30000 (and 100000, 262000 with --max-pos 262144) for R = 1 and 8.
// Indexer inputs are a hash of (position, column), so the test holds no [MAX_POS][640] array (~1.3 GB at 262k).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/qsa_sparse.cuh"
#include <cuda_fp4.h>
#include <cuda_fp8.h>

using namespace ve;
using namespace ve::qsa;

static int MAX_POS = 32768, BLK_LD = MAX_POS / BLK;   // --max-pos N (multiple of 256)
constexpr int TOK_LD = 2052, MAXR = 64, STAGE = 4096;   // STAGE: indexer input rows on the device at once
constexpr float THETA = 1e7f, EPS = 1e-6f;

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static inline float frand() {  // fast approx N(0,1) (sum of 4 uniforms, scaled)
  float s = 0;
  for (int i = 0; i < 4; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; s += (rs >> 40) * (1.f / 16777216.f); }
  return (s - 2.f) * 1.7320508f;
}

// indexer projection output of position p, column i (fixed per (p, i); approx N(0,1))
static float iq_at(int p, int i) {
  uint64_t z = ((uint64_t)p * IQK + i) * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
  float s = 0;
  for (int k = 0; k < 4; k++) {
    z += 0x9E3779B97F4A7C15ull;
    uint64_t x = z;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; x ^= x >> 31;
    s += (x >> 40) * (1.f / 16777216.f);
  }
  return (s - 2.f) * 1.7320508f;
}

struct Host {
  std::vector<__half> kc, vc;            // [MAX_POS][2][256]
  std::vector<float> qln, kln;           // [128]
  std::vector<double> kblk;              // ref pooled keys (f16-rounded) [MAX_POS/4][128]
  std::vector<float> inv;                // inv_freq as float (numpy style)
};

static void rope_ref(double* x, int p, const std::vector<float>& inv) {
  for (int i = 0; i < 32; i++) {
    const double ang = (double)((float)p * inv[i]);
    const double c = cos(ang), s = sin(ang), a = x[i], b = x[i + 32];
    x[i] = a * c - b * s;
    x[i + 32] = b * c + a * s;
  }
}
static void norm_ref(double* x, const std::vector<float>& w) {
  double ss = 0;
  for (int i = 0; i < ID; i++) ss += x[i] * x[i];
  const double inv = 1.0 / sqrt(ss / ID + EPS);
  for (int i = 0; i < ID; i++) x[i] = x[i] * inv * (1.0 + w[i]);
}
static void iqn_ref(const Host& H, int p, double* out /*[4][128]*/) {
  for (int h = 0; h < IH; h++) {
    double* x = out + h * ID;
    for (int i = 0; i < ID; i++) x[i] = iq_at(p, h * ID + i);
    norm_ref(x, H.qln);
    rope_ref(x, p, H.inv);
  }
}
static void pool_ref(Host& H, int b) {
  double x[ID];
  for (int i = 0; i < ID; i++) {
    double s = 0;
    for (int t = 0; t < BLK; t++) s += iq_at(b * BLK + t, IH * ID + i);
    x[i] = s / BLK;
  }
  norm_ref(x, H.kln);
  rope_ref(x, b * BLK, H.inv);
  for (int i = 0; i < ID; i++) H.kblk[(size_t)b * ID + i] = __half2float(__float2half((float)x[i]));
}
// stable top-k: score desc, index asc; returns ascending block ids
static std::vector<int> topk_ref(const std::vector<double>& s, int k) {
  std::vector<int> idx(s.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });
  idx.resize(k);
  std::sort(idx.begin(), idx.end());
  return idx;
}

struct Dev {
  float *iq, *inv, *qln, *kln, *iqn, *ring, *scores, *part, *q, *gate;
  __half *kblk, *kc, *vc, *o16, *o16d;
  int *pos, *cnt, *tok;
  IndexerBufs bufs() const { return {iqn, ring, kblk, scores, BLK_LD, cnt, tok, TOK_LD}; }
};

static int g_fail = 0;
#define EXPECT(c, ...) do { if (!(c)) { g_fail++; std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

// indexer inputs of positions [p0, p0 + n) into the device staging buffer (n <= STAGE)
static void stage_iq(const Dev& d, int p0, int n) {
  std::vector<float> h((size_t)n * IQK);
  for (int r = 0; r < n; r++)
    for (int i = 0; i < IQK; i++) h[(size_t)r * IQK + i] = iq_at(p0 + r, i);
  VE_CUDA(cudaMemcpy(d.iq, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
}

// the call's indexer inputs must be staged first (stage_iq(d, pos0, R))
static void run_call(const Dev& d, int pos0, int R, cudaStream_t st = 0) {
  launch_qsa_indexer(st, R, d.iq, IQK, d.qln, d.kln, d.pos, d.inv, EPS, d.bufs());
  launch_qsa_sparse_attn(st, R, d.q, d.gate, d.kc, d.vc, 0, d.pos, d.cnt, d.tok, TOK_LD, d.part, d.o16);
}

static void set_pos(const Dev& d, int pos0, int R) {
  std::vector<int> p(R);
  for (int r = 0; r < R; r++) p[r] = pos0 + r;
  VE_CUDA(cudaMemcpy(d.pos, p.data(), R * 4, cudaMemcpyHostToDevice));
}

// history: the indexer caches for positions [0, upto), built with calls of up to 64 consecutive rows
// (as a real prefill would; the raw-key ring then holds the most recent positions)
static void build_history(const Dev& d, int upto) {
  for (int s0 = 0; s0 < upto; s0 += STAGE) {
    VE_CUDA(cudaDeviceSynchronize());   // the previous stage's calls are done with the buffer
    stage_iq(d, s0, std::min(STAGE, upto - s0));
    for (int p0 = s0; p0 < std::min(upto, s0 + STAGE); p0 += MAXR) {
      const int R = std::min(MAXR, upto - p0);
      set_pos(d, p0, R);
      idx_prep<<<dim3(IH + 1, R), ID>>>(d.iq + (size_t)(p0 - s0) * IQK, IQK, d.qln, d.pos, d.inv, EPS, d.iqn, d.ring, 0);
      idx_pool<<<R, ID>>>(d.ring, 0, d.kln, d.pos, d.inv, EPS, d.kblk, 0);
    }
  }
  VE_CUDA(cudaDeviceSynchronize());
}

static void test_case(Host& H, const Dev& d, const std::vector<float>& q, const std::vector<float>& gate, int pos0, int R) {
  std::printf("case pos0=%d R=%d\n", pos0, R);
  build_history(d, pos0);
  // poison what this call must (re)compute itself: blocks from pos0/4 on and the ring slots of the call's rows
  VE_CUDA(cudaMemset(d.kblk + (size_t)(pos0 / BLK) * ID, 0x7B, (size_t)(BLK_LD - pos0 / BLK) * ID * 2));
  for (int r = 0; r < R; r++) VE_CUDA(cudaMemset(d.ring + (size_t)((pos0 + r) % IK_RING) * ID, 0x7F, ID * 4));
  set_pos(d, pos0, R);
  stage_iq(d, pos0, R);
  run_call(d, pos0, R);
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<float> iqn((size_t)R * IH * ID), sc((size_t)R * BLK_LD);
  std::vector<int> cnt(R), tok((size_t)R * TOK_LD);
  std::vector<__half> o((size_t)R * NH * HD), kb((size_t)BLK_LD * ID);
  VE_CUDA(cudaMemcpy(iqn.data(), d.iqn, iqn.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(sc.data(), d.scores, sc.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(cnt.data(), d.cnt, R * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(tok.data(), d.tok, tok.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(o.data(), d.o16, o.size() * 2, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(kb.data(), d.kblk, kb.size() * 2, cudaMemcpyDeviceToHost));

  // pooled keys written by this call (and everything before): compare with ref
  const int nb_last = (pos0 + R) / BLK;
  double kb_err = 0;
  for (size_t i = 0; i < (size_t)nb_last * ID; i++) kb_err = std::max(kb_err, fabs(__half2float(kb[i]) - H.kblk[i]));
  double iq_err = 0, sc_rel = 0, out_err = 0;
  int sel_mism = 0, rows_sparse = 0;
  double mism_gap = 0;
  for (int r = 0; r < R; r++) {
    const int p = pos0 + r, nvis = p + 1, nb = nvis / BLK;
    double qi[IH * ID];
    iqn_ref(H, p, qi);
    for (int i = 0; i < IH * ID; i++) iq_err = std::max(iq_err, fabs(qi[i] - iqn[(size_t)r * IH * ID + i]));
    std::vector<double> s(nb);
    std::vector<double> sg(nb);
    double smax = 1e-30;
    for (int b = 0; b < nb; b++) {
      double t = 0;
      for (int h = 0; h < IH; h++) {
        double dt = 0;
        for (int i = 0; i < ID; i++) dt += qi[h * ID + i] * H.kblk[(size_t)b * ID + i];
        t += std::max(dt, 0.0);
      }
      s[b] = t / sqrt((double)ID);
      sg[b] = sc[(size_t)r * BLK_LD + b];
      smax = std::max(smax, s[b]);
    }
    if (nb > TOPK)  // scores of dense rows are not computed (idx_score exits while every row has nb <= 512)
      for (int b = 0; b < nb; b++) sc_rel = std::max(sc_rel, fabs(s[b] - sg[b]) / smax);
    // token list
    const int* tl = &tok[(size_t)r * TOK_LD];
    std::vector<int> want;
    if (nb <= TOPK) {
      for (int i = 0; i < nvis; i++) want.push_back(i);
    } else {
      rows_sparse++;
      const std::vector<int> sel_g = topk_ref(sg, TOPK);  // exact: same selection from the GPU's own scores
      for (int b : sel_g) for (int t = 0; t < BLK; t++) want.push_back(b * BLK + t);
      for (int i = nb * BLK; i < nvis; i++) want.push_back(i);
      // vs pure double reference selection
      const std::vector<int> sel_r = topk_ref(s, TOPK);
      std::vector<double> ss = s;
      std::nth_element(ss.begin(), ss.begin() + TOPK - 1, ss.end(), std::greater<double>());
      const double thr = ss[TOPK - 1];
      std::vector<int> diff;
      std::set_symmetric_difference(sel_r.begin(), sel_r.end(), sel_g.begin(), sel_g.end(), std::back_inserter(diff));
      sel_mism += (int)diff.size();
      for (int b : diff) mism_gap = std::max(mism_gap, fabs(s[b] - thr) / thr);
    }
    bool ok = cnt[r] == (int)want.size();
    for (int i = 0; ok && i < cnt[r]; i++) ok = tl[i] == want[i];
    EXPECT(ok, "row %d: token list mismatch (cnt %d want %zu)", r, cnt[r], want.size());
    // attention over the GPU's list (double)
    auto attn = [&](const std::vector<int>& T, double& err) {
      for (int h = 0; h < NH; h++) {
        const int g = h / GQA;
        const float* qh = &q[((size_t)r * NH + h) * HD];
        std::vector<double> lg(T.size());
        double m = -1e300;
        for (size_t j = 0; j < T.size(); j++) {
          const __half* kr = &H.kc[((size_t)T[j] * NKV + g) * HD];
          double t = 0;
          for (int i = 0; i < HD; i++) t += (double)qh[i] * __half2float(kr[i]);
          lg[j] = t / 16.0;
          m = std::max(m, lg[j]);
        }
        double z = 0;
        for (auto& x : lg) { x = exp(x - m); z += x; }
        for (int i = 0; i < HD; i++) {
          double acc = 0;
          for (size_t j = 0; j < T.size(); j++) acc += lg[j] * __half2float(H.vc[((size_t)T[j] * NKV + g) * HD + i]);
          const size_t oi = ((size_t)r * NH + h) * HD + i;
          const double ref = acc / z / (1.0 + exp(-(double)gate[oi]));
          err = std::max(err, fabs(ref - __half2float(o[oi])));
        }
      }
    };
    attn(want, out_err);
  }
  std::printf("  iqn max|err| %.2e  kblk max|err| %.2e  score max rel err (sparse rows) %.2e  sparse rows %d\n", iq_err, kb_err, sc_rel,
              rows_sparse);
  if (rows_sparse)
    std::printf("  selection vs double ref: %d differing block ids (max |score-thr|/thr of those %.2e); vs own scores: exact\n",
                sel_mism, mism_gap);
  std::printf("  output max|err| vs double attention %.2e", out_err);
  std::printf("\n");
  EXPECT(iq_err < 1e-4, "iqn error");
  EXPECT(kb_err < 2e-3, "kblk error");
  EXPECT(sc_rel < 5e-4, "score error");  // f16 kblk: GPU and ref may round 1 ulp apart
  EXPECT(sel_mism == 0 || mism_gap < 1e-4, "selection differs beyond near-ties");
  EXPECT(out_err < 2e-3, "output error");
}

static void test_ties(const Dev& d, int pos0) {
  std::printf("case top-k ties pos0=%d\n", pos0);
  const int R = 4, nb = (pos0 + R) / BLK;
  std::vector<float> s((size_t)R * BLK_LD, 0.f);
  for (int r = 0; r < R; r++)
    for (int b = 0; b < nb; b++) {
      float v;
      if (r == 0) v = (float)((rs = rs * 6364136223846793005ull + 1) >> 61) * 0.25f;  // 8 levels, massive ties
      else if (r == 1) v = (b & 1) ? 0.f : -0.f;                                     // all equal (+-0)
      else if (r == 2) v = ((b * 7919) % 600 == 0) ? 1.f : 0.f;                       // few distinct winners
      else v = (b > nb - 300 || b < 300) ? -1.f : (float)(b % 1000) * 1e-3f;         // winners spread over every thread
      s[(size_t)r * BLK_LD + b] = v;
    }
  VE_CUDA(cudaMemcpy(d.scores, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  set_pos(d, pos0, R);
  idx_topk<<<R, TOPK_THREADS>>>(d.scores, BLK_LD, d.pos, d.cnt, d.tok, TOK_LD);
  std::vector<int> cnt(R), tok((size_t)R * TOK_LD);
  VE_CUDA(cudaMemcpy(cnt.data(), d.cnt, R * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(tok.data(), d.tok, tok.size() * 4, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; r++) {
    const int p = pos0 + r, nbr = (p + 1) / BLK;
    std::vector<double> sd(nbr);
    for (int b = 0; b < nbr; b++) sd[b] = s[(size_t)r * BLK_LD + b];
    std::vector<int> want;
    for (int b : topk_ref(sd, TOPK)) for (int t = 0; t < BLK; t++) want.push_back(b * BLK + t);
    for (int i = nbr * BLK; i <= p; i++) want.push_back(i);
    bool ok = cnt[r] == (int)want.size();
    for (int i = 0; ok && i < cnt[r]; i++) ok = tok[(size_t)r * TOK_LD + i] == want[i];
    EXPECT(ok, "ties row %d mismatch", r);
  }
  std::printf("  done\n");
}

// Kernel time = mean over a CUDA graph of 20 back-to-back launches (as in the model, which runs graphs),
// replayed 5 times, so CPU launch overhead is excluded.
static void timings(const Dev& d) {
  std::printf("\ntimings (us per launch, CUDA graph of 20 launches x 5 replays; GPU may be shared)\n");
  std::printf("  %6s %3s %9s %9s %9s %9s %9s %9s %9s\n", "pos", "R", "idx_prep", "idx_pool", "idx_score", "idx_topk",
              "attn_part", "attn_comb", "all 6");
  cudaStream_t ts;
  VE_CUDA(cudaStreamCreateWithFlags(&ts, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  VE_CUDA(cudaEventCreate(&e0));
  VE_CUDA(cudaEventCreate(&e1));
  for (int pos0 : {2000, 8000, 30000, 100000, 262000})
    for (int R : {1, 8}) {
      if (pos0 + R > MAX_POS) continue;
      set_pos(d, pos0, R);
      stage_iq(d, pos0, R);
      run_call(d, pos0, R);
      VE_CUDA(cudaDeviceSynchronize());
      const float* iq = d.iq;
      auto tm = [&](auto f) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        VE_CUDA(cudaStreamBeginCapture(ts, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 20; i++) f();
        VE_CUDA(cudaStreamEndCapture(ts, &g));
        VE_CUDA(cudaGraphInstantiate(&ge, g, 0));
        VE_CUDA(cudaGraphLaunch(ge, ts));
        VE_CUDA(cudaEventRecord(e0, ts));
        for (int i = 0; i < 5; i++) VE_CUDA(cudaGraphLaunch(ge, ts));
        VE_CUDA(cudaEventRecord(e1, ts));
        VE_CUDA(cudaEventSynchronize(e1));
        float ms;
        VE_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        VE_CUDA(cudaGraphExecDestroy(ge));
        VE_CUDA(cudaGraphDestroy(g));
        return ms * 1000.f / 100;
      };
      float t[7];
      t[0] = tm([&] { idx_prep<<<dim3(IH + 1, R), ID, 0, ts>>>(iq, IQK, d.qln, d.pos, d.inv, EPS, d.iqn, d.ring, 0); });
      t[1] = tm([&] { idx_pool<<<R, ID, 0, ts>>>(d.ring, 0, d.kln, d.pos, d.inv, EPS, d.kblk, 0); });
      t[2] = tm([&] { idx_score<<<BLK_LD / SCORE_CHUNK, 256, 0, ts>>>(d.iqn, d.kblk, 0, d.pos, R, d.scores, BLK_LD, nullptr); });
      t[3] = tm([&] { idx_topk<<<R, TOPK_THREADS, 0, ts>>>(d.scores, BLK_LD, d.pos, d.cnt, d.tok, TOK_LD); });
      t[4] = tm([&] { attn_sparse_part<<<dim3(R, ATT_NSPLIT, NKV), 256, ATT_SMEM, ts>>>(d.q, d.kc, d.vc, 0, d.pos, d.cnt, d.tok, TOK_LD, d.part, NH); });
      t[5] = tm([&] { attn_sparse_combine<<<dim3(NH, R), 256, 0, ts>>>(d.part, d.gate, d.cnt, d.o16, NH); });
      t[6] = tm([&] { run_call(d, pos0, R, ts); });
      std::printf("  %6d %3d %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n", pos0, R, t[0], t[1], t[2], t[3], t[4], t[5],
                  t[6]);
    }
}

int main(int argc, char** argv) {
  bool quick = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--quick")) quick = true;
    else if (!strcmp(argv[i], "--max-pos") && i + 1 < argc) MAX_POS = std::atoi(argv[++i]);
  }
  VE_CHECK(MAX_POS >= 32768 && MAX_POS % 256 == 0, "--max-pos: a multiple of 256, >= 32768");
  BLK_LD = MAX_POS / BLK;
  std::printf("MAX_POS %d (%d blocks)\n", MAX_POS, BLK_LD);
  Host H;
  H.kc.resize((size_t)MAX_POS * NKV * HD);
  H.vc.resize(H.kc.size());
  for (auto& x : H.kc) x = __float2half(frand());
  for (auto& x : H.vc) x = __float2half(frand());
  H.qln.resize(ID); H.kln.resize(ID);
  for (auto& x : H.qln) x = 0.1f * frand();
  for (auto& x : H.kln) x = 0.1f * frand();
  for (int i = 0; i < 32; i++) H.inv.push_back((float)(1.0 / pow((double)THETA, 2.0 * i / 64.0)));
  H.kblk.resize((size_t)BLK_LD * ID);
  for (int b = 0; b < BLK_LD; b++) pool_ref(H, b);
  std::vector<float> q((size_t)MAXR * NH * HD), gate(q.size());
  for (auto& x : q) x = 2.f * frand();
  for (auto& x : gate) x = frand();

  Dev d;
  VE_CUDA(cudaMalloc(&d.iq, (size_t)STAGE * IQK * 4));
  VE_CUDA(cudaMalloc(&d.qln, ID * 4));
  VE_CUDA(cudaMalloc(&d.inv, 32 * 4));
  {
    float inv[32];
    rope_inv_freq(THETA, inv);
    for (int i = 0; i < 32; i++) VE_CHECK(inv[i] == H.inv[i], "inv_freq");
    VE_CUDA(cudaMemcpy(d.inv, inv, 32 * 4, cudaMemcpyHostToDevice));
  }
  VE_CUDA(cudaMalloc(&d.kln, ID * 4));
  VE_CUDA(cudaMalloc(&d.iqn, (size_t)MAXR * IH * ID * 4));
  VE_CUDA(cudaMalloc(&d.ring, (size_t)IK_RING * ID * 4));
  VE_CUDA(cudaMalloc(&d.scores, (size_t)MAXR * BLK_LD * 4));
  VE_CUDA(cudaMalloc(&d.part, part_floats(MAXR) * 4));
  VE_CUDA(cudaMalloc(&d.q, q.size() * 4));
  VE_CUDA(cudaMalloc(&d.gate, gate.size() * 4));
  VE_CUDA(cudaMalloc(&d.kblk, (size_t)BLK_LD * ID * 2));
  VE_CUDA(cudaMalloc(&d.kc, H.kc.size() * 2));
  VE_CUDA(cudaMalloc(&d.vc, H.vc.size() * 2));
  VE_CUDA(cudaMalloc(&d.o16, q.size() * 2));
  VE_CUDA(cudaMalloc(&d.o16d, q.size() * 2));
  VE_CUDA(cudaMalloc(&d.pos, 3 * (size_t)STEP_MR * 4));   // pos | slot (0) | segment start (kernels/seq.cuh)
  VE_CUDA(cudaMemset(d.pos, 0, 3 * (size_t)STEP_MR * 4));
  VE_CUDA(cudaMalloc(&d.cnt, MAXR * 4));
  VE_CUDA(cudaMalloc(&d.tok, (size_t)MAXR * TOK_LD * 4));
  VE_CUDA(cudaMemcpy(d.qln, H.qln.data(), ID * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d.kln, H.kln.data(), ID * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d.gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d.kc, H.kc.data(), H.kc.size() * 2, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d.vc, H.vc.data(), H.vc.size() * 2, cudaMemcpyHostToDevice));


  // (a) dense-equivalent, (c) R = 1, 8, 64, boundary rows crossing nb = 512 -> 513 (p = 2051)
  test_case(H, d, q, gate, 1001, 1);
  test_case(H, d, q, gate, 1001, 8);
  test_case(H, d, q, gate, 1002, 64);
  test_case(H, d, q, gate, 2045, 8);
  // (b) long context
  test_case(H, d, q, gate, 5001, 1);
  test_case(H, d, q, gate, 5001, 8);
  if (!quick) test_case(H, d, q, gate, 4999, 64);
  test_case(H, d, q, gate, 30002, 1);
  test_case(H, d, q, gate, 30001, 8);
  if (MAX_POS > 32768) {   // (e) beyond the register-resident top-k (nb > 8192)
    test_case(H, d, q, gate, 32765, 8);    // rows on both sides of nb = 8192 -> 8193
    test_case(H, d, q, gate, 40001, 8);
    test_case(H, d, q, gate, 100002, 1);
    if (!quick) test_case(H, d, q, gate, 99999, 64);
    test_case(H, d, q, gate, MAX_POS - 8, 8);   // the last row sees every position
  }
  build_history(d, MAX_POS);
  test_ties(d, 20000);
  if (MAX_POS > 32768) { test_ties(d, 100000); test_ties(d, MAX_POS - 4); }
  VE_CUDA(cudaDeviceSynchronize());
  timings(d);
  std::printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
  return g_fail ? 1 : 0;
}
