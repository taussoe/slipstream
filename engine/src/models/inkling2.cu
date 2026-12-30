#include "models/inkling2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>

#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/f16w_gemm.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/inkling2_ops.cuh"
#include "kernels/moe_grouped.cuh"
#include "kernels/ops.cuh"
#include "models/pfile.cuh"

namespace ve {

constexpr int MR = STEP_MR;
static_assert(Inkling2::MAX_ROWS <= STEP_MR, "step row arrays");
constexpr int IN_INTS = STEP_ROW_ARRAYS * MR + 2 * CTL_INTS;
constexpr int IN_CTL = STEP_ROW_ARRAYS * MR;

static int pad_dec(int n) {
  if (n <= Inkling2::MAX_R) return n;
  for (int r : {20, 24, 28, 32, 36, 40, 48, 56, 64})
    if (n <= r) return r;
  return n;
}

static void* dalloc(Arena& a, size_t bytes) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemset(p, 0, bytes));
  return p;
}

static size_t mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  size_t v = 0;
  while (f >> k >> v) {
    if (k == "MemAvailable:") return v * 1024;
    f.ignore(256, '\n');
  }
  return 0;
}

template <class F>
static void dispatch_rows(int R, F&& fn) {
  switch (R) {
    case 1: fn(std::integral_constant<int, 1>{}); return;
    case 2: fn(std::integral_constant<int, 2>{}); return;
    case 3: fn(std::integral_constant<int, 3>{}); return;
    case 4: fn(std::integral_constant<int, 4>{}); return;
    case 5: fn(std::integral_constant<int, 5>{}); return;
    case 6: fn(std::integral_constant<int, 6>{}); return;
    case 7: fn(std::integral_constant<int, 7>{}); return;
    case 8: fn(std::integral_constant<int, 8>{}); return;
    case 9: fn(std::integral_constant<int, 9>{}); return;
    case 10: fn(std::integral_constant<int, 10>{}); return;
    case 11: fn(std::integral_constant<int, 11>{}); return;
    case 12: fn(std::integral_constant<int, 12>{}); return;
    case 13: fn(std::integral_constant<int, 13>{}); return;
    case 14: fn(std::integral_constant<int, 14>{}); return;
    case 15: fn(std::integral_constant<int, 15>{}); return;
    case 16: fn(std::integral_constant<int, 16>{}); return;
    case 20: fn(std::integral_constant<int, 20>{}); return;
    case 24: fn(std::integral_constant<int, 24>{}); return;
    case 28: fn(std::integral_constant<int, 28>{}); return;
    case 32: fn(std::integral_constant<int, 32>{}); return;
    case 36: fn(std::integral_constant<int, 36>{}); return;
    case 40: fn(std::integral_constant<int, 40>{}); return;
    case 48: fn(std::integral_constant<int, 48>{}); return;
    case 56: fn(std::integral_constant<int, 56>{}); return;
    case 64: fn(std::integral_constant<int, 64>{}); return;
    case 128: fn(std::integral_constant<int, 128>{}); return;
    case 256: fn(std::integral_constant<int, 256>{}); return;
    case 512: fn(std::integral_constant<int, 512>{}); return;
    case 1024: fn(std::integral_constant<int, 1024>{}); return;
    case 2048: fn(std::integral_constant<int, 2048>{}); return;
    default: VE_CHECK(false, "inkling2: unsupported padded row count %d", R);
  }
}

Inkling2::F16W Inkling2::pack_f16w(const std::string& name, int n, int k) {
  VE_CHECK(n % 64 == 0 && k % 64 == 0, "pack_f16w %s: (%d, %d) not multiple of 64", name.c_str(), n, k);
  const __nv_bfloat16* src = vb_.dev<__nv_bfloat16>(name);
  VE_CUDA(cudaMemsetAsync(d_pack_aux_, 0, 8, st_));
  const size_t nel = (size_t)n * k;
  f16w::absmax<<<std::min((nel + 255) / 256, (size_t)1024), 256, 0, st_>>>(src, nel, d_pack_aux_);
  unsigned amax_bits = 0;
  VE_CUDA(cudaMemcpyAsync(&amax_bits, d_pack_aux_, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  float amax = 0.f;
  std::memcpy(&amax, &amax_bits, 4);
  int e = amax > 0.f ? (int)std::floor(std::log2(32768.0 / (double)amax)) : 0;
  e = std::max(-14, std::min(14, e));
  const float scale = std::ldexp(1.f, e);
  const float oscale = std::ldexp(1.f, -e);

  __half* dst = static_cast<__half*>(arena_.alloc(nel * sizeof(__half)));
  const size_t nthr = (size_t)(n / 16) * (k / 16) * 32;
  f16w::pack<<<(nthr + 255) / 256, 256, 0, st_>>>(src, n, k, scale, dst, d_pack_aux_ + 1, 0);
  return F16W{dst, oscale, n, k};
}

Mx8Matrix Inkling2::pack_mx8(const std::string& name, int n, int k) {
  VE_CHECK(n % 16 == 0 && k % 128 == 0, "pack_mx8 %s: (%d, %d) invalid", name.c_str(), n, k);
  const __nv_bfloat16* src = vb_.dev<__nv_bfloat16>(name);
  const size_t nel = (size_t)n * k;
  uint8_t* w = static_cast<uint8_t*>(arena_.alloc(nel));
  uint8_t* s = static_cast<uint8_t*>(arena_.alloc(nel / 32));
  const size_t ntiles = (size_t)(n / 16) * (k / 32);
  ink2::quant_pack_mx8_bf16<<<(ntiles + 3) / 4, 128, 0, st_>>>(src, n, k, w, s);
  return Mx8Matrix{w, s, n, k};
}

Fp4Matrix Inkling2::pack_fp4(const std::string& name, int n, int k) {
  VE_CHECK(n % 16 == 0 && k % 64 == 0, "pack_fp4 %s: (%d, %d) invalid", name.c_str(), n, k);
  const __nv_bfloat16* src = vb_.dev<__nv_bfloat16>(name);
  const size_t nel = (size_t)n * k;
  VE_CUDA(cudaMemsetAsync(d_pack_aux_, 0, 4, st_));
  f16w::absmax<<<std::min((nel + 255) / 256, (size_t)1024), 256, 0, st_>>>(src, nel, d_pack_aux_);
  uint8_t* wq = static_cast<uint8_t*>(arena_.alloc(nel / 2));
  uint8_t* sq = static_cast<uint8_t*>(arena_.alloc(nel / 16));
  ink2::quant_pack_fp4_bf16<<<dim3(k / 64, n / 16), 64, 0, st_>>>(src, k, d_pack_aux_, wq, sq);
  unsigned amax_bits = 0;
  VE_CUDA(cudaMemcpyAsync(&amax_bits, d_pack_aux_, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  float amax = 0.f;
  std::memcpy(&amax, &amax_bits, 4);
  const float s2 = amax > 0.f ? amax / (6.f * 448.f) : 1.f / (6.f * 448.f);
  return Fp4Matrix{wq, sq, s2, n, k};
}

Inkling2::DenseMat Inkling2::pack_dense(const std::string& name, int n, int k, int kind) {
  DenseMat m{};
  m.kind = kind;
  if (kind == DENSE_FP4) {
    m.fp4 = pack_fp4(name, n, k);
    if (n <= 8192) {
      const size_t ntiles = (size_t)(n / 16) * (k / 64);
      uint8_t* wnat = static_cast<uint8_t*>(arena_.alloc(ntiles * 512));
      fp4_a4::repack_frag_to_native<<<(unsigned)ntiles, 256, 0, st_>>>(m.fp4.w, wnat, ntiles);
      m.fp4_nat = Fp4Matrix{wnat, m.fp4.s, m.fp4.scale2, n, k};
    }
  } else if (kind == DENSE_MX8) {
    m.mx8 = pack_mx8(name, n, k);
  } else {
    m.f16 = pack_f16w(name, n, k);
  }
  return m;
}

Inkling2::Inkling2(const std::string& dir, double arena_gb, Comm* comm)
    : arena_((size_t)(arena_gb * 1e9)), vb_(dir, arena_, loader_, {}), st_(nullptr) {
  (void)comm;
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  const Json& c = vb_.config();

  VE_CHECK(c["hidden_size"].as_int() == ink2::D, "hidden_size must be %d", ink2::D);
  VE_CHECK(c["num_attention_heads"].as_int() == ink2::NH, "num_attention_heads must be %d", ink2::NH);
  VE_CHECK(c["num_key_value_heads"].as_int() == ink2::NKV, "num_key_value_heads must be %d", ink2::NKV);
  VE_CHECK(c["head_dim"].as_int() == ink2::HD, "head_dim must be %d", ink2::HD);
  VE_CHECK(c["n_routed_experts"].as_int() == ink2::NE, "n_routed_experts must be %d", ink2::NE);
  VE_CHECK(c["intermediate_size"].as_int() == ink2::INTER, "intermediate_size must be %d", ink2::INTER);
  nL_ = (int)c["num_hidden_layers"].as_int();
  VE_CHECK(nL_ == ink2::N_PHYS, "num_hidden_layers must be %d", ink2::N_PHYS);
  unpadded_vocab_ = (int)c["unpadded_vocab_size"].as_int();
  padded_vocab_ = c.has("padded_vocab_size") ? (int)c["padded_vocab_size"].as_int() : ink2::PADDED_VOCAB;
  VE_CHECK(unpadded_vocab_ == ink2::UNPADDED_VOCAB && padded_vocab_ == ink2::PADDED_VOCAB, "vocab mismatch %d/%d",
           unpadded_vocab_, padded_vocab_);

  if (const char* e = std::getenv("VE_MAX_ROWS")) mr_ = std::min(MAX_ROWS, std::atoi(e));
  VE_CHECK(mr_ >= 64 && mr_ <= MAX_ROWS && (mr_ & (mr_ - 1)) == 0, "VE_MAX_ROWS=%d", mr_);

  std::set<int> local_set;
  for (size_t i = 0; i < c["local_layer_ids"].size(); i++) local_set.insert((int)c["local_layer_ids"][i].as_int());

  if (const char* e = std::getenv("VE_INK2_FP8")) fp8_mode_ = std::atoi(e);
  if (const char* e = std::getenv("VE_INK2_FP4")) fp4_mode_ = std::atoi(e);
  if (const char* e = std::getenv("VE_INK2_A4_MOE")) use_a4_moe_ = (std::atoi(e) != 0);
  use_fp8_dense_ = (fp8_mode_ != 0);
  VE_CUDA(cudaMalloc(&d_pack_aux_, 8));

  // Top-level tensors
  embed_ = vb_.dev<__nv_bfloat16>("embed.weight");
  embed_norm_ = vb_.dev<float>("embed_norm.weight");
  final_norm_ = vb_.dev<float>("norm.weight");
  output_query_ = vb_.dev<float>("attn_res.output_query");
  msg_queries_ = vb_.dev<float>("msg_queries");
  const int head_kind = (fp4_mode_ == 1 || fp4_mode_ == 2) ? DENSE_FP4
                        : ((fp8_mode_ == 1 || fp8_mode_ == 3) ? DENSE_MX8 : DENSE_F16);
  unembed_ = pack_dense("unembed.weight", padded_vocab_, ink2::D, head_kind);

  // Per-layer weights
  layers_.resize(nL_);
  for (int l = 0; l < nL_; l++) {
    Layer& y = layers_[l];
    const std::string p = "L." + std::to_string(l) + ".";
    y.is_swa = local_set.count(l) != 0;
    y.is_loop = (l >= ink2::CORE_START && l < ink2::CORE_END);
    y.is_boundary = (l % 6 == 0);
    if (l > 0) y.attn_query = vb_.dev<float>(p + "attn_query");
    y.mlp_query = vb_.dev<float>(p + "mlp_query");
    if (y.is_swa) {
      y.attn_norm = vb_.dev<float>(p + "attn_norm");
    } else {
      y.q_input_norm = vb_.dev<float>(p + "q_input_norm");
      y.k_input_norm = vb_.dev<float>(p + "k_input_norm");
      y.v_input_norm = vb_.dev<float>(p + "v_input_norm");
    }
    y.mlp_norm = vb_.dev<float>(p + "mlp_norm");

    const int l_kind = (fp4_mode_ == 1) ? DENSE_FP4 : ((fp8_mode_ == 1 || fp8_mode_ == 2) ? DENSE_MX8 : DENSE_F16);
    y.qgr = pack_dense(p + "qgr.weight", ink2::NH * ink2::HD * 2 + ink2::NH * ink2::D_REL, ink2::D, l_kind);
    y.wk = pack_dense(p + "wk.weight", ink2::NKV * ink2::HD, ink2::D, l_kind);
    y.wv = pack_dense(p + "wv.weight", ink2::NKV * ink2::HD, ink2::D, l_kind);
    y.wo = pack_dense(p + "wo.weight", ink2::D, ink2::NH * ink2::HD, l_kind);

    y.q_l2_scale = vb_.dev<float>(p + "q_l2_scale");
    y.rel_l2_scale = vb_.dev<float>(p + "rel_l2_scale");
    y.rel_proj = vb_.dev<float>(p + "rel_proj");
    y.sink_proj = vb_.dev<float>(p + "sink_proj");

    y.attn_sconv = vb_.dev<float>(p + "attn_sconv");
    y.mlp_sconv = vb_.dev<float>(p + "mlp_sconv");
    if (y.is_swa) {
      y.k_sconv = vb_.dev<float>(p + "k_sconv");
      y.v_sconv = vb_.dev<float>(p + "v_sconv");
    } else {
      y.k_sconv = vb_.dev<float>(p + "k_sconv_static");
      y.v_sconv = vb_.dev<float>(p + "v_sconv_static");
      y.k_sconv_proj = vb_.dev<float>(p + "k_sconv_proj");
      y.v_sconv_proj = vb_.dev<float>(p + "v_sconv_proj");
    }

    if (y.is_loop) {
      const char* cn[4] = {"attn", "k", "v", "mlp"};
      for (int i = 0; i < 4; i++) {
        const std::string cp = p + "ctrl." + cn[i] + ".";
        y.ctrl[i].down = pack_f16w(cp + "down", ink2::GATE_RANK, 2 * ink2::D);
        y.ctrl[i].forget = vb_.dev<float>(cp + "forget");
        y.ctrl[i].gain = vb_.dev<float>(cp + "gain");
      }
    }

    y.router_w = vb_.dev<float>(p + "router.weight");
    y.router_b = vb_.dev<float>(p + "router.bias");

    if (vb_.has(p + "exp.w13.w")) {
      y.exp_mx8 = false;
      const uint8_t* w13_base = vb_.dev<uint8_t>(p + "exp.w13.w");
      const uint8_t* s13_base = vb_.dev<uint8_t>(p + "exp.w13.s");
      const float* s2_13_dev = vb_.dev<float>(p + "exp.w13.s2");
      const uint8_t* w2_base = vb_.dev<uint8_t>(p + "exp.w2.w");
      const uint8_t* s2_base = vb_.dev<uint8_t>(p + "exp.w2.s");
      const float* s2_2_dev = vb_.dev<float>(p + "exp.w2.s2");

      std::vector<float> s2_13(ink2::NE), s2_2(ink2::NE);
      VE_CUDA(cudaMemcpy(s2_13.data(), s2_13_dev, ink2::NE * 4, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(s2_2.data(), s2_2_dev, ink2::NE * 4, cudaMemcpyDeviceToHost));

      const size_t w13_eb = (size_t)2 * ink2::INTER * ink2::D / 2;
      const size_t s13_eb = (size_t)2 * ink2::INTER * ink2::D / 16;
      const size_t w2_eb = (size_t)ink2::D * ink2::INTER / 2;
      const size_t s2_eb = (size_t)ink2::D * ink2::INTER / 16;

      std::vector<Fp4Matrix> m13(ink2::NE), m2(ink2::NE);
      for (int e = 0; e < ink2::NE; e++) {
        m13[e] = {w13_base + e * w13_eb, s13_base + e * s13_eb, s2_13[e], 2 * ink2::INTER, ink2::D};
        m2[e] = {w2_base + e * w2_eb, s2_base + e * s2_eb, s2_2[e], ink2::D, ink2::INTER};
      }
      auto* d13 = static_cast<Fp4Matrix*>(arena_.alloc(ink2::NE * sizeof(Fp4Matrix)));
      auto* d2 = static_cast<Fp4Matrix*>(arena_.alloc(ink2::NE * sizeof(Fp4Matrix)));
      VE_CUDA(cudaMemcpy(d13, m13.data(), ink2::NE * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(d2, m2.data(), ink2::NE * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
      y.exp_nv4_w13 = d13;
      y.exp_nv4_w2 = d2;
    } else {
      y.exp_mx8 = true;
      const uint8_t* w13_base = vb_.dev<uint8_t>(p + "exp8.w13.w");
      const uint8_t* s13_base = vb_.dev<uint8_t>(p + "exp8.w13.s");
      const uint8_t* w2_base = vb_.dev<uint8_t>(p + "exp8.w2.w");
      const uint8_t* s2_base = vb_.dev<uint8_t>(p + "exp8.w2.s");
      const size_t w13_eb = (size_t)2 * ink2::INTER * ink2::D;
      const size_t s13_eb = (size_t)2 * ink2::INTER * (ink2::D / 32);
      const size_t w2_eb = (size_t)ink2::D * ink2::INTER;
      const size_t s2_eb = (size_t)ink2::D * (ink2::INTER / 32);

      std::vector<Mx8Matrix> m13(ink2::NE), m2(ink2::NE);
      for (int e = 0; e < ink2::NE; e++) {
        m13[e] = {w13_base + e * w13_eb, s13_base + e * s13_eb, 2 * ink2::INTER, ink2::D};
        m2[e] = {w2_base + e * w2_eb, s2_base + e * s2_eb, ink2::D, ink2::INTER};
      }
      auto* d13 = static_cast<Mx8Matrix*>(arena_.alloc(ink2::NE * sizeof(Mx8Matrix)));
      auto* d2 = static_cast<Mx8Matrix*>(arena_.alloc(ink2::NE * sizeof(Mx8Matrix)));
      VE_CUDA(cudaMemcpy(d13, m13.data(), ink2::NE * sizeof(Mx8Matrix), cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(d2, m2.data(), ink2::NE * sizeof(Mx8Matrix), cudaMemcpyHostToDevice));
      y.exp_mx8_w13 = d13;
      y.exp_mx8_w2 = d2;
    }
  }

  // Build 48-visit schedule: prelude (0..5), loop p0 (6..17), loop p1 (6..17), loop p2 (6..17), coda (18..23)
  int vi = 0;
  auto add_visit = [&](int ip, int pass) {
    Visit& v = visits_[vi++];
    v.phys = ip;
    v.pass = pass;
    v.is_swa = layers_[ip].is_swa;
    v.kv_idx = v.is_swa ? n_swa_visits_++ : n_full_visits_++;
  };
  for (int l = 0; l < ink2::CORE_START; l++) add_visit(l, 0);
  for (int p = 0; p < ink2::N_PASSES; p++)
    for (int l = ink2::CORE_START; l < ink2::CORE_END; l++) add_visit(l, p);
  for (int l = ink2::CORE_END; l < nL_; l++) add_visit(l, 0);
  VE_CHECK(vi == ink2::N_VISITS && n_swa_visits_ == ink2::N_SWA_VISITS && n_full_visits_ == ink2::N_FULL_VISITS,
           "visit counts %d/%d/%d", vi, n_swa_visits_, n_full_visits_);

  // Slots & KV cache sizing
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::atoi(e);
  VE_CHECK(nslots_ >= 1 && nslots_ <= MAX_SEQ_SLOTS, "VE_SLOTS=%d", nslots_);
  const int nal = nslots_ + 1;  // +1 pad slot for batched decode
  cur_R_.assign(nal, 0);
  slot_pos0_.assign(nal, 0);
  slot_end_.assign(nal, 0);

  // SWA KV caches (fixed SWA_RING=2048 per slot regardless of max_pos!)
  swa_kv_sl_ = (size_t)ink2::SWA_RING * ink2::NKV * ink2::HD;
  const size_t swa_bytes = (size_t)n_swa_visits_ * nal * swa_kv_sl_ * sizeof(__half);
  swa_kc_ = static_cast<__half*>(dalloc(arena_, swa_bytes));
  swa_vc_ = static_cast<__half*>(dalloc(arena_, swa_bytes));

  // SConv ring & staging state across all 48 visits
  sconv_visit_ring_ = (size_t)nal * ink2::CONV_PAST * ink2::SCONV_TOT;
  sconv_visit_stage_ = (size_t)nal * (MAX_R + ink2::CONV_PAST) * ink2::SCONV_TOT;
  sconv_ring_ = static_cast<float*>(dalloc(arena_, (size_t)ink2::N_VISITS * sconv_visit_ring_ * 4));
  sconv_stage_ = static_cast<float*>(dalloc(arena_, (size_t)ink2::N_VISITS * sconv_visit_stage_ * 4));

  // Scratch buffers
  const size_t rD = (size_t)mr_ * ink2::D;
  cur_ = static_cast<float*>(dalloc(arena_, rD * 4));
  res_ = static_cast<float*>(dalloc(arena_, rD * 4));
  pre_cur_ = static_cast<float*>(dalloc(arena_, rD * 4));
  prev_b2_ = static_cast<float*>(dalloc(arena_, rD * 4));
  prev_cur_ = static_cast<float*>(dalloc(arena_, rD * 4));
  for (int i = 0; i < 4; i++) blk_[i] = static_cast<float*>(dalloc(arena_, rD * 4));
  mix_out_ = static_cast<float*>(dalloc(arena_, 4 * rD * 4));
  msg_out_ = static_cast<float*>(dalloc(arena_, 4 * rD * 4));
  gated_ = static_cast<float*>(dalloc(arena_, 3 * rD * 4));
  ctrl_z_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::GATE_RANK * 4));
  ctrl_z_part_ = static_cast<float*>(dalloc(arena_, (size_t)8 * ink2::CTRL_KSPLIT * ink2::GATE_RANK * 4));

  const size_t qgr_w = (size_t)ink2::NH * ink2::HD * 2 + ink2::NH * ink2::D_REL;
  qgr_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * qgr_w * 4));
  q_prep_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NH * ink2::HD * 4));
  r_prep_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NH * ink2::D_REL * 4));
  rel_logits_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NH * ink2::REL_EXT * 4));
  sinks_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NH * 4));
  k_raw_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NKV * ink2::HD * 4));
  v_raw_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NKV * ink2::HD * 4));
  k_conv_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NKV * ink2::HD * 4));
  v_conv_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NKV * ink2::HD * 4));
  dyn_w_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NKV * ink2::KCONV * 4));
  att_part_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * FULL_NSPLIT * ink2::NH * ink2::ATT_PART * 4));
  ao_raw_ = static_cast<float*>(dalloc(arena_, rD * 4));
  ao_conv_ = static_cast<float*>(dalloc(arena_, rD * 4));
  mlp_in32_ = static_cast<float*>(dalloc(arena_, rD * 4));
  router_logits_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * ink2::NE * 4));
  const size_t max_pairs = (size_t)mr_ * ink2::TOPK;
  moe_ypair_ = static_cast<float*>(dalloc(arena_, max_pairs * ink2::D * 4));
  moe_out_ = static_cast<float*>(dalloc(arena_, rD * 4));
  mlp_conv_ = static_cast<float*>(dalloc(arena_, rD * 4));
  logits_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * padded_vocab_ * 4));

  x16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * ink2::D * 2));
  ve::l2::pin_stream(st_, x16_, 16ull << 20, "inkling2");
  xcat16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * 2 * ink2::D * 2));
  att_h16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * ink2::NH * ink2::HD * 2));
  moe_hpair_ = static_cast<__half*>(dalloc(arena_, max_pairs * ink2::INTER * 2));
  x16_last_ = static_cast<__half*>(dalloc(arena_, (size_t)ink2::D * 2));

  // MXFP8 activation quantization scratch (covers dense, MoE, and batched MTP layers)
  const size_t mx8_el = std::max({(size_t)mr_ * ink2::NH * ink2::HD, max_pairs * ink2::INTER,
                                  (size_t)8 * ink2::MTP_BLOCK * ink2::MTP_INTER});
  xq8_ = static_cast<uint8_t*>(dalloc(arena_, mx8_el));
  xs8_ = static_cast<uint8_t*>(dalloc(arena_, mx8_el / 32));

  // Native W4A4 activation quantization scratch (for 497 TFLOPS Blackwell MoE & dense prefill)
  const size_t a4_q_bytes = std::max((size_t)mr_ * (ink2::NH * ink2::HD / 2), max_pairs * (ink2::INTER / 2));
  const size_t a4_qs_bytes = std::max((size_t)mr_ * fp4_a4::qs_ld(ink2::NH * ink2::HD),
                                      max_pairs * fp4_a4::qs_ld(ink2::INTER));
  const size_t a4_s2_el = std::max((size_t)mr_, max_pairs);
  a4_q_ = static_cast<uint8_t*>(dalloc(arena_, a4_q_bytes));
  a4_qs_ = static_cast<uint8_t*>(dalloc(arena_, a4_qs_bytes));
  a4_s2_ = static_cast<float*>(dalloc(arena_, a4_s2_el * 4));

  pair_expert_ = static_cast<int*>(dalloc(arena_, max_pairs * 4));
  pair_w_ = static_cast<float*>(dalloc(arena_, max_pairs * 4));
  n_groups_ = static_cast<int*>(dalloc(arena_, 4));
  const int max_groups = ink2::NE + (int)max_pairs;
  group_expert_ = static_cast<int*>(dalloc(arena_, (size_t)max_groups * 4));
  group_off_ = static_cast<int*>(dalloc(arena_, (size_t)max_groups * 4));
  group_cnt_ = static_cast<int*>(dalloc(arena_, (size_t)max_groups * 4));
  pair_list_ = static_cast<int*>(dalloc(arena_, max_pairs * 4));

  argmax_dev_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4));
  pick_pos_dev_ = static_cast<int*>(dalloc(arena_, 4));
  cand_local_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4 + 4096));
  rs_dev_ = static_cast<ops::RowSample*>(dalloc(arena_, MAX_DEC * sizeof(ops::RowSample)));
  in_dev_ = static_cast<int*>(dalloc(arena_, IN_INTS * 4));
  VE_CUDA(cudaMallocHost(&in_host_, IN_INTS * 4));
  std::fill(in_host_, in_host_ + IN_INTS, 0);

  // Prefix cache snapshots (tiny: 48 * 3 * 6656 floats = 3.83 MB + logits 0.8 MB + frnn 9 KB)
  nsnap_ = 2 * nslots_;
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::atoi(e);
  snap_ring_floats_ = (size_t)ink2::N_VISITS * ink2::CONV_PAST * ink2::SCONV_TOT;
  snap_sz_ = snap_ring_floats_ + padded_vocab_ + ink2::D;
  if (nsnap_ > 0) snaps_ = static_cast<float*>(dalloc(arena_, (size_t)nsnap_ * snap_sz_ * 4));
  snap_slot_.assign(nsnap_, -1);
  snap_n_.assign(nsnap_, 0);

  // Check if MTP drafter weights exist (reserves extra 1 full KV layer per slot)
  has_mtp_ = vb_.has("mtp.fuse_alpha") && !std::getenv("VE_NO_MTP");
  const int total_full_kv = n_full_visits_ + (has_mtp_ ? 1 : 0);

  // Size full-attention KV cache from VE_MAX_POS or remaining arena/memory
  // 8 (+1 MTP) full visits x 2 (K+V) x 8 heads x 128 dim x 2 B
  const size_t per_pos_slot = (size_t)total_full_kv * 2 * ink2::NKV * ink2::HD * sizeof(__half);
  if (const char* e = std::getenv("VE_MAX_POS")) {
    max_pos_ = std::atoi(e);
  } else {
    const size_t arena_rem = arena_.cap() > arena_.used() ? arena_.cap() - arena_.used() : 0;
    const size_t sys_av = mem_available();
    const size_t budget = std::min(arena_rem, sys_av > (size_t)12e9 ? sys_av - (size_t)12e9 : arena_rem);
    max_pos_ = (int)std::min((size_t)262144, (budget * 80 / 100) / ((size_t)nal * per_pos_slot));
    max_pos_ = (max_pos_ / 1024) * 1024;
  }
  VE_CHECK(max_pos_ >= 1024, "max_pos %d too small (arena_rem=%.2f GB)", max_pos_,
           (arena_.cap() - arena_.used()) / 1e9);
  full_kv_sl_ = (size_t)max_pos_ * ink2::NKV * ink2::HD;
  const size_t full_bytes = (size_t)total_full_kv * nal * full_kv_sl_ * sizeof(__half);
  if (arena_.used() + 2 * full_bytes + (has_mtp_ ? (size_t)1200e6 : 0) > arena_.cap()) {
    const size_t avail = arena_.cap() > arena_.used() + (has_mtp_ ? (size_t)1200e6 : 0)
                             ? arena_.cap() - arena_.used() - (has_mtp_ ? (size_t)1200e6 : 0)
                             : 0;
    max_pos_ = (int)((avail * 90 / 100) / ((size_t)nal * per_pos_slot));
    max_pos_ = (max_pos_ / 1024) * 1024;
    full_kv_sl_ = (size_t)max_pos_ * ink2::NKV * ink2::HD;
  }
  const size_t final_full_bytes = (size_t)n_full_visits_ * nal * full_kv_sl_ * sizeof(__half);
  full_kc_ = static_cast<__half*>(dalloc(arena_, final_full_bytes));
  full_vc_ = static_cast<__half*>(dalloc(arena_, final_full_bytes));

  if (has_mtp_) mtp_init();
  VE_CUDA(cudaStreamSynchronize(st_));
  if (d_pack_aux_) { VE_CUDA(cudaFree(d_pack_aux_)); d_pack_aux_ = nullptr; }

  // Set shared memory attributes for dynamic-smem kernels
  VE_CUDA(cudaFuncSetAttribute(ink2::ink2_attn_part<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::ink2_attn_part<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(f16w::gemm_tile2<64, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)f16w::T2_SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<7>()));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<8>()));
  VE_CUDA(cudaFuncSetAttribute(ink2::nv4_moe_grouped_gate_up_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  VE_CUDA(cudaFuncSetAttribute(moe::grouped_down_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  fp4_a4::set_gemm_attrs();
  VE_CUDA(cudaFuncSetAttribute(ink2::a4_moe_gate_up<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::a4_moe_down<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::mx8_moe_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::MX8_WSMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::mx8_moe_wide<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::MX8_WSMEM));

  if (std::getenv("VE_NO_GRAPHS")) use_graphs_ = false;
  if (const char* e = std::getenv("VE_PREFIX_DISK"); e && *e && nsnap_ > 0) {
    const std::string key = "inkling2 persist 1 L" + std::to_string(nL_) + " fp8=" + std::to_string(fp8_mode_) +
                            " fp4=" + std::to_string(fp4_mode_) +
                            " mtp=" + std::to_string((int)has_mtp_) + " " + pfile::base_dir_name(dir);
    pdir_ = pfile::make_dir(e, key);
    if (!pdir_.empty()) {
      VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
      std::fprintf(stderr, "[inkling2] prefix cache on disk: %s\n", pdir_.c_str());
    } else {
      std::fprintf(stderr, "[inkling2] VE_PREFIX_DISK: cannot create dir under %s, off\n", e);
    }
  }
  const char* dtag = fp4_mode_ == 1 ? "nvfp4" : (fp4_mode_ == 2 ? "mx8+fp4head" : (fp4_mode_ == 3 ? "mx8+fp4mtp" : (use_fp8_dense_ ? "mxfp8" : "f16w")));
  std::fprintf(stderr,
               "[inkling2] loaded %d layers (%d visits: %d SWA + %d Full, dense=%s), slots=%d, max_pos=%d, snaps=%d, arena=%.2f/%.2f GB\n",
               nL_, ink2::N_VISITS, n_swa_visits_, n_full_visits_, dtag, nslots_, max_pos_,
               nsnap_, arena_.used() / 1e9, arena_.cap() / 1e9);
}

Inkling2::~Inkling2() {
  if (pst_) cudaFreeHost(pst_);
  for (int i = 0; i <= MAX_ROWS; i++)
    if (graph_[i]) cudaGraphExecDestroy(graph_[i]);
  if (mtp_draft_graph_) cudaGraphExecDestroy(mtp_draft_graph_);
  if (d_pack_aux_) cudaFree(d_pack_aux_);
  if (in_host_) cudaFreeHost(in_host_);
  if (mask_bits_dev_) cudaFree(mask_bits_dev_);
  if (pen_dev_) cudaFree(pen_dev_);
  if (st_) cudaStreamDestroy(st_);
}

int Inkling2::prefill_fit(int pos0, int n) const {
  const int room = max_pos_ - pos0;
  if (n <= room) return n;
  return std::max(0, room);
}

template <int R>
void Inkling2::f16w_gemm(const F16W& m, const __half* x, float* y) {
  if constexpr (R <= 8) {
    if (m.n <= 1024) {
      ink2::f16w_gemm_direct_m16<R><<<m.n / 16, 32, 0, st_>>>(m.w, m.n, m.k, x, y, m.oscale);
    } else {
      f16w::gemm_direct<R><<<m.n / 64, 128, 0, st_>>>(m.w, m.n, m.k, x, y, m.oscale);
    }
  } else {
    f16w::gemm_tile2<64, false><<<dim3((R + f16w::T2_ROWS - 1) / f16w::T2_ROWS, m.n / 64), 256, f16w::T2_SMEM, st_>>>(
        m.w, m.n, m.k, x, R, y, m.oscale);
  }
}

template <int R>
void Inkling2::dense_gemm(const DenseMat& m, const __half* x, bool reuse_q8, float* y) {
  if (m.kind == DENSE_FP4) {
    if constexpr (R <= 16) {
      fp4_gemm_dense<R><<<m.fp4.n / 16, FP4_THREADS, fp4_smem<R>(), st_>>>(m.fp4, x, y);
    } else if constexpr (R >= 32) {
      if (use_a4_moe_ && m.fp4_nat.w) {
        fp4_a4::launch_gemm(st_, m.fp4_nat, x, R, a4_q_, a4_qs_, a4_s2_, y);
      } else {
        fp4_gemm_wide<<<dim3((R + 63) / 64, (m.fp4.n + WIDE_ROWS - 1) / WIDE_ROWS), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(
            m.fp4, x, R, y);
      }
    } else {
      fp4_gemm_wide<<<dim3((R + 63) / 64, (m.fp4.n + WIDE_ROWS - 1) / WIDE_ROWS), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(
          m.fp4, x, R, y);
    }
    return;
  }
  if (m.kind == DENSE_F16) {
    f16w_gemm<R>(m.f16, x, y);
    return;
  }
  if (!reuse_q8) {
    const size_t nel = (size_t)R * m.mx8.k;
    fp8::quant_mx8<<<(nel / 32 + 255) / 256, 256, 0, st_>>>(x, nel, xq8_, xs8_);
  }
  if constexpr (R <= 8) {
    fp8::gemm_dec<R><<<m.mx8.n / 16, 128, 0, st_>>>(m.mx8, xq8_, xs8_, y);
  } else if constexpr (R >= 64) {
    fp8::gemm_wide2<<<dim3((R + 127) / 128, (m.mx8.n + 127) / 128), 256, fp8::SMEM2, st_>>>(m.mx8, xq8_, xs8_, R, y);
  } else {
    fp8::gemm_wide<<<dim3((R + 63) / 64, (m.mx8.n + 127) / 128), 512, fp8::SMEM, st_>>>(m.mx8, xq8_, xs8_, R, y);
  }
}

template <int R>
void Inkling2::run_msg_gate(const Ctrl& c, const float* x, const float* msg, float* out) {
  ink2::msg_gate_cat<<<R, 256, 0, st_>>>(x, msg, xcat16_);
  if constexpr (R <= 8) {
    ink2::f16w_ctrl_down_splitk<R><<<dim3(ink2::CTRL_KSPLIT, 4), 32, 0, st_>>>(c.down.w, c.down.n, c.down.k, xcat16_,
                                                                               ctrl_z_part_, c.down.oscale);
    ink2::msg_gate_apply<true><<<dim3(ink2::D / 64, R), 64, 0, st_>>>(x, msg, ctrl_z_part_, c.forget, c.gain, out);
  } else if constexpr (R >= 16) {
    f16w_gemm<R>(c.down, xcat16_, ctrl_z_);
    ink2::msg_gate_apply_tc<<<dim3(ink2::D / 64, (R + 63) / 64), 128, 0, st_>>>(x, msg, ctrl_z_, c.forget, c.gain, R,
                                                                                out);
  } else {
    f16w_gemm<R>(c.down, xcat16_, ctrl_z_);
    ink2::msg_gate_apply<false><<<dim3(ink2::D / 64, R), 64, 0, st_>>>(x, msg, ctrl_z_, c.forget, c.gain, out);
  }
}

template <int R>
void Inkling2::set_attrs() {
  if (attrs_set_[R]) return;
  if constexpr (R <= 16) {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<R>()));
  }
  attrs_set_[R] = true;
}

void Inkling2::emit(const std::string& name, const float* p, size_t n) {
  if (!trace) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  trace(name, p + (size_t)trace_row * n, n);
}

static void launch_mix(int n_blocks, int nq, const float* const* blks, const float* cur, const float* query, int R,
                       float* out, cudaStream_t st) {
  ink2::MixPtrs mp{};
  for (int i = 0; i < n_blocks; i++) mp.p[i] = blks[i];
  mp.p[n_blocks] = cur;
  const int M = n_blocks + 1;
  auto go = [&](auto m_c, auto q_c) {
    ink2::attn_res_mix<decltype(m_c)::value, decltype(q_c)::value><<<R, 256, 0, st>>>(mp, query, R, out);
  };
  if (nq == 1) {
    if (M == 1) go(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    else if (M == 2) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    else if (M == 3) go(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    else if (M == 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    else go(std::integral_constant<int, 5>{}, std::integral_constant<int, 1>{});
  } else if (nq == 3) {
    if (M == 2) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    else if (M == 3) go(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    else if (M == 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
    else go(std::integral_constant<int, 5>{}, std::integral_constant<int, 3>{});
  } else {
    // nq == 4 (message_input: M = 2, [prev_b2_, prev_cur_])
    go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
  }
}

template <int R>
void Inkling2::run_layer_visit(int v, int n_blocks, const float* msg_buf, const int* pos, const int* ctl) {
  const Visit& vi = visits_[v];
  const Layer& y = layers_[vi.phys];
  const bool use_msg = (msg_buf != nullptr);
  constexpr bool PREFILL = !dec_rows(R);
  const size_t rD = (size_t)R * ink2::D;

  float* ring_v = sconv_ring_ + (size_t)v * sconv_visit_ring_;
  float* stage_v = sconv_stage_ + (size_t)v * sconv_visit_stage_;

  // Tap target features for MTP drafter (target_layer_ids = [5, 23, 41, 48] = input to visits 5, 23, 41 + final norm)
  if (has_mtp_) {
    const size_t tap_stride = (size_t)mr_ * ink2::D;
    if (v == 5) VE_CUDA(cudaMemcpyAsync(mtp_taps_ + 0 * tap_stride, cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
    else if (v == 23) VE_CUDA(cudaMemcpyAsync(mtp_taps_ + 1 * tap_stride, cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
    else if (v == 41) VE_CUDA(cudaMemcpyAsync(mtp_taps_ + 2 * tap_stride, cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
  }

  // 1. Attention input via Block Attention Residual (+ optional cross-pass MessageGate)
  const float *q_in = nullptr, *k_in = nullptr, *v_in = nullptr;
  if (vi.phys == 0) {
    q_in = k_in = v_in = cur_;
  } else if (y.is_swa) {
    launch_mix(n_blocks, 1, blk_, cur_, y.attn_query, R, mix_out_, st_);
    q_in = k_in = v_in = mix_out_;
  } else {
    launch_mix(n_blocks, 3, blk_, cur_, y.attn_query, R, mix_out_, st_);
    q_in = mix_out_;
    k_in = mix_out_ + rD;
    v_in = mix_out_ + 2 * rD;
  }

  if (use_msg) {
    run_msg_gate<R>(y.ctrl[0], q_in, msg_buf, gated_);
    run_msg_gate<R>(y.ctrl[1], k_in, msg_buf + rD, gated_ + rD);
    run_msg_gate<R>(y.ctrl[2], v_in, msg_buf + 2 * rD, gated_ + 2 * rD);
    q_in = gated_;
    k_in = gated_ + rD;
    v_in = gated_ + 2 * rD;
  }

  // 2. Q / Gate / R projection + Sink projection (all from normed q_in)
  ink2::rms_norm_f16<<<R, 256, 0, st_>>>(q_in, y.is_swa ? y.attn_norm : y.q_input_norm, x16_);
  dense_gemm<R>(y.qgr, x16_, false, qgr_);
  ink2::small_gemm_f32<__half><<<dim3((ink2::NH + 7) / 8, R), 256, 0, st_>>>(y.sink_proj, x16_, ink2::NH, ink2::D, sinks_);

  if (y.is_swa) {
    ink2::prep_q_and_r<false><<<dim3(ink2::NH, R), ink2::HD, 0, st_>>>(qgr_, y.q_l2_scale, y.rel_l2_scale, pos, q_prep_,
                                                                       r_prep_);
  } else {
    ink2::prep_q_and_r<true><<<dim3(ink2::NH, R), ink2::HD, 0, st_>>>(qgr_, y.q_l2_scale, y.rel_l2_scale, pos, q_prep_,
                                                                      r_prep_);
  }
  if constexpr (R >= 16) {
    const int Q = R * ink2::NH;
    ink2::compute_rel_logits_tc<<<dim3(ink2::REL_EXT / 64, (Q + 63) / 64), 128, 0, st_>>>(r_prep_, y.rel_proj, Q,
                                                                                           rel_logits_);
  } else {
    ink2::compute_rel_logits<<<dim3(4, ink2::NH, R), 256, 0, st_>>>(r_prep_, y.rel_proj, rel_logits_);
  }

  // 3. K projection + short conv (static for SWA, dynamic for Full)
  if (y.is_swa && !use_msg) {
    // x16_ (and xq8_/xs8_) already holds normed q_in == k_in == v_in!
    dense_gemm<R>(y.wk, x16_, true, k_raw_);
    dense_gemm<R>(y.wv, x16_, true, v_raw_);
    ink2::sconv_apply<false, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
        k_raw_, y.k_sconv, nullptr, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_K, ring_v, stage_v, k_conv_);
    if constexpr (PREFILL) {
      ink2::sconv_commit_prefill<<<ink2::NKV * ink2::HD / 256, 256, 0, st_>>>(k_raw_, pos, R, ink2::NKV * ink2::HD,
                                                                               ink2::SCONV_OFF_K, ring_v);
    }
    ink2::sconv_apply<false, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
        v_raw_, y.v_sconv, nullptr, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_V, ring_v, stage_v, v_conv_);
    if constexpr (PREFILL) {
      ink2::sconv_commit_prefill<<<ink2::NKV * ink2::HD / 256, 256, 0, st_>>>(v_raw_, pos, R, ink2::NKV * ink2::HD,
                                                                               ink2::SCONV_OFF_V, ring_v);
    }
  } else {
    // Separate K input
    ink2::rms_norm_f16<<<R, 256, 0, st_>>>(k_in, y.is_swa ? y.attn_norm : y.k_input_norm, x16_);
    dense_gemm<R>(y.wk, x16_, false, k_raw_);
    if (y.is_swa) {
      ink2::sconv_apply<false, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
          k_raw_, y.k_sconv, nullptr, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_K, ring_v, stage_v, k_conv_);
    } else {
      ink2::small_gemm_f32<__half><<<dim3((ink2::NKV * ink2::KCONV + 7) / 8, R), 256, 0, st_>>>(
          y.k_sconv_proj, x16_, ink2::NKV * ink2::KCONV, ink2::D, dyn_w_);
      ink2::sconv_apply<true, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
          k_raw_, y.k_sconv, dyn_w_, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_K, ring_v, stage_v, k_conv_);
    }
    if constexpr (PREFILL) {
      ink2::sconv_commit_prefill<<<ink2::NKV * ink2::HD / 256, 256, 0, st_>>>(k_raw_, pos, R, ink2::NKV * ink2::HD,
                                                                               ink2::SCONV_OFF_K, ring_v);
    }

    // Separate V input
    ink2::rms_norm_f16<<<R, 256, 0, st_>>>(v_in, y.is_swa ? y.attn_norm : y.v_input_norm, x16_);
    dense_gemm<R>(y.wv, x16_, false, v_raw_);
    if (y.is_swa) {
      ink2::sconv_apply<false, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
          v_raw_, y.v_sconv, nullptr, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_V, ring_v, stage_v, v_conv_);
    } else {
      ink2::small_gemm_f32<__half><<<dim3((ink2::NKV * ink2::KCONV + 7) / 8, R), 256, 0, st_>>>(
          y.v_sconv_proj, x16_, ink2::NKV * ink2::KCONV, ink2::D, dyn_w_);
      ink2::sconv_apply<true, PREFILL><<<dim3(ink2::NKV * ink2::HD / 256, R), 256, 0, st_>>>(
          v_raw_, y.v_sconv, dyn_w_, pos, ctl, R, ink2::NKV * ink2::HD, ink2::SCONV_OFF_V, ring_v, stage_v, v_conv_);
    }
    if constexpr (PREFILL) {
      ink2::sconv_commit_prefill<<<ink2::NKV * ink2::HD / 256, 256, 0, st_>>>(v_raw_, pos, R, ink2::NKV * ink2::HD,
                                                                               ink2::SCONV_OFF_V, ring_v);
    }
  }

  // 4. K L2 clip, V unweighted RMSNorm, store into KV cache, run Attention
  const int nal = nslots_ + 1;
  // Multi-slot decode (nslots_ > 1): use small rb so different slots run in parallel across SMs
  // instead of serializing inside a single block!
  const int rb = (nslots_ > 1 && R <= 16) ? 1 : ((nslots_ > 1 && R <= MAX_DEC) ? 4 : std::min(R, 16));
  const int nblk_r = (R + rb - 1) / rb;
  if (y.is_swa) {
    __half* kc = swa_kc_ + (size_t)vi.kv_idx * nal * swa_kv_sl_;
    __half* vc = swa_vc_ + (size_t)vi.kv_idx * nal * swa_kv_sl_;
    ink2::kv_norm_store<true><<<dim3(ink2::NKV, R), ink2::HD, 0, st_>>>(k_conv_, v_conv_, pos, kc, vc, swa_kv_sl_);
    if constexpr (PREFILL) {
      ink2::ink2_attn_prefill_tc<true><<<dim3((R + 63) / 64, ink2::NH), 128, 0, st_>>>(
          q_prep_, kc, vc, swa_kv_sl_, rel_logits_, qgr_, sinks_, pos, R, att_h16_);
    } else {
      constexpr int NS = 1;
      ink2::ink2_attn_part<true><<<dim3(nblk_r, NS, ink2::NKV), 256, ink2::ATT_SMEM, st_>>>(
          q_prep_, kc, vc, swa_kv_sl_, rel_logits_, pos, R, rb, att_part_);
      ink2::ink2_attn_combine<<<dim3(ink2::NH, R), ink2::HD, 0, st_>>>(att_part_, qgr_, sinks_, NS, att_h16_);
    }
  } else {
    __half* kc = full_kc_ + (size_t)vi.kv_idx * nal * full_kv_sl_;
    __half* vc = full_vc_ + (size_t)vi.kv_idx * nal * full_kv_sl_;
    ink2::kv_norm_store<false><<<dim3(ink2::NKV, R), ink2::HD, 0, st_>>>(k_conv_, v_conv_, pos, kc, vc, full_kv_sl_);
    if constexpr (PREFILL) {
      ink2::ink2_attn_prefill_tc<false><<<dim3((R + 63) / 64, ink2::NH), 128, 0, st_>>>(
          q_prep_, kc, vc, full_kv_sl_, rel_logits_, qgr_, sinks_, pos, R, att_h16_);
    } else {
      const int ns = FULL_NSPLIT;
      ink2::ink2_attn_part<false><<<dim3(nblk_r, ns, ink2::NKV), 256, ink2::ATT_SMEM, st_>>>(
          q_prep_, kc, vc, full_kv_sl_, rel_logits_, pos, R, rb, att_part_);
      ink2::ink2_attn_combine<<<dim3(ink2::NH, R), ink2::HD, 0, st_>>>(att_part_, qgr_, sinks_, ns, att_h16_);
    }
  }

  // 5. Output projection + post-attention short conv
  dense_gemm<R>(y.wo, att_h16_, false, ao_raw_);
  ink2::sconv_apply<false, PREFILL><<<dim3(ink2::D / 256, R), 256, 0, st_>>>(
      ao_raw_, y.attn_sconv, nullptr, pos, ctl, R, ink2::D, ink2::SCONV_OFF_ATTN, ring_v, stage_v, ao_conv_);
  if constexpr (PREFILL) {
    ink2::sconv_commit_prefill<<<ink2::D / 256, 256, 0, st_>>>(ao_raw_, pos, R, ink2::D, ink2::SCONV_OFF_ATTN, ring_v);
  }

  // 6. Block boundary update (note: block_residual = cur_ BEFORE this layer!)
  int local_n_blocks = n_blocks;
  if (y.is_boundary) {
    // Push cur_ to blk_[n_blocks], and start new partial residual res_ = ao_conv_
    VE_CUDA(cudaMemcpyAsync(blk_[n_blocks], cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
    local_n_blocks = n_blocks + 1;
    VE_CUDA(cudaMemcpyAsync(res_, ao_conv_, rD * 4, cudaMemcpyDeviceToDevice, st_));
  } else {
    ink2::add_f32<<<(rD + 255) / 256, 256, 0, st_>>>(cur_, ao_conv_, res_, rD);
  }

  // 7. MLP input via Block Attention Residual (+ optional cross-pass MessageGate)
  launch_mix(local_n_blocks, 1, blk_, res_, y.mlp_query, R, mix_out_, st_);
  const float* m_in = mix_out_;
  if (use_msg) {
    run_msg_gate<R>(y.ctrl[3], m_in, msg_buf + 3 * rD, gated_);
    m_in = gated_;
  }
  ink2::rms_norm_f32_f16<<<R, 256, 0, st_>>>(m_in, y.mlp_norm, mlp_in32_, x16_);

  // 8. MoE Routing + Grouping
  if constexpr (R >= 16) {
    ink2::router_gemm_tc<<<(R + 63) / 64, 256, 0, st_>>>(y.router_w, x16_, R, router_logits_);
  } else {
    ink2::small_gemm_f32<float><<<dim3(ink2::NE / 8, R), 256, 0, st_>>>(y.router_w, mlp_in32_, ink2::NE, ink2::D,
                                                                        router_logits_);
  }
  ink2::ink2_route_rows<<<R, ink2::NE, 0, st_>>>(router_logits_, y.router_b, pair_expert_, pair_w_, moe_topk_thresh_);
  const int np = R * ink2::TOPK;
  const int max_groups = std::min(np, ink2::NE + np / moe::MAX_ROWS);
  moe::build_groups<<<1, 1024, 0, st_>>>(pair_expert_, np, ink2::NE, n_groups_, group_expert_, group_off_, group_cnt_,
                                         pair_list_, moe::MAX_ROWS, -1);

  // 9. MoE Experts: NVFP4 (L0..19) or MXFP8 (L20..23)
  constexpr bool WIDE_MOE = (R >= 128);
  if (!y.exp_mx8) {
    if constexpr (!WIDE_MOE) {
      ink2::nv4_moe_grouped_dec<true><<<dim3(2 * ink2::INTER / 16, max_groups), FP4_THREADS, 0, st_>>>(
          y.exp_nv4_w13, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, x16_, ink2::D, moe_hpair_,
          pair_w_, moe_ypair_);
      ink2::nv4_moe_grouped_dec<false><<<dim3(ink2::D / 16, max_groups), FP4_THREADS, 0, st_>>>(
          y.exp_nv4_w2, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, moe_hpair_, ink2::INTER,
          moe_hpair_, pair_w_, moe_ypair_);
    } else if (use_a4_moe_) {
      fp4_a4::quant_rows<<<R, 256, 0, st_>>>(x16_, R, ink2::D, a4_q_, a4_qs_, a4_s2_);
      ink2::a4_moe_gate_up<64><<<dim3((2 * ink2::INTER + 127) / 128, max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          y.exp_nv4_w13, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, a4_q_, a4_qs_, a4_s2_,
          moe_hpair_);
      fp4_a4::quant_rows<<<np, 256, 0, st_>>>(moe_hpair_, np, ink2::INTER, a4_q_, a4_qs_, a4_s2_);
      ink2::a4_moe_down<64><<<dim3((ink2::D + 127) / 128, max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          y.exp_nv4_w2, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, a4_q_, a4_qs_, a4_s2_, pair_w_,
          moe_ypair_);
    } else {
      ink2::nv4_moe_grouped_gate_up_wide<<<dim3(2 * ink2::INTER / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM,
                                           st_>>>(y.exp_nv4_w13, n_groups_, group_expert_, group_off_, group_cnt_,
                                                  pair_list_, x16_, ink2::D, moe_hpair_);
      moe::grouped_down_wide<true><<<dim3(ink2::D / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          y.exp_nv4_w2, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, moe_hpair_, ink2::INTER, pair_w_,
          moe_ypair_);
    }
  } else {
    // MXFP8 experts: quantize x16_ -> (xq8_, xs8_), run gate_up, quantize moe_hpair_ -> (xq8_, xs8_), run down
    const size_t nx1 = (size_t)R * ink2::D;
    fp8::quant_mx8<<<(nx1 / 32 + 255) / 256, 256, 0, st_>>>(x16_, nx1, xq8_, xs8_);
    if constexpr (!WIDE_MOE) {
      ink2::mx8_moe_grouped<true><<<dim3(2 * ink2::INTER / 16, max_groups), 128, 0, st_>>>(
          y.exp_mx8_w13, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, xq8_, xs8_, ink2::D, moe_hpair_,
          pair_w_, moe_ypair_);
    } else {
      ink2::mx8_moe_wide<true><<<dim3((2 * ink2::INTER + 127) / 128, max_groups), 256, ink2::MX8_WSMEM, st_>>>(
          y.exp_mx8_w13, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, xq8_, xs8_, ink2::D, moe_hpair_,
          pair_w_, moe_ypair_);
    }
    const size_t nx2 = (size_t)np * ink2::INTER;
    fp8::quant_mx8<<<(nx2 / 32 + 255) / 256, 256, 0, st_>>>(moe_hpair_, nx2, xq8_, xs8_);
    if constexpr (!WIDE_MOE) {
      ink2::mx8_moe_grouped<false><<<dim3(ink2::D / 16, max_groups), 128, 0, st_>>>(
          y.exp_mx8_w2, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, xq8_, xs8_, ink2::INTER, moe_hpair_,
          pair_w_, moe_ypair_);
    } else {
      ink2::mx8_moe_wide<false><<<dim3((ink2::D + 127) / 128, max_groups), 256, ink2::MX8_WSMEM, st_>>>(
          y.exp_mx8_w2, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, xq8_, xs8_, ink2::INTER, moe_hpair_,
          pair_w_, moe_ypair_);
    }
  }
  moe::reduce_pairs<<<dim3(ink2::D / 256, R), 256, 0, st_>>>(moe_ypair_, ink2::TOPK, ink2::D, moe_out_,
                                                              moe_topk_thresh_ > 0.f ? pair_expert_ : nullptr);

  // 10. Post-MLP short conv + residual add -> cur_
  ink2::sconv_apply<false, PREFILL><<<dim3(ink2::D / 256, R), 256, 0, st_>>>(
      moe_out_, y.mlp_sconv, nullptr, pos, ctl, R, ink2::D, ink2::SCONV_OFF_MLP, ring_v, stage_v, mlp_conv_);
  if constexpr (PREFILL) {
    ink2::sconv_commit_prefill<<<ink2::D / 256, 256, 0, st_>>>(moe_out_, pos, R, ink2::D, ink2::SCONV_OFF_MLP, ring_v);
  }
  ink2::add_f32<<<(rD + 255) / 256, 256, 0, st_>>>(res_, mlp_conv_, cur_, rD);

  if (trace) {
    char tag[32];
    std::snprintf(tag, sizeof tag, "v%02d_L%02d_p%d", v, vi.phys, vi.pass);
    emit(tag, cur_, ink2::D);
  }
}

template <int R>
void Inkling2::device_step() {
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  const size_t rD = (size_t)R * ink2::D;

  // Embedding + embed_norm -> cur_
  ink2::embed_rms_norm<<<R, 256, 0, st_>>>(embed_, tok, embed_norm_, cur_);
  emit("embed", cur_, ink2::D);

  int n_blocks = 0;
  int v = 0;

  // Prelude: L0..L5 (L0 pushes blk_[0] -> n_blocks becomes 1)
  for (int l = 0; l < ink2::CORE_START; l++, v++) {
    run_layer_visit<R>(v, n_blocks, nullptr, pos, ctl);
    if (layers_[l].is_boundary) n_blocks++;
  }
  // Save prelude output (pre_cur_); prelude block state is blk_[0] (n_blocks == 1)
  VE_CUDA(cudaMemcpyAsync(pre_cur_, cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
  const int n_pre_blocks = n_blocks;  // == 1

  // Pass 0 over core L6..L17 (L6 pushes blk_[1], L12 pushes blk_[2] -> n_blocks becomes 3)
  for (int l = ink2::CORE_START; l < ink2::CORE_END; l++, v++) {
    run_layer_visit<R>(v, n_blocks, nullptr, pos, ctl);
    if (layers_[l].is_boundary) n_blocks++;
  }

  // Passes 1..N_PASSES-1 over core L6..L17 with cross-pass messages from previous pass's [blk_[2], prev_cur_]
  for (int p = 1; p < ink2::N_PASSES; p++) {
    VE_CUDA(cudaMemcpyAsync(prev_b2_, blk_[n_pre_blocks + 1], rD * 4, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(prev_cur_, cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(cur_, pre_cur_, rD * 4, cudaMemcpyDeviceToDevice, st_));
    n_blocks = n_pre_blocks;  // reset to [blk_[0]]
    const float* prev_bank[1] = {prev_b2_};
    for (int li = 0; li < ink2::N_LOOP; li++, v++) {
      launch_mix(1, 4, prev_bank, prev_cur_, msg_queries_ + (size_t)li * 4 * ink2::D, R, msg_out_, st_);
      run_layer_visit<R>(v, n_blocks, msg_out_, pos, ctl);
      if (layers_[ink2::CORE_START + li].is_boundary) n_blocks++;
    }
  }

  // Coda: L18..L23 (L18 pushes blk_[3] -> n_blocks becomes 4)
  for (int l = ink2::CORE_END; l < nL_; l++, v++) {
    run_layer_visit<R>(v, n_blocks, nullptr, pos, ctl);
    if (layers_[l].is_boundary) n_blocks++;
  }

  // Final Block Attention Residual -> final norm -> unembed -> logit softcap
  launch_mix(n_blocks, 1, blk_, cur_, output_query_, R, mix_out_, st_);
  if (has_mtp_) {
    const size_t tap_stride = (size_t)mr_ * ink2::D;
    ink2::rms_norm_f32<<<R, 256, 0, st_>>>(mix_out_, final_norm_, mtp_taps_ + 3 * tap_stride);
  }
  if constexpr (dec_rows(R)) {
    ink2::rms_norm_f16<<<R, 256, 0, st_>>>(mix_out_, final_norm_, x16_);
    if (trace) {
      ink2::rms_norm_f32_f16<<<R, 256, 0, st_>>>(mix_out_, final_norm_, mlp_in32_, x16_);
      emit("final_norm", mlp_in32_, ink2::D);
    }
    dense_gemm<R>(unembed_, x16_, false, logits_);
    ink2::logit_softcap<<<dim3((padded_vocab_ + 255) / 256, R), 256, 0, st_>>>(logits_, R, padded_vocab_,
                                                                               unpadded_vocab_);
    emit("logits", logits_, padded_vocab_);
  } else {
    // Prefill: only compute logits for the last row (in x16_last_)!
    ink2::rms_norm_f16<<<1, 256, 0, st_>>>(mix_out_ + (size_t)(R - 1) * ink2::D, final_norm_, x16_last_);
    if (trace) {
      ink2::rms_norm_f32_f16<<<1, 256, 0, st_>>>(mix_out_ + (size_t)(R - 1) * ink2::D, final_norm_, mlp_in32_,
                                                 x16_last_);
      VE_CUDA(cudaStreamSynchronize(st_));
      trace("final_norm", mlp_in32_, ink2::D);
    }
    dense_gemm<1>(unembed_, x16_last_, false, logits_);
    ink2::logit_softcap<<<dim3((padded_vocab_ + 255) / 256, 1), 256, 0, st_>>>(logits_, 1, padded_vocab_,
                                                                               unpadded_vocab_);
    if (trace) {
      VE_CUDA(cudaStreamSynchronize(st_));
      trace("logits", logits_, padded_vocab_);
    }
  }
}

void Inkling2::fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens) {
  for (int i = 0; i < R; i++) {
    in_host_[r0 + i] = tokens[i];
    in_host_[MR + r0 + i] = pos0 + i;
    in_host_[2 * MR + r0 + i] = slot;
    in_host_[3 * MR + r0 + i] = pos0;
  }
}

void Inkling2::fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots) {
  int* c = in_host_ + IN_CTL;
  const int n = (int)first.size();
  c[CTL_NSEG] = n;
  for (int i = 0; i < n; i++) {
    c[CTL_SFIRST + i] = first[i];
    c[CTL_SLEN + i] = len[i];
    c[CTL_SSLOT + i] = slots[i];
  }
}

void Inkling2::run_step(int R) {
  VE_CUDA(cudaMemcpyAsync(in_dev_, in_host_, IN_INTS * 4, cudaMemcpyHostToDevice, st_));
  dispatch_rows(R, [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    if (!use_graphs_ || trace) {
      device_step<RR>();
      return;
    }
    if (!graph_[RR]) {
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_step<RR>();
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&graph_[RR], g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(graph_[RR], st_));
  });
}

void Inkling2::flush_pending(int sl) {
  if (cur_R_[sl] > 0) {
    ink2::sconv_accept_all<<<dim3((ink2::SCONV_TOT + 255) / 256, ink2::N_VISITS), 256, 0, st_>>>(
        sconv_ring_, sconv_stage_, nslots_ + 1, sl, cur_R_[sl]);
    cur_R_[sl] = 0;
  }
}

const float* Inkling2::step(const std::vector<int>& tokens, int pos0) {
  const int n = (int)tokens.size();
  VE_CHECK(n >= 1 && n <= mr_, "inkling2 step: n=%d (max %d)", n, mr_);
  VE_CHECK(pos0 + n <= max_pos_, "inkling2 step: pos0 %d + n %d > max_pos %d", pos0, n, max_pos_);

  // Commit any pending sconv rows from the previous step on this slot (lazy-commit contract)
  flush_pending(slot_);

  if (n <= MAX_R) {
    VE_CUDA(cudaStreamSynchronize(st_));
    fill_rows(0, slot_, pos0, n, tokens);
    fill_ctl({0}, {n}, {slot_});
    run_step(n);
    cur_R_[slot_] = n;
    slot_pos0_[slot_] = pos0;
    slot_end_[slot_] = pos0 + n;
    last_step_pos0_ = pos0;
    last_step_R_ = n;
    mtp_absorbed_last_ = false;
    logits_rows_ = n;
    logits_pos_off_ = 0;
    last_slots_ = {slot_};
    pick_pos_ = -1;
    return logits_;
  }

  // Prefill (n > MAX_R): process in exact chunks from {512, 256, 128, 64, 16..1} so ZERO dummy tokens ever enter
  // sconv or KV cache!
  int off = 0;
  while (off < n) {
    const int rem = n - off;
    int ch = 0;
    for (int sz : {2048, 1024, 512, 256, 128, 64}) {
      if (sz <= mr_ && rem >= sz) { ch = sz; break; }
    }
    if (ch == 0) ch = std::min(rem, MAX_R);
    std::vector<int> sub(tokens.begin() + off, tokens.begin() + off + ch);
    VE_CUDA(cudaStreamSynchronize(st_));
    fill_rows(0, slot_, pos0 + off, ch, sub);
    fill_ctl({0}, {ch}, {slot_});
    run_step(ch);
    if (ch <= MAX_R) {
      ink2::sconv_accept_all<<<dim3((ink2::SCONV_TOT + 255) / 256, ink2::N_VISITS), 256, 0, st_>>>(
          sconv_ring_, sconv_stage_, nslots_ + 1, slot_, ch);
    }
    if (has_mtp_) mtp_absorb_range(slot_, pos0 + off, ch);
    off += ch;
    if (off == n) {
      if (ch <= MAX_R && ch > 1) {
        VE_CUDA(cudaMemcpyAsync(logits_, logits_ + (size_t)(ch - 1) * padded_vocab_, (size_t)padded_vocab_ * 4,
                                cudaMemcpyDeviceToDevice, st_));
      }
      logits_rows_ = 1;
      logits_pos_off_ = ch - 1;
      cur_R_[slot_] = 0;
      slot_pos0_[slot_] = pos0 + off - ch;
      slot_end_[slot_] = pos0 + n;
      mtp_absorbed_last_ = true;
    }
  }
  last_slots_ = {slot_};
  pick_pos_ = -1;
  return logits_;
}

void Inkling2::accept(int n) {
  if (cur_R_[slot_] == 0) return;  // prefill already committed
  VE_CHECK(n >= 1 && n <= cur_R_[slot_] && cur_R_[slot_] <= MAX_R, "inkling2 accept(%d) after %d rows", n,
           cur_R_[slot_]);
  cur_R_[slot_] = n;  // flushed lazily before next step / snap_save
  slot_end_[slot_] = slot_pos0_[slot_] + n;
}

const float* Inkling2::step_multi(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  VE_CHECK(nseg >= 1 && nseg < MAX_SEG, "inkling2 step_multi: %d segs", nseg);
  std::vector<int> first, len, slots;
  int R = 0;
  for (const auto& g : segs) {
    VE_CHECK(!g.tokens.empty() && (int)g.tokens.size() <= MAX_R, "inkling2 step_multi: bad seg len %zu",
             g.tokens.size());
    VE_CHECK(g.pos0 + (int)g.tokens.size() <= max_pos_, "inkling2 step_multi: pos exceeds max_pos %d", max_pos_);
    flush_pending(g.slot);
    first.push_back(R);
    len.push_back((int)g.tokens.size());
    slots.push_back(g.slot);
    R += (int)g.tokens.size();
  }
  VE_CHECK(R <= MAX_DEC, "inkling2 step_multi: %d rows > %d", R, MAX_DEC);
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int s = 0; s < nseg; s++) fill_rows(first[s], segs[s].slot, segs[s].pos0, len[s], segs[s].tokens);
  const int Rp = pad_dec(R);
  std::vector<int> cfirst = first, clen = len, cslots = slots;
  if (Rp > R) {
    const std::vector<int> zeros(Rp - R, 0);
    fill_rows(R, nslots_, 0, Rp - R, zeros);
    cfirst.push_back(R);
    clen.push_back(Rp - R);
    cslots.push_back(nslots_);
  }
  fill_ctl(cfirst, clen, cslots);
  run_step(Rp);
  for (int s = 0; s < nseg; s++) {
    cur_R_[slots[s]] = len[s];
    slot_pos0_[slots[s]] = segs[s].pos0;
    slot_end_[slots[s]] = segs[s].pos0 + len[s];
  }
  logits_rows_ = R;
  logits_pos_off_ = 0;
  last_slots_ = slots;
  pick_pos_ = -1;
  return logits_;
}

void Inkling2::accept_multi(const std::vector<int>& n) {
  VE_CHECK(n.size() == last_slots_.size(), "inkling2 accept_multi mismatch");
  for (size_t i = 0; i < n.size(); i++) {
    const int sl = last_slots_[i];
    if (cur_R_[sl] == 0) continue;
    VE_CHECK(n[i] >= 1 && n[i] <= cur_R_[sl] && cur_R_[sl] <= MAX_R, "inkling2 accept_multi(%d) after %d", n[i],
             cur_R_[sl]);
    cur_R_[sl] = n[i];
    slot_end_[sl] = slot_pos0_[sl] + n[i];
  }
}

void Inkling2::select_slot(int s) {
  VE_CHECK(s >= 0 && s < nslots_, "inkling2 select_slot %d / %d", s, nslots_);
  slot_ = s;
}

void Inkling2::reset() {
  VE_CUDA(cudaStreamSynchronize(st_));
  const int nal = nslots_ + 1;
  for (int v = 0; v < ink2::N_VISITS; v++) {
    float* r = sconv_ring_ + ((size_t)v * nal + slot_) * ink2::CONV_PAST * ink2::SCONV_TOT;
    VE_CUDA(cudaMemsetAsync(r, 0, (size_t)ink2::CONV_PAST * ink2::SCONV_TOT * 4, st_));
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  cur_R_[slot_] = 0;
  slot_pos0_[slot_] = 0;
  slot_end_[slot_] = 0;
}

void Inkling2::pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
                    unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev) {
  if (rs_dev) temperature = 1.f;
  if (temperature <= 0.f) ops::argmax_rows<<<R, 1024, 0, st_>>>(logits, padded_vocab_, out_dev);
  else ops::launch_sample(logits, R, padded_vocab_, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev, st_);
}

void Inkling2::argmax_all(int R, int* out) {
  pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Inkling2::argmax_last(int R) {
  std::vector<int> out(R);
  argmax_all(R, out.data());
  return out[R - 1];
}

void Inkling2::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  const int* pos = in_dev_ + MR + logits_pos_off_;
  if (pick_pos_ >= 0) {
    VE_CHECK(R == 1, "sample_all(%d): restored snapshot has 1 logits row", R);
    VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = pick_pos_dev_;
  }
  pick(logits_, R, pos, temperature, top_k, top_p, seed, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Inkling2::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  VE_CHECK((int)rs.size() == R && R <= MAX_DEC, "sample_rows_multi: %zu for %d", rs.size(), R);
  const int* pos = in_dev_ + MR + logits_pos_off_;
  if (pick_pos_ >= 0 && R == 1) {
    VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = pick_pos_dev_;
  }
  VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
  pick(logits_, R, pos, 0.f, 0, 1.f, 0, argmax_dev_, rs_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

bool Inkling2::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
  VE_CHECK(R >= 1 && R <= logits_rows_ && words * 32 >= unpadded_vocab_, "mask_logits: R=%d words=%d", R, words);
  if ((size_t)R * words > mask_cap_) {
    if (mask_bits_dev_) VE_CUDA(cudaFree(mask_bits_dev_));
    mask_cap_ = (size_t)MAX_DEC * words;
    VE_CUDA(cudaMalloc(&mask_bits_dev_, mask_cap_ * 4 + MAX_DEC));
  }
  char* on_dev = reinterpret_cast<char*>(mask_bits_dev_ + mask_cap_);
  VE_CUDA(cudaMemcpyAsync(mask_bits_dev_, bits, (size_t)R * words * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(on_dev, on, R, cudaMemcpyHostToDevice, st_));
  ops::mask_logits_rows<<<R, 256, 0, st_>>>(logits_, padded_vocab_, 0, mask_bits_dev_, words, on_dev);
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

bool Inkling2::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
  const int n = off[R];
  VE_CHECK(R >= 1 && R <= logits_rows_, "penalize_logits: R=%d (%d kept)", R, logits_rows_);
  const size_t bytes = (3 * (size_t)R + R + 1 + 2 * (size_t)n) * 4;
  if (bytes > pen_cap_) {
    if (pen_dev_) VE_CUDA(cudaFree(pen_dev_));
    pen_cap_ = bytes * 2;
    VE_CUDA(cudaMalloc(&pen_dev_, pen_cap_));
  }
  float* prm_d = static_cast<float*>(pen_dev_);
  int* off_d = reinterpret_cast<int*>(prm_d + 3 * R);
  int* tok_d = off_d + R + 1;
  float* cnt_d = reinterpret_cast<float*>(tok_d + n);
  VE_CUDA(cudaMemcpyAsync(prm_d, prm, 3 * (size_t)R * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(off_d, off, (R + 1) * 4, cudaMemcpyHostToDevice, st_));
  if (n) {
    VE_CUDA(cudaMemcpyAsync(tok_d, tok, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(cnt_d, cnt, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
  }
  ops::penalize_rows<<<R, 256, 0, st_>>>(logits_, padded_vocab_, 0, tok_d, cnt_d, off_d, prm_d);
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

bool Inkling2::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  VE_CHECK(R >= 1 && R <= logits_rows_ && R <= MAX_DEC && top <= 20, "row_logprobs: R=%d top=%d", R, top);
  const int K = std::max(1, top);
  const size_t n = (size_t)R * (3 + 2 * K);
  float* loc = cand_local_;
  VE_CUDA(cudaMemcpyAsync(argmax_dev_, picks, R * 4, cudaMemcpyHostToDevice, st_));
  ops::softmax_stats<<<R, 1024, 0, st_>>>(logits_, padded_vocab_, loc);
  ops::picked_logits<<<1, 256, 0, st_>>>(logits_, padded_vocab_, 0, argmax_dev_, R, loc + 2 * R);
  ops::launch_topk(logits_, R, padded_vocab_, 0, K, loc + 3 * R, st_);
  std::vector<float> a(n);
  VE_CUDA(cudaMemcpyAsync(a.data(), loc, n * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  if (lp) combine_logprobs(R, K, top, a.data(), nullptr, lp, top_ids, top_lp);
  return true;
}

void Inkling2::snap_save(int id) {
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: %d / %d", id, nsnap_);
  VE_CHECK(logits_rows_ >= 1, "snap_save: no logits");
  flush_pending(slot_);
  float* dst = snaps_ + (size_t)id * snap_sz_;
  const int nal = nslots_ + 1;
  const size_t one_v = (size_t)ink2::CONV_PAST * ink2::SCONV_TOT;
  for (int v = 0; v < ink2::N_VISITS; v++) {
    const float* src = sconv_ring_ + ((size_t)v * nal + slot_) * one_v;
    VE_CUDA(cudaMemcpyAsync(dst, src, one_v * 4, cudaMemcpyDeviceToDevice, st_));
    dst += one_v;
  }
  VE_CUDA(cudaMemcpyAsync(dst, logits_ + (size_t)(logits_rows_ - 1) * padded_vocab_, (size_t)padded_vocab_ * 4,
                          cudaMemcpyDeviceToDevice, st_));
  dst += padded_vocab_;
  if (has_mtp_) {
    VE_CUDA(cudaMemcpyAsync(dst, mtp_frnn_ + (size_t)slot_ * ink2::D, (size_t)ink2::D * 4, cudaMemcpyDeviceToDevice, st_));
  }
  snap_slot_[id] = slot_;
  snap_n_[id] = slot_end_[slot_];
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Inkling2::snap_restore(int id, int pos) {
  VE_CHECK(id >= 0 && id < nsnap_ && snap_slot_[id] == slot_, "snap_restore: %d not slot %d", id, slot_);
  VE_CUDA(cudaStreamSynchronize(st_));
  const float* src = snaps_ + (size_t)id * snap_sz_;
  const int nal = nslots_ + 1;
  const size_t one_v = (size_t)ink2::CONV_PAST * ink2::SCONV_TOT;
  for (int v = 0; v < ink2::N_VISITS; v++) {
    float* dst = sconv_ring_ + ((size_t)v * nal + slot_) * one_v;
    VE_CUDA(cudaMemcpyAsync(dst, src, one_v * 4, cudaMemcpyDeviceToDevice, st_));
    src += one_v;
  }
  VE_CUDA(cudaMemcpyAsync(logits_, src, (size_t)padded_vocab_ * 4, cudaMemcpyDeviceToDevice, st_));
  src += padded_vocab_;
  if (has_mtp_) {
    VE_CUDA(cudaMemcpyAsync(mtp_frnn_ + (size_t)slot_ * ink2::D, src, (size_t)ink2::D * 4, cudaMemcpyDeviceToDevice, st_));
  }
  cur_R_[slot_] = 0;
  slot_pos0_[slot_] = pos;
  slot_end_[slot_] = pos + 1;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = pos;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

namespace {
struct Ink2PHeader {
  char magic[8];  // "VEPCINK1"
  int n, n_full, n_swa, has_mtp;
  unsigned long long snap_sz;
};
}  // namespace

bool Inkling2::persist_save(int snap_id, int entry) {
  if (pdir_.empty() || snap_id < 0 || snap_id >= nsnap_) return false;
  if (snap_slot_[snap_id] != slot_ || snap_n_[snap_id] <= 0) return false;
  const int n = snap_n_[snap_id];
  const int nal = nslots_ + 1;
  const size_t full_b = (size_t)n * ink2::NKV * ink2::HD * sizeof(__half);
  const size_t swa_n = std::min<size_t>((size_t)n, ink2::SWA_RING);
  const size_t swa_b = swa_n * ink2::NKV * ink2::HD * sizeof(__half);
  const std::string path = persist_path(entry), tmp = path + ".tmp";
  bool ok;
  {
    pfile::PFile f(tmp, true, pst_, PST_BYTES);
    Ink2PHeader h{};
    std::memcpy(h.magic, "VEPCINK1", 8);
    h.n = n; h.n_full = n_full_visits_; h.n_swa = n_swa_visits_; h.has_mtp = (int)has_mtp_;
    h.snap_sz = snap_sz_;
    f.put(&h, sizeof h, false, st_);
    f.align_w();
    VE_CUDA(cudaStreamSynchronize(st_));
    for (int v = 0; v < n_full_visits_; v++) {
      const size_t off = ((size_t)v * nal + slot_) * full_kv_sl_;
      f.put(full_kc_ + off, full_b, true, st_); f.align_w();
      f.put(full_vc_ + off, full_b, true, st_); f.align_w();
    }
    for (int v = 0; v < n_swa_visits_; v++) {
      const size_t off = ((size_t)v * nal + slot_) * swa_kv_sl_;
      f.put(swa_kc_ + off, swa_b, true, st_); f.align_w();
      f.put(swa_vc_ + off, swa_b, true, st_); f.align_w();
    }
    if (has_mtp_) {
      const size_t foff = (size_t)slot_ * full_kv_sl_;
      f.put(mtp_full_kc_ + foff, full_b, true, st_); f.align_w();
      f.put(mtp_full_vc_ + foff, full_b, true, st_); f.align_w();
      for (int s = 0; s < 2; s++) {
        const size_t soff = ((size_t)s * nal + slot_) * swa_kv_sl_;
        f.put(mtp_swa_kc_ + soff, swa_b, true, st_); f.align_w();
        f.put(mtp_swa_vc_ + soff, swa_b, true, st_); f.align_w();
      }
    }
    f.put(snaps_ + (size_t)snap_id * snap_sz_, snap_sz_ * 4, true, st_);
    ok = f.finish_w();
  }
  ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool Inkling2::persist_load(int entry, const std::vector<int>& tokens) {
  if (pdir_.empty()) return false;
  const int n = (int)tokens.size();
  if (n <= 0 || n > max_pos_) return false;
  pfile::PFile f(persist_path(entry), false, pst_, PST_BYTES);
  if (!f.ok) return false;
  Ink2PHeader h{};
  f.get(&h, sizeof h, false, st_);
  f.align_r();
  if (!f.ok || std::memcmp(h.magic, "VEPCINK1", 8) != 0 || h.n != n || h.n_full != n_full_visits_ ||
      h.n_swa != n_swa_visits_ || h.has_mtp != (int)has_mtp_ || h.snap_sz != snap_sz_) {
    return false;
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  const int nal = nslots_ + 1;
  const size_t full_b = (size_t)n * ink2::NKV * ink2::HD * sizeof(__half);
  const size_t swa_n = std::min<size_t>((size_t)n, ink2::SWA_RING);
  const size_t swa_b = swa_n * ink2::NKV * ink2::HD * sizeof(__half);
  for (int v = 0; v < n_full_visits_; v++) {
    const size_t off = ((size_t)v * nal + slot_) * full_kv_sl_;
    f.get(full_kc_ + off, full_b, true, st_); f.align_r();
    f.get(full_vc_ + off, full_b, true, st_); f.align_r();
  }
  for (int v = 0; v < n_swa_visits_; v++) {
    const size_t off = ((size_t)v * nal + slot_) * swa_kv_sl_;
    f.get(swa_kc_ + off, swa_b, true, st_); f.align_r();
    f.get(swa_vc_ + off, swa_b, true, st_); f.align_r();
  }
  if (has_mtp_) {
    const size_t foff = (size_t)slot_ * full_kv_sl_;
    f.get(mtp_full_kc_ + foff, full_b, true, st_); f.align_r();
    f.get(mtp_full_vc_ + foff, full_b, true, st_); f.align_r();
    for (int s = 0; s < 2; s++) {
      const size_t soff = ((size_t)s * nal + slot_) * swa_kv_sl_;
      f.get(mtp_swa_kc_ + soff, swa_b, true, st_); f.align_r();
      f.get(mtp_swa_vc_ + soff, swa_b, true, st_); f.align_r();
    }
  }
  const size_t one_v = (size_t)ink2::CONV_PAST * ink2::SCONV_TOT;
  for (int v = 0; v < ink2::N_VISITS; v++) {
    float* dst = sconv_ring_ + ((size_t)v * nal + slot_) * one_v;
    f.get(dst, one_v * 4, true, st_);
  }
  f.get(logits_, (size_t)padded_vocab_ * 4, true, st_);
  if (has_mtp_) {
    f.get(mtp_frnn_ + (size_t)slot_ * ink2::D, (size_t)ink2::D * 4, true, st_);
  }
  if (!f.ok) return false;
  cur_R_[slot_] = 0;
  slot_pos0_[slot_] = n - 1;
  slot_end_[slot_] = n;
  mtp_absorbed_last_ = true;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = n - 1;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

void Inkling2::persist_drop(int entry) {
  if (!pdir_.empty()) ::unlink(persist_path(entry).c_str());
}

}  // namespace ve
