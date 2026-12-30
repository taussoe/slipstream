#include "models/glimmer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "comm/comm.h"
#include "comm/comm_dev.cuh"
#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/fp4_a4_dense.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/glimmer_ops.cuh"
#include "kernels/ops.cuh"
#include "kernels/pdl.cuh"
#include "models/pfile.cuh"

namespace ve {

static const std::string P = "model.language_model.";
constexpr int MR = STEP_MR;
static_assert(MuseGlimmer::MAX_ROWS <= STEP_MR, "step row arrays");
constexpr int IN_INTS = STEP_ROW_ARRAYS * MR + 2 * CTL_INTS;
constexpr int IN_CTL = STEP_ROW_ARRAYS * MR;
constexpr int PROTO_VERSION = 1;

static bool glimmer_want_a4() {
  const char* e = std::getenv("VE_PREFILL_A4");
  return !e || std::atoi(e) != 0;
}

static std::vector<std::string> glimmer_host_only() {
  return glimmer_want_a4() ? std::vector<std::string>{".mx8"} : std::vector<std::string>{};
}

static int pad_dec(int n) {
  if (n <= MuseGlimmer::MAX_R) return n;
  for (int r : {20, 24, 28, 32, 48, 64, 96, 128, 160, 192, 256})
    if (n <= r) return r;
  return n;
}

static int pad_rows(int n) {
  if (n <= MuseGlimmer::MAX_R) return n;
  for (int r : {64, 128, 256, 512, 1024, 1536, 2048})
    if (n <= r) return r;
  return n;
}

static __global__ void glim_tap_copy(const float* __restrict__ h, int R, int D, int slot, int taps_cap, bool is_dec,
                                     const int* __restrict__ pend, const int* __restrict__ pos,
                                     __nv_bfloat16* __restrict__ taps) {
  const int r = blockIdx.y;
  int src_r = r;
  if (!is_dec) {
    const int n = min(R, max(0, *pend - pos[0]));
    const int kept = min(n, taps_cap);
    if (r >= kept) return;
    src_r = n - kept + r;
  }
  const int d = blockIdx.x * 256 + threadIdx.x;
  taps[((size_t)r * Dflash2::NTAP + slot) * D + d] = __float2bfloat16(h[(size_t)src_r * D + d]);
}

static __global__ void glim_tap_copy_bf16(const __nv_bfloat16* __restrict__ h, int R, int D, int slot, int taps_cap,
                                          bool is_dec, const int* __restrict__ pend, const int* __restrict__ pos,
                                          __nv_bfloat16* __restrict__ taps) {
  const int r = blockIdx.y;
  int src_r = r;
  if (!is_dec) {
    const int n = min(R, max(0, *pend - pos[0]));
    const int kept = min(n, taps_cap);
    if (r >= kept) return;
    src_r = n - kept + r;
  }
  const int d8 = blockIdx.x * 256 + threadIdx.x;
  if (d8 * 8 >= D) return;
  reinterpret_cast<uint4*>(taps + ((size_t)r * Dflash2::NTAP + slot) * D)[d8] =
      reinterpret_cast<const uint4*>(h + (size_t)src_r * D)[d8];
}

static void* dalloc(Arena& a, size_t bytes, cudaStream_t st) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemsetAsync(p, 0, bytes, st));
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
    case 48: fn(std::integral_constant<int, 48>{}); return;
    case 64: fn(std::integral_constant<int, 64>{}); return;
    case 96: fn(std::integral_constant<int, 96>{}); return;
    case 128: fn(std::integral_constant<int, 128>{}); return;
    case 160: fn(std::integral_constant<int, 160>{}); return;
    case 192: fn(std::integral_constant<int, 192>{}); return;
    case 256: fn(std::integral_constant<int, 256>{}); return;
    case 512: fn(std::integral_constant<int, 512>{}); return;
    case 1024: fn(std::integral_constant<int, 1024>{}); return;
    case 1536: fn(std::integral_constant<int, 1536>{}); return;
    case 2048: fn(std::integral_constant<int, 2048>{}); return;
    default: VE_CHECK(false, "glimmer: unsupported padded row count %d", R);
  }
}

MuseGlimmer::MuseGlimmer(const std::string& dir, double arena_gb, Comm* comm)
    : arena_((size_t)(arena_gb * 1e9)), vb_(dir, arena_, loader_, glimmer_host_only()), comm_(comm) {
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  prefill_a4_ = glimmer_want_a4();
  const Json& c = vb_.config();
  D_ = (int)c["hidden_size"].as_int();
  L_ = (int)c["num_hidden_layers"].as_int();
  if (c.has("num_hidden_layers_converted")) L_ = std::min(L_, (int)c["num_hidden_layers_converted"].as_int());
  if (const char* lim = std::getenv("VE_LAYERS")) {
    L_ = std::min(L_, std::atoi(lim));
    std::fprintf(stderr, "[glimmer] VE_LAYERS=%d (debug: truncated model)\n", L_);
  }
  vocab_ = (int)c["vocab_size"].as_int();
  inter_ = (int)c["intermediate_size"].as_int();
  eps_ = (float)c["rms_norm_eps"].as_double();
  post_eps_ = c.has("post_norm_eps") ? (float)c["post_norm_eps"].as_double() : 1e-8f;
  theta_ = (float)c["rope_parameters"]["rope_theta"].as_double();
  qk_scale_ = c.has("qk_scale_factor") ? (float)c["qk_scale_factor"].as_double() : 1.f;
  out_mult_ = c.has("output_multiplier") ? (float)c["output_multiplier"].as_double() : 1.f;
  softcap_ = c.has("final_logit_softcapping") ? (float)c["final_logit_softcapping"].as_double() : 0.f;
  const int nh = (int)c["num_attention_heads"].as_int();
  const int nkv = (int)c["num_key_value_heads"].as_int();
  VE_CHECK(c["head_dim"].as_int() == glim::ATT_HD, "head_dim must be %d", glim::ATT_HD);
  VE_CHECK(c["sliding_window"].as_int() == glim::SWA_WIN, "sliding_window must be %d", glim::SWA_WIN);
  VE_CHECK(nh % nkv == 0 && nh / nkv <= glim::ATT_Q, "GQA group %d / %d", nh, nkv);
  VE_CHECK(D_ == 6656 || D_ == 4096 || D_ == 5120 || D_ == 6144, "hidden size %d: add instantiation", D_);

  if (vb_.index().has("tp")) {
    tp_ = (int)vb_.index()["tp"]["size"].as_int();
    rank_ = (int)vb_.index()["tp"]["rank"].as_int();
  }
  VE_CHECK(tp_ == 1 || (tp_ == 2 && comm_ && comm_->rank() == rank_), "weights are tp=%d rank %d but comm mismatch", tp_, rank_);
  VE_CHECK(tp_ == 1 || (size_t)MAX_ROWS * D_ * 4 <= comm_->slot_bytes(), "comm slot %zu B < %d rows x %d", comm_->slot_bytes(),
           MAX_ROWS, D_);
  inter_ /= tp_;
  qh_ = nh / tp_;
  kvh_ = nkv / tp_;
  if (const char* e = std::getenv("VE_MAX_ROWS")) mr_ = std::min(MAX_ROWS, std::atoi(e));
  VE_CHECK(mr_ >= 64 && mr_ % 64 == 0, "VE_MAX_ROWS=%d", mr_);

  auto mx8 = [&](const std::string& name) {
    Mx8Matrix m;
    if (prefill_a4_ || !vb_.has(name + ".mx8")) return m;
    const VTensor& t = vb_.get(name + ".mx8");
    m.w = vb_.dev<uint8_t>(name + ".mx8");
    m.s = vb_.dev<uint8_t>(name + ".mx8s");
    m.n = (int)t.shape[0];
    m.k = (int)t.shape[1];
    return m;
  };
  auto repack_nv = [&](const Fp4Matrix& src) {
    Fp4Matrix dst{};
    if (!prefill_a4_ || !src.w) return dst;
    const size_t ntiles = (size_t)(src.n / 16) * (src.k / 64);
    uint8_t* w = static_cast<uint8_t*>(arena_.alloc(ntiles * 512));
    fp4_a4::repack_frag_to_native<<<(unsigned)ntiles, 256, 0, st_>>>(src.w, w, ntiles);
    dst = src;
    dst.w = w;
    return dst;
  };
  auto repack_lt = [&](const Fp4Matrix& src) {
    fp4_lt::LtMatrix dst{};
    if (!prefill_a4_ || !src.w) return dst;
    uint8_t* w = static_cast<uint8_t*>(arena_.alloc((size_t)src.n * (src.k / 2)));
    uint8_t* s = static_cast<uint8_t*>(dalloc(arena_, fp4_lt::scale_bytes(src.n, src.k), st_));
    fp4_lt::repack_frag_to_lt<<<dim3(src.k / 64, src.n / 16), 64, 0, st_>>>(src, w, s);
    dst.w = w; dst.s = s; dst.scale2 = src.scale2; dst.n = src.n; dst.k = src.k;
    return dst;
  };

  for (int l = 0; l < L_; l++) {
    const std::string lp = P + "layers." + std::to_string(l) + ".";
    const std::string sa = lp + "self_attn.";
    Layer y{};
    y.is_swa = c["layer_types"][l].as_str() == "sliding_attention";
    y.use_rope = c.has("layer_rope_theta") ? (c["layer_rope_theta"][l].as_double() > 0.0) : y.is_swa;
    y.si = y.is_swa ? nswa_++ : -1;
    y.gi = y.is_swa ? -1 : nglobal_++;
    y.in_norm = vb_.dev<float>(lp + "input_layernorm.weight");
    y.post_attn_norm = vb_.dev<float>(lp + "post_attention_layernorm.weight");
    y.pre_ffn_norm = vb_.dev<float>(lp + "pre_feedforward_layernorm.weight");
    y.post_ffn_norm = vb_.dev<float>(lp + "post_feedforward_layernorm.weight");
    y.qkvg = vb_.fp4(sa + "qkvg_proj");
    y.o = vb_.fp4(sa + "o_proj.weight");
    y.gate_up = vb_.fp4(lp + "mlp.gate_up");
    y.down = vb_.fp4(lp + "mlp.down_proj.weight");
    if (prefill_a4_) {
      y.qkvg_lt = repack_lt(y.qkvg);
      y.o_lt = repack_lt(y.o);
      y.gate_up_lt = repack_lt(y.gate_up);
      y.down_lt = repack_lt(y.down);
    } else {
      y.qkvg_nv = repack_nv(y.qkvg);
      y.o_nv = repack_nv(y.o);
      y.gate_up_nv = repack_nv(y.gate_up);
      y.down_nv = repack_nv(y.down);
    }
    y.qkvg8 = mx8(sa + "qkvg_proj");
    y.o8 = mx8(sa + "o_proj.weight");
    y.gate_up8 = mx8(lp + "mlp.gate_up");
    y.down8 = mx8(lp + "mlp.down_proj.weight");
    const int exp_qkvg = (2 * qh_ + 2 * kvh_) * glim::ATT_HD;
    VE_CHECK(y.qkvg.n == exp_qkvg && y.o.k == qh_ * glim::ATT_HD, "%s attn shape mismatch", lp.c_str());
    VE_CHECK(y.gate_up.n == 2 * inter_ && y.down.k == inter_, "%s MLP shape mismatch", lp.c_str());
    layers_.push_back(y);
  }

  final_norm_ = vb_.dev<float>(P + "norm.weight");
  lm_head_ = vb_.fp4("lm_head.weight");
  if (prefill_a4_) lm_head_lt_ = repack_lt(lm_head_);
  if (prefill_a4_) VE_CUDA(cudaStreamSynchronize(st_));
  vocab_local_ = lm_head_.n;
  vocab_off_ = rank_ * vocab_local_;
  embed_ = vb_.dev<__nv_bfloat16>(P + "embed_tokens.weight");

  // Per-slot state (+1 pad slot for batched decode)
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::atoi(e);
  VE_CHECK(nslots_ >= 1 && nslots_ <= MAX_SEQ_SLOTS, "VE_SLOTS must be 1..%d", MAX_SEQ_SLOTS);
  const size_t nal = (size_t)nslots_ + 1;
  sh_.assign(nal, SlotHost{});

  // SWA ring buffers: [nswa][nal][SWA_RING][kvh * 128] f16 for K and V (+ pre-packed FP8 shadow for TC prefill/C16)
  swa_slot_bytes_ = (size_t)glim::SWA_RING * kvh_ * glim::ATT_HD * sizeof(__half);
  swa_layer_stride_ = nal * (size_t)glim::SWA_RING * kvh_ * glim::ATT_HD;
  if (nswa_ > 0) {
    const size_t swa_b = (size_t)nswa_ * swa_layer_stride_ * sizeof(__half);
    swa_k_ = static_cast<__half*>(dalloc(arena_, swa_b, st_));
    swa_v_ = static_cast<__half*>(dalloc(arena_, swa_b, st_));
    if (prefill_a4_) {
      const size_t swa_b8 = (size_t)nswa_ * swa_layer_stride_;
      swa_k8_ = static_cast<uint8_t*>(dalloc(arena_, swa_b8, st_));
      swa_vt8_ = static_cast<uint8_t*>(dalloc(arena_, swa_b8, st_));
    }
  }

  // RoPE inverse frequencies (full 128 head_dim -> 64 pairs)
  {
    float inv[glim::ATT_HD / 2];
    for (int j = 0; j < glim::ATT_HD / 2; j++)
      inv[j] = (float)(1.0 / std::pow((double)theta_, 2.0 * j / (double)glim::ATT_HD));
    rope_inv_freq_ = static_cast<float*>(dalloc(arena_, sizeof inv, st_));
    VE_CUDA(cudaMemcpyAsync(rope_inv_freq_, inv, sizeof inv, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
  }

  att_part_ = static_cast<float*>(dalloc(arena_, (size_t)glim::ATT_PART_ROWS * qh_ * glim::ATT_PART * 4, st_));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_part<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_part<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_prefill_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::PF_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_prefill_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::PF_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_prefill_fp8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::PF8_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glim::attn_prefill_fp8<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glim::PF8_SMEM));
  if (const char* e = std::getenv("VE_ATT_TC")) att_tc_ = std::atoi(e) != 0;
  att_tc_ = att_tc_ && (qh_ / kvh_ == 16);

  // Scratch buffers
  const size_t qkvg_w = (size_t)(2 * qh_ + 2 * kvh_) * glim::ATT_HD;
  const size_t FW = std::max({qkvg_w, (size_t)2 * inter_, (size_t)D_});
  const size_t TW = std::max({(size_t)qh_ * glim::ATT_HD, (size_t)inter_, (size_t)D_});
  const size_t YW = std::max((size_t)D_, (size_t)qh_ * glim::ATT_HD);
  h_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4, st_));
  f_a = static_cast<float*>(dalloc(arena_, (size_t)mr_ * FW * 4, st_));
  f_q = static_cast<float*>(dalloc(arena_, (size_t)mr_ * YW * 4, st_));
  f_g = static_cast<float*>(dalloc(arena_, (size_t)mr_ * qh_ * glim::ATT_HD * 4, st_));
  y_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * YW * 4, st_));
  x16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * D_ * 2, st_));
  t16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * TW * 2, st_));
  x16_last_ = static_cast<__half*>(dalloc(arena_, (size_t)D_ * 2, st_));
  logits_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * vocab_local_ * 4, st_));
  argmax_dev_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4, st_));
  pick_pos_dev_ = static_cast<int*>(dalloc(arena_, 4, st_));
  cand_local_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4 + 4096, st_));
  cand_remote_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4 + 4096, st_));
  rs_dev_ = static_cast<ops::RowSample*>(dalloc(arena_, MAX_DEC * sizeof(ops::RowSample), st_));
  in_dev_ = static_cast<int*>(dalloc(arena_, IN_INTS * 4, st_));
  pend_ = in_dev_ + IN_CTL + CTL_PEND;
  VE_CUDA(cudaMallocHost(&in_host_, IN_INTS * 4));
  std::fill(in_host_, in_host_ + IN_INTS, 0);

  // Vision tower (VE_VISION, ViT-G/14)
  img_stage_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)mr_ * D_ * 2, st_));
  img_rows_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4, st_));
  if (rank_ == 0) {
    if (const char* e = std::getenv("VE_VISION"); e && *e) {
      std::string vdir(e);
      if (vdir.size() >= 2 && vdir[0] == '~' && vdir[1] == '/') {
        if (const char* home = std::getenv("HOME")) vdir = std::string(home) + vdir.substr(1);
      }
      const char* mt = std::getenv("VE_VISION_MAX_TOKENS");
      vis_ = std::make_unique<VisionTower>(vdir, arena_, loader_, mt ? std::atoi(mt) : 4096);
      VE_CHECK(vis_->out_dim() == D_, "VE_VISION: embedding width %d != model D %d", vis_->out_dim(), D_);
    }
  }

  // DFlash2 block drafter (VE_DFLASH)
  if (const char* e = std::getenv("VE_DFLASH"); e && *e) {
    std::string ddir(e);
    if (ddir.size() >= 2 && ddir[0] == '~' && ddir[1] == '/') {
      if (const char* home = std::getenv("HOME")) ddir = std::string(home) + ddir.substr(1);
    }
    const bool df_softcap = std::getenv("VE_DF_SOFTCAP") != nullptr;
    df_ = std::make_unique<Dflash2>(ddir, "", embed_, vocab_, nslots_, arena_, loader_, st_, rank_, tp_, comm_, lm_head_,
                                    df_softcap ? out_mult_ : 1.f, df_softcap ? softcap_ : 0.f, prefill_a4_, lm_head_lt_);
    VE_CHECK(df_->hidden_size() == D_, "VE_DFLASH hidden_size %d != model D %d", df_->hidden_size(), D_);
    taps_cap_ = std::max(Dflash2::ABSORB_MAX, MAX_DEC);
    taps_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)taps_cap_ * Dflash2::NTAP * D_ * 2, st_));
    if (df_->tree_mode()) {
      tree_rope_dev_ = static_cast<int*>(dalloc(arena_, MAX_DEC * 4, st_));
      tree_base_dev_ = static_cast<int*>(dalloc(arena_, MAX_DEC * 4, st_));
      tree_end_dev_ = static_cast<int*>(dalloc(arena_, MAX_DEC * 4, st_));
      tree_mask_dev_ = static_cast<uint16_t*>(dalloc(arena_, MAX_DEC * 2, st_));
      tree_compact_dev_ = dalloc(arena_, Dflash2::NBMAX * sizeof(glim::TreeCompactDesc), st_);
    }
  }

  kv_.pool = true;
  if (const char* e = std::getenv("VE_PREFIX_POOL")) kv_.pool = std::atoi(e) != 0;
  nsnap_ = std::min(16, kv_.pool ? 4 * nslots_ : 2 * nslots_);
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::atoi(e);
  snap_bytes_ = (size_t)nswa_ * 2 * swa_slot_bytes_ + (size_t)vocab_local_ * 4 + (df_ ? df_->ctx_bytes() : 0);
  if (nsnap_ > 0) snaps_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)nsnap_ * snap_bytes_, st_));
  snap_host_.assign(nsnap_, SnapHost{});

  if (std::getenv("VE_NO_GRAPHS")) use_graphs_ = false;
  if (const char* e = std::getenv("VE_PREFILL_FP8")) prefill_fp8_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_AR16")) ar16_ = std::atoi(e) != 0;
  if (prefill_a4_) prefill_fp8_ = false;
  if (!layers_[0].gate_up8.n) prefill_fp8_ = false;
  if (prefill_a4_) {
    const int KX = std::max({D_, qh_ * glim::ATT_HD, inter_});
    xq4_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * (KX / 2), st_));
    const size_t sb = std::max((size_t)mr_ * fp4_a4::qs_ld(KX), fp4_lt::scale_bytes(mr_, KX));
    xs4_ = static_cast<uint8_t*>(dalloc(arena_, sb, st_));
    xs2_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * 4, st_));
    fp4_a4::set_gemm_attrs();
    logits_bf_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)MAX_DEC * vocab_local_ * 2, st_));
    lt_ws_ = dalloc(arena_, fp4_lt::Runner::WS_BYTES, st_);
    lt_.init(lt_ws_, fp4_lt::Runner::WS_BYTES);
    if (!layers_.empty()) {
      // Pre-tune common prefill & decode shapes at load so cold prompts pay zero autotune latency
      for (int tr : {20, 24, 28, 32, 48, 64, 96, 128, 160, 192, 256, 2048}) {
        if (tr > mr_) continue;
        lt_.tune(layers_[0].qkvg_lt, xq4_, xs4_, f_a, tr, st_);
        lt_.tune(layers_[0].o_lt, xq4_, xs4_, y_, tr, st_);
        lt_.tune(layers_[0].gate_up_lt, xq4_, xs4_, f_a, tr, st_);
        lt_.tune(layers_[0].down_lt, xq4_, xs4_, y_, tr, st_);
        if (tr <= MAX_DEC && lm_head_lt_.w) lt_.tune(lm_head_lt_, xq4_, xs4_, logits_bf_, tr, st_);
      }
    }
  }
  if (prefill_fp8_) {
    const size_t KX = std::max({(size_t)D_, (size_t)qh_ * glim::ATT_HD, (size_t)inter_});
    xq8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * KX, st_));
    xs8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * KX / 32, st_));
    VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  }
  ve::l2::pin_stream(st_, h_, 2ull << 20, "glimmer");

  if (tp_ > 1) {
    char fp[240] = {}, peer[240] = {};
    std::snprintf(fp, sizeof fp, "glimmer proto %d slots %d mr %d layers %d df %d att_tc %d a4 %d fp8 %d ar16 %d pool %d snaps %d",
                  PROTO_VERSION, nslots_, mr_, L_, (int)(df_ != nullptr), (int)att_tc_, (int)prefill_a4_, (int)prefill_fp8_,
                  (int)ar16_, (int)kv_.pool, nsnap_);
    if (rank_ == 0) { comm_->send_host(fp, sizeof fp); comm_->recv_host(peer, sizeof peer); }
    else { comm_->recv_host(peer, sizeof peer); comm_->send_host(fp, sizeof fp); }
    VE_CHECK(!std::strcmp(fp, peer), "rank mismatch: this rank '%s', peer '%s'", fp, peer);
  }

  steer_.init(L_, D_, mr_, nslots_);
  if (tp_ == 1) {
    std::vector<uint8_t> raw;
    if (steer_.read_env_bytes(raw)) steer_.load_bytes(raw.data(), raw.size(), st_);
  } else if (rank_ == 0) {
    std::vector<uint8_t> raw;
    steer_.read_env_bytes(raw);
    const uint32_t sz = (uint32_t)raw.size();
    comm_->send_host(&sz, sizeof sz);
    if (sz) { comm_->send_host(raw.data(), sz); steer_.load_bytes(raw.data(), sz, st_); }
  } else {
    uint32_t sz = 0;
    comm_->recv_host(&sz, sizeof sz);
    if (sz) {
      std::vector<uint8_t> raw(sz);
      comm_->recv_host(raw.data(), sz);
      steer_.load_bytes(raw.data(), sz, st_);
    }
  }

  persist_init(dir);
  size_context(nglobal_);
  std::fprintf(stderr, "[glimmer] %d layers (%d SWA-2048, %d Global NoPE), D %d, MLP %d/rank, tp %d, a4 %d, fp8 %d, slots %d, arena %.2f GB / %.2f GB\n",
               L_, nswa_, nglobal_, D_, inter_, tp_, (int)prefill_a4_, (int)prefill_fp8_, nslots_, arena_.used() / 1e9, arena_.reserved() / 1e9);
}

MuseGlimmer::~MuseGlimmer() {
  if (pw_.joinable()) pw_.join();
  if (st_) cudaStreamSynchronize(st_);
  if (pw_st_) cudaStreamDestroy(pw_st_);
  if (st_) cudaStreamDestroy(st_);
  if (in_host_) cudaFreeHost(in_host_);
  if (kv_pt_host_) cudaFreeHost(kv_pt_host_);
  if (pst_) cudaFreeHost(pst_);
  if (pwst_) cudaFreeHost(pwst_);
  if (psnap_h_) cudaFreeHost(psnap_h_);
  if (psnap_ld_) cudaFreeHost(psnap_ld_);
  if (mask_bits_dev_) cudaFree(mask_bits_dev_);
  if (pen_dev_) cudaFree(pen_dev_);
}

void MuseGlimmer::size_context(int ng_global) {
  const Json& c = vb_.config();
  const int native = c.has("max_position_embeddings") ? (int)c["max_position_embeddings"].as_int() : 262144;
  int want = native;
  if (const char* e = std::getenv("VE_MAX_POS"); e && *e) want = std::min(native, std::atoi(e));
  want = std::max(glim::KV_PG, (want / glim::KV_PG) * glim::KV_PG);
  const size_t nal = (size_t)nslots_ + 1;
  const size_t E = (size_t)kvh_ * glim::ATT_HD;
  kv_ps_ = (size_t)glim::KV_PG * E;
  const int ng = std::max(1, ng_global);
  const bool use_kv8 = prefill_a4_ && att_tc_;
  if (const char* e = std::getenv("VE_KV_FP8"); e && std::atoi(e) != 0 && use_kv8) kv_fp8_only_ = true;
  const size_t page_b = (size_t)ng * 2 * kv_ps_ * (kv_fp8_only_ ? 1 : (sizeof(__half) + (use_kv8 ? 1 : 0)));
  const size_t fixed = nal * ((size_t)want / glim::KV_PG) * 4 + (64ull << 20);
  const char* r = std::getenv("VE_MEM_RESERVE_GB");
  const double reserve = (r ? std::atof(r) : 4.0) * 1e9;
  const size_t arena_room = arena_.cap() > arena_.reserved() ? arena_.cap() - arena_.reserved() : 0;
  const size_t avail = mem_available();
  const double mem_room = avail ? (double)avail - reserve : 1e30;
  const double room = std::min((double)arena_room, mem_room);
  long long pages = room > (double)fixed ? (long long)((room - (double)fixed) / (double)page_b) : 0;
  if (const char* e = std::getenv("VE_KV_TOKENS"); e && *e) {
    const long long req = (std::atoll(e) + glim::KV_PG - 1) / glim::KV_PG;
    pages = std::min(pages, req);
  }
  if (tp_ > 1) {
    long long peer = 0;
    if (rank_ == 0) { comm_->send_host(&pages, sizeof pages); comm_->recv_host(&peer, sizeof peer); }
    else { comm_->recv_host(&peer, sizeof peer); comm_->send_host(&pages, sizeof pages); }
    pages = std::min(pages, peer);
  }
  const long long mp = std::min<long long>(want, pages * (long long)glim::KV_PG);
  VE_CHECK(mp >= 4096 && pages >= 8, "KV pool of %lld pages (%lld tokens): %.1f GB room", pages,
           pages * (long long)glim::KV_PG, room / 1e9);
  max_pos_ = (int)mp;
  kv_pages_ = (int)pages;
  kv_maxpg_ = (max_pos_ + glim::KV_PG - 1) / glim::KV_PG;
  kv_pt_dev_ = static_cast<int*>(dalloc(arena_, nal * kv_maxpg_ * 4, st_));
  VE_CUDA(cudaMallocHost(&kv_pt_host_, nal * kv_maxpg_ * 4));
  std::memset(kv_pt_host_, 0, nal * kv_maxpg_ * 4);
  kv_ls_ = (size_t)kv_pages_ * kv_ps_;
  if (!kv_fp8_only_) {
    const size_t kv_b = (size_t)ng * kv_ls_ * sizeof(__half);
    uint8_t* base = static_cast<uint8_t*>(arena_.alloc(2 * kv_b));
    kcache_ = reinterpret_cast<__half*>(base);
    vcache_ = reinterpret_cast<__half*>(base + kv_b);
  }
  if (use_kv8) {
    const size_t kv_b8 = (size_t)ng * kv_ls_;
    k8_ = static_cast<uint8_t*>(dalloc(arena_, kv_b8, st_));
    vt8_ = static_cast<uint8_t*>(dalloc(arena_, kv_b8, st_));
  }
  kv_.init(kv_pages_, (int)nal, glim::KV_PG);
  std::fprintf(stderr, "[glimmer] global KV pool %d pages = %lld tokens (%.2f GB, %s), window %d (native %d), pool=%d\n",
               kv_pages_, (long long)kv_pages_ * glim::KV_PG, (double)kv_pages_ * page_b / 1e9,
               kv_fp8_only_ ? "fp8-only" : (use_kv8 ? "fp16+fp8" : "fp16"), max_pos_, native, (int)kv_.pool);
}

void MuseGlimmer::kv_reserve(const std::vector<KvPages::Need>& need) {
  std::vector<char> dirty;
  try { kv_.reserve(need, dirty); } catch (const std::exception& e) { VE_CHECK(false, "%s", e.what()); }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_upload(dirty);
}

void MuseGlimmer::kv_upload(const std::vector<char>& dirty) {
  for (int s = 0; s < (int)dirty.size(); s++) {
    if (!dirty[s]) continue;
    int* row = kv_pt_host_ + (size_t)s * kv_maxpg_;
    const auto& v = kv_.table(s);
    for (int i = 0; i < kv_maxpg_; i++) row[i] = i < (int)v.size() ? v[i] : 0;
    VE_CUDA(cudaMemcpyAsync(kv_pt_dev_ + (size_t)s * kv_maxpg_, row, (size_t)kv_maxpg_ * 4, cudaMemcpyHostToDevice, st_));
  }
}

void MuseGlimmer::kv_copy(const std::vector<KvPages::Copy>& cp) {
  const size_t bytes = kv_ps_ * sizeof(__half);
  for (const auto& c : cp)
    for (int q = 0; q < nglobal_; q++) {
      if (kcache_) {
        __half* kc = kcache_ + (size_t)q * kv_ls_;
        __half* vc = vcache_ + (size_t)q * kv_ls_;
        VE_CUDA(cudaMemcpyAsync(kc + (size_t)c.dst * kv_ps_, kc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(vc + (size_t)c.dst * kv_ps_, vc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
      }
      if (k8_) {
        uint8_t* k8 = k8_ + (size_t)q * kv_ls_;
        uint8_t* vt8 = vt8_ + (size_t)q * kv_ls_;
        VE_CUDA(cudaMemcpyAsync(k8 + (size_t)c.dst * kv_ps_, k8 + (size_t)c.src * kv_ps_, kv_ps_, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(vt8 + (size_t)c.dst * kv_ps_, vt8 + (size_t)c.src * kv_ps_, kv_ps_, cudaMemcpyDeviceToDevice, st_));
      }
    }
}

void MuseGlimmer::seq_park(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_PARK, {}, n, seq);
  std::vector<char> dirty;
  kv_.park(slot_, seq, n, dirty);
  kv_upload(dirty);
}

void MuseGlimmer::seq_map(int seq, int n, bool move, int src_slot) {
  if (leader()) send_cmd(CMD_SEQ_MAP, {move ? 1 : 0, src_slot}, n, seq);
  std::vector<char> dirty;
  std::vector<KvPages::Copy> cp;
  try { cp = kv_.map(slot_, seq, n, move, dirty, src_slot); } catch (const std::exception& e) { VE_CHECK(false, "%s", e.what()); }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_copy(cp);
  kv_upload(dirty);
  VE_CUDA(cudaStreamSynchronize(st_));
}

void MuseGlimmer::seq_cut(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_CUT, {}, n, seq);
  kv_.cut(seq, n);
}

void MuseGlimmer::seq_order(const std::vector<std::pair<int, int>>& steps) {
  std::vector<int> flat;
  for (const auto& st : steps) { flat.push_back(st.first); flat.push_back(st.second); }
  if (leader()) send_cmd(CMD_SEQ_ORDER, flat, 0);
  kv_.set_order(steps);
}

std::vector<std::pair<int, int>> MuseGlimmer::seq_evicted() {
  std::vector<std::pair<int, int>> r;
  r.swap(kv_evicted_);
  return r;
}

void MuseGlimmer::seq_clear() {
  if (leader()) send_cmd(CMD_SEQ_CLEAR, {}, 0);
  std::vector<char> dirty;
  kv_.clear(dirty);
  kv_evicted_.clear();
  kv_upload(dirty);
}

int MuseGlimmer::kv_resident(int slot) const {
  return slot >= 0 && slot <= nslots_ ? kv_.ext(slot) : 0;
}

template <int R>
void MuseGlimmer::set_attrs() {
  if (attrs_set_[R]) return;
  if constexpr (R <= 8) {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<R>()));
  } else if constexpr (R <= DENSE_MAX) {
    constexpr int MT = R > 16 ? 4 : 2;
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<R, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)fp4_st_smem<R, MT>()));
  } else {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  }
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
  if constexpr (R >= 20) {
    if (prefill_a4_ && !layers_.empty()) {
      lt_.tune(layers_[0].qkvg_lt, xq4_, xs4_, f_a, R, st_);
      lt_.tune(layers_[0].o_lt, xq4_, xs4_, y_, R, st_);
      lt_.tune(layers_[0].gate_up_lt, xq4_, xs4_, f_a, R, st_);
      lt_.tune(layers_[0].down_lt, xq4_, xs4_, y_, R, st_);
      if constexpr (R <= MAX_DEC) {
        if (lm_head_lt_.w) lt_.tune(lm_head_lt_, xq4_, xs4_, logits_bf_, R, st_);
      }
    }
  }
  attrs_set_[R] = true;
}

template <int R>
void MuseGlimmer::gemm(const Fp4Matrix& m, const __half* x, float* y) {
  if constexpr (R <= 8) {
    launch_pdl(fp4_gemm_dense<R>, dim3(m.n / 16), dim3(FP4_THREADS), fp4_smem<R>(), st_, m, x, y);
  } else if constexpr (R <= DENSE_MAX) {
    constexpr int MT = R > 16 ? 4 : 2;
    launch_pdl(fp4_gemm_dense_st<R, MT>, dim3((m.n / 16 + MT - 1) / MT), dim3(128 * MT), fp4_st_smem<R, MT>(), st_, m, x, y);
  } else {
    fp4_gemm_wide<<<dim3((R + 63) / 64, (m.n + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(m, x, R, y);
  }
}

template <int R, bool IS_DEC>
void MuseGlimmer::gemm_l(const Fp4Matrix& m, const Fp4Matrix& m_nv, const Mx8Matrix& m8, const __half* x, float* y) {
  if constexpr (R >= 48) {
    if (prefill_a4_ && m_nv.w) {
      fp4_a4::launch_gemm(st_, m_nv, x, R, xq4_, xs4_, xs2_, y);
      return;
    }
  }
  if (fast_pf(R, IS_DEC) && m8.n) {
    const size_t n = (size_t)R * m8.k;
    fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
    fp8::gemm_wide2<<<dim3((R + 127) / 128, (m8.n + fp8::M2 * 16 - 1) / (fp8::M2 * 16)), 256, fp8::SMEM2, st_>>>(m8, xq8_, xs8_, R, y);
    return;
  }
  gemm<R>(m, x, y);
}

void MuseGlimmer::emit(const std::string& name, const float* p, size_t n) {
  if (!trace) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  const int row = std::min(trace_row, std::max(cur_trace_R_ - 1, 0));
  trace(name, p + (size_t)row * n, n);
}

void MuseGlimmer::fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens) {
  for (int r = 0; r < R; r++) {
    in_host_[r0 + r] = tokens[r];
    in_host_[MR + r0 + r] = pos0 + r;
    in_host_[2 * MR + r0 + r] = slot;
    in_host_[3 * MR + r0 + r] = pos0;
  }
}

void MuseGlimmer::fill_ctl(int pend) {
  int* c = in_host_ + IN_CTL;
  std::fill(c, c + CTL_INTS, 0);
  c[CTL_PEND] = pend;
}

void MuseGlimmer::stage_in(int R) {
  VE_CUDA(cudaMemcpy2DAsync(in_dev_, (size_t)MR * 4, in_host_, (size_t)MR * 4, (size_t)R * 4, 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(in_dev_ + IN_CTL, in_host_ + IN_CTL, CTL_INTS * 4, cudaMemcpyHostToDevice, st_));
}

template <int R, bool IS_DEC>
void MuseGlimmer::sandwich_norm(float* h, bool add, const float* post_w, const float* next_w, bool next_centered,
                                __half* xn, const std::string& name) {
  CommFinish cf;
  if (add && tp_ > 1) {
    const bool f16 = !IS_DEC && ar16_;
    if (f16) comm_->allreduce_post_f16(y_, (size_t)R * D_, st_);
    else comm_->allreduce_post(y_, (size_t)R * D_, st_);
    cf = comm_->finish_desc(f16);
  }
  const float* y = add ? y_ : nullptr;
  float* ys = (add && trace) ? f_q : nullptr;
  switch (D_ / 256) {
    case 16: glim::sandwich_add_norm<16><<<R, 256, 0, st_>>>(h, y, cf, post_w, post_eps_, next_w, eps_, next_centered, xn, ys); break;
    case 20: glim::sandwich_add_norm<20><<<R, 256, 0, st_>>>(h, y, cf, post_w, post_eps_, next_w, eps_, next_centered, xn, ys); break;
    case 24: glim::sandwich_add_norm<24><<<R, 256, 0, st_>>>(h, y, cf, post_w, post_eps_, next_w, eps_, next_centered, xn, ys); break;
    case 26: glim::sandwich_add_norm<26><<<R, 256, 0, st_>>>(h, y, cf, post_w, post_eps_, next_w, eps_, next_centered, xn, ys); break;
    default: VE_CHECK(false, "sandwich_norm: D=%d", D_);
  }
  if (add) emit(name, ys, D_);
}

template <int R, bool IS_DEC>
void MuseGlimmer::attn_block(const Layer& y, const int* pos) {
  const bool tc = (R >= 48) && att_tc_;
  if constexpr (R >= 20) {
    if (prefill_a4_ && y.qkvg_lt.w) {
      auto* fa_bf = reinterpret_cast<__nv_bfloat16*>(f_a);
      auto* y_bf = reinterpret_cast<__nv_bfloat16*>(y_);
      const bool use_fp8_att = tc && (y.is_swa ? (swa_k8_ != nullptr) : (k8_ != nullptr));
      __half* fq16 = use_fp8_att ? reinterpret_cast<__half*>(f_q) : nullptr;
      __half* fg16 = use_fp8_att ? reinterpret_cast<__half*>(f_g) : nullptr;
      const bool use_tree = IS_DEC && tree_active_;
      const int* rp_dev = use_tree ? tree_rope_dev_ : nullptr;
      const uint16_t* tm_dev = use_tree ? tree_mask_dev_ : nullptr;
      const int* tb_dev = use_tree ? tree_base_dev_ : nullptr;
      const int* te_dev = use_tree ? tree_end_dev_ : nullptr;
      lt_.run(y.qkvg_lt, xq4_, xs4_, fa_bf, R, st_);
      if (y.is_swa) {
        __half* kc = swa_k_ + (size_t)y.si * swa_layer_stride_;
        __half* vc = swa_v_ + (size_t)y.si * swa_layer_stride_;
        uint8_t* sk8 = swa_k8_ ? (swa_k8_ + (size_t)y.si * swa_layer_stride_) : nullptr;
        uint8_t* svt8 = swa_vt8_ ? (swa_vt8_ + (size_t)y.si * swa_layer_stride_) : nullptr;
        glim::qkvg_prep_bf16<true><<<dim3(qh_ + kvh_, R), glim::ATT_HD, 0, st_>>>(
            fa_bf, xs2_, qh_, kvh_, pos, rope_inv_freq_, eps_, qk_scale_, y.use_rope, f_q, f_g, kc, vc, nullptr, 0, 0,
            fq16, fg16, sk8, svt8, rp_dev);
        if (use_fp8_att) {
          glim::attn_prefill_fp8<true><<<dim3((R + 7) / 8, kvh_), 256, glim::PF8_SMEM, st_>>>(
              fq16, fg16, sk8, svt8, nullptr, 0, 0, pos, R, qh_, kvh_, t16_, tm_dev, tb_dev, te_dev, rp_dev);
        } else {
          glim::launch_attn<true>(st_, R, f_q, f_g, kc, vc, nullptr, 0, 0, pos, qh_, kvh_, att_part_, t16_, tc,
                                  nullptr, nullptr, false, tm_dev, tb_dev, te_dev, rp_dev);
        }
      } else {
        __half* kc = kcache_ ? (kcache_ + (size_t)y.gi * kv_ls_) : nullptr;
        __half* vc = vcache_ ? (vcache_ + (size_t)y.gi * kv_ls_) : nullptr;
        uint8_t* gk8 = k8_ ? (k8_ + (size_t)y.gi * kv_ls_) : nullptr;
        uint8_t* gvt8 = vt8_ ? (vt8_ + (size_t)y.gi * kv_ls_) : nullptr;
        glim::qkvg_prep_bf16<false><<<dim3(qh_ + kvh_, R), glim::ATT_HD, 0, st_>>>(
            fa_bf, xs2_, qh_, kvh_, pos, rope_inv_freq_, eps_, qk_scale_, y.use_rope, f_q, f_g, kc, vc, kv_pt_dev_,
            kv_maxpg_, kv_ps_, fq16, fg16, gk8, gvt8, rp_dev);
        if (use_fp8_att) {
          glim::attn_prefill_fp8<false><<<dim3((R + 7) / 8, kvh_), 256, glim::PF8_SMEM, st_>>>(
              fq16, fg16, gk8, gvt8, kv_pt_dev_, kv_maxpg_, kv_ps_, pos, R, qh_, kvh_, t16_, tm_dev, tb_dev, te_dev, rp_dev);
        } else {
          glim::launch_attn<false>(st_, R, f_q, f_g, kc, vc, kv_pt_dev_, kv_maxpg_, kv_ps_, pos, qh_, kvh_, att_part_,
                                   t16_, tc, gk8, gvt8, kv_fp8_only_, tm_dev, tb_dev, te_dev, rp_dev);
        }
      }
      fp4_lt::quant_rows_lt<<<R, 256, 0, st_>>>(t16_, R, qh_ * glim::ATT_HD, xq4_, xs4_, xs2_);
      lt_.run(y.o_lt, xq4_, xs4_, y_bf, R, st_);
      return;
    }
  }
  const bool use_tree = IS_DEC && tree_active_;
  const int* rp_dev = use_tree ? tree_rope_dev_ : nullptr;
  const uint16_t* tm_dev = use_tree ? tree_mask_dev_ : nullptr;
  const int* tb_dev = use_tree ? tree_base_dev_ : nullptr;
  const int* te_dev = use_tree ? tree_end_dev_ : nullptr;
  gemm_l<R, IS_DEC>(y.qkvg, y.qkvg_nv, y.qkvg8, x16_, f_a);
  if (y.is_swa) {
    __half* kc = swa_k_ + (size_t)y.si * swa_layer_stride_;
    __half* vc = swa_v_ + (size_t)y.si * swa_layer_stride_;
    uint8_t* sk8 = swa_k8_ ? (swa_k8_ + (size_t)y.si * swa_layer_stride_) : nullptr;
    uint8_t* svt8 = swa_vt8_ ? (swa_vt8_ + (size_t)y.si * swa_layer_stride_) : nullptr;
    glim::qkvg_prep<true><<<dim3(qh_ + kvh_, R), glim::ATT_HD, 0, st_>>>(
        f_a, qh_, kvh_, pos, rope_inv_freq_, eps_, qk_scale_, y.use_rope, f_q, f_g, kc, vc, nullptr, 0, 0, sk8, svt8, rp_dev);
    glim::launch_attn<true>(st_, R, f_q, f_g, kc, vc, nullptr, 0, 0, pos, qh_, kvh_, att_part_, t16_, tc,
                            nullptr, nullptr, false, tm_dev, tb_dev, te_dev, rp_dev);
  } else {
    __half* kc = kcache_ ? (kcache_ + (size_t)y.gi * kv_ls_) : nullptr;
    __half* vc = vcache_ ? (vcache_ + (size_t)y.gi * kv_ls_) : nullptr;
    uint8_t* gk8 = k8_ ? (k8_ + (size_t)y.gi * kv_ls_) : nullptr;
    uint8_t* gvt8 = vt8_ ? (vt8_ + (size_t)y.gi * kv_ls_) : nullptr;
    glim::qkvg_prep<false><<<dim3(qh_ + kvh_, R), glim::ATT_HD, 0, st_>>>(
        f_a, qh_, kvh_, pos, rope_inv_freq_, eps_, qk_scale_, y.use_rope, f_q, f_g, kc, vc, kv_pt_dev_, kv_maxpg_,
        kv_ps_, gk8, gvt8, rp_dev);
    glim::launch_attn<false>(st_, R, f_q, f_g, kc, vc, kv_pt_dev_, kv_maxpg_, kv_ps_, pos, qh_, kvh_, att_part_, t16_,
                             tc, gk8, gvt8, kv_fp8_only_, tm_dev, tb_dev, te_dev, rp_dev);
  }
  gemm_l<R, IS_DEC>(y.o, y.o_nv, y.o8, t16_, y_);
}

template <int R, bool IS_DEC>
void MuseGlimmer::mlp_block(const Layer& y) {
  if constexpr (R >= 20) {
    if (prefill_a4_ && y.gate_up_lt.w) {
      auto* fa_bf = reinterpret_cast<__nv_bfloat16*>(f_a);
      auto* y_bf = reinterpret_cast<__nv_bfloat16*>(y_);
      lt_.run(y.gate_up_lt, xq4_, xs4_, fa_bf, R, st_);
      glim::silu_mul_bf16_a4<<<R, 256, 0, st_>>>(fa_bf, xs2_, inter_, xq4_, xs4_, xs2_);
      lt_.run(y.down_lt, xq4_, xs4_, y_bf, R, st_);
      return;
    }
  }
  gemm_l<R, IS_DEC>(y.gate_up, y.gate_up_nv, y.gate_up8, x16_, f_a);
  glim::silu_mul<<<dim3((inter_ + 255) / 256, R), 256, 0, st_>>>(f_a, inter_, t16_);
  gemm_l<R, IS_DEC>(y.down, y.down_nv, y.down8, t16_, y_);
}

void MuseGlimmer::capture_taps(int layer, int R, bool is_dec, const int* pos, bool h_is_bf16) {
  if (!df_) return;
  const auto& tl = df_->tap_layers();
  int slot = -1;
  for (int i = 0; i < (int)tl.size(); i++)
    if (tl[i] == layer) slot = i;
  if (slot < 0) return;
  const int rows = std::min(R, taps_cap_);
  if (h_is_bf16) {
    const int nb8 = (D_ / 8 + 255) / 256;
    glim_tap_copy_bf16<<<dim3(nb8, rows), 256, 0, st_>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_), R, D_, slot, taps_cap_, is_dec, pend_, pos, taps_);
  } else {
    glim_tap_copy<<<dim3(D_ / 256, rows), 256, 0, st_>>>(h_, R, D_, slot, taps_cap_, is_dec, pend_, pos, taps_);
  }
}

void MuseGlimmer::materialize_logits_f32(int R) {
  if (!logits_bf_valid_) return;
  const int n = std::max(R, logits_bf_rows_);
  const size_t n2 = (size_t)n * (vocab_local_ >> 1);
  const int blk = (int)std::min<size_t>(4096, (n2 + 255) / 256);
  glim::logit_bf16_to_f32<<<blk, 256, 0, st_>>>(logits_bf_, xs2_, logits_, n, vocab_local_, out_mult_, softcap_);
  logits_bf_valid_ = false;
}

template <int R, bool IS_DEC>
void MuseGlimmer::device_step() {
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  stage_in(R);
  const bool use_lt = (R >= 20) && prefill_a4_;
  bool any_steer = steer_.capturing();
  for (int l = 0; !any_steer && l < L_; l++) any_steer = steer_.active(l, 0) || steer_.active(l, 1);
  const bool use_hbf = use_lt && !trace && !any_steer;
  auto* h_bf = reinterpret_cast<__nv_bfloat16*>(h_);
  auto post_lt_ar = [&]() -> CommFinish {
    CommFinish cf{};
    if (tp_ > 1) {
      const size_t nbytes = (size_t)R * D_ * 2;
      CommPost cp = comm_->post_desc(nbytes);
      const int nb = (int)std::min<size_t>(256, ((size_t)R * (D_ >> 1) + 255) / 256);
      glim::bf16_scale_post_f16<<<nb, 256, 0, st_>>>(reinterpret_cast<const __nv_bfloat16*>(y_), xs2_, R, D_, cp);
      cf = comm_->finish_desc(true);
    }
    return cf;
  };
  if (use_hbf) {
    glim::embed_and_norm0_a4_bf16<<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, D_, eps_, h_bf, xq4_, xs4_, xs2_);
  } else if (use_lt) {
    glim::embed_and_norm0_a4<<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, D_, eps_, h_, xq4_, xs4_, xs2_);
  } else {
    switch (D_ / 256) {
      case 16: glim::embed_and_norm0<16><<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, eps_, h_, x16_); break;
      case 20: glim::embed_and_norm0<20><<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, eps_, h_, x16_); break;
      case 24: glim::embed_and_norm0<24><<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, eps_, h_, x16_); break;
      case 26: glim::embed_and_norm0<26><<<R, 256, 0, st_>>>(embed_, tok, layers_[0].in_norm, eps_, h_, x16_); break;
      default: VE_CHECK(false, "embed_and_norm0: D=%d", D_);
    }
  }
  if (!IS_DEC && n_img_ > 0) {
    glim::scatter_img_norm0<<<n_img_, 256, 0, st_>>>(
        img_stage_, img_rows_, layers_[0].in_norm, D_, eps_, use_hbf ? h_bf : nullptr, use_hbf ? nullptr : h_,
        use_lt ? nullptr : x16_, use_lt ? xq4_ : nullptr, use_lt ? xs4_ : nullptr, use_lt ? xs2_ : nullptr);
  }
  emit("embed", h_, D_);
  for (int l = 0; l < L_; l++) {
    const Layer& y = layers_[l];
    const std::string tag = "L" + std::to_string(l) + ".";
    attn_block<R, IS_DEC>(y, pos);
    if (use_hbf) {
      CommFinish cf = post_lt_ar();
      glim::sandwich_add_norm_bf16_hbf<<<R, 256, 0, st_>>>(h_bf, reinterpret_cast<const __nv_bfloat16*>(y_), xs2_, cf,
                                                           y.post_attn_norm, post_eps_, y.pre_ffn_norm, eps_, true, D_,
                                                           nullptr, xq4_, xs4_, xs2_);
    } else if (use_lt) {
      CommFinish cf = post_lt_ar();
      glim::sandwich_add_norm_bf16<<<R, 256, 0, st_>>>(h_, reinterpret_cast<const __nv_bfloat16*>(y_), xs2_, cf,
                                                       y.post_attn_norm, post_eps_, y.pre_ffn_norm, eps_, true, D_,
                                                       nullptr, xq4_, xs4_, xs2_);
      if (steer_.active(l, 0)) {
        CommFinish no_cf{};
        steer_.apply(h_, R, 1, l, 0, st_);
        glim::sandwich_add_norm_bf16<<<R, 256, 0, st_>>>(h_, nullptr, nullptr, no_cf, nullptr, post_eps_, y.pre_ffn_norm,
                                                         eps_, true, D_, nullptr, xq4_, xs4_, xs2_);
      }
    } else {
      sandwich_norm<R, IS_DEC>(h_, true, y.post_attn_norm, y.pre_ffn_norm, true, x16_, tag + "attn_out");
      if (steer_.active(l, 0)) {
        steer_.apply(h_, R, 1, l, 0, st_);
        sandwich_norm<R, IS_DEC>(h_, false, nullptr, y.pre_ffn_norm, true, x16_, "");
      }
    }
    emit(tag + "h_after_attn", h_, D_);
    mlp_block<R, IS_DEC>(y);
    const bool is_last = (l + 1 == L_);
    const float* next_w = is_last ? final_norm_ : layers_[l + 1].in_norm;
    const bool direct_lm_a4 = is_last && IS_DEC && (R >= 20) && use_lt && (lm_head_lt_.w != nullptr);
    const bool out_a4 = !is_last || direct_lm_a4;
    if (use_hbf) {
      CommFinish cf = post_lt_ar();
      glim::sandwich_add_norm_bf16_hbf<<<R, 256, 0, st_>>>(h_bf, reinterpret_cast<const __nv_bfloat16*>(y_), xs2_, cf,
                                                           y.post_ffn_norm, post_eps_, next_w, eps_, !is_last, D_,
                                                           out_a4 ? nullptr : x16_, out_a4 ? xq4_ : nullptr,
                                                           out_a4 ? xs4_ : nullptr, out_a4 ? xs2_ : nullptr);
    } else if (use_lt) {
      CommFinish cf = post_lt_ar();
      glim::sandwich_add_norm_bf16<<<R, 256, 0, st_>>>(h_, reinterpret_cast<const __nv_bfloat16*>(y_), xs2_, cf,
                                                       y.post_ffn_norm, post_eps_, next_w, eps_, !is_last, D_,
                                                       out_a4 ? nullptr : x16_, out_a4 ? xq4_ : nullptr,
                                                       out_a4 ? xs4_ : nullptr, out_a4 ? xs2_ : nullptr);
      if (steer_.active(l, 1)) {
        CommFinish no_cf{};
        steer_.apply(h_, R, 1, l, 1, st_);
        glim::sandwich_add_norm_bf16<<<R, 256, 0, st_>>>(h_, nullptr, nullptr, no_cf, nullptr, post_eps_, next_w, eps_,
                                                         !is_last, D_, out_a4 ? nullptr : x16_,
                                                         out_a4 ? xq4_ : nullptr, out_a4 ? xs4_ : nullptr,
                                                         out_a4 ? xs2_ : nullptr);
      }
    } else {
      sandwich_norm<R, IS_DEC>(h_, true, y.post_ffn_norm, next_w, !is_last, x16_, tag + "mlp_out");
      if (steer_.active(l, 1)) {
        steer_.apply(h_, R, 1, l, 1, st_);
        sandwich_norm<R, IS_DEC>(h_, false, nullptr, next_w, !is_last, x16_, "");
      }
    }
    if (steer_.capturing()) steer_.capture(h_, 1, l, st_);
    emit(tag + "h_after_mlp", h_, D_);
    if (df_) capture_taps(l, R, IS_DEC, pos, use_hbf);
  }
  int lrows = 1;
  float* lout = logits_;
  bool softcap_done = false;
  if constexpr (IS_DEC) {
    if constexpr (R >= 20) {
      if (use_lt && lm_head_lt_.w) {
        lt_.run(lm_head_lt_, xq4_, xs4_, logits_bf_, R, st_);
        if (trace || tp_ > 1) {
          const size_t n2 = (size_t)R * (vocab_local_ >> 1);
          const int blk = (int)std::min<size_t>(4096, (n2 + 255) / 256);
          glim::logit_bf16_to_f32<<<blk, 256, 0, st_>>>(logits_bf_, xs2_, logits_, R, vocab_local_, out_mult_, softcap_);
        }
        lrows = R;
        softcap_done = true;
      } else {
        gemm<R>(lm_head_, x16_, logits_);
        lrows = R;
      }
    } else {
      gemm<R>(lm_head_, x16_, logits_);
      lrows = R;
    }
  } else if (all_logits_ && R <= ALL_LOGITS_ROWS) {
    gemm<R>(lm_head_, x16_, logits_all_);
    lrows = R;
    lout = logits_all_;
  } else {
    glim::copy_last_row<<<1, 256, 0, st_>>>(x16_, D_, pend_, pos, x16_last_);
    gemm<1>(lm_head_, x16_last_, logits_);
    lrows = 1;
  }
  if (!softcap_done && softcap_ > 0.f) {
    const size_t n = (size_t)lrows * vocab_local_;
    const int blk = (int)std::min<size_t>(2048, (n + 255) / 256);
    glim::logit_softcap<<<blk, 256, 0, st_>>>(lout, n, out_mult_, softcap_);
  }
  emit("logits", lout, vocab_local_);
}

void MuseGlimmer::run_step(int R, bool is_dec) {
  dispatch_rows(R, [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    if (is_dec) {
      if constexpr (RR <= MAX_DEC) {
        if (!use_graphs_ || trace) { device_step<RR, true>(); return; }
        cudaGraphExec_t& gr = tree_active_ ? graph_dec_tree_[RR] : graph_dec_[RR];
        if (!gr) {
          cudaGraph_t g;
          VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
          device_step<RR, true>();
          VE_CUDA(cudaStreamEndCapture(st_, &g));
          VE_CUDA(cudaGraphInstantiate(&gr, g, 0));
          VE_CUDA(cudaGraphDestroy(g));
        }
        VE_CUDA(cudaGraphLaunch(gr, st_));
      } else {
        VE_CHECK(false, "glimmer: decode R=%d > MAX_DEC=%d", RR, MAX_DEC);
      }
    } else {
      if (!use_graphs_ || trace || n_img_ > 0) { device_step<RR, false>(); n_img_ = 0; return; }
      if (!graph_pf_[RR]) {
        cudaGraph_t g;
        VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        device_step<RR, false>();
        VE_CUDA(cudaStreamEndCapture(st_, &g));
        VE_CUDA(cudaGraphInstantiate(&graph_pf_[RR], g, 0));
        VE_CUDA(cudaGraphDestroy(g));
      }
      VE_CUDA(cudaGraphLaunch(graph_pf_[RR], st_));
    }
  });
}

int MuseGlimmer::prefill_fit(int pos0, int n) const {
  int k = std::min(n, mr_);
  while (k > 1 && pos0 + pad_rows(k) > max_pos_) k = std::min(k - 1, max_pos_ - pos0);
  return std::max(1, k);
}

const float* MuseGlimmer::step(const std::vector<int>& tokens, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens, pos0);
  const int n = (int)tokens.size(), R = pad_rows(n);
  const bool is_dec = (n <= MAX_R);
  VE_CHECK(n >= 1 && R <= mr_, "glimmer step: bad R=%d (mr=%d)", n, mr_);
  VE_CHECK(pos0 + R <= max_pos_, "context %d exceeds max_pos %d", pos0 + R, max_pos_);
  VE_CUDA(cudaStreamSynchronize(st_));
  kv_reserve({{slot_, pos0, pos0 + R}});
  std::vector<int> tk(R);
  for (int r = 0; r < R; r++) tk[r] = tokens[r < n ? r : n - 1];
  fill_rows(0, slot_, pos0, R, tk);
  fill_ctl(pos0 + n);
  tree_active_ = false;
  if (is_dec && tree_rope_dev_ && !next_trees_.empty() && next_trees_[0].valid) {
    tree_active_ = true;
    int rp[MAX_R], tb[MAX_R], te[MAX_R];
    uint16_t tm[MAX_R];
    const DraftTree& tr = next_trees_[0];
    for (int r = 0; r < R; r++) {
      rp[r] = pos0 + (r < n ? tr.depth[r] : 0);
      tb[r] = pos0;
      te[r] = pos0 + n - 1;
      tm[r] = r < n ? tr.mask[r] : 1u;
    }
    VE_CUDA(cudaMemcpyAsync(tree_rope_dev_, rp, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(tree_base_dev_, tb, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(tree_end_dev_, te, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(tree_mask_dev_, tm, (size_t)R * 2, cudaMemcpyHostToDevice, st_));
  }
  run_step(R, is_dec);
  logits_bf_valid_ = false;
  logits_bf_rows_ = 0;
  sh_[slot_] = {n, pos0, pos0 + n};
  last_slots_ = {slot_};
  logits_rows_ = is_dec ? n : 1;
  logits_pos_off_ = is_dec ? 0 : (n - 1);
  pick_pos_ = -1;
  if (df_) {
    const int kept = std::min(n, taps_cap_);
    taps_n_ = kept;
    taps_pos0_ = is_dec ? pos0 : (pos0 + n - kept);
  }
  return logits_;
}

void MuseGlimmer::accept(int n) {
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  SlotHost& x = sh_[slot_];
  VE_CHECK(n >= 1 && n <= x.cur_R, "accept(%d) after step of %d", n, x.cur_R);
  x.end = x.pos0 + n;
}

void MuseGlimmer::select_slot(int s) {
  if (leader()) send_cmd(CMD_SLOT, {}, 0, s);
  VE_CHECK(s >= 0 && s < nslots_, "select_slot(%d) out of %d", s, nslots_);
  slot_ = s;
}

const float* MuseGlimmer::step_multi(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  if (leader()) {
    std::vector<int> msg{nseg};
    for (const auto& g : segs) { msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size()); }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_STEP_MULTI, msg, 0);
  }
  VE_CHECK(nseg >= 1 && nseg <= MAX_SEG, "step_multi: %d segments", nseg);
  int R = 0;
  for (const auto& g : segs) {
    VE_CHECK(!g.tokens.empty() && g.pos0 + (int)g.tokens.size() <= max_pos_, "step_multi: bad segment");
    R += (int)g.tokens.size();
  }
  VE_CHECK(R <= MAX_DEC, "step_multi: %d rows > MAX_DEC %d", R, MAX_DEC);
  VE_CUDA(cudaStreamSynchronize(st_));
  std::vector<KvPages::Need> need;
  need.reserve(nseg + 1);
  last_slots_.clear();
  int r0 = 0;
  for (const auto& g : segs) {
    const int n = (int)g.tokens.size();
    fill_rows(r0, g.slot, g.pos0, n, g.tokens);
    need.push_back({g.slot, g.pos0, g.pos0 + n});
    sh_[g.slot] = {n, g.pos0, g.pos0 + n};
    last_slots_.push_back(g.slot);
    r0 += n;
  }
  const int R_real = R;
  R = pad_dec(R);
  if (R > R_real) {
    std::vector<int> zeros(R - R_real, 0);
    fill_rows(R_real, nslots_, 0, R - R_real, zeros);
    need.push_back({nslots_, 0, R - R_real});
  }
  kv_reserve(need);
  fill_ctl(2 * max_pos_);
  tree_active_ = false;
  if (tree_rope_dev_ && (int)next_trees_.size() == nseg) {
    bool any_tree = false;
    for (const auto& t : next_trees_) any_tree |= t.valid;
    if (any_tree) {
      tree_active_ = true;
      int rp[MAX_DEC], tb[MAX_DEC], te[MAX_DEC];
      uint16_t tm[MAX_DEC];
      int off = 0;
      for (int i = 0; i < nseg; i++) {
        const auto& g = segs[i];
        const int n = (int)g.tokens.size();
        const DraftTree& tr = next_trees_[i];
        for (int u = 0; u < n; u++) {
          rp[off + u] = g.pos0 + (tr.valid ? tr.depth[u] : u);
          tb[off + u] = g.pos0;
          te[off + u] = g.pos0 + n - 1;
          tm[off + u] = tr.valid ? tr.mask[u] : (uint16_t)((1u << (u + 1)) - 1u);
        }
        off += n;
      }
      for (int r = R_real; r < R; r++) {
        rp[r] = r - R_real;
        tb[r] = 0;
        te[r] = R - R_real - 1;
        tm[r] = 1u;
      }
      VE_CUDA(cudaMemcpyAsync(tree_rope_dev_, rp, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(tree_base_dev_, tb, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(tree_end_dev_, te, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(tree_mask_dev_, tm, (size_t)R * 2, cudaMemcpyHostToDevice, st_));
    }
  }
  run_step(R, true);
  logits_bf_valid_ = (R >= 20 && prefill_a4_ && tp_ == 1 && lm_head_lt_.w && !trace);
  logits_bf_rows_ = logits_bf_valid_ ? R_real : 0;
  logits_rows_ = R_real;
  logits_pos_off_ = 0;
  pick_pos_ = -1;
  if (df_) { taps_n_ = R_real; taps_pos0_ = 0; }
  return logits_;
}

void MuseGlimmer::accept_multi(const std::vector<int>& n) {
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n, 0);
  VE_CHECK(n.size() == last_slots_.size(), "accept_multi: size mismatch");
  for (size_t i = 0; i < n.size(); i++) {
    SlotHost& x = sh_[last_slots_[i]];
    VE_CHECK(n[i] >= 1 && n[i] <= x.cur_R, "accept_multi: bad n=%d", n[i]);
    x.end = x.pos0 + n[i];
  }
}

void MuseGlimmer::clear_graphs() {
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int r = 0; r <= MAX_DEC; r++) {
    if (graph_dec_[r]) { cudaGraphExecDestroy(graph_dec_[r]); graph_dec_[r] = nullptr; }
    if (graph_dec_tree_[r]) { cudaGraphExecDestroy(graph_dec_tree_[r]); graph_dec_tree_[r] = nullptr; }
  }
  for (int r = 0; r <= MAX_ROWS; r++)
    if (graph_pf_[r]) { cudaGraphExecDestroy(graph_pf_[r]); graph_pf_[r] = nullptr; }
}

void MuseGlimmer::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_IMG, rows, 0, (int)rows.size());
    if (!rows.empty()) comm_->send_host(emb, rows.size() * D_ * 2);
  }
  stage_images_local(rows, emb);
}

void MuseGlimmer::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  VE_CHECK((int)rows.size() <= mr_, "stage_images: %zu rows (max %d)", rows.size(), mr_);
  if (rows.empty()) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemcpyAsync(img_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_stage_, emb, rows.size() * D_ * 2, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  n_img_ = (int)rows.size();
}

void MuseGlimmer::set_steer(float alpha) {
  if (leader()) send_cmd(CMD_STEER, {}, 0, slot_, alpha);
  steer_.set_slot(slot_, alpha);
}

bool MuseGlimmer::load_steer(const std::string& path) {
  std::vector<uint8_t> raw;
  if (rank_ == 0) {
    if (!steer_.read_file_bytes(path, raw)) return false;
    if (tp_ > 1) {
      send_cmd(CMD_STEER_LOAD, {}, 0, (int)raw.size());
      comm_->send_host(raw.data(), raw.size());
    }
  } else {
    return false;
  }
  const bool ok = steer_.load_bytes(raw.data(), raw.size(), st_);
  if (ok) clear_graphs();
  return ok;
}

void MuseGlimmer::set_hidden_capture(bool on) {
  if (leader()) send_cmd(CMD_STEER_CAP, {}, 0, on ? 1 : 0);
  steer_.enable_capture(on);
}

bool MuseGlimmer::get_hidden_last(std::vector<float>& out) { return steer_.read_capture(out, st_); }

// ---- DFlash2 block drafter hooks ----
void MuseGlimmer::set_next_trees(const std::vector<DraftTree>& trees) {
  if (leader()) {
    const size_t nints = (trees.size() * sizeof(DraftTree) + 3) / 4;
    std::vector<int> msg(nints, 0);
    if (!trees.empty()) std::memcpy(msg.data(), trees.data(), trees.size() * sizeof(DraftTree));
    send_cmd(CMD_SET_TREES, msg, 0, (int)trees.size());
  }
  next_trees_ = trees;
}

void MuseGlimmer::get_last_trees(int nseg, DraftTree* out) const {
  for (int i = 0; i < nseg; i++)
    out[i] = i < (int)last_trees_.size() ? last_trees_[i] : DraftTree{};
}

int MuseGlimmer::block_draft(int tok, int pos, int* out, float* conf) {
  if (!df_) return 0;
  if (leader()) send_cmd(CMD_DF_DRAFT, {}, pos, tok);
  if (df_->tree_mode()) {
    DraftTree tr{};
    tr.valid = true;
    const int nd = df_->draft(slot_, tok, pos, out, conf, tr.parent, tr.depth, tr.mask);
    last_trees_ = {tr};
    return nd;
  }
  return df_->draft(slot_, tok, pos, out, conf);
}

int MuseGlimmer::block_draft_max_seqs() const { return df_ ? std::min(Dflash2::NBMAX, nslots_) : 0; }

void MuseGlimmer::block_absorb(int n) {
  if (!df_) return;
  if (leader()) send_cmd(CMD_DF_ABSORB, {}, 0, n);
  df_->absorb(slot_, taps_, n < 0 ? taps_n_ : std::min(n, taps_n_), taps_pos0_);
}

int MuseGlimmer::block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                              const ops::RowSample* rs) {
  if (!df_) return -1;
  const int R = (int)rows.size();
  if (leader()) {
    if (rs) send_cmd(CMD_DF_VERIFY, rows, pos, R, rs->temp, rs->top_k, rs->top_p, rs->seed);
    else send_cmd(CMD_DF_VERIFY, rows, pos, R);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_, "block_verify(%d): only %d logits rows", R, logits_rows_);
  const int* sample_pos = (tree_active_ && tree_rope_dev_) ? tree_rope_dev_ : (in_dev_ + MR);
  if (rs && rs->temp > 0.f) pick(logits_, R, sample_pos, rs->temp, rs->top_k, rs->top_p, rs->seed, argmax_dev_);
  else pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(picks, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  int a = 0;
  int bonus_tok = picks[0];
  last_acc_toks_.clear();
  if (tree_active_ && !next_trees_.empty() && next_trees_[0].valid) {
    const DraftTree& tr = next_trees_[0];
    glim::TreeCompactDesc cd{};
    cd.slot = slot_; cd.pos0 = pos; cd.base_row = 0;
    int u = 0;
    bool need_compact = false;
    std::vector<int> acc_toks;
    for (;;) {
      cd.src[cd.n++] = u;
      acc_toks.push_back(rows[u]);
      if (u != cd.n - 1) need_compact = true;
      const int next_tok = picks[u];
      int match = -1;
      for (int c = u + 1; c < R; c++) {
        if (tr.parent[c] == u && rows[c] == next_tok) { match = c; break; }
      }
      if (match < 0) { bonus_tok = next_tok; break; }
      u = match;
    }
    a = cd.n - 1;
    picks[a] = bonus_tok;
    last_acc_toks_.push_back(std::move(acc_toks));
    if (need_compact) {
      auto* dcd = static_cast<glim::TreeCompactDesc*>(tree_compact_dev_);
      VE_CUDA(cudaMemcpyAsync(dcd, &cd, sizeof(cd), cudaMemcpyHostToDevice, st_));
      if (nswa_ > 0)
        glim::compact_tree_swa<<<dim3(nswa_, 1), kvh_ * glim::ATT_HD, 0, st_>>>(
            dcd, kvh_, swa_layer_stride_, swa_k_, swa_v_, swa_k8_, swa_vt8_);
      if (nglobal_ > 0)
        glim::compact_tree_global<<<dim3(nglobal_, 1), kvh_ * glim::ATT_HD, 0, st_>>>(
            dcd, kv_pt_dev_, kv_maxpg_, kvh_, kv_ls_, kv_ps_, kcache_, vcache_, k8_, vt8_);
      glim::compact_tree_taps<<<dim3(Dflash2::NTAP, 1), 256, 0, st_>>>(dcd, Dflash2::NTAP, D_, taps_);
    }
  } else {
    while (a + 1 < R && picks[a] == rows[a + 1]) a++;
    bonus_tok = picks[a];
  }
  tree_active_ = false;
  next_trees_.clear();
  SlotHost& x = sh_[slot_];
  VE_CHECK(1 + a <= x.cur_R && x.cur_R <= MAX_R, "block_verify: %d rows after %d", 1 + a, x.cur_R);
  x.end = pos + 1 + a;
  df_->absorb(slot_, taps_, std::min(1 + a, taps_n_), taps_pos0_);
  if (df_->tree_mode()) {
    DraftTree tr{};
    tr.valid = true;
    *nd = df_->draft(slot_, bonus_tok, pos + 1 + a, drafts, conf, tr.parent, tr.depth, tr.mask, rs ? rs->temp : 0.f);
    last_trees_ = {tr};
  } else {
    *nd = df_->draft(slot_, bonus_tok, pos + 1 + a, drafts, conf);
  }
  return a;
}

bool MuseGlimmer::block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts,
                                     float* conf, const std::vector<ops::RowSample>* rs) {
  if (!df_) return false;
  const int nseg = (int)segs.size();
  if (leader()) {
    std::vector<int> msg{nseg};
    for (const auto& g : segs) { msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size()); }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    if (rs) {
      const size_t at = msg.size();
      msg.resize(at + rs->size() * sizeof(ops::RowSample) / 4);
      std::memcpy(msg.data() + at, rs->data(), rs->size() * sizeof(ops::RowSample));
    }
    send_cmd(CMD_DF_VERIFY_MULTI, msg, 0, rs ? 1 : 0);
  }
  VE_CHECK(nseg >= 1 && nseg <= Dflash2::NBMAX, "block_verify_multi: %d segments", nseg);
  int R = 0;
  for (const auto& g : segs) R += (int)g.tokens.size();
  VE_CHECK(R <= logits_rows_ && R <= taps_cap_, "block_verify_multi: %d rows (logits %d)", R, logits_rows_);
  const int* sample_pos = (tree_active_ && tree_rope_dev_) ? tree_rope_dev_ : (in_dev_ + MR);
  if (rs) {
    VE_CHECK((int)rs->size() == R && R <= MAX_DEC, "block_verify_multi: bad rs");
    VE_CUDA(cudaMemcpyAsync(rs_dev_, rs->data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(logits_, R, sample_pos, 0.f, 0, 1.f, 0, argmax_dev_, rs_dev_);
  } else {
    pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  }
  VE_CUDA(cudaMemcpyAsync(picks, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  acc.assign(nseg, 0);
  last_acc_toks_.clear();
  int slots[Dflash2::NBMAX], toks[Dflash2::NBMAX], P[Dflash2::NBMAX];
  int pos0s[Dflash2::NBMAX], counts[Dflash2::NBMAX], firsts[Dflash2::NBMAX];
  glim::TreeCompactDesc cds[Dflash2::NBMAX];
  int n_compact = 0;
  const bool do_tree = tree_active_ && (int)next_trees_.size() == nseg;
  if (do_tree) last_acc_toks_.resize(nseg);
  for (int i = 0, first = 0; i < nseg; first += (int)segs[i].tokens.size(), i++) {
    const auto& g = segs[i];
    const int n = (int)g.tokens.size();
    int a = 0;
    int bonus_tok = picks[first];
    if (do_tree && next_trees_[i].valid) {
      const DraftTree& tr = next_trees_[i];
      glim::TreeCompactDesc cd{};
      cd.slot = g.slot; cd.pos0 = g.pos0; cd.base_row = first;
      int u = 0;
      bool need_c = false;
      std::vector<int> acc_toks;
      for (;;) {
        cd.src[cd.n++] = u;
        acc_toks.push_back(g.tokens[u]);
        if (u != cd.n - 1) need_c = true;
        const int next_tok = picks[first + u];
        int match = -1;
        for (int c = u + 1; c < n; c++) {
          if (tr.parent[c] == u && g.tokens[c] == next_tok) { match = c; break; }
        }
        if (match < 0) { bonus_tok = next_tok; break; }
        u = match;
      }
      a = cd.n - 1;
      picks[first + a] = bonus_tok;
      last_acc_toks_[i] = std::move(acc_toks);
      if (need_c) cds[n_compact++] = cd;
    } else {
      while (a + 1 < n && picks[first + a] == g.tokens[a + 1]) a++;
      bonus_tok = picks[first + a];
      if (do_tree) last_acc_toks_[i].assign(g.tokens.begin(), g.tokens.begin() + 1 + a);
    }
    acc[i] = a;
    SlotHost& x = sh_[g.slot];
    VE_CHECK(1 + a <= x.cur_R && x.cur_R <= MAX_R, "block_verify_multi: %d after %d", 1 + a, x.cur_R);
    x.end = g.pos0 + 1 + a;
    slots[i] = g.slot; toks[i] = bonus_tok; P[i] = g.pos0 + 1 + a;
    pos0s[i] = g.pos0; counts[i] = 1 + a; firsts[i] = first;
  }
  if (n_compact > 0) {
    auto* dcd = static_cast<glim::TreeCompactDesc*>(tree_compact_dev_);
    VE_CUDA(cudaMemcpyAsync(dcd, cds, (size_t)n_compact * sizeof(glim::TreeCompactDesc), cudaMemcpyHostToDevice, st_));
    if (nswa_ > 0)
      glim::compact_tree_swa<<<dim3(nswa_, n_compact), kvh_ * glim::ATT_HD, 0, st_>>>(
          dcd, kvh_, swa_layer_stride_, swa_k_, swa_v_, swa_k8_, swa_vt8_);
    if (nglobal_ > 0)
      glim::compact_tree_global<<<dim3(nglobal_, n_compact), kvh_ * glim::ATT_HD, 0, st_>>>(
          dcd, kv_pt_dev_, kv_maxpg_, kvh_, kv_ls_, kv_ps_, kcache_, vcache_, k8_, vt8_);
    glim::compact_tree_taps<<<dim3(Dflash2::NTAP, n_compact), 256, 0, st_>>>(dcd, Dflash2::NTAP, D_, taps_);
  }
  tree_active_ = false;
  next_trees_.clear();
  df_->absorb_multi(slots, pos0s, counts, firsts, nseg, taps_);
  if (df_->tree_mode()) {
    const int B = df_->block_size();
    int tp_buf[Dflash2::NBMAX * Dflash2::MAX_B], td_buf[Dflash2::NBMAX * Dflash2::MAX_B];
    uint16_t tm_buf[Dflash2::NBMAX * Dflash2::MAX_B];
    float temps[Dflash2::NBMAX];
    for (int i = 0; i < nseg; i++) temps[i] = rs ? (*rs)[firsts[i]].temp : 0.f;
    df_->draft_multi(slots, toks, P, nseg, drafts, conf, tp_buf, td_buf, tm_buf, temps);
    last_trees_.assign(nseg, DraftTree{});
    for (int i = 0; i < nseg; i++) {
      last_trees_[i].valid = true;
      for (int u = 0; u < B; u++) {
        last_trees_[i].parent[u] = tp_buf[i * B + u];
        last_trees_[i].depth[u] = td_buf[i * B + u];
        last_trees_[i].mask[u] = tm_buf[i * B + u];
      }
    }
  } else {
    df_->draft_multi(slots, toks, P, nseg, drafts, conf);
  }
  return true;
}

// ---- Sampling / argmax / logprobs / penalties / masking ----
void MuseGlimmer::pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
                       unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev) {
  if (rs_dev) temperature = 1.f;
  if (tp_ == 1) {
    if (temperature <= 0.f) {
      if (logits_bf_valid_) {
        glim::argmax_rows_bf16<<<R, 1024, 0, st_>>>(logits_bf_, vocab_, out_dev);
      } else {
        ops::argmax_rows<<<R, 1024, 0, st_>>>(logits, vocab_, out_dev);
      }
    } else {
      if (logits_bf_valid_ && out_mult_ > 0.f) {
        glim::sample_rows_bf16<<<R, 1024, 0, st_>>>(logits_bf_, xs2_, vocab_, out_mult_, softcap_, temperature, top_k,
                                                    top_p, seed, pos_dev, out_dev, rs_dev);
      } else {
        materialize_logits_f32(R);
        ops::sample_rows<<<R, 128, 0, st_>>>(logits, vocab_, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev);
      }
    }
    return;
  }
  const int K = temperature <= 0.f ? 1 : ops::SAMPLE_K;
  ops::launch_topk(logits, R, vocab_local_, vocab_off_, K, cand_local_, st_);
  comm_->exchange(cand_local_, cand_remote_, (size_t)R * K * 2, st_);
  const float* c0 = rank_ == 0 ? cand_local_ : cand_remote_;
  const float* c1 = rank_ == 0 ? cand_remote_ : cand_local_;
  ops::merge_pick<<<R, 32, 0, st_>>>(c0, c1, K, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev);
}

void MuseGlimmer::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  VE_CHECK((int)rs.size() == R && R <= MAX_DEC, "sample_rows_multi: mismatch");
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

void MuseGlimmer::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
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

void MuseGlimmer::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int MuseGlimmer::argmax_last(int R) {
  std::vector<int> out(R);
  argmax_all(R, out.data());
  return out[R - 1];
}

bool MuseGlimmer::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  if (leader()) send_cmd(CMD_LOGPROBS, std::vector<int>(picks, picks + R), 0, R, 0.f, top);
  VE_CHECK(R >= 1 && R <= logits_rows_ && R <= MAX_DEC && top <= 20, "row_logprobs: %d rows (%d kept)", R, logits_rows_);
  materialize_logits_f32(R);
  const int K = std::max(1, top);
  const size_t n = (size_t)R * (3 + 2 * K);
  float* loc = cand_local_;
  VE_CUDA(cudaMemcpyAsync(argmax_dev_, picks, R * 4, cudaMemcpyHostToDevice, st_));
  ops::softmax_stats<<<R, 1024, 0, st_>>>(logits_, vocab_local_, loc);
  ops::picked_logits<<<1, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, argmax_dev_, R, loc + 2 * R);
  ops::launch_topk(logits_, R, vocab_local_, vocab_off_, K, loc + 3 * R, st_);
  if (tp_ > 1) comm_->exchange(loc, cand_remote_, n, st_);
  std::vector<float> a(n), b(tp_ > 1 ? n : 0);
  VE_CUDA(cudaMemcpyAsync(a.data(), loc, n * 4, cudaMemcpyDeviceToHost, st_));
  if (tp_ > 1) VE_CUDA(cudaMemcpyAsync(b.data(), cand_remote_, n * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  if (!lp) return true;
  if (rank_ == 0) combine_logprobs(R, K, top, a.data(), tp_ > 1 ? b.data() : nullptr, lp, top_ids, top_lp);
  else combine_logprobs(R, K, top, b.data(), a.data(), lp, top_ids, top_lp);
  return true;
}

bool MuseGlimmer::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
  const int n = off[R];
  if (leader()) {
    std::vector<int> msg(2 + 3 * (size_t)R + R + 1 + 2 * (size_t)n);
    msg[0] = R; msg[1] = n;
    std::memcpy(msg.data() + 2, prm, 3 * (size_t)R * 4);
    std::memcpy(msg.data() + 2 + 3 * R, off, (R + 1) * 4);
    std::memcpy(msg.data() + 3 + 4 * R, tok, (size_t)n * 4);
    std::memcpy(msg.data() + 3 + 4 * R + n, cnt, (size_t)n * 4);
    send_cmd(CMD_PENALIZE, msg, 0);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_, "penalize_logits: %d rows", R);
  materialize_logits_f32(R);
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
  ops::penalize_rows<<<R, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, tok_d, cnt_d, off_d, prm_d);
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

bool MuseGlimmer::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
  if (leader()) {
    std::vector<int> msg(2 + R + (size_t)R * words);
    msg[0] = R; msg[1] = words;
    for (int r = 0; r < R; r++) msg[2 + r] = on[r];
    std::memcpy(msg.data() + 2 + R, bits, (size_t)R * words * 4);
    send_cmd(CMD_MASK, msg, 0);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_ && words * 32 >= vocab_, "mask_logits: bad args");
  materialize_logits_f32(R);
  if ((size_t)R * words > mask_cap_) {
    if (mask_bits_dev_) VE_CUDA(cudaFree(mask_bits_dev_));
    mask_cap_ = (size_t)MAX_DEC * words;
    VE_CUDA(cudaMalloc(&mask_bits_dev_, mask_cap_ * 4 + MAX_DEC));
  }
  char* on_dev = reinterpret_cast<char*>(mask_bits_dev_ + mask_cap_);
  VE_CUDA(cudaMemcpyAsync(mask_bits_dev_, bits, (size_t)R * words * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(on_dev, on, R, cudaMemcpyHostToDevice, st_));
  ops::mask_logits_rows<<<R, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, mask_bits_dev_, words, on_dev);
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

// ---- Prefix-cache snapshots (39 SWA K/V rings + last logits + DFlash2 ctx) ----
void MuseGlimmer::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: %d of %d", id, nsnap_);
  const SlotHost& x = sh_[slot_];
  VE_CHECK(logits_rows_ >= 1 && x.cur_R >= 1, "snap_save: no step");
  materialize_logits_f32(logits_rows_);
  uint8_t* p = snaps_ + (size_t)id * snap_bytes_;
  const size_t slot_elems = (size_t)glim::SWA_RING * kvh_ * glim::ATT_HD;
  for (int s = 0; s < nswa_; s++) {
    const size_t off = (size_t)s * swa_layer_stride_ + (size_t)slot_ * slot_elems;
    VE_CUDA(cudaMemcpyAsync(p, swa_k_ + off, swa_slot_bytes_, cudaMemcpyDeviceToDevice, st_));
    p += swa_slot_bytes_;
    VE_CUDA(cudaMemcpyAsync(p, swa_v_ + off, swa_slot_bytes_, cudaMemcpyDeviceToDevice, st_));
    p += swa_slot_bytes_;
  }
  VE_CUDA(cudaMemcpyAsync(p, logits_ + (size_t)(logits_rows_ - 1) * vocab_local_, (size_t)vocab_local_ * 4,
                          cudaMemcpyDeviceToDevice, st_));
  p += (size_t)vocab_local_ * 4;
  if (df_) df_->ctx_copy(slot_, p, true);
  snap_host_[id] = {slot_, x};
  VE_CUDA(cudaStreamSynchronize(st_));
}

void MuseGlimmer::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_ && (kv_.pool ? snap_host_[id].slot >= 0 : snap_host_[id].slot == slot_),
           "snap_restore: bad id %d", id);
  snap_apply(snaps_ + (size_t)id * snap_bytes_, snap_host_[id].x, pos);
}

void MuseGlimmer::snap_apply(const uint8_t* p, const SlotHost& x, int pos) {
  VE_CUDA(cudaStreamSynchronize(st_));
  const size_t slot_elems = (size_t)glim::SWA_RING * kvh_ * glim::ATT_HD;
  for (int s = 0; s < nswa_; s++) {
    const size_t off = (size_t)s * swa_layer_stride_ + (size_t)slot_ * slot_elems;
    VE_CUDA(cudaMemcpyAsync(swa_k_ + off, p, swa_slot_bytes_, cudaMemcpyDefault, st_));
    p += swa_slot_bytes_;
    VE_CUDA(cudaMemcpyAsync(swa_v_ + off, p, swa_slot_bytes_, cudaMemcpyDefault, st_));
    p += swa_slot_bytes_;
  }
  if (swa_k8_ && nswa_ > 0) {
    glim::pack_swa_f16_to_fp8<<<dim3(glim::SWA_RING, nswa_), kvh_ * glim::ATT_HD, 0, st_>>>(
        swa_k_, swa_v_, swa_k8_, swa_vt8_, slot_, kvh_, swa_layer_stride_);
  }
  VE_CUDA(cudaMemcpyAsync(logits_, p, (size_t)vocab_local_ * 4, cudaMemcpyDefault, st_));
  p += (size_t)vocab_local_ * 4;
  if (df_) {
    void *ck = nullptr, *cv = nullptr;
    df_->ctx_ptrs(slot_, ck, cv);
    const size_t half = df_->ctx_bytes() / 2;
    VE_CUDA(cudaMemcpyAsync(ck, p, half, cudaMemcpyDefault, st_));
    VE_CUDA(cudaMemcpyAsync(cv, p + half, half, cudaMemcpyDefault, st_));
  }
  sh_[slot_] = x;
  sh_[slot_].end = pos + 1;
  logits_bf_valid_ = false;
  logits_bf_rows_ = 0;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = pos;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

// ---- Disk prefix cache ----
namespace {
struct GlimPHeader {
  char magic[8];  // "VEPCGL1\0"
  int n, pages, nglobal, cur_R, pos0;
  unsigned long long snap_bytes, page_bytes;
};
}  // namespace

void MuseGlimmer::persist_init(const std::string& dir) {
  const char* e = std::getenv("VE_PREFIX_DISK");
  if (!e || !*e || nsnap_ <= 0) return;
  pok_ = static_cast<float*>(dalloc(arena_, 64, st_));
  kv_.on_dry = [this] {
    if (pw_seq_ < 0) return false;
    if (pw_.joinable()) pw_.join();
    kv_.pin(pw_seq_, false);
    pw_seq_ = -1;
    return true;
  };
  std::string key = "glimmer persist 1 L" + std::to_string(L_) + " D" + std::to_string(D_) + " tp" + std::to_string(tp_) +
                    " a4" + std::to_string((int)prefill_a4_) + " fp8" + std::to_string((int)prefill_fp8_) + " ar16" +
                    std::to_string((int)ar16_) + " tc" + std::to_string((int)att_tc_) + " snap" +
                    std::to_string(snap_bytes_) + " " + pfile::base_dir_name(dir);
  if (const char* df = std::getenv("VE_DFLASH"); df && *df) key += " df=" + pfile::base_dir_name(df);
  pdir_ = pfile::make_dir(e, key);
  if (!persist_agree(!pdir_.empty())) {
    pdir_.clear();
    return;
  }
  VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&pwst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&psnap_h_, snap_bytes_));
  VE_CUDA(cudaMallocHost(&psnap_ld_, snap_bytes_));
  VE_CUDA(cudaStreamCreateWithFlags(&pw_st_, cudaStreamNonBlocking));
  std::fprintf(stderr, "[glimmer] prefix cache on disk: %s (rank %d)\n", pdir_.c_str(), rank_);
}

bool MuseGlimmer::persist_agree(bool ok) {
  if (tp_ == 1) return ok;
  const float v[16] = {ok ? 0.f : 1.f};
  VE_CUDA(cudaMemcpyAsync(pok_, v, sizeof v, cudaMemcpyHostToDevice, st_));
  comm_->allreduce(pok_, 16, st_);
  float r[16];
  VE_CUDA(cudaMemcpyAsync(r, pok_, sizeof r, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return r[0] == 0.f;
}

bool MuseGlimmer::persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x,
                                uint8_t* st) {
  using pfile::PFile;
  const size_t kv_pg_b = kv_ps_ * (kv_fp8_only_ ? 1 : sizeof(__half));
  const size_t page_b = (size_t)nglobal_ * 2 * kv_pg_b;
  bool ok = true;
  if (nglobal_ > 0) {
    PFile f(persist_path(entry, 'p'), true, st, PST_BYTES, trunc);
    ok = f.ok && f.seek((off_t)first * (off_t)page_b, true);
    for (size_t i = 0; ok && i < pages.size(); i++) {
      for (int q = 0; q < nglobal_; q++) {
        const size_t off = (size_t)q * kv_ls_ + (size_t)pages[i] * kv_ps_;
        if (kv_fp8_only_) {
          f.put(k8_ + off, kv_pg_b, true, pw_st_);
          f.put(vt8_ + off, kv_pg_b, true, pw_st_);
        } else {
          f.put(kcache_ + off, kv_pg_b, true, pw_st_);
          f.put(vcache_ + off, kv_pg_b, true, pw_st_);
        }
      }
    }
    ok = ok && f.finish_w();
  }
  const std::string path = persist_path(entry, 'r'), tmp = path + ".tmp";
  if (ok) {
    PFile f(tmp, true, st, PST_BYTES);
    GlimPHeader h{};
    std::memcpy(h.magic, kv_fp8_only_ ? "VEPCGL8" : "VEPCGL1", 8);
    h.n = n; h.pages = first + (int)pages.size(); h.nglobal = nglobal_;
    h.cur_R = x.cur_R; h.pos0 = x.pos0;
    h.snap_bytes = snap_bytes_; h.page_bytes = page_b;
    f.put(&h, sizeof h, false, pw_st_);
    f.align_w();
    f.put(psnap_h_, snap_bytes_, false, pw_st_);
    ok = f.finish_w() && ::rename(tmp.c_str(), path.c_str()) == 0;
  }
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool MuseGlimmer::persist_save(int snap_id, int entry) {
  if (leader()) send_cmd(CMD_PERSIST_SAVE, {}, entry, snap_id);
  bool ok = !pdir_.empty() && snap_id >= 0 && snap_id < nsnap_ && snap_host_[snap_id].slot == slot_ &&
            snap_host_[snap_id].x.end > 0;
  if (ok) {
    const int n = snap_host_[snap_id].x.end;
    const int np = (n + glim::KV_PG - 1) / glim::KV_PG;
    const std::vector<int>& t = kv_.table(slot_);
    ok = (int)t.size() >= np;
    if (ok) {
      VE_CUDA(cudaMemcpyAsync(psnap_h_, snaps_ + (size_t)snap_id * snap_bytes_, snap_bytes_, cudaMemcpyDefault, st_));
      VE_CUDA(cudaStreamSynchronize(st_));
      std::vector<int> pages(t.begin(), t.begin() + np);
      ok = persist_write(pages, 0, entry, n, true, snap_host_[snap_id].x, pst_);
    }
  }
  return persist_agree(ok);
}

bool MuseGlimmer::persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) {
  if (leader()) send_cmd(CMD_PERSIST_SEQ, {seq, snap_id, from, async ? 1 : 0}, n, entry);
  if (pw_.joinable()) pw_.join();
  if (kv_.has(seq)) { kv_.pin(seq, true); pw_seq_ = seq; }
  pw_ok_ = false;
  pw_done_ = true;
  bool ok = !pdir_.empty() && snap_id >= 0 && snap_id < nsnap_ && kv_.has(seq) && n > from &&
            kv_.seq_pages(seq) >= (n + glim::KV_PG - 1) / glim::KV_PG;
  if (ok) {
    VE_CUDA(cudaMemcpyAsync(psnap_h_, snaps_ + (size_t)snap_id * snap_bytes_, snap_bytes_, cudaMemcpyDefault, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    const int first = from / glim::KV_PG, last = (n + glim::KV_PG - 1) / glim::KV_PG;
    const std::vector<int>& t = kv_.seq_table(seq);
    std::vector<int> pages(t.begin() + first, t.begin() + last);
    const SlotHost x = snap_host_[snap_id].x;
    pw_done_ = false;
    auto body = [this, pages, first, entry, n, from, x] {
      pw_ok_ = persist_write(pages, first, entry, n, from == 0, x, pwst_);
      pw_done_ = true;
    };
    if (async) { pw_ = std::thread(body); return true; }
    body();
    ok = pw_ok_;
  }
  if (async) return true;
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  return persist_agree(ok);
}

bool MuseGlimmer::persist_wait() {
  if (leader()) send_cmd(CMD_PERSIST_WAIT, {}, 0);
  if (pw_.joinable()) pw_.join();
  const bool ok = pw_ok_;
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  pw_done_ = true;
  return persist_agree(ok);
}

bool MuseGlimmer::persist_load(int entry, const std::vector<int>& tokens) {
  if (leader()) send_cmd(CMD_PERSIST_LOAD, tokens, 0, entry);
  using pfile::PFile;
  const int n = (int)tokens.size();
  bool ok = !pdir_.empty() && n > 0 && n <= max_pos_;
  GlimPHeader h{};
  const size_t kv_pg_b = kv_ps_ * (kv_fp8_only_ ? 1 : sizeof(__half));
  const size_t page_b = (size_t)nglobal_ * 2 * kv_pg_b;
  const int np = (n + glim::KV_PG - 1) / glim::KV_PG;
  if (ok) {
    PFile f(persist_path(entry, 'r'), false, pst_, PST_BYTES);
    f.get(&h, sizeof h, false, st_);
    f.align_r();
    ok = f.ok && !std::memcmp(h.magic, kv_fp8_only_ ? "VEPCGL8" : "VEPCGL1", 8) && h.n == n && h.pages >= np &&
         h.nglobal == nglobal_ && h.snap_bytes == snap_bytes_ && h.page_bytes == page_b;
    if (ok) f.get(psnap_ld_, snap_bytes_, false, st_);
    ok = ok && f.ok;
  }
  std::vector<char> dirty;
  kv_.map(slot_, -1, 0, false, dirty);
  ok = persist_agree(ok);
  if (ok) {
    try { kv_.reserve({{slot_, n, n}}, dirty); } catch (const std::exception& e) { VE_CHECK(false, "%s", e.what()); }
    for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
    kv_upload(dirty);
    dirty.clear();
    if (nglobal_ > 0) {
      PFile f(persist_path(entry, 'p'), false, pst_, PST_BYTES);
      const std::vector<int> t = kv_.table(slot_);
      for (int i = 0; f.ok && i < np; i++) {
        for (int q = 0; q < nglobal_; q++) {
          const size_t off = (size_t)q * kv_ls_ + (size_t)t[i] * kv_ps_;
          if (kv_fp8_only_) {
            f.get(k8_ + off, kv_pg_b, true, st_);
            f.get(vt8_ + off, kv_pg_b, true, st_);
          } else {
            f.get(kcache_ + off, kv_pg_b, true, st_);
            f.get(vcache_ + off, kv_pg_b, true, st_);
          }
        }
        if (k8_ && !kv_fp8_only_) {
          glim::pack_global_page_f16_to_fp8<<<dim3(glim::KV_PG, nglobal_), kvh_ * glim::ATT_HD, 0, st_>>>(
              kcache_, vcache_, k8_, vt8_, t[i], kvh_, kv_ls_, kv_ps_);
        }
      }
      ok = f.ok;
    }
  }
  ok = persist_agree(ok);
  if (ok) {
    SlotHost x{h.cur_R, h.pos0, n};
    snap_apply(psnap_ld_, x, n - 1);
  } else {
    kv_.map(slot_, -1, 0, false, dirty);
  }
  kv_upload(dirty);
  VE_CUDA(cudaStreamSynchronize(st_));
  return ok;
}

void MuseGlimmer::persist_drop(int entry) {
  if (leader()) send_cmd(CMD_PERSIST_DROP, {}, 0, entry);
  if (pdir_.empty()) return;
  ::unlink(persist_path(entry, 'p').c_str());
  ::unlink(persist_path(entry, 'r').c_str());
}

void MuseGlimmer::reset() {
  if (leader()) send_cmd(CMD_RESET, {}, 0);
  VE_CUDA(cudaStreamSynchronize(st_));
  if (kv_.pool && !kv_.writable(slot_, 0, kv_.ext(slot_))) {
    std::vector<char> dirty;
    kv_.map(slot_, -1, 0, false, dirty);
    kv_upload(dirty);
  }
  sh_[slot_] = {0, 0, 0};
}

// ---- TP2 leader / follower ----
namespace {
struct Cmd {
  int op, n, pos0, a;
  float temp, top_p;
  int top_k, pad;
  unsigned long long seed;
};
}  // namespace

void MuseGlimmer::send_cmd(int op, const std::vector<int>& tokens, int pos0, int a, float temp, int top_k, float top_p,
                           unsigned long long seed) {
  Cmd c{op, (int)tokens.size(), pos0, a, temp, top_p, top_k, 0, seed};
  comm_->send_host(&c, sizeof c);
  if (c.n) comm_->send_host(tokens.data(), (size_t)c.n * 4);
}

void MuseGlimmer::serve_follower() {
  VE_CHECK(tp_ > 1 && rank_ == 1, "serve_follower: only rank 1");
  std::vector<int> tok, out(MR);
  for (;;) {
    Cmd c;
    comm_->recv_host(&c, sizeof c);
    tok.resize(c.n);
    if (c.n) comm_->recv_host(tok.data(), (size_t)c.n * 4);
    switch (c.op) {
      case CMD_STEP: step(tok, c.pos0); break;
      case CMD_ACCEPT: accept(c.a); break;
      case CMD_LOGPROBS: row_logprobs(c.a, tok.data(), c.top_k, nullptr, nullptr, nullptr); break;
      case CMD_PENALIZE: {
        const int R = tok[0], n = tok[1];
        penalize_logits(R, reinterpret_cast<const float*>(tok.data() + 2), tok.data() + 2 + 3 * R, tok.data() + 3 + 4 * R,
                        reinterpret_cast<const float*>(tok.data() + 3 + 4 * R + n));
        break;
      }
      case CMD_MASK: {
        std::vector<char> on(tok[0]);
        for (int r = 0; r < tok[0]; r++) on[r] = (char)tok[2 + r];
        mask_logits(tok[0], reinterpret_cast<const uint32_t*>(tok.data() + 2 + tok[0]), tok[1], on.data());
        break;
      }
      case CMD_ARGMAX: argmax_all(c.a, out.data()); break;
      case CMD_SAMPLE: sample_all(c.a, c.temp, c.top_k, c.top_p, c.seed, out.data()); break;
      case CMD_RESET: reset(); break;
      case CMD_SNAP_SAVE: snap_save(c.a); break;
      case CMD_SNAP_RESTORE: snap_restore(c.a, c.pos0); break;
      case CMD_SLOT: select_slot(c.a); break;
      case CMD_SAMPLE_MULTI: {
        std::vector<ops::RowSample> rs(c.a);
        std::memcpy(rs.data(), tok.data(), rs.size() * sizeof(ops::RowSample));
        sample_rows_multi(c.a, rs, out.data());
        break;
      }
      case CMD_ACCEPT_MULTI: accept_multi(tok); break;
      case CMD_STEP_MULTI: {
        const int nseg = tok[0];
        std::vector<SeqRows> segs(nseg);
        size_t at = 1 + 3 * (size_t)nseg;
        for (int g = 0; g < nseg; g++) {
          segs[g].slot = tok[1 + 3 * g]; segs[g].pos0 = tok[2 + 3 * g];
          const int n = tok[3 + 3 * g];
          segs[g].tokens.assign(tok.begin() + at, tok.begin() + at + n);
          at += n;
        }
        step_multi(segs);
        break;
      }
      case CMD_DF_DRAFT: { int d[Model::MAX_R]; float cf[Model::MAX_R]; block_draft(c.a, c.pos0, d, cf); break; }
      case CMD_SET_TREES: {
        std::vector<DraftTree> tr(c.a);
        if (c.a > 0) std::memcpy(tr.data(), tok.data(), (size_t)c.a * sizeof(DraftTree));
        set_next_trees(tr);
        break;
      }
      case CMD_IMG: {
        std::vector<uint16_t> emb((size_t)c.a * D_);
        if (c.a > 0) comm_->recv_host(emb.data(), emb.size() * 2);
        stage_images_local(tok, emb.data());
        break;
      }
      case CMD_DF_ABSORB: block_absorb(c.a); break;
      case CMD_DF_VERIFY: {
        std::vector<int> picks(c.a);
        int d[Model::MAX_R], nd = 0;
        float cf[Model::MAX_R];
        const ops::RowSample rs{c.temp, c.top_k, c.top_p, 0, c.seed};
        block_verify(tok, c.pos0, picks.data(), d, cf, &nd, c.temp > 0.f ? &rs : nullptr);
        break;
      }
      case CMD_DF_VERIFY_MULTI: {
        const int nseg = tok[0];
        std::vector<SeqRows> segs(nseg);
        size_t at = 1 + 3 * (size_t)nseg;
        for (int g = 0; g < nseg; g++) {
          segs[g].slot = tok[1 + 3 * g]; segs[g].pos0 = tok[2 + 3 * g];
          const int n = tok[3 + 3 * g];
          segs[g].tokens.assign(tok.begin() + at, tok.begin() + at + n);
          at += n;
        }
        std::vector<int> pk(MAX_DEC), acc;
        std::vector<int> dr(Dflash2::NBMAX * (Dflash2::MAX_B - 1));
        std::vector<float> cf(dr.size());
        std::vector<ops::RowSample> rsv;
        if (c.a) {
          rsv.resize((tok.size() - at) * 4 / sizeof(ops::RowSample));
          std::memcpy(rsv.data(), tok.data() + at, rsv.size() * sizeof(ops::RowSample));
        }
        block_verify_multi(segs, pk.data(), acc, dr.data(), cf.data(), c.a ? &rsv : nullptr);
        break;
      }
      case CMD_PERSIST_SAVE: persist_save(c.a, c.pos0); break;
      case CMD_PERSIST_SEQ: persist_seq(tok[0], tok[1], c.a, tok[2], c.pos0, tok[3] != 0); break;
      case CMD_PERSIST_WAIT: persist_wait(); break;
      case CMD_PERSIST_LOAD: persist_load(c.a, tok); break;
      case CMD_PERSIST_DROP: persist_drop(c.a); break;
      case CMD_SEQ_PARK: seq_park(c.a, c.pos0); break;
      case CMD_SEQ_MAP: seq_map(c.a, c.pos0, tok[0] != 0, tok[1]); break;
      case CMD_SEQ_CUT: seq_cut(c.a, c.pos0); break;
      case CMD_SEQ_ORDER: {
        std::vector<std::pair<int, int>> st;
        for (size_t i = 0; i + 1 < tok.size(); i += 2) st.push_back({tok[i], tok[i + 1]});
        seq_order(st);
        break;
      }
      case CMD_SEQ_CLEAR: seq_clear(); break;
      case CMD_STEER: steer_.set_slot(c.a, c.temp); break;
      case CMD_STEER_LOAD: {
        std::vector<uint8_t> raw(c.a);
        if (c.a > 0) comm_->recv_host(raw.data(), raw.size());
        if (steer_.load_bytes(raw.data(), raw.size(), st_)) clear_graphs();
        break;
      }
      case CMD_STEER_CAP: steer_.enable_capture(c.a != 0); break;
      case CMD_STOP:
        if (pw_.joinable()) pw_.join();
        VE_CUDA(cudaStreamSynchronize(st_));
        return;
      default: VE_CHECK(false, "follower: unknown cmd %d", c.op);
    }
  }
}

void MuseGlimmer::stop_follower() {
  if (pw_.joinable()) pw_.join();
  if (leader()) send_cmd(CMD_STOP, {}, 0);
}

void MuseGlimmer::set_all_logits(bool on) {
  VE_CHECK(tp_ == 1, "perplexity mode requires tp = 1");
  all_logits_ = on;
  if (on && !logits_all_) {
    logits_all_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * vocab_local_ * 4, st_));
    nll_dev_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4, st_));
    top1_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4, st_));
    tgt_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4, st_));
  }
}

void MuseGlimmer::rows_nll(const int* targets, float* nll, int* top1) {
  const int R = sh_[slot_].cur_R;
  VE_CHECK(all_logits_ && R <= ALL_LOGITS_ROWS, "rows_nll: bad R");
  const float* l = R <= MAX_R ? logits_ : logits_all_;
  VE_CUDA(cudaMemcpyAsync(tgt_dev_, targets, R * 4, cudaMemcpyHostToDevice, st_));
  ops::row_nll<<<R, 1024, 0, st_>>>(l, vocab_local_, tgt_dev_, nll_dev_, top1_dev_);
  VE_CUDA(cudaMemcpyAsync(nll, nll_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(top1, top1_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

}  // namespace ve
