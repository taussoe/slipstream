#include <chrono>
#include <map>
#include <iterator>
#include <array>
#include "models/glm5.h"
#include "models/glm5_mega.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cuda_fp8.h>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include "comm/comm.h"
#include "comm/comm_dev.cuh"
#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/f16w_gemm.cuh"
#include "kernels/glm5_ops.cuh"
#include "kernels/exl3.cuh"
#include "kernels/kda.cuh"
#include "kernels/moe_a4.cuh"
#include "kernels/ops.cuh"
#include "models/pfile.cuh"

namespace ve {
static __global__ void union_acc(const int* n_slots, unsigned* st);   // VE_UNION_STATS (defined below)

using glm::D;
using glm::S;
using glm::W;
constexpr int MR = STEP_MR;
static_assert(glm::CONV_RING >= 3 + Glm5::MAX_R && glm::IK_RING >= 3 + Glm5::MAX_R,
              "conv / indexer rings: all rows of a step are stored before any row reads its 3 predecessors");
constexpr int IN_CTL = 4 * MR;
constexpr int IN_INTS = 4 * MR + 2 * CTL_INTS;   // + ctl B (second half of a pipelined prefill: nothing pending)
constexpr int PROTO_VERSION = 8;   // 2: CMD_DF_VERIFY_MULTI, 3: sampled DFlash verify, 4: CMD_PENALIZE, 5: CMD_LOGPROBS, 6: CMD_IMG, 7: CMD_SEQ_*, 8: CMD_STEER*

static void* dalloc(Arena& a, size_t bytes) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemset(p, 0, bytes));
  return p;
}

// VE_EXL3=<prefix>: EXL3 expert overlay (tools/exl3_overlay.py) <prefix>_r<rank> for a weight set <dir>_r<rank>
// (<prefix> itself for an unranked dir). The base set's FP4 experts / shared expert of the overlay's layers stay on
// the host (not loaded).
static std::string exl3_dir(const std::string& dir) {
  const char* e = std::getenv("VE_EXL3");
  if (!e || !*e) return "";
  std::string d = dir;
  while (!d.empty() && d.back() == '/') d.pop_back();
  const size_t n = d.size();
  const bool ranked = n > 3 && d[n - 3] == '_' && d[n - 2] == 'r' && d[n - 1] >= '0' && d[n - 1] <= '9';
  return std::string(e) + (ranked ? d.substr(n - 3) : "");
}

static std::vector<std::string> exl3_host_only(const std::string& xdir) {
  std::vector<std::string> h;
  if (xdir.empty()) return h;
  const Json idx = Json::parse_file(xdir + "/index.json");
  for (auto& L : idx["exl3_layers"].arr) {
    const std::string p = "^L" + std::to_string(L.as_int()) + ".mlp.";
    h.push_back(p + "experts.");
    h.push_back(p + "shared.");
  }
  return h;
}

Glm5::Glm5(const std::string& dir, double arena_gb, Comm* comm)
    : arena_((size_t)(arena_gb * 1e9)), vb_(dir, arena_, loader_, exl3_host_only(exl3_dir(dir))), comm_(comm) {
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  if (const std::string xd = exl3_dir(dir); !xd.empty()) {
    vbx_ = std::make_unique<VBin>(xd, arena_, loader_, std::vector<std::string>{});
    const Json& t = vbx_->index()["tp"];
    VE_CHECK(vbx_->index()["model"].as_str() == "glm5_next.exl3_overlay", "%s: not an EXL3 overlay", xd.c_str());
    VE_CHECK(t["rank"].as_int() == vb_.index()["tp"]["rank"].as_int() && t["size"].as_int() == vb_.index()["tp"]["size"].as_int(),
             "%s: tensor-parallel rank does not match %s", xd.c_str(), dir.c_str());
  }
  const Json& c = vb_.config();
  VE_CHECK(vb_.index()["model"].as_str() == "glm5_next", "not a glm5_next weight file");
  L_ = (int)vb_.index()["layers"].as_int();
  if (const char* e = std::getenv("VE_LAYERS")) L_ = std::min(L_, std::atoi(e));
  vocab_ = (int)c["vocab_size"].as_int();
  n_exp_ = (int)c["n_routed_experts"].as_int();
  topk_ = (int)c["num_experts_per_tok"].as_int();
  eps_ = (float)c["rms_norm_eps"].as_double();
  hc_eps_ = (float)c["hc_eps"].as_double();
  limit_ = (float)c["swiglu_limit"].as_double();
  rscale_ = (float)c["routed_scaling_factor"].as_double();
  VE_CHECK(c["hidden_size"].as_int() == D && c["hc_mult"].as_int() == S, "unexpected hidden size / streams");
  VE_CHECK(n_exp_ <= 512 && topk_ == 8, "router kernels assume <= 512 experts, top-8");
  if (const char* e = std::getenv("VE_TOPK")) topk_ = std::atoi(e);   // fewer routed experts per token (research/19: fixed top-k)
  VE_CHECK(topk_ >= 1 && topk_ <= 8, "VE_TOPK %d: 1..8", topk_);
  if (vb_.index().has("tp")) { tp_ = (int)vb_.index()["tp"]["size"].as_int(); rank_ = (int)vb_.index()["tp"]["rank"].as_int(); }
  VE_CHECK(tp_ == 1 || (tp_ == 2 && comm_ && comm_->rank() == rank_), "weights are tp=%d rank %d but comm does not match", tp_, rank_);
  H_ = 64 / tp_;
  IE_ = (int)c["moe_intermediate_size"].as_int() / tp_;
  ID_ = (int)c["intermediate_size"].as_int() / tp_;
  if (const char* e = std::getenv("VE_MAX_POS")) max_pos_ = std::atoi(e);
  if (const char* e = std::getenv("VE_PF_ROWS")) pf_max_ = std::atoi(e);
  VE_CHECK(pf_max_ >= MAX_R && pf_max_ <= MR, "VE_PF_ROWS must be %d..%d", MAX_R, MR);
  VE_CHECK(max_pos_ % 512 == 0, "VE_MAX_POS must be a multiple of 512");
  nch_ = (glm::TOK_LD + glm::ATT_CH - 1) / glm::ATT_CH;   // attention chunks per row (token lists <= TOK_LD)

  if (const char* e = std::getenv("VE_GLM_FMT")) fmt_ = e;
  if (std::getenv("VE_NO_GRAPHS")) use_graphs_ = false;
  if (const char* e = std::getenv("VE_AR16")) ar16_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_PREFILL_FP8")) prefill_fp8_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_PREFILL_A4")) prefill_a4_ = std::atoi(e) != 0;
  // VE_X3_FP8=1: EXL3 prefill experts on FP8 MMAs (opt-in). 16k prefill +11%, KL vs BF16 unchanged, but decode after
  // it was slower on 7 of 9 prompts (DFlash2 acceptance; mean -4.5%, a 2.3k-token prompt -17%), 2026-10-10
  // VE_X3_FP8_MIN=N: only prefill chunks of >= N rows (long prompts, where prefill time matters)
  // Fixed-text drafter accuracy (grun --df-tf, 6 prompts): -1.8% matched drafts per round after an FP8 prefill
  if (const char* e = std::getenv("VE_X3_FP8")) x3_fp8_min_ = std::atoi(e) != 0 ? 1 : 0;
  if (const char* e = std::getenv("VE_X3_FP8_MIN")) x3_fp8_min_ = std::max(0, std::atoi(e));
  if (const char* e = std::getenv("VE_ATT_TC")) att_tc_ = std::atoi(e);   // 0 fp32 CUDA cores, 1 tc, 2 tc v2
  if (const char* e = std::getenv("VE_TC_PROJ")) tc_proj_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_PIPE_MIN")) pipe_min_ = std::atoi(e);   // 0: never pipeline
  if (std::getenv("VE_CALIB_DUMP") || std::getenv("VE_TAP_DUMP")) pipe_min_ = 0;   // dumps: one view of every prefill chunk
  if (const char* e = std::getenv("VE_PF_BF16")) pf_bf16_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_A4_ROWS")) a4_rows_ = std::atoi(e);   // W4A4 MoE group rows: 64 | 128
  if (const char* e = std::getenv("VE_FP8_V2")) fp8_v2_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_IDX_TC")) idx_tc_ = std::atoi(e);
  VE_CUDA(cudaFuncSetAttribute(glm::idx_scores_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glm::IDX_TC_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glm::idx_scores_tc2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glm::IDX_TC2_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glm::mla_attn_tc2s, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glm::TC2_SMEM));
  const int first_dense = (int)c["first_k_dense_replace"].as_int();
  for (int i = 0; i < L_; i++) {
    const std::string p = "L" + std::to_string(i) + ".";
    Layer y;
    y.kda = c["layer_types"][i].as_str() == "linear_attention";
    y.dense = i < first_dense;
    y.hc_attn = {vb_.dev<__nv_bfloat16>(p + "hc_attn_fn"), vb_.dev<float>(p + "hc_attn_base"), vb_.dev<float>(p + "hc_attn_scale")};
    y.hc_ffn = {vb_.dev<__nv_bfloat16>(p + "hc_ffn_fn"), vb_.dev<float>(p + "hc_ffn_base"), vb_.dev<float>(p + "hc_ffn_scale")};
    y.in_norm = vb_.dev<float>(p + "input_layernorm");
    y.post_norm = vb_.dev<float>(p + "post_attention_layernorm");
    if (y.kda) {
      const std::string a = p + "kda.";
      y.ki = nk_++;
      y.in_all = dmat(a + "in_all", "kda_in|kda"); y.f_b = dmat(a + "f_b", "kda_lr"); y.g_b = dmat(a + "g_b", "kda_lr");
      y.o_proj = dmat(a + "o_proj", "kda_o|kda");
      y.conv = vb_.dev<float>(a + "conv"); y.dt_bias = vb_.dev<float>(a + "dt_bias"); y.A_log = vb_.dev<float>(a + "A_log");
      y.o_norm = vb_.dev<float>(a + "o_norm");
      VE_CHECK(y.in_all.n == glm::KdaDims{H_}.ld(), "%s: in_all rows %d", a.c_str(), y.in_all.n);
    } else {
      y = load_mla(p + "mla.", y);
    }
    y = load_moe(p + "mlp.", y);
    layers_.push_back(y);
  }
  // MTP layer (one more MLA cache index nm_)
  has_mtp_ = (vb_.has("mtp.eh_proj") || vb_.has("mtp.eh_proj.bf16")) && !std::getenv("VE_NO_MTP") &&
             L_ == (int)c["num_hidden_layers"].as_int();
  if (has_mtp_) {
    Layer y;
    y = load_mla("mtp.mla.", y);
    y = load_moe("mtp.mlp.", y);
    y.in_norm = vb_.dev<float>("mtp.input_layernorm");
    y.post_norm = vb_.dev<float>("mtp.post_attention_layernorm");
    mtp_ = y;
    mtp_eh_proj_ = dmat("mtp.eh_proj", "mtp_proj");
    mtp_enorm_ = vb_.dev<float>("mtp.enorm"); mtp_hnorm_ = vb_.dev<float>("mtp.hnorm");
    mtp_head_norm_ = vb_.dev<float>("mtp.head_norm");
    if (const char* e = std::getenv("VE_MTP_WIRING")) {   // e.g. "post,eh,res" (default, research/10 §9.2) / "pre,he,nores"
      const std::string w = e;
      mtp_pre_ = w.find("pre") != std::string::npos;
      mtp_eh_ = w.find("he") == std::string::npos;
      mtp_res_ = w.find("nores") == std::string::npos;
    }
    VE_CHECK(tp_ == 2 || mtp_eh_proj_.k == 2 * D, "mtp.eh_proj: unexpected K %d", mtp_eh_proj_.k);
  }
  embed_ = vb_.dev<__nv_bfloat16>("embed");
  final_norm_ = vb_.dev<float>("norm");
  lm_head_ = dmat("lm_head", "lm_head");
  vocab_local_ = lm_head_.n;
  vocab_off_ = rank_ * vocab_local_;
  mtp_head_ = lm_head_;
  mtp_v_ = vocab_local_;

  // ---- per-slot state
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::atoi(e);
  VE_CHECK(nslots_ >= 1 && nslots_ <= MAX_SEQ_SLOTS, "VE_SLOTS must be 1..%d", MAX_SEQ_SLOTS);
  const size_t nal = nslots_ + 1;
  sh_.assign(nal, SlotHost{});
  const glm::KdaDims dm{H_};
  sl_S_ = (size_t)nk_ * H_ * KDA_D * KDA_D;
  sl_ring_ = (size_t)nk_ * glm::CONV_RING * dm.qkv();
  sl_rec_ = (size_t)nk_ * 2 * MAX_R * dm.tokf();
  sl_tab_ = (size_t)nk_ * 2 * MAX_R;
  sl_ikr_ = (size_t)nm_ * glm::IK_RING * 2 * glm::ID;
  kda_S_ = static_cast<float*>(dalloc(arena_, nal * sl_S_ * 4));
  kda_ring_ = static_cast<float*>(dalloc(arena_, nal * sl_ring_ * 4));
  kda_rec_ = static_cast<float*>(dalloc(arena_, nal * sl_rec_ * 4));
  {
    std::vector<KdaToken> tabs(nal * sl_tab_);   // [slot][kda layer][2][MAX_R] -> records (same order)
    const int HK = H_ * KDA_D;
    for (size_t i = 0; i < tabs.size(); i++) {
      const float* b = kda_rec_ + i * dm.tokf();
      tabs[i] = {b, b + HK, b + 2 * HK, b + 3 * HK, b + 4 * HK};
    }
    kda_tab_ = static_cast<KdaToken*>(arena_.alloc(tabs.size() * sizeof(KdaToken)));
    VE_CUDA(cudaMemcpy(kda_tab_, tabs.data(), tabs.size() * sizeof(KdaToken), cudaMemcpyHostToDevice));
  }
  ikr_ = static_cast<float*>(dalloc(arena_, nal * sl_ikr_ * 4));
  // pool-owned prefix cache (VE_PREFIX_POOL=0: off, the cache stays with the slots): more, smaller snapshots, spent
  // across every cached conversation
  {
    const char* e = std::getenv("VE_PREFIX_POOL");
    kv_.pool = !(e && std::atoi(e) == 0);
  }
  nsnap_ = kv_.pool ? 6 * nslots_ : 2 * nslots_;   // pool mode: 24 for the server's 4 slots
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::atoi(e);
  if (nsnap_ <= 0) kv_.pool = false;

  // ---- scratch: decode buffers for MAX_R rows, row buffers for prefill chunks of pf_max_ rows
  const int R = MAX_STEP, RB = std::max(MAX_STEP, pf_max_);   // decode buffers: a batched step's rows
  const size_t wide = std::max<size_t>({(size_t)dm.ld(), (size_t)glm::X_ALL, (size_t)H_ * glm::QKD + 4096, (size_t)n_exp_});
  h_ = static_cast<float*>(dalloc(arena_, (size_t)RB * W * 4));
  h16_ = reinterpret_cast<__nv_bfloat16*>(h_);   // prefill bf16 streams alias the fp32 stream buffer
  part_ = static_cast<float*>(dalloc(arena_, (size_t)RB * glm::HC_KS * glm::HC_PART * 4));
  coef_ = static_cast<float*>(dalloc(arena_, (size_t)RB * glm::HC_CF * 4));
  f_a = static_cast<float*>(dalloc(arena_, (size_t)RB * wide * 4));
  f_b = static_cast<float*>(dalloc(arena_, (size_t)RB * wide * 4));
  f_c = static_cast<float*>(dalloc(arena_, (size_t)RB * H_ * KDA_D * 4));
  f_g = static_cast<float*>(dalloc(arena_, (size_t)RB * H_ * KDA_D * 4));
  y_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  ysum_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  xdbg_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  wgt_ = static_cast<float*>(dalloc(arena_, (size_t)RB * glm::IH * 4));
  // decode: chunk partials; prefill: the per-head staging of the tensor-core absorbed projections (640 floats / row / head)
  att_ = static_cast<float*>(dalloc(arena_, (size_t)std::max(R * nch_ * glm::LAT, RB * 640) * H_ * 4));
  ml_ = static_cast<float*>(dalloc(arena_, (size_t)std::max(R * nch_, RB) * H_ * 2 * 4));
  olat_ = static_cast<float*>(dalloc(arena_, (size_t)RB * H_ * glm::LAT * 4));
  logits_ = static_cast<float*>(dalloc(arena_, (size_t)R * vocab_local_ * 4));
  hid_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  hidn_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  if (has_mtp_) {
    mtp_u_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
    mtp_chain_ = static_cast<float*>(dalloc(arena_, (size_t)nal * D * 4));
    mtp_logits_ = static_cast<float*>(dalloc(arena_, (size_t)R * vocab_local_ * 4));
    mtp_hsrc_ = static_cast<float*>(dalloc(arena_, (size_t)RB * D * 4));
  }
  idx_rb_ = (int)std::max<size_t>(MAX_R, std::min<size_t>(RB, (256ull << 20) / ((size_t)(max_pos_ / 4) * 4)));
  idx_sc_ = static_cast<float*>(dalloc(arena_, (size_t)2 * idx_rb_ * (max_pos_ / 4) * 4));   // 2 row blocks (pipe views)
  idx_q16_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)idx_rb_ * glm::IH * glm::ID * 2));
  ikc_ = static_cast<float*>(dalloc(arena_, (size_t)RB * glm::ID * 4));
  gatec_ = static_cast<float*>(dalloc(arena_, (size_t)RB * glm::ID * 4));
  tok_cnt_ = static_cast<int*>(dalloc(arena_, (size_t)RB * 4));
  tok_idx_ = static_cast<int*>(dalloc(arena_, (size_t)RB * glm::TOK_LD * 4));
  xq8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)RB * 16384));
  xs8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)RB * 16384 / 32));
  const int max_slots = R * topk_ + 1;
  moe_part_ = static_cast<float*>(dalloc(arena_, (size_t)max_slots * R * D * 4));
  pair_w_ = static_cast<float*>(dalloc(arena_, (size_t)RB * (topk_ + 1) * 4));
  pair_e_ = static_cast<int*>(dalloc(arena_, (size_t)RB * (topk_ + 1) * 4));
  slot_w_ = static_cast<float*>(dalloc(arena_, (size_t)max_slots * R * 4));
  slot_expert_ = static_cast<int*>(dalloc(arena_, (size_t)max_slots * 4));
  row_slot_ = static_cast<int*>(dalloc(arena_, (size_t)R * (topk_ + 1) * 4));
  n_slots_ = static_cast<int*>(dalloc(arena_, 4));
  union_cnt_ = static_cast<unsigned*>(dalloc(arena_, 4));
  if (std::getenv("VE_UNION_STATS")) {
    ustat_ = static_cast<unsigned*>(dalloc(arena_, 2 * (MAX_STEP + 1) * 4));
    VE_CUDA(cudaMemset(ustat_, 0, 2 * (MAX_STEP + 1) * 4));
  }
  argmax_dev_ = static_cast<int*>(dalloc(arena_, (size_t)R * 4));
  conf_dev_ = static_cast<float*>(dalloc(arena_, (size_t)R * 4));
  rs_dev_ = static_cast<ops::RowSample*>(dalloc(arena_, (size_t)R * sizeof(ops::RowSample)));
  draw_pos_dev_ = static_cast<int*>(dalloc(arena_, 4));
  cand_local_ = static_cast<float*>(dalloc(arena_, (size_t)R * ops::SAMPLE_K * 2 * 4));
  cand_remote_ = static_cast<float*>(dalloc(arena_, (size_t)R * ops::SAMPLE_K * 2 * 4));
  x16_ = static_cast<__half*>(dalloc(arena_, (size_t)RB * D * 2));
  ve::l2::pin_stream(st_, h_, 2ull << 20, "glm5");
  if (has_mtp_) build_draft_head(dir);
  t16_ = static_cast<__half*>(dalloc(arena_, (size_t)RB * H_ * glm::QKD * 2));
  q16_ = static_cast<__half*>(dalloc(arena_, (size_t)RB * 1536 * 2));
  fa16_ = static_cast<__half*>(dalloc(arena_, (size_t)RB * 128 * 2));
  ga16_ = static_cast<__half*>(dalloc(arena_, (size_t)RB * 128 * 2));
  moe_h_ = static_cast<__half*>(dalloc(arena_, (size_t)std::max(max_slots * IE_, ID_) * R * 2));
  qt_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)RB * H_ * glm::LAT * 2));
  {   // prefill: KDA records of a chunk (+ their table), grouped-MoE work arrays
    const glm::KdaDims dmp{H_};
    rec_pf_ = static_cast<float*>(dalloc(arena_, (size_t)RB * dmp.tokf() * 4));
    std::vector<KdaToken> tp(RB);
    const int HK = H_ * KDA_D;
    for (int i = 0; i < RB; i++) {
      const float* b = rec_pf_ + (size_t)i * dmp.tokf();
      tp[i] = {b, b + HK, b + 2 * HK, b + 3 * HK, b + 4 * HK};
    }
    tab_pf_ = static_cast<KdaToken*>(arena_.alloc(tp.size() * sizeof(KdaToken)));
    VE_CUDA(cudaMemcpy(tab_pf_, tp.data(), tp.size() * sizeof(KdaToken), cudaMemcpyHostToDevice));
    const size_t np = (size_t)RB * (topk_ + 1);
    n_groups_ = static_cast<int*>(dalloc(arena_, 4));
    group_expert_ = static_cast<int*>(dalloc(arena_, np * 4));
    group_off_ = static_cast<int*>(dalloc(arena_, np * 4));
    group_cnt_ = static_cast<int*>(dalloc(arena_, np * 4));
    pair_list_ = static_cast<int*>(dalloc(arena_, np * 4));
    hpair_ = static_cast<__half*>(dalloc(arena_, std::max(np * IE_, (size_t)RB * ID_) * 2));
    ypair_ = static_cast<float*>(dalloc(arena_, np * D * 2));   // f16 pair outputs (prefill)
    aq_ = static_cast<uint8_t*>(dalloc(arena_, np * D / 2));
    aqs_ = static_cast<uint8_t*>(dalloc(arena_, np * a4::qs_ld(D)));
    if (n_exl3_) {
      x3_xh_ = static_cast<__half*>(dalloc(arena_, std::max((size_t)max_slots * 2 * R * D, np * 2 * D) * 2));
      x3_z_ = dalloc(arena_, std::max((size_t)max_slots * 2 * R * IE_ * 4, np * 2 * IE_ * 2));
      x3_s_ = static_cast<float*>(dalloc(arena_, np * 3 * 4));
      x3_cnt_ = static_cast<int*>(dalloc(arena_, (size_t)max_slots * 4));
      x3_rows_ = static_cast<int*>(dalloc(arena_, (size_t)max_slots * R * 4));
      x3_jpos_ = static_cast<int*>(dalloc(arena_, (size_t)R * (topk_ + 1) * 4));
    }
  }
  {   // dense MLP as a one-expert table: slot 0 = expert 0, weight 1 for every row
    dense_n_ = static_cast<int*>(dalloc(arena_, 4));
    dense_e_ = static_cast<int*>(dalloc(arena_, 4));
    dense_w_ = static_cast<float*>(dalloc(arena_, (size_t)R * 4));
    const int one = 1;
    std::vector<float> ones(R, 1.f);
    VE_CUDA(cudaMemcpy(dense_n_, &one, 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(dense_w_, ones.data(), R * 4, cudaMemcpyHostToDevice));
  }
  in_dev_ = static_cast<int*>(dalloc(arena_, (size_t)IN_INTS * 4));
  pend_ = in_dev_ + IN_CTL + CTL_PEND;
  tok_dev_ = in_dev_; pos_dev_ = in_dev_ + MR; ctl_dev_ = in_dev_ + IN_CTL;
  VE_CUDA(cudaMallocHost(&in_host_, (size_t)IN_INTS * 4));
  std::memset(in_host_, 0, (size_t)IN_INTS * 4);

  if (tp_ > 1) {   // both ranks must issue the same kernels and collectives
    char fp[256] = {}, peer[256] = {};
    std::snprintf(fp, sizeof fp, "glm5 proto %d slots %d layers %d maxpos %d pf %d ar16 %d fp8 %d a4 %d pipe %d bf16 %d fmt %s mega %s df %d exl3 %d idxtc %d x3fp8 %d topk %d pool %d snaps %d", PROTO_VERSION,
                  nslots_, L_, max_pos_, pf_max_, (int)ar16_, (int)prefill_fp8_, (int)prefill_a4_, pipe_min_, (int)pf_bf16_, fmt_.c_str(),
                  std::getenv("VE_MEGA") ? std::getenv("VE_MEGA") : "0",
                  (int)(std::getenv("VE_DFLASH") && *std::getenv("VE_DFLASH")), n_exl3_, (int)idx_tc_, x3_fp8_min_, topk_, (int)kv_.pool, nsnap_);
    if (rank_ == 0) { comm_->send_host(fp, sizeof fp); comm_->recv_host(peer, sizeof peer); }
    else { comm_->recv_host(peer, sizeof peer); comm_->send_host(fp, sizeof fp); }
    VE_CHECK(!std::strcmp(fp, peer), "rank mismatch (rebuild both nodes / same VE_* modes): this rank '%s', peer '%s'", fp, peer);
  }
  steer_.init(L_, D, pf_max_, nslots_);
  if (tp_ == 1) {
    std::vector<uint8_t> raw;
    if (steer_.read_env_bytes(raw)) steer_.load_bytes(raw.data(), raw.size(), st_);
  } else if (rank_ == 0) {
    std::vector<uint8_t> raw;
    steer_.read_env_bytes(raw);
    const uint32_t sz = (uint32_t)raw.size();
    comm_->send_host(&sz, sizeof sz);
    if (sz) {
      comm_->send_host(raw.data(), sz);
      steer_.load_bytes(raw.data(), sz, st_);
    }
  } else {
    uint32_t sz = 0;
    comm_->recv_host(&sz, sizeof sz);
    if (sz) {
      std::vector<uint8_t> raw(sz);
      comm_->recv_host(raw.data(), sz);
      steer_.load_bytes(raw.data(), sz, st_);
    }
  }
  if (tc_proj_) pack_prefill_weights();
  if (const char* e = std::getenv("VE_DFLASH"); e && *e) {   // block drafter: tensor parallel over the ranks
    const char* t = std::getenv("VE_DFLASH_TARGET");
    VE_CHECK(t && *t, "VE_DFLASH needs VE_DFLASH_TARGET (the target's HF snapshot: its bf16 lm_head)");
    df_ = std::make_unique<Dflash2>(e, t, embed_, vocab_, nslots_, arena_, loader_, st_, rank_, tp_, comm_,
                                    Fp4Matrix{}, 1.f, 0.f, true);
    taps_cap_ = std::max(Dflash2::ABSORB_MAX, MAX_R);
    taps_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)taps_cap_ * Dflash2::NTAP * D * 2));
  }
  if (const char* e = std::getenv("VE_TAP_DUMP"); e && *e && rank_ == 0) {
    tapd_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)pf_max_ * Dflash2::NTAP * D * 2));
    tapd8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)pf_max_ * Dflash2::NTAP * D));
    tapd_sc_ = static_cast<float*>(dalloc(arena_, (size_t)pf_max_ * Dflash2::NTAP * 4));
  }
  {   // vision (VE_VISION=<dir>, rank 0 encodes; the follower only takes the rows) and the image-row staging buffers
    img_stage_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)pf_max_ * D * 2));
    img_rows_ = static_cast<int*>(arena_.alloc((size_t)pf_max_ * 4));
    if (rank_ == 0)   // (the KV pool below takes the smaller of the two ranks' pools)
      if (const char* e = std::getenv("VE_VISION"); e && *e) {
        const char* mt = std::getenv("VE_VISION_MAX_TOKENS");
        vis_ = std::make_unique<VisionTower>(e, arena_, loader_, mt ? std::atoi(mt) : 8000);
      }
  }
  {   // prefix-cache snapshots (after the drafter: they carry its context ring)
    snap_sz_ = sl_S_ + 3 * (size_t)nk_ * glm::KdaDims{H_}.qkv() + (size_t)nk_ * MAX_R * glm::KdaDims{H_}.tokf() + sl_ikr_ +
               (size_t)vocab_local_ + D + (df_ ? df_->ctx_bytes() / 4 : 0);
    if (nsnap_ > 0) snaps_ = static_cast<float*>(dalloc(arena_, (size_t)nsnap_ * snap_sz_ * 4));
    snap_slot_.assign(nsnap_, -1);
    snap_sh_.assign(nsnap_, SlotHost{});
    if (nsnap_ > 0)
      std::fprintf(stderr, "[glm5] prefix cache: %d snapshots of %.1f MB%s\n", nsnap_, snap_sz_ * 4 / 1e6,
                   kv_.pool ? ", pages held by sequences (pool mode)" : "");
  }
  kv_alloc_pool();   // last: the rest of the arena (both ranks: the same size)
  persist_init(dir);
  if (const char* e = std::getenv("VE_MEGA")) {   // both ranks run the same op list (same collectives in the same order)
    mega_ = std::atoi(e) != 0 && build_mega();
    if (std::atoi(e) != 0 && !mega_) std::fprintf(stderr, "[glm5] decode megakernel: unsupported formats, kernel path\n");
  }
  std::fprintf(stderr, "[glm5] %d layers (%d KDA, %d MLA), tp %d rank %d, %d slots, max_pos %d, arena %.2f GB used\n", L_,
               nk_, nm_, tp_, rank_, nslots_, max_pos_, arena_.used() / 1e9);
  if (x3_mixed())
    std::fprintf(stderr,
                 "[glm5] EXL3 widths: gate/up 2b:%d 2.5b:%d 3b:%d 3.5b:%d 4b:%d, down 2b:%d 2.5b:%d 3b:%d 3.5b:%d 4b:%d\n",
                 x3_bits_[0][4], x3_bits_[0][5], x3_bits_[0][6], x3_bits_[0][7], x3_bits_[0][8],
                 x3_bits_[1][4], x3_bits_[1][5], x3_bits_[1][6], x3_bits_[1][7], x3_bits_[1][8]);
}

// DFlash2 taps: the mean of the 4 mHC streams of rows row0.. (h [R][S][D]) -> taps[r - row0][slot][D] bf16. grid (D/256, n)
template <typename T>
static __global__ void tap_mean(const T* __restrict__ h, int row0, int slot, __nv_bfloat16* __restrict__ taps) {
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const T* hr = h + (size_t)(row0 + r) * S * D;
  float v = 0.f;
#pragma unroll
  for (int s2 = 0; s2 < S; s2++) v += (float)hr[s2 * D + d];
  taps[((size_t)r * Dflash2::NTAP + slot) * D + d] = __float2bfloat16(v * 0.25f);
}

// VE_CALIB_DUMP=<dir> (+ VE_CALIB_LAYERS=a,b,..): during prefill, the MoE input rows of those layers (f16 [R][D], what
// the experts see) and their routing (pair ids / weights [R][topk+1], the last entry = shared expert) are appended to
// <dir>/L<layer>.{x16,ids,w} -- calibration data for expert quantization (rank 0 only; pipelined prefill is off).
// VE_CALIB_NOX=1: routing only (no .x16; research/19 routing statistics, ~3 KB per token instead of ~340 KB)
void Glm5::calib_dump(int layer, int R) {
  static const char* dir = std::getenv("VE_CALIB_DUMP");
  if (!dir || layers_[layer].dense) return;
  static const std::string want = [] { const char* e = std::getenv("VE_CALIB_LAYERS"); return "," + std::string(e ? e : "") + ","; }();
  if (want != ",," && want.find("," + std::to_string(layer) + ",") == std::string::npos) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  const std::string b = std::string(dir) + "/L" + std::to_string(layer);
  if (std::getenv("VE_CALIB_Y")) {   // debug: this rank's routed-expert partial sums (the shared expert is skipped)
    std::vector<float> yv((size_t)R * D);
    VE_CUDA(cudaMemcpy(yv.data(), y_, yv.size() * 4, cudaMemcpyDeviceToHost));
    std::ofstream(b + ".r" + std::to_string(rank_) + ".y", std::ios::binary | std::ios::app)
        .write(reinterpret_cast<const char*>(yv.data()), yv.size() * 4);
  }
  if (rank_ != 0) return;
  const int K1 = topk_ + 1;
  static const bool nox = std::getenv("VE_CALIB_NOX") != nullptr;
  std::vector<int> ids((size_t)R * K1);
  std::vector<float> w((size_t)R * K1);
  if (!nox) {
    std::vector<__half> x((size_t)R * D);
    VE_CUDA(cudaMemcpy(x.data(), x16_, x.size() * 2, cudaMemcpyDeviceToHost));
    std::ofstream(b + ".x16", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(x.data()), x.size() * 2);
  }
  VE_CUDA(cudaMemcpy(ids.data(), pair_e_, ids.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(w.data(), pair_w_, w.size() * 4, cudaMemcpyDeviceToHost));
  std::ofstream(b + ".ids", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(ids.data()), ids.size() * 4);
  std::ofstream(b + ".w", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(w.data()), w.size() * 4);
}

// VE_TAP_DUMP: rows [R][NTAP][D] bf16 -> fp8 e4m3 with amax / 448 per row and tap. grid (NTAP, R), 256 threads
static __global__ void tap_fp8(const __nv_bfloat16* __restrict__ t, uint8_t* __restrict__ q, float* __restrict__ sc) {
  const size_t base = ((size_t)blockIdx.y * Dflash2::NTAP + blockIdx.x) * D;
  constexpr int PER = D / 256;
  float v[PER], m = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) { v[j] = __bfloat162float(t[base + j * 256 + threadIdx.x]); m = fmaxf(m, fabsf(v[j])); }
  __shared__ float red[8];
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int w = 0; w < 8; w++) m = fmaxf(m, red[w]);
  const float s = m > 0.f ? m / 448.f : 1.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const __nv_fp8_e4m3 f(v[j] / s);
    q[base + j * 256 + threadIdx.x] = f.__x;
  }
  if (threadIdx.x == 0) sc[(size_t)blockIdx.y * Dflash2::NTAP + blockIdx.x] = s;
}

// appends a step's R rows (positions pos0..) to <dir>/taps.f8 ([R][NTAP][D]), taps.sc ([R][NTAP] f32), hfin.f16
// ([R][D]: the final-normed hidden the lm_head reads, so a trainer can rebuild the target's whole next-token
// distribution) and taps.pos (pos0, R as int32): a record with pos0 0 starts a new sequence. For prefill-only runs
// (grun --multi --gen 1 --no-draft); the step's rows must all be committed
void Glm5::tap_dump(int R, int pos0) {
  static const std::string dir = std::getenv("VE_TAP_DUMP");
  tap_fp8<<<dim3(Dflash2::NTAP, R), 256, 0, st_>>>(tapd_, tapd8_, tapd_sc_);
  std::vector<uint8_t> q((size_t)R * Dflash2::NTAP * D);
  std::vector<float> sc((size_t)R * Dflash2::NTAP);
  std::vector<__half> hf((size_t)R * D);
  VE_CUDA(cudaMemcpyAsync(q.data(), tapd8_, q.size(), cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(sc.data(), tapd_sc_, sc.size() * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(hf.data(), x16_, hf.size() * 2, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  const int rec[2] = {pos0, R};
  std::ofstream(dir + "/taps.f8", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(q.data()), q.size());
  std::ofstream(dir + "/taps.sc", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(sc.data()), sc.size() * 4);
  std::ofstream(dir + "/hfin.f16", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(hf.data()), hf.size() * 2);
  std::ofstream(dir + "/taps.pos", std::ios::binary | std::ios::app).write(reinterpret_cast<const char*>(rec), sizeof rec);
}

void Glm5::capture_taps(int layer, int R) {
  if (!df_ && !tapd_) return;
  int slot = -1;
  for (int i = 0; i < Dflash2::NTAP; i++) if (Dflash2::TAP_LAYERS[i] == layer) slot = i;
  if (slot < 0) return;
  if (tapd_) {   // all R rows (VE_TAP_DUMP)
    if (pf16_) tap_mean<__nv_bfloat16><<<dim3(D / 256, R), 256, 0, st_>>>(h16_, 0, slot, tapd_);
    else tap_mean<float><<<dim3(D / 256, R), 256, 0, st_>>>(h_, 0, slot, tapd_);
  }
  if (!df_) return;
  const int kept = std::min(R, taps_cap_), row0 = R - kept;
  if (pf16_) tap_mean<__nv_bfloat16><<<dim3(D / 256, kept), 256, 0, st_>>>(h16_, row0, slot, taps_);
  else tap_mean<float><<<dim3(D / 256, kept), 256, 0, st_>>>(h_, row0, slot, taps_);
}

int Glm5::block_draft(int tok, int pos, int* out, float* conf) {
  if (!df_) return 0;
  if (leader()) send_cmd(CMD_DF_DRAFT, {}, pos, tok);
  return df_->draft(slot_, tok, pos, out, conf);
}

int Glm5::block_draft_max_seqs() const { return df_ ? Dflash2::NBMAX : 0; }

// after step_multi: picks of every row, per segment the accepted drafts (accept 1 + a), its accepted rows' taps absorbed
// into the drafter's context, then one batched draft of every segment's next block (one command for the follower)
bool Glm5::block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                              const std::vector<ops::RowSample>* rs) {
  if (!df_) return false;
  const int nseg = (int)segs.size();
  if (leader()) {   // the step_multi message layout, then (sampled) the rows' sampling rules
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
  if (rs) {   // position-keyed samples (step_multi left every row's position in in_dev_ + MR), as sample_rows_multi
    VE_CHECK((int)rs->size() == R && R <= MAX_STEP, "block_verify_multi: %zu sampling rules for %d rows", rs->size(), R);
    VE_CUDA(cudaMemcpyAsync(rs_dev_, rs->data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(logits_, R, in_dev_ + MR, 0.f, 0, 1.f, 0, argmax_dev_, rs_dev_);
  } else {
    pick_argmax(logits_, R, argmax_dev_);
  }
  VE_CUDA(cudaMemcpyAsync(picks, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  acc.assign(nseg, 0);
  int slots[Dflash2::NBMAX], toks[Dflash2::NBMAX], P[Dflash2::NBMAX];
  int pos0s[Dflash2::NBMAX], counts[Dflash2::NBMAX], firsts[Dflash2::NBMAX];
  for (int i = 0, first = 0; i < nseg; first += (int)segs[i].tokens.size(), i++) {
    const auto& g = segs[i];
    const int n = (int)g.tokens.size();
    int a = 0;
    while (a + 1 < n && picks[first + a] == g.tokens[a + 1]) a++;
    acc[i] = a;
    SlotHost& x = sh_[g.slot];
    VE_CHECK(1 + a <= x.cur_R, "block_verify_multi: %d rows after a step of %d", 1 + a, x.cur_R);
    x.pending = 1 + a;
    slots[i] = g.slot; toks[i] = picks[first + a]; P[i] = g.pos0 + 1 + a;
    pos0s[i] = g.pos0; counts[i] = 1 + a; firsts[i] = first;
  }
  df_->absorb_multi(slots, pos0s, counts, firsts, nseg, taps_);
  df_->draft_multi(slots, toks, P, nseg, drafts, conf);
  return true;
}

int Glm5::block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                       const ops::RowSample* rs) {
  if (!df_) return -1;
  const int R = (int)rows.size();
  if (leader()) {
    if (rs) send_cmd(CMD_DF_VERIFY, rows, pos, R, rs->temp, rs->top_k, rs->top_p, rs->seed);
    else send_cmd(CMD_DF_VERIFY, rows, pos, R);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_, "block_verify(%d): the last step kept %d logits rows", R, logits_rows_);
  if (rs && rs->temp > 0.f) pick(logits_, R, in_dev_ + MR, rs->temp, rs->top_k, rs->top_p, rs->seed, argmax_dev_);   // as sample_all
  else pick_argmax(logits_, R, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(picks, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  int a = 0;
  while (a + 1 < R && picks[a] == rows[a + 1]) a++;
  SlotHost& x = sh_[slot_];   // accept(1 + a), locally on each rank
  VE_CHECK(1 + a <= x.cur_R, "block_verify: %d rows after a step of %d", 1 + a, x.cur_R);
  x.pending = 1 + a;
  df_->absorb(slot_, taps_, std::min(1 + a, taps_n_), taps_pos0_);
  *nd = df_->draft(slot_, picks[a], pos + 1 + a, drafts, conf);
  return a;
}

void Glm5::block_absorb(int n) {
  if (!df_) return;
  if (leader()) send_cmd(CMD_DF_ABSORB, {}, 0, n);
  df_->absorb(slot_, taps_, n < 0 ? taps_n_ : std::min(n, taps_n_), taps_pos0_);
}

Glm5::Layer Glm5::load_mla(const std::string& a, Layer y) {
  y.mi = nm_++;
  y.x_all = dmat(a + "x_all", "mla_x|mla"); y.q_all = dmat(a + "q_all", "q_all"); y.mo_proj = dmat(a + "o_proj", "mla_o|mla");
  y.wkT = vb_.dev<__nv_bfloat16>(a + "wkT"); y.wv = vb_.dev<__nv_bfloat16>(a + "wv");
  y.qa_norm = vb_.dev<float>(a + "q_a_norm"); y.kv_norm = vb_.dev<float>(a + "kv_a_norm");
  y.kn_w = vb_.dev<float>(a + "idx_kn_w"); y.kn_b = vb_.dev<float>(a + "idx_kn_b"); y.ape = vb_.dev<float>(a + "idx_ape");
  VE_CHECK(y.x_all.n == glm::X_ALL && y.q_all.n == H_ * glm::QKD + glm::IH * glm::ID, "%s: unexpected shapes", a.c_str());
  return y;
}

Glm5::Layer Glm5::load_moe(const std::string& m, Layer y) {
  auto table = [&](const std::vector<std::string>& gu, const std::vector<std::string>& dn) {
    std::vector<Fp4Matrix> t;
    for (auto& n : gu) t.push_back(vb_.fp4(n));
    for (auto& n : dn) t.push_back(vb_.fp4(n));
    for (auto& n : gu) VE_CHECK(vb_.get(n).native, "%s: expert matrices must be in the native layout", n.c_str());
    auto* td = static_cast<Fp4Matrix*>(arena_.alloc(t.size() * sizeof(Fp4Matrix)));
    VE_CUDA(cudaMemcpy(td, t.data(), t.size() * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
    return (const Fp4Matrix*)td;
  };
  if (y.dense) {
    y.experts = table({m + "dense.gate_up"}, {m + "dense.down"});
    if (vb_.has(m + "dense_input_scale")) y.iscale = vb_.dev<float>(m + "dense_input_scale");
    return y;
  }
  if (vbx_ && vbx_->has(m + "experts.0.gate.trellis")) {   // EXL3 routed experts (kernels/exl3.cuh), shared expert dense
    std::vector<exl3::Mat> t(3 * (n_exp_ + 1));
    const char* nm[3] = {"gate", "up", "down"};
    const bool shared_x3 = vbx_->has(m + "experts." + std::to_string(n_exp_) + ".gate.trellis");   // shared expert = slot
    for (int k = 0; k < 3; k++)
      for (int e = 0; e < n_exp_ + (shared_x3 ? 1 : 0); e++) {
        const std::string p = m + "experts." + std::to_string(e) + "." + nm[k] + ".";
        const uint64_t K = k < 2 ? D : IE_, N = k < 2 ? IE_ : D, tb = vbx_->get(p + "trellis").bytes;
        const int bits = exl3::infer_bits(tb, K, N);   // 2, 25 (2.5b), 3, 35 (3.5b), 4
        VE_CHECK(exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits) &&
                 vbx_->get(p + "suh").bytes == K * 4 && vbx_->get(p + "svh").bytes == N * 4,
                 "%s: unexpected EXL3 shapes", p.c_str());
        t[k * (n_exp_ + 1) + e] = {vbx_->dev<uint32_t>(p + "trellis"), vbx_->dev<float>(p + "suh"), vbx_->dev<float>(p + "svh"), bits};
        x3_bits_[k == 2][exl3::bits_to_x2_rt(bits)]++;
        if (k == 1) VE_CHECK(bits == t[e].bits, "%s: gate and up differ in width (kernels: one width per gate/up pair)", p.c_str());
      }
    auto* td = static_cast<exl3::Mat*>(arena_.alloc(t.size() * sizeof(exl3::Mat)));
    VE_CUDA(cudaMemcpy(td, t.data(), t.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
    y.x3 = td;
    y.shared_dense = !shared_x3;
    y.router = vb_.dev<__nv_bfloat16>(m + "router");
    y.bias = vb_.dev<float>(m + "bias");
    n_exl3_++;
    if (shared_x3) return y;
    y.sh_gu = dmat(m + "shared_dense.gate_up", "shared");
    y.sh_down = dmat(m + "shared_dense.down", "shared");
    return y;
  }
  if (vb_.has(m + "experts_input_scale")) y.iscale = vb_.dev<float>(m + "experts_input_scale");
  std::vector<std::string> gu, dn;
  for (int e = 0; e < n_exp_; e++) { gu.push_back(m + "experts." + std::to_string(e) + ".gate_up"); dn.push_back(m + "experts." + std::to_string(e) + ".down"); }
  y.shared_dense = !vb_.has(m + "shared.gate_up");
  if (y.shared_dense) {
    y.sh_gu = dmat(m + "shared_dense.gate_up", "shared");
    y.sh_down = dmat(m + "shared_dense.down", "shared");
    gu.push_back(gu[0]); dn.push_back(dn[0]);   // dummy slot (weight 0)
  } else {
    gu.push_back(m + "shared.gate_up"); dn.push_back(m + "shared.down");
  }
  y.experts = table(gu, dn);
  y.router = vb_.dev<__nv_bfloat16>(m + "router");
  y.bias = vb_.dev<float>(m + "bias");
  return y;
}

Glm5::DMat Glm5::dmat(const std::string& name, const std::string& group) {
  DMat m;
  const VBin& vb_ = vbx_ && (vbx_->has(name) || vbx_->has(name + ".mx8") || vbx_->has(name + ".bf16")) ? *vbx_ : this->vb_;
  if (vb_.has(name)) { m.f4 = vb_.fp4(name); m.n = m.f4.n; m.k = m.f4.k; }
  if (vb_.has(name + ".mx8")) {
    const VTensor& t = vb_.get(name + ".mx8");
    m.m8.w = vb_.dev<uint8_t>(name + ".mx8"); m.m8.s = vb_.dev<uint8_t>(name + ".mx8s");
    m.m8.n = (int)t.shape[0]; m.m8.k = (int)t.shape[1];
    m.n = m.m8.n; m.k = m.m8.k;
  }
  if (vb_.has(name + ".bf16")) {
    const VTensor& t = vb_.get(name + ".bf16");
    m.bf = vb_.dev<__nv_bfloat16>(name + ".bf16");
    if (!m.n) { m.n = (int)t.shape[0]; m.k = (int)t.shape[1]; }
  }
  // group: preference list "a|b" (the first group named in VE_GLM_FMT wins). Default (user decision 2026-10-05, research
  // notes in bench/results): NVFP4, except the KDA output projection in MXFP8 when the weight file has it
  std::string want = (group.rfind("kda_o", 0) == 0 && m.m8.w) ? "mx8" : "fp4";
  bool found = false;
  for (size_t g0 = 0; g0 <= group.size() && !found;) {
    const size_t g1 = std::min(group.find('|', g0), group.size());
    const std::string key = group.substr(g0, g1 - g0) + "=";
    for (size_t at = 0; (at = fmt_.find(key, at)) != std::string::npos; at += key.size())
      if (at == 0 || fmt_[at - 1] == ',') { want = fmt_.substr(at + key.size(), fmt_.find(',', at) - at - key.size()); found = true; }
    g0 = g1 + 1;
  }
  m.kind = want == "mx8" ? '8' : want == "bf16" ? 'b' : '4';
  VE_CHECK((m.kind == '4' && m.f4.w) || (m.kind == '8' && m.m8.w) || (m.kind == 'b' && m.bf),
           "%s: format %s (group %s) not in the weight file", name.c_str(), want.c_str(), group.c_str());
  return m;
}

// ------------------------------------------------------------------------------------------------
template <int R>
void Glm5::set_attrs() {
  if (attrs_set_[R]) return;
  const int sm = (int)fp4_smem<R>();
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  if constexpr (R > 8)
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<R, (R > 16 ? 4 : 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)fp4_st_smem<R, (R > 16 ? 4 : 2)>()));
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_gate_up<R, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_down<R, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  attrs_set_[R] = true;
}

template <int R>
void Glm5::gemm(const Fp4Matrix& m, const __half* x, float* y) {
  // R > 8: activations staged in shared memory for 2 / 4 m-tiles per block (bit-identical rows; bench_dense: R 32
  // 102 -> 184 GB/s vs two 16-row passes, R 16 193 -> 210 GB/s)
  constexpr int MT = R > 16 ? 4 : 2;
  if constexpr (R > 8)
    launch_pdl(fp4_gemm_dense_st<R, MT>, dim3((m.n / 16 + MT - 1) / MT), dim3(128 * MT), fp4_st_smem<R, MT>(), st_, m, x, y);
  else
    launch_pdl(fp4_gemm_dense<R>, dim3(m.n / 16), dim3(FP4_THREADS), fp4_smem<R>(), st_, m, x, y);
}

// W8A8 decode GEMM over R rows in single-tile passes of <= 8 rows starting at row r0 (activations already quantized)
template <int R>
void Glm5::mm8_rows(const DMat& m, float* y, int r0) {
  constexpr int n = R < 8 ? R : 8;
  launch_pdl(fp8::gemm_dec<n>, dim3(m.n / 16), dim3(128), 0, st_, m.m8, (const uint8_t*)xq8_ + (size_t)r0 * m.k,
             (const uint8_t*)xs8_ + (size_t)r0 * m.k / 32, y + (size_t)r0 * m.n);
  if constexpr (R > 8) mm8_rows<R - 8>(m, y, r0 + 8);
}

template <int R>
void Glm5::mm(const DMat& m, const __half* x, float* y) {
  if (m.kind == '4') { gemm<R>(m.f4, x, y); return; }
  if (m.kind == '8') {
    const size_t n = (size_t)R * m.k;
    fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
    mm8_rows<R>(m, y, 0);   // single-tile passes of 8 rows (the weights are read once per pass)
    return;
  }
  if constexpr (R <= 16) ops::bf16_gemv<R><<<(m.n + 7) / 8, 256, 0, st_>>>(m.bf, x, y, m.n, m.k);
  else {   // batched steps: two passes
    ops::bf16_gemv<16><<<(m.n + 7) / 8, 256, 0, st_>>>(m.bf, x, y, m.n, m.k);
    ops::bf16_gemv<R - 16><<<(m.n + 7) / 8, 256, 0, st_>>>(m.bf, x + (size_t)16 * m.k, y + (size_t)16 * m.n, m.n, m.k);
  }
}

void Glm5::emit(const std::string& name, const float* p, size_t n) {
  if (!trace) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  const int row = std::min(trace_row, std::max(cur_R_ - 1, 0));
  trace(name, p + (size_t)row * n, n);
}

// mHC collapse of the sub-block: the mix partials of h_ are already in part_ (hc_post of the previous sub-block, or
// hc_mix_partial after the embedding)
void Glm5::hc_pre(int R, const Hc& hc, const float* norm, const std::string& tag) {
  if (pf_mode_) {   // prefill: coefficients once per row, then the collapse
    glm::hc_coef<<<(R + 7) / 8, 256, 0, st_>>>(part_, hc.base, hc.scale, R, eps_, hc_eps_, 20, coef_);
    if (pf16_)
      glm::hc_collapse<__nv_bfloat16><<<dim3(D / 256, R), 256, 0, st_>>>(coef_, h16_, norm, x16_, trace ? xdbg_ : nullptr);
    else
      glm::hc_collapse<float><<<dim3(D / 256, R), 256, 0, st_>>>(coef_, h_, norm, x16_, trace ? xdbg_ : nullptr);
  } else
    launch_pdl(glm::hc_pre<float>, dim3(D / 256, R), dim3(256), 0, st_, part_, hc.base, hc.scale, h_, norm, eps_, hc_eps_, 20,
               coef_, x16_, trace ? xdbg_ : nullptr);
  emit(tag, xdbg_, D);
}

// mHC write of the sub-block output y_ (all-reduced), fused with the next sub-block's mix partials (fn_next)
void Glm5::hc_post(int R, const std::string& tag, const __nv_bfloat16* fn_next) {
  CommFinish cf;
  static const bool fused = [] { const char* e = std::getenv("VE_PF_FUSED_AR"); return !e || std::atoi(e) != 0; }();
  if (tp_ > 1 && pf_mode_ && ar16_ && fused) {
    // prefill: post every piece first, then per piece wait for the peer's half and mix with the sum formed on the fly
    // (no separate finish pass over y; a later piece's transfer overlaps the earlier pieces' mixing)
    const int prow = (int)(pf_piece() / D);
    for (int r0 = 0; r0 < R; r0 += prow) comm_->allreduce_post_f16(y_ + (size_t)r0 * D, (size_t)std::min(prow, R - r0) * D, st_);
    const CommFinish f = comm_->finish_desc(true);
    for (int r0 = 0; r0 < R; r0 += prow) {
      const int n = std::min(prow, R - r0);
      comm_->wait_next(st_);
      if (pf16_)
        glm::hc_post_mix2<__nv_bfloat16><<<dim3(glm::HC_KS, n), 64, 0, st_>>>(h16_ + (size_t)r0 * W, coef_ + (size_t)r0 * glm::HC_CF,
            y_ + (size_t)r0 * D, trace ? ysum_ + (size_t)r0 * D : nullptr, fn_next, part_ + (size_t)r0 * glm::HC_KS * glm::HC_PART,
            glm::HC_CF, f);
      else
        glm::hc_post_mix2<float><<<dim3(glm::HC_KS, n), 64, 0, st_>>>(h_ + (size_t)r0 * W, coef_ + (size_t)r0 * glm::HC_CF,
            y_ + (size_t)r0 * D, trace ? ysum_ + (size_t)r0 * D : nullptr, fn_next, part_ + (size_t)r0 * glm::HC_KS * glm::HC_PART,
            glm::HC_CF, f);
    }
    emit(tag, ysum_, D);
    return;
  }
  if (tp_ > 1 && pf_mode_) {
    // prefill: separate finish (a bounded grid polling the peer's arrival; a fused finish over every row's blocks
    // measured 7x slower), f16 partials on the wire unless VE_AR16=0
    allreduce_pf(y_, (size_t)R * D);
  } else if (tp_ > 1) {
    comm_->allreduce_post(y_, (size_t)R * D, st_);
    cf = comm_->finish_desc();
  }
  const int cst = pf_mode_ ? glm::HC_CF : 20;
  if (pf_mode_) {   // prefill: the all-reduce already finished (allreduce_pf)
    if (pf16_)
      glm::hc_post_mix2<__nv_bfloat16><<<dim3(glm::HC_KS, R), 64, 0, st_>>>(h16_, coef_, y_, trace ? ysum_ : nullptr, fn_next,
                                                                           part_, cst);
    else
      glm::hc_post_mix2<float><<<dim3(glm::HC_KS, R), 64, 0, st_>>>(h_, coef_, y_, trace ? ysum_ : nullptr, fn_next, part_, cst);
  } else if (pf16_)
    glm::hc_post_mix<__nv_bfloat16><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h16_, coef_, y_, cf, trace ? ysum_ : nullptr, fn_next,
                                                                         part_, cst);
  else
    launch_pdl(glm::hc_post_mix<float>, dim3(glm::HC_KS, R), dim3(128), 0, st_, h_, coef_, y_, cf, trace ? ysum_ : nullptr, fn_next,
               part_, cst);
  emit(tag, ysum_, D);
}

void Glm5::steer_post(int R, int layer, int sub, const __nv_bfloat16* fn_next) {
  if (pf16_) {
    steer_.apply(h16_, R, S, layer, sub, st_, steer_row_off_);
    if (fn_next) glm::hc_mix_partial<__nv_bfloat16><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h16_, fn_next, part_);
  } else {
    steer_.apply(h_, R, S, layer, sub, st_, steer_row_off_);
    if (fn_next) launch_pdl(glm::hc_mix_partial<float>, dim3(glm::HC_KS, R), dim3(128), 0, st_, h_, fn_next, part_);
  }
}

void Glm5::clear_graphs() {
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int r = 0; r <= MAX_STEP; r++) {
    if (graph_[r]) { cudaGraphExecDestroy(graph_[r]); graph_[r] = nullptr; }
  }
}

void Glm5::set_steer(float alpha) {
  if (leader()) send_cmd(CMD_STEER, {}, 0, slot_, alpha);
  steer_.set_slot(slot_, alpha);
}

bool Glm5::load_steer(const std::string& path) {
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

void Glm5::set_hidden_capture(bool on) {
  if (leader()) send_cmd(CMD_STEER_CAP, {}, 0, on ? 1 : 0);
  steer_.enable_capture(on);
}

bool Glm5::get_hidden_last(std::vector<float>& out) {
  return steer_.read_capture(out, st_);
}

template <int R>
void Glm5::kda_block(const Layer& y) {
  const glm::KdaDims dm{H_};
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  mm<R>(y.in_all, x16_, f_a);
  launch_pdl(glm::kda_lr_in, dim3(R), dim3(256), 0, st_, f_a, dm, fa16_, ga16_);
  mm<R>(y.f_b, fa16_, f_b);
  mm<R>(y.g_b, ga16_, f_g);
  float* ring = kda_ring_ + (size_t)y.ki * glm::CONV_RING * dm.qkv();
  launch_pdl(glm::kda_prep, dim3(H_, R), dim3(128), 0, st_, dm, f_a, f_b, ring, sl_ring_, pos, y.conv, y.A_log, y.dt_bias,
                                              kda_rec_ + (size_t)y.ki * 2 * MAX_R * dm.tokf(), sl_rec_, MAX_R, ctl, pend_, ring);
  launch_pdl(kda_lazy_commit_ctl, dim3(H_, KDA_SPLIT, R), dim3(KDA_THREADS), 0, st_, kda_S_ + (size_t)y.ki * H_ * KDA_D * KDA_D, sl_S_,
                                                                      kda_tab_ + (size_t)y.ki * 2 * MAX_R, sl_tab_, MAX_R, ctl,
                                                                      H_, f_c);
  launch_pdl(glm::kda_out, dim3(H_, R), dim3(128), 0, st_, dm, f_c, f_g, y.o_norm, eps_, t16_);
  mm<R>(y.o_proj, t16_, y_);
}

template <int R>
void Glm5::mla_block(const Layer& y) {
  const int* pos = in_dev_ + MR;
  __nv_bfloat16* lat = lat_ + (size_t)y.mi * kv_pages_ * glm::KV_PG * glm::LAT;
  float* ikr = ikr_ + (size_t)y.mi * glm::IK_RING * 2 * glm::ID;
  __nv_bfloat16* kp = kpool_ + (size_t)y.mi * kv_pages_ * (glm::KV_PG / 4) * glm::ID;
  mm<R>(y.x_all, x16_, f_a);
  launch_pdl(glm::mla_prep, dim3(R), dim3(256), 0, st_, f_a, y.qa_norm, y.kv_norm, y.kn_w, y.kn_b, eps_, pos, pend_, q16_, lat, kvmap_, ikc_,
             gatec_, wgt_, nullptr);
  launch_pdl(glm::mla_pool, dim3(R), dim3(128), 0, st_, ikc_, gatec_, ikr, sl_ikr_, y.ape, pos, pend_, kp, kvmap_);
  launch_pdl(glm::mla_ring_store, dim3(R), dim3(128), 0, st_, ikc_, gatec_, ikr, sl_ikr_, pos, R, pend_);
  mm<R>(y.q_all, q16_, f_b);
  launch_pdl(glm::mla_absorb_q, dim3(H_, glm::LAT / 32), dim3(256), 0, st_, y.wkT, f_b, y.q_all.n, R, H_, qt_);
  // indexer selection for every row (rows with <= 512 complete pools get the dense list 0..pos): one fixed launch
  // shape for every position, so the step can be a CUDA graph. Token lists hold <= 4 * 512 + 3 entries.
  launch_pdl(glm::idx_scores, dim3(max_pos_ / 4 / 128, R), dim3(128), 0, st_, f_b, y.q_all.n, H_ * glm::QKD, wgt_, kp, kvmap_, pos, idx_sc_,
                                                               max_pos_ / 4);
  launch_pdl(glm::idx_select, dim3(R), dim3(glm::IDX_T), 0, st_, idx_sc_, max_pos_ / 4, pos, tok_cnt_, tok_idx_);
  const int* tc = tok_cnt_;
  const int* ti = tok_idx_;
  const int nch = nch_;
  // VE_ATT_DEC_TC=<tokens per block> (multiple of 32, default 256): tensor-core split attention (bf16 P, as prefill;
  // 4 x 8 rows 103.8 -> 92.4 ms, 1 x 8 68.7 -> 66.1 ms); 0: the fp32 kernel
  static const int dec_tc = [] { const char* e = std::getenv("VE_ATT_DEC_TC"); return e ? std::atoi(e) : 256; }();
  if (dec_tc > 0) {
    const int ns = (glm::TOK_LD + dec_tc - 1) / dec_tc;
    launch_pdl(glm::mla_attn_tc2s, dim3(R, H_ / 32, ns), dim3(256), glm::TC2_SMEM, st_, qt_, H_, lat, kvmap_, pos, tc, ti, glm::TOK_LD,
               att_, ml_, ns, dec_tc);
    launch_pdl(glm::mla_attn_combine, dim3(H_, R), dim3(128), 0, st_, att_, ml_, H_, ns, pos, tc, olat_, dec_tc);
  } else {
    launch_pdl(glm::mla_attn_part<1>, dim3(nch, R, H_ / 8), dim3(256), 0, st_, qt_, H_, lat, kvmap_, pos, tc, ti, glm::TOK_LD, att_, ml_,
               nch_, glm::ATT_CH);
    launch_pdl(glm::mla_attn_combine, dim3(H_, R), dim3(128), 0, st_, att_, ml_, H_, nch_, pos, tc, olat_, glm::ATT_CH);
  }
  launch_pdl(glm::mla_absorb_v, dim3(H_, glm::QKD / 32), dim3(256), 0, st_, y.wv, olat_, R, H_, t16_);
  mm<R>(y.mo_proj, t16_, y_);
}

template <int R>
void Glm5::mlp_block(const Layer& y) {
  if (y.dense) {
    fp4_moe_gate_up<R, true><<<dim3(2 * ID_ / 16, 1), FP4_THREADS, fp4_smem<R>(), st_>>>(y.experts, dense_e_, dense_n_, x16_,
                                                                                        moe_h_, ID_, limit_);
    fp4_moe_down<R, true><<<dim3(D / 16, 1), FP4_THREADS, fp4_smem<R>(), st_>>>(y.experts + 1, dense_e_, dense_n_, moe_h_,
                                                                               dense_w_, y_);
    return;
  }
  launch_pdl(glm::router_route<R>, dim3((n_exp_ + glm::ROUTER_EPB - 1) / glm::ROUTER_EPB, (R + glm::ROUTER_RG - 1) / glm::ROUTER_RG), dim3(256), 0, st_, y.router, x16_, f_a, y.bias, n_exp_, topk_, rscale_, n_exp_,
                                                         y.shared_dense ? 0.f : 1.f, pair_e_, pair_w_, union_cnt_, n_slots_,
                                                         slot_expert_, slot_w_, row_slot_);
  const int max_slots = R * topk_ + 1;
  if (y.x3) {   // EXL3: Had(x su) -> trellis GEMV gate / up -> Had, SwiGLU, Had(h su_d) -> GEMV down -> Had sv, weighted sum
    const exl3::Mat *G = y.x3, *U = y.x3 + n_exp_ + 1, *Dn = y.x3 + 2 * (n_exp_ + 1);
    const int sid = y.shared_dense ? n_exp_ : -1;   // shared expert: dense path, or an EXL3 slot
    float* z = static_cast<float*>(x3_z_);
    exl3::slot_rows<<<1, 256, 0, st_>>>(n_slots_, row_slot_, R, topk_ + 1, x3_cnt_, x3_rows_, x3_jpos_);   // compact rows
    exl3::had_in<R><<<dim3(max_slots, R), 256, 0, st_>>>(G, U, slot_expert_, n_slots_, sid, x16_, x3_xh_, D, x3_cnt_, x3_rows_);
    constexpr int GU_NTB = R > 8 ? 4 : 2;   // n-tiles per block (tests/bench_x3dec.cu): A fragments shared over more columns
    exl3::gemv<R, GU_NTB><<<dim3(2 * IE_ / 16 / GU_NTB, max_slots), exl3::KW * 32, 0, st_>>>(G, U, slot_expert_, n_slots_, sid,
                                                                                         x3_xh_, z, D, IE_, x3_cnt_);
    exl3::mid<R><<<dim3(max_slots, R), 32 * IE_ / 128, 0, st_>>>(G, U, Dn, slot_expert_, n_slots_, sid, z, moe_h_, IE_, limit_,
                                                                   x3_cnt_);
    exl3::gemv<R, 4><<<dim3(D / 16 / 4, max_slots), exl3::KW * 32, 0, st_>>>(Dn, nullptr, slot_expert_, n_slots_, sid, moe_h_,
                                                                              moe_part_, IE_, D, x3_cnt_);
    exl3::post<R><<<dim3(D / 1024, R), 256, 0, st_>>>(Dn, slot_expert_, sid, moe_part_, row_slot_, slot_w_, y_, D, topk_ + 1,
                                                        x3_jpos_);
    static const bool calib_y = std::getenv("VE_CALIB_Y") != nullptr;   // debug (VE_NO_GRAPHS=1): routed part only
    if (calib_y && &y >= layers_.data() && &y < layers_.data() + layers_.size()) { calib_dump((int)(&y - layers_.data()), R); return; }
  } else {
    fp4_moe_gate_up<R, true><<<dim3(2 * IE_ / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
        y.experts, slot_expert_, n_slots_, x16_, moe_h_, IE_, limit_);
    fp4_moe_down<R, true><<<dim3(D / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
        y.experts + n_exp_ + 1, slot_expert_, n_slots_, moe_h_, slot_w_, moe_part_);
    ops::reduce_row_slots<<<dim3(D / 256, R), 256, 0, st_>>>(moe_part_, row_slot_, y_, R, D, topk_ + 1);
  }
  if (y.shared_dense) {
    mm<R>(y.sh_gu, x16_, f_b);
    launch_pdl(glm::swiglu_rows, dim3((IE_ + 255) / 256, R), dim3(256), 0, st_, f_b, IE_, limit_, t16_);
    mm<R>(y.sh_down, t16_, f_c);
    launch_pdl(glm::add_rows, dim3((R * D + 255) / 256), dim3(256), 0, st_, y_, f_c, R * D);
  }
}

template <int R>
void Glm5::device_step() {
  const int* tok = in_dev_;
  ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, D, S);
  launch_pdl(glm::hc_mix_partial<float>, dim3(glm::HC_KS, R), dim3(128), 0, st_, h_, layers_[0].hc_attn.fn, part_);
  for (int i = 0; i < L_; i++) {
    const Layer& y = layers_[i];
    const std::string tag = "L" + std::to_string(i) + ".";
    hc_pre(R, y.hc_attn, y.in_norm, tag + "attn_in");
    if (y.kda) kda_block<R>(y);
    else mla_block<R>(y);
    const bool sa = steer_.active(i, 0);
    hc_post(R, tag + "attn_out", sa ? nullptr : y.hc_ffn.fn);
    if (sa) steer_post(R, i, 0, y.hc_ffn.fn);
    if (!pf16_) emit(tag + "H_attn", h_, W);
    hc_pre(R, y.hc_ffn, y.post_norm, tag + "mlp_in");
    mlp_block<R>(y);
    // VE_CALIB_DECODE=1 (with VE_CALIB_DUMP, VE_NO_GRAPHS=1): the decode path's routing too (research/17: expert shift)
    static const bool calib_dec = std::getenv("VE_CALIB_DUMP") && std::getenv("VE_CALIB_DECODE");
    if (calib_dec) calib_dump(i, R);
    if (ustat_ && !y.dense) union_acc<<<1, 1, 0, st_>>>(n_slots_, ustat_ + 2 * R);
    const __nv_bfloat16* fn_next = i + 1 < L_ ? layers_[i + 1].hc_attn.fn : nullptr;
    const bool sm = steer_.active(i, 1);
    hc_post(R, tag + "mlp_out", sm ? nullptr : fn_next);
    if (sm) steer_post(R, i, 1, fn_next);
    if (steer_.capturing()) steer_.capture(h_, S, i, st_);
    capture_taps(i, R);
    if (!pf16_) emit(tag + "H", h_, W);
  }
  launch_pdl(glm::final_norm<float>, dim3(R), dim3(256), 0, st_, h_, final_norm_, eps_, x16_, hid_, hidn_);
  emit("final_hidden", hidn_, D);
  mm<R>(lm_head_, x16_, logits_);
}

template <int R>
void Glm5::mtp_device_step() {
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  auto finish = [&](bool res) {
    CommFinish cf;
    if (tp_ > 1) { comm_->allreduce_post(y_, (size_t)R * D, st_); cf = comm_->finish_desc(); }
    launch_pdl(glm::resid_add, dim3(D / 256, R), dim3(256), 0, st_, mtp_u_, y_, cf, res);
  };
  if (tp_ > 1) {
    launch_pdl(glm::mtp_in, dim3(R), dim3(256), 0, st_, embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, rank_ * D, t16_, D);
  } else {
    launch_pdl(glm::mtp_in, dim3(R), dim3(256), 0, st_, embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, 0, t16_, 2 * D);
    launch_pdl(glm::mtp_in, dim3(R), dim3(256), 0, st_, embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, D, t16_ + D, 2 * D);
  }
  mm<R>(mtp_eh_proj_, t16_, y_);
  finish(false);
  launch_pdl(glm::rms_rows, dim3(R), dim3(256), 0, st_, mtp_u_, mtp_.in_norm, eps_, x16_, nullptr);
  mla_block<R>(mtp_);
  finish(mtp_res_);
  launch_pdl(glm::rms_rows, dim3(R), dim3(256), 0, st_, mtp_u_, mtp_.post_norm, eps_, x16_, nullptr);
  mlp_block<R>(mtp_);
  finish(mtp_res_);
  launch_pdl(glm::rms_rows, dim3(R), dim3(256), 0, st_, mtp_u_, mtp_head_norm_, eps_, x16_, xdbg_);
  launch_pdl(glm::mtp_chain_store, dim3(R), dim3(256), 0, st_, mtp_pre_ ? mtp_u_ : xdbg_, in_dev_ + IN_CTL, mtp_chain_);
  mm<R>(mtp_head_, x16_, mtp_logits_);
}

// ================================================================================================================
// prefill chunks
// f16 copy of a bf16 matrix in the f16w fragment layout, scaled by 2^e (exact unless out of f16 range); n_pad zero rows
// (amax_n: the scale comes from the max over amax_n * K values starting at w -- one scale for all heads of a layer)
__half* Glm5::pack16(const __nv_bfloat16* w, int N, int K, float& oscale, int n_pad, int amax_n, size_t off) {
  const int NP = n_pad > N ? n_pad : N;
  unsigned* mx = static_cast<unsigned*>(dalloc(arena_, 8));
  f16w::absmax<<<256, 256>>>(w, (size_t)(amax_n > 0 ? amax_n : N) * K, mx);
  w += off;   // the packed matrix starts at w + off (the scale covers [w, w + amax_n * K))
  unsigned mbits = 0;
  VE_CUDA(cudaMemcpy(&mbits, mx, 4, cudaMemcpyDeviceToHost));
  float m; std::memcpy(&m, &mbits, 4);
  const float scale = std::ldexp(1.f, (int)std::floor(std::log2(32768.f / std::max(m, 1e-30f))));
  oscale = 1.f / scale;
  const __nv_bfloat16* src = w;
  if (NP != N) {   // zero-padded staging copy
    auto* pad = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)NP * K * 2));
    VE_CUDA(cudaMemcpy(pad, w, (size_t)N * K * 2, cudaMemcpyDeviceToDevice));
    src = pad;
  }
  __half* out = static_cast<__half*>(arena_.alloc((size_t)NP * K * 2));
  const size_t threads = (size_t)NP * K / 8;
  f16w::pack<<<(unsigned)((threads + 255) / 256), 256>>>(src, NP, K, scale, out, mx + 1, 0);
  unsigned bad = 0;
  VE_CUDA(cudaMemcpy(&bad, mx + 1, 4, cudaMemcpyDeviceToHost));
  if (bad) std::fprintf(stderr, "[glm5] f16 copy: %u bf16 values not exact in f16\n", bad);
  return out;
}

void Glm5::pack_prefill_weights() {
  auto mla = [&](Layer& y) {
    for (int h = 0; h < H_; h++) {
      // every head is scaled by the layer's max (absmax over the whole tensor from its base) -> one oscale per layer
      y.wk16.push_back(pack16(y.wkT, glm::LAT, glm::QKD, y.wk16_os, 0, H_ * glm::LAT, (size_t)h * glm::LAT * glm::QKD));
      y.wv16.push_back(pack16(y.wv, glm::QKD, glm::LAT, y.wv16_os, 0, H_ * glm::QKD, (size_t)h * glm::QKD * glm::LAT));
    }
  };
  auto moe = [&](Layer& y) { if (y.router) y.router16 = pack16(y.router, n_exp_, D, y.router16_os, 320); };
  for (auto& y : layers_) { if (!y.kda) mla(y); moe(y); }
  if (has_mtp_) { mla(mtp_); moe(mtp_); }
  VE_CUDA(cudaDeviceSynchronize());
}

void Glm5::set_pf_attrs() {
  if (pf_attrs_) return;
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  VE_CUDA(cudaFuncSetAttribute(moe::grouped_gate_up_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  VE_CUDA(cudaFuncSetAttribute(moe::grouped_down_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  VE_CUDA(cudaFuncSetAttribute(a4::gate_up<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::smem<128>()));
  VE_CUDA(cudaFuncSetAttribute(glm::mla_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glm::TC_SMEM));
  VE_CUDA(cudaFuncSetAttribute(glm::mla_attn_tc2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)glm::TC2_SMEM));
  VE_CUDA(cudaFuncSetAttribute(a4::down<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::smem<128>()));
  set_attrs<1>();
  pf_attrs_ = true;
}

void Glm5::mm_pf(const DMat& m, const __half* x, float* y, int R) {
  const char kind = prefill_fp8_ && m.m8.w ? '8' : m.kind;   // prefill: checkpoint-style W8A8 on FP8 tensor cores
  if (kind == '4') {
    fp4_gemm_wide<<<dim3((R + 63) / 64, (m.n + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(m.f4, x, R, y);
  } else if (kind == '8') {
    const size_t n = (size_t)R * m.k;
    fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
    if (fp8_v2_)   // 128 x 128 tiles, one accumulator set (fast prefill)
      fp8::gemm_wide2<<<dim3((R + 127) / 128, (m.n + fp8::M2 * 16 - 1) / (fp8::M2 * 16)), 256, fp8::SMEM2, st_>>>(
          m.m8, xq8_, xs8_, R, y);
    else
      fp8::gemm_wide<<<dim3((R + 63) / 64, (m.n + fp8::MT * 16 - 1) / (fp8::MT * 16)), fp8::MT * fp8::CS * 32, fp8::SMEM, st_>>>(
          m.m8, xq8_, xs8_, R, y);
  } else {   // BF16 originals (quality evaluation): 32-row slices, then single rows
    int r0 = 0;
    for (; r0 + 32 <= R; r0 += 32)
      ops::bf16_gemv_shared<32><<<(m.n + 7) / 8, 256, 0, st_>>>(m.bf, x + (size_t)r0 * m.k, y + (size_t)r0 * m.n, m.n, m.k);
    for (; r0 < R; r0++) ops::bf16_gemv<1><<<(m.n + 7) / 8, 256, 0, st_>>>(m.bf, x + (size_t)r0 * m.k, y + (size_t)r0 * m.n, m.n, m.k);
  }
}

void Glm5::kda_block_pf(const Layer& y, int R) {
  const glm::KdaDims dm{H_};
  const int* pos = pos_dev_;
  const int* ctl = ctl_dev_;
  mm_pf(y.in_all, x16_, f_a, R);
  glm::kda_lr_in<<<R, 256, 0, st_>>>(f_a, dm, fa16_, ga16_);
  mm_pf(y.f_b, fa16_, f_b, R);
  mm_pf(y.g_b, ga16_, f_g, R);
  float* ring = kda_ring_ + (size_t)y.ki * glm::CONV_RING * dm.qkv();
  glm::kda_prep<<<dim3(H_, R), 128, 0, st_>>>(dm, f_a, f_b, ring, sl_ring_, pos, y.conv, y.A_log, y.dt_bias, rec_pf_, 0, 0,
                                              nullptr, pend_, nullptr);
  glm::kda_ring_store<<<dim3(dm.qkv() / 128, R), 128, 0, st_>>>(dm, f_a, ring, sl_ring_, pos, R, pend_);
  kda_commit_all_ctl<<<dim3(H_, KDA_SPLIT), KDA_THREADS, 0, st_>>>(kda_S_ + (size_t)y.ki * H_ * KDA_D * KDA_D, sl_S_,
                                                                   kda_tab_ + (size_t)y.ki * 2 * MAX_R, sl_tab_, MAX_R, ctl,
                                                                   tab_pf_, R, H_, f_c, pend_, pos);
  glm::kda_out<<<dim3(H_, R), 128, 0, st_>>>(dm, f_c, f_g, y.o_norm, eps_, t16_);
  mm_pf(y.o_proj, t16_, y_, R);
}

void Glm5::mla_block_pf(const Layer& y, int R) {
  const int* pos = pos_dev_;
  __nv_bfloat16* lat = lat_ + (size_t)y.mi * kv_pages_ * glm::KV_PG * glm::LAT;
  float* ikr = ikr_ + (size_t)y.mi * glm::IK_RING * 2 * glm::ID;
  __nv_bfloat16* kp = kpool_ + (size_t)y.mi * kv_pages_ * (glm::KV_PG / 4) * glm::ID;
  mm_pf(y.x_all, x16_, f_a, R);
  glm::mla_prep<<<R, 256, 0, st_>>>(f_a, y.qa_norm, y.kv_norm, y.kn_w, y.kn_b, eps_, pos, pend_, q16_, lat, kvmap_, ikc_, gatec_,
                                    wgt_, nullptr);
  glm::mla_pool<<<R, 128, 0, st_>>>(ikc_, gatec_, ikr, sl_ikr_, y.ape, pos, pend_, kp, kvmap_);
  glm::mla_ring_store<<<R, 128, 0, st_>>>(ikc_, gatec_, ikr, sl_ikr_, pos, R, pend_);
  mm_pf(y.q_all, q16_, f_b, R);
  if (tc_proj_ && !y.wk16.empty()) {   // per head on tensor cores: q_h [R][256] x WkT_h^T -> [R][512]
    __half* qh = reinterpret_cast<__half*>(att_);                 // f16 [H][R][256]
    float* tmp = att_ + (size_t)H_ * R * glm::QKD / 2;            // fp32 [H][R][512]
    glm::heads_q16<<<dim3(H_, R), 64, 0, st_>>>(f_b, y.q_all.n, R, qh);
    for (int h = 0; h < H_; h++)
      f16w::launch_tile(y.wk16[h], glm::LAT, glm::QKD, qh + (size_t)h * R * glm::QKD, R, tmp + (size_t)h * R * glm::LAT,
                        y.wk16_os, st_);
    glm::heads_qt<<<dim3(H_, R), 128, 0, st_>>>(tmp, R, H_, qt_);
  } else {
    glm::mla_absorb_q<<<dim3(H_, glm::LAT / 32), 256, 0, st_>>>(y.wkT, f_b, y.q_all.n, R, H_, qt_);
  }
  for (int r0 = 0; r0 < R; r0 += idx_rb_) {   // indexer in row blocks: scores [idx_rb_][max_pos / 4]
    const int n = std::min(idx_rb_, R - r0);
    const int nkb = std::max(1, (pf_hi_ / 4 + 127) / 128);   // pooled-key blocks the chunk's rows reach (not the window)
    if (idx_tc_ == 2) {
      glm::idx_q16<<<n, 256, 0, st_>>>(f_b + (size_t)r0 * y.q_all.n, y.q_all.n, H_ * glm::QKD, idx_q16_);
      glm::idx_scores_tc2<<<dim3(nkb, (n + 7) / 8), 256, glm::IDX_TC2_SMEM, st_>>>(idx_q16_, wgt_ + (size_t)r0 * glm::IH, kp, kvmap_,
                                                                                  pos + r0, n, idx_sc_, max_pos_ / 4);
    } else if (idx_tc_)
      glm::idx_scores_tc<<<dim3(nkb, (n + 3) / 4), 256, glm::IDX_TC_SMEM, st_>>>(f_b + (size_t)r0 * y.q_all.n, y.q_all.n,
          H_ * glm::QKD, wgt_ + (size_t)r0 * glm::IH, kp, kvmap_, pos + r0, n, idx_sc_, max_pos_ / 4);
    else
      glm::idx_scores<<<dim3(nkb, n), 128, 0, st_>>>(f_b + (size_t)r0 * y.q_all.n, y.q_all.n, H_ * glm::QKD,
                                                    wgt_ + (size_t)r0 * glm::IH, kp, kvmap_, pos + r0, idx_sc_, max_pos_ / 4);
    static const bool check = std::getenv("VE_IDX_CHECK") != nullptr;   // debug: tensor-core vs fp32 scores, stderr
    if (check && idx_tc_ && pf_hi_ / 4 > glm::IDX_TOPK) {
      const size_t ld = max_pos_ / 4, cnt = (size_t)n * ld;
      static float* ref = nullptr;
      if (!ref) VE_CUDA(cudaMalloc(&ref, (size_t)idx_rb_ * ld * 4));
      glm::idx_scores<<<dim3(nkb, n), 128, 0, st_>>>(f_b + (size_t)r0 * y.q_all.n, y.q_all.n, H_ * glm::QKD,
                                                    wgt_ + (size_t)r0 * glm::IH, kp, kvmap_, pos + r0, ref, max_pos_ / 4);
      std::vector<float> a(cnt), b2(cnt);
      std::vector<int> ph(n);
      VE_CUDA(cudaStreamSynchronize(st_));
      VE_CUDA(cudaMemcpy(a.data(), idx_sc_, cnt * 4, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(b2.data(), ref, cnt * 4, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(ph.data(), pos + r0, n * 4, cudaMemcpyDeviceToHost));
      double e2 = 0, n2 = 0, overlap = 0;
      int rows = 0;
      for (int r = 0; r < n; r += std::max(1, n / 16)) {
        const int nb = (ph[r] + 1) >> 2;
        if (nb <= glm::IDX_TOPK) continue;
        std::vector<int> ia(nb), ib(nb);
        for (int j = 0; j < nb; j++) { const double d = a[r * ld + j] - b2[r * ld + j]; e2 += d * d; n2 += (double)b2[r * ld + j] * b2[r * ld + j]; ia[j] = ib[j] = j; }
        auto top = [&](std::vector<int>& ix, const std::vector<float>& v) {
          std::nth_element(ix.begin(), ix.begin() + glm::IDX_TOPK, ix.end(), [&](int x, int z) { return v[r * ld + x] > v[r * ld + z]; });
          ix.resize(glm::IDX_TOPK); std::sort(ix.begin(), ix.end());
        };
        top(ia, a); top(ib, b2);
        std::vector<int> both;
        std::set_intersection(ia.begin(), ia.end(), ib.begin(), ib.end(), std::back_inserter(both));
        overlap += (double)both.size() / glm::IDX_TOPK;
        rows++;
      }
      if (rows) std::fprintf(stderr, "[idx_check] layer mi %d rows %d..: rel err %.2e, top-%d overlap %.4f (%d rows sampled, pos up to %d)\n",
                             y.mi, r0, std::sqrt(e2 / std::max(n2, 1e-30)), glm::IDX_TOPK, overlap / rows, rows, pf_hi_);
    }
    glm::idx_select<<<n, glm::IDX_T, 0, st_>>>(idx_sc_, max_pos_ / 4, pos + r0, tok_cnt_ + r0, tok_idx_ + (size_t)r0 * glm::TOK_LD);
  }
  // tensor cores: one CTA per (row, 32 heads) over the row's whole token list (VE_ATT_TC=0: the fp32 decode kernel)
  if (att_tc_ == 2) {
    glm::mla_attn_tc2<<<dim3(R, H_ / 32), 256, glm::TC2_SMEM, st_>>>(qt_, H_, lat, kvmap_, pos, tok_cnt_, tok_idx_, glm::TOK_LD,
                                                                    olat_);
  } else if (att_tc_) {
    glm::mla_attn_tc<<<dim3(R, H_ / 32), 128, glm::TC_SMEM, st_>>>(qt_, H_, lat, kvmap_, pos, tok_cnt_, tok_idx_, glm::TOK_LD,
                                                                  olat_);
  } else {
    glm::mla_attn_part<1><<<dim3(1, R, H_ / 8), 256, 0, st_>>>(qt_, H_, lat, kvmap_, pos, tok_cnt_, tok_idx_, glm::TOK_LD, att_,
                                                              ml_, 1, glm::TOK_LD);
    glm::mla_attn_combine<<<dim3(H_, R), 128, 0, st_>>>(att_, ml_, H_, 1, pos, tok_cnt_, olat_, glm::TOK_LD);
  }
  if (tc_proj_ && !y.wv16.empty()) {   // per head: olat_h [R][512] x Wv_h^T -> [R][256]
    __half* oh = reinterpret_cast<__half*>(att_);                 // f16 [H][R][512]
    float* tmp = att_ + (size_t)H_ * R * glm::LAT / 2;            // fp32 [H][R][256]
    glm::heads_olat16<<<dim3(H_, R), 128, 0, st_>>>(olat_, R, H_, oh);
    for (int h = 0; h < H_; h++)
      f16w::launch_tile(y.wv16[h], glm::QKD, glm::LAT, oh + (size_t)h * R * glm::LAT, R, tmp + (size_t)h * R * glm::QKD,
                        y.wv16_os, st_);
    glm::heads_out16<<<dim3(H_, R), 64, 0, st_>>>(tmp, R, H_, t16_);
  } else {
    glm::mla_absorb_v<<<dim3(H_, glm::QKD / 32), 256, 0, st_>>>(y.wv, olat_, R, H_, t16_);
  }
  mm_pf(y.mo_proj, t16_, y_, R);
}

void Glm5::router_logits(const Layer& y, int R) {
  if (tc_proj_ && y.router16) {   // tensor cores on the exact f16 copy (rows 288..319 zero), logits row stride 320
    f16w::launch_tile(y.router16, 320, D, x16_, R, f_a, y.router16_os, st_);
    return;
  }
  int r0 = 0;
  for (; r0 + 32 <= R; r0 += 32)
    ops::bf16_gemv_shared<32><<<(n_exp_ + 7) / 8, 256, 0, st_>>>(y.router, x16_ + (size_t)r0 * D, f_a + (size_t)r0 * n_exp_, n_exp_, D);
  for (; r0 < R; r0++)
    ops::bf16_gemv<1><<<(n_exp_ + 7) / 8, 256, 0, st_>>>(y.router, x16_ + (size_t)r0 * D, f_a + (size_t)r0 * n_exp_, n_exp_, D);
}

// grouped MoE over the pairs in pair_e_ / pair_w_ ([R][K1], expert table [2][n_tot]) -> y_. With input scales and
// prefill_a4_: routed experts W4A4 on the native FP4 tensor cores (pairs quantized once each), the shared expert
// (no input scale) W4A16
void Glm5::moe_grouped(const Fp4Matrix* experts, const float* iscale, int shared_id, int n_tot, int K1, int inter, int R) {
  const int np = R * K1;
  const bool a4 = prefill_a4_ && iscale;
  // W4A4: groups of up to 128 pairs per routed expert (its weights read half as often as with 64); the shared expert
  // (W4A16 kernels, <= 64 rows) keeps 64
  const bool g128 = a4 && a4_rows_ == 128;
  moe::build_groups<<<1, 1024, 0, st_>>>(pair_e_, np, n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_,
                                         g128 ? 128 : moe::MAX_ROWS, shared_id);
  const int max_groups = std::min(np, n_tot + np / moe::MAX_ROWS);
  __half* yh = reinterpret_cast<__half*>(ypair_);   // f16 pair outputs, summed in fp32 in rank order
  if (a4) {
    a4::quant_pairs<<<np, D / 16, 0, st_>>>(x16_, D, K1, pair_e_, iscale, 0, D, aq_, aqs_);
    if (g128)
      a4::gate_up<128><<<dim3(2 * inter / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::smem<128>(), st_>>>(
          experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, iscale, shared_id, hpair_, inter, limit_);
    else
      a4::gate_up<64><<<dim3(2 * inter / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, iscale, shared_id, hpair_, inter, limit_);
    if (shared_id >= 0)
      moe::grouped_gate_up_wide<true><<<dim3(2 * inter / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, x16_, D, hpair_, inter, shared_id, limit_, 0);
    a4::quant_pairs<<<np, inter / 16, 0, st_>>>(hpair_, inter, 1, pair_e_, iscale, 1, inter, aq_, aqs_);
    if (g128)
      a4::down<128><<<dim3(D / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::smem<128>(), st_>>>(
          experts + n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, iscale, shared_id, pair_w_,
          ypair_, yh);
    else
      a4::down<64><<<dim3(D / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          experts + n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, iscale, shared_id, pair_w_,
          ypair_, yh);
    if (shared_id >= 0)
      moe::grouped_down_wide<true><<<dim3(D / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          experts + n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, hpair_, inter, pair_w_, ypair_, shared_id,
          yh, 0);
  } else {
    moe::grouped_gate_up_wide<true><<<dim3(2 * inter / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, x16_, D, hpair_, inter, -1, limit_, 0);
    moe::grouped_down_wide<true><<<dim3(D / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        experts + n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, hpair_, inter, pair_w_, ypair_, -1, yh, 0);
  }
  moe::reduce_pairs_h<<<dim3(D / 256, R), 256, 0, st_>>>(yh, K1, D, y_);
}

// EXL3 routed experts over the pairs in pair_e_ / pair_w_ ([R][K1]; the shared expert's pairs are skipped: dense path),
// grouped per expert -> y_
void Glm5::moe_exl3_pf(const Layer& y, int R) {
  const int K1 = topk_ + 1, np = R * K1, n_tot = n_exp_ + 1, sid = y.shared_dense ? n_exp_ : -1;
  const exl3::Mat *G = y.x3, *U = y.x3 + n_tot, *Dn = y.x3 + 2 * n_tot;
  // groups of <= 64 pairs (VE_X3_ROWS=128: 128): each group streams its expert's weights once
  static const int rows = [] { const char* e = std::getenv("VE_X3_ROWS"); return e && std::atoi(e) == 128 ? 128 : 64; }();
  moe::build_groups<<<1, 1024, 0, st_>>>(pair_e_, np, n_tot, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_,
                                         rows, -1);
  const int max_groups = std::min(np, n_tot + np / rows);
  __half* z = static_cast<__half*>(x3_z_);
  __half* zd = reinterpret_cast<__half*>(ypair_);
  // tuning; K2 / K3 matrices only in the default (gemm_groups4) and the FP8 kernels
  static const int cfg = [&] { const char* e = std::getenv("VE_X3_PF"); return e && !x3_mixed() ? std::atoi(e) : 2; }();
  auto gemm = [&](const exl3::Mat* m0, const exl3::Mat* m1, const __half* xin, __half* out, int K, int N) {
    const int M = m1 ? 2 : 1;
#define VE_X3_G2(RW, NW, NPW)                                                                                          \
  exl3::gemm_groups2<RW, NW, NPW><<<dim3(M * N / 16 / (NW * NPW), max_groups), NW * 32, exl3::g2_smem<RW>(), st_>>>( \
      m0, m1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sid, xin, out, K, N)
    if (rows == 128) VE_X3_G2(128, 8, 1);
    else if (cfg == 0) VE_X3_G2(64, 4, 1);
    else if (cfg == 1) VE_X3_G2(64, 8, 1);
    else if (cfg == 3) VE_X3_G2(64, 4, 4);
    else if (cfg == 2) {   // default: weights and A rows in a 4-stage cp.async pipeline (tests/bench_x3pf.cu)
      constexpr int sm = exl3::g4_smem<64, 16, 64, 4>();
      static const bool attr = [] {
        VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<64, 8, 2, 64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        return true;
      }();
      (void)attr;
      exl3::gemm_groups4<64, 8, 2, 64, 4><<<dim3(M * N / 16 / 16, max_groups), 256, sm, st_>>>(
          m0, m1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sid, xin, out, K, N);
    } else VE_X3_G2(64, 8, 2);
#undef VE_X3_G2
  };
  static const bool xin = [&] { const char* e = std::getenv("VE_X3_XIN"); return e && std::atoi(e) != 0 && !x3_mixed(); }();   // slower than
  // had_in_pairs + the pipelined GEMM
  // FP8 (VE_X3_FP8=1 / VE_X3_FP8_MIN, opt-in): the transformed inputs in e4m3 with a scale per row, the trellis
  // weights rounded to e4m3, FP8 MMAs (buffers: gate / up input in ypair_, free until the down GEMM; down input in aq_).
  // Measured 2026-10-10: 16k prefill 1771 -> 1975 tok/s; KL vs BF16 over 1023 later positions 0.0696 (f16: 0.0725)
  const bool f8 = x3_fp8_min_ > 0 && R >= x3_fp8_min_;
  if (f8 && rows == 64) {
    constexpr int sm = exl3::g4f8_smem<64, 16, 64, 3>();
    static const bool attr = [] {
      VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4_f8<64, 8, 2, 64, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
      return true;
    }();
    (void)attr;
    uint8_t* qgu = reinterpret_cast<uint8_t*>(ypair_);
    float* sdn = x3_s_ + (size_t)np * 2;
    static const bool unfused = std::getenv("VE_X3_FP8_UNFUSED") != nullptr;   // separate quantization passes (tests)
    if (unfused) {
      exl3::had_in_pairs<<<np, 256, 0, st_>>>(G, U, pair_e_, K1, sid, x16_, x3_xh_, D);
      exl3::quant_rows_f8<<<np * 2, 256, 0, st_>>>(x3_xh_, D, qgu, x3_s_);
    } else exl3::had_in_pairs_f8<<<np, 256, 0, st_>>>(G, U, pair_e_, K1, sid, x16_, qgu, x3_s_, D);
    exl3::gemm_groups4_f8<64, 8, 2, 64, 3><<<dim3(2 * IE_ / 16 / 16, max_groups), 256, sm, st_>>>(
        G, U, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sid, qgu, x3_s_, z, D, IE_);
    if (unfused) {
      exl3::mid_pairs<<<np, 32 * IE_ / 128, 0, st_>>>(G, U, Dn, pair_e_, sid, z, hpair_, IE_, limit_);
      exl3::quant_rows_f8<<<np, 256, 0, st_>>>(hpair_, IE_, aq_, sdn);
    } else exl3::mid_pairs_f8<<<np, 32 * IE_ / 128, 0, st_>>>(G, U, Dn, pair_e_, sid, z, aq_, sdn, IE_, limit_);
    exl3::gemm_groups4_f8<64, 8, 2, 64, 3><<<dim3(D / 16 / 16, max_groups), 256, sm, st_>>>(
        Dn, nullptr, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sid, aq_, sdn, zd, IE_, D);
    exl3::post_pairs<<<dim3(D / 1024, R), 256, 0, st_>>>(Dn, pair_e_, pair_w_, sid, zd, y_, D, K1);
    return;
  }
  if (xin && rows == 64) {   // input transform fused into the gate / up GEMM's A staging
    exl3::gemm_groups_xin<64, 8, 2><<<dim3(2 * IE_ / 16 / 16, max_groups), 256, exl3::g3_smem<64>(), st_>>>(
        G, U, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, sid, x16_, z, D, IE_);
  } else if (xin) {
    static const bool attr = [] {   // 68 KB staging
      VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups_xin<128, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, exl3::g3_smem<128>()));
      return true;
    }();
    (void)attr;
    exl3::gemm_groups_xin<128, 8, 1><<<dim3(2 * IE_ / 16 / 8, max_groups), 256, exl3::g3_smem<128>(), st_>>>(
        G, U, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, sid, x16_, z, D, IE_);
  } else {
    exl3::had_in_pairs<<<np, 256, 0, st_>>>(G, U, pair_e_, K1, sid, x16_, x3_xh_, D);
    gemm(G, U, x3_xh_, z, D, IE_);
  }
  exl3::mid_pairs<<<np, 32 * IE_ / 128, 0, st_>>>(G, U, Dn, pair_e_, sid, z, hpair_, IE_, limit_);
  gemm(Dn, nullptr, hpair_, zd, IE_, D);
  exl3::post_pairs<<<dim3(D / 1024, R), 256, 0, st_>>>(Dn, pair_e_, pair_w_, sid, zd, y_, D, K1);
}

void Glm5::mlp_block_pf(const Layer& y, int R) {
  if (y.dense) {
    glm::dense_pairs<<<(R + 255) / 256, 256, 0, st_>>>(R, pair_e_, pair_w_);
    moe_grouped(y.experts, y.iscale, -1, 1, 1, ID_, R);
    return;
  }
  router_logits(y, R);
  const int lld = tc_proj_ && y.router16 ? 320 : n_exp_;
  glm::route_sigmoid<<<R, 32, 0, st_>>>(f_a, y.bias, n_exp_, topk_, rscale_, n_exp_, y.shared_dense ? 0.f : 1.f, pair_e_,
                                         pair_w_, lld);
  if (y.x3) moe_exl3_pf(y, R);
  else moe_grouped(y.experts, y.iscale, n_exp_, n_exp_ + 1, topk_ + 1, IE_, R);
  static const bool calib_y = std::getenv("VE_CALIB_Y") != nullptr;   // debug dump of the routed part (calib_dump)
  if (y.shared_dense && !calib_y) {
    mm_pf(y.sh_gu, x16_, f_b, R);
    glm::swiglu_rows<<<dim3((IE_ + 255) / 256, R), 256, 0, st_>>>(f_b, IE_, limit_, t16_);
    mm_pf(y.sh_down, t16_, f_c, R);
    glm::add_rows<<<(R * D + 255) / 256, 256, 0, st_>>>(y_, f_c, R * D);
  }
}

void Glm5::device_step_pf(int R) {
  const PfMode pfm(pf_mode_);
  set_pf_attrs();
  const int* tok = tok_dev_;
  pf16_ = pf_bf16_;
  if (pf16_) {
    glm::embed_streams16<<<R, 256, 0, st_>>>(embed_, tok, h16_);
    if (n_img_) glm::inject_rows<__nv_bfloat16><<<n_img_, 256, 0, st_>>>(img_stage_, img_rows_, h16_);
    glm::hc_mix_partial<__nv_bfloat16><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h16_, layers_[0].hc_attn.fn, part_);
  } else {
    ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, D, S);
    if (n_img_) glm::inject_rows<float><<<n_img_, 256, 0, st_>>>(img_stage_, img_rows_, h_);
    glm::hc_mix_partial<float><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h_, layers_[0].hc_attn.fn, part_);
  }
  n_img_ = 0;
  for (int i = 0; i < L_; i++) {
    const Layer& y = layers_[i];
    const std::string tag = "L" + std::to_string(i) + ".";
    hc_pre(R, y.hc_attn, y.in_norm, tag + "attn_in");
    if (y.kda) kda_block_pf(y, R);
    else mla_block_pf(y, R);
    const bool sa = steer_.active(i, 0);
    hc_post(R, tag + "attn_out", sa ? nullptr : y.hc_ffn.fn);
    if (sa) steer_post(R, i, 0, y.hc_ffn.fn);
    if (!pf16_) emit(tag + "H_attn", h_, W);
    hc_pre(R, y.hc_ffn, y.post_norm, tag + "mlp_in");
    mlp_block_pf(y, R);
    calib_dump(i, R);
    const __nv_bfloat16* fn_next = i + 1 < L_ ? layers_[i + 1].hc_attn.fn : nullptr;
    const bool sm = steer_.active(i, 1);
    hc_post(R, tag + "mlp_out", sm ? nullptr : fn_next);
    if (sm) steer_post(R, i, 1, fn_next);
    if (steer_.capturing()) {
      if (pf16_) steer_.capture(h16_, S, i, st_);
      else steer_.capture(h_, S, i, st_);
    }
    capture_taps(i, R);
    if (!pf16_) emit(tag + "H", h_, W);
  }
  if (pf16_) glm::final_norm<__nv_bfloat16><<<R, 256, 0, st_>>>(h16_, final_norm_, eps_, x16_, hid_, hidn_);
  else glm::final_norm<float><<<R, 256, 0, st_>>>(h_, final_norm_, eps_, x16_, hid_, hidn_);
  pf16_ = false;
  emit("final_hidden", hidn_, D);
  mm<1>(lm_head_, x16_ + (size_t)(R - 1) * D, logits_);   // last row only
}

Glm5::PfView Glm5::view_save() const {
  return {h_, part_, coef_, y_, rec_pf_, idx_sc_, olat_, wgt_, tab_pf_, tok_dev_, pos_dev_, ctl_dev_, tok_cnt_, tok_idx_, qt_, h16_};
}
void Glm5::view_set(const PfView& v) {
  h_ = v.h; part_ = v.part; coef_ = v.coef; y_ = v.y; rec_pf_ = v.rec; idx_sc_ = v.idx_sc; olat_ = v.olat; wgt_ = v.wgt;
  tab_pf_ = v.tab; tok_dev_ = v.tok; pos_dev_ = v.pos; ctl_dev_ = v.ctl; tok_cnt_ = v.tok_cnt; tok_idx_ = v.tok_idx; qt_ = v.qt;
  h16_ = v.h16;
}
void Glm5::view_rows(int r0, bool ctl_b) {
  const glm::KdaDims dm{H_};
  h_ += (size_t)r0 * W; h16_ += (size_t)r0 * W; part_ += (size_t)r0 * glm::HC_KS * glm::HC_PART; coef_ += (size_t)r0 * glm::HC_CF;
  y_ += (size_t)r0 * D;
  rec_pf_ += (size_t)r0 * dm.tokf(); tab_pf_ += r0; idx_sc_ += r0 ? (size_t)idx_rb_ * (max_pos_ / 4) : 0;
  olat_ += (size_t)r0 * H_ * glm::LAT; wgt_ += (size_t)r0 * glm::IH; tok_dev_ += r0; pos_dev_ += r0;
  tok_cnt_ += r0; tok_idx_ += (size_t)r0 * glm::TOK_LD; qt_ += (size_t)r0 * H_ * glm::LAT;
  if (ctl_b) ctl_dev_ = in_dev_ + IN_CTL + CTL_INTS;
}

void Glm5::pf_attn(const Layer& y, int R, const std::string& tag) {
  hc_pre(R, y.hc_attn, y.in_norm, tag + "attn_in");
  if (y.kda) kda_block_pf(y, R);
  else mla_block_pf(y, R);
}

void Glm5::pf_mlp(const Layer& y, int R, const std::string& tag) {
  hc_pre(R, y.hc_ffn, y.post_norm, tag + "mlp_in");
  mlp_block_pf(y, R);
}

// all-reduce of y_ (posted earlier when finish) + mHC write fused with the next mix partials
void Glm5::pf_write(int R, const std::string& tag, const __nv_bfloat16* fn_next, bool finish) {
  if (tp_ > 1 && finish) {
    if (ar16_) comm_->allreduce_finish_f16(y_, (size_t)R * D, st_);
    else comm_->allreduce_finish(y_, (size_t)R * D, st_);
  }
  if (pf16_)
    glm::hc_post_mix2<__nv_bfloat16><<<dim3(glm::HC_KS, R), 64, 0, st_>>>(h16_, coef_, y_, trace ? ysum_ : nullptr, fn_next, part_,
                                                                         glm::HC_CF);
  else
    glm::hc_post_mix2<float><<<dim3(glm::HC_KS, R), 64, 0, st_>>>(h_, coef_, y_, trace ? ysum_ : nullptr, fn_next, part_,
                                                                 glm::HC_CF);
  emit(tag, ysum_, D);
}

// halves A = rows [0, RA), B = [RA, R): per sub-block A computes and posts its partial, B computes and posts, then A
// finishes + writes, ... -> the network time of each half's all-reduce runs under the other half's compute. B's KDA
// rows commit after A's (ctl B: nothing pending), B's conv taps of A's rows come from the ring (A stored its tail).
void Glm5::device_step_pf_pipe(int R) {
  VE_CHECK(n_img_ == 0, "image rows need the unpipelined prefill (VE_PIPE_MIN=0)");
  const PfMode pfm(pf_mode_);
  set_pf_attrs();
  const int RA = (R / 2 + 63) / 64 * 64, RB2 = R - RA;
  const PfView base = view_save();
  PfView va = base, vb = base;
  view_rows(RB2 > 0 ? RA : 0, true); vb = view_save(); view_set(base);
  auto post = [&](int n) {
    if (ar16_) comm_->allreduce_post_f16(y_, (size_t)n * D, st_);
    else comm_->allreduce_post(y_, (size_t)n * D, st_);
  };
  // embedding + first mix partials of both halves
  pf16_ = pf_bf16_;
  if (pf16_) {
    glm::embed_streams16<<<R, 256, 0, st_>>>(embed_, tok_dev_, h16_);
    glm::hc_mix_partial<__nv_bfloat16><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h16_, layers_[0].hc_attn.fn, part_);
  } else {
    ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok_dev_, h_, D, S);
    glm::hc_mix_partial<float><<<dim3(glm::HC_KS, R), 128, 0, st_>>>(h_, layers_[0].hc_attn.fn, part_);
  }
  for (int i = 0; i < L_; i++) {
    const Layer& y = layers_[i];
    const std::string tag = "L" + std::to_string(i) + ".";
    const __nv_bfloat16* fn_next = i + 1 < L_ ? layers_[i + 1].hc_attn.fn : nullptr;
    const bool sa = steer_.active(i, 0), sm = steer_.active(i, 1);
    view_set(va); pf_attn(y, RA, tag); post(RA);
    view_set(vb); pf_attn(y, RB2, tag); post(RB2);
    view_set(va); steer_row_off_ = 0; pf_write(RA, tag + "attn_out", sa ? nullptr : y.hc_ffn.fn, true); if (sa) steer_post(RA, i, 0, y.hc_ffn.fn); pf_mlp(y, RA, tag); post(RA);
    view_set(vb); steer_row_off_ = RA; pf_write(RB2, tag + "attn_out", sa ? nullptr : y.hc_ffn.fn, true); if (sa) steer_post(RB2, i, 0, y.hc_ffn.fn); pf_mlp(y, RB2, tag); post(RB2);
    view_set(va); steer_row_off_ = 0; pf_write(RA, tag + "mlp_out", sm ? nullptr : fn_next, true); if (sm) steer_post(RA, i, 1, fn_next);
    view_set(vb); steer_row_off_ = RA; pf_write(RB2, tag + "mlp_out", sm ? nullptr : fn_next, true); if (sm) steer_post(RB2, i, 1, fn_next);
    steer_row_off_ = 0;
    if (df_) { view_set(base); capture_taps(i, R); }
  }
  view_set(base);
  if (pf16_) glm::final_norm<__nv_bfloat16><<<R, 256, 0, st_>>>(h16_, final_norm_, eps_, x16_, hid_, hidn_);
  else glm::final_norm<float><<<R, 256, 0, st_>>>(h_, final_norm_, eps_, x16_, hid_, hidn_);
  pf16_ = false;
  emit("final_hidden", hidn_, D);
  mm<1>(lm_head_, x16_ + (size_t)(R - 1) * D, logits_);
}

// in-place all-reduce of a prefill-sized buffer: f16 partials unless VE_AR16=0, in pieces of at most one comm slot
size_t Glm5::pf_piece() const { return (size_t)Model::MAX_ROWS / 2 * 2560 / (ar16_ ? 1 : 2); }   // values per message (84 MB slots)

void Glm5::allreduce_pf(float* y, size_t n) {
  if (tp_ == 1) return;
  const size_t piece = pf_piece();
  for (size_t o = 0; o < n; o += piece) {
    const size_t m = std::min(piece, n - o);
    if (ar16_) comm_->allreduce_f16(y + o, m, st_);
    else comm_->allreduce(y + o, m, st_);
  }
}

void Glm5::mtp_step_pf(int R) {
  const PfMode pfm(pf_mode_);
  set_pf_attrs();
  const int* tok = tok_dev_;
  auto finish = [&](bool res) {
    allreduce_pf(y_, (size_t)R * D);
    glm::resid_add<<<dim3(D / 256, R), 256, 0, st_>>>(mtp_u_, y_, CommFinish{}, res);
  };
  if (tp_ > 1) {
    glm::mtp_in<<<R, 256, 0, st_>>>(embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, rank_ * D, t16_, D);
  } else {
    glm::mtp_in<<<R, 256, 0, st_>>>(embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, 0, t16_, 2 * D);
    glm::mtp_in<<<R, 256, 0, st_>>>(embed_, tok, mtp_hsrc_, mtp_enorm_, mtp_hnorm_, eps_, mtp_eh_, D, t16_ + D, 2 * D);
  }
  mm_pf(mtp_eh_proj_, t16_, y_, R);
  finish(false);
  glm::rms_rows<<<R, 256, 0, st_>>>(mtp_u_, mtp_.in_norm, eps_, x16_, nullptr);
  mla_block_pf(mtp_, R);
  finish(mtp_res_);
  glm::rms_rows<<<R, 256, 0, st_>>>(mtp_u_, mtp_.post_norm, eps_, x16_, nullptr);
  mlp_block_pf(mtp_, R);
  finish(mtp_res_);
  glm::rms_rows<<<R, 256, 0, st_>>>(mtp_u_, mtp_head_norm_, eps_, x16_, xdbg_);
  glm::mtp_chain_store<<<1, 256, 0, st_>>>(mtp_pre_ ? mtp_u_ : xdbg_, ctl_dev_, mtp_chain_);
  mm<1>(mtp_head_, x16_ + (size_t)(R - 1) * D, mtp_logits_);
}

// ---- KV pool (glm::KvMap) ----
void Glm5::kv_alloc_pool() {
  const size_t nal = nslots_ + 1, PG = glm::KV_PG;
  kv_maxpg_ = (int)((max_pos_ + PG - 1) / PG);
  // layer-major: [layer][page][KV_PG][LAT] (a layer's pages contiguous: fewer TLB misses in the token gathers)
  const size_t lat_ps = PG * glm::LAT, kp_ps = (PG / 4) * glm::ID, page = (size_t)nm_ * (lat_ps * 2 + kp_ps * 2);
  // the small parts first: the pools take the rest of the arena
  kv_pt_dev_ = static_cast<int*>(dalloc(arena_, nal * kv_maxpg_ * 4));   // 0: unmapped entries still name a valid page
  VE_CUDA(cudaMallocHost(&kv_pt_host_, nal * kv_maxpg_ * 4));
  std::memset(kv_pt_host_, 0, nal * kv_maxpg_ * 4);
  kvmap_ = static_cast<glm::KvMap*>(arena_.alloc(sizeof(glm::KvMap)));
  long long pages;
  if (const char* e = std::getenv("VE_KV_TOKENS")) {
    pages = (std::atoll(e) + (long long)PG - 1) / (long long)PG;
  } else {   // the arena's remaining capacity less a reserve (VE_KV_RESERVE_GB, default 1)
    const char* r = std::getenv("VE_KV_RESERVE_GB");
    const double res = r ? std::atof(r) : 1.0;
    pages = ((long long)arena_.cap() - (long long)arena_.reserved() - (long long)(res * 1e9)) / (long long)page;
  }
  if (tp_ > 1) {   // the smaller pool of the two ranks (the leader also holds the block drafter)
    long long peer = 0;
    if (rank_ == 0) { comm_->send_host(&pages, sizeof pages); comm_->recv_host(&peer, sizeof peer); }
    else { comm_->recv_host(&peer, sizeof peer); comm_->send_host(&pages, sizeof pages); }
    pages = std::min(pages, peer);
  }
  VE_CHECK(pages >= kv_maxpg_, "KV pool of %lld pages (%lld tokens) is smaller than one %d-position window: lower VE_MAX_POS, "
           "VE_SLOTS or VE_PF_ROWS, or raise VE_ARENA_GB", pages, pages * (long long)PG, max_pos_);
  kv_pages_ = (int)pages;
  lat_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)nm_ * pages * lat_ps * 2));
  kpool_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)nm_ * pages * kp_ps * 2));
  const glm::KvMap m{kv_pt_dev_, kv_maxpg_, lat_ps, kp_ps};
  VE_CUDA(cudaMemcpy(kvmap_, &m, sizeof m, cudaMemcpyHostToDevice));
  kv_.init(kv_pages_, (int)nal, (int)PG);
  std::fprintf(stderr, "[glm5] KV pool %d pages = %lld tokens (%.2f GB), window %d positions\n", kv_pages_,
               (long long)kv_pages_ * (long long)PG, (double)pages * page / 1e9, max_pos_);
}

// pages for every segment's positions [0, pos0 + rows) (core/kv_pages.h: a dry pool first gives back surplus pages past
// the slots' extents, then the least recently used slot outside this step, or in pool mode the eviction order's steps)
void Glm5::kv_reserve(const std::vector<SeqRows>& segs) {
  std::vector<KvPages::Need> need;
  for (const auto& g : segs) need.push_back({g.slot, g.pos0, g.pos0 + (int)g.tokens.size()});
  std::vector<char> dirty;
  try {
    kv_.reserve(need, dirty);
  } catch (const std::exception& e) {   // both ranks fail alike (same tables)
    VE_CHECK(false, "%s", e.what());
  }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_upload(dirty);
}

void Glm5::kv_upload(const std::vector<char>& dirty) {
  for (int s = 0; s < (int)dirty.size(); s++) {
    if (!dirty[s]) continue;
    int* row = kv_pt_host_ + (size_t)s * kv_maxpg_;
    const auto& v = kv_.table(s);
    for (int i = 0; i < kv_maxpg_; i++) row[i] = i < (int)v.size() ? v[i] : 0;
    VE_CUDA(cudaMemcpyAsync(kv_pt_dev_ + (size_t)s * kv_maxpg_, row, (size_t)kv_maxpg_ * 4, cudaMemcpyHostToDevice, st_));
  }
}

void Glm5::kv_copy(const std::vector<KvPages::Copy>& cp) {
  const size_t PG = glm::KV_PG, lat_ps = PG * glm::LAT, kp_ps = (PG / 4) * glm::ID;
  for (const auto& c : cp)
    for (int l = 0; l < nm_; l++) {
      __nv_bfloat16* lat = lat_ + (size_t)l * kv_pages_ * lat_ps;
      __nv_bfloat16* kp = kpool_ + (size_t)l * kv_pages_ * kp_ps;
      VE_CUDA(cudaMemcpyAsync(lat + c.dst * lat_ps, lat + c.src * lat_ps, lat_ps * 2, cudaMemcpyDeviceToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(kp + c.dst * kp_ps, kp + c.src * kp_ps, kp_ps * 2, cudaMemcpyDeviceToDevice, st_));
    }
}

// ---- pool-owned prefix cache: every rank runs the same calls on the same tables
void Glm5::seq_park(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_PARK, {}, n, seq);
  std::vector<char> dirty;
  kv_.park(slot_, seq, n, dirty);
  kv_upload(dirty);
}

void Glm5::seq_map(int seq, int n, bool move, int src_slot) {
  if (leader()) send_cmd(CMD_SEQ_MAP, {move ? 1 : 0, src_slot}, n, seq);
  std::vector<char> dirty;
  std::vector<KvPages::Copy> cp;
  try {
    cp = kv_.map(slot_, seq, n, move, dirty, src_slot);
  } catch (const std::exception& e) {
    VE_CHECK(false, "%s", e.what());
  }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_copy(cp);
  kv_upload(dirty);
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Glm5::seq_cut(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_CUT, {}, n, seq);
  kv_.cut(seq, n);
}

void Glm5::seq_order(const std::vector<std::pair<int, int>>& steps) {
  std::vector<int> flat;
  for (const auto& st : steps) { flat.push_back(st.first); flat.push_back(st.second); }
  if (leader()) send_cmd(CMD_SEQ_ORDER, flat, 0);
  kv_.set_order(steps);
}

std::vector<std::pair<int, int>> Glm5::seq_evicted() {
  std::vector<std::pair<int, int>> r;
  r.swap(kv_evicted_);
  return r;
}

void Glm5::seq_clear() {
  if (leader()) send_cmd(CMD_SEQ_CLEAR, {}, 0);
  std::vector<char> dirty;
  kv_.clear(dirty);
  kv_evicted_.clear();
  kv_upload(dirty);
}

int Glm5::kv_resident(int slot) const {
  return slot >= 0 && slot <= nslots_ ? kv_.ext(slot) : 0;
}

// stages the rows of a step: per segment its slot, positions pos0.., tokens; ctl with the slots' lazy-commit state
void Glm5::stage(const std::vector<SeqRows>& segs, int max_rows) {
  VE_CUDA(cudaStreamSynchronize(st_));   // the previous step may still read the pinned staging buffers
  kv_reserve(segs);
  int* c = in_host_ + IN_CTL;
  std::fill(c, c + CTL_INTS, 0);
  const int nseg = (int)segs.size();
  VE_CHECK(nseg >= 1 && nseg <= MAX_SEG, "%d segments", nseg);
  int R = 0;
  for (int g = 0; g < nseg; g++) {
    const SeqRows& sg = segs[g];
    const SlotHost& x = sh_[sg.slot];
    const int n = (int)sg.tokens.size();
    VE_CHECK(n >= 1 && R + n <= max_rows && sg.pos0 + n <= max_pos_, "segment %d: %d rows at %d (step rows <= %d, max_pos %d)",
             g, n, sg.pos0, max_rows, max_pos_);
    for (int i = 0; i < n; i++) {
      in_host_[R + i] = sg.tokens[i];
      in_host_[MR + R + i] = sg.pos0 + i;
      in_host_[2 * MR + R + i] = sg.slot;
      in_host_[3 * MR + R + i] = sg.pos0;
    }
    c[CTL_SFIRST + g] = R; c[CTL_SLEN + g] = n; c[CTL_SSLOT + g] = sg.slot;
    c[CTL_SP + g] = x.pending; c[CTL_SBUF + g] = x.buf;
    c[CTL_SLOTBUF + sg.slot] = x.buf;
    R += n;
  }
  c[CTL_P] = c[CTL_SP]; c[CTL_BUF] = c[CTL_SBUF]; c[CTL_NSEG] = nseg;
  c[CTL_PEND] = 1 << 30;   // no padding rows (prefill chunks are not padded either)
  int* cb = c + CTL_INTS;   // ctl B: the same with nothing pending (the first half already committed it)
  std::memcpy(cb, c, CTL_INTS * 4);
  cb[CTL_P] = 0;
  for (int g = 0; g < nseg; g++) cb[CTL_SP + g] = 0;
  for (int a = 0; a < 4; a++)
    VE_CUDA(cudaMemcpyAsync(in_dev_ + (size_t)a * MR, in_host_ + (size_t)a * MR, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(in_dev_ + IN_CTL, in_host_ + IN_CTL, 2 * CTL_INTS * 4, cudaMemcpyHostToDevice, st_));
  cur_R_ = R;
}

// the step graph of R staged rows (main model or MTP layer); captured on first use
// ================================================================================================================
// decode megakernel (research/12-glm-megakernel.md): the op list of device_step<1>, same bodies and arguments
namespace {
template <typename T>
void set_word(mega::Op& op, int i, T v) {
  static_assert(sizeof(T) <= 8, "64-bit words");
  op.a[i] = 0;
  std::memcpy(&op.a[i], &v, sizeof(T));
}
}  // namespace

bool Glm5::build_mega() {
  if (n_exl3_) return false;   // EXL3 experts: kernel path only
  constexpr int R = 1;
  using namespace glm_mega;
  std::vector<mega::Op> ops;
  auto add = [&](int kind, int gx, int gy, int gz, bool barrier) -> mega::Op& {
    mega::Op op;
    std::memset(&op, 0, sizeof op);
    op.kind = kind; op.gx = gx; op.gy = gy; op.gz = gz; op.barrier_after = barrier ? 1 : 0;
    ops.push_back(op);
    return ops.back();
  };
  bool ok = true;
  auto fp4 = [&](const DMat& m, const __half* x, float* y) {
    if (m.kind != '4') { ok = false; return; }
    mega::Op& op = add(FP4, m.f4.n / 16, 1, 1, true);
    set_word(op, 0, m.f4.w); set_word(op, 1, m.f4.s);
    unsigned sc; std::memcpy(&sc, &m.f4.scale2, 4);
    op.a[2] = (unsigned long long)sc | ((unsigned long long)(m.f4.n / 16) << 32) | ((unsigned long long)(m.f4.k / 64) << 48);
    set_word(op, 3, x); set_word(op, 4, y);
  };
  CommPost cp;
  CommFinish cf;
  if (tp_ > 1) { cp = comm_->post_desc((size_t)R * D * 4); cf = comm_->finish_desc(); }
  auto hc_pre_op = [&](const Hc& hc, const float* norm) {
    mega::Op& op = add(HC_PRE, D / 256, R, 1, true);
    set_word(op, 0, (const float*)part_); set_word(op, 1, hc.base); set_word(op, 2, hc.scale); set_word(op, 3, (const float*)h_);
    set_word(op, 4, norm); set_word(op, 5, eps_); set_word(op, 6, hc_eps_); set_word(op, 7, 20); set_word(op, 8, coef_);
    set_word(op, 9, x16_);
  };
  auto hc_post_op = [&](const __nv_bfloat16* fn_next) {
    if (tp_ > 1) {
      const size_t n4 = (size_t)R * D / 4;
      mega::Op& c = add(POST_COPY, (int)((n4 + BLOCK - 1) / BLOCK), 1, 1, true);
      set_word(c, 0, cp.ctrl); set_word(c, 1, cp.send); set_word(c, 2, cp.slot_bytes); set_word(c, 3, (const float*)y_);
      set_word(c, 4, n4);
      mega::Op& pb = add(POST_PUBLISH, 1, 1, 1, false);   // no barrier: HC_POST's halves wait for the peer themselves
      set_word(pb, 0, cp.ctrl); set_word(pb, 1, (size_t)R * D * 4);
    }
    mega::Op& op = add(HC_POST, glm::HC_KS, R, 1, true);
    set_word(op, 0, h_); set_word(op, 1, (const float*)coef_); set_word(op, 2, (const float*)y_);
    set_word(op, 3, tp_ > 1 ? cf.ctrl : (CommCtrl*)nullptr); set_word(op, 4, cf.recv);
    op.a[5] = (unsigned long long)cf.slot_bytes | ((unsigned long long)cf.rank << 48);
    set_word(op, 6, fn_next); set_word(op, 7, part_);
    op.pad[1] = std::getenv("VE_MEGA_NOREM") != nullptr;   // timing experiment only: skip the peer's partial (wrong sums)
    if (tp_ > 1) { mega::Op& d = add(COMM_DONE, 1, 1, 1, false); set_word(d, 0, cf.ctrl); }
  };
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  { mega::Op& op = add(EMBED, R, 1, 1, true); set_word(op, 0, embed_); set_word(op, 1, tok); set_word(op, 2, h_); }
  { mega::Op& op = add(HC_MIX, glm::HC_KS, R, 1, true); set_word(op, 0, (const float*)h_); set_word(op, 1, layers_[0].hc_attn.fn); set_word(op, 2, part_); }
  const glm::KdaDims dm{H_};
  for (int i = 0; i < L_; i++) {
    const Layer& y = layers_[i];
    hc_pre_op(y.hc_attn, y.in_norm);
    if (y.kda) {
      fp4(y.in_all, x16_, f_a);
      { mega::Op& op = add(KDA_LR_IN, R, 1, 1, true); set_word(op, 0, (const float*)f_a); set_word(op, 1, H_); set_word(op, 2, fa16_); set_word(op, 3, ga16_); }
      fp4(y.f_b, fa16_, f_b);
      fp4(y.g_b, ga16_, f_g);
      float* ring = kda_ring_ + (size_t)y.ki * glm::CONV_RING * dm.qkv();
      { mega::Op& op = add(KDA_PREP, H_, R, 1, true);
        set_word(op, 0, H_); set_word(op, 1, (const float*)f_a); set_word(op, 2, (const float*)f_b); set_word(op, 3, (const float*)ring);
        set_word(op, 4, sl_ring_); set_word(op, 5, pos); set_word(op, 6, y.conv); set_word(op, 7, y.A_log); set_word(op, 8, y.dt_bias);
        set_word(op, 9, kda_rec_ + (size_t)y.ki * 2 * MAX_R * dm.tokf()); set_word(op, 10, sl_rec_); set_word(op, 11, MAX_R);
        set_word(op, 12, ctl); set_word(op, 13, pend_); set_word(op, 14, ring); }
      { mega::Op& op = add(KDA_COMMIT, H_, KDA_SPLIT, R, true);
        set_word(op, 0, kda_S_ + (size_t)y.ki * H_ * KDA_D * KDA_D); set_word(op, 1, sl_S_);
        set_word(op, 2, (const KdaToken*)(kda_tab_ + (size_t)y.ki * 2 * MAX_R)); set_word(op, 3, sl_tab_); set_word(op, 4, MAX_R);
        set_word(op, 5, ctl); set_word(op, 6, H_); set_word(op, 7, f_c); }
      { mega::Op& op = add(KDA_OUT, H_, R, 1, true);
        set_word(op, 0, H_); set_word(op, 1, (const float*)f_c); set_word(op, 2, (const float*)f_g); set_word(op, 3, y.o_norm);
        set_word(op, 4, eps_); set_word(op, 5, t16_); }
      fp4(y.o_proj, t16_, y_);
    } else {
      __nv_bfloat16* lat = lat_ + (size_t)y.mi * kv_pages_ * glm::KV_PG * glm::LAT;
      float* ikr = ikr_ + (size_t)y.mi * glm::IK_RING * 2 * glm::ID;
      __nv_bfloat16* kp = kpool_ + (size_t)y.mi * kv_pages_ * (glm::KV_PG / 4) * glm::ID;
      fp4(y.x_all, x16_, f_a);
      { mega::Op& op = add(MLA_PREP, R, 1, 1, true);
        set_word(op, 0, (const float*)f_a); set_word(op, 1, y.qa_norm); set_word(op, 2, y.kv_norm); set_word(op, 3, y.kn_w);
        set_word(op, 4, y.kn_b); set_word(op, 5, eps_); set_word(op, 6, pos); set_word(op, 7, pend_); set_word(op, 8, q16_);
        set_word(op, 9, lat); set_word(op, 10, (const glm::KvMap*)kvmap_); set_word(op, 11, ikc_); set_word(op, 12, gatec_); set_word(op, 13, wgt_); }
      { mega::Op& op = add(MLA_POOL, R, 1, 1, true);
        set_word(op, 0, (const float*)ikc_); set_word(op, 1, (const float*)gatec_); set_word(op, 2, (const float*)ikr);
        set_word(op, 3, sl_ikr_); set_word(op, 4, y.ape); set_word(op, 5, pos); set_word(op, 6, pend_); set_word(op, 7, kp);
        set_word(op, 8, (const glm::KvMap*)kvmap_); }
      { mega::Op& op = add(MLA_RING, R, 1, 1, true);
        set_word(op, 0, (const float*)ikc_); set_word(op, 1, (const float*)gatec_); set_word(op, 2, ikr); set_word(op, 3, sl_ikr_);
        set_word(op, 4, pos); set_word(op, 5, R); set_word(op, 6, pend_); }
      fp4(y.q_all, q16_, f_b);
      { mega::Op& op = add(ABSORB_Q, H_, glm::LAT / 32, 1, true);
        set_word(op, 0, y.wkT); set_word(op, 1, (const float*)f_b); set_word(op, 2, y.q_all.n); set_word(op, 3, R); set_word(op, 4, H_);
        set_word(op, 5, qt_); }
      { mega::Op& op = add(IDX_SCORES, max_pos_ / 4 / 128, R, 1, true);
        set_word(op, 0, (const float*)f_b); set_word(op, 1, y.q_all.n); set_word(op, 2, H_ * glm::QKD); set_word(op, 3, (const float*)wgt_);
        set_word(op, 4, (const __nv_bfloat16*)kp); set_word(op, 5, (const glm::KvMap*)kvmap_); set_word(op, 6, pos); set_word(op, 7, idx_sc_); set_word(op, 8, max_pos_ / 4); }
      { mega::Op& op = add(IDX_SELECT, R, 1, 1, true);
        set_word(op, 0, (const float*)idx_sc_); set_word(op, 1, max_pos_ / 4); set_word(op, 2, pos); set_word(op, 3, tok_cnt_);
        set_word(op, 4, tok_idx_); }
      { mega::Op& op = add(ATTN_PART, nch_, R, H_ / 8, true);
        set_word(op, 0, (const __nv_bfloat16*)qt_); set_word(op, 1, H_); set_word(op, 2, (const __nv_bfloat16*)lat); set_word(op, 3, (const glm::KvMap*)kvmap_);
        set_word(op, 4, pos); set_word(op, 5, (const int*)tok_cnt_); set_word(op, 6, (const int*)tok_idx_); set_word(op, 7, glm::TOK_LD);
        set_word(op, 8, att_); set_word(op, 9, ml_); set_word(op, 10, nch_); set_word(op, 11, glm::ATT_CH); }
      { mega::Op& op = add(ATTN_COMBINE, H_, R, 1, true);
        set_word(op, 0, (const float*)att_); set_word(op, 1, (const float*)ml_); set_word(op, 2, H_); set_word(op, 3, nch_);
        set_word(op, 4, pos); set_word(op, 5, (const int*)tok_cnt_); set_word(op, 6, olat_); set_word(op, 7, glm::ATT_CH); }
      { mega::Op& op = add(ABSORB_V, H_, glm::QKD / 32, 1, true);
        set_word(op, 0, y.wv); set_word(op, 1, (const float*)olat_); set_word(op, 2, R); set_word(op, 3, H_); set_word(op, 4, t16_); }
      fp4(y.mo_proj, t16_, y_);
    }
    hc_post_op(y.hc_ffn.fn);
    hc_pre_op(y.hc_ffn, y.post_norm);
    if (y.dense) {
      { mega::Op& op = add(MOE_GU, 2 * ID_ / 16, 1, 1, true);
        set_word(op, 0, y.experts); set_word(op, 1, (const int*)dense_e_); set_word(op, 2, (const int*)dense_n_);
        set_word(op, 3, (const __half*)x16_); set_word(op, 4, moe_h_); set_word(op, 5, ID_); set_word(op, 6, limit_); }
      { mega::Op& op = add(MOE_DOWN, D / 16, 1, 1, true);
        set_word(op, 0, y.experts + 1); set_word(op, 1, (const int*)dense_e_); set_word(op, 2, (const int*)dense_n_);
        set_word(op, 3, (const __half*)moe_h_); set_word(op, 4, (const float*)dense_w_); set_word(op, 5, y_); }
    } else {
      if (y.shared_dense) ok = false;
      { mega::Op& op = add(ROUTER_LOGITS, (n_exp_ + glm::ROUTER_EPB - 1) / glm::ROUTER_EPB, 1, 1, true);
        set_word(op, 0, y.router); set_word(op, 1, (const __half*)x16_); set_word(op, 2, f_a); set_word(op, 3, n_exp_); }
      { mega::Op& op = add(ROUTER_SELECT, 1, 1, 1, true);
        set_word(op, 0, (const float*)f_a); set_word(op, 1, y.bias); set_word(op, 2, n_exp_); set_word(op, 3, topk_);
        set_word(op, 4, rscale_); set_word(op, 5, n_exp_); set_word(op, 6, 1.f); set_word(op, 7, pair_e_); set_word(op, 8, pair_w_);
        set_word(op, 9, n_slots_); set_word(op, 10, slot_expert_); set_word(op, 11, slot_w_); set_word(op, 12, row_slot_); }
      const int max_slots = R * topk_ + 1;
      { mega::Op& op = add(MOE_GU, 2 * IE_ / 16, max_slots, 1, true);
        set_word(op, 0, y.experts); set_word(op, 1, (const int*)slot_expert_); set_word(op, 2, (const int*)n_slots_);
        set_word(op, 3, (const __half*)x16_); set_word(op, 4, moe_h_); set_word(op, 5, IE_); set_word(op, 6, limit_); }
      { mega::Op& op = add(MOE_DOWN, D / 16, max_slots, 1, true);
        set_word(op, 0, y.experts + n_exp_ + 1); set_word(op, 1, (const int*)slot_expert_); set_word(op, 2, (const int*)n_slots_);
        set_word(op, 3, (const __half*)moe_h_); set_word(op, 4, (const float*)slot_w_); set_word(op, 5, moe_part_); }
      { mega::Op& op = add(REDUCE_SLOTS, D / 256, R, 1, true);
        set_word(op, 0, (const float*)moe_part_); set_word(op, 1, (const int*)row_slot_); set_word(op, 2, y_); set_word(op, 3, R);
        set_word(op, 4, D); set_word(op, 5, topk_ + 1); }
    }
    hc_post_op(i + 1 < L_ ? layers_[i + 1].hc_attn.fn : nullptr);
  }
  { mega::Op& op = add(FINAL_NORM, R, 1, 1, true);
    set_word(op, 0, (const float*)h_); set_word(op, 1, final_norm_); set_word(op, 2, eps_); set_word(op, 3, x16_); set_word(op, 4, hid_);
    set_word(op, 5, hidn_); }
  fp4(lm_head_, x16_, logits_);
  if (!ok) return false;
  for (size_t i = 0; i < ops.size(); i++) {   // pad[0]: the next FP4 op (prefetched before this op's barrier)
    ops[i].pad[0] = -1;
    for (size_t j = i + 1; j < ops.size(); j++) if (ops[j].kind == FP4) { ops[i].pad[0] = (int)j; break; }
  }
  mega_n_ = (int)ops.size();
  if (std::getenv("VE_MEGA_OPS")) {   // debug: the op kinds in order (to pair with a profiler's VE_MEGA_SPLIT launches)
    std::string k;
    for (auto& o : ops) k += " " + std::to_string(o.kind);
    std::fprintf(stderr, "[mega ops]%s\n", k.c_str());
  }
  mega_ops_ = static_cast<mega::Op*>(dalloc(arena_, ops.size() * sizeof(mega::Op)));
  VE_CUDA(cudaMemcpy(mega_ops_, ops.data(), ops.size() * sizeof(mega::Op), cudaMemcpyHostToDevice));
  mega_bar_ = static_cast<mega::Barrier*>(dalloc(arena_, sizeof(mega::Barrier)));
  VE_CUDA(cudaMemset(mega_bar_, 0, sizeof(mega::Barrier)));
  const size_t sm = glm_mega::smem_bytes<R>();
  VE_CUDA(cudaFuncSetAttribute(glm_mega::step_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  VE_CUDA(cudaFuncSetAttribute(glm_mega::step_kernel<R>, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared));
  int per_sm = 0, sms = 0;
  VE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, glm_mega::step_kernel<R>, glm_mega::BLOCK, sm));
  VE_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  mega_blocks_ = sms * std::max(per_sm, 1);
  cudaFuncAttributes fa;
  VE_CUDA(cudaFuncGetAttributes(&fa, glm_mega::step_kernel<R>));
  int per_sm0 = 0;
  VE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm0, glm_mega::step_kernel<R>, glm_mega::BLOCK, 0));
  std::fprintf(stderr, "[glm5] megakernel occupancy without dynamic smem: %d per SM\n", per_sm0);
  cudaDeviceProp pr;
  VE_CUDA(cudaGetDeviceProperties(&pr, 0));
  std::fprintf(stderr, "[glm5] decode megakernel: %d ops, %d blocks (%d per SM; %d regs, %zu B static + %zu B dynamic smem;"
               " SM: %d regs, %zu B smem, %d threads)\n", mega_n_, mega_blocks_, per_sm, fa.numRegs, fa.sharedSizeBytes, sm,
               pr.regsPerMultiprocessor, pr.sharedMemPerMultiprocessor, pr.maxThreadsPerMultiProcessor);
  return true;
}

void Glm5::run_mega() {
  static const int pf = [] { const char* e = std::getenv("VE_MEGA_PF"); return e ? std::atoi(e) : 1; }();
  int n = mega_n_, p = pf;
  mega::Op* ops = mega_ops_;
  mega::Barrier* bar = mega_bar_;
  static const bool split = std::getenv("VE_MEGA_SPLIT") != nullptr;   // debug: one launch per op (kernel boundaries)
  if (split) {
    // VE_MEGA_DUMP=dir: every step (the last one stays) dumps x16 / y / h at the mHC points -> dir/L<i>.<name>.f32
    static const char* dump = std::getenv("VE_MEGA_DUMP");
    std::vector<mega::Op> host(mega_n_);
    if (dump) VE_CUDA(cudaMemcpy(host.data(), mega_ops_, mega_n_ * sizeof(mega::Op), cudaMemcpyDeviceToHost));
    int npost = 0;
    for (int i = 0; i < mega_n_; i++) {
      mega::Op* o = mega_ops_ + i;
      int one = 1, nopf = 0;
      unsigned long long* noprof = nullptr;
      void* a1[] = {(void*)&o, (void*)&one, (void*)&bar, (void*)&nopf, (void*)&noprof};
      VE_CUDA(cudaLaunchCooperativeKernel((void*)glm_mega::step_kernel<1>, dim3(mega_blocks_), dim3(glm_mega::BLOCK), a1,
                                          glm_mega::smem_bytes<1>(), st_));
      auto save = [&](const std::string& name, const float* p, size_t n) {
        std::vector<float> hv(n);
        VE_CUDA(cudaStreamSynchronize(st_));
        VE_CUDA(cudaMemcpy(hv.data(), p, n * 4, cudaMemcpyDeviceToHost));
        std::ofstream(std::string(dump) + "/" + name + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(hv.data()), n * 4);
      };
      if (dump && i < 3) {   // the first ops against their original kernels on the same inputs (shadow outputs)
        VE_CUDA(cudaStreamSynchronize(st_));
        auto cmpf = [&](const char* what, const float* a, const float* b, size_t n) {
          std::vector<float> x(n), y(n);
          VE_CUDA(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
          VE_CUDA(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
          double md = 0; size_t nd = 0;
          for (size_t j = 0; j < n; j++) { const double e = std::fabs((double)x[j] - y[j]); md = std::max(md, e); nd += e > 0; }
          std::fprintf(stderr, "[mega verify] op %d %s: %zu of %zu differ, max %.3g\n", i, what, nd, n, md);
        };
        float* sh; VE_CUDA(cudaMalloc(&sh, (size_t)W * 4));
        if (i == 0) { ops::embed_rows<<<1, 256, 0, st_>>>(embed_, in_dev_, sh, D, S); VE_CUDA(cudaStreamSynchronize(st_)); cmpf("embed h", h_, sh, W); }
        if (i == 1) { glm::hc_mix_partial<float><<<dim3(glm::HC_KS, 1), 128, 0, st_>>>(h_, layers_[0].hc_attn.fn, sh); VE_CUDA(cudaStreamSynchronize(st_)); cmpf("mix part", part_, sh, glm::HC_KS * glm::HC_PART); }
        if (i == 2) {
          __half* x2; VE_CUDA(cudaMalloc(&x2, D * 2));
          glm::hc_pre<float><<<dim3(D / 256, 1), 256, 0, st_>>>(part_, layers_[0].hc_attn.base, layers_[0].hc_attn.scale, h_, layers_[0].in_norm, eps_, hc_eps_, 20, sh, x2, nullptr);
          VE_CUDA(cudaStreamSynchronize(st_));
          cmpf("coef", coef_, sh, 20);
          std::vector<__half> a(D), b(D); VE_CUDA(cudaMemcpy(a.data(), x16_, D * 2, cudaMemcpyDeviceToHost)); VE_CUDA(cudaMemcpy(b.data(), x2, D * 2, cudaMemcpyDeviceToHost));
          size_t nd = 0; for (int j = 0; j < D; j++) nd += __half2float(a[j]) != __half2float(b[j]);
          std::fprintf(stderr, "[mega verify] op 2 x16: %zu of %d differ\n", nd, D);
          VE_CUDA(cudaFree(x2));
        }
        VE_CUDA(cudaFree(sh));
      }
      if (dump && i >= 3 && i <= 10) {   // layer 0's KDA block: FP4 ops and the pure helpers against the originals
        VE_CUDA(cudaStreamSynchronize(st_));
        const mega::Op& op = host[i];
        auto cmp = [&](const char* what, const float* a, const float* b, size_t n) {
          std::vector<float> x(n), y(n);
          VE_CUDA(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
          VE_CUDA(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
          double md = 0; size_t nd = 0;
          for (size_t j = 0; j < n; j++) { const double e = std::fabs((double)x[j] - y[j]); md = std::max(md, e); nd += e > 0; }
          std::fprintf(stderr, "[mega verify] op %d kind %d %s: %zu of %zu differ, max %.3g\n", i, op.kind, what, nd, n, md);
        };
        float* sh; VE_CUDA(cudaMalloc(&sh, (size_t)1 << 24));
        if (op.kind == glm_mega::FP4) {
          Fp4Matrix Wm; std::memcpy(&Wm.w, &op.a[0], 8); std::memcpy(&Wm.s, &op.a[1], 8);
          unsigned sc = (unsigned)(op.a[2] & 0xffffffffu); std::memcpy(&Wm.scale2, &sc, 4);
          Wm.n = (int)((op.a[2] >> 32) & 0xffff) * 16; Wm.k = (int)(op.a[2] >> 48) * 64;
          const __half* xx; float* yy; std::memcpy(&xx, &op.a[3], 8); std::memcpy(&yy, &op.a[4], 8);
          fp4_gemm_dense<1><<<Wm.n / 16, FP4_THREADS, fp4_smem<1>(), st_>>>(Wm, xx, sh);
          VE_CUDA(cudaStreamSynchronize(st_));
          cmp("fp4", yy, sh, Wm.n);
        }
        if (op.kind == glm_mega::KDA_OUT) {
          __half* o2; VE_CUDA(cudaMalloc(&o2, (size_t)H_ * 128 * 2));
          glm::kda_out<<<dim3(H_, 1), 128, 0, st_>>>(glm::KdaDims{H_}, f_c, f_g, layers_[0].o_norm, eps_, o2);
          VE_CUDA(cudaStreamSynchronize(st_));
          std::vector<__half> a(H_ * 128), b(H_ * 128);
          VE_CUDA(cudaMemcpy(a.data(), t16_, a.size() * 2, cudaMemcpyDeviceToHost)); VE_CUDA(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
          size_t nd = 0; for (size_t j = 0; j < a.size(); j++) nd += __half2float(a[j]) != __half2float(b[j]);
          std::fprintf(stderr, "[mega verify] op %d kda_out: %zu of %zu differ\n", i, nd, a.size());
          VE_CUDA(cudaFree(o2));
        }
        if (op.kind == glm_mega::KDA_COMMIT) {   // its output f_c only (re-running would commit twice): print a sample
          std::vector<float> fc(8); VE_CUDA(cudaMemcpy(fc.data(), f_c, 32, cudaMemcpyDeviceToHost));
          std::fprintf(stderr, "[mega verify] op %d kda_commit out[0..3] %g %g %g %g\n", i, fc[0], fc[1], fc[2], fc[3]);
        }
        VE_CUDA(cudaFree(sh));
      }
      if (dump && host[i].kind == glm_mega::HC_PRE) {   // x16 (f16) as float
        std::vector<__half> xh(D);
        std::vector<float> xf(D);
        VE_CUDA(cudaStreamSynchronize(st_));
        VE_CUDA(cudaMemcpy(xh.data(), x16_, D * 2, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; d++) xf[d] = __half2float(xh[d]);
        const std::string f = std::string(dump) + "/L" + std::to_string(npost / 2) + (npost % 2 ? ".mlp_in.f32" : ".attn_in.f32");
        std::ofstream(f, std::ios::binary).write(reinterpret_cast<const char*>(xf.data()), D * 4);
      }
      if (dump && host[i].kind == glm_mega::HC_POST) {
        const std::string L = "L" + std::to_string(npost / 2);
        save(L + (npost % 2 ? ".H" : ".H_attn"), h_, W);
        save(L + (npost % 2 ? ".mlp_out" : ".attn_out"), y_, D);
        npost++;
      }
    }
    return;
  }
  // VE_MEGA_PROF=N: time every barrier phase over steps 2..N+1, print the critical path per op kind once
  static const int prof_n = [] { const char* e = std::getenv("VE_MEGA_PROF"); return e ? std::atoi(e) : 0; }();
  static int prof_step = 0;
  static unsigned long long* prof = nullptr;
  static std::vector<double> crit, skew;
  unsigned long long* pp = nullptr;
  const int nb = mega_blocks_;
  if (prof_n && prof_step <= prof_n) {
    if (!prof) {
      VE_CUDA(cudaMalloc(&prof, ((size_t)n * nb + 2 * n + 1) * 8)); crit.assign(n, 0); skew.assign(n, 0);
      VE_CUDA(cudaMemset(prof, 0, ((size_t)n * nb + 2 * n + 1) * 8));
      unsigned long long* mk = prof + (size_t)n * nb + n + 1;
      VE_CUDA(cudaMemcpyToSymbol(glm_mega::g_mark, &mk, sizeof mk));
    }
    pp = prof;
  }
  void* args[] = {(void*)&ops, (void*)&n, (void*)&bar, (void*)&p, (void*)&pp};
  VE_CUDA(cudaLaunchCooperativeKernel((void*)glm_mega::step_kernel<1>, dim3(mega_blocks_), dim3(glm_mega::BLOCK), args,
                                      glm_mega::smem_bytes<1>(), st_));
  if (!pp) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  std::vector<unsigned long long> t((size_t)n * nb + 2 * n + 1);
  static double ar_wait = 0; static int ar_n = 0;
  VE_CUDA(cudaMemcpy(t.data(), prof, t.size() * 8, cudaMemcpyDeviceToHost));
  const unsigned long long* rel = t.data() + (size_t)n * nb;   // rel[0] start, rel[1 + i] release after op i
  if (prof_step++ == 0) { VE_CUDA(cudaMemset(prof, 0, t.size() * 8)); return; }   // first step: warm-up
  {
    const unsigned long long* mk = t.data() + (size_t)n * nb + n + 1;
    unsigned long long pub = 0;
    for (int i = 0; i < n; i++) {
      if (!mk[i]) continue;
      if (!pub) { pub = mk[i]; continue; }       // POST_PUBLISH mark, then the HC_POST mark
      ar_wait += (double)(mk[i] - pub); ar_n++; pub = 0;
    }
  }
  unsigned long long last = rel[0];
  for (int i = 0; i < n; i++) {
    if (!rel[1 + i]) continue;   // no barrier after op i
    unsigned long long mx = 0, mn = ~0ull;
    for (int b = 0; b < nb; b++) { mx = std::max(mx, t[(size_t)i * nb + b]); mn = std::min(mn, t[(size_t)i * nb + b]); }
    crit[i] += (double)(mx - last); skew[i] += (double)(rel[1 + i] - mx);   // phase work (slowest block), barrier latency
    last = rel[1 + i];
  }
  VE_CUDA(cudaMemset(prof, 0, t.size() * 8));
  if (prof_step <= prof_n) return;
  std::vector<mega::Op> host(n);
  VE_CUDA(cudaMemcpy(host.data(), mega_ops_, n * sizeof(mega::Op), cudaMemcpyDeviceToHost));
  std::map<std::string, std::array<double, 3>> by;   // phase label (kinds since the previous barrier) -> work, barrier, count
  std::string lab;
  double tw = 0, tb = 0, fb = 0, ft = 0;
  for (int i = 0; i < n; i++) {
    lab += (lab.empty() ? "" : "+") + std::to_string(host[i].kind);
    if (host[i].kind == glm_mega::FP4 && host[i].barrier_after) {
      const double nn = (double)((host[i].a[2] >> 32) & 0xffff) * 16, kk = (double)(host[i].a[2] >> 48) * 64;
      fb += nn * kk * (0.5 + 1.0 / 16); ft += crit[i] / prof_n;
    }
    if (!host[i].barrier_after) continue;
    auto& e = by[lab];
    e[0] += crit[i] / prof_n; e[1] += skew[i] / prof_n; e[2] += 1;
    tw += crit[i] / prof_n; tb += skew[i] / prof_n;
    lab.clear();
  }
  std::fprintf(stderr, "[mega prof] all-reduce publish -> peer data seen: %.2f us avg over %d\n", ar_wait / 1e3 / std::max(ar_n, 1), ar_n);
  std::fprintf(stderr, "[mega prof] dense FP4: %.1f MB in %.1f us -> %.0f GB/s\n", fb / 1e6, ft / 1e3, fb / ft);
  std::vector<std::pair<double, std::string>> ord;
  for (auto& [k, e] : by) ord.push_back({-e[0], k});
  std::sort(ord.begin(), ord.end());
  std::fprintf(stderr, "[mega prof] per step: work %.1f us, barriers %.1f us (kinds: glm5_mega.cuh enum, EMBED = 1)\n", tw / 1e3, tb / 1e3);
  for (auto& [w, k] : ord) {
    const auto& e = by[k];
    std::fprintf(stderr, "[mega prof] %-24s x%-4.0f work %8.1f us (%6.2f each)  barrier %7.1f us\n", k.c_str(), e[2], e[0] / 1e3,
                 e[0] / 1e3 / e[2], e[1] / 1e3);
  }
}

void Glm5::run_graph(int R, bool mtp) {
  if (mega_ && R == 1 && !mtp && !trace && !steer_.loaded() && !steer_.capturing()) { run_mega(); return; }
  cudaGraphExec_t* gx = mtp ? &mtp_graph_[R] : &graph_[R];
  const bool graph = use_graphs_ && !trace && !steer_.capturing();
  if (graph && *gx) { VE_CUDA(cudaGraphLaunch(*gx, st_)); return; }
  switch (R) {
#define VE_R(n) case n: set_attrs<n>(); break;
    VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
    VE_R(9) VE_R(10) VE_R(11) VE_R(12) VE_R(13) VE_R(14) VE_R(15) VE_R(16)
    VE_R(17) VE_R(18) VE_R(19) VE_R(20) VE_R(21) VE_R(22) VE_R(23) VE_R(24)
    VE_R(25) VE_R(26) VE_R(27) VE_R(28) VE_R(29) VE_R(30) VE_R(31) VE_R(32)
#undef VE_R
    default: VE_CHECK(false, "run_graph: %d rows", R);
  }
  if (graph) VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
  switch (R) {
#define VE_R(n) case n: if (mtp) mtp_device_step<n>(); else device_step<n>(); break;
    VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
    VE_R(9) VE_R(10) VE_R(11) VE_R(12) VE_R(13) VE_R(14) VE_R(15) VE_R(16)
    VE_R(17) VE_R(18) VE_R(19) VE_R(20) VE_R(21) VE_R(22) VE_R(23) VE_R(24)
    VE_R(25) VE_R(26) VE_R(27) VE_R(28) VE_R(29) VE_R(30) VE_R(31) VE_R(32)
#undef VE_R
  }
  if (graph) {
    cudaGraph_t g;
    VE_CUDA(cudaStreamEndCapture(st_, &g));
    VE_CUDA(cudaGraphInstantiate(gx, g, 0));
    VE_CUDA(cudaGraphDestroy(g));
    VE_CUDA(cudaGraphLaunch(*gx, st_));
  }
}

const float* Glm5::step(const std::vector<int>& tokens, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens, pos0);
  const int R = (int)tokens.size();
  taps_n_ = std::min(R, taps_cap_);
  taps_pos0_ = pos0 + R - taps_n_;
  VE_CHECK(R >= 1 && R <= pf_max_, "step: %d rows (1..%d)", R, pf_max_);
  SlotHost& x = sh_[slot_];
  last_slots_ = {slot_};
  if (R > MAX_R) {   // prefill chunk: rows committed inside the layers, logits of the last row only
    pf_hi_ = pos0 + R;
    stage({{slot_, pos0, tokens}}, pf_max_);
    steer_.upload_uniform(R, slot_, st_);
    if (steer_.capturing()) steer_.set_capture_row(R - 1);
    if (tp_ > 1 && pipe_min_ > 0 && R >= pipe_min_ && !trace && !steer_.capturing()) device_step_pf_pipe(R);
    else device_step_pf(R);
    if (tapd_) tap_dump(R, pos0);
    x.pending = 0;
    x.cur_R = R;
    x.pos0 = pos0;
    logits_rows_ = 1;
    pf_pick_pos_ = pos0 + R - 1;   // sampled with the u of its own position (independent of the chunking)
    return logits_;
  }
  pf_pick_pos_ = -1;
  VE_CHECK(n_img_ == 0, "image rows in a %d-row step: images need a prefill chunk (more than %d rows)", R, MAX_R);
  stage({{slot_, pos0, tokens}});
  steer_.upload_uniform(R, slot_, st_);
  if (steer_.capturing()) steer_.set_capture_row(R - 1);
  run_graph(R, false);
  if (tapd_) tap_dump(R, pos0);   // a prompt's short tail (<= MAX_R rows)
  x.buf ^= 1;
  x.pending = R;   // every row accepted unless accept(n) says otherwise before the next step
  x.cur_R = R;
  x.pos0 = pos0;
  logits_rows_ = R;
  return logits_;
}

const float* Glm5::step_multi(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  if (leader()) {   // [nseg, (slot, pos0, rows) per segment, tokens...]
    std::vector<int> msg{nseg};
    for (const auto& g : segs) { msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size()); }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_STEP_MULTI, msg, 0);
  }
  for (int a = 0; a < nseg; a++)
    for (int b = a + 1; b < nseg; b++) VE_CHECK(segs[a].slot != segs[b].slot, "step_multi: slot %d twice", segs[a].slot);
  for (const auto& g : segs) VE_CHECK((int)g.tokens.size() <= MAX_R, "step_multi: %zu rows of one sequence", g.tokens.size());
  stage(segs, MAX_STEP);
  steer_.upload_segs(segs, cur_R_, st_);
  run_graph(cur_R_, false);
  logits_rows_ = cur_R_;
  pf_pick_pos_ = -1;
  last_slots_.clear();
  for (const auto& g : segs) {
    SlotHost& x = sh_[g.slot];
    x.buf ^= 1; x.pending = (int)g.tokens.size(); x.cur_R = (int)g.tokens.size(); x.pos0 = g.pos0;
    last_slots_.push_back(g.slot);
  }
  return logits_;
}

void Glm5::accept_multi(const std::vector<int>& n) {
  union_collect();
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n, 0);
  VE_CHECK(n.size() == last_slots_.size(), "accept_multi: %zu counts for %zu segments", n.size(), last_slots_.size());
  for (size_t i = 0; i < n.size(); i++) {
    SlotHost& x = sh_[last_slots_[i]];
    VE_CHECK(n[i] >= 1 && n[i] <= x.cur_R, "accept_multi(%d) after %d rows", n[i], x.cur_R);
    x.pending = n[i];
  }
}

// MTP over segments: hidden rows (main rows or the slot's chain), the layer graph, then per segment the draft of its last
// row and the MTP head's top-1 probability (softmax statistics combined over the vocab halves)
void Glm5::mtp_exec(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs, int cand_k,
                    std::vector<float>* cvals, std::vector<int>* cids, const ops::RowSample* draw) {
  VE_CHECK(has_mtp_, "mtp: no MTP layer");
  std::vector<SeqRows> rows;
  for (const auto& g : segs) rows.push_back({g.slot, g.pos0, g.tokens});
  stage(rows, pf_max_);
  const int R = cur_R_;
  int r = 0;
  std::vector<int> last;
  for (const auto& g : segs) {
    const int n = (int)g.tokens.size();
    VE_CHECK(g.src_main || n == 1, "mtp: a chain step has one row");
    if (g.src_main)
      VE_CUDA(cudaMemcpyAsync(mtp_hsrc_ + (size_t)r * D, (mtp_pre_ ? hid_ : hidn_) + (size_t)g.h_row0 * D, (size_t)n * D * 4,
                              cudaMemcpyDeviceToDevice, st_));
    else
      VE_CUDA(cudaMemcpyAsync(mtp_hsrc_ + (size_t)r * D, mtp_chain_ + (size_t)g.slot * D, (size_t)D * 4,
                              cudaMemcpyDeviceToDevice, st_));
    r += n;
    last.push_back(r - 1);
  }
  if (R > MAX_STEP || (R > MAX_R && segs.size() == 1)) {   // prefill catch-up (one segment): the layer over all rows, the
    VE_CHECK(segs.size() == 1, "mtp: a prefill-sized step has one segment");                // draft of the last row
    mtp_step_pf(R);
    pick(mtp_logits_, 1, nullptr, 0.f, 0, 1.f, 0, argmax_dev_, nullptr, mtp_v_, mtp_ids_);
    if (tp_ == 1) {
      ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2);
      ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, nullptr, conf_dev_);
    } else {
      ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2);
      comm_->exchange(cand_local_ + 2, cand_remote_ + 2, 2, st_);
      ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, cand_remote_ + 2, conf_dev_);
    }
    int d0 = 0; float c0 = 0.f;
    VE_CUDA(cudaMemcpyAsync(&d0, argmax_dev_, 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaMemcpyAsync(&c0, conf_dev_, 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    mtp_R_ = 1;
    mtp_last_row_ = 0;
    drafts = {d0}; confs = {c0};
    return;
  }
  run_graph(R, true);
  mtp_R_ = R;
  mtp_last_row_ = R - 1;
  if (cand_k > 0) {   // one segment: the last row's candidates (their top-1 is the greedy draft) in a single sync
    cands(mtp_logits_ + (size_t)(R - 1) * mtp_v_, 1, cand_k, *cvals, *cids, mtp_v_, mtp_ids_);
    drafts = {(*cids)[0]};
    double z = 0;
    for (int k = 0; k < cand_k; k++) z += std::exp((double)(*cvals)[k] - (*cvals)[0]);
    confs = {(float)(1.0 / z)};   // top-1 probability within the candidates (the tail beyond K ignored)
    return;
  }
  // drafts + confidence of all R rows, then the segments' last rows
  if (draw) {   // coupled draft (one segment): the last row sampled by the main rows' rule, u = Philox(seed, pos0 + n)
    VE_CHECK(segs.size() == 1, "mtp: a drawn draft has one segment");
    const int dpos = segs[0].pos0 + (int)segs[0].tokens.size();
    VE_CUDA(cudaMemcpyAsync(draw_pos_dev_, &dpos, 4, cudaMemcpyHostToDevice, st_));
    const float* lr = mtp_logits_ + (size_t)(R - 1) * mtp_v_;
    if (tp_ == 1) {
      ops::softmax_stats<<<R, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2 * R);
      ops::top1_prob<<<R, 32, 0, st_>>>(cand_local_ + 2 * R, nullptr, conf_dev_);
      ops::sample_rows<<<1, 128, 0, st_>>>(lr, mtp_v_, draw->temp, draw->top_k, draw->top_p, draw->seed,
                                           draw_pos_dev_, argmax_dev_ + R - 1);
      if (mtp_ids_) ops::map_ids<<<1, 32, 0, st_>>>(argmax_dev_ + R - 1, 1, mtp_ids_);
    } else {   // [last row's K candidates | softmax statistics of all rows], one exchange
      constexpr int K = ops::SAMPLE_K;
      ops::launch_topk(lr, 1, mtp_v_, mtp_ids_ ? 0 : vocab_off_, K, cand_local_, st_);
      if (mtp_ids_) ops::map_cand_ids<<<1, 256, 0, st_>>>(cand_local_, K, mtp_ids_);
      ops::softmax_stats<<<R, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2 * K);
      comm_->exchange(cand_local_, cand_remote_, (size_t)2 * K + 2 * R, st_);
      ops::top1_prob<<<R, 32, 0, st_>>>(cand_local_ + 2 * K, cand_remote_ + 2 * K, conf_dev_);
      ops::merge_pick<<<1, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_, rank_ == 0 ? cand_remote_ : cand_local_, K,
                                         draw->temp, draw->top_k, draw->top_p, draw->seed, draw_pos_dev_, argmax_dev_ + R - 1);
    }
  } else if (tp_ == 1) {
    ops::argmax_rows<<<R, 1024, 0, st_>>>(mtp_logits_, mtp_v_, argmax_dev_);
    if (mtp_ids_) ops::map_ids<<<1, 256, 0, st_>>>(argmax_dev_, R, mtp_ids_);
    ops::softmax_stats<<<R, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2 * R);
    ops::top1_prob<<<R, 32, 0, st_>>>(cand_local_ + 2 * R, nullptr, conf_dev_);
  } else {
    ops::launch_topk(mtp_logits_, R, mtp_v_, mtp_ids_ ? 0 : vocab_off_, 1, cand_local_, st_);
    if (mtp_ids_) ops::map_cand_ids<<<1, 256, 0, st_>>>(cand_local_, R, mtp_ids_);
    ops::softmax_stats<<<R, 1024, 0, st_>>>(mtp_logits_, mtp_v_, cand_local_ + 2 * R);
    comm_->exchange(cand_local_, cand_remote_, (size_t)4 * R, st_);
    ops::top1_prob<<<R, 32, 0, st_>>>(cand_local_ + 2 * R, cand_remote_ + 2 * R, conf_dev_);
    ops::merge_pick<<<R, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_, rank_ == 0 ? cand_remote_ : cand_local_, 1,
                                       0.f, 0, 1.f, 0, nullptr, argmax_dev_);
  }
  int d[MAX_STEP];
  float cf[MAX_STEP];
  VE_CUDA(cudaMemcpyAsync(d, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(cf, conf_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  drafts.clear(); confs.clear();
  for (int i : last) { drafts.push_back(d[i]); confs.push_back(cf[i]); }
}

int Glm5::mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0, const ops::RowSample* draw) {
  if (draw && draw->temp <= 0.f) draw = nullptr;
  if (draw && (int)tokens.size() > MAX_R) {   // prefill-sized catch-up: the greedy pass, then the drawn draft
    const int g = mtp_run(tokens, pos0, src_main, h_row0);
    (void)g;
    const int d = mtp_draw(draw->temp, draw->top_k, draw->top_p, draw->seed, pos0 + (int)tokens.size());
    return d;
  }
  if (leader())
    send_cmd(CMD_MTP, tokens, pos0, (src_main ? 1 : 0) | (h_row0 << 1), draw ? draw->temp : 0.f, draw ? draw->top_k : 0,
             draw ? draw->top_p : 1.f, draw ? draw->seed : 0);
  std::vector<int> d;
  std::vector<float> cf;
  mtp_exec({{slot_, pos0, tokens, src_main, h_row0}}, d, cf, 0, nullptr, nullptr, draw);
  mtp_conf_ = cf[0];
  return d[0];
}

void Glm5::mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
  if (leader()) {   // [nseg, (slot, pos0, rows, src_main, h_row0) per segment, tokens...]
    std::vector<int> msg{(int)segs.size()};
    for (const auto& g : segs) {
      msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size());
      msg.push_back(g.src_main ? 1 : 0); msg.push_back(g.h_row0);
    }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_MTP_MULTI, msg, 0);
  }
  mtp_exec(segs, drafts, confs);
}


// top-K candidates of logits rows: per rank its local top-K, exchanged, merged on the host (descending, ties -> lower id)
void Glm5::cands(const float* logits, int R, int K, std::vector<float>& vals, std::vector<int>& ids, int V,
                 const int* idmap) {
  VE_CHECK(K >= 1 && K <= ops::SAMPLE_K && R <= MAX_R, "cands: %d rows x %d", R, K);
  ops::launch_topk(logits, R, V ? V : vocab_local_, idmap ? 0 : vocab_off_, K, cand_local_, st_);
  if (idmap) ops::map_cand_ids<<<1, 256, 0, st_>>>(cand_local_, R * K, idmap);
  const size_t n = (size_t)R * K * 2;
  std::vector<float> a(n), b;
  if (tp_ > 1) {
    comm_->exchange(cand_local_, cand_remote_, n, st_);
    b.resize(n);
    VE_CUDA(cudaMemcpyAsync(b.data(), cand_remote_, n * 4, cudaMemcpyDeviceToHost, st_));
  }
  VE_CUDA(cudaMemcpyAsync(a.data(), cand_local_, n * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  vals.assign((size_t)R * K, 0.f); ids.assign((size_t)R * K, 0);
  for (int r = 0; r < R; r++) {
    std::vector<std::pair<float, int>> c;
    for (int src = 0; src < (tp_ > 1 ? 2 : 1); src++) {
      const float* l = (src == 0 ? a : b).data() + (size_t)r * K * 2;
      for (int k = 0; k < K; k++) {
        int id; std::memcpy(&id, &l[2 * k + 1], 4);
        if (l[2 * k] > -INFINITY) c.push_back({l[2 * k], id});
      }
    }
    std::sort(c.begin(), c.end(), [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    for (int k = 0; k < K && k < (int)c.size(); k++) { vals[(size_t)r * K + k] = c[k].first; ids[(size_t)r * K + k] = c[k].second; }
  }
}


bool Glm5::mtp_run_cands(const std::vector<int>& tokens, int pos0, bool src_main, int K, std::vector<float>& vals,
                         std::vector<int>& ids) {
  if (leader()) send_cmd(CMD_MTP_CANDS, tokens, pos0, src_main ? 1 : 0, 0.f, K);
  std::vector<int> d;
  std::vector<float> cf;
  VE_CHECK((int)tokens.size() <= MAX_R, "mtp_run_cands: %zu rows", tokens.size());
  mtp_exec({{slot_, pos0, tokens, src_main, 0}}, d, cf, K, &vals, &ids);
  mtp_conf_ = cf[0];
  return true;
}

bool Glm5::cand_main(int R, int K, std::vector<float>& vals, std::vector<int>& ids) {
  if (leader()) send_cmd(CMD_CAND_MAIN, {}, 0, R, 0.f, K);
  VE_CHECK(R <= logits_rows_, "cand_main(%d): %d logits rows", R, logits_rows_);
  cands(logits_, R, K, vals, ids);
  return true;
}

bool Glm5::cand_mtp(int K, std::vector<float>& vals, std::vector<int>& ids) {
  if (leader()) send_cmd(CMD_CAND_MTP, {}, 0, 0, 0.f, K);
  cands(mtp_logits_ + (size_t)mtp_last_row_ * mtp_v_, 1, K, vals, ids, mtp_v_, mtp_ids_);
  return true;
}

// coupled draft: the last MTP row sampled by the main rows' rule (pick: top-k / top-p / inverse CDF with
// u = Philox(seed, pos)), pos = the position of the row whose token the draft predicts minus one -- the u the
// serial decoder uses for that token, so the draft equals the serial token whenever the two distributions agree there
int Glm5::mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  if (leader()) send_cmd(CMD_MTP_DRAW, {}, pos, 0, temperature, top_k, top_p, seed);
  VE_CUDA(cudaMemcpyAsync(draw_pos_dev_, &pos, 4, cudaMemcpyHostToDevice, st_));
  pick(mtp_logits_ + (size_t)mtp_last_row_ * mtp_v_, 1, draw_pos_dev_, temperature, top_k, top_p, seed, argmax_dev_, nullptr,
       mtp_v_, mtp_ids_);
  int d = 0;
  VE_CUDA(cudaMemcpyAsync(&d, argmax_dev_, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return d;
}

// MTP draft vocabulary: the rows of lm_head for the first N ids of draft_vocab.txt (frequency-ranked, tools/
// draft_vocab.py) that fall in this rank's vocab slice, extended to a multiple of 16 rows with the next-ranked ones,
// repacked from the fp4 fragment tiles (tools/vpack.py pack_fragment) into a small matrix. VE_DRAFT_VOCAB=N (opt-in,
// default 0: the full head). VE_DRAFT_CHECK=1 compares its logits with the full head's once (bit-identical).
// Measured 2026-10-05 (GLM-5.3, 2 Sparks, 512 tokens): not a win -- the frequent tokens sit in rank 0's vocab slice
// (29k of 32k rows), so the MTP chain only got 25% cheaper, and a code/docs frequency table misses 6-14% of everyday
// prose tokens: 32k -5% / 48k -2..+3% decode tok/s.
void Glm5::build_draft_head(const std::string& dir) {
  int N = 0;
  if (const char* e = std::getenv("VE_DRAFT_VOCAB")) N = std::atoi(e);
  std::ifstream f(dir + "/draft_vocab.txt");
  if (N <= 0 || !f || lm_head_.kind != '4') return;
  std::vector<int> ranked;
  for (int t; f >> t;) ranked.push_back(t);
  std::vector<int> rows;   // local rows of this rank's slice
  std::vector<char> taken(vocab_local_, 0);
  size_t i = 0;
  for (; i < ranked.size() && (i < (size_t)N || rows.size() % 16); i++) {
    const int r = ranked[i] - vocab_off_;
    if (r >= 0 && r < vocab_local_ && !taken[r]) { taken[r] = 1; rows.push_back(r); }
  }
  if (rows.size() % 16 || rows.size() >= (size_t)vocab_local_) return;
  std::sort(rows.begin(), rows.end());   // ascending ids: ties resolve as in the full head
  const Fp4Matrix& w = lm_head_.f4;
  const int K = w.k, KT = K / 64, n2 = (int)rows.size();
  std::vector<uint8_t> wh((size_t)w.n * K / 2), sh((size_t)w.n * K / 16), w2((size_t)n2 * K / 2), s2((size_t)n2 * K / 16);
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemcpy(wh.data(), w.w, wh.size(), cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(sh.data(), w.s, sh.size(), cudaMemcpyDeviceToHost));
  for (int d = 0; d < n2; d++) {   // tile (mt, kt): byte lane*16 + j*4 + b, lane = g*4 + t, b = rhi + 2*hi8; scales rr*4 + j
    const int r = rows[d], mt = r / 16, rr = r % 16, mt2 = d / 16, rr2 = d % 16;
    for (int kt = 0; kt < KT; kt++) {
      const uint8_t* src = wh.data() + ((size_t)mt * KT + kt) * 512;
      uint8_t* dst = w2.data() + ((size_t)mt2 * KT + kt) * 512;
      for (int t = 0; t < 4; t++)
        for (int j = 0; j < 4; j++)
          for (int hi8 = 0; hi8 < 2; hi8++)
            dst[((rr2 % 8) * 4 + t) * 16 + j * 4 + rr2 / 8 + 2 * hi8] = src[((rr % 8) * 4 + t) * 16 + j * 4 + rr / 8 + 2 * hi8];
      std::memcpy(s2.data() + ((size_t)mt2 * KT + kt) * 64 + rr2 * 4, sh.data() + ((size_t)mt * KT + kt) * 64 + rr * 4, 4);
    }
  }
  uint8_t* dw = static_cast<uint8_t*>(dalloc(arena_, w2.size()));
  uint8_t* ds = static_cast<uint8_t*>(dalloc(arena_, s2.size()));
  mtp_ids_ = static_cast<int*>(dalloc(arena_, (size_t)n2 * 4));
  VE_CUDA(cudaMemcpy(dw, w2.data(), w2.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ds, s2.data(), s2.size(), cudaMemcpyHostToDevice));
  std::vector<int> ids(n2);
  for (int d = 0; d < n2; d++) ids[d] = rows[d] + vocab_off_;
  VE_CUDA(cudaMemcpy(mtp_ids_, ids.data(), (size_t)n2 * 4, cudaMemcpyHostToDevice));
  mtp_head_ = lm_head_;
  mtp_head_.f4.w = dw; mtp_head_.f4.s = ds; mtp_head_.f4.n = n2; mtp_head_.n = n2;
  mtp_v_ = n2;
  if (std::getenv("VE_DRAFT_CHECK")) {   // full head vs subset on a fixed input row
    std::vector<__half> xh(K);
    for (int k = 0; k < K; k++) xh[k] = __float2half(0.02f * (float)((k * 37) % 23 - 11));
    VE_CUDA(cudaMemcpyAsync(x16_, xh.data(), K * 2, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    set_attrs<1>();
    mm<1>(lm_head_, x16_, logits_);
    mm<1>(mtp_head_, x16_, mtp_logits_);
    std::vector<float> full(vocab_local_), sub(n2);
    VE_CUDA(cudaMemcpyAsync(full.data(), logits_, full.size() * 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaMemcpyAsync(sub.data(), mtp_logits_, sub.size() * 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    double md = 0;
    int nbad = 0, first_bad = -1;
    for (int d = 0; d < n2; d++) {
      const double e = std::fabs(full[rows[d]] - sub[d]);
      md = std::max(md, e);
      if (e > 1e-3) { nbad++; if (first_bad < 0) first_bad = d; }
    }
    mm<1>(lm_head_, x16_, logits_);   // determinism of the full head itself
    std::vector<float> full2(vocab_local_);
    VE_CUDA(cudaMemcpyAsync(full2.data(), logits_, full2.size() * 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    double self = 0;
    for (int v = 0; v < vocab_local_; v++) self = std::max(self, (double)std::fabs(full[v] - full2[v]));
    std::fprintf(stderr, "[glm5] draft head check: max |full - subset| = %.3g, %d of %d rows differ (first %d: row %d "
                 "full %.4f subset %.4f); full head rerun max diff %.3g\n", md, nbad, n2, first_bad,
                 first_bad >= 0 ? rows[first_bad] : -1, first_bad >= 0 ? full[rows[first_bad]] : 0.f,
                 first_bad >= 0 ? sub[first_bad] : 0.f, self);
  }
  std::fprintf(stderr, "[glm5] MTP draft vocabulary: %d of %d tokens of this rank's slice (%zu ranked)\n", n2, vocab_local_,
               i);
}

void Glm5::mtp_argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_MTP_ARGMAX, {}, 0, R);
  pick(mtp_logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_, nullptr, mtp_v_, mtp_ids_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

// VE_UNION_STATS: experts touched per MoE layer (union of the window's top-k + shared) per window size R
__global__ void union_acc(const int* n_slots, unsigned* st) { st[0] += (unsigned)*n_slots; st[1]++; }
namespace {
struct UnionStats {
  double sum[Glm5::MAX_STEP + 1] = {}, n[Glm5::MAX_STEP + 1] = {};
  ~UnionStats() {
    bool any = false;
    for (int r = 1; r <= Glm5::MAX_STEP; r++) any |= n[r] > 0;
    if (!any) return;
    std::fprintf(stderr, "[glm5] expert slots per MoE layer (union + shared) by step rows R:");
    for (int r = 1; r <= Glm5::MAX_STEP; r++) if (n[r] > 0) std::fprintf(stderr, " R%d %.1f;", r, sum[r] / n[r]);
    std::fprintf(stderr, "\n");
  }
} g_union;
}

void Glm5::union_collect() {   // the step's counts (host side: printed at exit)
  if (!ustat_) return;
  unsigned h[2 * (MAX_STEP + 1)];
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemcpy(h, ustat_, sizeof h, cudaMemcpyDeviceToHost));
  for (int r = 1; r <= MAX_STEP; r++) { g_union.sum[r] += h[2 * r]; g_union.n[r] += h[2 * r + 1]; }
  VE_CUDA(cudaMemset(ustat_, 0, sizeof h));
}

void Glm5::accept(int n) {
  union_collect();
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  SlotHost& x = sh_[slot_];
  VE_CHECK(n >= 1 && n <= x.cur_R, "accept(%d) after a step of %d rows", n, x.cur_R);
  x.pending = n;
}

void Glm5::reset() {
  if (leader()) send_cmd(CMD_RESET, {}, 0);
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemsetAsync(kda_S_ + slot_ * sl_S_, 0, sl_S_ * 4, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  sh_[slot_] = SlotHost{};
}

// ---- prefix cache: the selected slot's non-positional state after its last step (a prompt's end), only what the next
// step reads: the recurrent KDA state, the conv-ring rows of the last 3 positions (the next row's conv taps), the
// pending KDA records (the last step's accepted rows, committed by the next step) + their host bookkeeping, the indexer
// ring, the last logits row and hidden row, and the drafter's context ring
namespace {
// [n rows of w floats, pitch p] <-> contiguous (every KDA layer's row of one slot: n = layers)
void copy_rows(float* dst, size_t dpitch, const float* src, size_t spitch, size_t w, size_t n, cudaStream_t st) {
  VE_CUDA(cudaMemcpy2DAsync(dst, dpitch * 4, src, spitch * 4, w * 4, n, cudaMemcpyDefault, st));
}
}  // namespace

void Glm5::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: snapshot %d of %d", id, nsnap_);
  const SlotHost& x = sh_[slot_];
  VE_CHECK(logits_rows_ >= 1 && x.cur_R >= 1, "snap_save: no step to snapshot");
  const glm::KdaDims dm{H_};
  const size_t C = dm.qkv(), TF = dm.tokf(), ring_l = (size_t)glm::CONV_RING * C, rec_l = (size_t)2 * MAX_R * TF;
  float* p = snaps_ + (size_t)id * snap_sz_;
  auto cp = [&](const float* src, size_t n) {
    VE_CUDA(cudaMemcpyAsync(p, src, n * 4, cudaMemcpyDeviceToDevice, st_));
    p += n;
  };
  cp(kda_S_ + slot_ * sl_S_, sl_S_);
  const int last = last_pos(x);
  for (int k = 0; k < 3; k++, p += (size_t)nk_ * C) {   // positions last - 2 .. last (absent ones: never read)
    const int q = last - 2 + k;
    if (q >= 0) copy_rows(p, C, kda_ring_ + slot_ * sl_ring_ + (size_t)(q % glm::CONV_RING) * C, ring_l, C, nk_, st_);
  }
  if (x.pending > 0)   // the last step's records: buffer buf ^ 1 (the next step commits them from there)
    copy_rows(p, (size_t)MAX_R * TF, kda_rec_ + slot_ * sl_rec_ + (size_t)(x.buf ^ 1) * MAX_R * TF, rec_l,
              (size_t)x.pending * TF, nk_, st_);
  p += (size_t)nk_ * MAX_R * TF;
  cp(ikr_ + slot_ * sl_ikr_, sl_ikr_);
  cp(logits_ + (size_t)(logits_rows_ - 1) * vocab_local_, vocab_local_);
  cp(hid_src() + (size_t)(x.cur_R - 1) * D, D);
  if (df_) df_->ctx_copy(slot_, p, true);
  snap_slot_[id] = slot_;
  snap_sh_[id] = x;
  VE_CUDA(cudaStreamSynchronize(st_));
}

// into the selected slot (in pool mode any slot: everything here is slot-relative; its pages are mapped by seq_map):
// logits row 0 and hidden row 0 as if a step had just ended at position pos
void Glm5::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_ && (kv_.pool ? snap_slot_[id] >= 0 : snap_slot_[id] == slot_),
           "snap_restore: snapshot %d is not slot %d's", id, slot_);
  snap_apply(snaps_ + (size_t)id * snap_sz_, snap_sh_[id], pos);
}

// p: a snapshot's parts (snap_save's layout) in device or pinned host memory
void Glm5::snap_apply(const float* p, const SlotHost& x, int pos) {
  VE_CUDA(cudaStreamSynchronize(st_));
  const glm::KdaDims dm{H_};
  const size_t C = dm.qkv(), TF = dm.tokf(), ring_l = (size_t)glm::CONV_RING * C, rec_l = (size_t)2 * MAX_R * TF;
  auto cp = [&](float* dst, size_t n) {
    VE_CUDA(cudaMemcpyAsync(dst, p, n * 4, cudaMemcpyDefault, st_));
    p += n;
  };
  cp(kda_S_ + slot_ * sl_S_, sl_S_);
  const int last = last_pos(x);
  for (int k = 0; k < 3; k++, p += (size_t)nk_ * C) {
    const int q = last - 2 + k;
    if (q >= 0) copy_rows(kda_ring_ + slot_ * sl_ring_ + (size_t)(q % glm::CONV_RING) * C, ring_l, p, C, C, nk_, st_);
  }
  if (x.pending > 0)
    copy_rows(kda_rec_ + slot_ * sl_rec_ + (size_t)(x.buf ^ 1) * MAX_R * TF, rec_l, p, (size_t)MAX_R * TF,
              (size_t)x.pending * TF, nk_, st_);
  p += (size_t)nk_ * MAX_R * TF;
  cp(ikr_ + slot_ * sl_ikr_, sl_ikr_);
  cp(logits_, vocab_local_);
  cp(const_cast<float*>(hid_src()), D);
  if (df_) df_->ctx_copy(slot_, const_cast<float*>(p), false);
  sh_[slot_] = x;
  logits_rows_ = 1;
  pf_pick_pos_ = pos;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Glm5::select_slot(int s) {
  if (leader()) send_cmd(CMD_SLOT, {}, 0, s);
  VE_CHECK(s >= 0 && s < nslots_, "slot %d (have %d)", s, nslots_);
  slot_ = s;
}

// greedy (temperature <= 0) or seeded sampling (ops::sample_rows rules); tensor-parallel: candidate lists merged
// V / idmap: logits rows of V entries whose ids are idmap[index] (the MTP draft vocabulary); default the vocab slice
void Glm5::pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
                unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev, int V, const int* idmap) {
  if (rs_dev) temperature = 1.f;
  if (!V) V = vocab_local_;
  if (tp_ == 1) {
    if (temperature <= 0.f) ops::argmax_rows<<<R, 1024, 0, st_>>>(logits, V, out_dev);
    else ops::launch_sample(logits, R, V, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev, st_);
    if (idmap) ops::map_ids<<<1, 256, 0, st_>>>(out_dev, R, idmap);
    return;
  }
  const int K = temperature <= 0.f ? 1 : ops::SAMPLE_K;
  ops::launch_topk(logits, R, V, idmap ? 0 : vocab_off_, K, cand_local_, st_);
  if (idmap) ops::map_cand_ids<<<1, 256, 0, st_>>>(cand_local_, R * K, idmap);
  comm_->exchange(cand_local_, cand_remote_, (size_t)R * K * 2, st_);
  const float* c0 = rank_ == 0 ? cand_local_ : cand_remote_;
  const float* c1 = rank_ == 0 ? cand_remote_ : cand_local_;
  ops::merge_pick<<<R, 32, 0, st_>>>(c0, c1, K, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev);
}

// grammar-constrained decoding: mask rows of the last step's logits (this rank's vocab slice of each row's bitset)
bool Glm5::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  if (leader()) send_cmd(CMD_LOGPROBS, std::vector<int>(picks, picks + R), 0, R, 0.f, top);
  VE_CHECK(R >= 1 && R <= logits_rows_ && R <= MAX_STEP && top <= 20, "row_logprobs: %d rows (%d kept), top %d", R, logits_rows_, top);
  const int K = std::max(1, top);
  const size_t n = (size_t)R * (3 + 2 * K);   // [max, sum][R] | picked logit [R] | K x (value, id)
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
  if (!lp) return true;   // the follower only takes part in the exchange
  if (rank_ == 0) combine_logprobs(R, K, top, a.data(), tp_ > 1 ? b.data() : nullptr, lp, top_ids, top_lp);
  else combine_logprobs(R, K, top, b.data(), a.data(), lp, top_ids, top_lp);
  return true;
}

bool Glm5::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
  const int n = off[R];
  if (leader()) {   // [R, n, prm[3R], off[R + 1], tok[n], cnt[n]]
    std::vector<int> msg(2 + 3 * (size_t)R + R + 1 + 2 * (size_t)n);
    msg[0] = R; msg[1] = n;
    std::memcpy(msg.data() + 2, prm, 3 * (size_t)R * 4);
    std::memcpy(msg.data() + 2 + 3 * R, off, (R + 1) * 4);
    std::memcpy(msg.data() + 3 + 4 * R, tok, (size_t)n * 4);
    std::memcpy(msg.data() + 3 + 4 * R + n, cnt, (size_t)n * 4);
    send_cmd(CMD_PENALIZE, msg, 0);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_, "penalize_logits: %d rows (%d kept)", R, logits_rows_);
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
  VE_CUDA(cudaStreamSynchronize(st_));   // the host buffers may go away after the call
  return true;
}

bool Glm5::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
  if (leader()) {   // [R, words, on[R], bits[R][words]]
    std::vector<int> msg(2 + R + (size_t)R * words);
    msg[0] = R; msg[1] = words;
    for (int r = 0; r < R; r++) msg[2 + r] = on[r];
    std::memcpy(msg.data() + 2 + R, bits, (size_t)R * words * 4);
    send_cmd(CMD_MASK, msg, 0);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_ && words * 32 >= vocab_, "mask_logits: %d rows (%d kept), %d words", R, logits_rows_, words);
  if ((size_t)R * words > mask_cap_) {
    if (mask_bits_dev_) VE_CUDA(cudaFree(mask_bits_dev_));
    mask_cap_ = (size_t)MAX_STEP * words;
    VE_CUDA(cudaMalloc(&mask_bits_dev_, mask_cap_ * 4 + MAX_STEP));
  }
  char* on_dev = reinterpret_cast<char*>(mask_bits_dev_ + mask_cap_);
  VE_CUDA(cudaMemcpyAsync(mask_bits_dev_, bits, (size_t)R * words * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(on_dev, on, R, cudaMemcpyHostToDevice, st_));
  ops::mask_logits_rows<<<R, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, mask_bits_dev_, words, on_dev);
  VE_CUDA(cudaStreamSynchronize(st_));   // the host buffers may go away after the call
  return true;
}

void Glm5::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  VE_CHECK(R >= 1 && R <= logits_rows_, "argmax_all(%d): the last step kept %d logits rows", R, logits_rows_);
  pick_argmax(logits_, R, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Glm5::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  const int* pos = in_dev_ + MR;
  if (pf_pick_pos_ >= 0) {   // one logits row of a known position (prefill chunk, restored snapshot)
    VE_CHECK(R == 1, "sample_all(%d): the last step kept one logits row", R);
    VE_CUDA(cudaMemcpyAsync(draw_pos_dev_, &pf_pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = draw_pos_dev_;
  }
  pick(logits_, R, pos, temperature, top_k, top_p, seed, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Glm5::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  VE_CHECK((int)rs.size() == R && R <= MAX_STEP, "sample_rows_multi: %zu parameter rows for %d rows", rs.size(), R);
  const int* pos = in_dev_ + MR;
  if (pf_pick_pos_ >= 0 && R == 1) {
    VE_CUDA(cudaMemcpyAsync(draw_pos_dev_, &pf_pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = draw_pos_dev_;
  }
  VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
  pick(logits_, R, pos, 0.f, 0, 1.f, 0, argmax_dev_, rs_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Glm5::argmax_last(int R) {
  VE_CHECK(R >= 1 && R <= logits_rows_, "argmax_last(%d): the last step kept %d logits rows", R, logits_rows_);
  int out[MAX_STEP];
  argmax_all(R, out);
  return out[R - 1];
}

void Glm5::dump_logits(int R) {
  if (leader()) send_cmd(CMD_DUMP, {}, 0, R);
  const char* d = std::getenv("VE_DUMP");
  VE_CHECK(d, "dump_logits: set VE_DUMP=<path prefix>");
  std::vector<float> f((size_t)R * vocab_local_);
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemcpy(f.data(), logits_, f.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<__half> h(f.size());
  for (size_t i = 0; i < f.size(); i++) h[i] = __float2half(f[i]);
  const std::string path = std::string(d) + ".r" + std::to_string(rank_) + ".f16";
  FILE* fp = std::fopen(path.c_str(), "ab");
  VE_CHECK(fp, "open %s", path.c_str());
  std::fwrite(h.data(), 2, h.size(), fp);
  std::fclose(fp);
}

// ---- pool mode on disk ----
namespace {
struct GHeader {
  char magic[8];   // "VEPCGL1"
  int n, pages, buf, pending, cur_R, pos0;
  unsigned long long snap_bytes, page_bytes;
};
}  // namespace

void Glm5::persist_init(const std::string& weights_dir) {
  const char* e = std::getenv("VE_PREFIX_DISK");
  if (!e || !*e || !kv_.pool || nsnap_ <= 0) return;
  pok_ = static_cast<float*>(arena_.alloc(64));
  // pool pressure while the only evictable sequence is being written: wait for the write (both ranks alike: both pin
  // it at the same command and run dry at the same step)
  kv_.on_dry = [this] {
    if (pw_seq_ < 0) return false;
    if (pw_.joinable()) pw_.join();
    kv_.pin(pw_seq_, false);
    pw_seq_ = -1;
    return true;
  };
  auto base = [](std::string d) {   // a weights directory's name without its _r<rank> suffix
    while (!d.empty() && d.back() == '/') d.pop_back();
    d = d.substr(d.find_last_of('/') + 1);
    const size_t u = d.rfind("_r");
    return u != std::string::npos && u + 2 < d.size() && d.find_first_not_of("0123456789", u + 2) == std::string::npos
               ? d.substr(0, u) : d;
  };
  std::string key = "glm5 persist 1 L" + std::to_string(L_) + " tp" + std::to_string(tp_) + " " + base(weights_dir) +
                    " snap " + std::to_string(snap_sz_) + " nm " + std::to_string(nm_);
  for (const char* v : {"VE_EXL3", "VE_GLM_FMT", "VE_DFLASH", "VE_PREFILL_FP8", "VE_PREFILL_A4"})
    if (const char* x = std::getenv(v)) key += std::string(" ") + v + "=" + base(x);
  unsigned long long h = 1469598103934665603ull;
  for (unsigned char ch : key) h = (h ^ ch) * 1099511628211ull;
  char hx[24];
  std::snprintf(hx, sizeof hx, "%016llx", h);
  pdir_ = std::string(e) + "/" + hx;
  const std::string mk = "mkdir -p '" + pdir_ + "'";
  const bool made = std::system(mk.c_str()) == 0;
  if (!persist_agree(made)) {   // both ranks have it, or neither uses it
    std::fprintf(stderr, "[glm5] VE_PREFIX_DISK: cannot create %s on every rank, off\n", pdir_.c_str());
    pdir_.clear();
    return;
  }
  if (std::FILE* f = std::fopen((pdir_ + "/KEY.txt").c_str(), "w")) { std::fprintf(f, "%s\n", key.c_str()); std::fclose(f); }
  VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&pwst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&psnap_h_, snap_sz_ * 4));
  VE_CUDA(cudaMallocHost(&psnap_ld_, snap_sz_ * 4));
  VE_CUDA(cudaStreamCreateWithFlags(&pw_st_, cudaStreamNonBlocking));
  std::fprintf(stderr, "[glm5] prefix cache on disk: %s (rank %d)\n", pdir_.c_str(), rank_);
}

std::string Glm5::persist_path(int entry, char kind) const {
  return pdir_ + "/" + std::to_string(entry) + "." + kind + std::to_string(rank_);
}

bool Glm5::persist_agree(bool ok) {
  if (tp_ == 1) return ok;
  const float v[16] = {ok ? 0.f : 1.f};
  VE_CUDA(cudaMemcpyAsync(pok_, v, sizeof v, cudaMemcpyHostToDevice, st_));
  comm_->allreduce(pok_, 16, st_);
  float r[16];
  VE_CUDA(cudaMemcpyAsync(r, pok_, sizeof r, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return r[0] == 0.f;
}

// pages[i] holds positions [(first + i) x KV_PG, ..): written at their place in <entry>.p (trunc: a new file), then
// the header + psnap_h_ as <entry>.r (replaced whole: an old .r stays valid until then, its pages are unchanged)
bool Glm5::persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x,
                         uint8_t* st) {
  using pfile::PFile;
  const size_t PG = glm::KV_PG, lat_b = PG * glm::LAT * 2, kp_b = (PG / 4) * glm::ID * 2;
  const size_t page_b = (size_t)nm_ * (lat_b + kp_b);
  bool ok;
  {
    PFile f(persist_path(entry, 'p'), true, st, PST_BYTES, trunc);
    ok = f.ok && f.seek((off_t)first * (off_t)page_b, true);
    for (size_t i = 0; ok && i < pages.size(); i++) {
      for (int l = 0; l < nm_; l++)
        f.put(lat_ + ((size_t)l * kv_pages_ + pages[i]) * PG * glm::LAT, lat_b, true, pw_st_);
      for (int l = 0; l < nm_; l++)
        f.put(kpool_ + ((size_t)l * kv_pages_ + pages[i]) * (PG / 4) * glm::ID, kp_b, true, pw_st_);
    }
    ok = ok && f.finish_w();
  }
  const std::string path = persist_path(entry, 'r'), tmp = path + ".tmp";
  if (ok) {
    PFile f(tmp, true, st, PST_BYTES);
    GHeader h{};
    std::memcpy(h.magic, "VEPCGL1", 8);
    h.n = n; h.pages = first + (int)pages.size(); h.buf = x.buf; h.pending = x.pending; h.cur_R = x.cur_R; h.pos0 = x.pos0;
    h.snap_bytes = snap_sz_ * 4; h.page_bytes = page_b;
    f.put(&h, sizeof h, false, pw_st_);
    f.align_w();
    f.put(psnap_h_, snap_sz_ * 4, false, pw_st_);
    ok = f.finish_w() && ::rename(tmp.c_str(), path.c_str()) == 0;
  }
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool Glm5::persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) {
  if (leader()) send_cmd(CMD_PERSIST_SEQ, {seq, snap_id, from, async ? 1 : 0}, n, entry);
  if (pw_.joinable()) pw_.join();
  // the pin depends only on the tables (the same on every rank); whether this rank can write is agreed at the end
  if (kv_.has(seq)) {
    kv_.pin(seq, true);
    pw_seq_ = seq;
  }
  pw_ok_ = false;
  pw_done_ = true;
  bool ok = !pdir_.empty() && snap_id >= 0 && snap_id < nsnap_ && kv_.has(seq) && n > from &&
            kv_.seq_pages(seq) >= (n + glm::KV_PG - 1) / glm::KV_PG;
  if (ok) {   // the snapshot now (its buffer may be reused); the pages stay pinned until persist_wait
    VE_CUDA(cudaMemcpyAsync(psnap_h_, snaps_ + (size_t)snap_id * snap_sz_, snap_sz_ * 4, cudaMemcpyDefault, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    const int first = from / glm::KV_PG, last = (n + glm::KV_PG - 1) / glm::KV_PG;
    const std::vector<int>& t = kv_.seq_table(seq);
    std::vector<int> pages(t.begin() + first, t.begin() + last);
    const SlotHost x = snap_sh_[snap_id];
    pw_done_ = false;
    auto body = [this, pages, first, entry, n, from, x] {
      pw_ok_ = persist_write(pages, first, entry, n, from == 0, x, pwst_);
      pw_done_ = true;
    };
    if (async) {
      pw_ = std::thread(body);
      return true;
    }
    body();
    ok = pw_ok_;
  }
  if (async) return true;   // persist_wait agrees
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  return persist_agree(ok);
}

bool Glm5::persist_wait() {
  if (leader()) send_cmd(CMD_PERSIST_WAIT, {}, 0);
  if (pw_.joinable()) pw_.join();
  const bool ok = pw_ok_;
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  pw_done_ = true;
  return persist_agree(ok);
}

// into the selected slot (its pages released first): fresh pages for the entry's positions, then its snapshot as
// snap_restore would (a step just ended at position n - 1)
bool Glm5::persist_load(int entry, const std::vector<int>& tokens) {
  if (leader()) send_cmd(CMD_PERSIST_LOAD, tokens, 0, entry);
  using pfile::PFile;
  const int n = (int)tokens.size();
  bool ok = !pdir_.empty() && n > 0 && n <= max_pos_;
  GHeader h{};
  const size_t PG = glm::KV_PG, lat_b = PG * glm::LAT * 2, kp_b = (PG / 4) * glm::ID * 2;
  const size_t page_b = (size_t)nm_ * (lat_b + kp_b);
  const int np = (n + (int)PG - 1) / (int)PG;
  if (ok) {
    PFile f(persist_path(entry, 'r'), false, pst_, PST_BYTES);
    f.get(&h, sizeof h, false, st_);
    f.align_r();
    ok = f.ok && !std::memcmp(h.magic, "VEPCGL1", 8) && h.n == n && h.pages >= np && h.snap_bytes == snap_sz_ * 4 &&
         h.page_bytes == page_b;
    if (ok) f.get(psnap_ld_, snap_sz_ * 4, false, st_);
    ok = ok && f.ok;
  }
  std::vector<char> dirty;
  kv_.map(slot_, -1, 0, false, dirty);   // the slot starts empty
  ok = persist_agree(ok);   // every rank takes pages (and eviction steps) only if every rank can read the entry
  if (ok) {
    try {
      kv_.reserve({{slot_, n, n}}, dirty);
    } catch (const std::exception& e) {
      VE_CHECK(false, "%s", e.what());
    }
    for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
    kv_upload(dirty);
    dirty.clear();
    PFile f(persist_path(entry, 'p'), false, pst_, PST_BYTES);
    const std::vector<int> t = kv_.table(slot_);
    for (int i = 0; f.ok && i < np; i++) {
      for (int l = 0; l < nm_; l++) f.get(lat_ + ((size_t)l * kv_pages_ + t[i]) * PG * glm::LAT, lat_b, true, st_);
      for (int l = 0; l < nm_; l++) f.get(kpool_ + ((size_t)l * kv_pages_ + t[i]) * (PG / 4) * glm::ID, kp_b, true, st_);
    }
    ok = f.ok;
  }
  ok = persist_agree(ok);
  if (ok) {
    SlotHost x;
    x.buf = h.buf; x.pending = h.pending; x.cur_R = h.cur_R; x.pos0 = h.pos0;
    snap_apply(psnap_ld_, x, n - 1);
  } else {
    kv_.map(slot_, -1, 0, false, dirty);   // its pages go back (every rank alike)
  }
  kv_upload(dirty);
  VE_CUDA(cudaStreamSynchronize(st_));
  return ok;
}

void Glm5::persist_drop(int entry) {
  if (leader()) send_cmd(CMD_PERSIST_DROP, {}, 0, entry);
  if (pdir_.empty()) return;
  ::unlink(persist_path(entry, 'p').c_str());
  ::unlink(persist_path(entry, 'r').c_str());
}

namespace {
struct Cmd {
  int op, n, pos0, a;
  float temp, top_p;
  int top_k, pad;
  unsigned long long seed;
};
}  // namespace

// the next prefill step's image rows (both ranks: the follower gets the embeddings over the host channel)
void Glm5::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_IMG, rows, 0, (int)rows.size());
    comm_->send_host(emb, rows.size() * D * 2);
  }
  stage_images_local(rows, emb);
}

void Glm5::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  VE_CHECK((int)rows.size() <= pf_max_, "stage_images: %zu rows (max %d)", rows.size(), pf_max_);
  if (rows.empty()) return;
  VE_CUDA(cudaMemcpyAsync(img_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_stage_, emb, rows.size() * D * 2, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaStreamSynchronize(st_));   // emb is the caller's host buffer
  n_img_ = (int)rows.size();
}

void Glm5::send_cmd(int op, const std::vector<int>& tokens, int pos0, int a, float temp, int top_k, float top_p,
                    unsigned long long seed) {
  Cmd c{op, (int)tokens.size(), pos0, a, temp, top_p, top_k, 0, seed};
  comm_->send_host(&c, sizeof c);
  if (c.n) comm_->send_host(tokens.data(), (size_t)c.n * 4);
}

// VE_CMD_TRACE: per command type, the follower's wait for the command and its time in the handler (stderr at exit)
namespace {
struct CmdTrace {
  bool on = std::getenv("VE_CMD_TRACE") != nullptr;
  double wait[64] = {}, run[64] = {};
  int n[64] = {};
  static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  ~CmdTrace() {
    if (!on) return;
    for (int i = 0; i < 64; i++)
      if (n[i]) std::fprintf(stderr, "[cmd] op %2d x%6d: wait %8.1f us, handler %8.1f us (mean)\n", i, n[i], wait[i] / n[i], run[i] / n[i]);
  }
};
}

void Glm5::serve_follower() {
  VE_CHECK(tp_ > 1 && rank_ == 1, "serve_follower: only tp rank 1 follows");
  std::vector<int> tok, out(MAX_STEP);
  static CmdTrace ct;
  for (;;) {
    Cmd c;
    const double t0 = ct.on ? CmdTrace::now() : 0;
    comm_->recv_host(&c, sizeof c);
    tok.resize(c.n);
    if (c.n) comm_->recv_host(tok.data(), (size_t)c.n * 4);
    const double t1 = ct.on ? CmdTrace::now() : 0;
    struct Done { CmdTrace& ct; int op; double t0, t1; ~Done() { if (ct.on && op >= 0 && op < 64) { ct.wait[op] += t1 - t0; ct.run[op] += CmdTrace::now() - t1; ct.n[op]++; } } } done{ct, c.op, t0, t1};
    switch (c.op) {
      case CMD_STEP: step(tok, c.pos0); break;
      case CMD_ACCEPT: accept(c.a); break;
      case CMD_IMG: {
        std::vector<uint16_t> e((size_t)c.a * D);
        comm_->recv_host(e.data(), e.size() * 2);
        stage_images_local(tok, e.data());
        break;
      }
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
      case CMD_RESET: reset(); break;
      case CMD_SNAP_SAVE: snap_save(c.a); break;
      case CMD_SNAP_RESTORE: snap_restore(c.a, c.pos0); break;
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
      case CMD_PERSIST_SEQ: persist_seq(tok[0], tok[1], c.a, tok[2], c.pos0, tok[3] != 0); break;
      case CMD_PERSIST_WAIT: persist_wait(); break;
      case CMD_PERSIST_LOAD: persist_load(c.a, tok); break;
      case CMD_PERSIST_DROP: persist_drop(c.a); break;
      case CMD_STEER: steer_.set_slot(c.a, c.temp); break;
      case CMD_STEER_LOAD: {
        std::vector<uint8_t> raw(c.a);
        if (c.a > 0) comm_->recv_host(raw.data(), raw.size());
        if (steer_.load_bytes(raw.data(), raw.size(), st_)) clear_graphs();
        break;
      }
      case CMD_STEER_CAP: steer_.enable_capture(c.a != 0); break;
      case CMD_SLOT: select_slot(c.a); break;
      case CMD_DUMP: dump_logits(c.a); break;
      case CMD_MTP: {
        const ops::RowSample rs{c.temp, c.top_k, c.top_p, 0, c.seed};
        mtp_run(tok, c.pos0, c.a & 1, c.a >> 1, c.temp > 0.f ? &rs : nullptr);
        break;
      }
      case CMD_MTP_ARGMAX: mtp_argmax_all(c.a, out.data()); break;
      case CMD_DF_DRAFT: { int d[Model::MAX_R]; float cf[Model::MAX_R]; block_draft(c.a, c.pos0, d, cf); break; }
      case CMD_DF_ABSORB: block_absorb(c.a); break;
      case CMD_DF_VERIFY: {
        std::vector<int> picks(c.a);
        int d[Model::MAX_R], nd = 0;
        float cf[Model::MAX_R];
        const ops::RowSample rs{c.temp, c.top_k, c.top_p, 0, c.seed};
        block_verify(tok, c.pos0, picks.data(), d, cf, &nd, c.temp > 0.f ? &rs : nullptr);
        break;
      }
      case CMD_CAND_MAIN: { std::vector<float> v; std::vector<int> id; cand_main(c.a, c.top_k, v, id); break; }
      case CMD_CAND_MTP: { std::vector<float> v; std::vector<int> id; cand_mtp(c.top_k, v, id); break; }
      case CMD_MTP_DRAW: mtp_draw(c.temp, c.top_k, c.top_p, c.seed, c.pos0); break;
      case CMD_MTP_CANDS: { std::vector<float> v; std::vector<int> id; mtp_run_cands(tok, c.pos0, c.a & 1, c.top_k, v, id); break; }
      case CMD_SAMPLE: sample_all(c.a, c.temp, c.top_k, c.top_p, c.seed, out.data()); break;
      case CMD_ACCEPT_MULTI: accept_multi(tok); break;
      case CMD_SAMPLE_MULTI: {
        std::vector<ops::RowSample> rs(c.a);
        std::memcpy(rs.data(), tok.data(), rs.size() * sizeof(ops::RowSample));
        sample_rows_multi(c.a, rs, out.data());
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
        std::vector<int> pk(Model::MAX_ROWS), acc;
        std::vector<int> dr(Dflash2::NBMAX * (Dflash2::B - 1));
        std::vector<float> cf(dr.size());
        std::vector<ops::RowSample> rsv;
        if (c.a) {   // sampled: the rows' sampling rules follow the tokens
          rsv.resize((tok.size() - at) * 4 / sizeof(ops::RowSample));
          std::memcpy(rsv.data(), tok.data() + at, rsv.size() * sizeof(ops::RowSample));
        }
        block_verify_multi(segs, pk.data(), acc, dr.data(), cf.data(), c.a ? &rsv : nullptr);
        break;
      }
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
      case CMD_MTP_MULTI: {
        const int nseg = tok[0];
        std::vector<MtpSeg> segs(nseg);
        size_t at = 1 + 5 * (size_t)nseg;
        for (int g = 0; g < nseg; g++) {
          const int* f = tok.data() + 1 + 5 * g;
          segs[g].slot = f[0]; segs[g].pos0 = f[1]; segs[g].src_main = f[3] != 0; segs[g].h_row0 = f[4];
          segs[g].tokens.assign(tok.begin() + at, tok.begin() + at + f[2]);
          at += f[2];
        }
        std::vector<int> d; std::vector<float> cf;
        mtp_run_multi(segs, d, cf);
        break;
      }
      case CMD_STOP:
        if (pw_.joinable()) pw_.join();
        VE_CUDA(cudaStreamSynchronize(st_));
        return;
      default: VE_CHECK(false, "follower: unknown command %d", c.op);
    }
  }
}

void Glm5::stop_follower() {
  if (pw_.joinable()) pw_.join();
  if (leader()) send_cmd(CMD_STOP, {}, 0);
}

}  // namespace ve
