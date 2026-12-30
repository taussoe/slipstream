#include "models/qwen35.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/gdn.cuh"
#include "kernels/ops.cuh"
#include "kernels/pdl.cuh"
#include "kernels/qwen4exp_ops.cuh"
#include "kernels/qwen35_ops.cuh"
#include "models/pfile.cuh"
#include "comm/comm.h"
#include "comm/comm_dev.cuh"

namespace ve {

static const std::string P = "model.language_model.";
constexpr int MR = STEP_MR;   // step row arrays (kernels/seq.cuh) are sized for the largest model chunk
static_assert(Qwen35::MAX_ROWS <= STEP_MR, "step row arrays");
constexpr int IN_INTS = STEP_ROW_ARRAYS * MR + 2 * CTL_INTS;
constexpr int IN_CTL = STEP_ROW_ARRAYS * MR;
// bumped whenever the sequence of kernels / collectives of a step changes (checked between the ranks at start)
constexpr int PROTO_VERSION = 5;   // 4: paged KV pool (KV_PG=512, CMD_SEQ_*), async persist_seq (CMD_PERSIST_SEQ/WAIT), 5: CMD_STEER*

static int pad_dec(int n) {
  if (n <= Qwen35::MAX_R) return n;
  for (int r : {20, 24, 28, 32})
    if (n <= r) return r;
  return n;
}

static __global__ void q35_tap_copy(const float* __restrict__ h, int R, int D, int slot, int taps_cap, bool is_dec,
                                    const int* __restrict__ pend, const int* __restrict__ pos, __nv_bfloat16* __restrict__ taps) {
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

static int pad_rows(int n) {
  if (n <= Qwen35::MAX_R) return n;
  for (int r : {64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096})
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

Qwen35::Qwen35(const std::string& dir, double arena_gb, Comm* comm)
    : arena_((size_t)(arena_gb * 1e9)), vb_(dir, arena_, loader_, {}), comm_(comm) {
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  const Json& c = vb_.config();
  // ---- dimensions: everything from the config; what the kernels fix is checked here (a new model size fails loudly)
  D_ = (int)c["hidden_size"].as_int();
  L_ = (int)c["num_hidden_layers"].as_int();
  if (c.has("num_hidden_layers_converted")) L_ = std::min(L_, (int)c["num_hidden_layers_converted"].as_int());
  if (const char* lim = std::getenv("VE_LAYERS")) {
    L_ = std::min(L_, std::atoi(lim));
    std::fprintf(stderr, "[qwen35] VE_LAYERS=%d (debug: truncated model)\n", L_);
  }
  vocab_ = (int)c["vocab_size"].as_int();
  inter_ = (int)c["intermediate_size"].as_int();
  eps_ = (float)c["rms_norm_eps"].as_double();
  theta_ = (float)c["rope_parameters"]["rope_theta"].as_double();
  const int nk = (int)c["linear_num_key_heads"].as_int(), nv = (int)c["linear_num_value_heads"].as_int();
  const int nh = (int)c["num_attention_heads"].as_int(), nkv = (int)c["num_key_value_heads"].as_int();
  VE_CHECK(c["linear_key_head_dim"].as_int() == q4::GDN_HD && c["linear_value_head_dim"].as_int() == q4::GDN_HD,
           "GDN head dims must be %d", q4::GDN_HD);
  VE_CHECK(c["linear_conv_kernel_dim"].as_int() == 4, "GDN conv kernel must be 4");
  VE_CHECK(c["head_dim"].as_int() == q35::ATT_HD, "attention head dim must be %d", q35::ATT_HD);
  VE_CHECK(std::lround(c["rope_parameters"]["partial_rotary_factor"].as_double() * q35::ATT_HD) == q4::ROPE,
           "rotary dims must be %d", q4::ROPE);
  if (c["rope_parameters"].has("mrope_section")) {
    const Json& ms = c["rope_parameters"]["mrope_section"];
    VE_CHECK(ms[0].as_int() == 11 && ms[1].as_int() == 11 && ms[2].as_int() == 10, "mrope sections must be [11, 11, 10]");
  }
  VE_CHECK(nh % nkv == 0 && nh / nkv <= q35::ATT_Q, "GQA group %d / %d", nh, nkv);
  VE_CHECK(D_ % 256 == 0 && (D_ == 2560 || D_ == 3072 || D_ == 4096 || D_ == 5120 || D_ == 6144 || D_ == 8192),
           "hidden size %d: add its add_norm instantiation", D_);
  if (vb_.index().has("tp")) { tp_ = (int)vb_.index()["tp"]["size"].as_int(); rank_ = (int)vb_.index()["tp"]["rank"].as_int(); }
  VE_CHECK(tp_ == 1 || (tp_ == 2 && comm_ && comm_->rank() == rank_), "weights are tp=%d rank %d but comm does not match", tp_, rank_);
  VE_CHECK(tp_ == 1 || (size_t)MAX_ROWS * D_ * 4 <= comm_->slot_bytes(), "comm slot %zu B < %d rows x %d", comm_->slot_bytes(),
           MAX_ROWS, D_);
  inter_ /= tp_;
  gdn_nk_ = nk / tp_; gdn_nv_ = nv / tp_; qh_ = nh / tp_; kvh_ = nkv / tp_;
  gdn_z_ = (2 * gdn_nk_ + gdn_nv_) * q4::GDN_HD; gdn_a_ = gdn_z_ + gdn_nv_ * q4::GDN_HD; gdn_b_ = gdn_a_ + gdn_nv_; gdn_all_ = gdn_b_ + gdn_nv_;
  if (const char* e = std::getenv("VE_MAX_ROWS")) mr_ = std::min(MAX_ROWS, std::atoi(e));
  VE_CHECK(mr_ >= 64 && mr_ % 64 == 0, "VE_MAX_ROWS=%d", mr_);

  int ng = 0, nq = 0;
  auto mx8 = [&](const std::string& name) {   // MXFP8 prefill copy if the converter wrote it
    Mx8Matrix m;
    if (!vb_.has(name + ".mx8")) return m;
    const VTensor& t = vb_.get(name + ".mx8");
    m.w = vb_.dev<uint8_t>(name + ".mx8"); m.s = vb_.dev<uint8_t>(name + ".mx8s");
    m.n = (int)t.shape[0]; m.k = (int)t.shape[1];
    return m;
  };
  auto load_layer = [&](const std::string& p, bool gdn) {
    Layer y{};
    y.gdn = gdn;
    y.gi = gdn ? ng++ : -1;
    y.qi = gdn ? -1 : nq++;
    y.in_norm = vb_.dev<float>(p + "input_layernorm.weight");
    y.post_norm = vb_.dev<float>(p + "post_attention_layernorm.weight");
    if (gdn) {
      const std::string a = p + "linear_attn.";
      y.in_all = vb_.fp4(a + "in_proj_all"); y.out = vb_.fp4(a + "out_proj.weight");
      y.in_all8 = mx8(a + "in_proj_all"); y.out8 = mx8(a + "out_proj.weight");
      VE_CHECK(y.in_all.n == (gdn_all_ + 15) / 16 * 16, "%s in_proj_all rows %d (expected %d)", a.c_str(), y.in_all.n, gdn_all_);
      y.conv = vb_.dev<float>(a + "conv1d.weight"); y.A_log = vb_.dev<float>(a + "A_log");
      y.dt_bias = vb_.dev<float>(a + "dt_bias"); y.gnorm = vb_.dev<float>(a + "norm.weight");
    } else {
      const std::string a = p + "self_attn.";
      y.q = vb_.fp4(a + "q_proj.weight"); y.k = vb_.fp4(a + "k_proj.weight");
      y.v = vb_.fp4(a + "v_proj.weight"); y.o = vb_.fp4(a + "o_proj.weight");
      y.q8 = mx8(a + "q_proj.weight"); y.k8 = mx8(a + "k_proj.weight");
      y.v8 = mx8(a + "v_proj.weight"); y.o8 = mx8(a + "o_proj.weight");
      VE_CHECK(y.q.n == qh_ * 2 * q35::ATT_HD && y.k.n == kvh_ * q35::ATT_HD, "%s q/k rows %d / %d", a.c_str(), y.q.n, y.k.n);
      y.q_norm = vb_.dev<float>(a + "q_norm.weight"); y.k_norm = vb_.dev<float>(a + "k_norm.weight");
    }
    y.gate_up = vb_.fp4(p + "mlp.gate_up");
    y.down = vb_.fp4(p + "mlp.down_proj.weight");
    y.gate_up8 = mx8(p + "mlp.gate_up"); y.down8 = mx8(p + "mlp.down_proj.weight");
    VE_CHECK(y.gate_up.n == 2 * inter_ && y.down.k == inter_, "%s MLP %d / %d (intermediate %d)", p.c_str(), y.gate_up.n, y.down.k,
             inter_);
    return y;
  };
  for (int l = 0; l < L_; l++)
    layers_.push_back(load_layer(P + "layers." + std::to_string(l) + ".", c["layer_types"][l].as_str() == "linear_attention"));
  has_mtp_ = vb_.has("mtp.fc.weight") && !std::getenv("VE_NO_MTP");
  if (has_mtp_) {   // MTP: an attention decoder layer with its own KV cache (qi = number of main attention layers)
    mtp_layer_ = load_layer("mtp.layers.0.", false);
    mtp_fc_ = vb_.fp4("mtp.fc.weight");
    mtp_fc8_ = mx8("mtp.fc.weight");
    mtp_wE_ = vb_.dev<float>("mtp.pre_fc_norm_embedding.weight");
    mtp_wH_ = vb_.dev<float>("mtp.pre_fc_norm_hidden.weight");
    mtp_norm_ = vb_.dev<float>("mtp.norm.weight");
    if (const char* e = std::getenv("VE_MTP_HIDDEN")) mtp_post_ = std::string(e) != "pre";
  }
  final_norm_ = vb_.dev<float>(P + "norm.weight");
  lm_head_ = vb_.fp4("lm_head.weight");
  vocab_local_ = lm_head_.n;
  vocab_off_ = rank_ * vocab_local_;
  embed_ = vb_.dev<__nv_bfloat16>(P + "embed_tokens.weight");

  // ---- per-sequence state, [slot][...] (+ the pad slot of batched decode steps)
  const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qh_, kvh_};
  const int TOKF = dm.tok_floats();
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::atoi(e);
  VE_CHECK(nslots_ >= 1 && nslots_ <= MAX_SEQ_SLOTS, "VE_SLOTS must be 1..%d", MAX_SEQ_SLOTS);
  const size_t nal = nslots_ + 1;
  sh_.assign(nal, SlotHost{});
  rope_grids_.assign(nal, {});
  sl_S_ = (size_t)ng * gdn_nv_ * q4::GDN_HD * q4::GDN_HD;
  sl_ring_ = (size_t)ng * q4::CONV_RING * dm.conv();
  sl_tok_ = (size_t)ng * 2 * MAX_R * TOKF;
  sl_tab_ = (size_t)ng * 2 * MAX_R;
  gdn_S_ = static_cast<float*>(dalloc(arena_, nal * sl_S_ * 4));
  gdn_conv_ring_ = static_cast<float*>(dalloc(arena_, nal * sl_ring_ * 4));
  gdn_tok_ = static_cast<float*>(dalloc(arena_, nal * sl_tok_ * 4));
  gdn_tok_pf_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * TOKF * 4));
  auto token_table = [&](const float* base0, size_t n) {
    std::vector<GdnToken> t(n);
    for (size_t i = 0; i < n; i++) {
      const float* base = base0 + i * TOKF;
      t[i].q = base; t[i].k = base + gdn_nk_ * q4::GDN_HD; t[i].v = base + 2 * gdn_nk_ * q4::GDN_HD;
      t[i].g = t[i].v + gdn_nv_ * q4::GDN_HD; t[i].beta = t[i].g + gdn_nv_;
    }
    auto* d = static_cast<GdnToken*>(arena_.alloc(n * sizeof(GdnToken)));
    VE_CUDA(cudaMemcpy(d, t.data(), n * sizeof(GdnToken), cudaMemcpyHostToDevice));
    return d;
  };
  gdn_tables_pf_ = token_table(gdn_tok_pf_, mr_);
  gdn_tables_ = token_table(gdn_tok_, nal * sl_tab_);
  {
    float inv[32];   // float(1 / theta^(2j / 64)) computed in double, as the reference builds it
    for (int j = 0; j < 32; j++) inv[j] = (float)(1.0 / std::pow((double)theta_, 2.0 * j / 64.0));
    rope_inv_freq_ = static_cast<float*>(dalloc(arena_, sizeof inv));
    VE_CUDA(cudaMemcpy(rope_inv_freq_, inv, sizeof inv, cudaMemcpyHostToDevice));
  }
  att_part_ = static_cast<float*>(dalloc(arena_, (size_t)q35::ATT_PART_ROWS * qh_ * q35::ATT_PART * 4));
  VE_CUDA(cudaFuncSetAttribute(q35::attn_part, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)q35::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(q35::attn_prefill_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)q35::PF_SMEM));
  if (const char* e = std::getenv("VE_ATT_TC")) att_tc_ = std::atoi(e) != 0;
  att_tc_ = att_tc_ && q35::PF_Q % (qh_ / kvh_) == 0;

  // ---- scratch (prefill chunks of mr_ rows)
  const size_t FW = std::max({(size_t)gdn_all_, (size_t)qh_ * 2 * q35::ATT_HD, (size_t)2 * inter_, (size_t)D_});
  const size_t TW = std::max({(size_t)gdn_nv_ * q4::GDN_HD, (size_t)qh_ * q35::ATT_HD, (size_t)inter_, (size_t)2 * D_});
  h_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4));
  f_a = static_cast<float*>(dalloc(arena_, (size_t)mr_ * FW * 4));
  f_b = static_cast<float*>(dalloc(arena_, (size_t)mr_ * kvh_ * q35::ATT_HD * 4));   // k
  f_c = static_cast<float*>(dalloc(arena_, (size_t)mr_ * std::max(gdn_nv_ * q4::GDN_HD, qh_ * q35::ATT_HD) * 4));
  // f_d: prepped q (and the summed block outputs in trace mode); y_: block outputs (and the attention gates before
  // o_proj overwrites them)
  const size_t YW = std::max((size_t)D_, (size_t)qh_ * q35::ATT_HD);
  f_d = static_cast<float*>(dalloc(arena_, (size_t)mr_ * YW * 4));
  y_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * YW * 4));
  x16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * D_ * 2));
  t16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * TW * 2));
  ve::l2::pin_stream(st_, h_, 16ull << 20, "qwen35");
  x16_last_ = static_cast<__half*>(dalloc(arena_, (size_t)D_ * 2));
  logits_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * vocab_local_ * 4));
  argmax_dev_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4));
  pick_pos_dev_ = static_cast<int*>(dalloc(arena_, 4));
  cand_local_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4 + 4096));
  cand_remote_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4 + 4096));
  rs_dev_ = static_cast<ops::RowSample*>(dalloc(arena_, MAX_DEC * sizeof(ops::RowSample)));
  in_dev_ = static_cast<int*>(dalloc(arena_, IN_INTS * 4));
  pend_ = in_dev_ + IN_CTL + CTL_PEND;
  VE_CUDA(cudaMallocHost(&in_host_, IN_INTS * 4));
  std::fill(in_host_, in_host_ + IN_INTS, 0);
  {
    img_stage_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)mr_ * D_ * 2));
    img_rows_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4));
    if (rank_ == 0)
      if (const char* e = std::getenv("VE_VISION"); e && *e) {
        std::string vdir(e);
        if (vdir.size() >= 2 && vdir[0] == '~' && vdir[1] == '/') {
          if (const char* home = std::getenv("HOME")) vdir = std::string(home) + vdir.substr(1);
        }
        const char* mt = std::getenv("VE_VISION_MAX_TOKENS");
        vis_ = std::make_unique<VisionTower>(vdir, arena_, loader_, mt ? std::atoi(mt) : 8000);
        VE_CHECK(vis_->out_dim() == D_, "VE_VISION: embedding width %d, the model's is %d", vis_->out_dim(), D_);
      }
  }
  if (has_mtp_) {
    h_mtp_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4));
    mtp_in_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4));
    if (mtp_post_) {
      h_post_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4));
      hmtp_post_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * D_ * 4));
    }
    mtp_chain_ = static_cast<float*>(dalloc(arena_, nal * D_ * 4));
    xcat16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * 2 * D_ * 2));
    x16_lastm_ = static_cast<__half*>(dalloc(arena_, (size_t)MAX_SEG * D_ * 2));
    mtp_logits_ = static_cast<float*>(dalloc(arena_, (size_t)vocab_local_ * 4));
    mtp_logits_m_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_SEG * vocab_local_ * 4));
    mtp_draft_dev_ = static_cast<int*>(dalloc(arena_, 8));
    mtp_dm_ = static_cast<int*>(dalloc(arena_, MAX_SEG * 4));
    mtp_cm_ = static_cast<float*>(dalloc(arena_, MAX_SEG * 4));
  }
  if (const char* e = std::getenv("VE_DFLASH"); e && *e) {
    std::string ddir(e);
    if (ddir.size() >= 2 && ddir[0] == '~' && ddir[1] == '/') {
      if (const char* home = std::getenv("HOME")) ddir = std::string(home) + ddir.substr(1);
    }
    df_ = std::make_unique<Dflash2>(ddir, "", embed_, vocab_, nslots_, arena_, loader_, st_, rank_, tp_, comm_, lm_head_,
                                    1.f, 0.f, true);
    VE_CHECK(df_->hidden_size() == D_, "VE_DFLASH hidden_size %d != model D %d", df_->hidden_size(), D_);
    taps_cap_ = std::max(Dflash2::ABSORB_MAX, MAX_DEC);
    taps_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)taps_cap_ * Dflash2::NTAP * D_ * 2));
  }
  kv_.pool = true;
  if (const char* e = std::getenv("VE_PREFIX_POOL")) kv_.pool = std::atoi(e) != 0;
  nsnap_ = kv_.pool ? 6 * nslots_ : 2 * nslots_;
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::atoi(e);
  snap_sz_ = sl_S_ + sl_ring_ + sl_tok_ + (size_t)vocab_local_ + D_ + (df_ ? df_->ctx_bytes() / 4 : 0);
  if (nsnap_ > 0) snaps_ = static_cast<float*>(dalloc(arena_, (size_t)nsnap_ * snap_sz_ * 4));
  snap_host_.assign(nsnap_, SnapHost{});
  if (std::getenv("VE_NO_GRAPHS")) use_graphs_ = false;
  if (const char* e = std::getenv("VE_PREFILL_FP8")) prefill_fp8_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_AR16")) ar16_ = std::atoi(e) != 0;
  if (!layers_[0].gate_up8.n) prefill_fp8_ = false;   // weights without MXFP8 copies
  if (prefill_fp8_) {
    const size_t KX = std::max({(size_t)D_ * (has_mtp_ ? 2 : 1), (size_t)gdn_nv_ * q4::GDN_HD, (size_t)qh_ * q35::ATT_HD,
                                (size_t)inter_});
    xq8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * KX));
    xs8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * KX / 32));
    VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  }
  if (tp_ > 1) {   // both ranks must issue the same kernels and collectives
    char fp[220] = {}, peer[220] = {};
    std::snprintf(fp, sizeof fp, "qwen35 proto %d slots %d mr %d layers %d mtp %d/%d df %d att_tc %d fp8 %d ar16 %d pool %d snaps %d",
                  PROTO_VERSION, nslots_, mr_, L_, (int)has_mtp_, (int)mtp_post_, (int)(df_ != nullptr), (int)att_tc_,
                  (int)prefill_fp8_, (int)ar16_, (int)kv_.pool, nsnap_);
    if (rank_ == 0) { comm_->send_host(fp, sizeof fp); comm_->recv_host(peer, sizeof peer); }
    else { comm_->recv_host(peer, sizeof peer); comm_->send_host(fp, sizeof fp); }
    VE_CHECK(!std::strcmp(fp, peer), "rank mismatch (rebuild both nodes / same VE_* modes): this rank '%s', peer '%s'", fp, peer);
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
  nq_tot_ = nq + (has_mtp_ ? 1 : 0);
  persist_init(dir);
  size_context(nq_tot_);
  std::fprintf(stderr, "[qwen35] %d layers (%d GDN, %d attention%s), D %d, MLP %d/rank, tp %d, arena %.2f GB used / %.2f GB reserved\n",
               L_, ng, nq, has_mtp_ ? " + MTP" : "", D_, inter_, tp_, arena_.used() / 1e9, arena_.reserved() / 1e9);
}

Qwen35::~Qwen35() {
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

// Paged KV pool: [layer][page][KV_PG][kvh][256] f16, dynamically shared across active slots and parked prefix sequences.
// Sized from remaining arena capacity and MemAvailable less VE_MEM_RESERVE_GB (default 4); two ranks take the smaller pool.
void Qwen35::size_context(int nq) {
  const Json& c = vb_.config();
  const int native = c.has("max_position_embeddings") ? (int)c["max_position_embeddings"].as_int() : 32768;
  int want = native;
  if (const char* e = std::getenv("VE_MAX_POS"); e && *e) want = std::min(native, std::atoi(e));
  want = std::max(q35::KV_PG, (want / q35::KV_PG) * q35::KV_PG);
  if (const char* e = std::getenv("VE_KV_QUANT"); e && (std::strcmp(e, "fp8") == 0 || std::strcmp(e, "1") == 0))
    kv_fp8_ = true;
  const size_t nal = (size_t)nslots_ + 1;
  const size_t E = (size_t)kvh_ * q35::ATT_HD;
  kv_ps_ = (size_t)q35::KV_PG * E;
  kv_sc_ps_ = (size_t)q35::KV_PG * (size_t)kvh_;
  const size_t elem_b = kv_fp8_ ? 1 : sizeof(__half);
  const size_t sc_pg_b = kv_fp8_ ? kv_sc_ps_ * sizeof(__half) : 0;
  const size_t page_b = (size_t)nq * 2 * (kv_ps_ * elem_b + sc_pg_b);
  const size_t fixed = nal * ((size_t)want / q35::KV_PG) * 4 + (64ull << 20);
  const char* r = std::getenv("VE_MEM_RESERVE_GB");
  const double reserve = (r ? std::atof(r) : 4.0) * 1e9;
  const size_t arena_room = arena_.cap() > arena_.reserved() ? arena_.cap() - arena_.reserved() : 0;
  const size_t avail = mem_available();
  const double mem_room = avail ? (double)avail - reserve : 1e30;
  const double room = std::min((double)arena_room, mem_room);
  long long pages = room > (double)fixed ? (long long)((room - (double)fixed) / (double)page_b) : 0;
  if (const char* e = std::getenv("VE_KV_TOKENS"); e && *e) {
    const long long req = (std::atoll(e) + q35::KV_PG - 1) / q35::KV_PG;
    pages = std::min(pages, req);
  }
  if (tp_ > 1) {
    long long peer = 0;
    if (rank_ == 0) { comm_->send_host(&pages, sizeof pages); comm_->recv_host(&peer, sizeof peer); }
    else { comm_->recv_host(&peer, sizeof peer); comm_->send_host(&pages, sizeof pages); }
    pages = std::min(pages, peer);
  }
  const long long mp = std::min<long long>(want, pages * (long long)q35::KV_PG);
  VE_CHECK(mp >= 4096 && pages >= 8, "KV pool of %lld pages (%lld tokens): %.1f GB room; lower VE_SLOTS or raise VE_ARENA_GB",
           pages, pages * (long long)q35::KV_PG, room / 1e9);
  max_pos_ = (int)mp;
  kv_pages_ = (int)pages;
  kv_maxpg_ = (max_pos_ + q35::KV_PG - 1) / q35::KV_PG;
  kv_pt_dev_ = static_cast<int*>(dalloc(arena_, nal * kv_maxpg_ * 4));
  VE_CUDA(cudaMallocHost(&kv_pt_host_, nal * kv_maxpg_ * 4));
  std::memset(kv_pt_host_, 0, nal * kv_maxpg_ * 4);
  kv_ls_ = (size_t)kv_pages_ * kv_ps_;
  kv_sc_ls_ = (size_t)kv_pages_ * kv_sc_ps_;
  if (kv_fp8_) {
    const size_t kv_b = (size_t)nq * kv_ls_;
    const size_t sc_b = (size_t)nq * kv_sc_ls_ * sizeof(__half);
    kv_sink_ls_ = nal * (size_t)q35::KV_SINK_N * E;
    const size_t sink_b = (size_t)nq * kv_sink_ls_ * sizeof(__half);
    uint8_t* base = static_cast<uint8_t*>(arena_.alloc(2 * kv_b + 2 * sc_b + 2 * sink_b));
    kcache8_ = base;
    vcache8_ = base + kv_b;
    kscale_ = reinterpret_cast<__half*>(base + 2 * kv_b);
    vscale_ = reinterpret_cast<__half*>(base + 2 * kv_b + sc_b);
    ksink_ = reinterpret_cast<__half*>(base + 2 * kv_b + 2 * sc_b);
    vsink_ = reinterpret_cast<__half*>(base + 2 * kv_b + 2 * sc_b + sink_b);
    att_tc_ = false;
  } else {
    const size_t kv_b = (size_t)nq * kv_ls_ * sizeof(__half);
    uint8_t* base = static_cast<uint8_t*>(arena_.alloc(2 * kv_b));
    kcache_ = reinterpret_cast<__half*>(base);
    vcache_ = reinterpret_cast<__half*>(base + kv_b);
  }
  kv_.init(kv_pages_, (int)nal, q35::KV_PG);
  std::fprintf(stderr, "[qwen35] KV pool %d pages = %lld tokens (%.2f GB, %s), window %d positions (native %d), pool=%d\n",
               kv_pages_, (long long)kv_pages_ * q35::KV_PG, (double)kv_pages_ * page_b / 1e9, kv_fp8_ ? "fp8" : "fp16",
               max_pos_, native, (int)kv_.pool);
}

void Qwen35::kv_reserve(const std::vector<KvPages::Need>& need) {
  std::vector<char> dirty;
  try {
    kv_.reserve(need, dirty);
  } catch (const std::exception& e) {
    VE_CHECK(false, "%s", e.what());
  }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_upload(dirty);
}

void Qwen35::kv_upload(const std::vector<char>& dirty) {
  for (int s = 0; s < (int)dirty.size(); s++) {
    if (!dirty[s]) continue;
    int* row = kv_pt_host_ + (size_t)s * kv_maxpg_;
    const auto& v = kv_.table(s);
    for (int i = 0; i < kv_maxpg_; i++) row[i] = i < (int)v.size() ? v[i] : 0;
    VE_CUDA(cudaMemcpyAsync(kv_pt_dev_ + (size_t)s * kv_maxpg_, row, (size_t)kv_maxpg_ * 4, cudaMemcpyHostToDevice, st_));
  }
}

void Qwen35::kv_copy(const std::vector<KvPages::Copy>& cp) {
  if (kv_fp8_) {
    const size_t bytes = kv_ps_;
    const size_t sc_b = kv_sc_ps_ * sizeof(__half);
    for (const auto& c : cp)
      for (int q = 0; q < nq_tot_; q++) {
        uint8_t* kc = kcache8_ + (size_t)q * kv_ls_;
        uint8_t* vc = vcache8_ + (size_t)q * kv_ls_;
        __half* ks = kscale_ + (size_t)q * kv_sc_ls_;
        __half* vs = vscale_ + (size_t)q * kv_sc_ls_;
        VE_CUDA(cudaMemcpyAsync(kc + (size_t)c.dst * kv_ps_, kc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(vc + (size_t)c.dst * kv_ps_, vc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(ks + (size_t)c.dst * kv_sc_ps_, ks + (size_t)c.src * kv_sc_ps_, sc_b, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(vs + (size_t)c.dst * kv_sc_ps_, vs + (size_t)c.src * kv_sc_ps_, sc_b, cudaMemcpyDeviceToDevice, st_));
      }
    return;
  }
  const size_t bytes = kv_ps_ * sizeof(__half);
  for (const auto& c : cp)
    for (int q = 0; q < nq_tot_; q++) {
      __half* kc = kcache_ + (size_t)q * kv_ls_;
      __half* vc = vcache_ + (size_t)q * kv_ls_;
      VE_CUDA(cudaMemcpyAsync(kc + (size_t)c.dst * kv_ps_, kc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(vc + (size_t)c.dst * kv_ps_, vc + (size_t)c.src * kv_ps_, bytes, cudaMemcpyDeviceToDevice, st_));
    }
}

void Qwen35::seq_park(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_PARK, {}, n, seq);
  std::vector<char> dirty;
  kv_.park(slot_, seq, n, dirty);
  kv_upload(dirty);
}

void Qwen35::seq_map(int seq, int n, bool move, int src_slot) {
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

void Qwen35::seq_cut(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_CUT, {}, n, seq);
  kv_.cut(seq, n);
}

void Qwen35::seq_order(const std::vector<std::pair<int, int>>& steps) {
  std::vector<int> flat;
  for (const auto& st : steps) { flat.push_back(st.first); flat.push_back(st.second); }
  if (leader()) send_cmd(CMD_SEQ_ORDER, flat, 0);
  kv_.set_order(steps);
}

std::vector<std::pair<int, int>> Qwen35::seq_evicted() {
  std::vector<std::pair<int, int>> r;
  r.swap(kv_evicted_);
  return r;
}

void Qwen35::seq_clear() {
  if (leader()) send_cmd(CMD_SEQ_CLEAR, {}, 0);
  std::vector<char> dirty;
  kv_.clear(dirty);
  kv_evicted_.clear();
  kv_upload(dirty);
}

int Qwen35::kv_resident(int slot) const {
  return slot >= 0 && slot <= nslots_ ? kv_.ext(slot) : 0;
}

// ------------------------------------------------------------------------------------------------
template <int R>
void Qwen35::set_attrs() {
  if (attrs_set_[R]) return;
  if constexpr (R <= DENSE_MAX) {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<R>()));
  } else {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  }
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
  if constexpr (R <= MAX_R)
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<MAX_SEG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<MAX_SEG>()));
  attrs_set_[R] = true;
}

template <int R>
void Qwen35::gemm(const Fp4Matrix& m, const __half* x, float* y) {
  if constexpr (R <= DENSE_MAX) {
    launch_pdl(fp4_gemm_dense<R>, dim3(m.n / 16), dim3(FP4_THREADS), fp4_smem<R>(), st_, m, x, y);
  } else {
    fp4_gemm_wide<<<dim3((R + 63) / 64, (m.n + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(m, x, R, y);
  }
}

template <int R>
void Qwen35::gemm_l(const Fp4Matrix& m, const Mx8Matrix& m8, const __half* x, float* y) {
  if (fast_pf(R) && m8.n) {
    const size_t n = (size_t)R * m8.k;
    fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
    fp8::gemm_wide2<<<dim3((R + 127) / 128, (m8.n + fp8::M2 * 16 - 1) / (fp8::M2 * 16)), 256, fp8::SMEM2, st_>>>(m8, xq8_, xs8_, R, y);
    return;
  }
  gemm<R>(m, x, y);
}

void Qwen35::emit(const std::string& name, const float* p, size_t n) {
  if (!trace) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  const int row = std::min(trace_row, std::max(cur_trace_R_ - 1, 0));
  trace(name, p + (size_t)row * n, n);
}

void Qwen35::fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens) {
  for (int r = 0; r < R; r++) {
    in_host_[r0 + r] = tokens[r];
    in_host_[MR + r0 + r] = pos0 + r;
    in_host_[2 * MR + r0 + r] = slot;
    in_host_[3 * MR + r0 + r] = pos0;
  }
  const std::vector<int>& g = rope_grids_[slot];
  int* ro = in_host_ + (ROW_RT + 1) * MR + r0;
  for (int k = 0; k < 3; k++) std::fill(ro + k * MR, ro + k * MR + R, 0);
  if (g.empty()) return;
  auto rope = [&](int p, int* o) {
    int shift = 0;
    for (size_t i = 0; i + 2 < g.size(); i += 3) {
      const int s = g[i], gh = g[i + 1], gw = g[i + 2], n = gh * gw;
      if (p < s) break;
      if (p < s + n) { o[0] = shift; o[1] = (p - s) / gw; o[2] = (p - s) % gw; return; }
      shift += std::max(gh, gw) - n;
    }
    o[0] = shift; o[1] = o[2] = 0;
  };
  for (int r = 0; r < R; r++) {
    int o[3];
    rope(pos0 + r, o);
    for (int k = 0; k < 3; k++) ro[k * MR + r] = o[k];
  }
}

void Qwen35::fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots, int pend) {
  int* c = in_host_ + IN_CTL;
  std::fill(c, c + 2 * CTL_INTS, 0);
  const int nseg = (int)first.size();
  VE_CHECK(nseg >= 1 && nseg <= MAX_CTL_SEG, "%d segments", nseg);
  c[CTL_PEND] = pend;
  c[CTL_NSEG] = nseg;
  c[CTL_NIMG] = n_img_;
  n_img_ = 0;
  for (int s = 0; s < nseg; s++) {
    const SlotHost& x = sh_[slots[s]];
    c[CTL_SFIRST + s] = first[s]; c[CTL_SLEN + s] = len[s]; c[CTL_SSLOT + s] = slots[s];
    c[CTL_SP + s] = x.gdn_pending; c[CTL_SBUF + s] = x.gdn_buf;
    c[CTL_SLOTBUF + slots[s]] = x.gdn_buf;
  }
  c[CTL_P] = c[CTL_SP]; c[CTL_BUF] = c[CTL_SBUF];
}

void Qwen35::stage_in(int R) {
  VE_CUDA(cudaMemcpy2DAsync(in_dev_, (size_t)MR * 4, in_host_, (size_t)MR * 4, (size_t)R * 4, STEP_ROW_ARRAYS,
                            cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(in_dev_ + IN_CTL, in_host_ + IN_CTL, 2 * CTL_INTS * 4, cudaMemcpyHostToDevice, st_));
}

// h += y_ (all-reduced over the ranks; norm only when h is fresh: no y) and xn = f16 RMSNorm(h) * (1 + norm)
template <int R>
void Qwen35::add_norm(float* h, const float* norm, __half* xn, const std::string& name) {
  CommFinish cf;
  const bool add = !name.empty();
  if (add && tp_ > 1) {
    const bool f16 = fast_pf(R) && ar16_;   // fast prefill: f16 partials on the wire
    if (f16) comm_->allreduce_post_f16(y_, (size_t)R * D_, st_);
    else comm_->allreduce_post(y_, (size_t)R * D_, st_);
    cf = comm_->finish_desc(f16);
  }
  const float* y = add ? y_ : nullptr;
  float* ys = (add && trace) ? f_d : nullptr;
  switch (D_ / 256) {
    case 10: q35::add_norm<10><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    case 12: q35::add_norm<12><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    case 16: q35::add_norm<16><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    case 20: q35::add_norm<20><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    case 24: q35::add_norm<24><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    case 32: q35::add_norm<32><<<R, 256, 0, st_>>>(h, y, cf, norm, xn, eps_, ys); break;
    default: VE_CHECK(false, "add_norm: D=%d", D_);
  }
  if (add) emit(name, ys, D_);
}

// token mixer (GDN or attention) of one layer on the normed rows x16_; output (a partial sum per rank) in y_
template <int R>
void Qwen35::mixer_block(const Layer& y, const int* pos, const int* ctl) {
  const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qh_, kvh_};
  if (y.gdn) {
    gemm_l<R>(y.in_all, y.in_all8, x16_, f_a);   // [R][gdn_all] = qkv | z | a | b
    const int TOKF = dm.tok_floats();
    float* ring = gdn_conv_ring_ + (size_t)y.gi * q4::CONV_RING * dm.conv();
    if constexpr (dec_rows(R)) {   // decode / verify: lazy commit, fresh rows kept per layer for the next step
      q4::gdn_prep_ctl<<<dim3(dm.conv() / 128 + 1, R), 128, 0, st_>>>(
          dm, ring, sl_ring_, f_a, gdn_all_, pos, y.conv, f_a + gdn_a_, f_a + gdn_b_, gdn_all_, y.A_log, y.dt_bias,
          gdn_tok_ + (size_t)y.gi * 2 * MAX_R * TOKF, sl_tok_, MAX_R, ctl);
      gdn_lazy_commit_ctl<<<dim3(gdn_nv_, GDN_SPLIT, R), GDN_THREADS, 0, st_>>>(
          gdn_S_ + (size_t)y.gi * gdn_nv_ * q4::GDN_HD * q4::GDN_HD, sl_S_, gdn_tables_ + (size_t)y.gi * 2 * MAX_R, sl_tab_, MAX_R,
          ctl, gdn_nv_, gdn_nv_ / gdn_nk_, f_c);
    } else {   // prefill: every row accepted, committed inside the layer
      q4::gdn_prep<<<dim3(dm.conv() / 128 + 1, R), 128, 0, st_>>>(dm, ring, sl_ring_, f_a, gdn_all_, pos, y.conv, f_a + gdn_a_,
                                                                 f_a + gdn_b_, gdn_all_, y.A_log, y.dt_bias, gdn_tok_pf_);
      gdn_commit_all_ctl<<<dim3(gdn_nv_, GDN_SPLIT), GDN_THREADS, 0, st_>>>(
          gdn_S_ + (size_t)y.gi * gdn_nv_ * q4::GDN_HD * q4::GDN_HD, sl_S_, gdn_tables_ + (size_t)y.gi * 2 * MAX_R, sl_tab_, MAX_R,
          ctl, gdn_tables_pf_, R, gdn_nv_, gdn_nv_ / gdn_nk_, f_c, pend_, pos);
    }
    q4::gdn_ring_store_tail<<<dim3(dm.conv() / 128, std::min(R, q4::CONV_RING)), 128, 0, st_>>>(dm, f_a, gdn_all_, ring, sl_ring_,
                                                                                               pos, R, pend_);
    q4::gdn_out<<<dim3(gdn_nv_, R), q4::GDN_HD, 0, st_>>>(dm, f_c, f_a + gdn_z_, gdn_all_, y.gnorm, t16_, eps_, true);
    gemm_l<R>(y.out, y.out8, t16_, y_);
  } else {
    gemm_l<R>(y.q, y.q8, x16_, f_a);   // [R][qh][q 256 | gate 256]
    gemm_l<R>(y.k, y.k8, x16_, f_b);   // [R][kvh * 256]
    gemm_l<R>(y.v, y.v8, x16_, f_c);
    if (kv_fp8_) {
      uint8_t* kc8 = kcache8_ + (size_t)y.qi * kv_ls_;
      uint8_t* vc8 = vcache8_ + (size_t)y.qi * kv_ls_;
      __half* ksc = kscale_ + (size_t)y.qi * kv_sc_ls_;
      __half* vsc = vscale_ + (size_t)y.qi * kv_sc_ls_;
      __half* ks = ksink_ + (size_t)y.qi * kv_sink_ls_;
      __half* vs = vsink_ + (size_t)y.qi * kv_sink_ls_;
      q35::qsa_prep_paged_fp8<<<dim3(qh_ + kvh_, R), q35::ATT_HD, 0, st_>>>(
          dm, f_a, f_b, f_c, y.q_norm, y.k_norm, pos, rope_inv_freq_, eps_, f_d, y_, kc8, vc8, ksc, vsc,
          kv_pt_dev_, kv_maxpg_, kv_ps_, kv_sc_ps_, true, ks, vs);
      q35::launch_attn_fp8(st_, R, f_d, y_, kc8, vc8, ksc, vsc, kv_pt_dev_, kv_maxpg_, kv_ps_, kv_sc_ps_, pos, qh_, kvh_,
                           att_part_, t16_, ks, vs);
    } else {
      __half* kc = kcache_ + (size_t)y.qi * kv_ls_;
      __half* vc = vcache_ + (size_t)y.qi * kv_ls_;
      // q: RMSNorm(1 + q_norm) + MRoPE -> f_d, gates -> y_ (free until o_proj); k (normed, roped) and v into paged cache
      q35::qsa_prep_paged<<<dim3(qh_ + kvh_, R), q35::ATT_HD, 0, st_>>>(dm, f_a, f_b, f_c, y.q_norm, y.k_norm, pos, rope_inv_freq_, eps_,
                                                                        f_d, y_, kc, vc, kv_pt_dev_, kv_maxpg_, kv_ps_, true);
      q35::launch_attn(st_, R, f_d, y_, kc, vc, kv_pt_dev_, kv_maxpg_, kv_ps_, pos, qh_, kvh_, att_part_, t16_,
                       !dec_rows(R) && R > 64 && att_tc_);
    }
    gemm_l<R>(y.o, y.o8, t16_, y_);
  }
}

template <int R>
void Qwen35::mlp_block(const Layer& y) {
  gemm_l<R>(y.gate_up, y.gate_up8, x16_, f_a);   // [R][gate | up]
  q35::silu_mul<<<dim3((inter_ + 255) / 256, R), 256, 0, st_>>>(f_a, inter_, t16_);
  gemm_l<R>(y.down, y.down8, t16_, y_);
}

// one decoder layer on h (rows already normed into x16_ by the previous write); leaves x16_ = next_norm(h)
template <int R>
void Qwen35::layer_forward(const Layer& y, float* h, const int* pos, const int* ctl, const std::string& tag,
                           const float* next_norm, int steer_layer) {
  mixer_block<R>(y, pos, ctl);
  add_norm<R>(h, y.post_norm, x16_, tag + "mixer_out");
  if (steer_layer >= 0 && steer_.active(steer_layer, 0)) {
    steer_.apply(h, R, 1, steer_layer, 0, st_);
    add_norm<R>(h, y.post_norm, x16_, "");
  }
  emit(tag + "h_after_mixer", h, D_);
  mlp_block<R>(y);
  add_norm<R>(h, next_norm, x16_, tag + "mlp_out");
  if (steer_layer >= 0 && steer_.active(steer_layer, 1)) {
    steer_.apply(h, R, 1, steer_layer, 1, st_);
    add_norm<R>(h, next_norm, x16_, "");
  }
  if (steer_layer >= 0 && steer_.capturing()) steer_.capture(h, 1, steer_layer, st_);
  emit(tag + "h_after_mlp", h, D_);
}

void Qwen35::clear_graphs() {
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int r = 0; r <= MAX_ROWS; r++) {
    if (graph_[r]) { cudaGraphExecDestroy(graph_[r]); graph_[r] = nullptr; }
  }
}

void Qwen35::set_steer(float alpha) {
  if (leader()) send_cmd(CMD_STEER, {}, 0, slot_, alpha);
  steer_.set_slot(slot_, alpha);
}

bool Qwen35::load_steer(const std::string& path) {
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

void Qwen35::set_hidden_capture(bool on) {
  if (leader()) send_cmd(CMD_STEER_CAP, {}, 0, on ? 1 : 0);
  steer_.enable_capture(on);
}

bool Qwen35::get_hidden_last(std::vector<float>& out) {
  return steer_.read_capture(out, st_);
}

void Qwen35::capture_taps(int layer, int R, const int* pos) {
  if (!df_) return;
  const auto& tl = df_->tap_layers();
  int slot = -1;
  for (int i = 0; i < (int)tl.size(); i++)
    if (tl[i] == layer) slot = i;
  if (slot < 0) return;
  const int rows = std::min(R, taps_cap_);
  q35_tap_copy<<<dim3(D_ / 256, rows), 256, 0, st_>>>(h_, R, D_, slot, taps_cap_, dec_rows(R), pend_, pos, taps_);
}

template <int R>
void Qwen35::device_step() {
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, D_, 1);
  if constexpr (!dec_rows(R)) q4::inject_rows<<<R, 256, 0, st_>>>(img_stage_, img_rows_, ctl + CTL_NIMG, h_, D_, 1);
  add_norm<R>(h_, layers_[0].in_norm, x16_, "");
  for (int l = 0; l < L_; l++) {
    layer_forward<R>(layers_[l], h_, pos, ctl, "L" + std::to_string(l) + ".", l + 1 < L_ ? layers_[l + 1].in_norm : final_norm_, l);
    if (df_) capture_taps(l, R, pos);
  }
  if constexpr (dec_rows(R)) gemm<R>(lm_head_, x16_, logits_);
  else if (all_logits_ && R <= ALL_LOGITS_ROWS) gemm<R>(lm_head_, x16_, logits_all_);   // perplexity mode
  else {   // prefill: only the last real row's logits are used
    q4::copy_last_row<<<1, 256, 0, st_>>>(x16_, D_, pend_, pos, x16_last_);
    gemm<1>(lm_head_, x16_last_, logits_);
  }
  if (has_mtp_ && mtp_post_) q35::rms_f32<<<R, 256, 0, st_>>>(h_, final_norm_, D_, eps_, h_post_);   // the MTP head's input
  emit("logits", logits_, vocab_local_);
}

// MTP: input stage (embedding of the next token + the main model's hidden row, each RMS-normed, concatenated, fc),
// the MTP decoder layer, its norm, lm_head on the last row (multi: on every segment's last row), greedy draft
template <int R>
void Qwen35::mtp_device_step(bool multi) {
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  q35::mtp_input<<<R, 256, 0, st_>>>(embed_, tok, mtp_wE_, mtp_in_, nullptr, mtp_wH_, D_, eps_, xcat16_);
  gemm_l<R>(mtp_fc_, mtp_fc8_, xcat16_, h_mtp_);
  add_norm<R>(h_mtp_, mtp_layer_.in_norm, x16_, "");
  layer_forward<R>(mtp_layer_, h_mtp_, pos, ctl, "MTP.", mtp_norm_);
  if (mtp_post_) q35::rms_f32<<<R, 256, 0, st_>>>(h_mtp_, mtp_norm_, D_, eps_, hmtp_post_);   // the next chained draft's input
  if (multi) {
    if constexpr (R <= MAX_DEC) {
      q4::seg_last_rows<<<MAX_SEG, 256, 0, st_>>>(x16_, D_, ctl, x16_lastm_);
      gemm<MAX_SEG>(lm_head_, x16_lastm_, mtp_logits_m_);
      if (tp_ == 1) {
        ops::argmax_rows<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_, mtp_dm_);
        ops::softmax_stats<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_, cand_local_ + 2 * MAX_SEG);
        ops::top1_prob<<<MAX_SEG, 32, 0, st_>>>(cand_local_ + 2 * MAX_SEG, nullptr, mtp_cm_);
      } else {
        ops::launch_topk(mtp_logits_m_, MAX_SEG, vocab_local_, vocab_off_, 1, cand_local_, st_);
        ops::softmax_stats<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_local_, cand_local_ + 2 * MAX_SEG);
        comm_->exchange(cand_local_, cand_remote_, 4 * MAX_SEG, st_);
        ops::top1_prob<<<MAX_SEG, 32, 0, st_>>>(cand_local_ + 2 * MAX_SEG, cand_remote_ + 2 * MAX_SEG, mtp_cm_);
        ops::merge_pick<<<MAX_SEG, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_, rank_ == 0 ? cand_remote_ : cand_local_,
                                                 1, 0.f, 0, 1.f, 0, nullptr, mtp_dm_);
      }
    }
    return;
  }
  q4::copy_last_row<<<1, 256, 0, st_>>>(x16_, D_, pend_, pos, x16_last_);
  gemm<1>(lm_head_, x16_last_, mtp_logits_);
  if (tp_ == 1) {
    ops::argmax_rows<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_, mtp_draft_dev_);
    ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_, cand_local_ + 2);
    ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, nullptr, reinterpret_cast<float*>(mtp_draft_dev_ + 1));
  } else {
    ops::launch_topk(mtp_logits_, 1, vocab_local_, vocab_off_, 1, cand_local_, st_);
    ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_local_, cand_local_ + 2);
    comm_->exchange(cand_local_, cand_remote_, 4, st_);
    ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, cand_remote_ + 2, reinterpret_cast<float*>(mtp_draft_dev_ + 1));
    ops::merge_pick<<<1, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_, rank_ == 0 ? cand_remote_ : cand_local_, 1, 0.f,
                                        0, 1.f, 0, nullptr, mtp_draft_dev_);
  }
}

// the row counts with a compiled step: decode sizes and the prefill chunk sizes of pad_rows
template <class F>
static void dispatch_rows(int R, F&& run) {
  switch (R) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    case 9: run(std::integral_constant<int, 9>{}); break;
    case 10: run(std::integral_constant<int, 10>{}); break;
    case 11: run(std::integral_constant<int, 11>{}); break;
    case 12: run(std::integral_constant<int, 12>{}); break;
    case 13: run(std::integral_constant<int, 13>{}); break;
    case 14: run(std::integral_constant<int, 14>{}); break;
    case 15: run(std::integral_constant<int, 15>{}); break;
    case 16: run(std::integral_constant<int, 16>{}); break;
    case 20: run(std::integral_constant<int, 20>{}); break;
    case 24: run(std::integral_constant<int, 24>{}); break;
    case 28: run(std::integral_constant<int, 28>{}); break;
    case 32: run(std::integral_constant<int, 32>{}); break;
    case 64: run(std::integral_constant<int, 64>{}); break;
    case 128: run(std::integral_constant<int, 128>{}); break;
    case 256: run(std::integral_constant<int, 256>{}); break;
    case 512: run(std::integral_constant<int, 512>{}); break;
    case 1024: run(std::integral_constant<int, 1024>{}); break;
    case 1536: run(std::integral_constant<int, 1536>{}); break;
    case 2048: run(std::integral_constant<int, 2048>{}); break;
    case 2560: run(std::integral_constant<int, 2560>{}); break;
    case 3072: run(std::integral_constant<int, 3072>{}); break;
    case 3584: run(std::integral_constant<int, 3584>{}); break;
    case 4096: run(std::integral_constant<int, 4096>{}); break;
    default: VE_CHECK(false, "R=%d not instantiated", R);
  }
}

void Qwen35::run_step(int R) {
  dispatch_rows(R, [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    if (!use_graphs_ || trace || steer_.capturing()) { device_step<RR>(); return; }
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

int Qwen35::prefill_fit(int pos0, int n) const {
  int fit = n;   // pad_rows grows with n: shrink to the largest unpadded size or padding bucket that fits
  while (fit > MAX_R && pos0 + pad_rows(fit) > max_pos_) {
    int below = MAX_R;
    for (int r = MAX_R + 1; r < fit; r++)
      if (pad_rows(r) == r) below = r;
    fit = below;
  }
  return fit;
}

const float* Qwen35::step(const std::vector<int>& tokens_in, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens_in, pos0);
  const int n = (int)tokens_in.size(), R = pad_rows(n);
  VE_CHECK(n >= 1 && R <= mr_, "step: %d rows (chunk cap %d)", n, mr_);
  VE_CHECK(pos0 + R <= max_pos_, "context %d exceeds max_pos %d", pos0 + R, max_pos_);
  if (df_) {
    taps_n_ = std::min(n, taps_cap_);
    taps_pos0_ = pos0 + n - taps_n_;
  }
  std::vector<int> tokens = tokens_in;
  tokens.resize(R, tokens_in.back());   // padding rows repeat the last token
  VE_CUDA(cudaStreamSynchronize(st_));   // the previous step's graph may still read the pinned staging buffers
  kv_reserve({{slot_, pos0, pos0 + R}});
  fill_rows(0, slot_, pos0, R, tokens);
  fill_ctl({0}, {R}, {slot_}, pos0 + n);
  steer_.upload_uniform(R, slot_, st_);
  if (steer_.capturing()) steer_.set_capture_row(n - 1);
  run_step(R);
  SlotHost& x = sh_[slot_];
  if (R <= MAX_R) {
    x.gdn_buf ^= 1;
    x.gdn_pending = R;   // default: every row accepted; accept(n) overrides before the next step
    logits_rows_ = R; logits_pos_off_ = 0;
  } else {
    x.gdn_pending = 0;   // prefill committed its rows inside the layers
    logits_rows_ = 1; logits_pos_off_ = n - 1;
  }
  x.cur_R = n;
  x.pos0 = pos0;
  x.end = pos0 + n;
  last_slots_ = {slot_};
  pick_pos_ = -1;
  return logits_;
}

const float* Qwen35::step_multi(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  if (leader()) {   // [nseg, (slot, pos0, rows) per segment, tokens...]
    std::vector<int> msg{nseg};
    for (const auto& g : segs) { msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size()); }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_STEP_MULTI, msg, 0);
  }
  VE_CHECK(nseg >= 1 && nseg <= MAX_SEG, "step_multi: %d segments", nseg);
  std::vector<int> first, len, slots;
  int R = 0;
  for (const auto& g : segs) {
    VE_CHECK(!g.tokens.empty() && g.slot >= 0 && g.slot < nslots_, "step_multi: bad segment");
    VE_CHECK(std::find(slots.begin(), slots.end(), g.slot) == slots.end(), "step_multi: slot %d twice", g.slot);
    VE_CHECK(g.pos0 + (int)g.tokens.size() <= max_pos_, "context exceeds max_pos %d", max_pos_);
    first.push_back(R); len.push_back((int)g.tokens.size()); slots.push_back(g.slot);
    R += (int)g.tokens.size();
  }
  VE_CHECK(R <= MAX_DEC, "step_multi: %d rows (max %d)", R, MAX_DEC);
  VE_CUDA(cudaStreamSynchronize(st_));
  std::vector<KvPages::Need> need;
  need.reserve(nseg + 1);
  for (int s = 0; s < nseg; s++) {
    fill_rows(first[s], segs[s].slot, segs[s].pos0, len[s], segs[s].tokens);
    need.push_back({segs[s].slot, segs[s].pos0, segs[s].pos0 + len[s]});
  }
  const int Rp = pad_dec(R);
  std::vector<int> cfirst = first, clen = len, cslots = slots;
  if (Rp > R) {   // padding rows: one more segment in the pad slot (positions from 0, results unused)
    const int pad = nslots_;
    sh_[pad] = SlotHost{};
    const std::vector<int> zeros(Rp - R, 0);
    fill_rows(R, pad, 0, Rp - R, zeros);
    cfirst.push_back(R); clen.push_back(Rp - R); cslots.push_back(pad);
    need.push_back({pad, 0, Rp - R});
  }
  kv_reserve(need);
  fill_ctl(cfirst, clen, cslots, 2 * max_pos_);
  steer_.upload_segs(segs, Rp, st_);
  run_step(Rp);
  for (int s = 0; s < nseg; s++) {
    SlotHost& x = sh_[slots[s]];
    x.gdn_buf ^= 1;
    x.gdn_pending = len[s];
    x.cur_R = len[s];
    x.pos0 = segs[s].pos0;
    x.end = segs[s].pos0 + len[s];
  }
  logits_rows_ = R; logits_pos_off_ = 0;
  last_slots_ = slots;
  pick_pos_ = -1;
  return logits_;
}

void Qwen35::accept(int n) {
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  SlotHost& x = sh_[slot_];
  VE_CHECK(n >= 1 && n <= x.cur_R && x.cur_R <= MAX_R, "accept(%d) after a step of %d rows", n, x.cur_R);
  x.gdn_pending = n;
  x.end = x.pos0 + n;
}

void Qwen35::accept_multi(const std::vector<int>& n) {
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n, 0);
  VE_CHECK(n.size() == last_slots_.size(), "accept_multi: %zu counts for %zu segments", n.size(), last_slots_.size());
  for (size_t i = 0; i < n.size(); i++) {
    SlotHost& x = sh_[last_slots_[i]];
    VE_CHECK(n[i] >= 1 && n[i] <= x.cur_R && x.cur_R <= MAX_R, "accept_multi(%d) after %d rows", n[i], x.cur_R);
    x.gdn_pending = n[i];
    x.end = x.pos0 + n[i];
  }
}

void Qwen35::select_slot(int s) {
  if (leader()) send_cmd(CMD_SLOT, {}, 0, s);
  VE_CHECK(s >= 0 && s < nslots_, "slot %d (have %d)", s, nslots_);
  slot_ = s;
}

int Qwen35::mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0, const ops::RowSample* draw) {
  VE_CHECK(has_mtp_, "model has no MTP layer");
  if (draw && draw->temp <= 0.f) draw = nullptr;
  if (leader())
    send_cmd(CMD_MTP, tokens, pos0, (src_main ? 1 : 0) | (h_row0 << 1), draw ? draw->temp : 0.f, draw ? draw->top_k : 0,
             draw ? draw->top_p : 1.f, draw ? draw->seed : 0);
  const int n = (int)tokens.size(), R = pad_rows(n);
  VE_CHECK(n >= 1 && R <= mr_ && (src_main || n == 1), "mtp_run: bad R=%d", n);
  VE_CHECK(pos0 + R <= max_pos_, "context exceeds max_pos %d", max_pos_);
  VE_CUDA(cudaStreamSynchronize(st_));
  kv_reserve({{slot_, pos0, pos0 + R}});
  std::vector<int> tk(R);
  for (int r = 0; r < R; r++) tk[r] = tokens[r < n ? r : n - 1];
  fill_rows(0, slot_, pos0, R, tk);
  fill_ctl({0}, {R}, {slot_}, pos0 + n);
  // hidden rows: the main step's rows h_row0.. (the residual after the last layer) or the slot's chain row (the MTP
  // layer's output residual of its previous call)
  const float* src = src_main ? hid_src() + (size_t)h_row0 * D_ : mtp_chain_ + (size_t)slot_ * D_;
  VE_CUDA(cudaMemcpyAsync(mtp_in_, src, (size_t)n * D_ * 4, cudaMemcpyDeviceToDevice, st_));
  dispatch_rows(R, [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    if (!use_graphs_ || trace) { mtp_device_step<RR>(false); return; }
    if (!mtp_graph_[RR]) {
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      mtp_device_step<RR>(false);
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&mtp_graph_[RR], g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(mtp_graph_[RR], st_));
  });
  VE_CUDA(cudaMemcpyAsync(mtp_chain_ + (size_t)slot_ * D_, (mtp_post_ ? hmtp_post_ : h_mtp_) + (size_t)(n - 1) * D_, (size_t)D_ * 4,
                          cudaMemcpyDeviceToDevice, st_));
  int d[2];
  VE_CUDA(cudaMemcpyAsync(d, mtp_draft_dev_, 8, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  std::memcpy(&mtp_conf_, &d[1], 4);
  if (draw) return draw_local(draw->temp, draw->top_k, draw->top_p, draw->seed, pos0 + n);
  return d[0];
}

// coupled draft: the last MTP row sampled by the main rows' rule with u = Philox(seed, pos), pos = the position of the
// row whose token the draft predicts minus one (the u the serial decoder uses for that token)
int Qwen35::draw_local(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pos, 4, cudaMemcpyHostToDevice, st_));
  pick(mtp_logits_, 1, pick_pos_dev_, temperature, top_k, top_p, seed, argmax_dev_);
  int d = 0;
  VE_CUDA(cudaMemcpyAsync(&d, argmax_dev_, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return d;
}

int Qwen35::mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  if (!has_mtp_) return -1;
  if (leader()) send_cmd(CMD_MTP_DRAW, {}, pos, 0, temperature, top_k, top_p, seed);
  return draw_local(temperature, top_k, top_p, seed, pos);
}

void Qwen35::mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
  VE_CHECK(has_mtp_, "model has no MTP layer");
  const int nseg = (int)segs.size();
  if (leader()) {   // [nseg, (slot, pos0, rows, src_main, h_row0) per segment, tokens...]
    std::vector<int> msg{nseg};
    for (const auto& g : segs) {
      msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size());
      msg.push_back(g.src_main); msg.push_back(g.h_row0);
    }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_MTP_MULTI, msg, 0);
  }
  VE_CHECK(nseg >= 1 && nseg <= MAX_SEG, "mtp_run_multi: %d segments", nseg);
  std::vector<int> first, len, slots;
  int R = 0;
  for (const auto& g : segs) {
    VE_CHECK(!g.tokens.empty() && (g.src_main || g.tokens.size() == 1), "mtp_run_multi: bad segment");
    VE_CHECK(g.pos0 + (int)g.tokens.size() <= max_pos_, "context exceeds max_pos %d", max_pos_);
    first.push_back(R); len.push_back((int)g.tokens.size()); slots.push_back(g.slot);
    R += (int)g.tokens.size();
  }
  VE_CHECK(R <= MAX_DEC, "mtp_run_multi: %d rows (max %d)", R, MAX_DEC);
  VE_CUDA(cudaStreamSynchronize(st_));
  std::vector<KvPages::Need> need;
  need.reserve(nseg + 1);
  for (int s = 0; s < nseg; s++) {
    const MtpSeg& g = segs[s];
    fill_rows(first[s], g.slot, g.pos0, len[s], g.tokens);
    need.push_back({g.slot, g.pos0, g.pos0 + len[s]});
    const float* src = g.src_main ? hid_src() + (size_t)g.h_row0 * D_ : mtp_chain_ + (size_t)g.slot * D_;
    VE_CUDA(cudaMemcpyAsync(mtp_in_ + (size_t)first[s] * D_, src, (size_t)len[s] * D_ * 4, cudaMemcpyDeviceToDevice, st_));
  }
  const int R_real = R;
  R = pad_dec(R);
  std::vector<int> cfirst = first, clen = len, cslots = slots;
  if (R > R_real) {
    const std::vector<int> zeros(R - R_real, 0);
    fill_rows(R_real, nslots_, 0, R - R_real, zeros);
    cfirst.push_back(R_real); clen.push_back(R - R_real); cslots.push_back(nslots_);
    need.push_back({nslots_, 0, R - R_real});
  }
  kv_reserve(need);
  fill_ctl(cfirst, clen, cslots, 2 * max_pos_);
  dispatch_rows(R, [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    if constexpr (RR <= MAX_DEC) {
      set_attrs<RR>();
      set_attrs<MAX_SEG>();
      if (!use_graphs_ || trace) { mtp_device_step<RR>(true); return; }
      if (!mtp_graph_m_[RR]) {
        cudaGraph_t gr;
        VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        mtp_device_step<RR>(true);
        VE_CUDA(cudaStreamEndCapture(st_, &gr));
        VE_CUDA(cudaGraphInstantiate(&mtp_graph_m_[RR], gr, 0));
        VE_CUDA(cudaGraphDestroy(gr));
      }
      VE_CUDA(cudaGraphLaunch(mtp_graph_m_[RR], st_));
    }
  });
  for (int s = 0; s < nseg; s++)
    VE_CUDA(cudaMemcpyAsync(mtp_chain_ + (size_t)slots[s] * D_, (mtp_post_ ? hmtp_post_ : h_mtp_) + (size_t)(first[s] + len[s] - 1) * D_,
                            (size_t)D_ * 4,
                            cudaMemcpyDeviceToDevice, st_));
  drafts.resize(nseg); confs.resize(nseg);
  VE_CUDA(cudaMemcpyAsync(drafts.data(), mtp_dm_, nseg * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(confs.data(), mtp_cm_, nseg * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Qwen35::block_draft(int tok, int pos, int* out, float* conf) {
  if (!df_) return 0;
  if (leader()) send_cmd(CMD_DF_DRAFT, {}, pos, tok);
  return df_->draft(slot_, tok, pos, out, conf);
}

int Qwen35::block_draft_max_seqs() const { return df_ ? Dflash2::NBMAX : 0; }

void Qwen35::block_absorb(int n) {
  if (!df_) return;
  if (leader()) send_cmd(CMD_DF_ABSORB, {}, 0, n);
  df_->absorb(slot_, taps_, n < 0 ? taps_n_ : std::min(n, taps_n_), taps_pos0_);
}

int Qwen35::block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                         const ops::RowSample* rs) {
  if (!df_) return -1;
  const int R = (int)rows.size();
  if (leader()) {
    if (rs) send_cmd(CMD_DF_VERIFY, rows, pos, R, rs->temp, rs->top_k, rs->top_p, rs->seed);
    else send_cmd(CMD_DF_VERIFY, rows, pos, R);
  }
  VE_CHECK(R >= 1 && R <= logits_rows_, "block_verify(%d): the last step kept %d logits rows", R, logits_rows_);
  if (rs && rs->temp > 0.f) pick(logits_, R, in_dev_ + MR, rs->temp, rs->top_k, rs->top_p, rs->seed, argmax_dev_);
  else pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(picks, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  int a = 0;
  while (a + 1 < R && picks[a] == rows[a + 1]) a++;
  SlotHost& x = sh_[slot_];
  VE_CHECK(1 + a <= x.cur_R && x.cur_R <= MAX_R, "block_verify: %d rows after a step of %d", 1 + a, x.cur_R);
  x.gdn_pending = 1 + a;
  x.end = pos + 1 + a;
  df_->absorb(slot_, taps_, std::min(1 + a, taps_n_), taps_pos0_);
  *nd = df_->draft(slot_, picks[a], pos + 1 + a, drafts, conf);
  return a;
}

bool Qwen35::block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                                const std::vector<ops::RowSample>* rs) {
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
  if (rs) {
    VE_CHECK((int)rs->size() == R && R <= MAX_DEC, "block_verify_multi: %zu sampling rules for %d rows", rs->size(), R);
    VE_CUDA(cudaMemcpyAsync(rs_dev_, rs->data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(logits_, R, in_dev_ + MR, 0.f, 0, 1.f, 0, argmax_dev_, rs_dev_);
  } else {
    pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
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
    VE_CHECK(1 + a <= x.cur_R && x.cur_R <= MAX_R, "block_verify_multi: %d rows after a step of %d", 1 + a, x.cur_R);
    x.gdn_pending = 1 + a;
    x.end = g.pos0 + 1 + a;
    slots[i] = g.slot; toks[i] = picks[first + a]; P[i] = g.pos0 + 1 + a;
    pos0s[i] = g.pos0; counts[i] = 1 + a; firsts[i] = first;
  }
  df_->absorb_multi(slots, pos0s, counts, firsts, nseg, taps_);
  df_->draft_multi(slots, toks, P, nseg, drafts, conf);
  return true;
}

// greedy (temperature <= 0) or seeded sampling of R logits rows into out_dev. tp > 1: local top-K per rank,
// candidate exchange, identical merge on both ranks (rank 0's list first).
void Qwen35::pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
                  unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev) {
  if (rs_dev) temperature = 1.f;
  if (tp_ == 1) {
    if (temperature <= 0.f) ops::argmax_rows<<<R, 1024, 0, st_>>>(logits, vocab_, out_dev);
    else ops::launch_sample(logits, R, vocab_, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev, st_);
    return;
  }
  const int K = temperature <= 0.f ? 1 : ops::SAMPLE_K;
  ops::launch_topk(logits, R, vocab_local_, vocab_off_, K, cand_local_, st_);
  comm_->exchange(cand_local_, cand_remote_, (size_t)R * K * 2, st_);
  const float* c0 = rank_ == 0 ? cand_local_ : cand_remote_;
  const float* c1 = rank_ == 0 ? cand_remote_ : cand_local_;
  ops::merge_pick<<<R, 32, 0, st_>>>(c0, c1, K, temperature, top_k, top_p, seed, pos_dev, out_dev, rs_dev);
}

void Qwen35::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  VE_CHECK((int)rs.size() == R && R <= MAX_DEC, "sample_rows_multi: %zu parameter rows for %d rows", rs.size(), R);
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

void Qwen35::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  const int* pos = in_dev_ + MR + logits_pos_off_;
  if (pick_pos_ >= 0) {
    VE_CHECK(R == 1, "sample_all(%d): a restored snapshot has one logits row", R);
    VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = pick_pos_dev_;
  }
  pick(logits_, R, pos, temperature, top_k, top_p, seed, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Qwen35::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Qwen35::argmax_last(int R) {
  std::vector<int> out(R);
  argmax_all(R, out.data());
  return out[R - 1];
}

// ---- prefix cache: the selected slot's non-positional state after its last step -- GDN state, conv ring, pending
// GDN records, the last logits row and the hidden row (MTP input)
void Qwen35::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: snapshot %d of %d", id, nsnap_);
  const SlotHost& x = sh_[slot_];
  VE_CHECK(logits_rows_ >= 1 && x.cur_R >= 1, "snap_save: no step to snapshot");
  float* p = snaps_ + (size_t)id * snap_sz_;
  auto cp = [&](const void* src, size_t floats) {
    VE_CUDA(cudaMemcpyAsync(p, src, floats * 4, cudaMemcpyDeviceToDevice, st_));
    p += floats;
  };
  cp(gdn_S_ + slot_ * sl_S_, sl_S_);
  cp(gdn_conv_ring_ + slot_ * sl_ring_, sl_ring_);
  cp(gdn_tok_ + slot_ * sl_tok_, sl_tok_);
  cp(logits_ + (size_t)(logits_rows_ - 1) * vocab_local_, vocab_local_);
  cp((has_mtp_ ? hid_src() : h_) + (size_t)(x.cur_R - 1) * D_, D_);
  if (df_) df_->ctx_copy(slot_, p, true);
  snap_host_[id] = {slot_, x};
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Qwen35::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_ && (kv_.pool ? snap_host_[id].slot >= 0 : snap_host_[id].slot == slot_),
           "snap_restore: snapshot %d is not slot %d's", id, slot_);
  snap_apply(snaps_ + (size_t)id * snap_sz_, snap_host_[id].x, pos);
}

void Qwen35::snap_apply(const float* p, const SlotHost& x, int pos) {
  VE_CUDA(cudaStreamSynchronize(st_));
  auto cp = [&](void* dst, size_t floats) {
    VE_CUDA(cudaMemcpyAsync(dst, p, floats * 4, cudaMemcpyDefault, st_));
    p += floats;
  };
  cp(gdn_S_ + slot_ * sl_S_, sl_S_);
  cp(gdn_conv_ring_ + slot_ * sl_ring_, sl_ring_);
  cp(gdn_tok_ + slot_ * sl_tok_, sl_tok_);
  cp(logits_, vocab_local_);
  cp(has_mtp_ ? const_cast<float*>(hid_src()) : h_, D_);
  if (df_) {
    void *ck = nullptr, *cv = nullptr;
    df_->ctx_ptrs(slot_, ck, cv);
    const size_t half = df_->ctx_bytes() / 2;
    VE_CUDA(cudaMemcpyAsync(ck, p, half, cudaMemcpyDefault, st_));
    VE_CUDA(cudaMemcpyAsync(cv, reinterpret_cast<const uint8_t*>(p) + half, half, cudaMemcpyDefault, st_));
  }
  sh_[slot_] = x;
  sh_[slot_].end = pos + 1;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = pos;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

namespace {
struct Q35PHeader {
  char magic[8];  // "VEPCQ3P\0"
  int n, pages, nq_tot;
  int gdn_buf, gdn_pending, cur_R, pos0;
  unsigned long long snap_bytes, page_bytes;
};
}  // namespace

void Qwen35::persist_init(const std::string& dir) {
  const char* e = std::getenv("VE_PREFIX_DISK");
  if (!e || !*e || nsnap_ <= 0) return;
  pok_ = static_cast<float*>(dalloc(arena_, 64));
  kv_.on_dry = [this] {
    if (pw_seq_ < 0) return false;
    if (pw_.joinable()) pw_.join();
    kv_.pin(pw_seq_, false);
    pw_seq_ = -1;
    return true;
  };
  std::string key = "qwen35 persist 2 L" + std::to_string(L_) + " D" + std::to_string(D_) + " tp" + std::to_string(tp_) +
                    " mtp" + std::to_string((int)has_mtp_) + "/" + std::to_string((int)mtp_post_) +
                    " fp8" + std::to_string((int)prefill_fp8_) + " ar16" + std::to_string((int)ar16_) +
                    " tc" + std::to_string((int)att_tc_) + " snap" + std::to_string(snap_sz_) +
                    " " + pfile::base_dir_name(dir);
  if (const char* df = std::getenv("VE_DFLASH"); df && *df) key += " df=" + pfile::base_dir_name(df);
  pdir_ = pfile::make_dir(e, key);
  if (!persist_agree(!pdir_.empty())) {
    std::fprintf(stderr, "[qwen35] VE_PREFIX_DISK: cannot create dir under %s on every rank, off\n", e);
    pdir_.clear();
    return;
  }
  VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&pwst_, PST_BYTES));
  VE_CUDA(cudaMallocHost(&psnap_h_, snap_sz_ * 4));
  VE_CUDA(cudaMallocHost(&psnap_ld_, snap_sz_ * 4));
  VE_CUDA(cudaStreamCreateWithFlags(&pw_st_, cudaStreamNonBlocking));
  std::fprintf(stderr, "[qwen35] prefix cache on disk: %s (rank %d)\n", pdir_.c_str(), rank_);
}

bool Qwen35::persist_agree(bool ok) {
  if (tp_ == 1) return ok;
  const float v[16] = {ok ? 0.f : 1.f};
  VE_CUDA(cudaMemcpyAsync(pok_, v, sizeof v, cudaMemcpyHostToDevice, st_));
  comm_->allreduce(pok_, 16, st_);
  float r[16];
  VE_CUDA(cudaMemcpyAsync(r, pok_, sizeof r, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return r[0] == 0.f;
}

bool Qwen35::persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x, uint8_t* st) {
  using pfile::PFile;
  const size_t kv_pg_b = kv_ps_ * sizeof(__half);
  const size_t page_b = (size_t)nq_tot_ * 2 * kv_pg_b;
  bool ok;
  {
    PFile f(persist_path(entry, 'p'), true, st, PST_BYTES, trunc);
    ok = f.ok && f.seek((off_t)first * (off_t)page_b, true);
    for (size_t i = 0; ok && i < pages.size(); i++) {
      for (int q = 0; q < nq_tot_; q++) {
        const size_t off = (size_t)q * kv_ls_ + (size_t)pages[i] * kv_ps_;
        f.put(kcache_ + off, kv_pg_b, true, pw_st_);
        f.put(vcache_ + off, kv_pg_b, true, pw_st_);
      }
    }
    ok = ok && f.finish_w();
  }
  const std::string path = persist_path(entry, 'r'), tmp = path + ".tmp";
  if (ok) {
    PFile f(tmp, true, st, PST_BYTES);
    Q35PHeader h{};
    std::memcpy(h.magic, "VEPCQ3P", 8);
    h.n = n; h.pages = first + (int)pages.size(); h.nq_tot = nq_tot_;
    h.gdn_buf = x.gdn_buf; h.gdn_pending = x.gdn_pending; h.cur_R = x.cur_R; h.pos0 = x.pos0;
    h.snap_bytes = snap_sz_ * 4; h.page_bytes = page_b;
    f.put(&h, sizeof h, false, pw_st_);
    f.align_w();
    f.put(psnap_h_, snap_sz_ * 4, false, pw_st_);
    ok = f.finish_w() && ::rename(tmp.c_str(), path.c_str()) == 0;
  }
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool Qwen35::persist_save(int snap_id, int entry) {
  if (leader()) send_cmd(CMD_PERSIST_SAVE, {}, entry, snap_id);
  bool ok = !pdir_.empty() && snap_id >= 0 && snap_id < nsnap_ && snap_host_[snap_id].slot == slot_ &&
            snap_host_[snap_id].x.end > 0;
  if (ok) {
    const int n = snap_host_[snap_id].x.end;
    const int np = (n + q35::KV_PG - 1) / q35::KV_PG;
    const std::vector<int>& t = kv_.table(slot_);
    ok = (int)t.size() >= np;
    if (ok) {
      VE_CUDA(cudaMemcpyAsync(psnap_h_, snaps_ + (size_t)snap_id * snap_sz_, snap_sz_ * 4, cudaMemcpyDefault, st_));
      VE_CUDA(cudaStreamSynchronize(st_));
      std::vector<int> pages(t.begin(), t.begin() + np);
      ok = persist_write(pages, 0, entry, n, true, snap_host_[snap_id].x, pst_);
    }
  }
  return persist_agree(ok);
}

bool Qwen35::persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) {
  if (leader()) send_cmd(CMD_PERSIST_SEQ, {seq, snap_id, from, async ? 1 : 0}, n, entry);
  if (pw_.joinable()) pw_.join();
  if (kv_.has(seq)) {
    kv_.pin(seq, true);
    pw_seq_ = seq;
  }
  pw_ok_ = false;
  pw_done_ = true;
  bool ok = !pdir_.empty() && snap_id >= 0 && snap_id < nsnap_ && kv_.has(seq) && n > from &&
            kv_.seq_pages(seq) >= (n + q35::KV_PG - 1) / q35::KV_PG;
  if (ok) {
    VE_CUDA(cudaMemcpyAsync(psnap_h_, snaps_ + (size_t)snap_id * snap_sz_, snap_sz_ * 4, cudaMemcpyDefault, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    const int first = from / q35::KV_PG, last = (n + q35::KV_PG - 1) / q35::KV_PG;
    const std::vector<int>& t = kv_.seq_table(seq);
    std::vector<int> pages(t.begin() + first, t.begin() + last);
    const SlotHost x = snap_host_[snap_id].x;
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
  if (async) return true;
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  return persist_agree(ok);
}

bool Qwen35::persist_wait() {
  if (leader()) send_cmd(CMD_PERSIST_WAIT, {}, 0);
  if (pw_.joinable()) pw_.join();
  const bool ok = pw_ok_;
  if (pw_seq_ >= 0) kv_.pin(pw_seq_, false);
  pw_seq_ = -1;
  pw_done_ = true;
  return persist_agree(ok);
}

bool Qwen35::persist_load(int entry, const std::vector<int>& tokens) {
  if (leader()) send_cmd(CMD_PERSIST_LOAD, tokens, 0, entry);
  using pfile::PFile;
  const int n = (int)tokens.size();
  bool ok = !pdir_.empty() && n > 0 && n <= max_pos_;
  Q35PHeader h{};
  const size_t kv_pg_b = kv_ps_ * sizeof(__half);
  const size_t page_b = (size_t)nq_tot_ * 2 * kv_pg_b;
  const int np = (n + q35::KV_PG - 1) / q35::KV_PG;
  if (ok) {
    PFile f(persist_path(entry, 'r'), false, pst_, PST_BYTES);
    f.get(&h, sizeof h, false, st_);
    f.align_r();
    ok = f.ok && !std::memcmp(h.magic, "VEPCQ3P", 8) && h.n == n && h.pages >= np && h.nq_tot == nq_tot_ &&
         h.snap_bytes == snap_sz_ * 4 && h.page_bytes == page_b;
    if (ok) f.get(psnap_ld_, snap_sz_ * 4, false, st_);
    ok = ok && f.ok;
  }
  std::vector<char> dirty;
  kv_.map(slot_, -1, 0, false, dirty);
  ok = persist_agree(ok);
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
      for (int q = 0; q < nq_tot_; q++) {
        const size_t off = (size_t)q * kv_ls_ + (size_t)t[i] * kv_ps_;
        f.get(kcache_ + off, kv_pg_b, true, st_);
        f.get(vcache_ + off, kv_pg_b, true, st_);
      }
    }
    ok = f.ok;
  }
  ok = persist_agree(ok);
  if (ok) {
    SlotHost x;
    x.gdn_buf = h.gdn_buf; x.gdn_pending = h.gdn_pending; x.cur_R = h.cur_R; x.pos0 = h.pos0; x.end = n;
    snap_apply(psnap_ld_, x, n - 1);
  } else {
    kv_.map(slot_, -1, 0, false, dirty);
  }
  kv_upload(dirty);
  VE_CUDA(cudaStreamSynchronize(st_));
  return ok;
}

void Qwen35::persist_drop(int entry) {
  if (leader()) send_cmd(CMD_PERSIST_DROP, {}, 0, entry);
  if (pdir_.empty()) return;
  ::unlink(persist_path(entry, 'p').c_str());
  ::unlink(persist_path(entry, 'r').c_str());
}

void Qwen35::reset() {
  if (leader()) send_cmd(CMD_RESET, {}, 0);
  VE_CUDA(cudaStreamSynchronize(st_));
  if (kv_.pool && !kv_.writable(slot_, 0, kv_.ext(slot_))) {
    std::vector<char> dirty;
    kv_.map(slot_, -1, 0, false, dirty);
    kv_upload(dirty);
  }
  // the GDN recurrent state starts at zero; rings and KV caches are written before they are read
  VE_CUDA(cudaMemsetAsync(gdn_S_ + slot_ * sl_S_, 0, sl_S_ * 4, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  SlotHost& x = sh_[slot_];
  x.gdn_pending = 0; x.gdn_buf = 0; x.cur_R = 0; x.pos0 = 0; x.end = 0;
}

bool Qwen35::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  if (leader()) send_cmd(CMD_LOGPROBS, std::vector<int>(picks, picks + R), 0, R, 0.f, top);
  VE_CHECK(R >= 1 && R <= logits_rows_ && R <= MAX_DEC && top <= 20, "row_logprobs: %d rows (%d kept), top %d", R, logits_rows_, top);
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

bool Qwen35::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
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
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

bool Qwen35::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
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

// ---- leader / follower mirroring (as Qwen4Exp): a fixed header + int payload over the bootstrap socket
namespace {
struct Cmd {
  int op, n, pos0, a;
  float temp, top_p;
  int top_k, pad;
  unsigned long long seed;
};
}  // namespace

void Qwen35::send_cmd(int op, const std::vector<int>& tokens, int pos0, int a, float temp, int top_k, float top_p,
                      unsigned long long seed) {
  Cmd c{op, (int)tokens.size(), pos0, a, temp, top_p, top_k, 0, seed};
  comm_->send_host(&c, sizeof c);
  if (c.n) comm_->send_host(tokens.data(), (size_t)c.n * 4);
}

void Qwen35::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_IMG, rows, 0, (int)rows.size());
    comm_->send_host(emb, rows.size() * D_ * 2);
  }
  stage_images_local(rows, emb);
}

void Qwen35::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  VE_CHECK((int)rows.size() <= mr_, "stage_images: %zu rows (max %d)", rows.size(), mr_);
  if (rows.empty()) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaMemcpyAsync(img_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_stage_, emb, rows.size() * D_ * 2, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  n_img_ = (int)rows.size();
}

void Qwen35::set_rope_grids(const std::vector<int>& grids) {
  VE_CHECK(grids.size() % 3 == 0, "set_rope_grids: %zu values", grids.size());
  if (grids.empty() && rope_grids_[slot_].empty()) return;
  if (leader()) send_cmd(CMD_GRIDS, grids, 0);
  rope_grids_[slot_] = grids;
}

void Qwen35::serve_follower() {
  VE_CHECK(tp_ > 1 && rank_ == 1, "serve_follower: only tp rank 1 follows");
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
      case CMD_MTP: {
        const ops::RowSample rs{c.temp, c.top_k, c.top_p, 0, c.seed};
        mtp_run(tok, c.pos0, (c.a & 1) != 0, c.a >> 1, c.temp > 0.f ? &rs : nullptr);
        break;
      }
      case CMD_MTP_DRAW: mtp_draw(c.temp, c.top_k, c.top_p, c.seed, c.pos0); break;
      case CMD_SLOT: select_slot(c.a); break;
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
        std::vector<int> dr(Dflash2::NBMAX * (Dflash2::B - 1));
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
      case CMD_IMG: {
        std::vector<uint16_t> e((size_t)c.a * D_);
        comm_->recv_host(e.data(), e.size() * 2);
        stage_images_local(tok, e.data());
        break;
      }
      case CMD_GRIDS: set_rope_grids(tok); break;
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
      default: VE_CHECK(false, "follower: unknown command %d", c.op);
    }
  }
}

void Qwen35::stop_follower() {
  if (pw_.joinable()) pw_.join();
  if (leader()) send_cmd(CMD_STOP, {}, 0);
}

void Qwen35::set_all_logits(bool on) {
  VE_CHECK(tp_ == 1, "perplexity mode needs the full vocabulary (tp = 1)");
  all_logits_ = on;
  if (on && !logits_all_) {
    logits_all_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * vocab_local_ * 4));
    nll_dev_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
    top1_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
    tgt_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
  }
}

void Qwen35::rows_nll(const int* targets, float* nll, int* top1) {
  const int R = sh_[slot_].cur_R;
  VE_CHECK(all_logits_ && R <= ALL_LOGITS_ROWS, "rows_nll: enable set_all_logits, chunks <= %d rows", ALL_LOGITS_ROWS);
  const float* l = R <= MAX_R ? logits_ : logits_all_;
  VE_CUDA(cudaMemcpyAsync(tgt_dev_, targets, R * 4, cudaMemcpyHostToDevice, st_));
  ops::row_nll<<<R, 1024, 0, st_>>>(l, vocab_local_, tgt_dev_, nll_dev_, top1_dev_);
  VE_CUDA(cudaMemcpyAsync(nll, nll_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(top1, top1_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

}  // namespace ve
