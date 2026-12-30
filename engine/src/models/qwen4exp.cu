#include "models/qwen4exp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/gdn.cuh"
#include "kernels/moe_grouped.cuh"
#include "kernels/ops.cuh"
#include "kernels/qwen4_loop_ops.cuh"
#include "kernels/qwen4exp_ops.cuh"
#include "kernels/qsa_prefill.cuh"
#include "kernels/qsa_sparse.cuh"
#include "kernels/f16w_gemm.cuh"
#include "kernels/actq.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/moe_a4.cuh"
#include "models/pfile.cuh"
#include "comm/comm.h"
#include "comm/comm_dev.cuh"

namespace ve {

using namespace q4;

static const std::string P = "model.language_model.";
constexpr int MAX_SLOTS = Qwen4Exp::MAX_R * 10 + 1;
constexpr int MR = Qwen4Exp::MAX_ROWS;
static_assert(MR == STEP_MR, "step row arrays (kernels/seq.cuh)");
constexpr int IN_INTS = STEP_ROW_ARRAYS * MR + 2 * CTL_INTS;   // tok | pos | rslot | spos | rope | ctl A | ctl B (kernels/seq.cuh)
constexpr int IN_CTL = STEP_ROW_ARRAYS * MR;

// prefill chunks are padded to the next instantiated size (one pass over the expert weights per chunk instead of one
// per sub-chunk); rows past the real ones compute garbage that never reaches persistent state (see pend_)
// bumped whenever the sequence of kernels / collectives of a step changes (checked between the ranks at start)
constexpr int PROTO_VERSION = 26;   // 20: CMD_PENALIZE, 21: CMD_LOGPROBS, 22: CMD_IMG + CMD_GRIDS (3D rope rows), 23: context size exchange at load, 24: coupled MTP draws (CMD_MTP flags, CMD_MTP_DRAW), 25: VE_PREFIX_DISK (CMD_PERSIST_*), 26: CMD_STEER*

// VE_PIPE=0: two-rank prefill without the A/B halves pipeline (and without the row split)
static bool pipe_enabled() {
  static const bool on = [] { const char* e = std::getenv("VE_PIPE"); return !(e && std::atoi(e) == 0); }();
  return on;
}

// smallest two-rank prefill chunk that runs the pipelined halves (VE_PIPE_MIN, 512 .. 16384)
static int pipe_min() {
  static const int v = [] { const char* e = std::getenv("VE_PIPE_MIN"); return e ? std::max(512, std::atoi(e)) : 2048; }();
  return v;
}

// batched decode steps: the decode sizes of Qwen4Exp::dec_rows (padding rows go to the internal pad slot)
static int pad_dec(int n) {
  if (n <= Qwen4Exp::MAX_R) return n;
  for (int r : {12, 16, 20, 24, 28, 32})
    if (n <= r) return r;
  return n;
}

static int pad_rows(int n) {
  if (n <= Qwen4Exp::MAX_R) return n;
  for (int r : {64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288,
                14336, 16384})
    if (n <= r) return r;
  return n;
}
constexpr int TOK_LD = 2056;   // >= qsa::TOK_MAX

static void* dalloc(Arena& a, size_t bytes) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemset(p, 0, bytes));
  return p;
}

// PLE n-gram table (28.8 GB): device-resident by default (same LPDDR5x as the page cache on GB10, but the rows
// are then gathered by a kernel inside the step graph instead of 16 random page-cache reads per row on the host).
// Default: device with tensor parallelism (40 GB of weights per rank), host for one Spark (76 GB of weights + 29 GB
// would leave too little for the OS). VE_PLE_HOST=0|1 overrides.
static bool ple_on_device(const Comm* comm) {
  const char* e = std::getenv("VE_PLE_HOST");
  return e ? std::atoi(e) == 0 : comm != nullptr;
}

Qwen4Exp::Qwen4Exp(const std::string& dir, double arena_gb, Comm* comm)
    : arena_((size_t)(arena_gb * 1e9)),
      vb_(dir, arena_, loader_, ple_on_device(comm) ? std::vector<std::string>{} : std::vector<std::string>{"ngram_embedding."}),
      comm_(comm) {
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  const Json& c = vb_.config();
  L_ = (int)c["num_hidden_layers"].as_int();
  if (const char* lim = std::getenv("VE_LAYERS")) {   // testing: run only the first N layers
    L_ = std::min(L_, std::atoi(lim));
    std::fprintf(stderr, "[qwen4exp] VE_LAYERS=%d (debug: truncated model)\n", L_);
  }
  vocab_ = (int)c["vocab_size"].as_int();
  n_exp_ = (int)c["num_experts"].as_int();
  topk_ = (int)c["num_experts_per_tok"].as_int();
  inter_ = (int)c["moe_intermediate_size"].as_int();   // per rank below (experts split on the intermediate dim)
  eps_ = (float)c["rms_norm_eps"].as_double();
  theta_ = (float)c["rope_parameters"]["rope_theta"].as_double();
  eos_ = (int)(c["eos_token_id"].type == Json::Array ? c["eos_token_id"][0].as_int() : c["eos_token_id"].as_int());
  d_ = (int)c["hidden_size"].as_int();
  w_ = S * d_;
  hc_lowrank_ = (int)c["hc_lowrank"].as_int();
  ple_hd_ = d_ / 16;
  ple_cb_ = ple_hd_ / 2;
  ple_sb_ = ple_hd_ / 16;
  ple_rb_ = ple_cb_ + ple_sb_;
  const int num_attn_heads = (int)c["num_attention_heads"].as_int();
  const int num_kv_heads = (int)c["num_key_value_heads"].as_int();
  const int lin_nk = (int)c["linear_num_key_heads"].as_int();
  const int lin_nv = (int)c["linear_num_value_heads"].as_int();
  gqa_ = num_attn_heads / num_kv_heads;
  VE_CHECK((d_ == 2560 || d_ == 2048) && c["hc_count"].as_int() == S, "unexpected hidden %d / streams", d_);
  VE_CHECK(n_exp_ <= 512 && n_exp_ % 8 == 0 && topk_ >= 1 && topk_ <= 16, "unsupported experts %d topk %d", n_exp_, topk_);
  {   // the shapes the kernels and buffers fix (a checkpoint of another size must fail here, not run wrong)
    auto fixed = [&](const char* key, long long want) {
      if (c.has(key)) VE_CHECK(c[key].as_int() == want, "config %s = %lld, the engine assumes %lld", key, (long long)c[key].as_int(), want);
    };
    VE_CHECK((num_attn_heads == 24 || num_attn_heads == 16) && num_kv_heads == 2 && (gqa_ == 12 || gqa_ == 8),
             "unsupported attention heads %d / kv %d", num_attn_heads, num_kv_heads);
    fixed("head_dim", 256);
    VE_CHECK(lin_nk == 16 && (lin_nv == 48 || lin_nv == 32), "unsupported linear heads nk=%d nv=%d", lin_nk, lin_nv);
    fixed("linear_key_head_dim", 128); fixed("linear_value_head_dim", 128); fixed("linear_conv_kernel_dim", 4);
    fixed("indexer_n_heads", 4); fixed("indexer_kv_heads", 1); fixed("indexer_head_dim", 128); fixed("indexer_compress_ratio", 4);
    VE_CHECK(hc_lowrank_ == 320 || hc_lowrank_ == 256, "unsupported hc_lowrank %d", hc_lowrank_);
    fixed("ngram_size", 3); fixed("heads_per_ngram", 8); fixed("ple_conv_kernel_size", 4);
    VE_CHECK(inter_ <= 640, "moe_intermediate_size %d exceeds the expert kernels' 640", inter_);
    if (c.has("ple_layer_ids"))
      VE_CHECK(c["ple_layer_ids"].size() == 1 && c["ple_layer_ids"][0].as_int() == 2, "PLE must sit at layer index 1 alone");
    const Json& rp = c["rope_parameters"];
    if (rp.has("partial_rotary_factor"))
      VE_CHECK(std::lround(rp["partial_rotary_factor"].as_double() * QSA_HD) == ROPE, "rotary dims must be %d", ROPE);
    if (rp.has("mrope_section"))
      VE_CHECK(rp["mrope_section"][0].as_int() == 11 && rp["mrope_section"][1].as_int() == 11 && rp["mrope_section"][2].as_int() == 10,
               "mrope sections must be [11, 11, 10]");
    if (c.has("mtp") && c["mtp"].has("num_hidden_layers"))
      VE_CHECK(c["mtp"]["num_hidden_layers"].as_int() <= 1, "%lld MTP layers: only one is supported",
               (long long)c["mtp"]["num_hidden_layers"].as_int());
  }
  if (vb_.index().has("tp")) { tp_ = (int)vb_.index()["tp"]["size"].as_int(); rank_ = (int)vb_.index()["tp"]["rank"].as_int(); }
  VE_CHECK(tp_ == 1 || (tp_ == 2 && comm_ && comm_->rank() == rank_), "weights are tp=%d rank %d but comm does not match", tp_, rank_);
  inter_ /= tp_;
  // prefill chunk cap: 16384 rows with two ranks (each pipelined half reads all expert weights once), 4096 on one
  // Spark (its 76 GB of weights leave no room for the larger scratch); VE_MAX_ROWS overrides (4096, 8192, 16384)
  mr_ = tp_ > 1 ? MAX_ROWS : 4096;
  if (const char* e = std::getenv("VE_Q4_LOOP"); e && *e) {
    const char* ed = std::getenv("VE_Q4_LOOP_DEPTH");
    if (!ed || std::atoi(ed) > 1) mr_ = std::min(mr_, 8192);   // saves 671 MB in h_anchor_/h_prev_ for KV headroom
  }
  if (const char* e = std::getenv("VE_MAX_ROWS")) mr_ = std::atoi(e);
  VE_CHECK(mr_ == 4096 || mr_ == 8192 || mr_ == MAX_ROWS, "VE_MAX_ROWS must be 4096, 8192 or %d", MAX_ROWS);
  gdn_nk_ = lin_nk / tp_; gdn_nv_ = lin_nv / tp_; qsa_h_ = num_attn_heads / tp_; qsa_kv_ = num_kv_heads / tp_;
  gdn_z_ = (2 * gdn_nk_ + gdn_nv_) * GDN_HD; gdn_a_ = gdn_z_ + gdn_nv_ * GDN_HD; gdn_b_ = gdn_a_ + gdn_nv_; gdn_all_ = gdn_b_ + gdn_nv_;

  auto gr = [&](const std::string& p, bool inject) {
    GR g;
    g.norm = vb_.dev<float>(p + "hc_norm.weight");
    g.down_inject = vb_.fp4(p + "down_inject");
    g.up = vb_.fp4(p + "input_mix_weight_up.weight");
    g.has_inject = inject;
    if (vb_.has(p + "down_inject.bf16")) {   // bf16 originals for the prefill tensor-core path (packed below)
      g.dinj_bf = vb_.dev<__nv_bfloat16>(p + "down_inject.bf16");
      g.up_bf = vb_.dev<__nv_bfloat16>(p + "input_mix_weight_up.weight.bf16");
    }
    const int exp_dn = inject ? ((hc_lowrank_ + 4 + 15) / 16 * 16) : hc_lowrank_;
    VE_CHECK(g.down_inject.n == exp_dn, "%s: unexpected down_inject rows %d (expected %d)", p.c_str(), g.down_inject.n, exp_dn);
    return g;
  };
  int ng = 0, nq = 0;
  auto mx8 = [&](const std::string& name) {   // MXFP8 original (prefill path) if the converter wrote it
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
    y.gi = y.gdn ? ng++ : -1;
    y.qi = y.gdn ? -1 : nq++;
    y.attn_gr = gr(p + "attn_hyper_connection.", true);
    y.mlp_gr = gr(p + "mlp_hyper_connection.", true);
    if (y.gdn) {
      const std::string a = p + "linear_attn.";
      y.in_all = vb_.fp4(a + "in_proj_all"); y.out = vb_.fp4(a + "out_proj.weight");
      y.in_all8 = mx8(a + "in_proj_all"); y.out8 = mx8(a + "out_proj.weight");
      VE_CHECK(y.in_all.n == gdn_all_, "in_proj_all rows %d (expected %d)", y.in_all.n, gdn_all_);
      y.conv = vb_.dev<float>(a + "conv1d.weight"); y.A_log = vb_.dev<float>(a + "A_log");
      y.dt_bias = vb_.dev<float>(a + "dt_bias"); y.gnorm = vb_.dev<float>(a + "norm.weight");
    } else {
      const std::string a = p + "self_attn.";
      y.q = vb_.fp4(a + "q_proj.weight"); y.k = vb_.fp4(a + "k_proj.weight");
      y.v = vb_.fp4(a + "v_proj.weight"); y.o = vb_.fp4(a + "o_proj.weight");
      y.q8 = mx8(a + "q_proj.weight"); y.k8 = mx8(a + "k_proj.weight"); y.v8 = mx8(a + "v_proj.weight");
      y.o8 = mx8(a + "o_proj.weight"); y.idx8 = mx8(a + "indexer.index_qk_proj.weight");
      y.q_norm = vb_.dev<float>(a + "q_norm.weight"); y.k_norm = vb_.dev<float>(a + "k_norm.weight");
      y.idx_qk = vb_.fp4(a + "indexer.index_qk_proj.weight");
      y.idx_qn = vb_.dev<float>(a + "indexer.q_layernorm.weight"); y.idx_kn = vb_.dev<float>(a + "indexer.k_layernorm.weight");
    }
    y.router = vb_.dev<__nv_bfloat16>(p + "mlp.gate.weight");
    y.shared_gate = vb_.dev<float>(p + "mlp.shared_expert_gate.weight");
    std::vector<Fp4Matrix> t(2 * (n_exp_ + 1));
    for (int e = 0; e < n_exp_; e++) {
      t[e] = vb_.fp4(p + "mlp.experts." + std::to_string(e) + ".gate_up");
      t[n_exp_ + 1 + e] = vb_.fp4(p + "mlp.experts." + std::to_string(e) + ".down");
    }
    t[n_exp_] = vb_.fp4(p + "mlp.shared_expert.gate_up");
    t[2 * n_exp_ + 1] = vb_.fp4(p + "mlp.shared_expert.down_proj.weight");
    y.sh_gate_up = t[n_exp_];
    y.sh_down = t[2 * n_exp_ + 1];
    auto* td = static_cast<Fp4Matrix*>(arena_.alloc(t.size() * sizeof(Fp4Matrix)));
    VE_CUDA(cudaMemcpy(td, t.data(), t.size() * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
    y.experts = td;
    if (vb_.has(p + "mlp.experts_input_scale")) y.exp_iscale = vb_.dev<float>(p + "mlp.experts_input_scale");
    if (const char* e = std::getenv("VE_EXPERT_AMAX"); e && p.rfind(P + "layers.", 0) == 0) {
      // calibration test hook: the routed experts' W4A4 activation scales from an amax dump (VE_CALIB_EXPERTS) instead
      // of the weights': amax * VE_EXPERT_AMAX_HEADROOM / (6 * 448), never-routed experts the layer's largest, shared 0
      // (convert_qwen4exp.py --calib writes the same with headroom 1)
      static const Json am = Json::parse_file(e);
      static const float head = std::getenv("VE_EXPERT_AMAX_HEADROOM") ? std::atof(std::getenv("VE_EXPERT_AMAX_HEADROOM")) : 1.f;
      const Json& lj = am["amax"][(size_t)std::atoi(p.c_str() + (P + "layers.").size())];
      VE_CHECK((int)lj.size() == n_exp_ + 1, "VE_EXPERT_AMAX: %zu experts, expected %d", lj.size(), n_exp_ + 1);
      std::vector<float> isc((size_t)(n_exp_ + 1) * 2, 0.f);
      for (int c = 0; c < 2; c++) {
        float mx = 0.f;
        for (int x = 0; x < n_exp_; x++) mx = std::max(mx, (float)lj[x][c].as_double());
        for (int x = 0; x < n_exp_; x++) {
          const float v = (float)lj[x][c].as_double();
          isc[(size_t)x * 2 + c] = (v > 0.f ? v : mx) * head / (6.f * 448.f);
        }
      }
      auto* d = static_cast<float*>(arena_.alloc(isc.size() * sizeof(float)));
      VE_CUDA(cudaMemcpy(d, isc.data(), isc.size() * sizeof(float), cudaMemcpyHostToDevice));
      y.exp_iscale = d;
    }
    return y;
  };
  // expert weight layout: all experts (routed, shared, MTP) share one layout
  experts_native_ = vb_.get(P + "layers.0.mlp.experts.0.gate_up").native;
  for (const char* nm : {"layers.0.mlp.experts.0.down", "layers.0.mlp.shared_expert.gate_up",
                         "layers.0.mlp.shared_expert.down_proj.weight"})
    VE_CHECK(vb_.get(P + nm).native == experts_native_, "mixed expert layouts (%s)", nm);
  for (int l = 0; l < L_; l++)
    layers_.push_back(load_layer(P + "layers." + std::to_string(l) + ".", c["layer_types"][l].as_str() == "linear_attention"));
  if (const char* e = std::getenv("VE_CALIB_EXPERTS")) {   // expert-input amax per layer (see dump_calib)
    calib_path_ = e;
    for (Layer& y : layers_) {
      VE_CUDA(cudaMalloc(&y.calib, (size_t)(n_exp_ + 1) * 2 * sizeof(unsigned)));
      VE_CUDA(cudaMemset(y.calib, 0, (size_t)(n_exp_ + 1) * 2 * sizeof(unsigned)));
    }
  }
  has_mtp_ = vb_.has("mtp.fc_embedding.weight") && !std::getenv("VE_NO_MTP");
  if (has_mtp_) {   // MTP: one QSA decoder layer (own KV/indexer cache slot qi = nq) + input stage + own mixer
    mtp_layer_ = load_layer("mtp.layers.0.", false);
    mtp_mixer_ = gr("mtp.hyper_connection_mixer.", false);
    mtp_fc_e_ = vb_.fp4("mtp.fc_embedding.weight");
    mtp_fc_h_ = vb_.fp4("mtp.fc_hidden.weight");
    mtp_wE_ = vb_.dev<float>("mtp.pre_fc_norm_embedding.weight");
    mtp_wH_ = vb_.dev<float>("mtp.pre_fc_norm_hidden.weight");
  }
  mixer_ = gr(P + "hyper_connection_mixer.", false);
  lm_head_ = vb_.fp4("lm_head.weight");
  vocab_local_ = lm_head_.n;
  vocab_off_ = rank_ * vocab_local_;
  embed_ = vb_.dev<__nv_bfloat16>(P + "embed_tokens.weight");

  {  // PLE (layer index 1)
    const std::string p = P + "layers.1.ple.", e = p + "ple_embedding.";
    vb_.read_host(e + "layer_multipliers", 0, sizeof ple_.mult, ple_.mult);
    vb_.read_host(e + "ngram_heads_vocab_sizes", 0, sizeof ple_.sizes, ple_.sizes);
    vb_.read_host(e + "ngram_heads_offsets", 0, sizeof ple_.offs, ple_.offs);
    vb_.read_host(e + "ngram_embedding.weight_scale_2", 0, 4, &ple_.s2);
    ple_.shard_rows = vb_.get(e + "ngram_embedding.shard_0.weight").shape[0];
    ple_.on_device = ple_on_device(comm);
    std::vector<const uint8_t*> dptr;
    for (int s = 0; vb_.has(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight"); s++) {
      ple_.shard_w.push_back(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
      if (ple_.on_device) {
        dptr.push_back(vb_.dev<uint8_t>(ple_.shard_w.back()));
        dptr.push_back(vb_.dev<uint8_t>(ple_.shard_w.back() + "_scale"));
      } else {
        ple_.shard_codes.push_back(vb_.host_ptr(ple_.shard_w.back()));
        ple_.shard_scales.push_back(vb_.host_ptr(ple_.shard_w.back() + "_scale"));
      }
    }
    if (ple_.on_device) {   // device table of {codes, scales} pointers per shard
      ple_.dev_shards = static_cast<const uint8_t**>(arena_.alloc(dptr.size() * sizeof(void*)));
      VE_CUDA(cudaMemcpy(ple_.dev_shards, dptr.data(), dptr.size() * sizeof(void*), cudaMemcpyHostToDevice));
    } else {
      std::vector<std::string> host;
      for (auto& w : ple_.shard_w) { host.push_back(w); host.push_back(w + "_scale"); }
      vb_.prefetch_host_async(host);   // ~29 GB into page cache in the background
    }
    ple_.key = vb_.dev<__nv_bfloat16>(p + "key_proj.weight");
    ple_.value = vb_.dev<__nv_bfloat16>(p + "value_proj.weight");
    ple_.norm_key = vb_.dev<float>(p + "norm_key.weight");
    ple_.norm_query = vb_.dev<float>(p + "norm_query.weight");
    ple_.norm_conv = vb_.dev<float>(p + "norm_conv.weight");
    ple_.conv = vb_.dev<float>(p + "conv1d.weight");
    {   // f16 fragment-layout copies of the bf16 projections for the tensor-core GEMM (exact unless out of f16 range)
      unsigned* bad = static_cast<unsigned*>(dalloc(arena_, 4));
      auto pack = [&](const __nv_bfloat16* w, int N, int K, float& oscale, int perm_s = 0) {
        unsigned* mx = static_cast<unsigned*>(dalloc(arena_, 4));
        f16w::absmax<<<256, 256>>>(w, (size_t)N * K, mx);
        unsigned mbits = 0;
        VE_CUDA(cudaMemcpy(&mbits, mx, 4, cudaMemcpyDeviceToHost));
        float m; std::memcpy(&m, &mbits, 4);
        const float scale = std::ldexp(1.f, (int)std::floor(std::log2(32768.f / std::max(m, 1e-30f))));
        oscale = 1.f / scale;   // exact: power of two
        __half* out = static_cast<__half*>(arena_.alloc((size_t)N * K * 2));
        const size_t threads = (size_t)N * K / 8;
        f16w::pack<<<(unsigned)((threads + 255) / 256), 256>>>(w, N, K, scale, out, bad, perm_s);
        return out;
      };
      ple_.key16 = pack(ple_.key, w_, d_, ple_.key16_os);
      ple_.value16 = pack(ple_.value, d_, d_, ple_.value16_os);
      // MoE routers for the prefill path: tensor-core GEMM on exact f16 copies of the bf16 weights
      for (auto& y : layers_) y.router16 = pack(y.router, n_exp_, d_, y.router16_os);
      // gated residuals for the prefill path: exact bf16 weights on tensor cores (decode keeps NVFP4)
      auto pack_gr = [&](GR& g) {
        if (!g.dinj_bf) return;
        g.dinj16 = pack(g.dinj_bf, GR_DINJ_ROWS, w_, g.dinj16_os);
        g.up16 = pack(g.up_bf, w_, hc_lowrank_, g.up16_os, S);   // stream-interleaved rows for the fused GR read
      };
      for (auto& y : layers_) { pack_gr(y.attn_gr); pack_gr(y.mlp_gr); }
      pack_gr(mixer_);
      unsigned nb = 0;
      VE_CUDA(cudaMemcpy(&nb, bad, 4, cudaMemcpyDeviceToHost));
      if (nb) std::fprintf(stderr, "[qwen4exp] PLE projections: %u bf16 values not exact in f16\n", nb);
    }
  }

  // opt-in recurrent-depth loop (VE_Q4_LOOP): loads adapter and reserves extra per-pass GDN / QSA state indices
  for (auto& y : layers_) {
    y.gi_pass = {y.gi};
    y.qi_pass = {y.qi};
  }
  if (const char* e = std::getenv("VE_Q4_LOOP"); e && *e) {
    load_loop_adapter(e);
    for (int p = 1; p < loop_depth_; p++) {
      for (int l = loop_core_start_; l < loop_core_end_; l++) {
        if (layers_[l].gdn) layers_[l].gi_pass.push_back(ng++);
        else layers_[l].qi_pass.push_back(nq++);
      }
    }
    if (loop_depth_ > 1 || (loop_kind_ == 2 && loopus_k1_on_)) {
      for (auto f : {q4_loop::shared_gate_up_lora<true>, q4_loop::shared_gate_up_lora<false>})
        VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
      for (auto f : {q4_loop::shared_down_add_lora<true>, q4_loop::shared_down_add_lora<false>})
        VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
    }
  }

  // state
  const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qsa_h_, qsa_kv_};
  const int TOKF = dm.tok_floats();
  // per-sequence state, [slot][...] (VE_SLOTS sequences at once; ~0.6 GB per slot and rank with two ranks)
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::atoi(e);
  VE_CHECK(nslots_ >= 1 && nslots_ <= MAX_SEQ_SLOTS, "VE_SLOTS must be 1..%d", MAX_SEQ_SLOTS);
  const size_t nal = nslots_ + 1;   // + the pad slot: padding rows of batched decode steps (results unused)
  sh_.assign(nal, SlotHost{});
  rope_grids_.assign(nal, {});
  for (auto& x : sh_) x.ple_hist = {eos_, eos_};   // n-gram history starts as <|endoftext|> x2 (research/08 §3.4)
  sl_S_ = (size_t)ng * gdn_nv_ * GDN_HD * GDN_HD;
  sl_ring_ = (size_t)ng * CONV_RING * dm.conv();
  sl_tok_ = (size_t)ng * 2 * MAX_R * TOKF;
  sl_tab_ = (size_t)ng * 2 * MAX_R;
  sl_ik_ = (size_t)nq * qsa::IK_RING * qsa::ID;
  sl_ple_ = (size_t)PLE_RING * w_;
  gdn_S_ = static_cast<float*>(dalloc(arena_, nal * sl_S_ * 4));
  gdn_conv_ring_ = static_cast<float*>(dalloc(arena_, nal * sl_ring_ * 4));
  gdn_tok_ = static_cast<float*>(dalloc(arena_, nal * sl_tok_ * 4));
  gdn_tok_pf_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * TOKF * 4));
  {
    std::vector<GdnToken> pf(mr_);
    for (int i = 0; i < mr_; i++) {
      const float* base = gdn_tok_pf_ + (size_t)i * TOKF;
      pf[i].q = base; pf[i].k = base + gdn_nk_ * GDN_HD; pf[i].v = base + 2 * gdn_nk_ * GDN_HD;
      pf[i].g = pf[i].v + gdn_nv_ * GDN_HD; pf[i].beta = pf[i].g + gdn_nv_;
    }
    gdn_tables_pf_ = static_cast<GdnToken*>(arena_.alloc(pf.size() * sizeof(GdnToken)));
    VE_CUDA(cudaMemcpy(gdn_tables_pf_, pf.data(), pf.size() * sizeof(GdnToken), cudaMemcpyHostToDevice));
  }
  {
    std::vector<GdnToken> tabs(nal * sl_tab_);   // [slot][gdn layer][2][MAX_R] -> gdn_tok_ (same order)
    for (size_t i = 0; i < tabs.size(); i++) {
      const float* base = gdn_tok_ + i * TOKF;
      tabs[i].q = base; tabs[i].k = base + gdn_nk_ * GDN_HD; tabs[i].v = base + 2 * gdn_nk_ * GDN_HD;
      tabs[i].g = tabs[i].v + gdn_nv_ * GDN_HD; tabs[i].beta = tabs[i].g + gdn_nv_;
    }
    gdn_tables_ = static_cast<GdnToken*>(arena_.alloc(tabs.size() * sizeof(GdnToken)));
    VE_CUDA(cudaMemcpy(gdn_tables_, tabs.data(), tabs.size() * sizeof(GdnToken), cudaMemcpyHostToDevice));
  }
  ple_ring_ = static_cast<float*>(dalloc(arena_, nal * sl_ple_ * 4));
  if (has_mtp_) {
    h_mtp_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * w_ * 4));
    mtp_hn_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * w_ * 2));
    mtp_chain_ = static_cast<float*>(dalloc(arena_, nal * w_ * 4));
    x16_lastm_ = static_cast<__half*>(dalloc(arena_, (size_t)MAX_SEG * d_ * 2));
    mtp_logits_m_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_SEG * vocab_local_ * 4));
    mtp_dm_ = static_cast<int*>(dalloc(arena_, MAX_SEG * 4));
    mtp_cm_ = static_cast<float*>(dalloc(arena_, MAX_SEG * 4));
    mtp_in_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * w_ * 4));
    mtp_logits_ = static_cast<float*>(dalloc(arena_, (size_t)vocab_local_ * 4));
    mtp_draft_dev_ = static_cast<int*>(dalloc(arena_, 8));   // [draft, top-1 probability (float bits)]
  }
  {  // sparse QSA state and workspaces
    float inv[32];
    qsa::rope_inv_freq(theta_, inv);
    rope_inv_freq_ = static_cast<float*>(dalloc(arena_, sizeof inv));
    VE_CUDA(cudaMemcpy(rope_inv_freq_, inv, sizeof inv, cudaMemcpyHostToDevice));
    ik_ring_ = static_cast<float*>(dalloc(arena_, nal * sl_ik_ * 4));
    iqn_ = static_cast<float*>(dalloc(arena_, (size_t)qsa::MAX_ROWS * qsa::IH * qsa::ID * 4));
    // token lists of a whole chunk (the fast-prefill attention runs once after all indexer sub-calls)
    tok_cnt_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4));
    tok_idx_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * TOK_LD * 4));
    VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_tc<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::PF_SMEM));
    VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_tc<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::PF_SMEM));
    VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_grp<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::pg_smem<12>()));
    VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_grp<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::pg_smem<8>()));
    u_cnt_ = static_cast<int*>(dalloc(arena_, (size_t)(mr_ / qsa::UG + 1) * 4));
    u_idx_ = static_cast<int*>(dalloc(arena_, (size_t)(mr_ / qsa::UG + 1) * qsa::UL * 4));
    u_msk_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)(mr_ / qsa::UG + 1) * qsa::UL));
    att_part_ = static_cast<float*>(dalloc(arena_, qsa::part_floats(qsa::MAX_ROWS) * 4));
  }

  // scratch (sized for prefill chunks of MAX_ROWS rows; the decode-MoE slot buffers only for MAX_R)
  const size_t F = (size_t)mr_ * std::max(gdn_all_, 12288) * 4;
  cand_local_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4));
  cand_remote_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * ops::SAMPLE_K * 2 * 4));
  gr_part_ = static_cast<float*>(dalloc(arena_, (size_t)GR_KBLOCKS * mr_ * GR_DINJ_ROWS * 4));
  h_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * w_ * 4));
  if (loop_depth_ > 1 || (loop_kind_ == 2 && loopus_k1_on_)) {
    h_anchor_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * w_ * 4));
    h_prev_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * w_ * 4));
  }
  f_a = static_cast<float*>(dalloc(arena_, F)); f_b = static_cast<float*>(dalloc(arena_, F));
  f_c = static_cast<float*>(dalloc(arena_, F)); f_d = static_cast<float*>(dalloc(arena_, F));
  y_ = static_cast<float*>(dalloc(arena_, F));
  f_e = static_cast<float*>(dalloc(arena_, (size_t)mr_ * qsa::IQK * 4));
  logits_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_DEC * vocab_local_ * 4));
  ple_gates_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * S * 4));
  if (const char* e = std::getenv("VE_FQ_DENSE")) fq_dense_ = std::atoi(e) != 0;   // MXFP8 activation emulation
  if (const char* e = std::getenv("VE_PREFILL_FP8")) prefill_fp8_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_PREFILL_A4")) prefill_a4_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_ATTN8")) attn8_ = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_SP")) sp_ = std::atoi(e) != 0;
  if (std::getenv("VE_NO_GRAPHS")) use_graphs_ = false;   // debugging: every step launched eagerly
  if (const char* e = std::getenv("VE_FAST_MASK")) fast_mask_ = std::atoi(e);   // quality attribution (default all)
  if (const char* e = std::getenv("VE_AR16")) ar16_ = std::atoi(e) != 0;          // f16 all-reduce in fast prefill
  if (const char* e = std::getenv("VE_EMU_AR16")) emu_ar16_ = std::atoi(e) != 0;  // its single-rank emulation
  if (!experts_native_) prefill_a4_ = false;   // older weights: expert layout without native FP4 fragments
  if (!prefill_fp8_) prefill_a4_ = false;      // exact mode: prefill numerics must equal decode (W4A16 experts)
  // fp32 all-reduce partials (exact mode, VE_AR16=0) are twice the f16 bytes the comm slot is sized for
  // (MAX_ROWS / 2 rows of fp32): cap the prefill chunk at that
  if (tp_ > 1 && !(prefill_fp8_ && ar16_) && mr_ > MAX_ROWS / 2) mr_ = MAX_ROWS / 2;
  if (prefill_a4_) {   // packed NVFP4 activations per (row, expert) pair
    aq_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * (topk_ + 1) * d_ / 2));
    aqs_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * (topk_ + 1) * a4::qs_ld(d_)));
    std::fprintf(stderr, "[qwen4exp] fast prefill: routed experts W4A4 (native FP4 tensor cores)\n");
  }
  xq8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * 12288));
  xs8_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * 12288 / 32));
  if (const char* e = std::getenv("VE_FQ_EXPERTS")) fq_experts_ = std::atoi(e);   // bit 0: gate_up input, bit 1: down input
  if (fq_experts_) {
    xq_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * (topk_ + 1) * d_ * 2));
    std::fprintf(stderr, "[qwen4exp] W4A4 expert emulation in prefill (NVFP4 activations, calibrated input scales)\n");
  }
  if (tp_ > 1) {   // both ranks must issue the same kernels and collectives: same protocol version and modes
    char fp[256] = {}, peer[256] = {};
    std::snprintf(fp, sizeof fp, "proto %d d %d slots %d sp %d pipe %d/%d fp8 %d a4 %d ar16 %d attn8 %d mask %d mr %d fq %d/%d loop %d/%d/%d/%.3f/%d/%d",
                  PROTO_VERSION, d_, nslots_, (int)sp_, (int)pipe_enabled(), pipe_min(), (int)prefill_fp8_, (int)prefill_a4_, (int)ar16_,
                  (int)attn8_, fast_mask_, mr_, (int)fq_dense_, fq_experts_, loop_kind_, loop_depth_, loop_core_start_, loop_omega_,
                  (int)loop_zero_, (int)loopus_k1_on_);
    if (rank_ == 0) { comm_->send_host(fp, sizeof fp); comm_->recv_host(peer, sizeof peer); }
    else { comm_->recv_host(peer, sizeof peer); comm_->send_host(fp, sizeof fp); }
    VE_CHECK(!std::strcmp(fp, peer), "rank mismatch (rebuild both nodes / same VE_* modes): this rank '%s', peer '%s'", fp, peer);
  }
  steer_.init(L_, d_, mr_, nslots_);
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
  union_cnt_ = static_cast<unsigned*>(dalloc(arena_, 4));   // zeroed; reset by route_rows' last block
  ysum_ = static_cast<float*>(dalloc(arena_, (size_t)mr_ * d_ * 4));   // trace only: summed block outputs   // prefill keeps only its last row
  gate_ = static_cast<float*>(dalloc(arena_, mr_ * S * 4));
  slot_w_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_SLOTS * MAX_R * 4));
  partial_ = static_cast<float*>(dalloc(arena_, (size_t)MAX_SLOTS * MAX_R * d_ * 4));
  x16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * 12288 * 2));
  ve::l2::pin_stream(st_, x16_, 16ull << 20, "qwen4exp");
  hn16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * w_ * 2));
  m16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * 12288 * 2));
  t16_ = static_cast<__half*>(dalloc(arena_, (size_t)mr_ * 12288 * 2));
  moe_h_ = static_cast<__half*>(dalloc(arena_, (size_t)MAX_SLOTS * MAX_R * inter_ * 2));
  n_slots_ = static_cast<int*>(dalloc(arena_, 4));
  slot_expert_ = static_cast<int*>(dalloc(arena_, MAX_SLOTS * 4));
  row_slot_ = static_cast<int*>(dalloc(arena_, MAX_R * 11 * 4));
  argmax_dev_ = static_cast<int*>(dalloc(arena_, mr_ * 4));
  pick_pos_dev_ = static_cast<int*>(dalloc(arena_, 4));
  nsnap_ = 2 * nslots_;
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::atoi(e);
  snap_sz_ = sl_S_ + sl_ring_ + sl_tok_ + sl_ik_ + sl_ple_ + (size_t)vocab_local_ + w_;
  if (nsnap_ > 0) snaps_ = static_cast<float*>(dalloc(arena_, (size_t)nsnap_ * snap_sz_ * 4));
  snap_host_.assign(nsnap_, SnapHost{});
  rs_dev_ = static_cast<ops::RowSample*>(dalloc(arena_, MAX_DEC * sizeof(ops::RowSample)));
  const int NP = mr_ * (topk_ + 1);
  pair_expert_ = static_cast<int*>(dalloc(arena_, NP * 4));
  pair_w_ = static_cast<float*>(dalloc(arena_, NP * 4));
  n_groups_ = static_cast<int*>(dalloc(arena_, 4));
  group_expert_ = static_cast<int*>(dalloc(arena_, NP * 4));
  group_off_ = static_cast<int*>(dalloc(arena_, NP * 4));
  group_cnt_ = static_cast<int*>(dalloc(arena_, NP * 4));
  pair_list_ = static_cast<int*>(dalloc(arena_, NP * 4));
  hpair_ = static_cast<__half*>(dalloc(arena_, (size_t)NP * inter_ * 2));
  ypair_ = static_cast<float*>(dalloc(arena_, (size_t)NP * d_ * 4));
  in_dev_ = static_cast<int*>(dalloc(arena_, IN_INTS * 4));
  pend_ = in_dev_ + IN_CTL + CTL_PEND;
  ctl_b_ = in_dev_ + IN_CTL + CTL_INTS;
  x16_last_ = static_cast<__half*>(dalloc(arena_, (size_t)d_ * 2));
  VE_CUDA(cudaMallocHost(&in_host_, IN_INTS * 4));
  std::fill(in_host_, in_host_ + IN_INTS, 0);
  VE_CUDA(cudaMallocHost(&ple_rows_host_, (size_t)mr_ * 16 * ple_rb_));
  ple_rows_dev_ = static_cast<uint8_t*>(dalloc(arena_, (size_t)mr_ * 16 * ple_rb_));
  {   // vision (VE_VISION=<dir>, rank 0 encodes; the follower only takes the rows) and the image-row staging buffers
    img_stage_ = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)mr_ * d_ * 2));
    img_rows_ = static_cast<int*>(dalloc(arena_, (size_t)mr_ * 4));
    if (rank_ == 0)
      if (const char* e = std::getenv("VE_VISION"); e && *e) {
        const char* mt = std::getenv("VE_VISION_MAX_TOKENS");
        vis_ = std::make_unique<VisionTower>(e, arena_, loader_, mt ? std::atoi(mt) : 8000);
        VE_CHECK(vis_->out_dim() == d_, "VE_VISION: embedding width %d, the model's is %d", vis_->out_dim(), d_);
      }
  }
  nq_tot_ = nq;
  if (const char* e = std::getenv("VE_PREFIX_DISK"); e && *e && nsnap_ > 0) {
    const std::string key = "qwen4exp persist 1 L" + std::to_string(L_) + " d" + std::to_string(d_) + " tp" + std::to_string(tp_) +
                            " mtp" + std::to_string((int)has_mtp_) + " fp8" + std::to_string((int)prefill_fp8_) +
                            " a4" + std::to_string((int)prefill_a4_) + " ar16" + std::to_string((int)ar16_) +
                            " " + pfile::base_dir_name(dir);
    pdir_ = pfile::make_dir(e, key);
    if (!pdir_.empty()) {
      VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
      pok_ = static_cast<float*>(dalloc(arena_, 64));
      std::fprintf(stderr, "[qwen4exp] prefix cache on disk: %s (rank %d)\n", pdir_.c_str(), rank_);
    } else {
      std::fprintf(stderr, "[qwen4exp] VE_PREFIX_DISK: cannot create dir under %s, off\n", e);
    }
  }
  size_context(nq);   // last: the KV caches take what the rest leaves
  std::fprintf(stderr, "[qwen4exp] %d layers (%d GDN, %d QSA%s), arena %.2f GB used / %.2f GB reserved\n", L_, ng, nq,
               has_mtp_ ? " incl. MTP" : "", arena_.used() / 1e9, arena_.reserved() / 1e9);
}

// MemAvailable of this node in bytes (/proc/meminfo; 0 if unreadable). On GB10 device allocations and the page cache
// share the same LPDDR5x, so this is what is left for more device memory (research/04: not cudaMemGetInfo).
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

// Context window and its caches. The window is the model's native one (config max_position_embeddings; VE_MAX_POS
// asks for less), reduced to what fits in what the rest of the model left on this rank: the arena's remaining
// capacity, and MemAvailable less VE_MEM_RESERVE_GB (default 4: the server process, CUDA graphs and the OS), for the
// slots' KV caches and pooled indexer keys plus the shared block scores. Two ranks take the smaller of both windows.
// Layout per QSA layer (layer-major): [slot][max_pos][kv][256] for the real slots, then PAD_POS positions of the pad
// slot (batched decode padding rows sit at positions < MAX_DEC), so the pad slot does not cost a whole window.
void Qwen4Exp::size_context(int nq) {
  const Json& c = vb_.config();
  const int native = c.has("max_position_embeddings") ? (int)c["max_position_embeddings"].as_int() : 32768;
  int want = native;
  if (const char* e = std::getenv("VE_MAX_POS"); e && *e) want = std::min(native, std::atoi(e));
  const size_t E = (size_t)qsa_kv_ * QSA_HD;                            // K (or V) halves per position and layer
  const size_t per_pos = (size_t)nslots_ * nq * (2 * E * 2 + qsa::ID * 2 / 4)   // K + V, pooled keys (1 per 4 positions)
                         + (size_t)qsa::MAX_ROWS * 4 / 4;                         // block scores [64 rows][max_pos / 4]
  const size_t fixed = (size_t)nq * (2 * PAD_POS * E * 2 + (PAD_POS / 4) * qsa::ID * 2) + (64ull << 20);   // pad, align
  const char* r = std::getenv("VE_MEM_RESERVE_GB");
  const double reserve = (r ? std::atof(r) : 4.0) * 1e9;
  const size_t arena_room = arena_.cap() > arena_.reserved() ? arena_.cap() - arena_.reserved() : 0;
  const size_t avail = mem_available();
  const double mem_room = avail ? (double)avail - reserve : 1e30;   // no /proc/meminfo: the arena alone
  const double room = std::min((double)arena_room, mem_room);
  long long fit = room > (double)fixed ? (long long)((room - (double)fixed) / (double)per_pos) : 0;
  long long mp = std::min<long long>(want, fit) / 512 * 512;
  if (tp_ > 1) {   // both ranks must hold the same window
    long long peer = 0;
    if (rank_ == 0) { comm_->send_host(&mp, sizeof mp); comm_->recv_host(&peer, sizeof peer); }
    else { comm_->recv_host(&peer, sizeof peer); comm_->send_host(&mp, sizeof mp); }
    mp = std::min(mp, peer);
  }
  VE_CHECK(mp >= 4096, "context window of %lld positions: %.1f GB fit for %d slots (arena room %.1f GB, MemAvailable %.1f GB "
           "less %.1f reserved); lower VE_SLOTS or VE_MEM_RESERVE_GB, or raise VE_ARENA_GB", mp, room / 1e9, nslots_,
           arena_room / 1e9, avail / 1e9, reserve / 1e9);
  max_pos_ = (int)mp;
  sl_kv_ = (size_t)max_pos_ * E;
  kv_ls_ = (size_t)nslots_ * sl_kv_ + (size_t)PAD_POS * E;
  sl_kblk_ = (size_t)(max_pos_ / 4) * qsa::ID;
  kblk_ls_ = (size_t)nslots_ * sl_kblk_ + (size_t)(PAD_POS / 4) * qsa::ID;
  // one allocation (one exact arena chunk: the room above is what it may take, without chunk rounding)
  const size_t kv_b = (size_t)nq * kv_ls_ * 2, kb_b = (size_t)nq * kblk_ls_ * 2;
  const size_t sc_b = (size_t)qsa::MAX_ROWS * (max_pos_ / 4) * 4;
  uint8_t* base = static_cast<uint8_t*>(dalloc(arena_, 2 * kv_b + kb_b + sc_b));
  kcache_ = reinterpret_cast<__half*>(base);
  vcache_ = reinterpret_cast<__half*>(base + kv_b);
  kblk_ = reinterpret_cast<__half*>(base + 2 * kv_b);
  idx_scores_ = reinterpret_cast<float*>(base + 2 * kv_b + kb_b);
  std::fprintf(stderr, "[qwen4exp] context %d positions (native %d%s): %d slots x %.2f GB KV + pooled keys; room %.1f GB "
               "(arena %.1f, MemAvailable %.1f less %.1f reserved)%s\n", max_pos_, native, want < native ? ", VE_MAX_POS" : "",
               nslots_, (double)max_pos_ * nq * (2 * E * 2 + qsa::ID * 2 / 4) / 1e9, room / 1e9, arena_room / 1e9, avail / 1e9,
               reserve / 1e9, max_pos_ < want ? " -- limited by memory" : "");
}

// ------------------------------------------------------------------------------------------------
template <int R>
void Qwen4Exp::set_attrs() {
  if (attrs_set_[R]) return;
  constexpr int RS = R < GEMM_SLICE ? R : GEMM_SLICE;
  const int sm = (int)fp4_smem<RS>();
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<RS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_splitk<RS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  if constexpr (R > GEMM_SLICE) {   // the decode-sized helpers used for the last row / router slices
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
  }
  if constexpr (R <= MAX_R) {
    VE_CUDA(cudaFuncSetAttribute(fp4_moe_gate_up<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    VE_CUDA(cudaFuncSetAttribute(fp4_moe_down<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    VE_CUDA(cudaFuncSetAttribute(fp4_moe_gate_up<R, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    VE_CUDA(cudaFuncSetAttribute(fp4_moe_down<R, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
  } else {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
    VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM));
    for (auto f : {moe::grouped_gate_up_wide<false>, moe::grouped_gate_up_wide<true>})
      VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
    for (auto f : {moe::grouped_down_wide<false>, moe::grouped_down_wide<true>})
      VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  }
  attrs_set_[R] = true;
}

template <int R>
void Qwen4Exp::gemm(const Fp4Matrix& m, const __half* x, float* y) {
  // R <= DENSE_MAX: register-tiled direct kernel (weights straight from global, up to 2 n8 tiles); larger R share
  // a staged activation tile across 128 weight rows (wide kernel; measured faster from 24 rows on)
  if constexpr (R <= DENSE_MAX) {
    launch_pdl(fp4_gemm_dense<R>, dim3(m.n / 16), dim3(FP4_THREADS), fp4_smem<R>(), st_, m, x, y);
  } else {   // wide prefill GEMM: 128 weight rows share one staged 64-row activation tile (bit-identical sums)
    fp4_gemm_wide<<<dim3((R + 63) / 64, (m.n + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(m, x, R, y);
  }
}

template <int R>
void Qwen4Exp::quant8(const __half* x, int k) {
  const size_t n = (size_t)R * k;
  fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
}

template <int R>
void Qwen4Exp::gemm8(const Mx8Matrix& m, float* y) {
  if constexpr (R <= MAX_R) {
    launch_pdl(fp8::gemm_dec<R>, dim3(m.n / 16), dim3(128), 0, st_, m, (const uint8_t*)xq8_, (const uint8_t*)xs8_, y);
    return;
  }
  fp8::gemm_wide<<<dim3((R + 63) / 64, (m.n + fp8::MT * 16 - 1) / (fp8::MT * 16)), fp8::MT * fp8::CS * 32, fp8::SMEM, st_>>>(
      m, xq8_, xs8_, R, y);
}

template <int R>
void Qwen4Exp::gr_read(const Scratch& sc, const GR& g, const float* h, __half* x16, float* gate, bool hn_ready) {
  const int ND = hc_lowrank_;   // down rows; inject logits follow at [ND, ND + 4)
  const int ld = g.down_inject.n;
  if (!hn_ready)   // otherwise the preceding gr_write_norm already wrote sc.hn16 with g.norm
    ops::group_rmsnorm_f16<<<dim3(R, S), 256, 0, st_>>>(h, g.norm, sc.hn16, w_, d_, eps_);
  // split K over blocks (fills the GPU for this down_inject matrix); the same split for every R keeps prefill
  // chunks bit-identical to decode steps
  const int kb = GR_KBLOCKS;
  if (!dec_rows(R) && prefill_fp8_ && (fast_mask_ & 4) && g.dinj16) {   // fast prefill: exact bf16 weights, tensor cores
    f16w::launch_tile(g.dinj16, GR_DINJ_ROWS, w_, sc.hn16, R, sc.gr_part, g.dinj16_os, st_);
    ops::gr_down_act<<<(R * ND + 255) / 256, 256, 0, st_>>>(sc.gr_part, 1, R, GR_DINJ_ROWS, ND, sc.m16,
                                                             g.has_inject ? gate : nullptr, S);
    f16w::launch_tile_mix(g.up16, w_, ND, sc.m16, R, g.up16_os, sc.hn16, x16, d_, st_);
    return;
  }
  if constexpr (R <= DENSE_MAX) {
    launch_pdl(fp4_gemm_splitk<R>, dim3(ld / 16, kb), dim3(FP4_THREADS), fp4_smem<R>(), st_, g.down_inject,
               (const __half*)sc.hn16, sc.gr_part, R);
  } else {
    fp4_gemm_wide<<<dim3((R + 63) / 64, (ld + WIDE_ROWS - 1) / WIDE_ROWS, kb), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(
        g.down_inject, sc.hn16, R, sc.gr_part);
  }
  ops::gr_down_act<<<(R * ND + 255) / 256, 256, 0, st_>>>(sc.gr_part, kb, R, ld, ND, sc.m16);
  gemm<R>(g.up, sc.m16, sc.f_b);                                      // [R][w_]
  ops::gr_mix<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(sc.f_b, sc.hn16, sc.gr_part, ld, ND, kb, R, x16,
                                                          g.has_inject ? gate : nullptr, d_, S);
}

void Qwen4Exp::emit(const std::string& name, const float* p, size_t n) {
  if (!trace) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  const int row = std::min(trace_row, std::max(cur_trace_R_ - 1, 0));
  trace(name, p + (size_t)row * n, n);
}

// Host part of a step: everything that depends on token values or host-side history.
void Qwen4Exp::host_prep(const std::vector<int>& tokens, int pos0, int n_real) {
  const auto t_host = std::chrono::steady_clock::now();
  struct Acc { double& ms; int& n; std::chrono::steady_clock::time_point t;
               ~Acc() { ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); n++; } }
      acc_host{host_prep_ms_total, host_prep_calls, t_host};
  const int R = (int)tokens.size();
  VE_CHECK(pos0 + R <= max_pos_, "context %d exceeds max_pos %d", pos0 + R, max_pos_);
  VE_CUDA(cudaStreamSynchronize(st_));   // the previous step's graph may still read the pinned staging buffers
  VE_CHECK(R <= mr_, "R=%d exceeds the prefill chunk cap %d", R, mr_);
  VE_CHECK(n_img_ == 0 || R > MAX_R, "image rows in a %d-row step: images need a prefill chunk (more than %d rows)", R, MAX_R);
  fill_rows(0, slot_, pos0, R, tokens);
  fill_ctl({0}, {R}, {slot_}, pos0 + n_real);   // pend: positions >= this are padding
  ple_prep(0, slot_, tokens, n_real);
}

// rows [r0, r0 + R) of the step: tokens, positions pos0.., the sequence's slot and its segment start
void Qwen4Exp::fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens) {
  for (int r = 0; r < R; r++) {
    in_host_[r0 + r] = tokens[r];
    in_host_[MR + r0 + r] = pos0 + r;
    in_host_[2 * MR + r0 + r] = slot;
    in_host_[3 * MR + r0 + r] = pos0;
  }
  // 3D rope offsets (kernels/seq.cuh row_rope) of every row and of its indexer block's first position
  const std::vector<int>& g = rope_grids_[slot];
  int* ro = in_host_ + (ROW_RT + 1) * MR + r0;   // (+1: rows are addressed relative to the pos array)
  int* bo = in_host_ + (ROW_BT + 1) * MR + r0;
  for (int k = 0; k < 3; k++) {
    std::fill(ro + k * MR, ro + k * MR + R, 0);
    std::fill(bo + k * MR, bo + k * MR + R, 0);
  }
  if (g.empty()) return;
  // grids (pos, gh, gw): t = h = w = pos + shift at text positions; the grid's rows / columns add to h / w; after a
  // grid the rope position advances by max(gh, gw) instead of gh * gw (transformers' get_rope_index)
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
    if (pos0 + r >= 3) {
      rope(pos0 + r - 3, o);
      for (int k = 0; k < 3; k++) bo[k * MR + r] = o[k];
    }
  }
}

// ctl blocks A and B (kernels/seq.cuh) for the step's segments; pending rows / buffers from the slots' host state
void Qwen4Exp::fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots, int pend) {
  int* c = in_host_ + IN_CTL;
  std::fill(c, c + 2 * CTL_INTS, 0);
  const int nseg = (int)first.size();
  VE_CHECK(nseg >= 1 && nseg <= MAX_SEG, "%d segments", nseg);
  c[CTL_PEND] = pend;
  c[CTL_NSEG] = nseg;
  c[CTL_NIMG] = n_img_;   // image rows staged for this step (stage_images), then consumed
  n_img_ = 0;
  for (int s = 0; s < nseg; s++) {
    const SlotHost& x = sh_[slots[s]];
    c[CTL_SFIRST + s] = first[s]; c[CTL_SLEN + s] = len[s]; c[CTL_SSLOT + s] = slots[s];
    c[CTL_SP + s] = x.gdn_pending; c[CTL_SBUF + s] = x.gdn_buf;
    c[CTL_SLOTBUF + slots[s]] = x.gdn_buf;
  }
  c[CTL_P] = c[CTL_SP]; c[CTL_BUF] = c[CTL_SBUF];
  int* b = c + CTL_INTS;   // B: the second half of a pipelined prefill (A committed the pending rows)
  std::memcpy(b, c, CTL_INTS * 4);
  b[CTL_P] = 0;
  for (int s = 0; s < nseg; s++) b[CTL_SP + s] = 0;
}

// PLE n-gram hash (research/08 §3.4) + row gather from the host-resident table, rows [r0, r0 + |tokens|) of the
// step, extending the slot's n-gram history by the real rows
void Qwen4Exp::ple_prep(int r0, int slot, const std::vector<int>& tokens, int n_real) {
  std::vector<int>& hist = sh_[slot].ple_hist;
  const int R = (int)tokens.size();
  for (int i = 0; i < R; i++) {
    const int r = r0 + i;
    const int64_t t = tokens[i];
    const int64_t x1 = hist[hist.size() - 1];
    const int64_t x2 = x1 == eos_ ? eos_ : hist[hist.size() - 2];
    const int64_t bigram = (t * ple_.mult[0]) ^ (x1 * ple_.mult[1]);
    const int64_t trigram = bigram ^ (x2 * ple_.mult[2]);
    for (int hd = 0; hd < 16; hd++) {
      const int64_t row = (hd < 8 ? bigram : trigram) % ple_.sizes[hd] + ple_.offs[hd];
      if (ple_.on_device) {   // the step graph gathers the row (q4::ple_gather_dequant)
        reinterpret_cast<int64_t*>(ple_rows_host_)[(size_t)r * 16 + hd] = row;
        continue;
      }
      const int64_t shard = row / ple_.shard_rows, local = row % ple_.shard_rows;
      uint8_t* dst = ple_rows_host_ + ((size_t)r * 16 + hd) * ple_rb_;
      std::memcpy(dst, ple_.shard_codes[shard] + local * ple_cb_, ple_cb_);
      std::memcpy(dst + ple_cb_, ple_.shard_scales[shard] + local * ple_sb_, ple_sb_);
    }
    hist.push_back((int)t);
  }
  hist.resize(hist.size() - (R - n_real));   // padding rows are not part of the n-gram history
}

// copies the staged step input of R rows (the row arrays + both ctl blocks)
void Qwen4Exp::stage_in(int R) {   // the row arrays' first R entries in one copy
  VE_CUDA(cudaMemcpy2DAsync(in_dev_, (size_t)MR * 4, in_host_, (size_t)MR * 4, (size_t)R * 4, STEP_ROW_ARRAYS,
                            cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(in_dev_ + IN_CTL, in_host_ + IN_CTL, 2 * CTL_INTS * 4, cudaMemcpyHostToDevice, st_));
}

// One decoder layer (attention/GDN block + MoE block) on residual streams h [R][W]; shared by the main layers
// and the MTP layer (which is a QSA layer with its own cache slot y.qi).
// Block output sc.y (a partial sum per rank when tp > 1) -> all-reduce finish + residual write + the RMSNorm of
// the next GR read, fused into one kernel (gr_write_norm). posted: the all-reduce was already posted.
void Qwen4Exp::launch_gr_write_norm(dim3 grid, float* h, const float* gate, const float* y, const CommFinish& cf,
                                    const float* norm, __half* hn, float* y_sum, int spb) {
  if (d_ == 2048)
    q4::gr_write_norm<2048><<<grid, 256, 0, st_>>>(h, gate, y, cf, norm, hn, eps_, y_sum, spb);
  else
    q4::gr_write_norm<2560><<<grid, 256, 0, st_>>>(h, gate, y, cf, norm, hn, eps_, y_sum, spb);
}

template <int R>
void Qwen4Exp::block_write(const Scratch& sc, float* h, const float* norm, bool posted, const std::string& name) {
  CommFinish cf;
  const bool ar16 = !dec_rows(R) && prefill_fp8_ && ar16_;   // fast prefill: f16 partials on the wire
  if (tp_ > 1) {
    if (!posted) {
      if (ar16) comm_->allreduce_post_f16(sc.y, (size_t)R * d_, st_);
      else comm_->allreduce_post(sc.y, (size_t)R * d_, st_);
    }
    cf = comm_->finish_desc(ar16);
  } else if (ar16 && emu_ar16_) {
    cf.f16 = 1;   // single-rank quality emulation: round the block output to f16
  }
  constexpr int spb = R >= 64 ? S : 1;   // decode: 4 blocks per row (latency); prefill: one block reads y once
  launch_gr_write_norm(dim3(S / spb, R), h, sc.gate, sc.y, cf, norm, sc.hn16, trace ? ysum_ : nullptr, spb);
  emit(name, trace ? ysum_ : sc.y, d_);
}

void Qwen4Exp::load_loop_adapter(const std::string& path_in) {
  std::string base = path_in;
  if (!base.empty() && base[0] == '~') {
    const char* home = std::getenv("HOME");
    if (home) base = std::string(home) + base.substr(1);
  }
  const std::string dir = tp_ > 1 ? (base + "_r" + std::to_string(rank_)) : base;
  loop_vb_ = std::make_unique<VBin>(dir, arena_, loader_, std::vector<std::string>{});
  const Json& idx = loop_vb_->index();
  const std::string mtype = idx["model"].as_str();
  VE_CHECK(mtype == "qwen4_exp.loop" || mtype == "qwen4_exp.loopus",
           "VE_Q4_LOOP: unexpected model '%s'", mtype.c_str());
  loop_kind_ = (mtype == "qwen4_exp.loopus") ? 2 : 1;
  VE_CHECK((int)idx["tp"]["size"].as_int() == tp_ && (int)idx["tp"]["rank"].as_int() == rank_,
           "VE_Q4_LOOP: tp/rank mismatch (%lld/%lld vs %d/%d)", (long long)idx["tp"]["size"].as_int(),
           (long long)idx["tp"]["rank"].as_int(), tp_, rank_);
  if (idx.has("hidden"))
    VE_CHECK((int)idx["hidden"].as_int() == d_, "VE_Q4_LOOP: hidden %lld != model %d", (long long)idx["hidden"].as_int(), d_);
  loop_core_start_ = (int)idx["core_start"].as_int();
  loop_core_end_ = (int)idx["core_end"].as_int();
  loop_coda_end_ = std::min(L_, (int)idx["coda_end"].as_int());
  const int file_passes = loop_kind_ == 2 ? (int)idx["max_loops"].as_int() : (int)idx["passes"].as_int();
  loop_depth_ = (int)idx["passes"].as_int();
  if (const char* e = std::getenv("VE_Q4_LOOP_DEPTH"); e && *e) loop_depth_ = std::atoi(e);
  VE_CHECK(loop_depth_ >= 1 && loop_depth_ <= file_passes, "VE_Q4_LOOP_DEPTH=%d out of range [1, %d]",
           loop_depth_, file_passes);
  if (loop_kind_ == 2) {
    loopus_share_lora_k1_ = !idx.has("share_lora_k1") || idx["share_lora_k1"].b;
    if (const char* e = std::getenv("VE_Q4_LOOP_K1"); e && std::atoi(e) != 0) loopus_k1_on_ = true;
  }
  loop_omega_ = idx.has("loop_cd_omega") ? (float)idx["loop_cd_omega"].as_double() : 0.f;
  if (const char* e = std::getenv("VE_Q4_LOOP_OMEGA"); e && *e) loop_omega_ = std::atof(e);
  if (const char* e = std::getenv("VE_Q4_LOOP_ZERO"); e && std::atoi(e) != 0) loop_zero_ = true;
  if (loop_depth_ <= 1 && !(loop_kind_ == 2 && loopus_k1_on_)) {
    loop_kind_ = 0;
    std::fprintf(stderr, "[qwen4exp] loop adapter %s loaded with depth=1 (bypassed, bit-exact stock)\n", dir.c_str());
    return;
  }

  float *zero_w = nullptr, *ones_w = nullptr;
  __nv_bfloat16* zero_b = nullptr;
  if (loop_zero_) {
    zero_w = static_cast<float*>(dalloc(arena_, (size_t)w_ * 4));
    ones_w = static_cast<float*>(arena_.alloc((size_t)w_ * 4));
    std::vector<float> h1(w_, 1.f);
    VE_CUDA(cudaMemcpy(ones_w, h1.data(), (size_t)w_ * 4, cudaMemcpyHostToDevice));
    zero_b = static_cast<__nv_bfloat16*>(dalloc(arena_, (size_t)16 * 12288 * 2));
  }

  auto load_lora_pair = [&](const std::string& pfx) {
    LoraPair lp{};
    if (!loop_vb_->has(pfx + ".a")) return lp;
    const VTensor& ta = loop_vb_->get(pfx + ".a");
    const VTensor& tb = loop_vb_->get(pfx + ".b");
    lp.a = loop_vb_->dev<__nv_bfloat16>(pfx + ".a");
    lp.b = loop_zero_ ? zero_b : loop_vb_->dev<__nv_bfloat16>(pfx + ".b");
    lp.r = (int)ta.shape[0];
    lp.in = (int)ta.shape[1];
    lp.out = (int)tb.shape[1];
    VE_CHECK(lp.r == (int)tb.shape[0] && lp.r <= 128 && lp.in % 8 == 0, "bad LoRA shape %s", pfx.c_str());
    return lp;
  };
  auto load_layer_lora = [&](const std::string& pfx, bool gdn) {
    LoopLayerLora ll{};
    if (gdn) {
      ll.gdn_qkv = load_lora_pair(pfx + "gdn_qkv");
      ll.gdn_z = load_lora_pair(pfx + "gdn_z");
      ll.gdn_a = load_lora_pair(pfx + "gdn_a");
      ll.gdn_b = load_lora_pair(pfx + "gdn_b");
      ll.gdn_out = load_lora_pair(pfx + "gdn_out");
      ll.any_attn = ll.gdn_qkv.a || ll.gdn_z.a || ll.gdn_a.a || ll.gdn_b.a || ll.gdn_out.a;
    } else {
      ll.qsa_q = load_lora_pair(pfx + "qsa_q");
      ll.qsa_k = load_lora_pair(pfx + "qsa_k");
      ll.qsa_v = load_lora_pair(pfx + "qsa_v");
      ll.qsa_o = load_lora_pair(pfx + "qsa_o");
      ll.any_attn = ll.qsa_q.a || ll.qsa_k.a || ll.qsa_v.a || ll.qsa_o.a;
    }
    ll.router = load_lora_pair(pfx + "router");
    ll.sh_gate = load_lora_pair(pfx + "sh_gate");
    ll.sh_up = load_lora_pair(pfx + "sh_up");
    ll.sh_down = load_lora_pair(pfx + "sh_down");
    ll.any_sh = ll.sh_gate.a || ll.sh_up.a || ll.sh_down.a;
    ll.any_moe = ll.router.a || ll.any_sh;
    return ll;
  };

  const int ncore = loop_core_end_ - loop_core_start_;
  if (loop_kind_ == 2) {
    auto load_gate = [&](const std::string& gp) {
      LoopusGate g{};
      g.norm_a = loop_vb_->dev<float>(gp + ".norm_a");
      g.norm_b = loop_vb_->dev<float>(gp + ".norm_b");
      g.fc1_w = loop_vb_->dev<__nv_bfloat16>(gp + ".fc1_w");
      g.fc1_b = loop_vb_->dev<float>(gp + ".fc1_b");
      g.fc2_w = loop_vb_->dev<__nv_bfloat16>(gp + ".fc2_w");
      g.fc2_b = loop_vb_->dev<float>(gp + ".fc2_b");
      g.bottleneck = (int)loop_vb_->get(gp + ".fc1_w").shape[0];
      VE_CHECK(g.bottleneck <= 512, "LoopUS gate bottleneck %d > 512", g.bottleneck);
      return g;
    };
    loopus_step_embed_ = loop_vb_->dev<float>("step_embed");
    loopus_in_ = load_gate("in_gate");
    loopus_out_ = load_gate("out_gate");
    loop_core_lora_.resize(1);
    loop_core_lora_[0].resize(ncore);
    for (int off = 0; off < ncore; off++) {
      const int lid = loop_core_start_ + off;
      loop_core_lora_[0][off] = load_layer_lora("L" + std::to_string(lid) + ".core.", layers_[lid].gdn);
    }
    std::fprintf(stderr, "[qwen4exp] LoopUS adapter %s: core [%d,%d), K=%d (max %d), bottleneck=%d, share_k1=%d\n",
                 dir.c_str(), loop_core_start_, loop_core_end_, loop_depth_, file_passes, loopus_in_.bottleneck,
                 (int)loopus_share_lora_k1_);
    return;
  }

  loop_entry_.norm_s = loop_vb_->dev<float>("entry.norm_s");
  loop_entry_.norm_a = loop_vb_->dev<float>("entry.norm_a");
  loop_entry_.a = loop_vb_->dev<__nv_bfloat16>("entry.a");
  loop_entry_.b = loop_vb_->dev<__nv_bfloat16>("entry.b");
  loop_entry_.r = (int)loop_vb_->get("entry.a").shape[0];
  for (int p = 1; p < loop_depth_; p++) {
    const std::string ep = "entry.p" + std::to_string(p) + ".";
    loop_entry_.gs_tanh.push_back(loop_zero_ ? zero_w : loop_vb_->dev<float>(ep + "gs_tanh"));
    loop_entry_.gm.push_back(loop_zero_ ? zero_w : loop_vb_->dev<float>(ep + "gm"));
  }

  loop_mixers_.resize(ncore);
  for (int off = 0; off < ncore; off++) {
    const int lid = loop_core_start_ + off;
    const std::string mp = "L" + std::to_string(lid) + ".mix.";
    LoopMixer& mx = loop_mixers_[off];
    mx.norm = loop_vb_->dev<float>(mp + "norm");
    mx.a = loop_vb_->dev<__nv_bfloat16>(mp + "a");
    mx.b = loop_vb_->dev<__nv_bfloat16>(mp + "b");
    mx.r = (int)loop_vb_->get(mp + "a").shape[0];
    for (int p = 1; p < loop_depth_; p++) {
      const std::string pp = mp + "p" + std::to_string(p) + ".";
      mx.gamma.push_back(loop_zero_ ? zero_w : loop_vb_->dev<float>(pp + "gamma"));
      mx.one_plus_dk.push_back(loop_zero_ ? ones_w : loop_vb_->dev<float>(pp + "one_plus_dk"));
    }
  }

  loop_core_lora_.resize(loop_depth_ - 1);
  for (int p = 1; p < loop_depth_; p++) {
    loop_core_lora_[p - 1].resize(ncore);
    for (int off = 0; off < ncore; off++) {
      const int lid = loop_core_start_ + off;
      loop_core_lora_[p - 1][off] =
          load_layer_lora("L" + std::to_string(lid) + ".p" + std::to_string(p) + ".", layers_[lid].gdn);
    }
  }

  const int ncoda = std::max(0, loop_coda_end_ - loop_core_end_);
  loop_coda_lora_.resize(ncoda);
  for (int off = 0; off < ncoda; off++) {
    const int lid = loop_core_end_ + off;
    loop_coda_lora_[off] = load_layer_lora("L" + std::to_string(lid) + ".coda.", layers_[lid].gdn);
  }
  std::fprintf(stderr, "[qwen4exp] loop adapter %s: core [%d,%d) coda [%d,%d), depth %d (file %d), omega %.3f%s\n",
               dir.c_str(), loop_core_start_, loop_core_end_, loop_core_end_, loop_coda_end_, loop_depth_, file_passes,
               loop_omega_, loop_zero_ ? " [ZERO GATE0]" : "");
}

template <int R>
void Qwen4Exp::run_loopus_gate(const LoopusGate& g, const float* a, const float* b,
                               const float* step_embed, float* out) {
  q4_loop::loopus_gate_rms_cat<<<dim3(S, R), 256, 0, st_>>>(a, b, g.norm_a, g.norm_b, eps_, ypair_, d_);
  q4_loop::loopus_fc1_silu<<<dim3(g.bottleneck, (R + 3) / 4), 256, 0, st_>>>(
      ypair_, g.fc1_w, g.fc1_b, f_c, R, 2 * w_, g.bottleneck);
  q4_loop::loopus_fc2_mix<<<dim3((w_ + 255) / 256, (R + 3) / 4), 256, 0, st_>>>(
      f_c, g.fc2_w, g.fc2_b, a, b, step_embed, out, R, w_, g.bottleneck);
}

template <int R>
void Qwen4Exp::apply_lora(const LoraPair& lp, const __half* x, float* out, int out_stride, int out_off,
                          float* tmp, bool add) {
  if (!lp.a) {
    if (!add) VE_CUDA(cudaMemsetAsync(out, 0, (size_t)R * out_stride * 4, st_));
    return;
  }
  q4_loop::proj_a<__half><<<dim3(lp.r, (R + 3) / 4), 256, 0, st_>>>(x, lp.a, tmp, R, lp.in, lp.r);
  if (add)
    q4_loop::proj_b<true><<<dim3((lp.out + 255) / 256, R), 256, 0, st_>>>(tmp, lp.b, out, lp.out, lp.r, out_stride, out_off);
  else
    q4_loop::proj_b<false><<<dim3((lp.out + 255) / 256, R), 256, 0, st_>>>(tmp, lp.b, out, lp.out, lp.r, out_stride, out_off);
}

template <int R>
void Qwen4Exp::shared_expert_lora(const Scratch& sc, const Layer& y, const LoopLayerLora& ll) {
  // sc.f_b still holds shared_logit[R]; sc.f_a, sc.f_c, sc.f_d, sc.t16 are free after routed-expert reduce.
  const bool f16_out = (R > MAX_R) && !dec_rows(R) && prefill_fp8_;
  apply_lora<R>(ll.sh_gate, sc.x16, sc.f_c, inter_, 0, sc.f_a, false);
  apply_lora<R>(ll.sh_up, sc.x16, sc.f_d, inter_, 0, sc.f_a, false);
  const dim3 g_gu((R + 63) / 64, (2 * inter_ + WIDE_ROWS - 1) / WIDE_ROWS);
  if (experts_native_)
    q4_loop::shared_gate_up_lora<true><<<g_gu, WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        y.sh_gate_up, sc.x16, R, inter_, sc.f_c, sc.f_d, sc.t16);
  else
    q4_loop::shared_gate_up_lora<false><<<g_gu, WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        y.sh_gate_up, sc.x16, R, inter_, sc.f_c, sc.f_d, sc.t16);
  apply_lora<R>(ll.sh_down, sc.t16, sc.f_c, d_, 0, sc.f_a, false);
  const dim3 g_dn((R + 63) / 64, (d_ + WIDE_ROWS - 1) / WIDE_ROWS);
  if (experts_native_)
    q4_loop::shared_down_add_lora<true><<<g_dn, WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        y.sh_down, sc.t16, R, sc.f_c, sc.f_b, sc.y, f16_out);
  else
    q4_loop::shared_down_add_lora<false><<<g_dn, WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
        y.sh_down, sc.t16, R, sc.f_c, sc.f_b, sc.y, f16_out);
}

// Attention / GDN block of one layer on rows h [R][W] (positions pos); output partial (tp > 1) in sc.y.
template <int R>
void Qwen4Exp::attn_block(const Scratch& sc, const Layer& y, float* h, const int* pos, const int* ctl, bool hn_ready,
                          bool x16_ready, int gi_ov, int qi_ov, const LoopLayerLora* ll) {
  // ---- attention / GDN block (x16_ready: the row-split prefill already gathered the block input)
  if (!x16_ready) gr_read<R>(sc, y.attn_gr, h, sc.x16, sc.gate, hn_ready);
  if (y.gdn) {
    const int gi = gi_ov >= 0 ? gi_ov : y.gi;
    const bool p8 = !dec_rows(R) && prefill_fp8_ && (fast_mask_ & 1) && y.in_all8.n;   // prefill: checkpoint W8A8 (FP8 cores)
    if (p8) { quant8<R>(sc.x16, d_); gemm8<R>(y.in_all8, sc.f_a); }
    else {
      if (!dec_rows(R) && fq_dense_) actq::fq_mxfp8<<<(unsigned)((R * d_ / 32 + 255) / 256), 256, 0, st_>>>(sc.x16, (size_t)R * d_);
      gemm<R>(y.in_all, sc.x16, sc.f_a);   // [R][gdn_all_] = qkv | z | a | b
    }
    if (ll && ll->any_attn) {
      apply_lora<R>(ll->gdn_qkv, sc.x16, sc.f_a, gdn_all_, 0, sc.f_d);
      apply_lora<R>(ll->gdn_z, sc.x16, sc.f_a, gdn_all_, gdn_z_, sc.f_d);
      apply_lora<R>(ll->gdn_a, sc.x16, sc.f_a, gdn_all_, gdn_a_, sc.f_d);
      apply_lora<R>(ll->gdn_b, sc.x16, sc.f_a, gdn_all_, gdn_b_, sc.f_d);
    }
    const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qsa_h_, qsa_kv_};
    const int TOKF = dm.tok_floats();
    float* ring = gdn_conv_ring_ + (size_t)gi * CONV_RING * dm.conv();
    // fresh rows go to the current buffer: tok base = tables[gi][cur] -> written via gdn_prep's out
    // (both buffers' storage is contiguous per gi: [2][MAX_R][TOK]); the kernel picks cur from ctl
    if constexpr (dec_rows(R)) {   // decode / verify: lazy commit, fresh rows kept per layer for next step
      q4::gdn_prep_ctl<<<dim3(dm.conv() / 128 + 1, R), 128, 0, st_>>>(
          dm, ring, sl_ring_, sc.f_a, gdn_all_, pos, y.conv, sc.f_a + gdn_a_, sc.f_a + gdn_b_, gdn_all_, y.A_log, y.dt_bias,
          gdn_tok_ + (size_t)gi * 2 * MAX_R * TOKF, sl_tok_, MAX_R, ctl);
      // one block row per segment (sequence) of the step: at most R
      gdn_lazy_commit_ctl<<<dim3(gdn_nv_, GDN_SPLIT, R), GDN_THREADS, 0, st_>>>(
          gdn_S_ + (size_t)gi * gdn_nv_ * GDN_HD * GDN_HD, sl_S_, gdn_tables_ + (size_t)gi * 2 * MAX_R, sl_tab_, MAX_R,
          ctl, gdn_nv_, gdn_nv_ / gdn_nk_, sc.f_c);
    } else {                     // prefill: all rows accepted -> commit inside the layer, shared row buffer
      q4::gdn_prep<<<dim3(dm.conv() / 128 + 1, R), 128, 0, st_>>>(dm, ring, sl_ring_, sc.f_a, gdn_all_, pos, y.conv,
                                                                 sc.f_a + gdn_a_, sc.f_a + gdn_b_, gdn_all_, y.A_log,
                                                                 y.dt_bias, sc.gdn_tok_pf);
      gdn_commit_all_ctl<<<dim3(gdn_nv_, GDN_SPLIT), GDN_THREADS, 0, st_>>>(
          gdn_S_ + (size_t)gi * gdn_nv_ * GDN_HD * GDN_HD, sl_S_, gdn_tables_ + (size_t)gi * 2 * MAX_R, sl_tab_, MAX_R,
          ctl, sc.gdn_tables_pf, R, gdn_nv_, gdn_nv_ / gdn_nk_, sc.f_c, pend_, pos);
    }
    // conv ring: the last real rows (padded prefill chunks end with rows that must not enter the ring)
    q4::gdn_ring_store_tail<<<dim3(dm.conv() / 128, std::min(R, CONV_RING)), 128, 0, st_>>>(dm, sc.f_a, gdn_all_, ring,
                                                                                            sl_ring_, pos, R, pend_);
    q4::gdn_out<<<dim3(gdn_nv_, R), GDN_HD, 0, st_>>>(dm, sc.f_c, sc.f_a + gdn_z_, gdn_all_, y.gnorm, sc.t16, eps_);
    if (p8) { quant8<R>(sc.t16, gdn_nv_ * GDN_HD); gemm8<R>(y.out8, sc.y); }
    else {
      if (!dec_rows(R) && fq_dense_)
        actq::fq_mxfp8<<<(unsigned)(((size_t)R * gdn_nv_ * GDN_HD / 32 + 255) / 256), 256, 0, st_>>>(sc.t16, (size_t)R * gdn_nv_ * GDN_HD);
      gemm<R>(y.out, sc.t16, sc.y);
    }
    if (ll && ll->gdn_out.a) apply_lora<R>(ll->gdn_out, sc.t16, sc.y, d_, 0, sc.f_d);
  } else {
    const int qi = qi_ov >= 0 ? qi_ov : y.qi;
    const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qsa_h_, qsa_kv_};
    // attention projections: checkpoint MXFP8 W8A8 in every mode (attn8_, same arithmetic for decode and prefill),
    // else NVFP4 except in fast prefill
    const bool p8 = y.q8.n && (attn8_ || (!dec_rows(R) && prefill_fp8_ && (fast_mask_ & 2)));
    if (p8) {   // prefill: checkpoint W8A8; the four projections share one quantized input
      quant8<R>(sc.x16, d_);
      gemm8<R>(y.q8, sc.f_a); gemm8<R>(y.k8, sc.f_b); gemm8<R>(y.v8, sc.f_c);
    } else {
      if (!dec_rows(R) && fq_dense_) actq::fq_mxfp8<<<(unsigned)((R * d_ / 32 + 255) / 256), 256, 0, st_>>>(sc.x16, (size_t)R * d_);
      gemm<R>(y.q, sc.x16, sc.f_a);     // [R][qsa_h_*512]
      gemm<R>(y.k, sc.x16, sc.f_b);     // [R][512]
      gemm<R>(y.v, sc.x16, sc.f_c);     // [R][512]
    }
    if (ll && ll->any_attn) {
      apply_lora<R>(ll->qsa_q, sc.x16, sc.f_a, qsa_h_ * 512, 0, sc.f_d);
      apply_lora<R>(ll->qsa_k, sc.x16, sc.f_b, qsa_kv_ * 256, 0, sc.f_d);
      apply_lora<R>(ll->qsa_v, sc.x16, sc.f_c, qsa_kv_ * 256, 0, sc.f_d);
    }
    __half* kc = kcache_ + (size_t)qi * kv_ls_;
    __half* vc = vcache_ + (size_t)qi * kv_ls_;
    if (p8) gemm8<R>(y.idx8, sc.f_e);
    else gemm<R>(y.idx_qk, sc.x16, sc.f_e);   // [R][640] indexer queries + raw key
    q4::qsa_prep<<<dim3(qsa_h_ + qsa_kv_, R), QSA_HD, 0, st_>>>(dm, sc.f_a, sc.f_b, sc.f_c, y.q_norm, y.k_norm, pos, rope_inv_freq_,
                                                              eps_, sc.f_d, sc.y, kc, vc, sl_kv_, true);
    // indexer (+ sparse attention) in sub-calls of <= 64 rows (each row only sees positions <= its own). Fast
    // prefill: the token lists of all sub-calls are kept and one tensor-core attention call covers the chunk.
    const bool att_tc = !dec_rows(R) && prefill_fp8_ && (fast_mask_ & 16);
    for (int r0 = 0; r0 < R; r0 += qsa::MAX_ROWS) {
      const int rn = std::min(R - r0, qsa::MAX_ROWS);
      int* tc = tok_cnt_ + (att_tc ? r0 : 0);
      int* ti = tok_idx_ + (att_tc ? (size_t)r0 * TOK_LD : 0);
      qsa::IndexerBufs ib{iqn_, ik_ring_ + (size_t)qi * qsa::IK_RING * qsa::ID, kblk_ + (size_t)qi * kblk_ls_,
                          idx_scores_, max_pos_ / 4, tc, ti, TOK_LD, sl_ik_, sl_kblk_,
                          dec_rows(R) ? ctl : nullptr, true};   // decode / verify: rows of several sequences
      qsa::launch_qsa_indexer(st_, rn, sc.f_e + (size_t)r0 * qsa::IQK, qsa::IQK, y.idx_qn, y.idx_kn, pos + r0, rope_inv_freq_,
                              eps_, ib, pend_);
      if (!att_tc)
        qsa::launch_qsa_sparse_attn(st_, rn, sc.f_d + (size_t)r0 * qsa_h_ * QSA_HD, sc.y + (size_t)r0 * qsa_h_ * QSA_HD, kc, vc,
                                    sl_kv_, pos + r0, tc, ti, TOK_LD, att_part_, sc.t16 + (size_t)r0 * qsa_h_ * QSA_HD,
                                    qsa_h_, gqa_);
    }
    if (att_tc && (fast_mask_ & 32))   // rows in groups of 4 over the union of their token lists
      qsa::launch_attn_prefill_grp(st_, R, sc.f_d, sc.y, kc, vc, sl_kv_, tok_cnt_, tok_idx_, TOK_LD, pos, pend_, u_cnt_,
                                   u_idx_, u_msk_, sc.t16, qsa_h_, gqa_);
    else if (att_tc)
      qsa::launch_attn_prefill_tc(st_, R, sc.f_d, sc.y, kc, vc, sl_kv_, pos, tok_cnt_, tok_idx_, TOK_LD, sc.t16, qsa_h_, gqa_);
    // test hook (tests/test_attn_tc.cu <dir>): first attention layer's inputs of the last chunk, --no-graph only
    if (const char* dd = std::getenv("VE_DUMP_ATT"); dd && att_tc && qi == 0) {
      VE_CUDA(cudaStreamSynchronize(st_));
      auto dump = [&](const char* nm, const void* p, size_t b) {
        std::vector<char> h(b); VE_CUDA(cudaMemcpy(h.data(), p, b, cudaMemcpyDeviceToHost));
        std::ofstream(std::string(dd) + "/" + nm, std::ios::binary).write(h.data(), b);
      };
      const size_t nq = (size_t)R * qsa_h_ * QSA_HD;
      dump("q.f32", sc.f_d, nq * 4); dump("gate.f32", sc.y, nq * 4); dump("o.f16", sc.t16, nq * 2);
      dump("cnt.i32", tok_cnt_, (size_t)R * 4); dump("idx.i32", tok_idx_, (size_t)R * TOK_LD * 4);
      dump("kc.f16", kc, (size_t)8192 * qsa_kv_ * QSA_HD * 2); dump("vc.f16", vc, (size_t)8192 * qsa_kv_ * QSA_HD * 2);   // pos < 8192
      std::fprintf(stderr, "dumped attention inputs R=%d nh=%d\n", R, qsa_h_);
    }
    if (p8) { quant8<R>(sc.t16, qsa_h_ * QSA_HD); gemm8<R>(y.o8, sc.y); }
    else {
      if (!dec_rows(R) && fq_dense_)
        actq::fq_mxfp8<<<(unsigned)(((size_t)R * qsa_h_ * QSA_HD / 32 + 255) / 256), 256, 0, st_>>>(sc.t16, (size_t)R * qsa_h_ * QSA_HD);
      gemm<R>(y.o, sc.t16, sc.y);
    }
    if (ll && ll->qsa_o.a) apply_lora<R>(ll->qsa_o, sc.t16, sc.y, d_, 0, sc.f_d);
  }
}

// MoE block (routed experts + shared expert as the last slot); output in sc.y. Returns true if the output was
// already posted for the all-reduce (decode reduction kernel).
template <int R>
bool Qwen4Exp::moe_block(const Scratch& sc, const Layer& y, float* h, bool x16_ready, const LoopLayerLora* ll) {
  if (!x16_ready) gr_read<R>(sc, y.mlp_gr, h, sc.x16, sc.gate, true);
  const bool sh_lora = ll && ll->any_sh;
  if constexpr (R <= MAX_R) {
    ops::router_gemv<R><<<n_exp_ / 8 + 1, 256, 0, st_>>>(y.router, sc.x16, sc.f_a, n_exp_, d_, y.shared_gate, sc.f_b);
    if (ll && ll->router.a) apply_lora<R>(ll->router, sc.x16, sc.f_a, n_exp_, 0, sc.f_d);
    // per-row routing in parallel (one block per row); the last block builds the expert union
    moe::route_rows<<<R, 512, 0, st_>>>(sc.f_a, sc.f_b, n_exp_, topk_, n_exp_, sc.pair_expert, sc.pair_w, union_cnt_, n_slots_,
                                        slot_expert_, slot_w_, row_slot_, moe_topk_thresh_);
    if (sh_lora) q4_loop::zero_shared_slot_w<<<1, 32, 0, st_>>>(slot_w_, n_slots_, R);
    const int max_slots = R * topk_ + 1;
    if (experts_native_) {
      fp4_moe_gate_up<R, true><<<dim3(2 * inter_ / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
          y.experts, slot_expert_, n_slots_, sc.x16, moe_h_, inter_);
      fp4_moe_down<R, true><<<dim3(d_ / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
          y.experts + n_exp_ + 1, slot_expert_, n_slots_, moe_h_, slot_w_, partial_);
    } else {
      fp4_moe_gate_up<R><<<dim3(2 * inter_ / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
          y.experts, slot_expert_, n_slots_, sc.x16, moe_h_, inter_);
      fp4_moe_down<R><<<dim3(d_ / 16, max_slots), FP4_THREADS, fp4_smem<R>(), st_>>>(
          y.experts + n_exp_ + 1, slot_expert_, n_slots_, moe_h_, slot_w_, partial_);
    }
    if (tp_ > 1 && !sh_lora)   // the reduction posts its output for the all-reduce itself
      q4::reduce_row_slots_post<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(partial_, row_slot_, sc.y, R, d_, topk_ + 1,
                                                                           comm_->post_desc((size_t)R * d_ * 4));
    else
      ops::reduce_row_slots<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(partial_, row_slot_, sc.y, R, d_, topk_ + 1);
    if (sh_lora) {
      shared_expert_lora<R>(sc, y, *ll);
      return false;
    }
  } else {   // grouped MoE: each expert only computes the rows routed to it
    // bf16 router in slices of 32 rows (each row is computed identically for any slice size)
    const bool fast = !dec_rows(R) && prefill_fp8_;   // decode steps keep the exact numerics at any row count
    if (y.router16 && fast && (fast_mask_ & 8)) {   // fast prefill: tensor cores, exact f16 copy of the bf16 router
      f16w::launch_tile(y.router16, n_exp_, d_, sc.x16, R, sc.f_a, y.router16_os, st_);
    } else {
      constexpr int RT = R < 32 ? R : 32;   // every row is computed identically for any slice size
      static_assert(R % RT == 0, "prefill chunks are multiples of the router slice");
      for (int r0 = 0; r0 < R; r0 += RT)
        ops::bf16_gemv_shared<RT><<<n_exp_ / 8, 256, 0, st_>>>(y.router, sc.x16 + (size_t)r0 * d_, sc.f_a + (size_t)r0 * n_exp_, n_exp_, d_);
    }
    if (ll && ll->router.a) apply_lora<R>(ll->router, sc.x16, sc.f_a, n_exp_, 0, sc.f_d);
    ops::dot_f32w<<<R, 256, 0, st_>>>(y.shared_gate, sc.x16, sc.f_b, d_);
    const int K1 = topk_ + 1, np = R * K1;
    moe::route_rows<<<R, 512, 0, st_>>>(sc.f_a, sc.f_b, n_exp_, topk_, n_exp_, sc.pair_expert, sc.pair_w,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, moe_topk_thresh_);
    if (sh_lora) q4_loop::zero_shared_pair_w<<<(R + 255) / 256, 256, 0, st_>>>(sc.pair_w, R, K1);
    moe::build_groups<<<1, 256, 0, st_>>>(sc.pair_expert, np, n_exp_ + 1, n_groups_, group_expert_, group_off_, group_cnt_,
                                           pair_list_);
    const int max_groups = std::min(np, n_exp_ + 1 + np / moe::MAX_ROWS);
    const size_t gs = fp4_smem<moe::MAX_ROWS>();
    (void)gs;
    // fast mode (VE_PREFILL_A4=1): routed experts W4A4 on the native FP4 tensor cores (the checkpoint's scheme);
    // the shared expert (MXFP8 in the checkpoint, no FP4 input scale) stays on the W4A16 kernels
    if (fast && prefill_a4_ && experts_native_ && y.exp_iscale) {
      const int shared = n_exp_;
      a4::quant_pairs<<<np, d_ / 16, 0, st_>>>(sc.x16, d_, K1, sc.pair_expert, y.exp_iscale, 0, d_, aq_, aqs_);
      a4::gate_up<<<dim3(2 * inter_ / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          y.experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, y.exp_iscale, shared, sc.hpair,
          inter_);
      moe::grouped_gate_up_wide<true><<<dim3(2 * inter_ / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          y.experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, sc.x16, d_, sc.hpair, inter_, shared);
      a4::quant_pairs<<<np, inter_ / 16, 0, st_>>>(sc.hpair, inter_, 1, sc.pair_expert, y.exp_iscale, 1, inter_, aq_, aqs_);
      a4::down<<<dim3(d_ / (a4::MT * 16), max_groups), a4::MT * a4::CS * 32, a4::SMEM, st_>>>(
          y.experts + n_exp_ + 1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, aq_, aqs_, y.exp_iscale,
          shared, sc.pair_w, sc.ypair, reinterpret_cast<__half*>(sc.ypair));
      moe::grouped_down_wide<true><<<dim3(d_ / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          y.experts + n_exp_ + 1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sc.hpair, inter_, sc.pair_w,
          sc.ypair, shared, reinterpret_cast<__half*>(sc.ypair));
      moe::reduce_pairs_h<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(reinterpret_cast<const __half*>(sc.ypair), K1, d_, sc.y,
                                                                      moe_topk_thresh_ > 0.f ? sc.pair_expert : nullptr);
    } else {
      // W4A4 emulation (VE_FQ_EXPERTS=1): every (row, expert) pair gets its own NVFP4-quantized activation row (the
      // expert's calibrated input scale), then the unchanged W4A16 kernels run on the dequantized values
      const bool fq = (fq_experts_ & 1) && y.exp_iscale, fqd = (fq_experts_ & 2) && y.exp_iscale;
      if (fq) actq::fq_pairs<<<np, d_ / 16, 0, st_>>>(sc.x16, d_, K1, sc.pair_expert, y.exp_iscale, 0, d_, xq_);
      if (dec_rows(R) && experts_native_ && !fq && !fqd) {   // batched decode: few rows per expert
        moe::grouped_dec<true><<<dim3(2 * inter_ / 16, max_groups), FP4_THREADS, 0, st_>>>(
            y.experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, K1, sc.x16, d_, sc.hpair, inter_,
            nullptr, nullptr);
        moe::grouped_dec<false><<<dim3(d_ / 16, max_groups), FP4_THREADS, 0, st_>>>(
            y.experts + n_exp_ + 1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, 1, sc.hpair, inter_,
            nullptr, 0, sc.pair_w, sc.ypair);
        moe::reduce_pairs<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(sc.ypair, K1, d_, sc.y,
                                                                    moe_topk_thresh_ > 0.f ? sc.pair_expert : nullptr);
        if (sh_lora) shared_expert_lora<R>(sc, y, *ll);
        return false;
      }
      (experts_native_ ? moe::grouped_gate_up_wide<true> : moe::grouped_gate_up_wide<false>)
          <<<dim3(2 * inter_ / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          y.experts, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, fq ? 1 : K1, fq ? xq_ : sc.x16, d_,
          sc.hpair, inter_, -1, INFINITY, 0);
      if (y.calib) {   // calibration: amax of both expert inputs (W4A16 path: the inputs W4A4 would quantize)
        actq::amax_pairs<<<np, 256, 0, st_>>>(sc.x16, d_, K1, sc.pair_expert, d_, 0, y.calib);
        actq::amax_pairs<<<np, 256, 0, st_>>>(sc.hpair, inter_, 1, sc.pair_expert, inter_, 1, y.calib);
      }
      if (fqd) actq::fq_pairs<<<np, inter_ / 16, 0, st_>>>(sc.hpair, inter_, 1, sc.pair_expert, y.exp_iscale, 1, inter_, sc.hpair);
      (experts_native_ ? moe::grouped_down_wide<true> : moe::grouped_down_wide<false>)
          <<<dim3(d_ / WIDE_ROWS, max_groups), WIDE_WARPS * 32, fp4::GW_SMEM, st_>>>(
          y.experts + n_exp_ + 1, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, sc.hpair, inter_, sc.pair_w, sc.ypair,
          -1, fast ? reinterpret_cast<__half*>(sc.ypair) : nullptr, 0);   // fast prefill: f16 pair outputs
      if (fast)
        moe::reduce_pairs_h<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(reinterpret_cast<const __half*>(sc.ypair), K1, d_, sc.y,
                                                                      moe_topk_thresh_ > 0.f ? sc.pair_expert : nullptr);
      else
        moe::reduce_pairs<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(sc.ypair, K1, d_, sc.y,
                                                                    moe_topk_thresh_ > 0.f ? sc.pair_expert : nullptr);
    }
    if (sh_lora) shared_expert_lora<R>(sc, y, *ll);
  }
  return R <= MAX_R && tp_ > 1;
}

// One decoder layer (attention/GDN block + MoE block) on residual streams h [R][w_]; shared by the main layers
// and the MTP layer (which is a QSA layer with its own cache slot y.qi).
template <int R>
void Qwen4Exp::layer_forward(const Layer& y, float* h, const int* pos, const int* ctl, const std::string& tag,
                             bool hn_ready, const float* next_norm, int gi_ov, int qi_ov, const LoopLayerLora* ll,
                             int steer_layer) {
  const Scratch sc = scratch(0, R);
  attn_block<R>(sc, y, h, pos, ctl, hn_ready, false, gi_ov, qi_ov, ll);
  block_write<R>(sc, h, y.mlp_gr.norm, false, tag + "attn_out");   // row-parallel out_proj / o_proj (tp > 1)
  steer_after_write(h, 0, R, y.mlp_gr.norm, sc.hn16, steer_layer, 0);
  emit(tag + "h_after_attn", h, w_);
  const bool posted = moe_block<R>(sc, y, h, false, ll);
  block_write<R>(sc, h, next_norm, posted, tag + "mlp_out");      // experts split on the intermediate dim (tp > 1)
  steer_after_write(h, 0, R, next_norm, sc.hn16, steer_layer, 1);
  if (steer_layer >= 0 && steer_.capturing()) steer_.capture(h, S, steer_layer, st_);
  emit(tag + "h_after_mlp", h, w_);
}

void Qwen4Exp::steer_after_write(float* h, int r0, int rows, const float* norm, __half* hn16, int l, int sub) {
  if (l < 0 || !steer_.active(l, sub)) return;
  steer_.apply(h, rows, S, l, sub, st_, r0);
  if (norm && hn16) ops::group_rmsnorm_f16<<<dim3(rows, S), 256, 0, st_>>>(h, norm, hn16, w_, d_, eps_);
}

void Qwen4Exp::clear_graphs() {
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int r = 0; r <= MAX_ROWS; r++) {
    if (graph_[r]) { cudaGraphExecDestroy(graph_[r]); graph_[r] = nullptr; }
  }
}

void Qwen4Exp::set_steer(float alpha) {
  if (leader()) send_cmd(CMD_STEER, {}, 0, slot_, alpha);
  steer_.set_slot(slot_, alpha);
}

bool Qwen4Exp::load_steer(const std::string& path) {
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

void Qwen4Exp::set_hidden_capture(bool on) {
  if (leader()) send_cmd(CMD_STEER_CAP, {}, 0, on ? 1 : 0);
  steer_.enable_capture(on);
}

bool Qwen4Exp::get_hidden_last(std::vector<float>& out) {
  return steer_.read_capture(out, st_);
}

Qwen4Exp::Scratch Qwen4Exp::scratch(int r0, int rows) const {
  (void)rows;
  const size_t FW = std::max(gdn_all_, 12288), K1 = topk_ + 1;
  const q4::Q4Dims dm{gdn_nk_, gdn_nv_, qsa_h_, qsa_kv_};
  Scratch c;
  c.f_a = f_a + r0 * FW; c.f_b = f_b + r0 * FW; c.f_c = f_c + r0 * FW; c.f_d = f_d + r0 * FW; c.y = y_ + r0 * FW;
  c.f_e = f_e + (size_t)r0 * qsa::IQK;
  c.gate = gate_ + (size_t)r0 * S;
  c.gr_part = gr_part_ + (size_t)r0 * GR_KBLOCKS * GR_DINJ_ROWS;   // layout [kb][rows][GR_DINJ_ROWS] per view
  c.x16 = x16_ + (size_t)r0 * 12288; c.m16 = m16_ + (size_t)r0 * 12288; c.t16 = t16_ + (size_t)r0 * 12288;
  c.hn16 = hn16_ + (size_t)r0 * w_;
  c.pair_expert = pair_expert_ + r0 * K1; c.pair_w = pair_w_ + r0 * K1;
  c.hpair = hpair_ + r0 * K1 * inter_; c.ypair = ypair_ + r0 * K1 * d_;
  c.gdn_tok_pf = gdn_tok_pf_ + (size_t)r0 * dm.tok_floats(); c.gdn_tables_pf = gdn_tables_pf_ + r0;
  return c;
}

// PLE (before layer 1) on all R rows of the step.
template <int R>
void Qwen4Exp::ple_block(const int* pos) {
  if (ple_.on_device)
    q4::ple_gather_dequant<<<R, 256, 0, st_>>>(reinterpret_cast<const int64_t*>(ple_rows_dev_), ple_.dev_shards,
                                               ple_.shard_rows, ple_.s2, x16_, d_);
  else
    q4::ple_dequant<<<R, 256, 0, st_>>>(ple_rows_dev_, ple_.s2, x16_, d_);
  // key / value projections on tensor cores (f16 fragment-layout copies of the bf16 weights); every row is
  // computed identically by the decode and the tiled kernel (same k order)
  if constexpr (R <= MAX_R) {
    f16w::gemm_direct<R><<<w_ / 64, 128, 0, st_>>>(ple_.key16, w_, d_, x16_, f_a, ple_.key16_os);
    f16w::gemm_direct<R><<<d_ / 64, 128, 0, st_>>>(ple_.value16, d_, d_, x16_, f_b, ple_.value16_os);
  } else {
    f16w::launch_tile(ple_.key16, w_, d_, x16_, R, f_a, ple_.key16_os, st_);
    f16w::launch_tile(ple_.value16, d_, d_, x16_, R, f_b, ple_.value16_os, st_);
  }
  q4::ple_gate_norm<<<R, 1024, 0, st_>>>(h_, f_a, f_b, ple_.norm_key, ple_.norm_query, ple_.norm_conv, ple_gates_, eps_, d_);
  q4::ple_conv_apply<<<dim3(w_ / 256, R), 256, 0, st_>>>(h_, f_b, ple_gates_, f_a, ple_ring_, sl_ple_, ple_.conv, pos, d_);
  {
    constexpr int rs = R < q4::PLE_RING ? R : q4::PLE_RING;   // only the last PLE_RING rows can be read later
    q4::ple_ring_store_tail<<<dim3(w_ / 256, rs), 256, 0, st_>>>(f_a, ple_ring_, sl_ple_, pos, R, pend_, w_);
  }
  emit("L1.h_after_ple", h_, w_);
}

// Device part of a step: one stream, no host synchronisation (except trace mode), graph-capturable.
template <int R>
void Qwen4Exp::device_step() {
  const bool loop_active = loop_kind_ != 0 && (loop_depth_ > 1 || (loop_kind_ == 2 && loopus_k1_on_));
  if constexpr (R >= 512) {
    if (!loop_active && tp_ > 1 && R >= pipe_min() && pipe_enabled() && !trace && !steer_.capturing()) {
      if (sp_) device_step_sp<R, 2>(); else device_step_pipelined<R>();
      return;
    }
    if (!loop_active && tp_ > 1 && sp_ && pipe_enabled() && !trace && !steer_.capturing()) { device_step_sp<R, 1>(); return; }   // row split, no halves
  }
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  VE_CUDA(cudaMemcpyAsync(ple_rows_dev_, ple_rows_host_, (size_t)R * 16 * (ple_.on_device ? 8 : ple_rb_), cudaMemcpyHostToDevice, st_));
  ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, d_, S);
  if constexpr (R > MAX_R) q4::inject_rows<<<R, 256, 0, st_>>>(img_stage_, img_rows_, ctl + CTL_NIMG, h_, d_, S);

  if (!loop_active) {
    for (int l = 0; l < L_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".";
      if (l == 1) ple_block<R>(pos);
      // hn of the next GR read comes from this layer's last write, except before layer 1 (PLE changes h first)
      const float* next_norm = l + 1 == L_ ? mixer_.norm : l + 1 == 1 ? nullptr : layers_[l + 1].attn_gr.norm;
      layer_forward<R>(y, h_, pos, ctl, tag, l >= 2, next_norm, -1, -1, nullptr, l);
    }
  } else if (loop_kind_ == 2) {
    // LoopUS: Encoder [0, core_start), Core [core_start, core_end) x K passes with shared LoRA + SelectiveGate, Decoder [core_end, L_)
    for (int l = 0; l < loop_core_start_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".";
      if (l == 1) ple_block<R>(pos);
      const float* next_norm = (l + 1 == 1 || l + 1 == loop_core_start_) ? nullptr : layers_[l + 1].attn_gr.norm;
      layer_forward<R>(y, h_, pos, ctl, tag, l >= 2, next_norm, -1, -1, nullptr, l);
    }
    VE_CUDA(cudaMemcpyAsync(h_anchor_, h_, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));

    // Pass p = 0 (k = 1): h_in = h0 + step_embed[0] (if share_lora_k1), core with shared LoRA
    if (loopus_share_lora_k1_)
      q4_loop::loopus_add_step<<<dim3(w_ / 256, R), 256, 0, st_>>>(h_anchor_, loopus_step_embed_, h_, w_);
    for (int l = loop_core_start_; l < loop_core_end_; l++) {
      const int off = l - loop_core_start_;
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".p0.";
      const float* next_norm = l + 1 < loop_core_end_ ? layers_[l + 1].attn_gr.norm : nullptr;
      const LoopLayerLora* ll = loopus_share_lora_k1_ ? &loop_core_lora_[0][off] : nullptr;
      layer_forward<R>(y, h_, pos, ctl, tag, l > loop_core_start_, next_norm, -1, -1, ll, l);
    }
    if (loop_depth_ > 1) {
      VE_CUDA(cudaMemcpyAsync(h_prev_, h_, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));
      for (int p = 1; p < loop_depth_; p++) {
        run_loopus_gate<R>(loopus_in_, h_anchor_, h_prev_, loopus_step_embed_ + (size_t)p * w_, h_);
        for (int l = loop_core_start_; l < loop_core_end_; l++) {
          const int off = l - loop_core_start_;
          const Layer& y = layers_[l];
          const std::string tag = "L" + std::to_string(l) + ".p" + std::to_string(p) + ".";
          const int gi = y.gdn ? y.gi_pass[p] : -1;
          const int qi = y.gdn ? -1 : y.qi_pass[p];
          const float* next_norm = l + 1 < loop_core_end_ ? layers_[l + 1].attn_gr.norm : nullptr;
          layer_forward<R>(y, h_, pos, ctl, tag, l > loop_core_start_, next_norm, gi, qi, &loop_core_lora_[0][off], l);
        }
        float* dst = (p + 1 == loop_depth_) ? h_ : h_prev_;
        run_loopus_gate<R>(loopus_out_, h_prev_, h_, nullptr, dst);
      }
    }

    // Decoder [core_end, L_)
    for (int l = loop_core_end_; l < L_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".";
      const float* next_norm = l + 1 == L_ ? mixer_.norm : layers_[l + 1].attn_gr.norm;
      layer_forward<R>(y, h_, pos, ctl, tag, l > loop_core_end_, next_norm, -1, -1, nullptr, l);
    }
  } else {
    // 1. Prelude [0, core_start)
    for (int l = 0; l < loop_core_start_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".";
      if (l == 1) ple_block<R>(pos);
      const float* next_norm = l + 1 == 1 ? nullptr : layers_[l + 1].attn_gr.norm;
      layer_forward<R>(y, h_, pos, ctl, tag, l >= 2, next_norm, -1, -1, nullptr, l);
    }
    VE_CUDA(cudaMemcpyAsync(h_anchor_, h_, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));

    // 2. Core pass 0 [core_start, core_end): unmodified base weights
    for (int l = loop_core_start_; l < loop_core_end_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".p0.";
      const float* next_norm = l + 1 < loop_core_end_ ? layers_[l + 1].attn_gr.norm : nullptr;
      layer_forward<R>(y, h_, pos, ctl, tag, true, next_norm, -1, -1, nullptr, l);
    }
    VE_CUDA(cudaMemcpyAsync(h_prev_, h_, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));

    // 3. Extra core passes p = 1 .. loop_depth_ - 1
    for (int p = 1; p < loop_depth_; p++) {
      // WorkspaceEntry (cat in ypair_, shat in f_a, tmp in f_c, delta in f_b -> h_)
      q4_loop::entry_rms_cat<<<dim3(S, R), 256, 0, st_>>>(h_anchor_, h_prev_, loop_entry_.norm_a, loop_entry_.norm_s,
                                                          eps_, ypair_, f_a, d_);
      q4_loop::proj_a<float><<<dim3(loop_entry_.r, (R + 3) / 4), 256, 0, st_>>>(ypair_, loop_entry_.a, f_c, R, 2 * w_,
                                                                                loop_entry_.r);
      q4_loop::proj_b<false><<<dim3(w_ / 256, R), 256, 0, st_>>>(f_c, loop_entry_.b, f_b, w_, loop_entry_.r, w_, 0);
      q4_loop::entry_apply<<<dim3(w_ / 256, R), 256, 0, st_>>>(h_anchor_, f_a, f_b, loop_entry_.gs_tanh[p - 1],
                                                              loop_entry_.gm[p - 1], h_, w_);

      for (int l = loop_core_start_; l < loop_core_end_; l++) {
        const int off = l - loop_core_start_;
        const LoopMixer& mx = loop_mixers_[off];
        // GroupedCrossPassMixer (mixer_source = "core_exit": reads h_prev_)
        q4_loop::mixer_rms<<<dim3(S, R), 256, 0, st_>>>(h_prev_, mx.norm, eps_, f_a, d_);
        q4_loop::proj_a<float><<<dim3(mx.r, (R + 3) / 4), 256, 0, st_>>>(f_a, mx.a, f_c, R, w_, mx.r);
        q4_loop::proj_b<false><<<dim3(w_ / 256, R), 256, 0, st_>>>(f_c, mx.b, f_b, w_, mx.r, w_, 0);
        q4_loop::mixer_apply<<<dim3(w_ / 256, R), 256, 0, st_>>>(h_, f_b, mx.one_plus_dk[p - 1], mx.gamma[p - 1], w_);

        const Layer& y = layers_[l];
        const std::string tag = "L" + std::to_string(l) + ".p" + std::to_string(p) + ".";
        const int gi = y.gdn ? y.gi_pass[p] : -1;
        const int qi = y.gdn ? -1 : y.qi_pass[p];
        layer_forward<R>(y, h_, pos, ctl, tag, false, nullptr, gi, qi, &loop_core_lora_[p - 1][off], l);
      }
      if (p + 1 < loop_depth_)
        VE_CUDA(cudaMemcpyAsync(h_prev_, h_, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));
    }

    // 4. Optional LoopCD-Hidden (ref = h_prev_ = s_{T-2})
    if (loop_omega_ != 0.f)
      q4_loop::loop_cd_global<<<R, 256, 0, st_>>>(h_, h_prev_, loop_omega_, eps_, w_);

    // 5. Coda [core_end, L_)
    for (int l = loop_core_end_; l < L_; l++) {
      const Layer& y = layers_[l];
      const std::string tag = "L" + std::to_string(l) + ".";
      const float* next_norm = l + 1 == L_ ? mixer_.norm : layers_[l + 1].attn_gr.norm;
      const LoopLayerLora* ll = l < loop_coda_end_ ? &loop_coda_lora_[l - loop_core_end_] : nullptr;
      layer_forward<R>(y, h_, pos, ctl, tag, l > loop_core_end_, next_norm, -1, -1, ll, l);
    }
  }
  gr_read<R>(scratch(0, R), mixer_, h_, x16_, nullptr, true);
  if constexpr (dec_rows(R)) gemm<R>(lm_head_, x16_, logits_);
  else if (all_logits_ && R <= ALL_LOGITS_ROWS) gemm<R>(lm_head_, x16_, logits_all_);   // perplexity mode
  else {   // prefill: only the last real row's logits are used
    q4::copy_last_row<<<1, 256, 0, st_>>>(x16_, d_, pend_, pos, x16_last_);
    gemm<1>(lm_head_, x16_last_, logits_);
  }
  emit("logits", logits_, vocab_local_);
}

// Tensor-parallel prefill with the all-reduces hidden behind computation: the chunk is split into halves A and B
// that alternate through every block as [finish previous all-reduce + write] -> compute -> post. Each half's
// all-reduce transfer then overlaps the other half's computation. Results equal the unsplit step: B runs after A
// in every layer (it sees A's GDN state and KV entries), and every row is computed by the same kernels.
template <int R>
void Qwen4Exp::device_step_pipelined() {
  constexpr int H = R / 2;
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  VE_CUDA(cudaMemcpyAsync(ple_rows_dev_, ple_rows_host_, (size_t)R * 16 * (ple_.on_device ? 8 : ple_rb_), cudaMemcpyHostToDevice, st_));
  ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, d_, S);
  if constexpr (R > MAX_R) q4::inject_rows<<<R, 256, 0, st_>>>(img_stage_, img_rows_, ctl + CTL_NIMG, h_, d_, S);

  const Scratch sc[2] = {scratch(0, H), scratch(H, H)};
  float* hh[2] = {h_, h_ + (size_t)H * w_};
  const int* ph[2] = {pos, pos + H};
  const int* pc[2] = {ctl, ctl_b_};   // A commits the pending decode rows first; nothing is pending for B
  auto post = [&](int i) {
    if (prefill_fp8_ && ar16_) comm_->allreduce_post_f16(sc[i].y, (size_t)H * d_, st_);
    else comm_->allreduce_post(sc[i].y, (size_t)H * d_, st_);
  };
  for (int l = 0; l < L_; l++) {
    const Layer& y = layers_[l];
    if (l == 1) {   // PLE needs every row after layer 0: finish both halves, then the whole chunk at once
      for (int i = 0; i < 2; i++) {
        block_write<H>(sc[i], hh[i], nullptr, true, "");
        steer_after_write(hh[i], i * H, H, nullptr, nullptr, 0, 1);
      }
      ple_block<R>(pos);
    }
    for (int i = 0; i < 2; i++) {
      if (l >= 2) {
        block_write<H>(sc[i], hh[i], y.attn_gr.norm, true, "");   // previous layer's MoE output
        steer_after_write(hh[i], i * H, H, y.attn_gr.norm, sc[i].hn16, l - 1, 1);
      }
      attn_block<H>(sc[i], y, hh[i], ph[i], pc[i], l >= 2);
      post(i);
    }
    for (int i = 0; i < 2; i++) {
      block_write<H>(sc[i], hh[i], y.mlp_gr.norm, true, "");
      steer_after_write(hh[i], i * H, H, y.mlp_gr.norm, sc[i].hn16, l, 0);
      moe_block<H>(sc[i], y, hh[i]);
      post(i);
    }
  }
  for (int i = 0; i < 2; i++) {
    block_write<H>(sc[i], hh[i], mixer_.norm, true, "");
    steer_after_write(hh[i], i * H, H, mixer_.norm, sc[i].hn16, L_ - 1, 1);
  }
  gr_read<R>(scratch(0, R), mixer_, h_, x16_, nullptr, true);
  q4::copy_last_row<<<1, 256, 0, st_>>>(x16_, d_, pend_, pos, x16_last_);   // last real row
  gemm<1>(lm_head_, x16_last_, logits_);
}

// Two-rank prefill with the residual work split by rows (sequence parallel): within each pipelined half, rank r owns
// rows [r*Q, (r+1)*Q) (Q = R/4). A block's output partial goes out as a reduce-scatter (each rank sends the peer's
// rows), each rank finishes only its own rows (gated-residual write + next RMSNorm + the next GR read), and the
// resulting block input x16 is all-gathered. Same wire volume as the all-reduce, half the residual work per rank;
// every row is computed by the same kernels as in device_step_pipelined (bit-identical results).
// Layer 0 and the PLE stage run unsplit (the PLE convolution reads up to 9 earlier rows); after the last layer the
// MTP input streams are normed per rank and all-gathered (mtp_hn_), the mixer input x16 likewise.
template <int R, int NH>
void Qwen4Exp::device_step_sp() {
  constexpr int H = R / NH, Q = H / 2;   // NH = 2: pipelined halves A/B; 1: one block of rows (shorter chunks)
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  VE_CUDA(cudaMemcpyAsync(ple_rows_dev_, ple_rows_host_, (size_t)R * 16 * (ple_.on_device ? 8 : ple_rb_), cudaMemcpyHostToDevice, st_));
  ops::embed_rows<<<R, 256, 0, st_>>>(embed_, tok, h_, d_, S);
  if constexpr (R > MAX_R) q4::inject_rows<<<R, 256, 0, st_>>>(img_stage_, img_rows_, ctl + CTL_NIMG, h_, d_, S);

  const Scratch sc[2] = {scratch(0, H), scratch(H, H)};
  float* hh[2] = {h_, h_ + (size_t)H * w_};
  const int* ph[2] = {pos, pos + H};
  const int* pc[2] = {ctl, ctl_b_};
  const bool ar16 = prefill_fp8_ && ar16_;
  const int o = rank_ * Q, po = (1 - rank_) * Q;
  Scratch own[2];
  for (int i = 0; i < NH; i++) {
    own[i] = scratch(i * H + o, Q);
    own[i].x16 = sc[i].x16 + (size_t)o * d_;   // x16 / y rows are d_ apart inside a half's view
    own[i].y = sc[i].y + (size_t)o * d_;
  }
  auto post_ar = [&](int i) {   // unsplit layer 0
    if (ar16) comm_->allreduce_post_f16(sc[i].y, (size_t)H * d_, st_);
    else comm_->allreduce_post(sc[i].y, (size_t)H * d_, st_);
  };
  auto post_rs = [&](int i) {   // the peer's rows of this rank's partial
    if (ar16) comm_->allreduce_post_f16(sc[i].y + (size_t)po * d_, (size_t)Q * d_, st_);
    else comm_->allreduce_post(sc[i].y + (size_t)po * d_, (size_t)Q * d_, st_);
  };
  auto write_own = [&](int i, const float* norm, int l, int sub) {   // finish the reduce-scatter on own rows + residual write + norm
    const CommFinish cf = comm_->finish_desc(ar16);
    launch_gr_write_norm(dim3(1, Q), hh[i] + (size_t)o * w_, own[i].gate, own[i].y, cf, norm, own[i].hn16, nullptr, S);
    steer_after_write(hh[i] + (size_t)o * w_, i * H + o, Q, norm, own[i].hn16, l, sub);
  };
  auto read_own = [&](int i, const GR& g, bool hn_ready, bool with_gate) {
    gr_read<Q>(own[i], g, hh[i] + (size_t)o * w_, own[i].x16, with_gate ? own[i].gate : nullptr, hn_ready);
    comm_->gather_post(own[i].x16, (size_t)Q * d_ * 2, st_);
  };
  auto gather_x16 = [&](int i) { comm_->gather_finish(sc[i].x16 + (size_t)po * d_, (size_t)Q * d_ * 2, st_); };

  // layer 0 + PLE: as device_step_pipelined (all rows on both ranks)
  {
    const Layer& y = layers_[0];
    for (int i = 0; i < NH; i++) { attn_block<H>(sc[i], y, hh[i], ph[i], pc[i], false); post_ar(i); }
    for (int i = 0; i < NH; i++) {
      block_write<H>(sc[i], hh[i], y.mlp_gr.norm, true, "");
      steer_after_write(hh[i], i * H, H, y.mlp_gr.norm, sc[i].hn16, 0, 0);
      moe_block<H>(sc[i], y, hh[i]);
      post_ar(i);
    }
    for (int i = 0; i < NH; i++) {
      block_write<H>(sc[i], hh[i], nullptr, true, "");
      steer_after_write(hh[i], i * H, H, nullptr, nullptr, 0, 1);
    }
    ple_block<R>(pos);
  }
  for (int l = 1; l < L_; l++) {
    const Layer& y = layers_[l];
    for (int i = 0; i < NH; i++) {
      if (l >= 2) write_own(i, y.attn_gr.norm, l - 1, 1);   // previous layer's MoE output
      read_own(i, y.attn_gr, l >= 2, true);
    }
    for (int i = 0; i < NH; i++) {
      gather_x16(i);
      attn_block<H>(sc[i], y, hh[i], ph[i], pc[i], true, true);
      post_rs(i);
    }
    for (int i = 0; i < NH; i++) {
      write_own(i, y.mlp_gr.norm, l, 0);
      read_own(i, y.mlp_gr, true, true);
    }
    for (int i = 0; i < NH; i++) {
      gather_x16(i);
      moe_block<H>(sc[i], y, hh[i], true);
      post_rs(i);
    }
  }
  // last write (mixer norm) + mixer read on own rows; MTP input streams normed on own rows; gather both
  for (int i = 0; i < NH; i++) {
    write_own(i, mixer_.norm, L_ - 1, 1);
    read_own(i, mixer_, true, false);
    if (has_mtp_) {
      __half* mh = mtp_hn_ + ((size_t)i * H + o) * w_;
      ops::group_rmsnorm_f16<<<dim3(Q, S), 256, 0, st_>>>(hh[i] + (size_t)o * w_, mtp_wH_, mh, w_, d_, eps_);
      comm_->gather_post(mh, (size_t)Q * w_ * 2, st_);
    }
  }
  for (int i = 0; i < NH; i++) {
    gather_x16(i);
    if (has_mtp_) comm_->gather_finish(mtp_hn_ + ((size_t)i * H + po) * w_, (size_t)Q * w_ * 2, st_);
  }
  for (int i = 0; i < NH; i++)   // last real row (the halves' x16 views are separate)
    q4::copy_last_row_in<<<1, 256, 0, st_>>>(sc[i].x16, d_, pend_, ph[i], H, x16_last_);
  gemm<1>(lm_head_, x16_last_, logits_);
}

// MTP device part: input stage (embedding branch + per-stream hidden branch), the MTP decoder layer, its mixer,
// lm_head on the last row, greedy draft. Inputs: tokens/positions staged in in_dev_, streams in mtp_in_.
template <int R>
void Qwen4Exp::mtp_device_step(bool pre_normed, bool multi) {
  cur_trace_R_ = R;
  const int* tok = in_dev_;
  const int* pos = in_dev_ + MR;
  const int* ctl = in_dev_ + IN_CTL;
  stage_in(R);
  q4::mtp_embed_norm<<<R, 256, 0, st_>>>(embed_, tok, mtp_wE_, x16_, eps_, d_);
  gemm<R>(mtp_fc_e_, x16_, f_d);                                                  // E [R][d_]
  if (!pre_normed)
    ops::group_rmsnorm_f16<<<dim3(R, S), 256, 0, st_>>>(mtp_in_, mtp_wH_, hn16_, w_, d_, eps_);   // per-stream norm
  gemm<4 * R>(mtp_fc_h_, pre_normed ? mtp_hn_ : hn16_, f_b);                     // F [R][4][d_] (rows = streams)
  q4::mtp_combine<<<dim3((d_ + 255) / 256, R), 256, 0, st_>>>(f_b, f_d, h_mtp_, d_);
  layer_forward<R>(mtp_layer_, h_mtp_, pos, ctl, "MTP.", false, mtp_mixer_.norm);
  gr_read<R>(scratch(0, R), mtp_mixer_, h_mtp_, x16_, nullptr, true);
  if (multi) {   // a draft per segment: lm_head on the segments' last rows (MAX_SEG rows, unused ones repeat row 0)
    if constexpr (R <= MAX_R) {
      q4::seg_last_rows<<<MAX_SEG, 256, 0, st_>>>(x16_, d_, ctl, x16_lastm_);
      gemm<MAX_SEG>(lm_head_, x16_lastm_, mtp_logits_m_);
      if (tp_ == 1) {
        ops::argmax_rows<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_, mtp_dm_);
        ops::softmax_stats<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_, cand_local_ + 2 * MAX_SEG);
        ops::top1_prob<<<MAX_SEG, 32, 0, st_>>>(cand_local_ + 2 * MAX_SEG, nullptr, mtp_cm_);
      } else {   // per row: [value, id] candidates then [max, sumexp] statistics, one exchange
        ops::launch_topk(mtp_logits_m_, MAX_SEG, vocab_local_, vocab_off_, 1, cand_local_, st_);
        ops::softmax_stats<<<MAX_SEG, 1024, 0, st_>>>(mtp_logits_m_, vocab_local_, cand_local_ + 2 * MAX_SEG);
        comm_->exchange(cand_local_, cand_remote_, 4 * MAX_SEG, st_);
        ops::top1_prob<<<MAX_SEG, 32, 0, st_>>>(cand_local_ + 2 * MAX_SEG, cand_remote_ + 2 * MAX_SEG, mtp_cm_);
        ops::merge_pick<<<MAX_SEG, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_,
                                                 rank_ == 0 ? cand_remote_ : cand_local_, 1, 0.f, 0, 1.f, 0, nullptr, mtp_dm_);
      }
    }
    return;
  }
  q4::copy_last_row<<<1, 256, 0, st_>>>(x16_, d_, pend_, pos, x16_last_);   // last real row
  gemm<1>(lm_head_, x16_last_, mtp_logits_);
  if (tp_ == 1) {
    ops::argmax_rows<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_, mtp_draft_dev_);
    ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_, cand_local_ + 2);
    ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, nullptr, reinterpret_cast<float*>(mtp_draft_dev_ + 1));
  } else {   // vocab split: local best candidate per rank, exchange, merge (inside the graph)
    ops::launch_topk(mtp_logits_, 1, vocab_local_, vocab_off_, 1, cand_local_, st_);
    ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_local_, cand_local_ + 2);   // [value, id, max, sumexp]
    comm_->exchange(cand_local_, cand_remote_, 4, st_);
    ops::top1_prob<<<1, 32, 0, st_>>>(cand_local_ + 2, cand_remote_ + 2, reinterpret_cast<float*>(mtp_draft_dev_ + 1));
    ops::merge_pick<<<1, 32, 0, st_>>>(rank_ == 0 ? cand_local_ : cand_remote_, rank_ == 0 ? cand_remote_ : cand_local_, 1,
                                        0.f, 0, 1.f, 0, nullptr, mtp_draft_dev_);
  }
}

int Qwen4Exp::mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0, const ops::RowSample* draw) {
  VE_CHECK(has_mtp_, "model has no MTP layer");
  if (draw && draw->temp <= 0.f) draw = nullptr;
  if (leader())
    send_cmd(CMD_MTP, tokens, pos0, (src_main ? 1 : 0) | (h_row0 << 1), draw ? draw->temp : 0.f, draw ? draw->top_k : 0,
             draw ? draw->top_p : 1.f, draw ? draw->seed : 0);
  const int n = (int)tokens.size(), R = pad_rows(n);
  VE_CHECK(n >= 1 && R <= MR && (src_main || n == 1), "mtp_run: bad R=%d", n);
  VE_CHECK(pos0 + R <= max_pos_, "context exceeds max_pos %d", max_pos_);
  VE_CUDA(cudaStreamSynchronize(st_));   // staging buffers may still be read by the previous graph
  std::vector<int> tk(R);
  for (int r = 0; r < R; r++) tk[r] = tokens[r < n ? r : n - 1];
  fill_rows(0, slot_, pos0, R, tk);   // the MTP layer's cache is the slot's QSA cache qi = n_qsa
  fill_ctl({0}, {R}, {slot_}, pos0 + n);
  // input streams: main rows h_row0.. (pre-mixer residual after the last layer) or the slot's chain streams (the last
  // row of its previous MTP call); a row-split prefill left the normed streams of all rows in mtp_hn_ instead (h_ is
  // stale for the peer's rows)
  const bool pn = src_main && mtp_hn_ready_;
  VE_CHECK(!pn || h_row0 == 0, "mtp_run: pre-normed streams start at row 0");
  const float* src = src_main ? h_ + (size_t)h_row0 * w_ : mtp_chain_ + (size_t)slot_ * w_;
  if (!pn) VE_CUDA(cudaMemcpyAsync(mtp_in_, src, (size_t)R * w_ * 4, cudaMemcpyDeviceToDevice, st_));
  auto run = [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    set_attrs<4 * RR>();
    if (!use_graphs_ || trace) { mtp_device_step<RR>(pn); return; }
    cudaGraphExec_t& ge = pn ? mtp_graph_pn_[RR] : mtp_graph_[RR];
    if (!ge) {
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      mtp_device_step<RR>(pn);
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&ge, g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(ge, st_));
  };
  switch (R) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    case 12: run(std::integral_constant<int, 12>{}); break;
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
    case 5120: run(std::integral_constant<int, 5120>{}); break;
    case 6144: run(std::integral_constant<int, 6144>{}); break;
    case 7168: run(std::integral_constant<int, 7168>{}); break;
    case 8192: run(std::integral_constant<int, 8192>{}); break;
    case 10240: run(std::integral_constant<int, 10240>{}); break;
    case 12288: run(std::integral_constant<int, 12288>{}); break;
    case 14336: run(std::integral_constant<int, 14336>{}); break;
    case 16384: run(std::integral_constant<int, 16384>{}); break;
    default: VE_CHECK(false, "mtp R=%d not instantiated", R);
  }
  // the slot's chain streams for its next chain step: this call's last real row
  VE_CUDA(cudaMemcpyAsync(mtp_chain_ + (size_t)slot_ * w_, h_mtp_ + (size_t)(n - 1) * w_, (size_t)w_ * 4,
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
int Qwen4Exp::draw_local(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pos, 4, cudaMemcpyHostToDevice, st_));
  pick(mtp_logits_, 1, pick_pos_dev_, temperature, top_k, top_p, seed, argmax_dev_);
  int d = 0;
  VE_CUDA(cudaMemcpyAsync(&d, argmax_dev_, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return d;
}

int Qwen4Exp::mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  if (!has_mtp_) return -1;
  if (leader()) send_cmd(CMD_MTP_DRAW, {}, pos, 0, temperature, top_k, top_p, seed);
  return draw_local(temperature, top_k, top_p, seed, pos);
}

void Qwen4Exp::mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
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
  VE_CHECK(nseg >= 1 && nseg < MAX_SEG, "mtp_run_multi: %d segments", nseg);
  std::vector<int> first, len, slots;
  int R = 0;
  for (const auto& g : segs) {
    VE_CHECK(!g.tokens.empty() && (g.src_main || g.tokens.size() == 1), "mtp_run_multi: bad segment");
    VE_CHECK(g.pos0 + (int)g.tokens.size() <= max_pos_, "context exceeds max_pos %d", max_pos_);
    first.push_back(R); len.push_back((int)g.tokens.size()); slots.push_back(g.slot);
    R += (int)g.tokens.size();
  }
  VE_CHECK(R <= MAX_DEC, "mtp_run_multi: %d rows (max %d)", R, MAX_DEC);
  VE_CUDA(cudaStreamSynchronize(st_));   // staging buffers may still be read by the previous graph
  for (int s = 0; s < nseg; s++) {
    const MtpSeg& g = segs[s];
    fill_rows(first[s], g.slot, g.pos0, len[s], g.tokens);
    const float* src = g.src_main ? h_ + (size_t)g.h_row0 * w_ : mtp_chain_ + (size_t)g.slot * w_;
    VE_CUDA(cudaMemcpyAsync(mtp_in_ + (size_t)first[s] * w_, src, (size_t)len[s] * w_ * 4, cudaMemcpyDeviceToDevice, st_));
  }
  const int R_real = R;
  R = pad_dec(R);
  std::vector<int> cfirst = first, clen = len, cslots = slots;
  if (R > R_real) {   // padding rows in the pad slot (its MTP streams are stale scratch; results unused)
    const std::vector<int> zeros(R - R_real, 0);
    fill_rows(R_real, nslots_, 0, R - R_real, zeros);
    cfirst.push_back(R_real); clen.push_back(R - R_real); cslots.push_back(nslots_);
  }
  fill_ctl(cfirst, clen, cslots, 2 * max_pos_);   // pend past every position: nothing pending
  auto run = [&](auto r_const) {
    constexpr int RR = decltype(r_const)::value;
    set_attrs<RR>();
    set_attrs<4 * RR>();
    set_attrs<MAX_SEG>();
    if (!use_graphs_ || trace) { mtp_device_step<RR>(false, true); return; }
    if (!mtp_graph_m_[RR]) {
      cudaGraph_t gr;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      mtp_device_step<RR>(false, true);
      VE_CUDA(cudaStreamEndCapture(st_, &gr));
      VE_CUDA(cudaGraphInstantiate(&mtp_graph_m_[RR], gr, 0));
      VE_CUDA(cudaGraphDestroy(gr));
    }
    VE_CUDA(cudaGraphLaunch(mtp_graph_m_[RR], st_));
  };
  switch (R) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    case 12: run(std::integral_constant<int, 12>{}); break;
    case 16: run(std::integral_constant<int, 16>{}); break;
    case 20: run(std::integral_constant<int, 20>{}); break;
    case 24: run(std::integral_constant<int, 24>{}); break;
    case 28: run(std::integral_constant<int, 28>{}); break;
    case 32: run(std::integral_constant<int, 32>{}); break;
    default: VE_CHECK(false, "mtp_run_multi R=%d", R);
  }
  for (int s = 0; s < nseg; s++)   // each slot's chain streams: its segment's last row
    VE_CUDA(cudaMemcpyAsync(mtp_chain_ + (size_t)slots[s] * w_, h_mtp_ + (size_t)(first[s] + len[s] - 1) * w_, (size_t)w_ * 4,
                            cudaMemcpyDeviceToDevice, st_));
  drafts.resize(nseg); confs.resize(nseg);
  VE_CUDA(cudaMemcpyAsync(drafts.data(), mtp_dm_, nseg * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(confs.data(), mtp_cm_, nseg * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Qwen4Exp::prefill_fit(int pos0, int n) const {
  int fit = n;   // pad_rows grows with n: shrink to the largest unpadded size or padding bucket that fits
  while (fit > MAX_R && pos0 + pad_rows(fit) > max_pos_) {
    int below = MAX_R;
    for (int r = MAX_R + 1; r < fit; r++)
      if (pad_rows(r) == r) below = r;
    fit = below;
  }
  return fit;
}

const float* Qwen4Exp::step(const std::vector<int>& tokens_in, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens_in, pos0);
  const int n = (int)tokens_in.size(), R = pad_rows(n);
  std::vector<int> tokens = tokens_in;
  tokens.resize(R, tokens_in.back());   // padding rows repeat the last token
  host_prep(tokens, pos0, n);
  steer_.upload_uniform(R, slot_, st_);
  if (steer_.capturing()) steer_.set_capture_row(n - 1);
  run_step(R);
  SlotHost& x = sh_[slot_];
  if (R <= MAX_R) {
    x.gdn_buf ^= 1;
    x.gdn_pending = R;   // default: every row accepted (plain decode); accept(n) overrides before the next step
    logits_rows_ = R; logits_pos_off_ = 0;
  } else {
    x.gdn_pending = 0;   // prefill committed its rows inside the layers
    logits_rows_ = 1; logits_pos_off_ = n - 1;
  }
  x.cur_R = n;
  last_slots_ = {slot_};
  pick_pos_ = -1;
  const bool loop_active = loop_kind_ != 0 && (loop_depth_ > 1 || (loop_kind_ == 2 && loopus_k1_on_));
  mtp_hn_ready_ = !loop_active && R >= 512 && tp_ > 1 && pipe_enabled() && !trace && !steer_.capturing() && sp_;   // device_step_sp ran (see mtp_run)
  return logits_;
}

// batched decode / verify over several sequences (one segment of consecutive positions each)
const float* Qwen4Exp::step_multi(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  if (leader()) {   // [nseg, (slot, pos0, rows) per segment, tokens...]
    std::vector<int> msg{nseg};
    for (const auto& g : segs) { msg.push_back(g.slot); msg.push_back(g.pos0); msg.push_back((int)g.tokens.size()); }
    for (const auto& g : segs) msg.insert(msg.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_STEP_MULTI, msg, 0);
  }
  VE_CHECK(nseg >= 1 && nseg < MAX_SEG, "step_multi: %d segments", nseg);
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
  VE_CUDA(cudaStreamSynchronize(st_));   // the previous step's graph may still read the pinned staging buffers
  for (int s = 0; s < nseg; s++) {
    fill_rows(first[s], segs[s].slot, segs[s].pos0, len[s], segs[s].tokens);
    ple_prep(first[s], segs[s].slot, segs[s].tokens, len[s]);
  }
  const int Rp = pad_dec(R);
  std::vector<int> cfirst = first, clen = len, cslots = slots;
  if (Rp > R) {   // padding rows: one more segment in the pad slot (positions from 0, results unused)
    const int pad = nslots_;
    sh_[pad] = SlotHost{};
    sh_[pad].ple_hist = {eos_, eos_};
    const std::vector<int> zeros(Rp - R, 0);
    fill_rows(R, pad, 0, Rp - R, zeros);
    ple_prep(R, pad, zeros, Rp - R);
    cfirst.push_back(R); clen.push_back(Rp - R); cslots.push_back(pad);
  }
  fill_ctl(cfirst, clen, cslots, 2 * max_pos_);   // pend past every position: nothing pending
  steer_.upload_segs(segs, Rp, st_);
  run_step(Rp);
  for (int s = 0; s < nseg; s++) {
    SlotHost& x = sh_[slots[s]];
    x.gdn_buf ^= 1;
    x.gdn_pending = len[s];
    x.cur_R = len[s];
  }
  logits_rows_ = R; logits_pos_off_ = 0;
  last_slots_ = slots;
  mtp_hn_ready_ = false;
  pick_pos_ = -1;
  return logits_;
}


void Qwen4Exp::run_step(int R) {
  auto run = [&](auto r_const) {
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
  };
  switch (R) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    case 12: run(std::integral_constant<int, 12>{}); break;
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
    case 5120: run(std::integral_constant<int, 5120>{}); break;
    case 6144: run(std::integral_constant<int, 6144>{}); break;
    case 7168: run(std::integral_constant<int, 7168>{}); break;
    case 8192: run(std::integral_constant<int, 8192>{}); break;
    case 10240: run(std::integral_constant<int, 10240>{}); break;
    case 12288: run(std::integral_constant<int, 12288>{}); break;
    case 14336: run(std::integral_constant<int, 14336>{}); break;
    case 16384: run(std::integral_constant<int, 16384>{}); break;
    default: VE_CHECK(false, "R=%d not instantiated", R);
  }
}

void Qwen4Exp::accept(int n) {
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  SlotHost& x = sh_[slot_];
  VE_CHECK(n >= 1 && n <= x.cur_R && x.cur_R <= MAX_R, "accept(%d) after a step of %d rows", n, x.cur_R);
  x.gdn_pending = n;
  x.ple_hist.resize(x.ple_hist.size() - (x.cur_R - n));   // n-gram history: drop the rejected rows' tokens
}

void Qwen4Exp::accept_multi(const std::vector<int>& n) {
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n, 0);
  VE_CHECK(n.size() == last_slots_.size(), "accept_multi: %zu counts for %zu segments", n.size(), last_slots_.size());
  for (size_t i = 0; i < n.size(); i++) {
    SlotHost& x = sh_[last_slots_[i]];
    VE_CHECK(n[i] >= 1 && n[i] <= x.cur_R && x.cur_R <= MAX_R, "accept_multi(%d) after %d rows", n[i], x.cur_R);
    x.gdn_pending = n[i];
    x.ple_hist.resize(x.ple_hist.size() - (x.cur_R - n[i]));
  }
}

void Qwen4Exp::select_slot(int s) {
  if (leader()) send_cmd(CMD_SLOT, {}, 0, s);
  VE_CHECK(s >= 0 && s < nslots_, "slot %d (have %d)", s, nslots_);
  slot_ = s;
}

// greedy (temperature <= 0) or seeded sampling of R logits rows into out_dev. tp > 1: local top-K per rank,
// candidate exchange, identical merge on both ranks (rank 0's list first).
void Qwen4Exp::pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
                    unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev) {
  if (rs_dev) temperature = 1.f;   // per-row parameters: candidate lists for sampling, greedy rows take the top-1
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

void Qwen4Exp::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  // a batched step carries up to MAX_DEC rows (rs_dev_, logits_ and the candidate buffers hold them)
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

void Qwen4Exp::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  const int* pos = in_dev_ + MR + logits_pos_off_;
  if (pick_pos_ >= 0) {   // a restored snapshot's row: the u of its own position
    VE_CHECK(R == 1, "sample_all(%d): a restored snapshot has one logits row", R);
    VE_CUDA(cudaMemcpyAsync(pick_pos_dev_, &pick_pos_, 4, cudaMemcpyHostToDevice, st_));
    pos = pick_pos_dev_;
  }
  pick(logits_, R, pos, temperature, top_k, top_p, seed, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

// ---- prefix cache: the selected slot's non-positional state after its last step (a prompt's end) -- GDN state, conv
// ring, pending GDN records, indexer and PLE rings, the n-gram history, the last logits row and the MTP input row
void Qwen4Exp::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: snapshot %d of %d", id, nsnap_);
  const SlotHost& x = sh_[slot_];
  VE_CHECK(logits_rows_ >= 1 && x.cur_R >= 1, "snap_save: no step to snapshot");
  float* p = snaps_ + (size_t)id * snap_sz_;
  auto cp = [&](const void* src, size_t bytes, size_t floats) {
    VE_CUDA(cudaMemcpyAsync(p, src, bytes, cudaMemcpyDeviceToDevice, st_));
    p += floats;
  };
  cp(gdn_S_ + slot_ * sl_S_, sl_S_ * 4, sl_S_);
  cp(gdn_conv_ring_ + slot_ * sl_ring_, sl_ring_ * 4, sl_ring_);
  cp(gdn_tok_ + slot_ * sl_tok_, sl_tok_ * 4, sl_tok_);
  cp(ik_ring_ + slot_ * sl_ik_, sl_ik_ * 4, sl_ik_);
  cp(ple_ring_ + slot_ * sl_ple_, sl_ple_ * 4, sl_ple_);
  cp(logits_ + (size_t)(logits_rows_ - 1) * vocab_local_, (size_t)vocab_local_ * 4, vocab_local_);
  const int row = x.cur_R - 1;
  if (mtp_hn_ready_) cp(mtp_hn_ + (size_t)row * w_, (size_t)w_ * 2, w_);
  else cp(h_ + (size_t)row * w_, (size_t)w_ * 4, w_);
  snap_host_[id] = {slot_, x, mtp_hn_ready_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

// back into the slot it was taken from: logits row 0 and MTP input row 0 as if a step had just ended at position pos
void Qwen4Exp::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_ && snap_host_[id].slot == slot_, "snap_restore: snapshot %d is not slot %d's", id, slot_);
  VE_CUDA(cudaStreamSynchronize(st_));
  const SnapHost& sh = snap_host_[id];
  const float* p = snaps_ + (size_t)id * snap_sz_;
  auto cp = [&](void* dst, size_t bytes, size_t floats) {
    VE_CUDA(cudaMemcpyAsync(dst, p, bytes, cudaMemcpyDeviceToDevice, st_));
    p += floats;
  };
  cp(gdn_S_ + slot_ * sl_S_, sl_S_ * 4, sl_S_);
  cp(gdn_conv_ring_ + slot_ * sl_ring_, sl_ring_ * 4, sl_ring_);
  cp(gdn_tok_ + slot_ * sl_tok_, sl_tok_ * 4, sl_tok_);
  cp(ik_ring_ + slot_ * sl_ik_, sl_ik_ * 4, sl_ik_);
  cp(ple_ring_ + slot_ * sl_ple_, sl_ple_ * 4, sl_ple_);
  cp(logits_, (size_t)vocab_local_ * 4, vocab_local_);
  if (sh.hn) cp(mtp_hn_, (size_t)w_ * 2, w_);
  else cp(h_, (size_t)w_ * 4, w_);
  sh_[slot_] = sh.x;
  mtp_hn_ready_ = sh.hn;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = pos;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

namespace {
struct Q4PHeader {
  char magic[8];  // "VEPCQ4E\0"
  int n, nq_tot;
  int gdn_buf, gdn_pending, hn;
  unsigned long long snap_sz;
};
}  // namespace

bool Qwen4Exp::persist_agree(bool ok) {
  if (tp_ == 1) return ok;
  const float v[16] = {ok ? 0.f : 1.f};
  VE_CUDA(cudaMemcpyAsync(pok_, v, sizeof v, cudaMemcpyHostToDevice, st_));
  comm_->allreduce(pok_, 16, st_);
  float r[16];
  VE_CUDA(cudaMemcpyAsync(r, pok_, sizeof r, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return r[0] == 0.f;
}

bool Qwen4Exp::persist_save(int snap_id, int entry) {
  if (leader()) send_cmd(CMD_PERSIST_SAVE, {}, entry, snap_id);
  return persist_agree(persist_save_local(snap_id, entry));
}

bool Qwen4Exp::persist_save_local(int snap_id, int entry) {
  if (pdir_.empty() || snap_id < 0 || snap_id >= nsnap_) return false;
  const SnapHost& sh = snap_host_[snap_id];
  if (sh.slot != slot_ || sh.x.ple_hist.size() <= 2) return false;
  const int n = (int)sh.x.ple_hist.size() - 2;
  const size_t kv_b = (size_t)n * qsa_kv_ * QSA_HD * sizeof(__half);
  const size_t kb_b = (size_t)((n + 3) / 4) * qsa::ID * sizeof(__half);
  const std::string path = persist_path(entry), tmp = path + ".tmp";
  bool ok;
  {
    pfile::PFile f(tmp, true, pst_, PST_BYTES);
    Q4PHeader h{};
    std::memcpy(h.magic, "VEPCQ4E", 8);
    h.n = n; h.nq_tot = nq_tot_; h.gdn_buf = sh.x.gdn_buf; h.gdn_pending = sh.x.gdn_pending; h.hn = (int)sh.hn;
    h.snap_sz = snap_sz_;
    f.put(&h, sizeof h, false, st_);
    f.align_w();
    VE_CUDA(cudaStreamSynchronize(st_));
    for (int q = 0; q < nq_tot_; q++) {
      const size_t off = (size_t)q * kv_ls_ + (size_t)slot_ * sl_kv_;
      f.put(kcache_ + off, kv_b, true, st_); f.align_w();
      f.put(vcache_ + off, kv_b, true, st_); f.align_w();
      const size_t koff = (size_t)q * kblk_ls_ + (size_t)slot_ * sl_kblk_;
      f.put(kblk_ + koff, kb_b, true, st_); f.align_w();
    }
    f.put(snaps_ + (size_t)snap_id * snap_sz_, snap_sz_ * 4, true, st_);
    ok = f.finish_w();
  }
  ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool Qwen4Exp::persist_load(int entry, const std::vector<int>& tokens) {
  if (leader()) send_cmd(CMD_PERSIST_LOAD, tokens, 0, entry);
  return persist_agree(persist_load_local(entry, tokens));
}

bool Qwen4Exp::persist_load_local(int entry, const std::vector<int>& tokens) {
  if (pdir_.empty()) return false;
  const int n = (int)tokens.size();
  if (n <= 0 || n > max_pos_) return false;
  pfile::PFile f(persist_path(entry), false, pst_, PST_BYTES);
  if (!f.ok) return false;
  Q4PHeader h{};
  f.get(&h, sizeof h, false, st_);
  f.align_r();
  if (!f.ok || std::memcmp(h.magic, "VEPCQ4E", 8) != 0 || h.n != n || h.nq_tot != nq_tot_ || h.snap_sz != snap_sz_)
    return false;
  VE_CUDA(cudaStreamSynchronize(st_));
  const size_t kv_b = (size_t)n * qsa_kv_ * QSA_HD * sizeof(__half);
  const size_t kb_b = (size_t)((n + 3) / 4) * qsa::ID * sizeof(__half);
  for (int q = 0; q < nq_tot_; q++) {
    const size_t off = (size_t)q * kv_ls_ + (size_t)slot_ * sl_kv_;
    f.get(kcache_ + off, kv_b, true, st_); f.align_r();
    f.get(vcache_ + off, kv_b, true, st_); f.align_r();
    const size_t koff = (size_t)q * kblk_ls_ + (size_t)slot_ * sl_kblk_;
    f.get(kblk_ + koff, kb_b, true, st_); f.align_r();
  }
  f.get(gdn_S_ + slot_ * sl_S_, sl_S_ * 4, true, st_);
  f.get(gdn_conv_ring_ + slot_ * sl_ring_, sl_ring_ * 4, true, st_);
  f.get(gdn_tok_ + slot_ * sl_tok_, sl_tok_ * 4, true, st_);
  f.get(ik_ring_ + slot_ * sl_ik_, sl_ik_ * 4, true, st_);
  f.get(ple_ring_ + slot_ * sl_ple_, sl_ple_ * 4, true, st_);
  f.get(logits_, (size_t)vocab_local_ * 4, true, st_);
  if (h.hn) {
    f.get(mtp_hn_, (size_t)w_ * 2, true, st_);
    // skip the remaining w_ * 2 padding bytes written by snap_save (cp took floats = w_)
    std::vector<uint8_t> pad((size_t)w_ * 2);
    f.get(pad.data(), pad.size(), false, st_);
  } else {
    f.get(h_, (size_t)w_ * 4, true, st_);
  }
  if (!f.ok) return false;
  SlotHost& x = sh_[slot_];
  x.gdn_buf = h.gdn_buf; x.gdn_pending = h.gdn_pending; x.cur_R = 1;
  x.ple_hist.clear();
  x.ple_hist.reserve((size_t)n + 2);
  x.ple_hist.push_back(eos_);
  x.ple_hist.push_back(eos_);
  x.ple_hist.insert(x.ple_hist.end(), tokens.begin(), tokens.end());
  mtp_hn_ready_ = h.hn != 0;
  logits_rows_ = 1;
  logits_pos_off_ = 0;
  pick_pos_ = n - 1;
  last_slots_ = {slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

void Qwen4Exp::persist_drop(int entry) {
  if (leader()) send_cmd(CMD_PERSIST_DROP, {}, 0, entry);
  if (!pdir_.empty()) ::unlink(persist_path(entry).c_str());
}

void Qwen4Exp::reset() {
  if (leader()) send_cmd(CMD_RESET, {}, 0);
  VE_CUDA(cudaStreamSynchronize(st_));
  // GDN recurrent state must start at zero; position-indexed rings and KV caches are overwritten before
  // being read (a row at position p only reads positions written earlier in the same sequence)
  int ng = 0;
  for (auto& l : layers_) ng += l.gdn;
  (void)ng;
  VE_CUDA(cudaMemsetAsync(gdn_S_ + slot_ * sl_S_, 0, sl_S_ * 4, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  SlotHost& x = sh_[slot_];
  x.gdn_pending = 0; x.gdn_buf = 0; x.cur_R = 0;
  x.ple_hist = {eos_, eos_};
}

// grammar-constrained decoding: mask rows of the last step's logits (this rank's vocab slice of each row's bitset)
bool Qwen4Exp::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  if (leader()) send_cmd(CMD_LOGPROBS, std::vector<int>(picks, picks + R), 0, R, 0.f, top);
  VE_CHECK(R >= 1 && R <= logits_rows_ && R <= MAX_DEC && top <= 20, "row_logprobs: %d rows (%d kept), top %d", R, logits_rows_, top);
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

bool Qwen4Exp::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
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

bool Qwen4Exp::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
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
    mask_cap_ = (size_t)std::max(R, (int)MAX_DEC) * words;   // a batched step may carry more than MAX_R rows
    VE_CUDA(cudaMalloc(&mask_bits_dev_, mask_cap_ * 4 + mask_cap_));   // + the on flags: >= one byte per row
  }
  char* on_dev = reinterpret_cast<char*>(mask_bits_dev_ + mask_cap_);
  VE_CUDA(cudaMemcpyAsync(mask_bits_dev_, bits, (size_t)R * words * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(on_dev, on, R, cudaMemcpyHostToDevice, st_));
  ops::mask_logits_rows<<<R, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, mask_bits_dev_, words, on_dev);
  VE_CUDA(cudaStreamSynchronize(st_));   // the host buffers may go away after the call
  return true;
}

void Qwen4Exp::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  pick(logits_, R, nullptr, 0.f, 0, 1.f, 0, argmax_dev_);
  VE_CUDA(cudaMemcpyAsync(out, argmax_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

int Qwen4Exp::argmax_last(int R) {
  int out[MR];
  argmax_all(R, out);
  return out[R - 1];
}

// ---- leader / follower mirroring. Commands travel over the bootstrap TCP socket: a fixed header + tokens.
// Both ranks then issue the same kernels and collectives in the same order.
namespace {
struct Cmd {
  int op, n, pos0, a;
  float temp, top_p;
  int top_k, pad;
  unsigned long long seed;
};
}  // namespace

void Qwen4Exp::send_cmd(int op, const std::vector<int>& tokens, int pos0, int a, float temp, int top_k, float top_p,
                        unsigned long long seed) {
  Cmd c{op, (int)tokens.size(), pos0, a, temp, top_p, top_k, 0, seed};
  comm_->send_host(&c, sizeof c);
  if (c.n) comm_->send_host(tokens.data(), (size_t)c.n * 4);
}

// the next prefill step's image rows (both ranks: the follower gets the embeddings over the host channel)
void Qwen4Exp::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_IMG, rows, 0, (int)rows.size());
    comm_->send_host(emb, rows.size() * d_ * 2);
  }
  stage_images_local(rows, emb);
}

void Qwen4Exp::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  VE_CHECK((int)rows.size() <= mr_, "stage_images: %zu rows (max %d)", rows.size(), mr_);
  if (rows.empty()) return;
  VE_CUDA(cudaStreamSynchronize(st_));   // the previous step's graph may still read the staging buffers
  VE_CUDA(cudaMemcpyAsync(img_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_stage_, emb, rows.size() * d_ * 2, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaStreamSynchronize(st_));   // emb is the caller's host buffer
  n_img_ = (int)rows.size();
}

void Qwen4Exp::set_rope_grids(const std::vector<int>& grids) {
  VE_CHECK(grids.size() % 3 == 0, "set_rope_grids: %zu values", grids.size());
  if (grids.empty() && rope_grids_[slot_].empty()) return;   // text after text (the follower decides alike)
  if (leader()) send_cmd(CMD_GRIDS, grids, 0);
  rope_grids_[slot_] = grids;
}

void Qwen4Exp::serve_follower() {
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
      case CMD_IMG: {
        std::vector<uint16_t> e((size_t)c.a * d_);
        comm_->recv_host(e.data(), e.size() * 2);
        stage_images_local(tok, e.data());
        break;
      }
      case CMD_GRIDS: set_rope_grids(tok); break;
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
      case CMD_PERSIST_SAVE: persist_save(c.a, c.pos0); break;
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
      case CMD_STOP: VE_CUDA(cudaStreamSynchronize(st_)); return;
      default: VE_CHECK(false, "follower: unknown command %d", c.op);
    }
  }
}

void Qwen4Exp::stop_follower() {
  if (leader()) send_cmd(CMD_STOP, {}, 0);
}

void Qwen4Exp::set_all_logits(bool on) {
  VE_CHECK(tp_ == 1, "perplexity mode needs the full vocabulary (tp = 1)");
  all_logits_ = on;
  if (on && !logits_all_) {
    logits_all_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * vocab_local_ * 4));
    nll_dev_ = static_cast<float*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
    top1_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
    tgt_dev_ = static_cast<int*>(dalloc(arena_, (size_t)ALL_LOGITS_ROWS * 4));
  }
}

void Qwen4Exp::dump_calib() {
  if (calib_path_.empty()) return;
  VE_CUDA(cudaStreamSynchronize(st_));
  std::ofstream f(calib_path_ + (tp_ > 1 ? ".r" + std::to_string(rank_) : std::string()));
  std::vector<unsigned> h((size_t)(n_exp_ + 1) * 2);
  f << "{\"amax\": [";
  for (size_t l = 0; l < layers_.size(); l++) {
    VE_CUDA(cudaMemcpy(h.data(), layers_[l].calib, h.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    f << (l ? "," : "") << "[";
    for (int e = 0; e <= n_exp_; e++) {
      float v[2];
      std::memcpy(v, &h[(size_t)e * 2], sizeof v);
      f << (e ? "," : "") << "[" << v[0] << "," << v[1] << "]";
    }
    f << "]";
  }
  f << "]}\n";
  std::fprintf(stderr, "[qwen4exp] expert-input amax of %zu layers -> %s\n", layers_.size(), calib_path_.c_str());
}

void Qwen4Exp::rows_nll(const int* targets, float* nll, int* top1) {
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
