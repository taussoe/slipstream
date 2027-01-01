// Mistral Large 5 / NemoChonk engine implementation (Nano-95B-A7B & Flash-422B-A24B).
#include "models/nemochonk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "comm/comm.h"
#include "core/check.h"
#include "kernels/fp4_a4_dense.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/h3_gemm.cuh"
#include "kernels/mx4_gemm.cuh"
#include "kernels/nemochonk_ops.cuh"
#include "kernels/ops.cuh"

namespace ve {

static inline void check_cublas(cublasStatus_t st, const char* what) {
  VE_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublas error %d in %s", (int)st, what);
}

Mx8Matrix NemoChonk::load_mx8(const std::string& name) const {
  const auto& t = vb_.get(name + ".mx8");
  const auto& s = vb_.get(name + ".mx8s");
  return {static_cast<const uint8_t*>(t.dev), static_cast<const uint8_t*>(s.dev),
          (int)t.shape[0], (int)t.shape[1]};
}

Fp4Matrix NemoChonk::load_nv4(const std::string& name) const {
  return vb_.fp4(name);
}

NemoChonk::Proj NemoChonk::load_proj(const std::string& name) {
  Proj p;
  if (vb_.has(name) && vb_.get(name).kind == "fp4") {
    p.is_nv4 = true;
    p.nv4 = load_nv4(name);
    if (use_a4_pf_ && (p.nv4.n % 16 == 0) && (p.nv4.k % 64 == 0)) {
      const size_t ntiles = (size_t)(p.nv4.n / 16) * (p.nv4.k / 64);
      const size_t bytes = ntiles * 512;
      if (arena_.cap() > arena_.used() + bytes + (size_t)4ULL * 1024 * 1024 * 1024) {
        uint8_t* w_nat = static_cast<uint8_t*>(arena_.alloc(bytes));
        fp4_a4::repack_frag_to_native<<<(unsigned)ntiles, 256, 0, st_>>>(p.nv4.w, w_nat, ntiles);
        p.nv4_nat = p.nv4;
        p.nv4_nat.w = w_nat;
      }
    }
  } else {
    p.mx8 = load_mx8(name);
  }
  return p;
}

NemoChonk::NemoChonk(const std::string& weights_dir, double arena_gb, Comm* comm, int max_pos)
    : arena_((size_t)(arena_gb * 1e9)),
      vb_(weights_dir, arena_, loader_, {}),
      comm_(comm) {
  VE_CUDA(cudaStreamCreate(&st_));
  check_cublas(cublasCreate(&cublas_), "cublasCreate");
  check_cublas(cublasSetStream(cublas_, st_), "cublasSetStream");

  const Json& idx = vb_.index();
  tp_ = (int)idx["tp"].as_int();
  rank_ = (int)idx["rank"].as_int();
  if (comm_) VE_CHECK(comm_->rank() == rank_, "NemoChonk rank mismatch: comm=%d weights=%d", comm_->rank(), rank_);
  else VE_CHECK(tp_ == 1, "TP=%d weights require Comm", tp_);

  D_ = (int)idx["dim"].as_int();
  n_blocks_ = (int)idx["n_blocks"].as_int();
  vocab_ = (int)idx["vocab_size"].as_int();
  vocab_local_ = vocab_ / tp_;
  vocab_off_ = rank_ * vocab_local_;
  H_dsa_loc_ = (int)idx["n_heads"].as_int() / tp_;
  HD_dsa_ = (int)idx["head_dim"].as_int();
  F_dense_loc_ = (int)idx["hidden_dim"].as_int() / tp_;
  norm_eps_ = (float)idx["norm_eps"].as_double();
  max_forget_ = (float)idx["max_forget"].as_double();
  clamp_scale_ = (float)idx["clamp_scale"].as_double();
  residual_fp32_ = idx.has("residual_in_fp32") && idx["residual_in_fp32"].b;
  gdp_mxfp8_ = idx.has("gdp_mxfp8") && idx["gdp_mxfp8"].b;
  head_mxfp8_ = idx.has("head_mxfp8") && idx["head_mxfp8"].b;

  const Json& g = idx["gdp"];
  H_gdp_loc_ = (int)g["n_v_heads"].as_int() / tp_;
  gdp_conv_dim_ = H_gdp_loc_ * (nc::GDP_DK + nc::GDP_HH * (nc::GDP_DK + nc::GDP_DV));
  gdp_wqkvg_n_ = gdp_conv_dim_ + H_gdp_loc_ * nc::GDP_DV;
  if (g.has("decay_lower_bound") && g["decay_lower_bound"].type == Json::Number) {
    has_decay_lb_ = true;
    decay_lb_ = (float)g["decay_lower_bound"].as_double();
  }

  const Json& ds = idx["dsa"];
  idx_topk_ = (int)ds["topk"].as_int();
  idx_heads_ = (int)ds["n_heads"].as_int();
  idx_eps_ = (float)ds["norm_eps"].as_double();
  dsa_fp8_kv_ = !ds.has("fp8_kv_cache") || ds["fp8_kv_cache"].b;

  const Json& mo = idx["moe"];
  NE_ = (int)mo["num_experts"].as_int();
  TOPK_ = (int)mo["topk"].as_int();
  routed_scale_ = (float)mo["routed_scale"].as_double();
  F_moe_loc_ = (int)mo["inter"].as_int() / tp_;
  LAT_ = (int)mo["latent"].as_int();
  bias_on_logits_ = (mo["bias_space"].as_str() == "logit");
  w1_cs_ = (size_t)F_moe_loc_ * LAT_ / 2;
  w1_ss_ = (size_t)F_moe_loc_ * LAT_ / 32;
  w2_cs_ = (size_t)LAT_ * F_moe_loc_ / 2;
  w2_ss_ = (size_t)LAT_ * F_moe_loc_ / 32;
  w1_h3_cs_ = (size_t)F_moe_loc_ * LAT_ * 3 / 8;
  w2_h3_cs_ = (size_t)LAT_ * F_moe_loc_ * 3 / 8;

  const Json& mt = idx["mtp"];
  has_mtp_ = mt.has("has_mtp") && mt["has_mtp"].b;
  mtp_shortcut_ = mt.has("shortcut_moe") && mt["shortcut_moe"].b;
  mtp_idx_heads_ = mt.has("dsa_n_heads") ? (int)mt["dsa_n_heads"].as_int() : idx_heads_;

  const char* env_mp = std::getenv("VE_MAX_POS");
  const char* env_sl = std::getenv("VE_SLOTS");
  const char* env_sn = std::getenv("VE_PREFIX_SNAPS");
  const char* env_pp = std::getenv("VE_PREFIX_POOL");
  const char* env_pf = std::getenv("VE_PF_ROWS");
  const char* env_a4 = std::getenv("VE_NC_A4_PF");
  const char* env_bf = std::getenv("VE_NC_PF_BF16");
  use_a4_pf_ = (!env_a4 || std::atoi(env_a4) != 0) && (!env_bf || std::atoi(env_bf) == 0);
  max_pos_ = max_pos > 0 ? max_pos : (env_mp ? std::atoi(env_mp) : 16384);
  max_pos_ = std::max(nc::KV_PG, (max_pos_ / nc::KV_PG) * nc::KV_PG);
  nslots_ = env_sl ? std::max(1, std::min(nc::MAX_SEG, std::atoi(env_sl))) : 1;
  kv_.pool = env_pp ? (std::atoi(env_pp) != 0) : true;
  nsnap_ = env_sn ? std::max(0, std::atoi(env_sn)) : (kv_.pool ? std::max(16, 4 * nslots_) : 2 * nslots_);
  if (nsnap_ <= 0) kv_.pool = false;
  mr_ = env_pf ? std::max(512, std::min(MAX_ROWS, std::atoi(env_pf))) : 2048;
  // Cap prefill chunk so TP2 allreduce (mr_ * D_ * 4 bytes) fits comfortably inside Comm's slot buffer!
  if (tp_ > 1 && (size_t)mr_ * D_ * 4 > (size_t)8192 * 2560 * 4) {
    mr_ = std::min(mr_, 2048);
  }
  sh_.resize(nslots_);

  // ---- Bind weights ----
  embed_ = vb_.dev<__nv_bfloat16>("embed");
  if (head_mxfp8_) head_mx8_ = load_mx8("head");
  else head_ = vb_.dev<__nv_bfloat16>("head");
  final_norm_ = vb_.dev<float>("norm");
  readout_ = vb_.dev<float>("readout");

  blocks_.resize(n_blocks_);
  const Json& blks = idx["blocks"];
  for (int i = 0; i < n_blocks_; i++) {
    Block& b = blocks_[i];
    const std::string p = "B" + std::to_string(i) + ".";
    b.is_gdp = (blks[i]["mixer"].as_str() == "gdp");
    const std::string ff = blks[i]["ffn"].as_str();
    b.ffn_kind = (ff == "none") ? 0 : ((ff == "dense") ? 1 : 2);
    b.attn_r = vb_.dev<float>(p + "attn_r");
    b.attn_w = vb_.dev<float>(p + "attn_w");
    b.attn_ret = vb_.dev<float>(p + "attn_ret");
    b.attn_norm = vb_.dev<float>(p + "attn_norm");

    if (b.is_gdp) {
      b.gi = n_gdp_++;
      if (gdp_mxfp8_) {
        b.gdp_wqkvg = load_proj(p + "gdp.wqkvg");
        b.gdp_wo = load_proj(p + "gdp.wo");
      } else {
        b.gdp_wqkvg_bf = vb_.dev<__nv_bfloat16>(p + "gdp.wqkvg");
        b.gdp_wo_bf = vb_.dev<__nv_bfloat16>(p + "gdp.wo");
      }
      b.gdp_wdb = vb_.dev<__nv_bfloat16>(p + "gdp.wdb");
      b.gdp_conv = vb_.dev<float>(p + "gdp.conv");
      b.gdp_A_log = vb_.dev<float>(p + "gdp.A_log");
      b.gdp_dt_bias = vb_.dev<float>(p + "gdp.dt_bias");
      b.gdp_o_norm = vb_.dev<float>(p + "gdp.o_norm");
    } else {
      b.di = n_dsa_++;
      b.dsa_wqkv = load_proj(p + "dsa.wqkv");
      b.dsa_wo = load_proj(p + "dsa.wo");
      b.dsa_idx_wqb = load_mx8(p + "dsa.idx_wqb");
      b.dsa_idx_wk = vb_.dev<__nv_bfloat16>(p + "dsa.idx_wk");
      b.dsa_idx_wproj = vb_.dev<__nv_bfloat16>(p + "dsa.idx_wproj");
      b.dsa_idx_qn_w = vb_.dev<float>(p + "dsa.idx_qn_w");
      b.dsa_idx_qn_b = vb_.dev<float>(p + "dsa.idx_qn_b");
      b.dsa_idx_kn_w = vb_.dev<float>(p + "dsa.idx_kn_w");
      b.dsa_idx_kn_b = vb_.dev<float>(p + "dsa.idx_kn_b");
    }

    if (b.ffn_kind != 0) {
      b.ffn_r = vb_.dev<float>(p + "ffn_r");
      b.ffn_w = vb_.dev<float>(p + "ffn_w");
      b.ffn_ret = vb_.dev<float>(p + "ffn_ret");
      b.ffn_norm = vb_.dev<float>(p + "ffn_norm");
    }
    if (b.ffn_kind == 1) {
      b.dense_w1 = load_proj(p + "dense.w1");
      b.dense_w2 = load_proj(p + "dense.w2");
    } else if (b.ffn_kind == 2) {
      b.sc_r = vb_.dev<float>(p + "sc_r");
      b.sc_norm = vb_.dev<float>(p + "sc_norm");
      b.moe_gate = vb_.dev<__nv_bfloat16>(p + "moe.gate");
      b.moe_bias = vb_.dev<float>(p + "moe.bias");
      b.moe_down_proj_on = vb_.has(p + "moe.down.mx8") || (vb_.has(p + "moe.down") && vb_.get(p + "moe.down").kind == "fp4");
      if (b.moe_down_proj_on) b.moe_down_proj = load_proj(p + "moe.down");
      else b.moe_down = vb_.dev<__nv_bfloat16>(p + "moe.down");
      b.moe_rnorm = vb_.dev<float>(p + "moe.rnorm");
      b.moe_up_proj_on = vb_.has(p + "moe.up.mx8") || (vb_.has(p + "moe.up") && vb_.get(p + "moe.up").kind == "fp4");
      if (b.moe_up_proj_on) b.moe_up_proj = load_proj(p + "moe.up");
      else b.moe_up = vb_.dev<__nv_bfloat16>(p + "moe.up");
      b.moe_sh_w1 = load_proj(p + "moe.sh_w1");
      b.moe_sh_w2 = load_proj(p + "moe.sh_w2");
      b.moe_h3 = blks[i].has("moe_fmt") && blks[i]["moe_fmt"].as_str() == "h3";
      if (b.moe_h3) {
        b.moe_w1_c = vb_.dev<uint8_t>(p + "moe.w1.h3");
        b.moe_w1_s = vb_.dev<uint8_t>(p + "moe.w1.h3s");
        b.moe_w2_c = vb_.dev<uint8_t>(p + "moe.w2.h3");
        b.moe_w2_s = vb_.dev<uint8_t>(p + "moe.w2.h3s");
      } else {
        b.moe_w1_c = vb_.dev<uint8_t>(p + "moe.w1.mx4");
        b.moe_w1_s = vb_.dev<uint8_t>(p + "moe.w1.mx4s");
        b.moe_w2_c = vb_.dev<uint8_t>(p + "moe.w2.mx4");
        b.moe_w2_s = vb_.dev<uint8_t>(p + "moe.w2.mx4s");
        static const bool mxf4_native = [] { const char* e = std::getenv("VE_NC_MXF4_NATIVE"); return !e || std::atoi(e) != 0; }();
        if (mxf4_native) {
          const size_t w1_tiles = ((size_t)NE_ * w1_cs_) / 512;
          const size_t w2_tiles = ((size_t)NE_ * w2_cs_) / 512;
          mx4::repack_frag_to_native_inplace<<<(unsigned)((w1_tiles + 7) / 8), 256, 0, st_>>>(
              const_cast<uint8_t*>(b.moe_w1_c), w1_tiles);
          mx4::repack_frag_to_native_inplace<<<(unsigned)((w2_tiles + 7) / 8), 256, 0, st_>>>(
              const_cast<uint8_t*>(b.moe_w2_c), w2_tiles);
          b.moe_w1_nat = b.moe_w1_c;
          b.moe_w2_nat = b.moe_w2_c;
        }
      }
    }
  }

  if (has_mtp_) {
    mtp_.norm_e = vb_.dev<float>("mtp.norm_e");
    mtp_.norm_h = vb_.dev<float>("mtp.norm_h");
    mtp_.norm = vb_.dev<float>("mtp.norm");
    mtp_.linear = load_mx8("mtp.linear");
    mtp_.attn_norm = vb_.dev<float>("mtp.attn_norm");
    mtp_.ffn_norm = vb_.dev<float>("mtp.ffn_norm");
    if (mtp_shortcut_) mtp_.sc_norm = vb_.dev<float>("mtp.sc_norm");
    mtp_.dsa_wqkv = load_proj("mtp.dsa.wqkv");
    mtp_.dsa_wo = load_proj("mtp.dsa.wo");
    mtp_.dsa_idx_wqb = load_mx8("mtp.dsa.idx_wqb");
    mtp_.dsa_idx_wk = vb_.dev<__nv_bfloat16>("mtp.dsa.idx_wk");
    mtp_.dsa_idx_wproj = vb_.dev<__nv_bfloat16>("mtp.dsa.idx_wproj");
    mtp_.dsa_idx_qn_w = vb_.dev<float>("mtp.dsa.idx_qn_w");
    mtp_.dsa_idx_qn_b = vb_.dev<float>("mtp.dsa.idx_qn_b");
    mtp_.dsa_idx_kn_w = vb_.dev<float>("mtp.dsa.idx_kn_w");
    mtp_.dsa_idx_kn_b = vb_.dev<float>("mtp.dsa.idx_kn_b");
    mtp_.moe_gate = vb_.dev<__nv_bfloat16>("mtp.moe.gate");
    mtp_.moe_bias = vb_.dev<float>("mtp.moe.bias");
    mtp_.moe_down_proj_on = vb_.has("mtp.moe.down.mx8") || (vb_.has("mtp.moe.down") && vb_.get("mtp.moe.down").kind == "fp4");
    if (mtp_.moe_down_proj_on) mtp_.moe_down_proj = load_proj("mtp.moe.down");
    else mtp_.moe_down = vb_.dev<__nv_bfloat16>("mtp.moe.down");
    mtp_.moe_rnorm = vb_.dev<float>("mtp.moe.rnorm");
    mtp_.moe_up_proj_on = vb_.has("mtp.moe.up.mx8") || (vb_.has("mtp.moe.up") && vb_.get("mtp.moe.up").kind == "fp4");
    if (mtp_.moe_up_proj_on) mtp_.moe_up_proj = load_proj("mtp.moe.up");
    else mtp_.moe_up = vb_.dev<__nv_bfloat16>("mtp.moe.up");
    mtp_.moe_sh_w1 = load_proj("mtp.moe.sh_w1");
    mtp_.moe_sh_w2 = load_proj("mtp.moe.sh_w2");
    mtp_.moe_h3 = mt.has("moe_fmt") && mt["moe_fmt"].as_str() == "h3";
    if (mtp_.moe_h3) {
      mtp_.moe_w1_c = vb_.dev<uint8_t>("mtp.moe.w1.h3");
      mtp_.moe_w1_s = vb_.dev<uint8_t>("mtp.moe.w1.h3s");
      mtp_.moe_w2_c = vb_.dev<uint8_t>("mtp.moe.w2.h3");
      mtp_.moe_w2_s = vb_.dev<uint8_t>("mtp.moe.w2.h3s");
    } else {
      mtp_.moe_w1_c = vb_.dev<uint8_t>("mtp.moe.w1.mx4");
      mtp_.moe_w1_s = vb_.dev<uint8_t>("mtp.moe.w1.mx4s");
      mtp_.moe_w2_c = vb_.dev<uint8_t>("mtp.moe.w2.mx4");
      mtp_.moe_w2_s = vb_.dev<uint8_t>("mtp.moe.w2.mx4s");
    }
  }

  // ---- Allocate per-slot persistent states ----
  auto alloc_zero = [&](size_t bytes) -> void* {
    void* p = arena_.alloc(bytes);
    VE_CUDA(cudaMemset(p, 0, bytes));
    return p;
  };
  gdp_S_sl_ = (size_t)n_gdp_ * H_gdp_loc_ * nc::GDP_DK * nc::GDP_DV;
  gdp_conv_sl_ = (size_t)n_gdp_ * 3 * gdp_conv_dim_;
  gdp_raw_sl_ = (size_t)n_gdp_ * MAX_R * gdp_conv_dim_;
  gdp_S_ = static_cast<float*>(alloc_zero((size_t)nslots_ * gdp_S_sl_ * sizeof(float)));
  gdp_conv_st_ = static_cast<float*>(alloc_zero((size_t)nslots_ * gdp_conv_sl_ * sizeof(float)));
  gdp_conv_raw_ = static_cast<float*>(alloc_zero((size_t)nslots_ * gdp_raw_sl_ * sizeof(float)));
  mtp_chain_ = static_cast<float*>(alloc_zero((size_t)nslots_ * D_ * sizeof(float)));

  // Lazy-commit buffers [nslots][n_gdp][2][MAX_R]
  const size_t n_lc = (size_t)nslots_ * n_gdp_ * 2 * MAX_R;
  gdp_q_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_DK * sizeof(float)));
  gdp_k_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK * sizeof(float)));
  gdp_v_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DV * sizeof(float)));
  gdp_g_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * sizeof(float)));
  gdp_b_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * sizeof(float)));
  gdp_tok_tab_ = static_cast<nc::GdpToken*>(alloc_zero(n_lc * sizeof(nc::GdpToken)));
  gdp_pf_tab_ = static_cast<nc::GdpToken*>(alloc_zero((size_t)mr_ * sizeof(nc::GdpToken)));
  multi_meta_dev_ = static_cast<nc::MultiMeta*>(alloc_zero(sizeof(nc::MultiMeta)));

  // ---- Allocate scratch buffers FIRST so paged KV pool takes the exact remaining arena headroom ----
  const int tot_dsa = n_dsa_ + (has_mtp_ ? 1 : 0);
  const int max_act_w = std::max({2 * D_, gdp_wqkvg_n_, F_dense_loc_, F_moe_loc_, (H_dsa_loc_ + 2) * HD_dsa_});
  tok_dev_ = static_cast<int*>(arena_.alloc((size_t)mr_ * sizeof(int)));
  pos_dev_ = static_cast<int*>(arena_.alloc((size_t)mr_ * sizeof(int)));
  ctl_dev_ = static_cast<int*>(arena_.alloc(6 * sizeof(int)));
  if (const char* ng = std::getenv("VE_NO_GRAPHS")) use_graphs_ = (std::atoi(ng) == 0);
  streams_ = static_cast<float*>(arena_.alloc((size_t)mr_ * nc::NUM_STREAMS * D_ * sizeof(float)));
  x_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__nv_bfloat16)));
  sc_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * D_ * sizeof(__nv_bfloat16)));
  act_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__nv_bfloat16)));
  x_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__half)));
  sc_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * D_ * sizeof(__half)));
  act_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__half)));
  moe_z_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(__half)));
  xq_ = static_cast<uint8_t*>(arena_.alloc((size_t)mr_ * max_act_w));
  xs_ = static_cast<uint8_t*>(arena_.alloc((size_t)mr_ * std::max(max_act_w / 32, fp4_a4::qs_ld(max_act_w))));
  xs2_ = static_cast<float*>(arena_.alloc((size_t)mr_ * sizeof(float)));
  buf_a_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  buf_b_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  buf_c_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  y_attn_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  y_ffn_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  y_extra_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  h_main_last_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  h_mtp_last_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  logits_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * vocab_local_ * sizeof(float)));
  mtp_logits_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * vocab_local_ * sizeof(float)));

  // DSA scratch (idx_scores_ chunked to IDX_CHUNK rows, stride 256-aligned for float4 12-bit top-K!)
  idx_scores_stride_ = (max_pos_ + 255) & ~255;
  idx_scores_ = static_cast<float*>(arena_.alloc((size_t)IDX_CHUNK * idx_scores_stride_ * sizeof(float)));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM));
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  auto set_fp4_attr = [&]() {
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<2>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<3>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<4>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<5>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<6>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<7>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<8>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<9>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<9>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<10>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<10>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<11>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<11>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<12>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<13>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<13>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<14>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<14>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<15>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<15>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<16>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<24, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_st_smem<24, 2>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_st_smem<32, 2>()));
  };
  set_fp4_attr();
  fp4_a4::set_gemm_attrs();
  VE_CUDA(cudaFuncSetAttribute(nc::gdp_recurrence_prefill_tf32, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)nc::GDP_TF32_SMEM));
  VE_CUDA(cudaFuncSetAttribute(nc::dsa_mqa_prefill_tc_dense4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)nc::DSA_DENSE4_SMEM));

  // Optional 2-stage SVD-256 + Exact Top-512 Re-Rank MTP LM Head (cuts MTP head DRAM traffic 12x-20x!)
  const char* full_head_env = std::getenv("VE_MTP_FULL_HEAD");
  const bool want_mtp_svd = has_mtp_ && head_mxfp8_ && (vocab_local_ % 16 == 0) && (D_ % 32 == 0) &&
                            (!full_head_env || std::atoi(full_head_env) == 0);
  if (want_mtp_svd) {
    mtp_head_v_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)MTP_SVD_K * D_ * sizeof(__nv_bfloat16)));
    uint8_t* u_w = static_cast<uint8_t*>(arena_.alloc((size_t)vocab_local_ * MTP_SVD_K));
    uint8_t* u_s = static_cast<uint8_t*>(arena_.alloc((size_t)vocab_local_ * (MTP_SVD_K / 32)));
    mtp_head_u_ = {u_w, u_s, vocab_local_, MTP_SVD_K};
    mtp_z_f32_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * MTP_SVD_K * sizeof(float)));
    mtp_z_h_ = static_cast<__half*>(arena_.alloc((size_t)MAX_DEC * MTP_SVD_K * sizeof(__half)));
    mtp_cand_ = static_cast<int*>(arena_.alloc((size_t)MAX_DEC * 1024 * sizeof(int)));
    build_mtp_head_svd();
    mtp_svd_on_ = true;
  }
  topk_idx_ = static_cast<int*>(arena_.alloc((size_t)mr_ * idx_topk_ * sizeof(int)));
  idx_hist12_ = static_cast<uint32_t*>(arena_.alloc((size_t)MAX_DEC * nc::TOPK_BINS * sizeof(uint32_t)));
  idx_tk_state_ = static_cast<nc::TopkRowState*>(arena_.alloc((size_t)MAX_DEC * sizeof(nc::TopkRowState)));
  idx_tie_keys_ = static_cast<uint64_t*>(arena_.alloc((size_t)MAX_DEC * nc::TOPK_TIE_CAP * sizeof(uint64_t)));
  idx_loc_keys_ = static_cast<uint64_t*>(arena_.alloc((size_t)MAX_DEC * idx_topk_ * sizeof(uint64_t)));
  idx_rem_keys_ = static_cast<uint64_t*>(arena_.alloc((size_t)MAX_DEC * idx_topk_ * sizeof(uint64_t)));
  constexpr int MAX_NSPLIT = 32;
  mqa_part_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * H_dsa_loc_ * MAX_NSPLIT * HD_dsa_ * sizeof(float)));
  mqa_ml_ = static_cast<float2*>(arena_.alloc((size_t)MAX_DEC * H_dsa_loc_ * MAX_NSPLIT * sizeof(float2)));

  // MoE scratch (groups of <= 32 rows for high SM occupancy!)
  const int max_pairs = mr_ * TOPK_;
  const int max_groups = NE_ + max_pairs / 32 + 16;
  moe_logits_ = static_cast<float*>(arena_.alloc((size_t)mr_ * NE_ * sizeof(float)));
  moe_z_f32_ = static_cast<float*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(float)));
  moe_z_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(__nv_bfloat16)));
  moe_hpair_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)max_pairs * F_moe_loc_ * sizeof(__nv_bfloat16)));
  moe_hq_ = static_cast<uint8_t*>(arena_.alloc((size_t)max_pairs * F_moe_loc_));
  moe_hs_ = static_cast<uint8_t*>(arena_.alloc((size_t)max_pairs * (F_moe_loc_ / 32)));
  moe_ypair_ = static_cast<float*>(arena_.alloc((size_t)max_pairs * LAT_ * sizeof(float)));
  moe_routed_ = static_cast<float*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(float)));
  pair_e_ = static_cast<int*>(arena_.alloc((size_t)max_pairs * sizeof(int)));
  pair_w_ = static_cast<float*>(arena_.alloc((size_t)max_pairs * sizeof(float)));
  group_e_ = static_cast<int*>(arena_.alloc((size_t)max_groups * sizeof(int)));
  group_off_ = static_cast<int*>(arena_.alloc((size_t)max_groups * sizeof(int)));
  group_cnt_ = static_cast<int*>(arena_.alloc((size_t)max_groups * sizeof(int)));
  pair_list_ = static_cast<int*>(arena_.alloc((size_t)max_pairs * sizeof(int)));
  n_groups_ = static_cast<int*>(arena_.alloc(sizeof(int)));

  // Picking / sampling / logprobs scratch
  pick_val_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * (3 + 2 * ops::SAMPLE_K) * 2 * sizeof(float)));
  pick_id_ = static_cast<int*>(arena_.alloc((size_t)MAX_DEC * sizeof(int)));
  rs_dev_ = static_cast<ops::RowSample*>(arena_.alloc((size_t)MAX_DEC * sizeof(ops::RowSample)));
  const int vocab_words = (vocab_ + 31) / 32;
  mask_bits_ = static_cast<uint32_t*>(arena_.alloc((size_t)MAX_DEC * vocab_words * sizeof(uint32_t)));
  mask_on_ = static_cast<char*>(arena_.alloc((size_t)MAX_DEC));
  lp_buf_ = static_cast<float*>(arena_.alloc((size_t)MAX_DEC * (3 + 2 * 24) * 2 * sizeof(float)));

  // Optional Pixtral 30-layer Vision Tower (rank 0 encodes; staged image embeddings forwarded to rank 1 over comm_)
  if (const char* vdir = std::getenv("VE_VISION"); vdir && *vdir) {
    const char* vm = std::getenv("VE_VISION_MAX_TOKENS");
    const int vmax = vm ? std::max(256, std::atoi(vm)) : 3025;
    if (rank_ == 0) {
      vis_ = std::make_unique<VisionTower>(vdir, arena_, loader_, vmax);
      VE_CHECK(vis_->out_dim() == D_, "vision out_dim %d != model D %d", vis_->out_dim(), D_);
    }
    img_rows_dev_ = static_cast<int*>(arena_.alloc((size_t)mr_ * sizeof(int)));
    img_emb_dev_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * D_ * sizeof(__nv_bfloat16)));
  }

  // Paged DSA KV & indexer K pool: takes exact remaining arena room (one contiguous slab, zero fragmentation!)
  kv_maxpg_ = (max_pos_ + nc::KV_PG - 1) / nc::KV_PG;
  kv_pt_dev_ = static_cast<int*>(alloc_zero((size_t)nslots_ * kv_maxpg_ * sizeof(int)));
  VE_CUDA(cudaMallocHost(&kv_pt_host_, (size_t)nslots_ * kv_maxpg_ * sizeof(int)));
  std::memset(kv_pt_host_, 0, (size_t)nslots_ * kv_maxpg_ * sizeof(int));

  const size_t per_tok_bytes = (size_t)n_dsa_ * nc::FP8_KV_ROW_BYTES + (size_t)tot_dsa * nc::FP8_IDX_ROW_BYTES +
                               (has_mtp_ ? (size_t)2 * nc::DSA_HD * sizeof(__nv_bfloat16) : 0);
  const size_t page_bytes = (size_t)nc::KV_PG * per_tok_bytes;
  {
    const size_t avail = (arena_.cap() > arena_.reserved()) ? (arena_.cap() - arena_.reserved()) : 0;
    long long pages = (long long)(avail / page_bytes);
    if (const char* e = std::getenv("VE_KV_TOKENS"); e && *e) {
      const long long req = (std::atoll(e) + nc::KV_PG - 1) / nc::KV_PG;
      pages = std::min(pages, req);
    }
    if (tp_ > 1) {
      long long peer = 0;
      if (rank_ == 0) { comm_->send_host(&pages, sizeof pages); comm_->recv_host(&peer, sizeof peer); }
      else { comm_->recv_host(&peer, sizeof peer); comm_->send_host(&pages, sizeof pages); }
      pages = std::min(pages, peer);
    }
    const long long fit_pos = std::min<long long>(max_pos_, pages * (long long)nc::KV_PG);
    VE_CHECK(fit_pos >= 2048 && pages >= 8,
             "NemoChonk KV pool too small (%lld pages = %lld tokens in %.1f GB arena, reserved=%.2f GB, nslots=%d); raise VE_ARENA_GB",
             pages, pages * (long long)nc::KV_PG, arena_gb, arena_.reserved() / 1e9, nslots_);
    if (fit_pos < max_pos_) {
      std::fprintf(stderr, "[nemochonk] auto-capped max_pos from %d to %lld to fit %.1f GB arena (pages=%lld, nslots=%d)\n",
                   max_pos_, fit_pos, arena_gb, pages, nslots_);
      max_pos_ = (int)fit_pos;
    }
    kv_pages_ = (int)pages;
  }
  kv_dsa_ls_ = (size_t)kv_pages_ * nc::KV_PG * nc::FP8_KV_ROW_BYTES;
  kv_idx_ls_ = (size_t)kv_pages_ * nc::KV_PG * nc::FP8_IDX_ROW_BYTES;
  const size_t dsa_total = (size_t)n_dsa_ * kv_dsa_ls_;
  const size_t idx_total = (size_t)tot_dsa * kv_idx_ls_;
  const size_t mtp_total = has_mtp_ ? ((size_t)kv_pages_ * nc::KV_PG * 2 * nc::DSA_HD * sizeof(__nv_bfloat16)) : 0;
  uint8_t* kv_slab = static_cast<uint8_t*>(alloc_zero(dsa_total + idx_total + mtp_total));
  dsa_kv_fp8_ = kv_slab;
  dsa_idx_k_ = kv_slab + dsa_total;
  if (has_mtp_) mtp_kv_bf16_ = reinterpret_cast<__nv_bfloat16*>(kv_slab + dsa_total + idx_total);
  kv_.init(kv_pages_, nslots_, nc::KV_PG);

  // Prefix snapshots (host pinned: GDP S + conv_st + last logits row + last hidden row)
  if (nsnap_ > 0) {
    snap_bytes_ = (gdp_S_sl_ + gdp_conv_sl_ + (size_t)vocab_local_ + (size_t)D_) * sizeof(float);
    VE_CUDA(cudaMallocHost(&snap_host_, (size_t)nsnap_ * snap_bytes_));
    snap_meta_.resize(nsnap_);
  }

  // Ensure all constructor-time GPU weight repacks (fp4_a4::repack_frag_to_native, MTP SVD) finish before first step!
  VE_CUDA(cudaStreamSynchronize(st_));

  std::fprintf(stderr, "[nemochonk] D=%d blocks=%d (gdp=%d dsa=%d) H_gdp=%d H_dsa=%d NE=%d LAT=%d F_moe=%d "
                       "tp=%d/%d mtp=%d max_pos=%d kv_pool=%dp(%lldtok) slots=%d pool=%d snaps=%d arena=%.2f/%.2f GB\n",
               D_, n_blocks_, n_gdp_, n_dsa_, H_gdp_loc_ * tp_, H_dsa_loc_ * tp_, NE_, LAT_, F_moe_loc_ * tp_,
               rank_, tp_, (int)has_mtp_, max_pos_, kv_pages_, (long long)kv_pages_ * nc::KV_PG, nslots_,
               (int)kv_.pool, nsnap_, arena_.used() / 1e9, arena_gb);
}

NemoChonk::~NemoChonk() {
  for (int r = 0; r <= GRAPH_MAX_R; r++) {
    if (dec_graph_[r]) cudaGraphExecDestroy(dec_graph_[r]);
    if (dec_graph_sparse_[r]) cudaGraphExecDestroy(dec_graph_sparse_[r]);
    if (mtp_graph_[r]) cudaGraphExecDestroy(mtp_graph_[r]);
    if (mtp_graph_sparse_[r]) cudaGraphExecDestroy(mtp_graph_sparse_[r]);
  }
  for (int r = 0; r <= MAX_DEC; r++) {
    if (multi_graph_[r]) cudaGraphExecDestroy(multi_graph_[r]);
    if (multi_graph_sparse_[r]) cudaGraphExecDestroy(multi_graph_sparse_[r]);
    if (mtp_multi_graph_[r]) cudaGraphExecDestroy(mtp_multi_graph_[r]);
    if (mtp_multi_graph_sparse_[r]) cudaGraphExecDestroy(mtp_multi_graph_sparse_[r]);
  }
  if (kv_pt_host_) cudaFreeHost(kv_pt_host_);
  if (snap_host_) cudaFreeHost(snap_host_);
  if (pen_prm_) cudaFree(pen_prm_);
  if (cublas_) cublasDestroy(cublas_);
  if (st_) cudaStreamDestroy(st_);
}

// ---- Paged KV Pool Bookkeeping ----
void NemoChonk::kv_reserve(const std::vector<KvPages::Need>& need) {
  std::vector<char> dirty;
  try {
    kv_.reserve(need, dirty);
  } catch (const std::exception& e) {
    VE_CHECK(false, "%s", e.what());
  }
  for (auto& st : kv_.take_evicted()) kv_evicted_.push_back(st);
  kv_upload(dirty);
}

void NemoChonk::kv_upload(const std::vector<char>& dirty) {
  for (int s = 0; s < (int)dirty.size(); s++) {
    if (!dirty[s]) continue;
    int* row = kv_pt_host_ + (size_t)s * kv_maxpg_;
    const auto& v = kv_.table(s);
    for (int i = 0; i < kv_maxpg_; i++) row[i] = i < (int)v.size() ? v[i] : 0;
    VE_CUDA(cudaMemcpyAsync(kv_pt_dev_ + (size_t)s * kv_maxpg_, row, (size_t)kv_maxpg_ * sizeof(int),
                            cudaMemcpyHostToDevice, st_));
  }
}

void NemoChonk::kv_copy(const std::vector<KvPages::Copy>& cp) {
  if (cp.empty()) return;
  const int tot_dsa = n_dsa_ + (has_mtp_ ? 1 : 0);
  const size_t dsa_pb = (size_t)nc::KV_PG * nc::FP8_KV_ROW_BYTES;
  const size_t idx_pb = (size_t)nc::KV_PG * nc::FP8_IDX_ROW_BYTES;
  const size_t mtp_pb = (size_t)nc::KV_PG * 2 * nc::DSA_HD * sizeof(__nv_bfloat16);
  for (const auto& c : cp) {
    for (int di = 0; di < n_dsa_; di++) {
      uint8_t* base = dsa_kv_fp8_ + (size_t)di * kv_dsa_ls_;
      VE_CUDA(cudaMemcpyAsync(base + (size_t)c.dst * dsa_pb, base + (size_t)c.src * dsa_pb, dsa_pb,
                              cudaMemcpyDeviceToDevice, st_));
    }
    for (int di = 0; di < tot_dsa; di++) {
      uint8_t* base = dsa_idx_k_ + (size_t)di * kv_idx_ls_;
      VE_CUDA(cudaMemcpyAsync(base + (size_t)c.dst * idx_pb, base + (size_t)c.src * idx_pb, idx_pb,
                              cudaMemcpyDeviceToDevice, st_));
    }
    if (has_mtp_) {
      uint8_t* base = reinterpret_cast<uint8_t*>(mtp_kv_bf16_);
      VE_CUDA(cudaMemcpyAsync(base + (size_t)c.dst * mtp_pb, base + (size_t)c.src * mtp_pb, mtp_pb,
                              cudaMemcpyDeviceToDevice, st_));
    }
  }
}

void NemoChonk::seq_park(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_PARK, {}, n, seq);
  std::vector<char> dirty;
  kv_.park(slot_, seq, n, dirty);
  kv_upload(dirty);
}

void NemoChonk::seq_map(int seq, int n, bool move, int src_slot) {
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

void NemoChonk::seq_cut(int seq, int n) {
  if (leader()) send_cmd(CMD_SEQ_CUT, {}, n, seq);
  kv_.cut(seq, n);
}

void NemoChonk::seq_order(const std::vector<std::pair<int, int>>& steps) {
  std::vector<int> flat;
  flat.reserve(steps.size() * 2);
  for (const auto& st : steps) { flat.push_back(st.first); flat.push_back(st.second); }
  if (leader()) send_cmd(CMD_SEQ_ORDER, flat, 0);
  kv_.set_order(steps);
}

std::vector<std::pair<int, int>> NemoChonk::seq_evicted() {
  std::vector<std::pair<int, int>> r;
  r.swap(kv_evicted_);
  return r;
}

void NemoChonk::seq_clear() {
  if (leader()) send_cmd(CMD_SEQ_CLEAR, {}, 0);
  std::vector<char> dirty;
  kv_.clear(dirty);
  kv_evicted_.clear();
  kv_upload(dirty);
}

// ---- Linear GEMMs ----
// For R <= 16 and K % 8 == 0: batch-invariant bf16_gemv_dec_t<1..16> (100% bit-exact draft == serial).
// For R > 16: cuBLAS BF16 Tensor Core GEMM.
void NemoChonk::mm_bf16(const __nv_bfloat16* W, int N, int K, const __nv_bfloat16* x, int R, float* y) {
  if (R <= MAX_DEC && (K % 8 == 0)) {
    // Batch-invariant decode GEMV across R = 1..32 (for R = 17..32, split into 16 + (R-16) for exact C8 determinism!)
    if (R > 16) {
      mm_bf16(W, N, K, x, 16, y);
      mm_bf16(W, N, K, x + (size_t)16 * K, R - 16, y + (size_t)16 * N);
      return;
    }
    const int nb = (N + 3) / 4;
    switch (R) {
      case 1: nc::bf16_gemv_dec_t<1><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 2: nc::bf16_gemv_dec_t<2><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 3: nc::bf16_gemv_dec_t<3><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 4: nc::bf16_gemv_dec_t<4><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 5: nc::bf16_gemv_dec_t<5><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 6: nc::bf16_gemv_dec_t<6><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 7: nc::bf16_gemv_dec_t<7><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 8: nc::bf16_gemv_dec_t<8><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 9: nc::bf16_gemv_dec_t<9><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 10: nc::bf16_gemv_dec_t<10><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 11: nc::bf16_gemv_dec_t<11><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 12: nc::bf16_gemv_dec_t<12><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 13: nc::bf16_gemv_dec_t<13><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 14: nc::bf16_gemv_dec_t<14><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 15: nc::bf16_gemv_dec_t<15><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
      case 16: nc::bf16_gemv_dec_t<16><<<nb, 128, 0, st_>>>(W, N, K, x, y); return;
    }
  }
  const float alpha = 1.f, beta = 0.f;
  check_cublas(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, R, K, &alpha,
                            W, CUDA_R_16BF, K, x, CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "mm_bf16");
}

void NemoChonk::mm_bf16_shard(const __nv_bfloat16* W, int N, int K_full, int k_off, int K_loc,
                              const __nv_bfloat16* x, int R, float* y) {
  if (R <= MAX_DEC && (K_loc % 8 == 0)) {
    if (R > 16) {
      mm_bf16_shard(W, N, K_full, k_off, K_loc, x, 16, y);
      mm_bf16_shard(W, N, K_full, k_off, K_loc, x + (size_t)16 * K_full, R - 16, y + (size_t)16 * N);
      return;
    }
    const int nb = (N + 3) / 4;
    switch (R) {
      case 1: nc::bf16_gemv_dec_shard_t<1><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 2: nc::bf16_gemv_dec_shard_t<2><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 3: nc::bf16_gemv_dec_shard_t<3><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 4: nc::bf16_gemv_dec_shard_t<4><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 5: nc::bf16_gemv_dec_shard_t<5><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 6: nc::bf16_gemv_dec_shard_t<6><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 7: nc::bf16_gemv_dec_shard_t<7><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 8: nc::bf16_gemv_dec_shard_t<8><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 9: nc::bf16_gemv_dec_shard_t<9><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 10: nc::bf16_gemv_dec_shard_t<10><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 11: nc::bf16_gemv_dec_shard_t<11><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 12: nc::bf16_gemv_dec_shard_t<12><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 13: nc::bf16_gemv_dec_shard_t<13><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 14: nc::bf16_gemv_dec_shard_t<14><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 15: nc::bf16_gemv_dec_shard_t<15><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
      case 16: nc::bf16_gemv_dec_shard_t<16><<<nb, 128, 0, st_>>>(W, N, K_full, k_off, K_loc, x, y); return;
    }
  }
  const float alpha = 1.f, beta = 0.f;
  check_cublas(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, R, K_loc, &alpha,
                            W + k_off, CUDA_R_16BF, K_full, x + k_off, CUDA_R_16BF, K_full, &beta,
                            y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "mm_bf16_shard");
}

void NemoChonk::mm_mx8(const Mx8Matrix& m, const __half* x, int R, float* y) {
  const size_t n_blocks = (size_t)R * (m.k / 32);
  fp8::quant_mx8<<<(unsigned)((n_blocks + 255) / 256), 256, 0, st_>>>(x, (size_t)R * m.k, xq_, xs_);
  if (R <= 8) {
    auto launch = [&](auto tag) {
      constexpr int RR = decltype(tag)::value;
      fp8::gemm_dec<RR><<<m.n / 16, 128, 0, st_>>>(m, xq_, xs_, y);
    };
    switch (R) {
      case 1: launch(std::integral_constant<int, 1>{}); break;
      case 2: launch(std::integral_constant<int, 2>{}); break;
      case 3: launch(std::integral_constant<int, 3>{}); break;
      case 4: launch(std::integral_constant<int, 4>{}); break;
      case 5: launch(std::integral_constant<int, 5>{}); break;
      case 6: launch(std::integral_constant<int, 6>{}); break;
      case 7: launch(std::integral_constant<int, 7>{}); break;
      case 8: launch(std::integral_constant<int, 8>{}); break;
    }
  } else if (R <= 16) {
    // 2x n8 decode tiles sharing every weight load (100% bit-identical to gemm_dec<1>, avoids 64-row prefill tile!)
    auto launch16 = [&](auto tag) {
      constexpr int RR = decltype(tag)::value;
      fp8::gemm_dec16<RR><<<m.n / 16, 128, 0, st_>>>(m, xq_, xs_, y);
    };
    switch (R) {
      case 9: launch16(std::integral_constant<int, 9>{}); break;
      case 10: launch16(std::integral_constant<int, 10>{}); break;
      case 11: launch16(std::integral_constant<int, 11>{}); break;
      case 12: launch16(std::integral_constant<int, 12>{}); break;
      case 13: launch16(std::integral_constant<int, 13>{}); break;
      case 14: launch16(std::integral_constant<int, 14>{}); break;
      case 15: launch16(std::integral_constant<int, 15>{}); break;
      case 16: launch16(std::integral_constant<int, 16>{}); break;
    }
  } else if (R <= MAX_DEC) {
    // Bit-identical to gemm_dec (same 4 split-K sets) for batched R = 17..32
    dim3 g((R + 63) / 64, (m.n + 127) / 128);
    fp8::gemm_wide<<<g, 512, fp8::SMEM, st_>>>(m, xq_, xs_, R, y);
  } else {
    dim3 g((R + 127) / 128, (m.n + 127) / 128);
    fp8::gemm_wide2<<<g, 256, fp8::SMEM2, st_>>>(m, xq_, xs_, R, y);
  }
}

void NemoChonk::mm_nv4(const Fp4Matrix& m, const Fp4Matrix* m_nat, const __half* x, int R, float* y) {
  if (R <= 16) {
    auto launch = [&](auto tag) {
      constexpr int RR = decltype(tag)::value;
      fp4_gemm_dense<RR><<<m.n / 16, FP4_THREADS, fp4_smem<RR>(), st_>>>(m, x, y);
    };
    switch (R) {
      case 1: launch(std::integral_constant<int, 1>{}); return;
      case 2: launch(std::integral_constant<int, 2>{}); return;
      case 3: launch(std::integral_constant<int, 3>{}); return;
      case 4: launch(std::integral_constant<int, 4>{}); return;
      case 5: launch(std::integral_constant<int, 5>{}); return;
      case 6: launch(std::integral_constant<int, 6>{}); return;
      case 7: launch(std::integral_constant<int, 7>{}); return;
      case 8: launch(std::integral_constant<int, 8>{}); return;
      case 9: launch(std::integral_constant<int, 9>{}); return;
      case 10: launch(std::integral_constant<int, 10>{}); return;
      case 11: launch(std::integral_constant<int, 11>{}); return;
      case 12: launch(std::integral_constant<int, 12>{}); return;
      case 13: launch(std::integral_constant<int, 13>{}); return;
      case 14: launch(std::integral_constant<int, 14>{}); return;
      case 15: launch(std::integral_constant<int, 15>{}); return;
      case 16: launch(std::integral_constant<int, 16>{}); return;
    }
  }
  if (R <= MAX_DEC) {
    // Bit-identical to fp4_gemm_dense<1> for batched decode R = 17..32!
    if (R <= 24) {
      fp4_gemm_dense_st<24, 2><<<(m.n / 16 + 1) / 2, 256, fp4_st_smem<24, 2>(), st_>>>(m, x, y);
      return;
    }
    fp4_gemm_dense_st<32, 2><<<(m.n / 16 + 1) / 2, 256, fp4_st_smem<32, 2>(), st_>>>(m, x, y);
    return;
  }
  if (m_nat && m_nat->w) {
    fp4_a4::launch_gemm(st_, *m_nat, x, R, xq_, xs_, xs2_, y);
    return;
  }
  fp4_gemm_wide<<<dim3((R + 63) / 64, (m.n + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(m, x, R, y);
}

void NemoChonk::mm_proj(const Proj& p, const __half* x, int R, float* y) {
  if (p.is_nv4) mm_nv4(p.nv4, p.nv4_nat.w ? &p.nv4_nat : nullptr, x, R, y);
  else mm_mx8(p.mx8, x, R, y);
}

void NemoChonk::mm_proj_bf16(const Proj& p, const __half* x, int R, __nv_bfloat16* yb) {
  if (p.is_nv4) {
    fp4_a4::launch_gemm(st_, p.nv4_nat, x, R, xq_, xs_, xs2_, nullptr, yb);
  } else {
    const size_t nblk = (size_t)R * (p.mx8.k / 32);
    fp8::quant_mx8<<<(unsigned)((nblk + 255) / 256), 256, 0, st_>>>(x, (size_t)R * p.mx8.k, xq_, xs_);
    dim3 g((R + 127) / 128, (p.mx8.n + 127) / 128);
    fp8::gemm_wide2<<<g, 256, fp8::SMEM2, st_>>>(p.mx8, xq_, xs_, R, nullptr, 0, 0, 0, 0, yb);
  }
}

// One-time GPU Randomized Subspace Iteration (rank=256) of head_mx8_ at load time (~0.25 s):
// Computes orthonormal V [256, D] (bf16) and U = head_mx8_ @ V^T [vocab_local, 256] (MXFP8).
void NemoChonk::build_mtp_head_svd() {
  const auto t0 = std::chrono::steady_clock::now();
  const int K = MTP_SVD_K;
  const int V = vocab_local_;
  constexpr int VCHUNK = 2048;

  // Temporary GPU buffers (freed immediately after build)
  __half* v_h = nullptr;
  __nv_bfloat16* w_chunk = nullptr;
  __nv_bfloat16* y_bf = nullptr;
  float* y_f32 = nullptr;
  float* g_f32 = nullptr;
  __half* u_h = nullptr;
  uint8_t *u_q = nullptr, *u_sc = nullptr;
  VE_CUDA(cudaMalloc(&v_h, (size_t)K * D_ * sizeof(__half)));
  VE_CUDA(cudaMalloc(&w_chunk, (size_t)VCHUNK * D_ * sizeof(__nv_bfloat16)));
  VE_CUDA(cudaMalloc(&y_f32, (size_t)K * V * sizeof(float)));
  VE_CUDA(cudaMalloc(&y_bf, (size_t)K * V * sizeof(__nv_bfloat16)));
  VE_CUDA(cudaMalloc(&g_f32, (size_t)K * D_ * sizeof(float)));
  VE_CUDA(cudaMalloc(&u_h, (size_t)V * K * sizeof(__half)));
  VE_CUDA(cudaMalloc(&u_q, (size_t)V * K));
  VE_CUDA(cudaMalloc(&u_sc, (size_t)V * (K / 32)));

  std::vector<double> G_host((size_t)K * D_);
  std::vector<__half> v_h_host((size_t)K * D_);
  std::vector<__nv_bfloat16> v_bf_host((size_t)K * D_);

  auto mgs_and_upload = [&](bool save_bf16) {
    // Modified Gram-Schmidt in FP64 -> orthonormal rows V [K, D]
    for (int i = 0; i < K; i++) {
      double* vi = G_host.data() + (size_t)i * D_;
      for (int j = 0; j < i; j++) {
        const double* vj = G_host.data() + (size_t)j * D_;
        double dot = 0.0;
        for (int d = 0; d < D_; d++) dot += vi[d] * vj[d];
        for (int d = 0; d < D_; d++) vi[d] -= dot * vj[d];
      }
      double n2 = 0.0;
      for (int d = 0; d < D_; d++) n2 += vi[d] * vi[d];
      const double inv = (n2 > 1e-24) ? (1.0 / std::sqrt(n2)) : 0.0;
      for (int d = 0; d < D_; d++) {
        vi[d] *= inv;
        const float f = (float)vi[d];
        v_h_host[(size_t)i * D_ + d] = __float2half(f);
        if (save_bf16) v_bf_host[(size_t)i * D_ + d] = __float2bfloat16(f);
      }
    }
    VE_CUDA(cudaMemcpyAsync(v_h, v_h_host.data(), (size_t)K * D_ * sizeof(__half), cudaMemcpyHostToDevice, st_));
    if (save_bf16) {
      VE_CUDA(cudaMemcpyAsync(mtp_head_v_, v_bf_host.data(), (size_t)K * D_ * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st_));
    }
  };

  // Seed deterministic Gaussian probe Omega [K, D]
  {
    std::mt19937 rng(1337u + (unsigned)rank_);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (double& x : G_host) x = nd(rng);
    mgs_and_upload(false);
  }

  // 2 power iterations: Y = W @ V^T -> G = Y^T @ W -> V = orth(G) (singular values decay as sigma^5 -> >99.8% top-1!)
  for (int iter = 0; iter < 2; iter++) {
    for (int r0 = 0; r0 < K; r0 += 64) {
      mm_mx8(head_mx8_, v_h + (size_t)r0 * D_, 64, y_f32 + (size_t)r0 * V);
    }
    nc::cast_f32<<<((size_t)K * V + 255) / 256, 256, 0, st_>>>(y_f32, (size_t)K * V, y_bf, nullptr);
    for (int v0 = 0; v0 < V; v0 += VCHUNK) {
      const int nv = std::min(VCHUNK, V - v0);
      nc::unpack_mx8_rows_bf16<<<dim3(nv / 16, D_ / 32), 32, 0, st_>>>(head_mx8_, v0, w_chunk);
      const float alpha = 1.f, beta = (v0 == 0) ? 0.f : 1.f;
      // Col-major: G[D, K] = W_chunk[D, nv] @ Y_bf[nv, K] (row-major G[K, D]!)
      check_cublas(cublasGemmEx(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, D_, K, nv, &alpha,
                                w_chunk, CUDA_R_16BF, D_, y_bf + v0, CUDA_R_16BF, V, &beta,
                                g_f32, CUDA_R_32F, D_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "mtp_svd_gt");
    }
    std::vector<float> g_f32_h((size_t)K * D_);
    VE_CUDA(cudaMemcpyAsync(g_f32_h.data(), g_f32, g_f32_h.size() * sizeof(float), cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    for (size_t i = 0; i < G_host.size(); i++) G_host[i] = (double)g_f32_h[i];
    mgs_and_upload(iter == 1);
  }

  // Project U = head_mx8_ @ V^T [K, V] -> transpose to [V, K] f16 -> quant_mx8 + pack -> mtp_head_u_
  for (int r0 = 0; r0 < K; r0 += 64) {
    mm_mx8(head_mx8_, v_h + (size_t)r0 * D_, 64, y_f32 + (size_t)r0 * V);
  }
  nc::transpose_f32_to_f16<<<dim3((V + 15) / 16, (K + 15) / 16), dim3(16, 16), 0, st_>>>(y_f32, K, V, u_h);
  const size_t nblk = (size_t)V * (K / 32);
  fp8::quant_mx8<<<(unsigned)((nblk + 255) / 256), 256, 0, st_>>>(u_h, (size_t)V * K, u_q, u_sc);
  const size_t n_pack = (size_t)(V / 16) * (K / 32) * 32;
  fp8::pack<<<(unsigned)((n_pack + 255) / 256), 256, 0, st_>>>(
      u_q, u_sc, V, K, const_cast<uint8_t*>(mtp_head_u_.w), const_cast<uint8_t*>(mtp_head_u_.s));
  VE_CUDA(cudaStreamSynchronize(st_));

  cudaFree(u_sc); cudaFree(u_q); cudaFree(u_h);
  cudaFree(g_f32); cudaFree(y_bf); cudaFree(y_f32); cudaFree(w_chunk); cudaFree(v_h);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (rank_ == 0) {
    std::fprintf(stderr, "[nemochonk] mtp_head_svd rank=%d built in %.0f ms (%.1f MB vs %.1f MB full)\n",
                 K, ms, (double)V * K * 1.03125 / 1e6, (double)V * D_ * 1.03125 / 1e6);
  }
}

void NemoChonk::mtp_head_logits(const __nv_bfloat16* x_bf, const __half* x_h, int B, float* out_logits) {
  if (mtp_svd_on_) {
    mm_bf16(mtp_head_v_, MTP_SVD_K, D_, x_bf, B, mtp_z_f32_);
    nc::cast_f32<<<((size_t)B * MTP_SVD_K + 255) / 256, 256, 0, st_>>>(
        mtp_z_f32_, (size_t)B * MTP_SVD_K, nullptr, mtp_z_h_);
    mm_mx8(mtp_head_u_, mtp_z_h_, B, out_logits);
    nc::mtp_shortlist_1024<<<B, 512, 0, st_>>>(out_logits, vocab_local_, mtp_cand_);
    nc::mtp_rerank_mx8<<<dim3(1024, B), 128, 0, st_>>>(head_mx8_, x_bf, D_, vocab_local_, mtp_cand_, out_logits);
  } else if (head_mxfp8_) {
    mm_mx8(head_mx8_, x_h, B, out_logits);
  } else {
    mm_bf16(head_, vocab_local_, D_, x_bf, B, out_logits);
  }
}

void NemoChonk::allreduce(float* y, size_t n) {
  if (tp_ > 1) comm_->allreduce_bf16(y, n, st_);
}

// ---- GDP Mixer ----
void NemoChonk::run_gdp(const Block& b, int R, int pos0, bool commit,
                        const __nv_bfloat16* x_bf, const __half* x_h, float* y_out, bool out_bf16) {
  static const bool gdp_scalar_pf = [] { const char* g = std::getenv("VE_NC_GDP_SCALAR"); return g && std::atoi(g) != 0; }();
  static const bool gdp_tf32_pf = [] { const char* g = std::getenv("VE_NC_GDP_TF32"); return g && std::atoi(g) != 0; }();
  static const bool gdp_tc_pf = [] { const char* g = std::getenv("VE_NC_GDP_TC"); return g && std::atoi(g) != 0; }();
  SlotState& ss = sh_[slot_];
  const int cur = ss.gdp_buf;
  const int prev = cur ^ 1;
  const int P = (pos0 == 0) ? 0 : ss.gdp_pending;
  const bool fused_pf = commit && (R >= 64);
  const bool bf16_pf = fused_pf && (P == 0) && gdp_mxfp8_ && !gdp_scalar_pf && !gdp_tf32_pf && !gdp_tc_pf &&
                       (!b.gdp_wqkvg.is_nv4 || b.gdp_wqkvg.nv4_nat.w != nullptr);

  // 1. wqkvg -> buf_a_ [R, gdp_wqkvg_n_] (bf16 on fast prefill -> 2x less DRAM!), wdb -> y_extra_ (prefill) or buf_b_
  if (bf16_pf) mm_proj_bf16(b.gdp_wqkvg, x_h, R, reinterpret_cast<__nv_bfloat16*>(buf_a_));
  else if (gdp_mxfp8_) mm_proj(b.gdp_wqkvg, x_h, R, buf_a_);
  else mm_bf16(b.gdp_wqkvg_bf, gdp_wqkvg_n_, D_, x_bf, R, buf_a_);
  mm_bf16(b.gdp_wdb, 4 * H_gdp_loc_, D_, x_bf, R, fused_pf ? y_extra_ : buf_b_);

  // 2. Causal conv1d (k=4) + silu + prep q/k/v/g/beta + recurrence
  float* conv_st = gdp_conv_st_ + (size_t)slot_ * gdp_conv_sl_ + (size_t)b.gi * 3 * gdp_conv_dim_;
  float* conv_raw = commit ? nullptr : (gdp_conv_raw_ + (size_t)slot_ * gdp_raw_sl_ + (size_t)b.gi * MAX_R * gdp_conv_dim_);
  float* S = gdp_S_ + (size_t)slot_ * gdp_S_sl_ + (size_t)b.gi * H_gdp_loc_ * nc::GDP_DK * nc::GDP_DV;

  if (bf16_pf) {
    // Fast BF16-activation prefill path: halves DRAM for wqkvg output (151 vs 302 MB) AND q/k/v (138 vs 277 MB)!
    __nv_bfloat16* wqkvg_bf = reinterpret_cast<__nv_bfloat16*>(buf_a_);
    __nv_bfloat16* q_bf = reinterpret_cast<__nv_bfloat16*>(buf_b_);
    __nv_bfloat16* k_bf = q_bf + (size_t)R * H_gdp_loc_ * nc::GDP_DK;
    __nv_bfloat16* v_bf = k_bf + (size_t)R * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK;
    // Align g_dst/beta_dst to 16 bytes after v_bf inside buf_b_
    const size_t bf_elems = (size_t)R * H_gdp_loc_ * (nc::GDP_DK + nc::GDP_HH * (nc::GDP_DK + nc::GDP_DV));
    float* g_dst = buf_b_ + ((bf_elems * sizeof(__nv_bfloat16) + 15) / 16) * 4;
    float* beta_dst = g_dst + (size_t)R * H_gdp_loc_;

    nc::gdp_conv1d_prep_pf<<<dim3(H_gdp_loc_, R), 32, 0, st_>>>(
        wqkvg_bf, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, H_gdp_loc_, R, pos0, conv_st,
        y_extra_, b.gdp_A_log, b.gdp_dt_bias, decay_lb_, has_decay_lb_,
        q_bf, k_bf, v_bf, g_dst, beta_dst);
    nc::gdp_conv1d_save_tail<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(
        wqkvg_bf, gdp_wqkvg_n_, gdp_conv_dim_, R, conv_st);
    nc::gdp_recurrence_pf4<<<dim3(H_gdp_loc_, 4), 128, 0, st_>>>(
        S, q_bf, k_bf, v_bf, g_dst, beta_dst, R, H_gdp_loc_, buf_c_, pos0 == 0);
    if (b.gdp_wo.is_nv4 && b.gdp_wo.nv4_nat.w) {
      // Fused GDP output norm + gate + direct NVFP4 quant -> eliminates act_h_ DRAM roundtrip & quant_rows!
      const int K_wo = H_gdp_loc_ * nc::GDP_DV;
      nc::gdp_o_norm_gated_nv4<<<R, 256, (size_t)K_wo * sizeof(float), st_>>>(
          buf_c_, wqkvg_bf, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
          xq_, xs_, xs2_, fp4_a4::qs_ld(K_wo));
      fp4_a4::launch_gemm_prequant(st_, b.gdp_wo.nv4_nat, R, xq_, xs_, xs2_,
                                   out_bf16 ? nullptr : y_out,
                                   out_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_out) : nullptr);
      if (!out_bf16) allreduce(y_out, (size_t)R * D_);
      return;
    }
    nc::gdp_o_norm_gated<<<dim3(H_gdp_loc_, R), 64, 0, st_>>>(
        buf_c_, wqkvg_bf, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
        gdp_mxfp8_ ? nullptr : act_bf_, gdp_mxfp8_ ? act_h_ : nullptr);
  } else {
    const size_t lc_base = ((size_t)slot_ * n_gdp_ + b.gi) * 2;
    const nc::GdpToken* pend_tab = gdp_tok_tab_ + (lc_base + prev) * MAX_R;
    float *q_dst, *k_dst, *v_dst, *g_dst, *beta_dst;
    nc::GdpToken* fresh_tab;
    if (!commit && R <= MAX_R) {
      const size_t idx0 = (lc_base + cur) * MAX_R;
      q_dst = gdp_q_buf_ + idx0 * H_gdp_loc_ * nc::GDP_DK;
      k_dst = gdp_k_buf_ + idx0 * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK;
      v_dst = gdp_v_buf_ + idx0 * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DV;
      g_dst = gdp_g_buf_ + idx0 * H_gdp_loc_;
      beta_dst = gdp_b_buf_ + idx0 * H_gdp_loc_ * nc::GDP_HH;
      fresh_tab = gdp_tok_tab_ + idx0;
    } else {
      if (!fused_pf) {
        VE_CUDA(cudaMemcpyAsync(y_extra_, buf_b_, (size_t)R * 4 * H_gdp_loc_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));
      }
      q_dst = buf_b_;
      k_dst = q_dst + (size_t)R * H_gdp_loc_ * nc::GDP_DK;
      v_dst = k_dst + (size_t)R * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK;
      g_dst = v_dst + (size_t)R * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DV;
      beta_dst = g_dst + (size_t)R * H_gdp_loc_;
      fresh_tab = gdp_pf_tab_;
    }
    if (fused_pf) {
      nc::gdp_conv1d_prep_pf<<<dim3(H_gdp_loc_, R), 32, 0, st_>>>(
          buf_a_, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, H_gdp_loc_, R, pos0, conv_st,
          y_extra_, b.gdp_A_log, b.gdp_dt_bias, decay_lb_, has_decay_lb_,
          q_dst, k_dst, v_dst, g_dst, beta_dst);
      nc::gdp_conv1d_save_tail<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(
          buf_a_, gdp_wqkvg_n_, gdp_conv_dim_, R, conv_st);
    } else {
      nc::gdp_conv1d_silu<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(
          buf_a_, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, R, pos0, conv_st, conv_raw, buf_c_, commit);
      const float* wdb_src = (!commit && R <= MAX_R) ? buf_b_ : y_extra_;
      nc::gdp_prep_qk_gb<<<dim3(H_gdp_loc_, R), 32, 0, st_>>>(
          buf_c_, gdp_conv_dim_, H_gdp_loc_, wdb_src, b.gdp_A_log, b.gdp_dt_bias,
          decay_lb_, has_decay_lb_, q_dst, k_dst, v_dst, g_dst, beta_dst);
    }
    nc::gdp_fill_table<<<(R + 63) / 64, 64, 0, st_>>>(fresh_tab, R, H_gdp_loc_, q_dst, k_dst, v_dst, g_dst, beta_dst);

    if (commit && P == 0 && R >= 64 && !gdp_scalar_pf && !gdp_tf32_pf && !gdp_tc_pf) {
      nc::gdp_recurrence_pf8<<<dim3(H_gdp_loc_, 8), 256, 0, st_>>>(
          S, q_dst, k_dst, v_dst, g_dst, beta_dst, R, H_gdp_loc_, buf_c_, pos0 == 0);
    } else if (commit && P == 0 && R >= 64 && gdp_tf32_pf) {
      nc::gdp_recurrence_prefill_tf32<<<dim3(H_gdp_loc_, 2), 256, nc::GDP_TF32_SMEM, st_>>>(
          S, q_dst, k_dst, v_dst, g_dst, beta_dst, R, H_gdp_loc_, buf_c_, pos0 == 0);
    } else if (commit && P == 0 && R >= 64 && gdp_tc_pf) {
      nc::gdp_recurrence_prefill_tc<<<H_gdp_loc_, 256, 0, st_>>>(
          S, q_dst, k_dst, v_dst, g_dst, beta_dst, R, H_gdp_loc_, buf_c_, pos0 == 0);
    } else {
      nc::gdp_recurrence<<<dim3(H_gdp_loc_, nc::GDP_SPLIT), 256, 0, st_>>>(
          S, pend_tab, P, fresh_tab, R, H_gdp_loc_, buf_c_, commit, pos0 == 0);
    }

    nc::gdp_o_norm_gated<<<dim3(H_gdp_loc_, R), 64, 0, st_>>>(
        buf_c_, buf_a_, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
        gdp_mxfp8_ ? nullptr : act_bf_, gdp_mxfp8_ ? act_h_ : nullptr);
  }

  // 5. wo -> y_out [R, D] + allreduce
  if (out_bf16 && gdp_mxfp8_) mm_proj_bf16(b.gdp_wo, act_h_, R, reinterpret_cast<__nv_bfloat16*>(y_out));
  else if (gdp_mxfp8_) mm_proj(b.gdp_wo, act_h_, R, y_out);
  else mm_bf16(b.gdp_wo_bf, D_, H_gdp_loc_ * nc::GDP_DV, act_bf_, R, y_out);
  if (!out_bf16) allreduce(y_out, (size_t)R * D_);
}

// ---- DSA Sparse MQA Mixer ----
void NemoChonk::run_dsa(int di, const Proj& wqkv, const Proj& wo, const Mx8Matrix& idx_wqb,
                        const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
                        const float* idx_qn_w, const float* idx_qn_b, const float* idx_kn_w, const float* idx_kn_b,
                        int idx_heads, bool use_fp8_kv, int R, int pos0,
                        const __nv_bfloat16* x_bf, const __half* x_h, float* y_out, bool out_bf16) {
  const int wqkv_ld = (H_dsa_loc_ + 2) * HD_dsa_;
  // 1. wqkv -> buf_a_ [R, (H_dsa_loc + 2) * 256]
  mm_proj(wqkv, x_h, R, buf_a_);

  // 2. Write K & V into paged cache
  const int* pt = kv_pt_dev_ + (size_t)slot_ * kv_maxpg_;
  uint8_t* kv_fp8 = use_fp8_kv ? (dsa_kv_fp8_ + (size_t)di * kv_dsa_ls_) : nullptr;
  __nv_bfloat16* kv_bf = use_fp8_kv ? nullptr : mtp_kv_bf16_;
  nc::dsa_kv_write<<<R, 256, 0, st_>>>(buf_a_, wqkv_ld, H_dsa_loc_ * HD_dsa_, pos0, pt, kv_fp8, kv_bf, use_fp8_kv);

  // 3. Indexer K write (always update cache so long contexts > 2048 have every key!)
  uint8_t* idx_k = dsa_idx_k_ + (size_t)di * kv_idx_ls_;
  mm_bf16(idx_wk, nc::IDX_HD, D_, x_bf, R, buf_b_);
  nc::dsa_idx_k_write<<<R, 128, 0, st_>>>(buf_b_, idx_kn_w, idx_kn_b, idx_eps_, pos0, pt, idx_k);

  // 4. If context exceeds topk (pos0 + R > idx_topk_), run indexer Q + weights + topk selection (chunked to IDX_CHUNK!)
  const int* topk_ptr = nullptr;
  if (pos0 + R > idx_topk_) {
    nc::layer_norm_rows<<<R, 256, 0, st_>>>(x_bf, idx_qn_w, idx_qn_b, D_, idx_eps_, act_h_, nullptr);
    mm_mx8(idx_wqb, act_h_, R, buf_b_);                     // iq [R, idx_heads * 128]
    mm_bf16(idx_wproj, idx_heads, D_, x_bf, R, buf_c_);     // iw [R, idx_heads]
    for (int ro = 0; ro < R; ro += IDX_CHUNK) {
      const int rc = std::min(IDX_CHUNK, R - ro);
      const int max_t = pos0 + ro + rc;
      if (R > MAX_R) {
        nc::dsa_idx_scores_tc_prefill<<<dim3((max_t + 63) / 64, (rc + 15) / 16), 128, 0, st_>>>(
            buf_b_ + (size_t)ro * idx_heads * nc::IDX_HD, buf_c_ + (size_t)ro * idx_heads,
            idx_k, pt, idx_heads, pos0 + ro, rc, max_t, idx_scores_);
      } else {
        nc::dsa_idx_scores<<<dim3((max_t + 7) / 8, rc), 256, 0, st_>>>(
            buf_b_ + (size_t)ro * idx_heads * nc::IDX_HD, buf_c_ + (size_t)ro * idx_heads,
            idx_k, pt, idx_heads, pos0 + ro, max_t, idx_scores_);
      }
      nc::dsa_topk_select<<<rc, 256, 0, st_>>>(idx_scores_, max_t, pos0 + ro, idx_topk_,
                                               topk_idx_ + (size_t)ro * idx_topk_);
    }
    topk_ptr = topk_idx_;
  }

  // 5. Sparse MQA attention -> act_h_ [R, H_dsa_loc * 256]
  // Prefill (R > MAX_DEC): Blackwell BF16 Tensor-Core MQA kernel (all 16 heads = m16 tile, 124 TFLOPS!).
  // Decode/verify (R <= MAX_DEC): fixed 64-position split-K chunks (100% batch-invariant!).
  if (R > MAX_DEC) {
    const int r_dense = std::max(0, std::min(R, idx_topk_ - pos0));
    if (r_dense >= 4) {
      nc::dsa_mqa_prefill_tc_dense4<<<dim3((H_dsa_loc_ + 15) / 16, (r_dense + 3) / 4), 512, nc::DSA_DENSE4_SMEM, st_>>>(
          buf_a_, wqkv_ld, H_dsa_loc_, pos0, r_dense, pt, kv_fp8, kv_bf, use_fp8_kv, act_h_);
    }
    const int r_rem = R - (r_dense >= 4 ? r_dense : 0);
    const int r_off = (r_dense >= 4) ? r_dense : 0;
    if (r_rem > 0) {
      nc::dsa_mqa_prefill_tc<<<dim3((H_dsa_loc_ + 15) / 16, r_rem), 256, 0, st_>>>(
          buf_a_ + (size_t)r_off * wqkv_ld, wqkv_ld, H_dsa_loc_, pos0 + r_off, idx_topk_,
          topk_ptr ? (topk_ptr + (size_t)r_off * idx_topk_) : nullptr, pt, kv_fp8, kv_bf, use_fp8_kv,
          act_h_ + (size_t)r_off * H_dsa_loc_ * HD_dsa_);
    }
  } else if (R > MAX_R && (H_dsa_loc_ % 8 == 0)) {
    nc::dsa_mqa_prefill<<<dim3(H_dsa_loc_ / 8, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, pos0, idx_topk_, topk_ptr, pt, kv_fp8, kv_bf, use_fp8_kv, act_h_);
  } else {
    const int n_eff = std::min(pos0 + R, idx_topk_);
    const int nsplit = (R > MAX_R || n_eff <= 64) ? 1 : std::min(32, (n_eff + 63) / 64);
    nc::dsa_mqa_part<<<dim3(H_dsa_loc_, nsplit, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, pos0, idx_topk_, topk_ptr, pt, kv_fp8, kv_bf, use_fp8_kv, mqa_part_, mqa_ml_);
    nc::dsa_mqa_combine<<<dim3(H_dsa_loc_, R), 256, 0, st_>>>(mqa_part_, mqa_ml_, H_dsa_loc_, nsplit, act_h_);
  }

  // 6. wo -> y_out [R, D] + allreduce
  if (out_bf16) mm_proj_bf16(wo, act_h_, R, reinterpret_cast<__nv_bfloat16*>(y_out));
  else {
    mm_proj(wo, act_h_, R, y_out);
    allreduce(y_out, (size_t)R * D_);
  }
}

// ---- Shortcut Latent MoE + Shared Expert ----
void NemoChonk::run_moe(const __nv_bfloat16* gate, const float* bias,
                        const __nv_bfloat16* down, const Proj* down_proj,
                        const float* rnorm, const __nv_bfloat16* up, const Proj* up_proj,
                        const Proj& sh_w1, const Proj& sh_w2,
                        const uint8_t* w1_c, const uint8_t* w1_s, const uint8_t* w2_c, const uint8_t* w2_s,
                        bool is_h3, int R, const __nv_bfloat16* ffn_bf, const __half* ffn_h,
                        const __nv_bfloat16* sc_bf, const __half* sc_h,
                        float* routed_out, float* shared_out,
                        const uint8_t* w1_nat, const uint8_t* w2_nat, bool skip_final_add, bool out_bf16,
                        bool ffn_prequant_nv4) {
  (void)ffn_bf;
  // 1. Router logits [R, 512] + sigmoid_bias_topk -> pair_e_, pair_w_
  mm_bf16(gate, NE_, D_, sc_bf, R, moe_logits_);
  nc::nc_route_rows<<<R, 512, 0, st_>>>(moe_logits_, bias, NE_, TOPK_, routed_scale_, bias_on_logits_, pair_e_, pair_w_);
  const int npairs = R * TOPK_;
  static const bool pf_bf16 = [] { const char* e = std::getenv("VE_NC_PF_BF16"); return e && std::atoi(e) != 0; }();
  static const bool pf_mxf4 = [] { const char* e = std::getenv("VE_NC_PF_MXF4"); return e && std::atoi(e) != 0; }();
  static const int env_gmax = [] { const char* e = std::getenv("VE_NC_GRP_MAX"); return e ? std::atoi(e) : 64; }();
  const bool use_pf_tc = (R > MAX_DEC) && !pf_bf16 && (F_moe_loc_ % 128 == 0) && (LAT_ % 128 == 0);
  const bool use_l2_persist = use_pf_tc && !is_h3 && !pf_mxf4;
  const int grp_max = use_l2_persist ? std::max(64, env_gmax) : (use_pf_tc ? 64 : ((R <= MAX_DEC && !is_h3) ? 16 : ((R <= MAX_R) ? 16 : 32)));
  const int max_g = std::min(npairs, NE_ + npairs / grp_max + 1);
  nc::nc_build_groups<<<1, 512, 0, st_>>>(pair_e_, npairs, NE_, grp_max, n_groups_, group_e_, group_off_, group_cnt_, pair_list_);

  // 2. Latent down_proj [R, LAT] (NVFP4/MXFP8 if converted, else BF16)
  if (down_proj) mm_proj(*down_proj, sc_h, R, moe_z_f32_);
  else mm_bf16(down, LAT_, D_, sc_bf, R, moe_z_f32_);
  nc::cast_f32<<<((size_t)R * LAT_ + 255) / 256, 256, 0, st_>>>(moe_z_f32_, (size_t)R * LAT_, moe_z_bf_, nullptr);

  // 3. Routed experts:
  //    Decode (R <= 16):   BM = 64  (4 warps x 1 m16/warp, exact BF16 MMA)
  //    C8 Decode (17..32): BM = 256 (8 warps x 2 m16/warp, exact BF16 MMA)
  //    Prefill (R > 32):   RMAX = 64, BM = 128, 248 TFLOPS FP8-MMA with fused permuted MXFP8 epilogue!
  bool ypair_bf16 = false;
  if (use_pf_tc) {
    if (is_h3) {
      h3::fwht64_quant_perm_mat<<<R, 256, 0, st_>>>(moe_z_bf_, R, LAT_, xq_, xs_);
      h3::grouped_w1_relu2_pf_bf<64><<<dim3(F_moe_loc_ / 128, max_g), 256, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, xq_, xs_, moe_hpair_, clamp_scale_);
      h3::fwht64_quant_perm_mat<<<npairs, 256, 0, st_>>>(moe_hpair_, npairs, F_moe_loc_, moe_hq_, moe_hs_);
      h3::grouped_w2_pf<64><<<dim3(LAT_ / 128, max_g), 256, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hq_, moe_hs_, moe_ypair_);
    } else {
      static const bool pf_mxf4 = [] { const char* e = std::getenv("VE_NC_PF_MXF4"); return e && std::atoi(e) != 0; }();
      if (w1_nat && w2_nat) {
        ypair_bf16 = true;
        mx4::quant_bf16_mxf4_mat<<<R, 256, 0, st_>>>(moe_z_bf_, R, LAT_, xq_, xs_);
        mx4::grouped_w1_relu2_mxf4_fused<64, true><<<dim3(F_moe_loc_ / 128, max_g), 256, 0, st_>>>(
            w1_nat, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, xq_, xs_, moe_hq_, moe_hs_, clamp_scale_);
        mx4::grouped_w2_mxf4_contig<64, true, __nv_bfloat16><<<dim3(LAT_ / 128, max_g), 256, 0, st_>>>(
            w2_nat, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hq_, moe_hs_, reinterpret_cast<__nv_bfloat16*>(moe_ypair_));
      } else if (pf_mxf4) {
        mx4::quant_bf16_mxf4_mat<<<R, 256, 0, st_>>>(moe_z_bf_, R, LAT_, xq_, xs_);
        mx4::grouped_w1_relu2_mxf4<64, false><<<dim3(F_moe_loc_ / 128, max_g), 256, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, xq_, xs_, moe_hpair_, clamp_scale_);
        mx4::quant_bf16_mxf4_mat<<<npairs, 256, 0, st_>>>(moe_hpair_, npairs, F_moe_loc_, moe_hq_, moe_hs_);
        mx4::grouped_w2_mxf4<64, false><<<dim3(LAT_ / 128, max_g), 256, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hq_, moe_hs_, moe_ypair_);
      } else {
        ypair_bf16 = true;
        mx4::quant_bf16_perm_mat<<<R, 256, 0, st_>>>(moe_z_bf_, R, LAT_, xq_, xs_);
        mx4::grouped_w1_relu2_pf<64><<<dim3(F_moe_loc_ / 128, max_g), 256, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, xq_, xs_, moe_hq_, moe_hs_, clamp_scale_);
        mx4::grouped_w2_pf<64, __nv_bfloat16><<<dim3(LAT_ / 128, max_g), 256, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hq_, moe_hs_, reinterpret_cast<__nv_bfloat16*>(moe_ypair_));
      }
    }
  } else if (is_h3) {
    // Fused in-warp FWHT64 inside grouped_w1_relu2 & grouped_w2 -> ZERO separate fwht64_bf16 global-memory roundtrips!
    if (R <= 8) {
      h3::grouped_w1_relu2<8, 1, 4, true><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      h3::grouped_w2<8, 1, 4, true><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    } else if (R <= 16) {
      h3::grouped_w1_relu2<16, 1, 4, true><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      h3::grouped_w2<16, 1, 4, true><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    } else {
      h3::grouped_w1_relu2<32, 2, 8, true><<<dim3(F_moe_loc_ / 256, max_g), 256, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      h3::grouped_w2<32, 2, 8, true><<<dim3(LAT_ / 256, max_g), 256, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    }
  } else {
    const bool nat = (w1_nat == w1_c && w2_nat == w2_c && w1_nat != nullptr);
    if (R <= 8) {
      if (nat) {
        mx4::grouped_w1_relu2<8, 1, 4, true><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
        mx4::grouped_w2<8, 1, 4, true><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hpair_, moe_ypair_);
      } else {
        mx4::grouped_w1_relu2<8, 1, 4, false><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
        mx4::grouped_w2<8, 1, 4, false><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hpair_, moe_ypair_);
      }
    } else {
      // For R = 9..32 with grp_max = 16: 99% of active experts have <= 4 pairs -> 4-warp BM=64 <16,1,4> is 3-4x faster
      // than 8-warp BM=256 <32,2,8> (4x more grid.x parallelism on W2, half the regs, 100% bit-exact across R=1..32!).
      if (nat) {
        mx4::grouped_w1_relu2<16, 1, 4, true><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
        mx4::grouped_w2<16, 1, 4, true><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hpair_, moe_ypair_);
      } else {
        mx4::grouped_w1_relu2<16, 1, 4, false><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
            w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
        mx4::grouped_w2<16, 1, 4, false><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
            w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
            pair_w_, moe_hpair_, moe_ypair_);
      }
    }
  }
  if (ypair_bf16) {
    mx4::reduce_pairs<__nv_bfloat16><<<dim3((LAT_ + 255) / 256, R), 256, 0, st_>>>(
        reinterpret_cast<const __nv_bfloat16*>(moe_ypair_), LAT_, TOPK_, moe_routed_);
  } else {
    mx4::reduce_pairs<<<dim3((LAT_ + 255) / 256, R), 256, 0, st_>>>(moe_ypair_, LAT_, TOPK_, moe_routed_);
  }
  allreduce(moe_routed_, (size_t)R * LAT_);

  // 4. routed_expert_norm -> up_proj + shared expert:
  //    On TP2, shard up_proj along LAT/2 and sum partial routed + partial shared BEFORE ONE SINGLE allreduce!
  nc::rms_norm_rows<<<R, 256, 0, st_>>>(moe_routed_, rnorm, LAT_, norm_eps_,
                                        up_proj ? nullptr : moe_z_bf_, up_proj ? moe_z_h_ : nullptr);
  if (out_bf16 && sh_w1.is_nv4 && sh_w1.nv4_nat.w) {
    if (ffn_prequant_nv4) {
      const uint8_t* pq = reinterpret_cast<const uint8_t*>(ffn_h);
      const size_t q_bytes = ((size_t)R * (D_ >> 1) + 15) & ~15ULL;
      const uint8_t* pqs = pq + q_bytes;
      const size_t qs_bytes = ((size_t)R * fp4_a4::qs_ld(D_) + 15) & ~15ULL;
      const float* ps2 = reinterpret_cast<const float*>(pqs + qs_bytes);
      fp4_a4::launch_gemm_prequant(st_, sh_w1.nv4_nat, R, pq, pqs, ps2, nullptr, nullptr, act_h_, clamp_scale_);
    } else {
      fp4_a4::launch_gemm(st_, sh_w1.nv4_nat, ffn_h, R, xq_, xs_, xs2_, nullptr, nullptr, act_h_, clamp_scale_);
    }
  } else {
    mm_proj(sh_w1, ffn_h, R, buf_a_);
    nc::clamped_relu2_f16<<<((size_t)R * F_moe_loc_ + 255) / 256, 256, 0, st_>>>(
        buf_a_, (size_t)R * F_moe_loc_, clamp_scale_, act_h_, nullptr);
  }
  if (out_bf16) {
    mm_proj_bf16(sh_w2, act_h_, R, reinterpret_cast<__nv_bfloat16*>(shared_out));
    mm_proj_bf16(*up_proj, moe_z_h_, R, reinterpret_cast<__nv_bfloat16*>(routed_out));
  } else {
    mm_proj(sh_w2, act_h_, R, shared_out);
    if (up_proj) {
      if (tp_ > 1 && up_proj->k() == LAT_ / 2) {
        const int k_loc = LAT_ / 2;
        nc::slice_rows_f16<<<((size_t)R * k_loc + 255) / 256, 256, 0, st_>>>(
            moe_z_h_, LAT_, rank_ * k_loc, k_loc, R, act_h_);
        mm_proj(*up_proj, act_h_, R, routed_out);
        nc::add_f32<<<((size_t)R * D_ + 255) / 256, 256, 0, st_>>>(routed_out, shared_out, (size_t)R * D_);
        allreduce(routed_out, (size_t)R * D_);
      } else {
        mm_proj(*up_proj, moe_z_h_, R, routed_out);
        allreduce(shared_out, (size_t)R * D_);
        if (!skip_final_add) nc::add_f32<<<((size_t)R * D_ + 255) / 256, 256, 0, st_>>>(routed_out, shared_out, (size_t)R * D_);
      }
    } else if (tp_ > 1 && (LAT_ % (2 * 8) == 0)) {
      const int k_loc = LAT_ / 2;
      mm_bf16_shard(up, D_, LAT_, rank_ * k_loc, k_loc, moe_z_bf_, R, routed_out);
      nc::add_f32<<<((size_t)R * D_ + 255) / 256, 256, 0, st_>>>(routed_out, shared_out, (size_t)R * D_);
      allreduce(routed_out, (size_t)R * D_);
    } else {
      mm_bf16(up, D_, LAT_, moe_z_bf_, R, routed_out);
      allreduce(shared_out, (size_t)R * D_);
      if (!skip_final_add) nc::add_f32<<<((size_t)R * D_ + 255) / 256, 256, 0, st_>>>(routed_out, shared_out, (size_t)R * D_);
    }
  }
}

// ---- CUDA-Graph-Capturable Decode Step (R <= GRAPH_MAX_R, pos0 > 0, pos0 + R <= idx_topk_) ----
void NemoChonk::run_gdp_graph(const Block& b, int R, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  if (gdp_mxfp8_) mm_proj(b.gdp_wqkvg, x_h, R, buf_a_);
  else mm_bf16(b.gdp_wqkvg_bf, gdp_wqkvg_n_, D_, x_bf, R, buf_a_);
  mm_bf16(b.gdp_wdb, 4 * H_gdp_loc_, D_, x_bf, R, buf_b_);

  nc::gdp_conv1d_silu_ctl<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(
      buf_a_, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, R, ctl_dev_,
      gdp_conv_st_, gdp_conv_sl_, b.gi, gdp_conv_raw_, gdp_raw_sl_, MAX_R, buf_c_);

  nc::gdp_prep_qk_gb_ctl<<<dim3(H_gdp_loc_, R), 128, 0, st_>>>(
      buf_c_, gdp_conv_dim_, H_gdp_loc_, buf_b_, b.gdp_A_log, b.gdp_dt_bias,
      decay_lb_, has_decay_lb_, ctl_dev_, n_gdp_, b.gi, MAX_R,
      gdp_q_buf_, gdp_k_buf_, gdp_v_buf_, gdp_g_buf_, gdp_b_buf_, gdp_tok_tab_);

  nc::gdp_recurrence_ctl<<<dim3(H_gdp_loc_, nc::GDP_SPLIT), 256, 0, st_>>>(
      gdp_S_, gdp_S_sl_, gdp_tok_tab_, n_gdp_, b.gi, MAX_R, ctl_dev_, R, H_gdp_loc_, buf_c_);

  nc::gdp_o_norm_gated<<<dim3(H_gdp_loc_, R), 64, 0, st_>>>(
      buf_c_, buf_a_, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
      gdp_mxfp8_ ? nullptr : act_bf_, gdp_mxfp8_ ? act_h_ : nullptr);

  if (gdp_mxfp8_) mm_proj(b.gdp_wo, act_h_, R, y_out);
  else mm_bf16(b.gdp_wo_bf, D_, H_gdp_loc_ * nc::GDP_DV, act_bf_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

void NemoChonk::run_topk_fast(int R, const int* ctl, const nc::MultiMeta* meta) {
  VE_CHECK(idx_topk_ == 2048, "fast 12-bit top-K requires idx_topk==2048 (got %d)", idx_topk_);
  nc::dsa_topk_prep<<<R, 256, 0, st_>>>(R, ctl, meta, tp_, rank_, idx_topk_, idx_hist12_, idx_tk_state_);
  nc::dsa_topk_hist12<<<dim3(nc::TOPK_SBLK, R), 256, 0, st_>>>(
      idx_scores_, idx_scores_stride_, idx_tk_state_, idx_hist12_);
  nc::dsa_topk_thresh12<<<R, 256, 0, st_>>>(
      idx_scores_, idx_scores_stride_, idx_topk_, idx_hist12_, idx_tk_state_);
  nc::dsa_topk_gather12<<<dim3(nc::TOPK_SBLK, R), 256, 0, st_>>>(
      idx_scores_, idx_scores_stride_, idx_topk_, idx_tk_state_, idx_loc_keys_, idx_tie_keys_);
  nc::dsa_topk_finish<<<R, 256, 0, st_>>>(
      idx_topk_, tp_, idx_tk_state_, idx_loc_keys_, idx_tie_keys_, topk_idx_);
  if (tp_ > 1) {
    comm_->exchange(reinterpret_cast<const float*>(idx_loc_keys_), reinterpret_cast<float*>(idx_rem_keys_),
                    (size_t)R * idx_topk_ * 2, st_);
    nc::dsa_topk_merge_tp2<<<R, 256, 0, st_>>>(
        idx_topk_, idx_tk_state_, idx_loc_keys_, idx_rem_keys_, topk_idx_);
  }
}

void NemoChonk::run_dsa_graph(int di, const Proj& wqkv, const Proj& wo, const Mx8Matrix& idx_wqb,
                              const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
                              const float* idx_qn_w, const float* idx_qn_b, const float* idx_kn_w, const float* idx_kn_b,
                              int idx_heads, bool use_fp8_kv, int R, bool sparse,
                              const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  const int wqkv_ld = (H_dsa_loc_ + 2) * HD_dsa_;
  uint8_t* kv_fp8_layer = use_fp8_kv ? (dsa_kv_fp8_ + (size_t)di * kv_dsa_ls_) : nullptr;
  __nv_bfloat16* kv_bf = use_fp8_kv ? nullptr : mtp_kv_bf16_;
  uint8_t* idx_k_layer = dsa_idx_k_ + (size_t)di * kv_idx_ls_;
  mm_proj(wqkv, x_h, R, buf_a_);
  nc::dsa_kv_write_ctl<<<R, 256, 0, st_>>>(buf_a_, wqkv_ld, H_dsa_loc_ * HD_dsa_, ctl_dev_,
                                           kv_pt_dev_, kv_maxpg_, kv_fp8_layer, kv_bf, use_fp8_kv);
  mm_bf16(idx_wk, nc::IDX_HD, D_, x_bf, R, buf_b_);
  nc::dsa_idx_k_write_ctl<<<R, 128, 0, st_>>>(buf_b_, idx_kn_w, idx_kn_b, idx_eps_, ctl_dev_,
                                              kv_pt_dev_, kv_maxpg_, idx_k_layer);
  constexpr int NS = 32;
  if (sparse) {
    nc::layer_norm_rows<<<R, 256, 0, st_>>>(x_bf, idx_qn_w, idx_qn_b, D_, idx_eps_, act_h_, nullptr);
    mm_mx8(idx_wqb, act_h_, R, buf_b_);
    mm_bf16(idx_wproj, idx_heads, D_, x_bf, R, buf_c_);
    auto launch_idx = [&](auto tag) {
      constexpr int RR = decltype(tag)::value;
      nc::dsa_idx_scores_ctl_multi<RR><<<128, 256, 0, st_>>>(
          buf_b_, buf_c_, idx_k_layer, kv_pt_dev_, kv_maxpg_, idx_heads, ctl_dev_, tp_, rank_,
          idx_scores_stride_, idx_scores_);
    };
    switch (R) {
      case 1: launch_idx(std::integral_constant<int, 1>{}); break;
      case 2: launch_idx(std::integral_constant<int, 2>{}); break;
      case 3: launch_idx(std::integral_constant<int, 3>{}); break;
      case 4: launch_idx(std::integral_constant<int, 4>{}); break;
      case 5: launch_idx(std::integral_constant<int, 5>{}); break;
      case 6: launch_idx(std::integral_constant<int, 6>{}); break;
      case 7: launch_idx(std::integral_constant<int, 7>{}); break;
      case 8: launch_idx(std::integral_constant<int, 8>{}); break;
    }
    run_topk_fast(R, ctl_dev_, nullptr);
    nc::dsa_mqa_part_sparse_ctl<<<dim3(H_dsa_loc_, NS, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, ctl_dev_, kv_pt_dev_, kv_maxpg_, idx_topk_, topk_idx_,
        kv_fp8_layer, kv_bf, use_fp8_kv, mqa_part_, mqa_ml_);
  } else {
    nc::dsa_mqa_part_ctl<<<dim3(H_dsa_loc_, NS, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, ctl_dev_, kv_pt_dev_, kv_maxpg_, kv_fp8_layer, kv_bf, use_fp8_kv,
        mqa_part_, mqa_ml_);
  }
  nc::dsa_mqa_combine<<<dim3(H_dsa_loc_, R), 256, 0, st_>>>(mqa_part_, mqa_ml_, H_dsa_loc_, NS, act_h_);
  mm_proj(wo, act_h_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

// ---- Multi-slot Batched GDP & DSA Mixers (100% CUDA-Graph-capturable; share ALL weight reads across slots!) ----
void NemoChonk::run_gdp_multi(const Block& b, int R,
                              const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  if (gdp_mxfp8_) mm_proj(b.gdp_wqkvg, x_h, R, buf_a_);
  else mm_bf16(b.gdp_wqkvg_bf, gdp_wqkvg_n_, D_, x_bf, R, buf_a_);
  mm_bf16(b.gdp_wdb, 4 * H_gdp_loc_, D_, x_bf, R, buf_b_);

  nc::gdp_conv1d_silu_multi<<<dim3((gdp_conv_dim_ + 255) / 256, nslots_), 256, 0, st_>>>(
      buf_a_, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, multi_meta_dev_,
      gdp_conv_st_, gdp_conv_sl_, b.gi, gdp_conv_raw_, gdp_raw_sl_, MAX_R, buf_c_);

  nc::gdp_prep_qk_gb_multi<<<dim3(H_gdp_loc_, R), 128, 0, st_>>>(
      buf_c_, gdp_conv_dim_, H_gdp_loc_, buf_b_, b.gdp_A_log, b.gdp_dt_bias,
      decay_lb_, has_decay_lb_, multi_meta_dev_, n_gdp_, b.gi, MAX_R,
      gdp_q_buf_, gdp_k_buf_, gdp_v_buf_, gdp_g_buf_, gdp_b_buf_, gdp_tok_tab_);

  nc::gdp_recurrence_multi<<<dim3(H_gdp_loc_, nc::GDP_SPLIT, nslots_), 256, 0, st_>>>(
      gdp_S_, gdp_S_sl_, gdp_tok_tab_, n_gdp_, b.gi, MAX_R, multi_meta_dev_, H_gdp_loc_, buf_c_);

  nc::gdp_o_norm_gated<<<dim3(H_gdp_loc_, R), 64, 0, st_>>>(
      buf_c_, buf_a_, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
      gdp_mxfp8_ ? nullptr : act_bf_, gdp_mxfp8_ ? act_h_ : nullptr);

  if (gdp_mxfp8_) mm_proj(b.gdp_wo, act_h_, R, y_out);
  else mm_bf16(b.gdp_wo_bf, D_, H_gdp_loc_ * nc::GDP_DV, act_bf_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

void NemoChonk::run_dsa_multi(int di, const Proj& wqkv, const Proj& wo, const Mx8Matrix& idx_wqb,
                              const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
                              const float* idx_qn_w, const float* idx_qn_b, const float* idx_kn_w, const float* idx_kn_b,
                              int idx_heads, bool use_fp8_kv, int R, bool any_sparse,
                              const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  const int wqkv_ld = (H_dsa_loc_ + 2) * HD_dsa_;
  uint8_t* kv_fp8_layer = use_fp8_kv ? (dsa_kv_fp8_ + (size_t)di * kv_dsa_ls_) : nullptr;
  __nv_bfloat16* kv_bf = use_fp8_kv ? nullptr : mtp_kv_bf16_;
  uint8_t* idx_k_layer = dsa_idx_k_ + (size_t)di * kv_idx_ls_;

  // 1. Batched wqkv GEMM across all R rows
  mm_proj(wqkv, x_h, R, buf_a_);

  // 2. Write K & V into each row's slot's paged KV cache
  nc::dsa_kv_write_paged_multi<<<R, 256, 0, st_>>>(
      buf_a_, wqkv_ld, H_dsa_loc_ * HD_dsa_, multi_meta_dev_, kv_pt_dev_, kv_maxpg_,
      kv_fp8_layer, kv_bf, use_fp8_kv);

  // 3. Batched idx_wk GEMM + write into each row's slot's paged indexer K cache
  mm_bf16(idx_wk, nc::IDX_HD, D_, x_bf, R, buf_b_);
  nc::dsa_idx_k_write_paged_multi<<<R, 128, 0, st_>>>(
      buf_b_, idx_kn_w, idx_kn_b, idx_eps_, multi_meta_dev_, kv_pt_dev_, kv_maxpg_, idx_k_layer);

  // 4. Parallel GPU-side TP2-sharded indexer scoring + multi-block 12-bit top-K across ALL sparse segments!
  if (any_sparse) {
    nc::layer_norm_rows<<<R, 256, 0, st_>>>(x_bf, idx_qn_w, idx_qn_b, D_, idx_eps_, act_h_, nullptr);
    mm_mx8(idx_wqb, act_h_, R, buf_b_);
    mm_bf16(idx_wproj, idx_heads, D_, x_bf, R, buf_c_);
    nc::dsa_idx_scores_multi_ctl<<<dim3(128, nslots_), 256, 0, st_>>>(
        buf_b_, buf_c_, idx_k_layer, kv_pt_dev_, kv_maxpg_, idx_heads, idx_topk_,
        multi_meta_dev_, tp_, rank_, idx_scores_stride_, idx_scores_);
    run_topk_fast(R, nullptr, multi_meta_dev_);
  }

  // 5. Batched MQA attention across all R rows (handles mixed dense & sparse segments!)
  constexpr int NS = 32;
  nc::dsa_mqa_part_paged_multi<<<dim3(H_dsa_loc_, NS, R), 256, 0, st_>>>(
      buf_a_, wqkv_ld, H_dsa_loc_, multi_meta_dev_, kv_pt_dev_, kv_maxpg_, idx_topk_, topk_idx_,
      kv_fp8_layer, kv_bf, use_fp8_kv, mqa_part_, mqa_ml_);
  nc::dsa_mqa_combine<<<dim3(H_dsa_loc_, R), 256, 0, st_>>>(mqa_part_, mqa_ml_, H_dsa_loc_, NS, act_h_);

  // 6. Batched wo GEMM + allreduce
  mm_proj(wo, act_h_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

void NemoChonk::device_step_multi_graph(int R, bool sparse) {
  auto run_multi_body = [&](auto* st_ptr) {
    nc::embed_wide<<<R, 256, 0, st_>>>(embed_, tok_dev_, D_, st_ptr);
    if (staged_img_n_ > 0) {
      nc::patch_wide_streams<<<staged_img_n_, 256, 0, st_>>>(img_rows_dev_, img_emb_dev_, staged_img_n_, D_, st_ptr);
      staged_img_n_ = 0;
    }
    const bool round_bf = !residual_fp32_;
    const int ww_blocks = ((D_ >> 2) + 255) / 256;
    {
      const Block& b0 = blocks_[0];
      if (b0.ffn_kind == 2) {
        nc::wide_read_norm_dual<<<R, 256, 0, st_>>>(st_ptr, b0.sc_r, b0.sc_norm, b0.attn_r, b0.attn_norm,
                                                    D_, norm_eps_, round_bf, sc_bf_, b0.moe_down_proj_on ? sc_h_ : nullptr,
                                                    x_bf_, x_h_);
      } else {
        nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, b0.attn_r, b0.attn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
      }
    }
    for (int i = 0; i < n_blocks_; i++) {
      const Block& b = blocks_[i];
      const Block* bn = (i + 1 < n_blocks_) ? &blocks_[i + 1] : nullptr;
      auto finish_w = [&](const float* upd, const float* ext, const float* w_l, const float* ret_l) {
        if (bn) {
          nc::wide_write_read_norm_dual<<<R, 256, 0, st_>>>(
              st_ptr, upd, ext, w_l, ret_l, max_forget_,
              bn->ffn_kind == 2 ? bn->sc_r : nullptr, bn->ffn_kind == 2 ? bn->sc_norm : nullptr,
              bn->attn_r, bn->attn_norm, D_, norm_eps_, round_bf,
              bn->ffn_kind == 2 ? sc_bf_ : nullptr, (bn->ffn_kind == 2 && bn->moe_down_proj_on) ? sc_h_ : nullptr,
              x_bf_, x_h_);
        } else {
          nc::wide_write<<<dim3(ww_blocks, R), 256, 0, st_>>>(st_ptr, upd, ext, w_l, ret_l, max_forget_, D_, round_bf);
        }
      };
      if (b.is_gdp) {
        run_gdp_multi(b, R, x_bf_, x_h_, y_attn_);
      } else {
        run_dsa_multi(b.di, b.dsa_wqkv, b.dsa_wo, b.dsa_idx_wqb, b.dsa_idx_wk, b.dsa_idx_wproj,
                      b.dsa_idx_qn_w, b.dsa_idx_qn_b, b.dsa_idx_kn_w, b.dsa_idx_kn_b,
                      idx_heads_, dsa_fp8_kv_, R, sparse, x_bf_, x_h_, y_attn_);
      }
      if (b.ffn_kind == 0) {
        finish_w(y_attn_, nullptr, b.attn_w, b.attn_ret);
      } else if (b.ffn_kind == 1) {
        nc::wide_write_read_norm<<<R, 256, 0, st_>>>(st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_,
                                                     b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
        mm_proj(b.dense_w1, x_h_, R, buf_a_);
        nc::clamped_relu2_f16<<<((size_t)R * F_dense_loc_ + 255) / 256, 256, 0, st_>>>(
            buf_a_, (size_t)R * F_dense_loc_, clamp_scale_, act_h_, nullptr);
        mm_proj(b.dense_w2, act_h_, R, y_ffn_);
        allreduce(y_ffn_, (size_t)R * D_);
        finish_w(y_ffn_, nullptr, b.ffn_w, b.ffn_ret);
      } else if (b.ffn_kind == 2) {
        nc::wide_write_read_norm<<<R, 256, 0, st_>>>(st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_,
                                                     b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
        const bool defer_add = (tp_ == 1);
        run_moe(b.moe_gate, b.moe_bias, b.moe_down, b.moe_down_proj_on ? &b.moe_down_proj : nullptr,
                b.moe_rnorm, b.moe_up, b.moe_up_proj_on ? &b.moe_up_proj : nullptr, b.moe_sh_w1, b.moe_sh_w2,
                b.moe_w1_c, b.moe_w1_s, b.moe_w2_c, b.moe_w2_s, b.moe_h3, R, nullptr, x_h_, sc_bf_, sc_h_, y_ffn_, y_extra_,
                b.moe_w1_nat, b.moe_w2_nat, defer_add);
        finish_w(y_ffn_, defer_add ? y_extra_ : nullptr, b.ffn_w, b.ffn_ret);
      }
    }
    nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, readout_, final_norm_, D_, norm_eps_, round_bf,
                                           head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, h_main_last_);
  };
  if (residual_fp32_) run_multi_body(streams_);
  else run_multi_body(reinterpret_cast<__nv_bfloat16*>(streams_));
  if (head_mxfp8_) mm_mx8(head_mx8_, x_h_, R, logits_);
  else mm_bf16(head_, vocab_local_, D_, x_bf_, R, logits_);
}

void NemoChonk::device_mtp_multi_graph(int R, bool sparse) {
  nc::mtp_gather_h_multi<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
      h_main_last_, mtp_chain_, multi_meta_dev_, D_, buf_c_);
  nc::mtp_input_prep<<<R, 256, 0, st_>>>(embed_, tok_dev_, buf_c_, mtp_.norm_e, mtp_.norm_h, D_, norm_eps_, tp_, rank_, x_h_);
  mm_mx8(mtp_.linear, x_h_, R, h_mtp_last_);
  allreduce(h_mtp_last_, (size_t)R * D_);

  if (mtp_shortcut_) {
    nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.sc_norm, D_, norm_eps_, sc_bf_,
                                          mtp_.moe_down_proj_on ? sc_h_ : nullptr);
  }
  nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.attn_norm, D_, norm_eps_, x_bf_, x_h_);
  run_dsa_multi(n_dsa_, mtp_.dsa_wqkv, mtp_.dsa_wo, mtp_.dsa_idx_wqb, mtp_.dsa_idx_wk, mtp_.dsa_idx_wproj,
                mtp_.dsa_idx_qn_w, mtp_.dsa_idx_qn_b, mtp_.dsa_idx_kn_w, mtp_.dsa_idx_kn_b,
                mtp_idx_heads_, false /* BF16 KV on MTP */, R, sparse, x_bf_, x_h_, y_attn_);

  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_attn_, mtp_.ffn_norm, D_, norm_eps_, x_bf_, x_h_);
  const __nv_bfloat16* moe_in_bf = mtp_shortcut_ ? sc_bf_ : x_bf_;
  const __half* moe_in_h = mtp_shortcut_ ? sc_h_ : x_h_;
  run_moe(mtp_.moe_gate, mtp_.moe_bias, mtp_.moe_down, mtp_.moe_down_proj_on ? &mtp_.moe_down_proj : nullptr,
          mtp_.moe_rnorm, mtp_.moe_up, mtp_.moe_up_proj_on ? &mtp_.moe_up_proj : nullptr, mtp_.moe_sh_w1, mtp_.moe_sh_w2,
          mtp_.moe_w1_c, mtp_.moe_w1_s, mtp_.moe_w2_c, mtp_.moe_w2_s, mtp_.moe_h3, R, x_bf_, x_h_, moe_in_bf, moe_in_h, y_ffn_, y_extra_);

  const bool need_bf = !head_mxfp8_ || mtp_svd_on_;
  const bool need_h = head_mxfp8_ && !mtp_svd_on_;
  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_ffn_, mtp_.norm, D_, norm_eps_,
                                         need_bf ? x_bf_ : nullptr, need_h ? x_h_ : nullptr, buf_a_);

  nc::mtp_gather_last_multi<<<dim3((D_ + 255) / 256, nslots_), 256, 0, st_>>>(
      buf_a_, need_bf ? x_bf_ : nullptr, need_h ? x_h_ : nullptr,
      multi_meta_dev_, D_, mtp_chain_, need_bf ? act_bf_ : nullptr, need_h ? act_h_ : nullptr);

  mtp_head_logits(act_bf_, act_h_, nslots_, mtp_logits_);
}

void NemoChonk::device_step_graph(int R, bool sparse) {
  auto run_graph_body = [&](auto* st_ptr) {
    nc::embed_wide<<<R, 256, 0, st_>>>(embed_, tok_dev_, D_, st_ptr);
    if (staged_img_n_ > 0) {
      nc::patch_wide_streams<<<staged_img_n_, 256, 0, st_>>>(img_rows_dev_, img_emb_dev_, staged_img_n_, D_, st_ptr);
      staged_img_n_ = 0;
    }
    const bool round_bf = !residual_fp32_;
    const int ww_blocks = ((D_ >> 2) + 255) / 256;
    {
      const Block& b0 = blocks_[0];
      if (b0.ffn_kind == 2) {
        nc::wide_read_norm_dual<<<R, 256, 0, st_>>>(st_ptr, b0.sc_r, b0.sc_norm, b0.attn_r, b0.attn_norm,
                                                    D_, norm_eps_, round_bf, sc_bf_, b0.moe_down_proj_on ? sc_h_ : nullptr,
                                                    x_bf_, x_h_);
      } else {
        nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, b0.attn_r, b0.attn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
      }
    }
    for (int i = 0; i < n_blocks_; i++) {
      const Block& b = blocks_[i];
      const Block* bn = (i + 1 < n_blocks_) ? &blocks_[i + 1] : nullptr;
      auto finish_w = [&](const float* upd, const float* ext, const float* w_l, const float* ret_l) {
        if (bn) {
          nc::wide_write_read_norm_dual<<<R, 256, 0, st_>>>(
              st_ptr, upd, ext, w_l, ret_l, max_forget_,
              bn->ffn_kind == 2 ? bn->sc_r : nullptr, bn->ffn_kind == 2 ? bn->sc_norm : nullptr,
              bn->attn_r, bn->attn_norm, D_, norm_eps_, round_bf,
              bn->ffn_kind == 2 ? sc_bf_ : nullptr, (bn->ffn_kind == 2 && bn->moe_down_proj_on) ? sc_h_ : nullptr,
              x_bf_, x_h_);
        } else {
          nc::wide_write<<<dim3(ww_blocks, R), 256, 0, st_>>>(st_ptr, upd, ext, w_l, ret_l, max_forget_, D_, round_bf);
        }
      };
      if (b.is_gdp) run_gdp_graph(b, R, x_bf_, x_h_, y_attn_);
      else run_dsa_graph(b.di, b.dsa_wqkv, b.dsa_wo, b.dsa_idx_wqb, b.dsa_idx_wk, b.dsa_idx_wproj,
                         b.dsa_idx_qn_w, b.dsa_idx_qn_b, b.dsa_idx_kn_w, b.dsa_idx_kn_b,
                         idx_heads_, dsa_fp8_kv_, R, sparse, x_bf_, x_h_, y_attn_);
      if (b.ffn_kind == 0) {
        finish_w(y_attn_, nullptr, b.attn_w, b.attn_ret);
      } else if (b.ffn_kind == 1) {
        nc::wide_write_read_norm<<<R, 256, 0, st_>>>(st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_,
                                                     b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
        mm_proj(b.dense_w1, x_h_, R, buf_a_);
        nc::clamped_relu2_f16<<<((size_t)R * F_dense_loc_ + 255) / 256, 256, 0, st_>>>(
            buf_a_, (size_t)R * F_dense_loc_, clamp_scale_, act_h_, nullptr);
        mm_proj(b.dense_w2, act_h_, R, y_ffn_);
        allreduce(y_ffn_, (size_t)R * D_);
        finish_w(y_ffn_, nullptr, b.ffn_w, b.ffn_ret);
      } else if (b.ffn_kind == 2) {
        nc::wide_write_read_norm<<<R, 256, 0, st_>>>(st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_,
                                                     b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
        const bool defer_add = (tp_ == 1);
        run_moe(b.moe_gate, b.moe_bias, b.moe_down, b.moe_down_proj_on ? &b.moe_down_proj : nullptr,
                b.moe_rnorm, b.moe_up, b.moe_up_proj_on ? &b.moe_up_proj : nullptr, b.moe_sh_w1, b.moe_sh_w2,
                b.moe_w1_c, b.moe_w1_s, b.moe_w2_c, b.moe_w2_s, b.moe_h3, R, nullptr, x_h_, sc_bf_, sc_h_, y_ffn_, y_extra_,
                b.moe_w1_nat, b.moe_w2_nat, defer_add);
        finish_w(y_ffn_, defer_add ? y_extra_ : nullptr, b.ffn_w, b.ffn_ret);
      }
    }
    nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, readout_, final_norm_, D_, norm_eps_, round_bf,
                                           head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, h_main_last_);
  };
  if (residual_fp32_) run_graph_body(streams_);
  else run_graph_body(reinterpret_cast<__nv_bfloat16*>(streams_));
  if (head_mxfp8_) mm_mx8(head_mx8_, x_h_, R, logits_);
  else mm_bf16(head_, vocab_local_, D_, x_bf_, R, logits_);
}

void NemoChonk::device_mtp_graph(int R, bool sparse) {
  nc::mtp_input_prep_ctl<<<R, 256, 0, st_>>>(
      embed_, tok_dev_, h_main_last_, mtp_chain_, ctl_dev_, mtp_.norm_e, mtp_.norm_h, D_, norm_eps_, tp_, rank_, x_h_);
  mm_mx8(mtp_.linear, x_h_, R, h_mtp_last_);
  allreduce(h_mtp_last_, (size_t)R * D_);

  if (mtp_shortcut_) {
    nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.sc_norm, D_, norm_eps_, sc_bf_,
                                          mtp_.moe_down_proj_on ? sc_h_ : nullptr);
  }
  nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.attn_norm, D_, norm_eps_, x_bf_, x_h_);
  run_dsa_graph(n_dsa_, mtp_.dsa_wqkv, mtp_.dsa_wo, mtp_.dsa_idx_wqb, mtp_.dsa_idx_wk, mtp_.dsa_idx_wproj,
                mtp_.dsa_idx_qn_w, mtp_.dsa_idx_qn_b, mtp_.dsa_idx_kn_w, mtp_.dsa_idx_kn_b,
                mtp_idx_heads_, false /* fp8_kv_cache=false on MTP */, R, sparse, x_bf_, x_h_, y_attn_);

  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_attn_, mtp_.ffn_norm, D_, norm_eps_, x_bf_, x_h_);
  const __nv_bfloat16* moe_in_bf = mtp_shortcut_ ? sc_bf_ : x_bf_;
  const __half* moe_in_h = mtp_shortcut_ ? sc_h_ : x_h_;
  run_moe(mtp_.moe_gate, mtp_.moe_bias, mtp_.moe_down, mtp_.moe_down_proj_on ? &mtp_.moe_down_proj : nullptr,
          mtp_.moe_rnorm, mtp_.moe_up, mtp_.moe_up_proj_on ? &mtp_.moe_up_proj : nullptr, mtp_.moe_sh_w1, mtp_.moe_sh_w2,
          mtp_.moe_w1_c, mtp_.moe_w1_s, mtp_.moe_w2_c, mtp_.moe_w2_s, mtp_.moe_h3, R, x_bf_, x_h_, moe_in_bf, moe_in_h, y_ffn_, y_extra_);

  const bool need_bf = !head_mxfp8_ || mtp_svd_on_;
  const bool need_h = head_mxfp8_ && !mtp_svd_on_;
  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_ffn_, mtp_.norm, D_, norm_eps_,
                                         need_bf ? x_bf_ : nullptr, need_h ? x_h_ : nullptr, buf_a_);
  nc::mtp_save_chain_ctl<<<(D_ + 255) / 256, 256, 0, st_>>>(buf_a_ + (size_t)(R - 1) * D_, ctl_dev_, D_, mtp_chain_);

  mtp_head_logits(x_bf_ + (size_t)(R - 1) * D_, x_h_ + (size_t)(R - 1) * D_, 1, mtp_logits_);

  float* stats_loc = pick_val_;
  float* stats_rem = pick_val_ + 4;
  ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_local_, stats_loc);
  if (tp_ > 1) comm_->exchange(stats_loc, stats_rem, 2, st_);
}

// ---- Forward Step ----
const float* NemoChonk::step_local(const std::vector<int>& tokens, int pos0) {
  const int R = (int)tokens.size();
  VE_CHECK(R >= 1 && R <= mr_, "NemoChonk::step R=%d out of range [1..%d]", R, mr_);
  VE_CHECK(pos0 + R <= max_pos_, "NemoChonk::step pos0+R=%d > max_pos=%d", pos0 + R, max_pos_);

  SlotState& ss = sh_[slot_];
  const bool commit = (R > MAX_R);   // Prefill chunks commit directly; decode/verify uses lazy-commit!
  if (pos0 == 0) {
    ss.gdp_buf = 0;
    ss.gdp_pending = 0;
    ss.needs_accept = false;
  } else if (ss.needs_accept) {
    // Previous step used lazy-commit (e.g. short prompt or final prefill chunk <= MAX_R) without explicit accept():
    // implicitly accept all rows of that previous step before advancing!
    accept_slot_local(slot_, ss.cur_R);
  }

  kv_reserve({{slot_, pos0, pos0 + R}});
  VE_CUDA(cudaMemcpyAsync(tok_dev_, tokens.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));

  static const bool nc_prof = [] { const char* e = std::getenv("VE_NC_PROF"); return e && std::atoi(e) != 0; }();
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  double t_gdp = 0, t_dsa = 0, t_dense = 0, t_moe = 0, t_misc = 0;
  auto mark0 = [&]() { if (nc_prof) cudaEventRecord(ev0, st_); };
  auto mark1 = [&](double& acc) {
    if (!nc_prof) return;
    cudaEventRecord(ev1, st_);
    cudaEventSynchronize(ev1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    acc += ms;
  };
  if (nc_prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

  // CUDA Graph fast path for decode / verify across ALL context lengths (1 .. max_pos_, both dense <=2K & sparse >2K!)
  if (use_graphs_ && !trace_ && !nc_prof && dsa_fp8_kv_ && R <= GRAPH_MAX_R && staged_img_n_ == 0) {
    const bool sparse = (pos0 + R > idx_topk_);
    cudaGraphExec_t& gr_exec = sparse ? dec_graph_sparse_[R] : dec_graph_[R];
    const int ctl_h[4] = {pos0, (pos0 == 0) ? 0 : ss.gdp_pending, ss.gdp_buf, slot_};
    VE_CUDA(cudaMemcpyAsync(ctl_dev_, ctl_h, sizeof(ctl_h), cudaMemcpyHostToDevice, st_));
    if (!gr_exec) {
      cudaGraph_t gr = nullptr;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_step_graph(R, sparse);
      VE_CUDA(cudaStreamEndCapture(st_, &gr));
      VE_CUDA(cudaGraphInstantiate(&gr_exec, gr, nullptr, nullptr, 0));
      VE_CUDA(cudaGraphDestroy(gr));
    }
    VE_CUDA(cudaGraphLaunch(gr_exec, st_));
    ss.cur_R = R;
    ss.pos0 = pos0;
    ss.end = pos0 + R;
    ss.gdp_pending = 0;
    ss.needs_accept = true;
    logits_rows_ = R;
    last_pos0_ = pos0;
    last_slots_ = {slot_};
    last_row_pos_.resize(R);
    for (int r = 0; r < R; r++) last_row_pos_[r] = pos0 + r;
    return logits_;
  }

  auto run_eager_body = [&](auto* st_ptr) {
    nc::embed_wide<<<R, 256, 0, st_>>>(embed_, tok_dev_, D_, st_ptr);
    if (staged_img_n_ > 0) {
      nc::patch_wide_streams<<<staged_img_n_, 256, 0, st_>>>(img_rows_dev_, img_emb_dev_, staged_img_n_, D_, st_ptr);
      staged_img_n_ = 0;
    }

    const bool round_bf = !residual_fp32_;
    const int ww_blocks = ((D_ >> 2) + 255) / 256;
    // Block 0 initial wide read+norm (subsequent blocks i > 0 are fused with block i-1's wide_write!)
    {
      const Block& b0 = blocks_[0];
      mark0();
      if (b0.ffn_kind == 2) {
        nc::wide_read_norm_dual<<<R, 256, 0, st_>>>(
            st_ptr, b0.sc_r, b0.sc_norm, b0.attn_r, b0.attn_norm, D_, norm_eps_, round_bf,
            sc_bf_, b0.moe_down_proj_on ? sc_h_ : nullptr, x_bf_, x_h_);
      } else {
        nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, b0.attn_r, b0.attn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
      }
      mark1(t_misc);
    }
    const bool pf_bf16_res = (tp_ == 1) && (R >= 128) && !residual_fp32_ && gdp_mxfp8_;
    auto can_bf16 = [](const Proj& p) { return !p.is_nv4 || p.nv4_nat.w != nullptr; };
    for (int i = 0; i < n_blocks_; i++) {
      const Block& b = blocks_[i];
      const Block* bn = (i + 1 < n_blocks_) ? &blocks_[i + 1] : nullptr;
      auto finish_write_t = [&](const auto* upd, const auto* ext, const float* w_l, const float* ret_l) {
        if (bn) {
          nc::wide_write_read_norm_dual<<<R, 256, 0, st_>>>(
              st_ptr, upd, ext, w_l, ret_l, max_forget_,
              bn->ffn_kind == 2 ? bn->sc_r : nullptr, bn->ffn_kind == 2 ? bn->sc_norm : nullptr,
              bn->attn_r, bn->attn_norm, D_, norm_eps_, round_bf,
              bn->ffn_kind == 2 ? sc_bf_ : nullptr, (bn->ffn_kind == 2 && bn->moe_down_proj_on) ? sc_h_ : nullptr,
              x_bf_, x_h_);
        } else {
          nc::wide_write<<<dim3(ww_blocks, R), 256, 0, st_>>>(
              st_ptr, upd, ext, w_l, ret_l, max_forget_, D_, round_bf);
        }
      };

      const bool bf16_attn = pf_bf16_res && (b.is_gdp ? can_bf16(b.gdp_wo) : can_bf16(b.dsa_wo));
      mark0();
      if (b.is_gdp) {
        run_gdp(b, R, pos0, commit, x_bf_, x_h_, y_attn_, bf16_attn);
        mark1(t_gdp);
      } else {
        run_dsa(b.di, b.dsa_wqkv, b.dsa_wo, b.dsa_idx_wqb, b.dsa_idx_wk, b.dsa_idx_wproj,
                b.dsa_idx_qn_w, b.dsa_idx_qn_b, b.dsa_idx_kn_w, b.dsa_idx_kn_b,
                idx_heads_, dsa_fp8_kv_, R, pos0, x_bf_, x_h_, y_attn_, bf16_attn);
        mark1(t_dsa);
      }

      // Fused attn wide_write + FFN/MoE wide_read_norm, then FFN/MoE + fused cross-block wide_write_read_norm_dual!
      if (b.ffn_kind == 1) {
        mark0();
        const bool pq_dense = pf_bf16_res && b.dense_w1.is_nv4 && b.dense_w1.nv4_nat.w;
        if (pq_dense && bf16_attn) {
          nc::wide_write_read_norm_nv4<<<R, 256, (size_t)D_ * sizeof(float), st_>>>(
              st_ptr, reinterpret_cast<const __nv_bfloat16*>(y_attn_), b.attn_w, b.attn_ret, max_forget_,
              b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, xq_, xs_, xs2_, fp4_a4::qs_ld(D_));
          fp4_a4::launch_gemm_prequant(st_, b.dense_w1.nv4_nat, R, xq_, xs_, xs2_, nullptr, nullptr, act_h_, clamp_scale_);
        } else {
          if (bf16_attn) {
            nc::wide_write_read_norm<<<R, 256, 0, st_>>>(
                st_ptr, reinterpret_cast<const __nv_bfloat16*>(y_attn_), b.attn_w, b.attn_ret, max_forget_,
                b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
          } else {
            nc::wide_write_read_norm<<<R, 256, 0, st_>>>(
                st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf,
                nullptr, x_h_);
          }
          if (pq_dense) {
            fp4_a4::launch_gemm(st_, b.dense_w1.nv4_nat, x_h_, R, xq_, xs_, xs2_, nullptr, nullptr, act_h_, clamp_scale_);
          } else {
            mm_proj(b.dense_w1, x_h_, R, buf_a_);
            nc::clamped_relu2_f16<<<((size_t)R * F_dense_loc_ + 255) / 256, 256, 0, st_>>>(
                buf_a_, (size_t)R * F_dense_loc_, clamp_scale_, act_h_, nullptr);
          }
        }
        const bool bf16_dense = pf_bf16_res && can_bf16(b.dense_w2);
        if (bf16_dense) {
          mm_proj_bf16(b.dense_w2, act_h_, R, reinterpret_cast<__nv_bfloat16*>(y_ffn_));
          finish_write_t(reinterpret_cast<const __nv_bfloat16*>(y_ffn_), (const __nv_bfloat16*)nullptr, b.ffn_w, b.ffn_ret);
        } else {
          mm_proj(b.dense_w2, act_h_, R, y_ffn_);
          allreduce(y_ffn_, (size_t)R * D_);
          finish_write_t(y_ffn_, (const float*)nullptr, b.ffn_w, b.ffn_ret);
        }
        mark1(t_dense);
      } else if (b.ffn_kind == 2) {
        mark0();
        const bool defer_add = (tp_ == 1);
        const bool bf16_moe = pf_bf16_res && b.moe_up_proj_on && can_bf16(b.moe_up_proj) && can_bf16(b.moe_sh_w2);
        const bool pq_sh = bf16_moe && bf16_attn && b.moe_sh_w1.is_nv4 && b.moe_sh_w1.nv4_nat.w;
        if (pq_sh) {
          uint8_t* pq = reinterpret_cast<uint8_t*>(x_h_);
          const size_t q_bytes = ((size_t)R * (D_ >> 1) + 15) & ~15ULL;
          uint8_t* pqs = pq + q_bytes;
          const size_t qs_bytes = ((size_t)R * fp4_a4::qs_ld(D_) + 15) & ~15ULL;
          float* ps2 = reinterpret_cast<float*>(pqs + qs_bytes);
          nc::wide_write_read_norm_nv4<<<R, 256, (size_t)D_ * sizeof(float), st_>>>(
              st_ptr, reinterpret_cast<const __nv_bfloat16*>(y_attn_), b.attn_w, b.attn_ret, max_forget_,
              b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, pq, pqs, ps2, fp4_a4::qs_ld(D_));
        } else if (bf16_attn) {
          nc::wide_write_read_norm<<<R, 256, 0, st_>>>(
              st_ptr, reinterpret_cast<const __nv_bfloat16*>(y_attn_), b.attn_w, b.attn_ret, max_forget_,
              b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
        } else {
          nc::wide_write_read_norm<<<R, 256, 0, st_>>>(
              st_ptr, y_attn_, b.attn_w, b.attn_ret, max_forget_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf,
              nullptr, x_h_);
        }
        run_moe(b.moe_gate, b.moe_bias, b.moe_down, b.moe_down_proj_on ? &b.moe_down_proj : nullptr,
                b.moe_rnorm, b.moe_up, b.moe_up_proj_on ? &b.moe_up_proj : nullptr, b.moe_sh_w1, b.moe_sh_w2,
                b.moe_w1_c, b.moe_w1_s, b.moe_w2_c, b.moe_w2_s, b.moe_h3, R, nullptr, x_h_, sc_bf_, sc_h_, y_ffn_, y_extra_,
                b.moe_w1_nat, b.moe_w2_nat, defer_add, bf16_moe, pq_sh);
        if (bf16_moe) {
          finish_write_t(reinterpret_cast<const __nv_bfloat16*>(y_ffn_),
                         reinterpret_cast<const __nv_bfloat16*>(y_extra_), b.ffn_w, b.ffn_ret);
        } else {
          finish_write_t(y_ffn_, defer_add ? y_extra_ : (const float*)nullptr, b.ffn_w, b.ffn_ret);
        }
        mark1(t_moe);
      } else {
        mark0();
        if (bf16_attn) {
          finish_write_t(reinterpret_cast<const __nv_bfloat16*>(y_attn_), (const __nv_bfloat16*)nullptr, b.attn_w, b.attn_ret);
        } else {
          finish_write_t(y_attn_, (const float*)nullptr, b.attn_w, b.attn_ret);
        }
        mark1(t_misc);
      }

      if (trace_ && rank_ == 0) {
        using ElemT = std::remove_pointer_t<decltype(st_ptr)>;
        std::vector<ElemT> st_h(nc::NUM_STREAMS * D_);
        VE_CUDA(cudaMemcpyAsync(st_h.data(), st_ptr + (size_t)(R - 1) * nc::NUM_STREAMS * D_,
                                st_h.size() * sizeof(ElemT), cudaMemcpyDeviceToHost, st_));
        VE_CUDA(cudaStreamSynchronize(st_));
        auto norm = [&](int s) {
          double ss = 0.0;
          for (int d = 0; d < D_; d++) {
            double v = std::is_same_v<ElemT, float> ? (double)st_h[s * D_ + d] : (double)__bfloat162float(st_h[s * D_ + d]);
            ss += v * v;
          }
          return std::sqrt(ss);
        };
        std::printf("  block %2d (%s+%s): s0_norm=%.4f s1_norm=%.4f s2_norm=%.4f\n",
                    i, b.is_gdp ? "gdp" : "dsa", b.ffn_kind == 0 ? "none" : (b.ffn_kind == 1 ? "dense" : "moe"),
                    norm(0), norm(1), norm(2));
      }
    }

    // Final wide-residual readout + RMSNorm -> h_main_last_ [R, D] (fp32) & x_bf_ / x_h_ [R, D]
    nc::wide_read_norm<<<R, 256, 0, st_>>>(st_ptr, readout_, final_norm_, D_, norm_eps_, round_bf,
                                           head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, h_main_last_);
  };
  if (residual_fp32_) run_eager_body(streams_);
  else run_eager_body(reinterpret_cast<__nv_bfloat16*>(streams_));

  if (trace_ && rank_ == 0) {
    std::vector<float> fh(D_);
    VE_CUDA(cudaMemcpyAsync(fh.data(), h_main_last_ + (size_t)(R - 1) * D_, D_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    double ss = 0.0;
    for (int d = 0; d < D_; d++) ss += (double)fh[d] * fh[d];
    std::printf("final hidden norm=%.4f head[:6]=[%.4f %.4f %.4f %.4f %.4f %.4f]\n",
                std::sqrt(ss), fh[0], fh[1], fh[2], fh[3], fh[4], fh[5]);
  }

  // Compute logits: all R rows if R <= MAX_R, else last row only
  mark0();
  const int lrows = (R <= MAX_R) ? R : 1;
  const int row_off = R - lrows;
  if (head_mxfp8_) mm_mx8(head_mx8_, x_h_ + (size_t)row_off * D_, lrows, logits_);
  else mm_bf16(head_, vocab_local_, D_, x_bf_ + (size_t)row_off * D_, lrows, logits_);
  mark1(t_misc);
  if (nc_prof) {
    if (rank_ == 0) {
      std::fprintf(stderr, "[nc_prof] R=%d pos0=%d: gdp=%.1fms dsa=%.1fms dense=%.1fms moe=%.1fms misc=%.1fms total=%.1fms\n",
                   R, pos0, t_gdp, t_dsa, t_dense, t_moe, t_misc, t_gdp + t_dsa + t_dense + t_moe + t_misc);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
  }

  // Update slot state
  ss.cur_R = R;
  ss.pos0 = pos0;
  ss.end = pos0 + R;
  if (commit) {
    ss.gdp_pending = 0;
    ss.needs_accept = false;
  } else {
    // Newly computed rows are in `cur`, will become pending on accept(n) (or implicitly on next step)
    ss.gdp_pending = 0;  // previous pending was just committed inside gdp_recurrence!
    ss.needs_accept = true;
  }
  logits_rows_ = lrows;
  last_pos0_ = pos0 + row_off;
  last_slots_ = {slot_};
  last_row_pos_.resize(lrows);
  for (int r = 0; r < lrows; r++) last_row_pos_[r] = pos0 + row_off + r;
  return logits_;
}

const float* NemoChonk::step(const std::vector<int>& tokens, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens, pos0);
  return step_local(tokens, pos0);
}

void NemoChonk::accept_slot_local(int s, int n) {
  SlotState& ss = sh_[s];
  if (!ss.needs_accept) return;  // prefill already committed or already accepted
  VE_CHECK(n >= 0 && n <= ss.cur_R, "NemoChonk::accept(%d) > cur_R(%d) on slot %d", n, ss.cur_R, s);
  // Advance conv_state by n accepted tokens for every GDP layer
  if (n > 0) {
    for (int gi = 0; gi < n_gdp_; gi++) {
      float* conv_st = gdp_conv_st_ + (size_t)s * gdp_conv_sl_ + (size_t)gi * 3 * gdp_conv_dim_;
      const float* conv_raw = gdp_conv_raw_ + (size_t)s * gdp_raw_sl_ + (size_t)gi * MAX_R * gdp_conv_dim_;
      nc::gdp_conv_commit<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(conv_st, conv_raw, gdp_conv_dim_, n);
    }
  }
  ss.gdp_pending = n;
  ss.gdp_buf ^= 1;
  ss.end = ss.pos0 + n;
  ss.needs_accept = false;
}

void NemoChonk::accept_local(int n) { accept_slot_local(slot_, n); }

void NemoChonk::accept(int n) {
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  accept_local(n);
}

// True batched multi-sequence decode step: shares ALL projection, Dense, MoE, and LM-head weight reads across slots!
const float* NemoChonk::step_multi_local(const std::vector<SeqRows>& segs) {
  const int nseg = (int)segs.size();
  VE_CHECK(nseg >= 1 && nseg <= nc::MAX_SEG, "step_multi: nseg=%d", nseg);
  if (nseg == 1) {
    slot_ = segs[0].slot;
    return step_local(segs[0].tokens, segs[0].pos0);
  }

  nc::MultiMeta mh{};
  mh.nseg = nseg;
  std::vector<int> toks;
  std::vector<KvPages::Need> need;
  std::vector<int> slots;
  slots.reserve(nseg);
  need.reserve(nseg);
  int R = 0;
  for (int s = 0; s < nseg; s++) {
    const auto& sg = segs[s];
    const int len = (int)sg.tokens.size();
    VE_CHECK(sg.slot >= 0 && sg.slot < nslots_, "step_multi: bad slot %d", sg.slot);
    VE_CHECK(std::find(slots.begin(), slots.end(), sg.slot) == slots.end(), "step_multi: duplicate slot %d", sg.slot);
    VE_CHECK(len >= 1 && len <= MAX_R, "step_multi: seg len %d > MAX_R %d", len, MAX_R);
    VE_CHECK(sg.pos0 + len <= max_pos_, "step_multi: pos0+len=%d > max_pos=%d", sg.pos0 + len, max_pos_);
    VE_CHECK(R + len <= MAX_DEC, "step_multi: total_r=%d > MAX_DEC=%d", R + len, MAX_DEC);

    SlotState& ss = sh_[sg.slot];
    if (sg.pos0 == 0) {
      ss.gdp_buf = 0;
      ss.gdp_pending = 0;
      ss.needs_accept = false;
    } else if (ss.needs_accept) {
      accept_slot_local(sg.slot, ss.cur_R);
    }

    slots.push_back(sg.slot);
    need.push_back({sg.slot, sg.pos0, sg.pos0 + len});
    mh.slot[s] = sg.slot;
    mh.first[s] = R;
    mh.len[s] = len;
    mh.pos0[s] = sg.pos0;
    mh.pend[s] = (sg.pos0 == 0) ? 0 : ss.gdp_pending;
    mh.cur[s] = ss.gdp_buf;
    const int seg_sparse = (sg.pos0 + len > idx_topk_) ? 1 : 0;
    for (int lr = 0; lr < len; lr++) {
      const int r = R + lr;
      mh.row_slot[r] = sg.slot;
      mh.row_pos[r] = sg.pos0 + lr;
      mh.row_seg[r] = s;
      mh.row_local[r] = lr;
      mh.row_sparse[r] = seg_sparse;
      toks.push_back(sg.tokens[lr]);
    }
    R += len;
  }

  bool any_sparse = false;
  for (int s = 0; s < nseg; s++) {
    if (mh.pos0[s] + mh.len[s] > idx_topk_) { any_sparse = true; break; }
  }

  kv_reserve(need);
  VE_CUDA(cudaMemcpyAsync(tok_dev_, toks.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(multi_meta_dev_, &mh, sizeof(mh), cudaMemcpyHostToDevice, st_));

  if (use_graphs_ && !trace_ && dsa_fp8_kv_ && R <= MAX_DEC) {
    cudaGraphExec_t& gr_exec = any_sparse ? multi_graph_sparse_[R] : multi_graph_[R];
    if (!gr_exec) {
      cudaGraph_t gr = nullptr;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_step_multi_graph(R, any_sparse);
      VE_CUDA(cudaStreamEndCapture(st_, &gr));
      VE_CUDA(cudaGraphInstantiate(&gr_exec, gr, nullptr, nullptr, 0));
      VE_CUDA(cudaGraphDestroy(gr));
    }
    VE_CUDA(cudaGraphLaunch(gr_exec, st_));
  } else {
    device_step_multi_graph(R, any_sparse);
  }

  for (int s = 0; s < nseg; s++) {
    SlotState& ss = sh_[mh.slot[s]];
    ss.cur_R = mh.len[s];
    ss.pos0 = mh.pos0[s];
    ss.end = mh.pos0[s] + mh.len[s];
    ss.gdp_pending = 0;
    ss.needs_accept = true;
  }
  logits_rows_ = R;
  last_pos0_ = mh.pos0[0];
  last_slots_ = std::move(slots);
  last_row_pos_.assign(mh.row_pos, mh.row_pos + R);
  return logits_;
}

const float* NemoChonk::step_multi(const std::vector<SeqRows>& segs) {
  if (leader()) {
    std::vector<int> msg;
    msg.push_back((int)segs.size());
    for (const auto& sg : segs) {
      msg.push_back(sg.slot);
      msg.push_back(sg.pos0);
      msg.push_back((int)sg.tokens.size());
    }
    for (const auto& sg : segs) msg.insert(msg.end(), sg.tokens.begin(), sg.tokens.end());
    send_cmd(CMD_STEP_MULTI, msg);
  }
  return step_multi_local(segs);
}

void NemoChonk::accept_multi_local(const std::vector<int>& n) {
  VE_CHECK(n.size() == last_slots_.size(), "accept_multi: %zu counts for %zu segments", n.size(), last_slots_.size());
  for (size_t i = 0; i < n.size(); i++) accept_slot_local(last_slots_[i], n[i]);
}

void NemoChonk::accept_multi(const std::vector<int>& n) {
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n);
  accept_multi_local(n);
}

void NemoChonk::select_slot(int s) {
  VE_CHECK(s >= 0 && s < nslots_, "select_slot(%d)", s);
  if (leader() && s != slot_) send_cmd(CMD_SLOT, {}, 0, s);
  slot_ = s;
}

void NemoChonk::reset_local() {
  if (kv_.pool && !kv_.writable(slot_, 0, kv_.ext(slot_))) {
    std::vector<char> dirty;
    kv_.map(slot_, -1, 0, false, dirty);
    kv_upload(dirty);
  }
  sh_[slot_] = SlotState{};
  logits_rows_ = 0;
}

void NemoChonk::reset() {
  if (leader()) send_cmd(CMD_RESET, {});
  reset_local();
}

// ---- MTP Drafter (1-layer MoE+DSA, Megatron norm_e/norm_h, depth 3) ----
int NemoChonk::mtp_run_local(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0,
                             const ops::RowSample* draw) {
  VE_CHECK(has_mtp_, "mtp_run called without MTP weights");
  const int R = (int)tokens.size();
  VE_CHECK(R >= 1 && R <= mr_, "mtp_run R=%d", R);
  VE_CHECK(pos0 + R <= max_pos_, "mtp_run pos0+R=%d > max_pos=%d", pos0 + R, max_pos_);
  kv_reserve({{slot_, pos0, pos0 + R}});
  VE_CUDA(cudaMemcpyAsync(tok_dev_, tokens.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));

  float* stats_loc = pick_val_;
  float* stats_rem = pick_val_ + 4;
  if (use_graphs_ && !trace_ && R <= GRAPH_MAX_R) {
    const bool sparse = (pos0 + R > idx_topk_);
    cudaGraphExec_t& gr_exec = sparse ? mtp_graph_sparse_[R] : mtp_graph_[R];
    const int ctl_h[6] = {pos0, 0, 0, slot_, src_main ? 1 : 0, h_row0};
    VE_CUDA(cudaMemcpyAsync(ctl_dev_, ctl_h, sizeof(ctl_h), cudaMemcpyHostToDevice, st_));
    if (!gr_exec) {
      cudaGraph_t gr = nullptr;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_mtp_graph(R, sparse);
      VE_CUDA(cudaStreamEndCapture(st_, &gr));
      VE_CUDA(cudaGraphInstantiate(&gr_exec, gr, nullptr, nullptr, 0));
      VE_CUDA(cudaGraphDestroy(gr));
    }
    VE_CUDA(cudaGraphLaunch(gr_exec, st_));
  } else {
    const float* h_src = src_main ? (h_main_last_ + (size_t)h_row0 * D_) : (mtp_chain_ + (size_t)slot_ * D_);
    nc::mtp_input_prep<<<R, 256, 0, st_>>>(embed_, tok_dev_, h_src, mtp_.norm_e, mtp_.norm_h, D_, norm_eps_, tp_, rank_, x_h_);
    mm_mx8(mtp_.linear, x_h_, R, h_mtp_last_);
    allreduce(h_mtp_last_, (size_t)R * D_);

    if (mtp_shortcut_) {
      nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.sc_norm, D_, norm_eps_, sc_bf_,
                                            mtp_.moe_down_proj_on ? sc_h_ : nullptr);
    }
    nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.attn_norm, D_, norm_eps_, x_bf_, x_h_);
    run_dsa(n_dsa_, mtp_.dsa_wqkv, mtp_.dsa_wo, mtp_.dsa_idx_wqb, mtp_.dsa_idx_wk, mtp_.dsa_idx_wproj,
            mtp_.dsa_idx_qn_w, mtp_.dsa_idx_qn_b, mtp_.dsa_idx_kn_w, mtp_.dsa_idx_kn_b,
            mtp_idx_heads_, false /* fp8_kv_cache=false on MTP */, R, pos0, x_bf_, x_h_, y_attn_);

    nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_attn_, mtp_.ffn_norm, D_, norm_eps_, x_bf_, x_h_);
    const __nv_bfloat16* moe_in_bf = mtp_shortcut_ ? sc_bf_ : x_bf_;
    const __half* moe_in_h = mtp_shortcut_ ? sc_h_ : x_h_;
    run_moe(mtp_.moe_gate, mtp_.moe_bias, mtp_.moe_down, mtp_.moe_down_proj_on ? &mtp_.moe_down_proj : nullptr,
            mtp_.moe_rnorm, mtp_.moe_up, mtp_.moe_up_proj_on ? &mtp_.moe_up_proj : nullptr, mtp_.moe_sh_w1, mtp_.moe_sh_w2,
            mtp_.moe_w1_c, mtp_.moe_w1_s, mtp_.moe_w2_c, mtp_.moe_w2_s, mtp_.moe_h3, R, x_bf_, x_h_, moe_in_bf, moe_in_h, y_ffn_, y_extra_);

    const bool need_bf = !head_mxfp8_ || mtp_svd_on_;
    const bool need_h = head_mxfp8_ && !mtp_svd_on_;
    nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_ffn_, mtp_.norm, D_, norm_eps_,
                                           need_bf ? x_bf_ : nullptr, need_h ? x_h_ : nullptr, buf_a_);
    VE_CUDA(cudaMemcpyAsync(mtp_chain_ + (size_t)slot_ * D_, buf_a_ + (size_t)(R - 1) * D_,
                            (size_t)D_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));

    mtp_head_logits(x_bf_ + (size_t)(R - 1) * D_, x_h_ + (size_t)(R - 1) * D_, 1, mtp_logits_);

    ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_local_, stats_loc);
    if (tp_ > 1) comm_->exchange(stats_loc, stats_rem, 2, st_);
  }
  mtp_last_pos_ = pos0 + R;

  float st_h[4] = {};
  VE_CUDA(cudaMemcpyAsync(st_h, stats_loc, 8, cudaMemcpyDeviceToHost, st_));
  if (tp_ > 1) VE_CUDA(cudaMemcpyAsync(st_h + 2, stats_rem, 8, cudaMemcpyDeviceToHost, st_));

  int out_tok = 0;
  if (draw && draw->temp > 0.f) {
    VE_CUDA(cudaMemcpyAsync(rs_dev_, draw, sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(mtp_logits_, 1, &mtp_last_pos_, draw->temp, draw->top_k, draw->top_p, draw->seed, &out_tok, rs_dev_);
  } else {
    pick(mtp_logits_, 1, &mtp_last_pos_, 0.f, 0, 1.f, 0, &out_tok, nullptr);
  }
  if (tp_ == 1) {
    mtp_conf_ = (st_h[1] > 0.f) ? (1.f / st_h[1]) : 0.f;
  } else {
    const float m = std::max(st_h[0], st_h[2]);
    const float z = st_h[1] * std::exp(st_h[0] - m) + st_h[3] * std::exp(st_h[2] - m);
    mtp_conf_ = (z > 0.f) ? (1.f / z) : 0.f;
  }
  return out_tok;
}

int NemoChonk::mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0, const ops::RowSample* draw) {
  if (leader()) {
    std::vector<int> msg = tokens;
    const int has_d = (draw && draw->temp > 0.f) ? 1 : 0;
    msg.push_back(src_main ? 1 : 0);
    msg.push_back(h_row0);
    msg.push_back(has_d);
    if (has_d) {
      const size_t o = msg.size();
      msg.resize(o + sizeof(ops::RowSample) / 4);
      std::memcpy(msg.data() + o, draw, sizeof(ops::RowSample));
    }
    send_cmd(CMD_MTP, msg, pos0, (int)tokens.size());
  }
  return mtp_run_local(tokens, pos0, src_main, h_row0, draw);
}

int NemoChonk::mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) {
  if (leader()) send_cmd(CMD_MTP_DRAW, {}, pos, 0, temperature, top_k, top_p, seed);
  int tok = 0;
  pick(mtp_logits_, 1, &pos, temperature, top_k, top_p, seed, &tok, nullptr);
  return tok;
}

void NemoChonk::mtp_run_multi_local(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
  VE_CHECK(has_mtp_, "mtp_run_multi called without MTP weights");
  const int nseg = (int)segs.size();
  drafts.resize(nseg);
  confs.resize(nseg);
  if (nseg == 0) return;
  if (nseg == 1) {
    slot_ = segs[0].slot;
    drafts[0] = mtp_run_local(segs[0].tokens, segs[0].pos0, segs[0].src_main, segs[0].h_row0, nullptr);
    confs[0] = mtp_conf_;
    return;
  }

  nc::MultiMeta mh{};
  mh.nseg = nseg;
  std::vector<int> toks;
  std::vector<int> last_pos(nseg);
  std::vector<KvPages::Need> need;
  need.reserve(nseg);
  int R = 0;
  bool any_sparse = false;
  for (int s = 0; s < nseg; s++) {
    const auto& sg = segs[s];
    const int len = (int)sg.tokens.size();
    VE_CHECK(sg.slot >= 0 && sg.slot < nslots_, "mtp_run_multi: bad slot %d", sg.slot);
    VE_CHECK(len >= 1 && R + len <= MAX_DEC, "mtp_run_multi: bad R=%d+%d", R, len);
    VE_CHECK(sg.pos0 + len <= max_pos_, "mtp_run_multi: pos0+len=%d > max_pos=%d", sg.pos0 + len, max_pos_);
    need.push_back({sg.slot, sg.pos0, sg.pos0 + len});
    mh.slot[s] = sg.slot;
    mh.first[s] = R;
    mh.len[s] = len;
    mh.pos0[s] = sg.pos0;
    const int seg_sparse = (sg.pos0 + len > idx_topk_) ? 1 : 0;
    if (seg_sparse) any_sparse = true;
    for (int lr = 0; lr < len; lr++) {
      const int r = R + lr;
      mh.row_slot[r] = sg.slot;
      mh.row_pos[r] = sg.pos0 + lr;
      mh.row_seg[r] = s;
      mh.row_local[r] = lr;
      mh.row_sparse[r] = seg_sparse;
      mh.row_src_main[r] = sg.src_main ? 1 : 0;
      mh.row_h_row[r] = sg.src_main ? (sg.h_row0 + lr) : 0;
      toks.push_back(sg.tokens[lr]);
    }
    last_pos[s] = sg.pos0 + len;
    R += len;
  }

  kv_reserve(need);
  VE_CUDA(cudaMemcpyAsync(tok_dev_, toks.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(multi_meta_dev_, &mh, sizeof(mh), cudaMemcpyHostToDevice, st_));

  if (use_graphs_ && !trace_ && R <= MAX_DEC) {
    cudaGraphExec_t& gr_exec = any_sparse ? mtp_multi_graph_sparse_[R] : mtp_multi_graph_[R];
    if (!gr_exec) {
      cudaGraph_t gr = nullptr;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_mtp_multi_graph(R, any_sparse);
      VE_CUDA(cudaStreamEndCapture(st_, &gr));
      VE_CUDA(cudaGraphInstantiate(&gr_exec, gr, nullptr, nullptr, 0));
      VE_CUDA(cudaGraphDestroy(gr));
    }
    VE_CUDA(cudaGraphLaunch(gr_exec, st_));
  } else {
    device_mtp_multi_graph(R, any_sparse);
  }

  // Batched softmax stats + greedy argmax across all nseg segments
  const size_t sn = (size_t)nseg * 2;
  float* stats_loc = pick_val_;
  float* stats_rem = pick_val_ + sn;
  ops::softmax_stats<<<nseg, 1024, 0, st_>>>(mtp_logits_, vocab_local_, stats_loc);
  if (tp_ > 1) comm_->exchange(stats_loc, stats_rem, sn, st_);
  std::vector<float> st_a(sn), st_b(tp_ > 1 ? sn : 0);
  VE_CUDA(cudaMemcpyAsync(st_a.data(), stats_loc, sn * sizeof(float), cudaMemcpyDeviceToHost, st_));
  if (tp_ > 1) VE_CUDA(cudaMemcpyAsync(st_b.data(), stats_rem, sn * sizeof(float), cudaMemcpyDeviceToHost, st_));

  pick(mtp_logits_, nseg, last_pos.data(), 0.f, 0, 1.f, 0, drafts.data(), nullptr);
  for (int s = 0; s < nseg; s++) {
    if (tp_ == 1) {
      confs[s] = (st_a[2 * s + 1] > 0.f) ? (1.f / st_a[2 * s + 1]) : 0.f;
    } else {
      const float m = std::max(st_a[2 * s], st_b[2 * s]);
      const float z = st_a[2 * s + 1] * std::exp(st_a[2 * s] - m) + st_b[2 * s + 1] * std::exp(st_b[2 * s] - m);
      confs[s] = (z > 0.f) ? (1.f / z) : 0.f;
    }
  }
}

void NemoChonk::mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
  if (leader()) {
    std::vector<int> msg;
    msg.push_back((int)segs.size());
    for (const auto& sg : segs) {
      msg.push_back(sg.slot);
      msg.push_back(sg.pos0);
      msg.push_back((int)sg.tokens.size());
      msg.push_back(sg.src_main ? 1 : 0);
      msg.push_back(sg.h_row0);
    }
    for (const auto& sg : segs) msg.insert(msg.end(), sg.tokens.begin(), sg.tokens.end());
    send_cmd(CMD_MTP_MULTI, msg);
  }
  mtp_run_multi_local(segs, drafts, confs);
}

// ---- Picking / Sampling / Masking / Penalties / Logprobs ----
void NemoChonk::pick(const float* logits, int R, const int* row_pos, float temperature, int top_k, float top_p,
                     unsigned long long seed, int* out_host, const ops::RowSample* rs_dev) {
  VE_CUDA(cudaMemcpyAsync(pos_dev_, row_pos, (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));
  if (rs_dev) temperature = 1.f;
  if (tp_ == 1) {
    if (temperature <= 0.f) {
      ops::argmax_rows<<<R, 1024, 0, st_>>>(logits, vocab_, pick_id_);
    } else {
      ops::sample_rows<<<R, 128, 0, st_>>>(logits, vocab_, temperature, top_k, top_p, seed, pos_dev_, pick_id_, rs_dev);
    }
  } else {
    const int K = (temperature <= 0.f) ? 1 : ops::SAMPLE_K;
    float* c_loc = pick_val_;
    float* c_rem = pick_val_ + (size_t)R * K * 2;
    ops::launch_topk(logits, R, vocab_local_, vocab_off_, K, c_loc, st_);
    comm_->exchange(c_loc, c_rem, (size_t)R * K * 2, st_);
    const float* c0 = (rank_ == 0) ? c_loc : c_rem;
    const float* c1 = (rank_ == 0) ? c_rem : c_loc;
    ops::merge_pick<<<R, 32, 0, st_>>>(c0, c1, K, temperature, top_k, top_p, seed, pos_dev_, pick_id_, rs_dev);
  }
  VE_CUDA(cudaMemcpyAsync(out_host, pick_id_, (size_t)R * sizeof(int), cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void NemoChonk::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  std::vector<int> rp(R);
  for (int r = 0; r < R; r++) rp[r] = (r < (int)last_row_pos_.size()) ? last_row_pos_[r] : (last_pos0_ + r);
  pick(logits_, R, rp.data(), 0.f, 0, 1.f, 0, out, nullptr);
}

void NemoChonk::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  std::vector<int> rp(R);
  for (int r = 0; r < R; r++) rp[r] = (r < (int)last_row_pos_.size()) ? last_row_pos_[r] : (last_pos0_ + r);
  pick(logits_, R, rp.data(), temperature, top_k, top_p, seed, out, nullptr);
}

void NemoChonk::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  std::vector<int> rp(R);
  for (int r = 0; r < R; r++) rp[r] = (r < (int)last_row_pos_.size()) ? last_row_pos_[r] : (last_pos0_ + r);
  VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), (size_t)R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
  pick(logits_, R, rp.data(), 1.f, 0, 1.f, 0, out, rs_dev_);
}

bool NemoChonk::mask_logits(int R, const uint32_t* bits, int words, const char* on) {
  if (leader()) {
    std::vector<int> msg(2 + R + (size_t)R * words);
    msg[0] = R; msg[1] = words;
    for (int r = 0; r < R; r++) msg[2 + r] = on[r];
    std::memcpy(msg.data() + 2 + R, bits, (size_t)R * words * 4);
    send_cmd(CMD_MASK, msg);
  }
  VE_CUDA(cudaMemcpyAsync(mask_bits_, bits, (size_t)R * words * sizeof(uint32_t), cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(mask_on_, on, (size_t)R, cudaMemcpyHostToDevice, st_));
  ops::mask_logits_rows<<<dim3((vocab_local_ + 255) / 256, R), 256, 0, st_>>>(
      logits_, vocab_local_, vocab_off_, mask_bits_, words, mask_on_);
  return true;
}

bool NemoChonk::penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
  const int n = off[R];
  if (leader()) {
    std::vector<int> msg(2 + 3 * R + R + 1 + 2 * n);
    msg[0] = R; msg[1] = n;
    std::memcpy(msg.data() + 2, prm, 3 * (size_t)R * 4);
    std::memcpy(msg.data() + 2 + 3 * R, off, (size_t)(R + 1) * 4);
    std::memcpy(msg.data() + 3 + 4 * R, tok, (size_t)n * 4);
    std::memcpy(msg.data() + 3 + 4 * R + n, cnt, (size_t)n * 4);
    send_cmd(CMD_PENALIZE, msg);
  }
  if (n == 0) return true;
  if (pen_prm_) { cudaFree(pen_prm_); pen_prm_ = nullptr; }
  const size_t bytes = (size_t)(3 * R + R + 1 + 2 * n) * 4;
  VE_CUDA(cudaMalloc(&pen_prm_, bytes));
  pen_off_ = reinterpret_cast<int*>(pen_prm_ + 3 * R);
  pen_tok_ = pen_off_ + R + 1;
  pen_cnt_ = reinterpret_cast<float*>(pen_tok_ + n);
  VE_CUDA(cudaMemcpyAsync(pen_prm_, prm, 3 * (size_t)R * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pen_off_, off, (size_t)(R + 1) * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pen_tok_, tok, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pen_cnt_, cnt, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
  ops::penalize_rows<<<R, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, pen_tok_, pen_cnt_, pen_off_, pen_prm_);
  return true;
}

bool NemoChonk::row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
  if (leader()) send_cmd(CMD_LOGPROBS, std::vector<int>(picks, picks + R), 0, R, 0.f, top);
  const int K = std::max(1, top);
  const size_t n = (size_t)R * (3 + 2 * K);
  float* loc = lp_buf_;
  float* rem = lp_buf_ + n;
  VE_CUDA(cudaMemcpyAsync(pick_id_, picks, (size_t)R * 4, cudaMemcpyHostToDevice, st_));
  ops::softmax_stats<<<R, 1024, 0, st_>>>(logits_, vocab_local_, loc);
  ops::picked_logits<<<1, 256, 0, st_>>>(logits_, vocab_local_, vocab_off_, pick_id_, R, loc + 2 * R);
  ops::launch_topk(logits_, R, vocab_local_, vocab_off_, K, loc + 3 * R, st_);
  if (tp_ > 1) comm_->exchange(loc, rem, n, st_);
  std::vector<float> a(n), b(tp_ > 1 ? n : 0);
  VE_CUDA(cudaMemcpyAsync(a.data(), loc, n * 4, cudaMemcpyDeviceToHost, st_));
  if (tp_ > 1) VE_CUDA(cudaMemcpyAsync(b.data(), rem, n * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  combine_logprobs(R, K, top, a.data(), tp_ > 1 ? b.data() : nullptr, lp, top_ids, top_lp);
  return true;
}

// ---- Prefix Snapshots ----
void NemoChonk::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save(%d)", id);
  SlotState& ss = sh_[slot_];
  if (ss.needs_accept) accept_local(ss.cur_R);
  // Flush any pending lazy-commit GDP updates into gdp_S_ before snapshotting
  if (ss.gdp_pending > 0) {
    const int prev = ss.gdp_buf ^ 1;
    for (int gi = 0; gi < n_gdp_; gi++) {
      float* S = gdp_S_ + (size_t)slot_ * gdp_S_sl_ + (size_t)gi * H_gdp_loc_ * nc::GDP_DK * nc::GDP_DV;
      const nc::GdpToken* pend_tab = gdp_tok_tab_ + (((size_t)slot_ * n_gdp_ + gi) * 2 + prev) * MAX_R;
      nc::gdp_recurrence<<<dim3(H_gdp_loc_, nc::GDP_SPLIT), 256, 0, st_>>>(
          S, pend_tab, ss.gdp_pending, pend_tab, 0, H_gdp_loc_, buf_c_, true, false);
    }
    ss.gdp_pending = 0;
  }
  uint8_t* dst = snap_host_ + (size_t)id * snap_bytes_;
  size_t off = 0;
  VE_CUDA(cudaMemcpyAsync(dst + off, gdp_S_ + (size_t)slot_ * gdp_S_sl_, gdp_S_sl_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
  off += gdp_S_sl_ * sizeof(float);
  VE_CUDA(cudaMemcpyAsync(dst + off, gdp_conv_st_ + (size_t)slot_ * gdp_conv_sl_, gdp_conv_sl_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
  off += gdp_conv_sl_ * sizeof(float);
  // Save last logits row and last hidden row (for immediate argmax/sample & MTP after restore)
  const int llast = std::max(0, logits_rows_ - 1);
  VE_CUDA(cudaMemcpyAsync(dst + off, logits_ + (size_t)llast * vocab_local_, (size_t)vocab_local_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
  off += (size_t)vocab_local_ * sizeof(float);
  const int hlast = std::max(0, ss.cur_R - 1);
  VE_CUDA(cudaMemcpyAsync(dst + off, h_main_last_ + (size_t)hlast * D_, (size_t)D_ * sizeof(float), cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  snap_meta_[id] = ss;
}

void NemoChonk::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_restore(%d)", id);
  const uint8_t* src = snap_host_ + (size_t)id * snap_bytes_;
  size_t off = 0;
  VE_CUDA(cudaMemcpyAsync(gdp_S_ + (size_t)slot_ * gdp_S_sl_, src + off, gdp_S_sl_ * sizeof(float), cudaMemcpyHostToDevice, st_));
  off += gdp_S_sl_ * sizeof(float);
  VE_CUDA(cudaMemcpyAsync(gdp_conv_st_ + (size_t)slot_ * gdp_conv_sl_, src + off, gdp_conv_sl_ * sizeof(float), cudaMemcpyHostToDevice, st_));
  off += gdp_conv_sl_ * sizeof(float);
  VE_CUDA(cudaMemcpyAsync(logits_, src + off, (size_t)vocab_local_ * sizeof(float), cudaMemcpyHostToDevice, st_));
  off += (size_t)vocab_local_ * sizeof(float);
  VE_CUDA(cudaMemcpyAsync(h_main_last_, src + off, (size_t)D_ * sizeof(float), cudaMemcpyHostToDevice, st_));
  sh_[slot_] = snap_meta_[id];
  sh_[slot_].end = pos + 1;
  sh_[slot_].gdp_pending = 0;
  sh_[slot_].cur_R = 1;
  logits_rows_ = 1;
  last_pos0_ = pos;
  last_slots_ = {slot_};
  last_row_pos_ = {pos};
}

// ---- TP2 Leader / Follower ----
struct NcCmd {
  int op, n, pos0, a, top_k;
  float temp, top_p;
  unsigned long long seed;
};

void NemoChonk::send_cmd(int op, const std::vector<int>& data, int pos0, int a, float temp, int top_k, float top_p,
                         unsigned long long seed) {
  NcCmd c{op, (int)data.size(), pos0, a, top_k, temp, top_p, seed};
  comm_->send_host(&c, sizeof(c));
  if (!data.empty()) comm_->send_host(data.data(), data.size() * sizeof(int));
}

void NemoChonk::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  const int n = (int)rows.size();
  VE_CHECK(n <= mr_ && img_rows_dev_ && img_emb_dev_, "stage_images: n=%d (VE_VISION must be set)", n);
  staged_img_n_ = n;
  if (n <= 0) return;
  VE_CUDA(cudaMemcpyAsync(img_rows_dev_, rows.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_emb_dev_, emb, (size_t)n * D_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_));
}

void NemoChonk::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_STAGE_IMAGES, rows);
    if (!rows.empty()) comm_->send_host(emb, (size_t)rows.size() * D_ * sizeof(uint16_t));
  }
  stage_images_local(rows, emb);
}

void NemoChonk::stop_follower() {
  if (leader()) {
    send_cmd(CMD_STOP, {});
    comm_->barrier();
  }
}

void NemoChonk::serve_follower() {
  VE_CHECK(tp_ > 1 && rank_ == 1, "serve_follower requires rank 1");
  while (true) {
    NcCmd c{};
    comm_->recv_host(&c, sizeof(c));
    std::vector<int> data(c.n);
    if (c.n > 0) comm_->recv_host(data.data(), (size_t)c.n * sizeof(int));
    if (c.op == CMD_STOP) { comm_->barrier(); break; }
    else if (c.op == CMD_STEP) step_local(data, c.pos0);
    else if (c.op == CMD_STEP_MULTI) {
      const int nseg = data[0];
      std::vector<SeqRows> segs(nseg);
      int off = 1 + 3 * nseg;
      for (int s = 0; s < nseg; s++) {
        segs[s].slot = data[1 + 3 * s];
        segs[s].pos0 = data[1 + 3 * s + 1];
        const int len = data[1 + 3 * s + 2];
        segs[s].tokens.assign(data.begin() + off, data.begin() + off + len);
        off += len;
      }
      step_multi_local(segs);
    } else if (c.op == CMD_ACCEPT) accept_local(c.a);
    else if (c.op == CMD_ACCEPT_MULTI) accept_multi_local(data);
    else if (c.op == CMD_RESET) reset_local();
    else if (c.op == CMD_SLOT) slot_ = c.a;
    else if (c.op == CMD_ARGMAX) { std::vector<int> tmp(c.a); argmax_all(c.a, tmp.data()); }
    else if (c.op == CMD_SAMPLE) { std::vector<int> tmp(c.a); sample_all(c.a, c.temp, c.top_k, c.top_p, c.seed, tmp.data()); }
    else if (c.op == CMD_SAMPLE_MULTI) {
      std::vector<ops::RowSample> rs(c.a);
      std::memcpy(rs.data(), data.data(), rs.size() * sizeof(ops::RowSample));
      std::vector<int> tmp(c.a);
      sample_rows_multi(c.a, rs, tmp.data());
    } else if (c.op == CMD_MTP) {
      std::vector<int> toks(data.begin(), data.begin() + c.a);
      bool src_main = data[c.a] != 0;
      int h_row0 = data[c.a + 1];
      bool has_d = data[c.a + 2] != 0;
      ops::RowSample rs{};
      if (has_d) std::memcpy(&rs, data.data() + c.a + 3, sizeof(rs));
      mtp_run_local(toks, c.pos0, src_main, h_row0, has_d ? &rs : nullptr);
    } else if (c.op == CMD_MTP_DRAW) {
      int tmp = 0;
      pick(mtp_logits_, 1, &c.pos0, c.temp, c.top_k, c.top_p, c.seed, &tmp);
    } else if (c.op == CMD_MTP_MULTI) {
      const int nseg = data[0];
      std::vector<MtpSeg> segs(nseg);
      int off = 1 + 5 * nseg;
      for (int s = 0; s < nseg; s++) {
        segs[s].slot = data[1 + 5 * s];
        segs[s].pos0 = data[1 + 5 * s + 1];
        const int len = data[1 + 5 * s + 2];
        segs[s].src_main = data[1 + 5 * s + 3] != 0;
        segs[s].h_row0 = data[1 + 5 * s + 4];
        segs[s].tokens.assign(data.begin() + off, data.begin() + off + len);
        off += len;
      }
      std::vector<int> drafts;
      std::vector<float> confs;
      mtp_run_multi_local(segs, drafts, confs);
    } else if (c.op == CMD_MASK) {
      const int R = data[0], words = data[1];
      std::vector<char> on(R);
      for (int r = 0; r < R; r++) on[r] = (char)data[2 + r];
      mask_logits(R, reinterpret_cast<const uint32_t*>(data.data() + 2 + R), words, on.data());
    } else if (c.op == CMD_PENALIZE) {
      const int R = data[0], n = data[1];
      const float* prm = reinterpret_cast<const float*>(data.data() + 2);
      const int* off = data.data() + 2 + 3 * R;
      const int* tok = data.data() + 3 + 4 * R;
      const float* cnt = reinterpret_cast<const float*>(data.data() + 3 + 4 * R + n);
      penalize_logits(R, prm, off, tok, cnt);
    } else if (c.op == CMD_LOGPROBS) {
      std::vector<float> lp(c.a), tlp((size_t)c.a * std::max(1, c.top_k));
      std::vector<int> tid((size_t)c.a * std::max(1, c.top_k));
      row_logprobs(c.a, data.data(), c.top_k, lp.data(), tid.data(), tlp.data());
    } else if (c.op == CMD_SNAP_SAVE) snap_save(c.a);
    else if (c.op == CMD_SNAP_RESTORE) snap_restore(c.a, c.pos0);
    else if (c.op == CMD_SEQ_PARK) seq_park(c.a, c.pos0);
    else if (c.op == CMD_SEQ_MAP) seq_map(c.a, c.pos0, data[0] != 0, data[1]);
    else if (c.op == CMD_SEQ_CUT) seq_cut(c.a, c.pos0);
    else if (c.op == CMD_SEQ_ORDER) {
      std::vector<std::pair<int, int>> st;
      st.reserve(data.size() / 2);
      for (size_t i = 0; i + 1 < data.size(); i += 2) st.push_back({data[i], data[i + 1]});
      seq_order(st);
    } else if (c.op == CMD_SEQ_CLEAR) seq_clear();
    else if (c.op == CMD_STAGE_IMAGES) {
      std::vector<uint16_t> emb((size_t)data.size() * D_);
      if (!data.empty()) comm_->recv_host(emb.data(), emb.size() * sizeof(uint16_t));
      stage_images_local(data, emb.data());
    }
  }
}

}  // namespace ve
