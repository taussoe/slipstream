// Mistral Large 5 / NemoChonk engine implementation (Nano-95B-A7B & Flash-422B-A24B).
#include "models/nemochonk.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "comm/comm.h"
#include "core/check.h"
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
  const char* env_pf = std::getenv("VE_PF_ROWS");
  max_pos_ = max_pos > 0 ? max_pos : (env_mp ? std::atoi(env_mp) : 16384);
  nslots_ = env_sl ? std::max(1, std::atoi(env_sl)) : 1;
  nsnap_ = env_sn ? std::max(0, std::atoi(env_sn)) : 4;
  mr_ = env_pf ? std::max(512, std::min(4096, std::atoi(env_pf))) : MAX_ROWS;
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
        b.gdp_wqkvg_mx8 = load_mx8(p + "gdp.wqkvg");
        b.gdp_wo_mx8 = load_mx8(p + "gdp.wo");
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
      b.dsa_wqkv = load_mx8(p + "dsa.wqkv");
      b.dsa_wo = load_mx8(p + "dsa.wo");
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
      b.dense_w1 = load_mx8(p + "dense.w1");
      b.dense_w2 = load_mx8(p + "dense.w2");
    } else if (b.ffn_kind == 2) {
      b.sc_r = vb_.dev<float>(p + "sc_r");
      b.sc_norm = vb_.dev<float>(p + "sc_norm");
      b.moe_gate = vb_.dev<__nv_bfloat16>(p + "moe.gate");
      b.moe_bias = vb_.dev<float>(p + "moe.bias");
      b.moe_down = vb_.dev<__nv_bfloat16>(p + "moe.down");
      b.moe_rnorm = vb_.dev<float>(p + "moe.rnorm");
      b.moe_up = vb_.dev<__nv_bfloat16>(p + "moe.up");
      b.moe_sh_w1 = load_mx8(p + "moe.sh_w1");
      b.moe_sh_w2 = load_mx8(p + "moe.sh_w2");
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
    mtp_.dsa_wqkv = load_mx8("mtp.dsa.wqkv");
    mtp_.dsa_wo = load_mx8("mtp.dsa.wo");
    mtp_.dsa_idx_wqb = load_mx8("mtp.dsa.idx_wqb");
    mtp_.dsa_idx_wk = vb_.dev<__nv_bfloat16>("mtp.dsa.idx_wk");
    mtp_.dsa_idx_wproj = vb_.dev<__nv_bfloat16>("mtp.dsa.idx_wproj");
    mtp_.dsa_idx_qn_w = vb_.dev<float>("mtp.dsa.idx_qn_w");
    mtp_.dsa_idx_qn_b = vb_.dev<float>("mtp.dsa.idx_qn_b");
    mtp_.dsa_idx_kn_w = vb_.dev<float>("mtp.dsa.idx_kn_w");
    mtp_.dsa_idx_kn_b = vb_.dev<float>("mtp.dsa.idx_kn_b");
    mtp_.moe_gate = vb_.dev<__nv_bfloat16>("mtp.moe.gate");
    mtp_.moe_bias = vb_.dev<float>("mtp.moe.bias");
    mtp_.moe_down = vb_.dev<__nv_bfloat16>("mtp.moe.down");
    mtp_.moe_rnorm = vb_.dev<float>("mtp.moe.rnorm");
    mtp_.moe_up = vb_.dev<__nv_bfloat16>("mtp.moe.up");
    mtp_.moe_sh_w1 = load_mx8("mtp.moe.sh_w1");
    mtp_.moe_sh_w2 = load_mx8("mtp.moe.sh_w2");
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

  // Lazy-commit buffers [nslots][n_gdp][2][MAX_R]
  const size_t n_lc = (size_t)nslots_ * n_gdp_ * 2 * MAX_R;
  gdp_q_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_DK * sizeof(float)));
  gdp_k_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK * sizeof(float)));
  gdp_v_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DV * sizeof(float)));
  gdp_g_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * sizeof(float)));
  gdp_b_buf_ = static_cast<float*>(alloc_zero(n_lc * H_gdp_loc_ * nc::GDP_HH * sizeof(float)));
  gdp_tok_tab_ = static_cast<nc::GdpToken*>(alloc_zero(n_lc * sizeof(nc::GdpToken)));
  gdp_pf_tab_ = static_cast<nc::GdpToken*>(alloc_zero((size_t)mr_ * sizeof(nc::GdpToken)));

  // DSA KV & indexer K caches: auto-cap max_pos_ to fit inside the remaining arena budget cleanly!
  const int tot_dsa = n_dsa_ + (has_mtp_ ? 1 : 0);
  const int max_act_w = std::max({2 * D_, gdp_wqkvg_n_, F_dense_loc_, F_moe_loc_, (H_dsa_loc_ + 2) * HD_dsa_});
  {
    // Exact fixed scratch needed after DSA caches (conservatively padded by 256 MiB for alignment & headroom)
    constexpr int MAX_NSPLIT = 32;
    const size_t max_pairs = (size_t)mr_ * TOPK_;
    const size_t fixed_scratch =
        (size_t)mr_ * (nc::NUM_STREAMS * D_ * 4 + max_act_w * (2 + 2 + 2 + 2 + 1 + 4 * 3) + D_ * (2 + 4 * 5) +
                       idx_topk_ * 4 + NE_ * 4 + LAT_ * 10) +
        (size_t)MAX_R * H_dsa_loc_ * MAX_NSPLIT * (HD_dsa_ * 4 + 8) +
        max_pairs * ((size_t)F_moe_loc_ * 2 + (size_t)LAT_ * 4 + 16) +
        (size_t)MAX_R * vocab_local_ * 8 + (256ull << 20);
    const size_t per_pos_bytes =
        (size_t)nslots_ * ((size_t)n_dsa_ * nc::FP8_KV_ROW_BYTES + (size_t)tot_dsa * nc::FP8_IDX_ROW_BYTES +
                           (has_mtp_ ? (size_t)2 * nc::DSA_HD * sizeof(__nv_bfloat16) : 0)) +
        (size_t)IDX_CHUNK * sizeof(float);  // idx_scores_ (chunked to IDX_CHUNK rows!)
    const size_t cap_bytes = (size_t)(arena_gb * 1e9);
    if (arena_.used() + fixed_scratch < cap_bytes) {
      const size_t avail = cap_bytes - arena_.used() - fixed_scratch;
      const int fit_pos = (int)std::min<size_t>((size_t)max_pos_, (avail / per_pos_bytes) & ~255ull);
      if (fit_pos < max_pos_ && fit_pos >= 2048) {
        std::fprintf(stderr, "[nemochonk] auto-capped max_pos from %d to %d to fit %.1f GB arena (nslots=%d)\n",
                     max_pos_, fit_pos, arena_gb, nslots_);
        max_pos_ = fit_pos;
      }
    }
  }
  dsa_kv_sl_ = (size_t)n_dsa_ * max_pos_ * nc::FP8_KV_ROW_BYTES;
  dsa_idx_sl_ = (size_t)tot_dsa * max_pos_ * nc::FP8_IDX_ROW_BYTES;
  dsa_kv_fp8_ = static_cast<uint8_t*>(alloc_zero((size_t)nslots_ * dsa_kv_sl_));
  dsa_idx_k_ = static_cast<uint8_t*>(alloc_zero((size_t)nslots_ * dsa_idx_sl_));
  if (has_mtp_) {
    mtp_kv_sl_ = (size_t)max_pos_ * 2 * nc::DSA_HD;
    mtp_kv_bf16_ = static_cast<__nv_bfloat16*>(alloc_zero((size_t)nslots_ * mtp_kv_sl_ * sizeof(__nv_bfloat16)));
  }

  // ---- Allocate scratch buffers ----
  tok_dev_ = static_cast<int*>(arena_.alloc((size_t)mr_ * sizeof(int)));
  pos_dev_ = static_cast<int*>(arena_.alloc((size_t)mr_ * sizeof(int)));
  ctl_dev_ = static_cast<int*>(arena_.alloc(4 * sizeof(int)));
  if (const char* ng = std::getenv("VE_NO_GRAPHS")) use_graphs_ = (std::atoi(ng) == 0);
  streams_ = static_cast<float*>(arena_.alloc((size_t)mr_ * nc::NUM_STREAMS * D_ * sizeof(float)));
  x_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__nv_bfloat16)));
  sc_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * D_ * sizeof(__nv_bfloat16)));
  act_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__nv_bfloat16)));
  x_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__half)));
  act_h_ = static_cast<__half*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(__half)));
  xq_ = static_cast<uint8_t*>(arena_.alloc((size_t)mr_ * max_act_w));
  xs_ = static_cast<uint8_t*>(arena_.alloc((size_t)mr_ * (max_act_w / 32)));
  buf_a_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  buf_b_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  buf_c_ = static_cast<float*>(arena_.alloc((size_t)mr_ * max_act_w * sizeof(float)));
  y_attn_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  y_ffn_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  y_extra_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  h_main_last_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  h_mtp_last_ = static_cast<float*>(arena_.alloc((size_t)mr_ * D_ * sizeof(float)));
  logits_ = static_cast<float*>(arena_.alloc((size_t)MAX_R * vocab_local_ * sizeof(float)));
  mtp_logits_ = static_cast<float*>(arena_.alloc((size_t)MAX_R * vocab_local_ * sizeof(float)));

  // DSA scratch (idx_scores_ chunked to IDX_CHUNK rows, mqa_part_ sized to MAX_R decode rows only!)
  idx_scores_ = static_cast<float*>(arena_.alloc((size_t)IDX_CHUNK * max_pos_ * sizeof(float)));
  topk_idx_ = static_cast<int*>(arena_.alloc((size_t)mr_ * idx_topk_ * sizeof(int)));
  constexpr int MAX_NSPLIT = 32;
  mqa_part_ = static_cast<float*>(arena_.alloc((size_t)MAX_R * H_dsa_loc_ * MAX_NSPLIT * HD_dsa_ * sizeof(float)));
  mqa_ml_ = static_cast<float2*>(arena_.alloc((size_t)MAX_R * H_dsa_loc_ * MAX_NSPLIT * sizeof(float2)));

  // MoE scratch (groups of <= 32 rows for high SM occupancy!)
  const int max_pairs = mr_ * TOPK_;
  const int max_groups = NE_ + max_pairs / 32 + 16;
  moe_logits_ = static_cast<float*>(arena_.alloc((size_t)mr_ * NE_ * sizeof(float)));
  moe_z_f32_ = static_cast<float*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(float)));
  moe_z_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)mr_ * LAT_ * sizeof(__nv_bfloat16)));
  moe_hpair_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)max_pairs * F_moe_loc_ * sizeof(__nv_bfloat16)));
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

  // Prefix snapshots (host pinned: GDP S + conv_st + last logits row + last hidden row)
  if (nsnap_ > 0) {
    snap_bytes_ = (gdp_S_sl_ + gdp_conv_sl_ + (size_t)vocab_local_ + (size_t)D_) * sizeof(float);
    VE_CUDA(cudaMallocHost(&snap_host_, (size_t)nsnap_ * snap_bytes_));
    snap_meta_.resize(nsnap_);
  }

  std::fprintf(stderr, "[nemochonk] D=%d blocks=%d (gdp=%d dsa=%d) H_gdp=%d H_dsa=%d NE=%d LAT=%d F_moe=%d "
                       "tp=%d/%d mtp=%d max_pos=%d arena=%.2f/%.2f GB\n",
               D_, n_blocks_, n_gdp_, n_dsa_, H_gdp_loc_ * tp_, H_dsa_loc_ * tp_, NE_, LAT_, F_moe_loc_ * tp_,
               rank_, tp_, (int)has_mtp_, max_pos_, arena_.used() / 1e9, arena_gb);
}

NemoChonk::~NemoChonk() {
  for (int r = 0; r <= GRAPH_MAX_R; r++) {
    if (dec_graph_[r]) cudaGraphExecDestroy(dec_graph_[r]);
    if (dec_graph_sparse_[r]) cudaGraphExecDestroy(dec_graph_sparse_[r]);
  }
  if (snap_host_) cudaFreeHost(snap_host_);
  if (pen_prm_) cudaFree(pen_prm_);
  if (cublas_) cublasDestroy(cublas_);
  if (st_) cudaStreamDestroy(st_);
}

// ---- Linear GEMMs ----
// For R <= 16 and K % 8 == 0: batch-invariant bf16_gemv_dec (100% bit-exact draft == serial, templated RR=1..8!).
// For R > 16: cuBLAS BF16 Tensor Core GEMM.
void NemoChonk::mm_bf16(const __nv_bfloat16* W, int N, int K, const __nv_bfloat16* x, int R, float* y) {
  if (R <= 8 && (K % 8 == 0)) {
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
    }
  }
  if (R <= 16 && (K % 8 == 0)) {
    nc::bf16_gemv_dec<<<(N + 3) / 4, 128, 0, st_>>>(W, N, K, x, R, y);
    return;
  }
  const float alpha = 1.f, beta = 0.f;
  check_cublas(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, R, K, &alpha,
                            W, CUDA_R_16BF, K, x, CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "mm_bf16");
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
  } else if (R <= MAX_R) {
    // Bit-identical to gemm_dec (same 4 split-K sets) so copy-verify R=9..16 matches serial R=1 bit-for-bit!
    static bool smem1_set = false;
    if (!smem1_set) {
      cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM);
      smem1_set = true;
    }
    dim3 g((R + 63) / 64, (m.n + 127) / 128);
    fp8::gemm_wide<<<g, 512, fp8::SMEM, st_>>>(m, xq_, xs_, R, y);
  } else {
    static bool smem_set = false;
    if (!smem_set) {
      cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2);
      smem_set = true;
    }
    dim3 g((R + 127) / 128, (m.n + 127) / 128);
    fp8::gemm_wide2<<<g, 256, fp8::SMEM2, st_>>>(m, xq_, xs_, R, y);
  }
}

void NemoChonk::allreduce(float* y, size_t n) {
  if (tp_ > 1) comm_->allreduce_bf16(y, n, st_);
}

// ---- GDP Mixer ----
void NemoChonk::run_gdp(const Block& b, int R, int pos0, bool commit,
                        const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  // 1. wqkvg -> buf_a_ [R, gdp_wqkvg_n_], wdb -> buf_b_ [R, 4*H_gdp_loc_]
  if (gdp_mxfp8_) mm_mx8(b.gdp_wqkvg_mx8, x_h, R, buf_a_);
  else mm_bf16(b.gdp_wqkvg_bf, gdp_wqkvg_n_, D_, x_bf, R, buf_a_);
  mm_bf16(b.gdp_wdb, 4 * H_gdp_loc_, D_, x_bf, R, buf_b_);

  // 2. Causal conv1d (k=4) + silu on mixed_qkv -> buf_c_ [R, gdp_conv_dim_]
  float* conv_st = gdp_conv_st_ + (size_t)slot_ * gdp_conv_sl_ + (size_t)b.gi * 3 * gdp_conv_dim_;
  float* conv_raw = commit ? nullptr : (gdp_conv_raw_ + (size_t)slot_ * gdp_raw_sl_ + (size_t)b.gi * MAX_R * gdp_conv_dim_);
  nc::gdp_conv1d_silu<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(
      buf_a_, gdp_wqkvg_n_, b.gdp_conv, gdp_conv_dim_, R, pos0, conv_st, conv_raw, buf_c_, commit);

  // 3. Prep q, k, v, g, beta + lazy-commit recurrence
  SlotState& ss = sh_[slot_];
  const int cur = ss.gdp_buf;
  const int prev = cur ^ 1;
  const int P = (pos0 == 0) ? 0 : ss.gdp_pending;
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
    // Prefill: store temporary q,k,v,g,beta inside y_extra_/buf_b_? Allocate dedicated offsets inside buf_b_?
    // Safe: buf_b_ is [MAX_ROWS * max_act_w] floats where max_act_w >= gdp_wqkvg_n_ > conv_dim + 4*H_gdp_loc_!
    // Put q, k, v, g, beta sequentially in buf_b_ AFTER wdb_out (or copy wdb into y_extra_ first!)
    VE_CUDA(cudaMemcpyAsync(y_extra_, buf_b_, (size_t)R * 4 * H_gdp_loc_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));
    q_dst = buf_b_;
    k_dst = q_dst + (size_t)R * H_gdp_loc_ * nc::GDP_DK;
    v_dst = k_dst + (size_t)R * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DK;
    g_dst = v_dst + (size_t)R * H_gdp_loc_ * nc::GDP_HH * nc::GDP_DV;
    beta_dst = g_dst + (size_t)R * H_gdp_loc_;
    fresh_tab = gdp_pf_tab_;
  }
  const float* wdb_src = (!commit && R <= MAX_R) ? buf_b_ : y_extra_;
  nc::gdp_prep_qk_gb<<<dim3(H_gdp_loc_, R), 128, 0, st_>>>(
      buf_c_, gdp_conv_dim_, H_gdp_loc_, wdb_src, b.gdp_A_log, b.gdp_dt_bias,
      decay_lb_, has_decay_lb_, q_dst, k_dst, v_dst, g_dst, beta_dst);
  nc::gdp_fill_table<<<(R + 63) / 64, 64, 0, st_>>>(fresh_tab, R, H_gdp_loc_, q_dst, k_dst, v_dst, g_dst, beta_dst);

  float* S = gdp_S_ + (size_t)slot_ * gdp_S_sl_ + (size_t)b.gi * H_gdp_loc_ * nc::GDP_DK * nc::GDP_DV;
  // Output o [R, H_gdp_loc * 64] into buf_c_ (conv output no longer needed)
  nc::gdp_recurrence<<<dim3(H_gdp_loc_, nc::GDP_SPLIT), 256, 0, st_>>>(
      S, pend_tab, P, fresh_tab, R, H_gdp_loc_, buf_c_, commit, pos0 == 0);

  // 4. RMSNormGated(norm_before_gate=False, activation="silu", group_size=64) -> act_bf_ / act_h_
  nc::gdp_o_norm_gated<<<dim3(H_gdp_loc_, R), 64, 0, st_>>>(
      buf_c_, buf_a_, gdp_wqkvg_n_, gdp_conv_dim_, b.gdp_o_norm, H_gdp_loc_, norm_eps_,
      gdp_mxfp8_ ? nullptr : act_bf_, gdp_mxfp8_ ? act_h_ : nullptr);

  // 5. wo -> y_out [R, D] + allreduce
  if (gdp_mxfp8_) mm_mx8(b.gdp_wo_mx8, act_h_, R, y_out);
  else mm_bf16(b.gdp_wo_bf, D_, H_gdp_loc_ * nc::GDP_DV, act_bf_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

// ---- DSA Sparse MQA Mixer ----
void NemoChonk::run_dsa(int di, const Mx8Matrix& wqkv, const Mx8Matrix& wo, const Mx8Matrix& idx_wqb,
                        const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
                        const float* idx_qn_w, const float* idx_qn_b, const float* idx_kn_w, const float* idx_kn_b,
                        int idx_heads, bool use_fp8_kv, int R, int pos0,
                        const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  const int wqkv_ld = (H_dsa_loc_ + 2) * HD_dsa_;
  // 1. wqkv -> buf_a_ [R, (H_dsa_loc + 2) * 256]
  mm_mx8(wqkv, x_h, R, buf_a_);

  // 2. Write K & V into cache
  uint8_t* kv_fp8 = use_fp8_kv ? (dsa_kv_fp8_ + (size_t)slot_ * dsa_kv_sl_ + (size_t)di * max_pos_ * nc::FP8_KV_ROW_BYTES) : nullptr;
  __nv_bfloat16* kv_bf = use_fp8_kv ? nullptr : (mtp_kv_bf16_ + (size_t)slot_ * mtp_kv_sl_);
  nc::dsa_kv_write<<<R, 256, 0, st_>>>(buf_a_, wqkv_ld, H_dsa_loc_ * HD_dsa_, pos0, kv_fp8, kv_bf, use_fp8_kv);

  // 3. Indexer K write (always update cache so long contexts > 2048 have every key!)
  uint8_t* idx_k = dsa_idx_k_ + (size_t)slot_ * dsa_idx_sl_ + (size_t)di * max_pos_ * nc::FP8_IDX_ROW_BYTES;
  mm_bf16(idx_wk, nc::IDX_HD, D_, x_bf, R, buf_b_);
  nc::dsa_idx_k_write<<<R, 128, 0, st_>>>(buf_b_, idx_kn_w, idx_kn_b, idx_eps_, pos0, idx_k);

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
            idx_k, idx_heads, pos0 + ro, rc, max_t, idx_scores_);
      } else {
        nc::dsa_idx_scores<<<dim3((max_t + 7) / 8, rc), 256, 0, st_>>>(
            buf_b_ + (size_t)ro * idx_heads * nc::IDX_HD, buf_c_ + (size_t)ro * idx_heads,
            idx_k, idx_heads, pos0 + ro, max_t, idx_scores_);
      }
      nc::dsa_topk_select<<<rc, 256, 0, st_>>>(idx_scores_, max_t, pos0 + ro, idx_topk_,
                                               topk_idx_ + (size_t)ro * idx_topk_);
    }
    topk_ptr = topk_idx_;
  }

  // 5. Sparse MQA attention -> act_h_ [R, H_dsa_loc * 256]
  // Prefill (R > MAX_R): fused 8-head shared-KV tiled kernel (8x less DRAM KV traffic, zero mqa_part_).
  // Decode/verify (R <= MAX_R): fixed 64-position split-K chunks (100% batch-invariant!).
  if (R > MAX_R && (H_dsa_loc_ % 8 == 0)) {
    nc::dsa_mqa_prefill<<<dim3(H_dsa_loc_ / 8, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, pos0, idx_topk_, topk_ptr, kv_fp8, kv_bf, use_fp8_kv, act_h_);
  } else {
    const int n_eff = std::min(pos0 + R, idx_topk_);
    const int nsplit = (R > MAX_R || n_eff <= 64) ? 1 : std::min(32, (n_eff + 63) / 64);
    nc::dsa_mqa_part<<<dim3(H_dsa_loc_, nsplit, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, pos0, idx_topk_, topk_ptr, kv_fp8, kv_bf, use_fp8_kv, mqa_part_, mqa_ml_);
    nc::dsa_mqa_combine<<<dim3(H_dsa_loc_, R), 256, 0, st_>>>(mqa_part_, mqa_ml_, H_dsa_loc_, nsplit, act_h_);
  }

  // 6. wo -> y_out [R, D] + allreduce
  mm_mx8(wo, act_h_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

// ---- Shortcut Latent MoE + Shared Expert ----
void NemoChonk::run_moe(const __nv_bfloat16* gate, const float* bias, const __nv_bfloat16* down, const float* rnorm,
                        const __nv_bfloat16* up, const Mx8Matrix& sh_w1, const Mx8Matrix& sh_w2,
                        const uint8_t* w1_c, const uint8_t* w1_s, const uint8_t* w2_c, const uint8_t* w2_s,
                        bool is_h3, int R, const __nv_bfloat16* ffn_bf, const __half* ffn_h, const __nv_bfloat16* sc_bf,
                        float* routed_out, float* shared_out) {
  (void)ffn_bf;
  // 1. Router logits [R, 512] + sigmoid_bias_topk -> pair_e_, pair_w_
  mm_bf16(gate, NE_, D_, sc_bf, R, moe_logits_);
  nc::nc_route_rows<<<R, 512, 0, st_>>>(moe_logits_, bias, NE_, TOPK_, routed_scale_, bias_on_logits_, pair_e_, pair_w_);
  const int npairs = R * TOPK_;
  const int grp_max = (R <= MAX_R) ? 16 : 32;
  const int max_g = std::min(npairs, NE_ + npairs / grp_max + 1);
  nc::nc_build_groups<<<1, 512, 0, st_>>>(pair_e_, npairs, NE_, grp_max, n_groups_, group_e_, group_off_, group_cnt_, pair_list_);

  // 2. Latent down_proj [R, LAT] (bf16)
  mm_bf16(down, LAT_, D_, sc_bf, R, moe_z_f32_);
  nc::cast_f32<<<((size_t)R * LAT_ + 255) / 256, 256, 0, st_>>>(moe_z_f32_, (size_t)R * LAT_, moe_z_bf_, nullptr);

  // 3. Routed experts: Multi-M-tile zero-split-K kernels:
  //    Decode (R <= 16):  BM = 64  (4 warps x 1 m16/warp, 8.4 KiB smem -> 4x fewer blocks & activation loads!)
  //    Prefill (R > 16):  BM = 256 (8 warps x 2 m16/warp, 16.9 KiB smem -> 16x fewer activation loads!)
  if (is_h3) {
    const size_t nb_z = (size_t)R * (LAT_ / 64);
    h3::fwht64_bf16<<<(unsigned)((nb_z + 3) / 4), 128, 0, st_>>>(moe_z_bf_, moe_z_bf_, nb_z);
    if (R <= 8) {
      h3::grouped_w1_relu2<8, 1, 4><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      const size_t nb_h = (size_t)npairs * (F_moe_loc_ / 64);
      h3::fwht64_bf16<<<(unsigned)((nb_h + 3) / 4), 128, 0, st_>>>(moe_hpair_, moe_hpair_, nb_h);
      h3::grouped_w2<8, 1, 4><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    } else if (R <= 16) {
      h3::grouped_w1_relu2<16, 1, 4><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      const size_t nb_h = (size_t)npairs * (F_moe_loc_ / 64);
      h3::fwht64_bf16<<<(unsigned)((nb_h + 3) / 4), 128, 0, st_>>>(moe_hpair_, moe_hpair_, nb_h);
      h3::grouped_w2<16, 1, 4><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    } else {
      h3::grouped_w1_relu2<32, 2, 8><<<dim3(F_moe_loc_ / 256, max_g), 256, 0, st_>>>(
          w1_c, w1_s, w1_h3_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
      const size_t nb_h = (size_t)npairs * (F_moe_loc_ / 64);
      h3::fwht64_bf16<<<(unsigned)((nb_h + 3) / 4), 128, 0, st_>>>(moe_hpair_, moe_hpair_, nb_h);
      h3::grouped_w2<32, 2, 8><<<dim3(LAT_ / 256, max_g), 256, 0, st_>>>(
          w2_c, w2_s, w2_h3_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
          pair_w_, moe_hpair_, moe_ypair_);
    }
  } else if (R <= 8) {
    mx4::grouped_w1_relu2<8, 1, 4><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
        w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
    mx4::grouped_w2<8, 1, 4><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
        w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        pair_w_, moe_hpair_, moe_ypair_);
  } else if (R <= 16) {
    mx4::grouped_w1_relu2<16, 1, 4><<<dim3(F_moe_loc_ / 64, max_g), 128, 0, st_>>>(
        w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
    mx4::grouped_w2<16, 1, 4><<<dim3(LAT_ / 64, max_g), 128, 0, st_>>>(
        w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        pair_w_, moe_hpair_, moe_ypair_);
  } else {
    mx4::grouped_w1_relu2<32, 2, 8><<<dim3(F_moe_loc_ / 256, max_g), 256, 0, st_>>>(
        w1_c, w1_s, w1_cs_, w1_ss_, F_moe_loc_, LAT_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        TOPK_, moe_z_bf_, moe_hpair_, clamp_scale_);
    mx4::grouped_w2<32, 2, 8><<<dim3(LAT_ / 256, max_g), 256, 0, st_>>>(
        w2_c, w2_s, w2_cs_, w2_ss_, LAT_, F_moe_loc_, n_groups_, group_e_, group_off_, group_cnt_, pair_list_,
        pair_w_, moe_hpair_, moe_ypair_);
  }
  mx4::reduce_pairs<<<dim3((LAT_ + 255) / 256, R), 256, 0, st_>>>(moe_ypair_, LAT_, TOPK_, moe_routed_);
  allreduce(moe_routed_, (size_t)R * LAT_);

  // 4. routed_expert_norm -> up_proj (replicated -> routed_out [R, D])
  nc::rms_norm_rows<<<R, 256, 0, st_>>>(moe_routed_, rnorm, LAT_, norm_eps_, moe_z_bf_, nullptr);
  mm_bf16(up, D_, LAT_, moe_z_bf_, R, routed_out);

  // 5. Shared expert (MXFP8 sh_w1 -> clamped ReLU^2 -> MXFP8 sh_w2 -> allreduce -> shared_out [R, D])
  mm_mx8(sh_w1, ffn_h, R, buf_a_);
  nc::clamped_relu2_f16<<<((size_t)R * F_moe_loc_ + 255) / 256, 256, 0, st_>>>(
      buf_a_, (size_t)R * F_moe_loc_, clamp_scale_, act_h_, nullptr);
  mm_mx8(sh_w2, act_h_, R, shared_out);
  allreduce(shared_out, (size_t)R * D_);
}

// ---- CUDA-Graph-Capturable Decode Step (R <= GRAPH_MAX_R, pos0 > 0, pos0 + R <= idx_topk_) ----
void NemoChonk::run_gdp_graph(const Block& b, int R, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  if (gdp_mxfp8_) mm_mx8(b.gdp_wqkvg_mx8, x_h, R, buf_a_);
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

  if (gdp_mxfp8_) mm_mx8(b.gdp_wo_mx8, act_h_, R, y_out);
  else mm_bf16(b.gdp_wo_bf, D_, H_gdp_loc_ * nc::GDP_DV, act_bf_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

void NemoChonk::run_dsa_graph(const Block& b, int R, bool sparse, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out) {
  const int wqkv_ld = (H_dsa_loc_ + 2) * HD_dsa_;
  mm_mx8(b.dsa_wqkv, x_h, R, buf_a_);
  nc::dsa_kv_write_ctl<<<R, 256, 0, st_>>>(buf_a_, wqkv_ld, H_dsa_loc_ * HD_dsa_, ctl_dev_, b.di, max_pos_,
                                           dsa_kv_fp8_, dsa_kv_sl_);
  mm_bf16(b.dsa_idx_wk, nc::IDX_HD, D_, x_bf, R, buf_b_);
  nc::dsa_idx_k_write_ctl<<<R, 128, 0, st_>>>(buf_b_, b.dsa_idx_kn_w, b.dsa_idx_kn_b, idx_eps_, ctl_dev_, b.di,
                                              max_pos_, dsa_idx_k_, dsa_idx_sl_);
  constexpr int NS = 32;
  if (sparse) {
    nc::layer_norm_rows<<<R, 256, 0, st_>>>(x_bf, b.dsa_idx_qn_w, b.dsa_idx_qn_b, D_, idx_eps_, act_h_, nullptr);
    mm_mx8(b.dsa_idx_wqb, act_h_, R, buf_b_);
    mm_bf16(b.dsa_idx_wproj, idx_heads_, D_, x_bf, R, buf_c_);
    auto launch_idx = [&](auto tag) {
      constexpr int RR = decltype(tag)::value;
      nc::dsa_idx_scores_ctl_multi<RR><<<128, 256, 0, st_>>>(
          buf_b_, buf_c_, dsa_idx_k_, dsa_idx_sl_, b.di, max_pos_, idx_heads_, ctl_dev_, idx_scores_);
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
    nc::dsa_topk_select_ctl<<<R, 256, 0, st_>>>(idx_scores_, R, ctl_dev_, idx_topk_, topk_idx_);
    nc::dsa_mqa_part_sparse_ctl<<<dim3(H_dsa_loc_, NS, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, ctl_dev_, b.di, max_pos_, idx_topk_, topk_idx_,
        dsa_kv_fp8_, dsa_kv_sl_, mqa_part_, mqa_ml_);
  } else {
    nc::dsa_mqa_part_ctl<<<dim3(H_dsa_loc_, NS, R), 256, 0, st_>>>(
        buf_a_, wqkv_ld, H_dsa_loc_, ctl_dev_, b.di, max_pos_, dsa_kv_fp8_, dsa_kv_sl_, mqa_part_, mqa_ml_);
  }
  nc::dsa_mqa_combine<<<dim3(H_dsa_loc_, R), 256, 0, st_>>>(mqa_part_, mqa_ml_, H_dsa_loc_, NS, act_h_);
  mm_mx8(b.dsa_wo, act_h_, R, y_out);
  allreduce(y_out, (size_t)R * D_);
}

void NemoChonk::device_step_graph(int R, bool sparse) {
  nc::embed_wide<<<R, 256, 0, st_>>>(embed_, tok_dev_, D_, streams_);
  const bool round_bf = !residual_fp32_;
  for (int i = 0; i < n_blocks_; i++) {
    const Block& b = blocks_[i];
    if (b.ffn_kind == 2) {
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.sc_r, b.sc_norm, D_, norm_eps_, round_bf, sc_bf_, nullptr);
    }
    nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.attn_r, b.attn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
    if (b.is_gdp) run_gdp_graph(b, R, x_bf_, x_h_, y_attn_);
    else run_dsa_graph(b, R, sparse, x_bf_, x_h_, y_attn_);
    nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
        streams_, y_attn_, nullptr, b.attn_w, b.attn_ret, max_forget_, D_, round_bf);

    if (b.ffn_kind == 1) {
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
      mm_mx8(b.dense_w1, x_h_, R, buf_a_);
      nc::clamped_relu2_f16<<<((size_t)R * F_dense_loc_ + 255) / 256, 256, 0, st_>>>(
          buf_a_, (size_t)R * F_dense_loc_, clamp_scale_, act_h_, nullptr);
      mm_mx8(b.dense_w2, act_h_, R, y_ffn_);
      allreduce(y_ffn_, (size_t)R * D_);
      nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
          streams_, y_ffn_, nullptr, b.ffn_w, b.ffn_ret, max_forget_, D_, round_bf);
    } else if (b.ffn_kind == 2) {
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
      run_moe(b.moe_gate, b.moe_bias, b.moe_down, b.moe_rnorm, b.moe_up, b.moe_sh_w1, b.moe_sh_w2,
              b.moe_w1_c, b.moe_w1_s, b.moe_w2_c, b.moe_w2_s, b.moe_h3, R, x_bf_, x_h_, sc_bf_, y_ffn_, y_extra_);
      nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
          streams_, y_ffn_, y_extra_, b.ffn_w, b.ffn_ret, max_forget_, D_, round_bf);
    }
  }
  nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, readout_, final_norm_, D_, norm_eps_, round_bf,
                                         head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, h_main_last_);
  if (head_mxfp8_) mm_mx8(head_mx8_, x_h_, R, logits_);
  else mm_bf16(head_, vocab_local_, D_, x_bf_, R, logits_);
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
    accept_local(ss.cur_R);
  }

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
  if (use_graphs_ && !trace_ && !nc_prof && dsa_fp8_kv_ && R <= GRAPH_MAX_R) {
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
    return logits_;
  }

  nc::embed_wide<<<R, 256, 0, st_>>>(embed_, tok_dev_, D_, streams_);

  const bool round_bf = !residual_fp32_;
  for (int i = 0; i < n_blocks_; i++) {
    const Block& b = blocks_[i];
    // 1. Shortcut MoE read BEFORE attention writes
    mark0();
    if (b.ffn_kind == 2) {
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.sc_r, b.sc_norm, D_, norm_eps_, round_bf, sc_bf_, nullptr);
    }
    // 2. Mixer read + run + write
    nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.attn_r, b.attn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
    mark1(t_misc);
    mark0();
    if (b.is_gdp) {
      run_gdp(b, R, pos0, commit, x_bf_, x_h_, y_attn_);
      mark1(t_gdp);
    } else {
      run_dsa(b.di, b.dsa_wqkv, b.dsa_wo, b.dsa_idx_wqb, b.dsa_idx_wk, b.dsa_idx_wproj,
              b.dsa_idx_qn_w, b.dsa_idx_qn_b, b.dsa_idx_kn_w, b.dsa_idx_kn_b,
              idx_heads_, dsa_fp8_kv_, R, pos0, x_bf_, x_h_, y_attn_);
      mark1(t_dsa);
    }
    mark0();
    nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
        streams_, y_attn_, nullptr, b.attn_w, b.attn_ret, max_forget_, D_, round_bf);
    mark1(t_misc);

    // 3. FFN / MoE read + run + write
    if (b.ffn_kind == 1) {
      mark0();
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, nullptr, x_h_);
      mm_mx8(b.dense_w1, x_h_, R, buf_a_);
      nc::clamped_relu2_f16<<<((size_t)R * F_dense_loc_ + 255) / 256, 256, 0, st_>>>(
          buf_a_, (size_t)R * F_dense_loc_, clamp_scale_, act_h_, nullptr);
      mm_mx8(b.dense_w2, act_h_, R, y_ffn_);
      allreduce(y_ffn_, (size_t)R * D_);
      nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
          streams_, y_ffn_, nullptr, b.ffn_w, b.ffn_ret, max_forget_, D_, round_bf);
      mark1(t_dense);
    } else if (b.ffn_kind == 2) {
      mark0();
      nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, b.ffn_r, b.ffn_norm, D_, norm_eps_, round_bf, x_bf_, x_h_);
      run_moe(b.moe_gate, b.moe_bias, b.moe_down, b.moe_rnorm, b.moe_up, b.moe_sh_w1, b.moe_sh_w2,
              b.moe_w1_c, b.moe_w1_s, b.moe_w2_c, b.moe_w2_s, b.moe_h3, R, x_bf_, x_h_, sc_bf_, y_ffn_, y_extra_);
      nc::wide_write<<<dim3((D_ + 255) / 256, R), 256, 0, st_>>>(
          streams_, y_ffn_, y_extra_, b.ffn_w, b.ffn_ret, max_forget_, D_, round_bf);
      mark1(t_moe);
    }

    if (trace_ && rank_ == 0) {
      std::vector<float> st_h(nc::NUM_STREAMS * D_);
      VE_CUDA(cudaMemcpyAsync(st_h.data(), streams_ + (size_t)(R - 1) * nc::NUM_STREAMS * D_,
                              st_h.size() * sizeof(float), cudaMemcpyDeviceToHost, st_));
      VE_CUDA(cudaStreamSynchronize(st_));
      auto norm = [&](int s) {
        double ss = 0.0;
        for (int d = 0; d < D_; d++) ss += (double)st_h[s * D_ + d] * st_h[s * D_ + d];
        return std::sqrt(ss);
      };
      std::printf("  block %2d (%s+%s): s0_norm=%.4f s1_norm=%.4f s2_norm=%.4f\n",
                  i, b.is_gdp ? "gdp" : "dsa", b.ffn_kind == 0 ? "none" : (b.ffn_kind == 1 ? "dense" : "moe"),
                  norm(0), norm(1), norm(2));
    }
  }

  // Final wide-residual readout + RMSNorm -> h_main_last_ [R, D] (fp32) & x_bf_ / x_h_ [R, D]
  nc::wide_read_norm<<<R, 256, 0, st_>>>(streams_, readout_, final_norm_, D_, norm_eps_, round_bf,
                                         head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, h_main_last_);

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
  return logits_;
}

const float* NemoChonk::step(const std::vector<int>& tokens, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens, pos0);
  return step_local(tokens, pos0);
}

void NemoChonk::accept_local(int n) {
  SlotState& ss = sh_[slot_];
  if (!ss.needs_accept) return;  // prefill already committed or already accepted
  VE_CHECK(n >= 0 && n <= ss.cur_R, "NemoChonk::accept(%d) > cur_R(%d)", n, ss.cur_R);
  // Advance conv_state by n accepted tokens for every GDP layer
  if (n > 0) {
    for (int gi = 0; gi < n_gdp_; gi++) {
      float* conv_st = gdp_conv_st_ + (size_t)slot_ * gdp_conv_sl_ + (size_t)gi * 3 * gdp_conv_dim_;
      const float* conv_raw = gdp_conv_raw_ + (size_t)slot_ * gdp_raw_sl_ + (size_t)gi * MAX_R * gdp_conv_dim_;
      nc::gdp_conv_commit<<<(gdp_conv_dim_ + 255) / 256, 256, 0, st_>>>(conv_st, conv_raw, gdp_conv_dim_, n);
    }
  }
  ss.gdp_pending = n;
  ss.gdp_buf ^= 1;
  ss.end = ss.pos0 + n;
  ss.needs_accept = false;
}

void NemoChonk::accept(int n) {
  if (leader()) send_cmd(CMD_ACCEPT, {}, 0, n);
  accept_local(n);
}

// Multi-sequence step: runs each segment sequentially into its slot (keeps logits packed [sum_r][vocab_local])
const float* NemoChonk::step_multi(const std::vector<SeqRows>& segs) {
  VE_CHECK(segs.size() >= 1, "step_multi: empty");
  if (segs.size() == 1) {
    select_slot(segs[0].slot);
    return step(segs[0].tokens, segs[0].pos0);
  }
  // Multi-slot decode: run each segment in turn and pack its logits rows sequentially
  int total_r = 0;
  for (const auto& sg : segs) total_r += (int)sg.tokens.size();
  VE_CHECK(total_r <= MAX_R, "step_multi: total_r=%d > MAX_R=%d", total_r, MAX_R);
  int off = 0;
  for (const auto& sg : segs) {
    select_slot(sg.slot);
    const int r = (int)sg.tokens.size();
    step(sg.tokens, sg.pos0);
    if (off > 0) {
      VE_CUDA(cudaMemcpyAsync(mtp_logits_ + (size_t)off * vocab_local_, logits_,
                              (size_t)r * vocab_local_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));
    } else {
      VE_CUDA(cudaMemcpyAsync(mtp_logits_, logits_, (size_t)r * vocab_local_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));
    }
    off += r;
  }
  VE_CUDA(cudaMemcpyAsync(logits_, mtp_logits_, (size_t)total_r * vocab_local_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));
  logits_rows_ = total_r;
  return logits_;
}

void NemoChonk::accept_multi(const std::vector<int>& n) {
  if (n.size() == 1) accept(n[0]);
}

void NemoChonk::select_slot(int s) {
  VE_CHECK(s >= 0 && s < nslots_, "select_slot(%d)", s);
  if (leader() && s != slot_) send_cmd(CMD_SLOT, {}, 0, s);
  slot_ = s;
}

void NemoChonk::reset_local() {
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
  VE_CUDA(cudaMemcpyAsync(tok_dev_, tokens.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));

  const float* h_src = (src_main ? h_main_last_ : h_mtp_last_) + (size_t)h_row0 * D_;
  nc::mtp_input_prep<<<R, 256, 0, st_>>>(embed_, tok_dev_, h_src, mtp_.norm_e, mtp_.norm_h, D_, norm_eps_, tp_, rank_, x_h_);
  // mtp.linear: [D, 2D/tp] -> buf_a_ [R, D] + allreduce
  mm_mx8(mtp_.linear, x_h_, R, h_mtp_last_);
  allreduce(h_mtp_last_, (size_t)R * D_);

  // Single residual stream decoder layer (DSA + MoE)
  // Shortcut MoE reads pre-attention residual if mtp_shortcut_ (Nano: true, Flash: false)
  if (mtp_shortcut_) {
    nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.sc_norm, D_, norm_eps_, sc_bf_, nullptr);
  }
  nc::rms_norm_rows<<<R, 256, 0, st_>>>(h_mtp_last_, mtp_.attn_norm, D_, norm_eps_, x_bf_, x_h_);
  run_dsa(n_dsa_, mtp_.dsa_wqkv, mtp_.dsa_wo, mtp_.dsa_idx_wqb, mtp_.dsa_idx_wk, mtp_.dsa_idx_wproj,
          mtp_.dsa_idx_qn_w, mtp_.dsa_idx_qn_b, mtp_.dsa_idx_kn_w, mtp_.dsa_idx_kn_b,
          mtp_idx_heads_, false /* fp8_kv_cache=false on MTP */, R, pos0, x_bf_, x_h_, y_attn_);

  // residual += y_attn; ffn_in = RMSNorm(residual, ffn_norm)
  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_attn_, mtp_.ffn_norm, D_, norm_eps_, x_bf_, x_h_);
  const __nv_bfloat16* moe_in_bf = mtp_shortcut_ ? sc_bf_ : x_bf_;
  run_moe(mtp_.moe_gate, mtp_.moe_bias, mtp_.moe_down, mtp_.moe_rnorm, mtp_.moe_up, mtp_.moe_sh_w1, mtp_.moe_sh_w2,
          mtp_.moe_w1_c, mtp_.moe_w1_s, mtp_.moe_w2_c, mtp_.moe_w2_s, mtp_.moe_h3, R, x_bf_, x_h_, moe_in_bf, y_ffn_, y_extra_);
  nc::add_f32<<<((size_t)R * D_ + 255) / 256, 256, 0, st_>>>(y_ffn_, y_extra_, (size_t)R * D_);

  // Final MTP residual add + mtp.norm -> buf_a_ (normed hidden for depth 2/3) & x_bf_ / x_h_ (for lm_head)
  nc::single_add_rms<<<R, 256, 0, st_>>>(h_mtp_last_, y_ffn_, mtp_.norm, D_, norm_eps_,
                                         head_mxfp8_ ? nullptr : x_bf_, head_mxfp8_ ? x_h_ : nullptr, buf_a_);
  VE_CUDA(cudaMemcpyAsync(h_mtp_last_, buf_a_, (size_t)R * D_ * sizeof(float), cudaMemcpyDeviceToDevice, st_));

  // Compute logits for last row -> mtp_logits_ [1, vocab_local]
  if (head_mxfp8_) mm_mx8(head_mx8_, x_h_ + (size_t)(R - 1) * D_, 1, mtp_logits_);
  else mm_bf16(head_, vocab_local_, D_, x_bf_ + (size_t)(R - 1) * D_, 1, mtp_logits_);
  mtp_last_pos_ = pos0 + R;

  // Compute confidence (top-1 probability) + draft token
  float* stats_loc = pick_val_;
  float* stats_rem = pick_val_ + 4;
  ops::softmax_stats<<<1, 1024, 0, st_>>>(mtp_logits_, vocab_local_, stats_loc);
  if (tp_ > 1) comm_->exchange(stats_loc, stats_rem, 2, st_);
  float st_h[4] = {};
  VE_CUDA(cudaMemcpyAsync(st_h, stats_loc, 8, cudaMemcpyDeviceToHost, st_));
  if (tp_ > 1) VE_CUDA(cudaMemcpyAsync(st_h + 2, stats_rem, 8, cudaMemcpyDeviceToHost, st_));

  int out_tok = 0;
  if (draw && draw->temp > 0.f) {
    VE_CUDA(cudaMemcpyAsync(rs_dev_, draw, sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(mtp_logits_, 1, mtp_last_pos_, draw->temp, draw->top_k, draw->top_p, draw->seed, &out_tok, rs_dev_);
  } else {
    pick(mtp_logits_, 1, mtp_last_pos_, 0.f, 0, 1.f, 0, &out_tok, nullptr);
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
  pick(mtp_logits_, 1, pos, temperature, top_k, top_p, seed, &tok, nullptr);
  return tok;
}

void NemoChonk::mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) {
  drafts.resize(segs.size());
  confs.resize(segs.size());
  for (size_t i = 0; i < segs.size(); i++) {
    select_slot(segs[i].slot);
    drafts[i] = mtp_run(segs[i].tokens, segs[i].pos0, segs[i].src_main, segs[i].h_row0, nullptr);
    confs[i] = mtp_conf_;
  }
}

// ---- Picking / Sampling / Masking / Penalties / Logprobs ----
void NemoChonk::pick(const float* logits, int R, int pos0, float temperature, int top_k, float top_p,
                     unsigned long long seed, int* out_host, const ops::RowSample* rs_dev) {
  std::vector<int> pos_h(R);
  for (int r = 0; r < R; r++) pos_h[r] = pos0 + r;
  VE_CUDA(cudaMemcpyAsync(pos_dev_, pos_h.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice, st_));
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
  pick(logits_, R, last_pos0_, 0.f, 0, 1.f, 0, out, nullptr);
}

void NemoChonk::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  pick(logits_, R, last_pos0_, temperature, top_k, top_p, seed, out, nullptr);
}

void NemoChonk::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (leader()) {
    std::vector<int> msg(rs.size() * sizeof(ops::RowSample) / 4);
    std::memcpy(msg.data(), rs.data(), rs.size() * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, msg, 0, R);
  }
  VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), (size_t)R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
  pick(logits_, R, last_pos0_, 1.f, 0, 1.f, 0, out, rs_dev_);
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
    else if (c.op == CMD_ACCEPT) accept_local(c.a);
    else if (c.op == CMD_RESET) reset_local();
    else if (c.op == CMD_SLOT) slot_ = c.a;
    else if (c.op == CMD_ARGMAX) { std::vector<int> tmp(c.a); pick(logits_, c.a, last_pos0_, 0.f, 0, 1.f, 0, tmp.data()); }
    else if (c.op == CMD_SAMPLE) { std::vector<int> tmp(c.a); pick(logits_, c.a, last_pos0_, c.temp, c.top_k, c.top_p, c.seed, tmp.data()); }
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
      pick(mtp_logits_, 1, c.pos0, c.temp, c.top_k, c.top_p, c.seed, &tmp);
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
  }
}

}  // namespace ve
