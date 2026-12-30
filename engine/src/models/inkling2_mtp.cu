// Inkling-2-Mini 8-Token MTP Block Drafter (DSpark / DFlare: 3 dense layers + Markov RNN-hidden head).
// Exact architecture matching mtp.safetensors & llama.cpp Inkling2DSparkModel:
//   - Target taps: visits [5, 23, 41, 48] -> softmax(fuse_weight) [4, 4] -> per-layer dflare_norm -> k_proj_ctx / v_proj_ctx
//   - Layers 0, 2: SWA (window 1024, ring 2048); Layer 1: Full attention (max_pos)
//   - Block of 8 tokens: [anchor (embed_norm(embed[tok])), mask_embed x 7] non-causal attention + SwiGLU(9216)
//   - Markov RNN head: base_logits = unembed @ cur[1..7] once, then 7 sequential rank-256 GRU-like steps with
//     pre-folded markov_w2 = unembed @ hidden_out.weight ([200064, 256]) + softcap(30) + calibrated top-1 prob.
//   - Supports MXFP8 dense projections (halves draft traffic to ~1.0 GB), CUDA-graph capture of the entire
//     block_draft(), fused block_verify(), and batched block_verify_multi().
#include "models/inkling2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/check.h"
#include "kernels/f16w_gemm.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/inkling2_ops.cuh"
#include "kernels/ops.cuh"

namespace ve {

static void* mtp_dalloc(Arena& a, size_t bytes) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemset(p, 0, bytes));
  return p;
}

void Inkling2::mtp_init() {
  mtp_fuse_alpha_ = vb_.dev<float>("mtp.fuse_alpha");
  mtp_mask_embed_ = vb_.dev<float>("mtp.mask_embed");
  mtp_norm_ = vb_.dev<float>("mtp.norm");
  mtp_mk_dflare_norm_ = vb_.dev<float>("mtp.markov.dflare_norm");
  mtp_mk_w1_ = vb_.dev<__nv_bfloat16>("mtp.markov.w1");
  const int mtp_kind = (fp4_mode_ >= 1) ? DENSE_FP4 : (fp8_mode_ != 0 ? DENSE_MX8 : DENSE_F16);
  const int mk_kind = (fp4_mode_ >= 1) ? DENSE_FP4 : ((fp8_mode_ == 1 || fp8_mode_ == 3) ? DENSE_MX8 : DENSE_F16);
  mtp_mk_rnn_ = pack_dense("mtp.markov.rnn_proj.w", 3 * ink2::MTP_MRANK, 2 * ink2::MTP_MRANK + 2 * ink2::D, mk_kind);
  mtp_mk_rnn_b_ = vb_.dev<float>("mtp.markov.rnn_proj.b");
  mtp_mk_w2_ = pack_dense("mtp.markov.w2.w", padded_vocab_, ink2::MTP_MRANK, mk_kind);
  mtp_mk_w2_b_ = vb_.dev<float>("mtp.markov.w2.b");

  int swa_i = 0;
  for (int ml = 0; ml < ink2::MTP_LAYERS; ml++) {
    MtpLayer& L = mtp_layers_[ml];
    const std::string p = "mtp.L." + std::to_string(ml) + ".";
    L.is_swa = (ml == 0 || ml == 2);
    L.kv_idx = L.is_swa ? swa_i++ : 0;
    L.dflare_norm = vb_.dev<float>(p + "dflare_norm");
    L.in_norm = vb_.dev<float>(p + "in_norm");
    L.post_norm = vb_.dev<float>(p + "post_norm");
    L.q_norm = vb_.dev<float>(p + "q_norm");
    L.k_norm = vb_.dev<float>(p + "k_norm");
    L.k_norm_ctx = vb_.dev<float>(p + "k_norm_ctx");
    L.qkv = pack_dense(p + "qkv.weight", ink2::NH * ink2::HD + 2 * ink2::NKV * ink2::HD, ink2::D, mtp_kind);
    L.kv_ctx = pack_dense(p + "kv_ctx.weight", 2 * ink2::NKV * ink2::HD, ink2::D, mtp_kind);
    L.o = pack_dense(p + "o.weight", ink2::D, ink2::NH * ink2::HD, mtp_kind);
    L.gate_up = pack_dense(p + "gate_up.weight", 2 * ink2::MTP_INTER, ink2::D, mtp_kind);
    L.down = pack_dense(p + "down.weight", ink2::D, ink2::MTP_INTER, mtp_kind);
  }

  // RoPE inverse frequencies (theta = 1e6, HD = 128 -> 64 pairs)
  float inv[ink2::HD / 2];
  for (int j = 0; j < ink2::HD / 2; j++) {
    inv[j] = (float)(1.0 / std::pow((double)ink2::MTP_ROPE_THETA, 2.0 * j / (double)ink2::HD));
  }
  mtp_rope_inv_freq_ = static_cast<float*>(mtp_dalloc(arena_, sizeof inv));
  VE_CUDA(cudaMemcpy(mtp_rope_inv_freq_, inv, sizeof inv, cudaMemcpyHostToDevice));

  // MTP KV caches: 2 SWA layers (ring=2048) + 1 Full layer (max_pos_)
  const int nal = nslots_ + 1;
  const size_t swa_bytes = (size_t)2 * nal * swa_kv_sl_ * sizeof(__half);
  const size_t full_bytes = (size_t)1 * nal * full_kv_sl_ * sizeof(__half);
  mtp_swa_kc_ = static_cast<__half*>(mtp_dalloc(arena_, swa_bytes));
  mtp_swa_vc_ = static_cast<__half*>(mtp_dalloc(arena_, swa_bytes));
  mtp_full_kc_ = static_cast<__half*>(mtp_dalloc(arena_, full_bytes));
  mtp_full_vc_ = static_cast<__half*>(mtp_dalloc(arena_, full_bytes));

  // Scratch (scaled by mtp_max_b_ = min(nslots_, 8) for batched C8 block_draft_multi!)
  mtp_max_b_ = std::min(std::max(1, nslots_), 8);
  const size_t mb = (size_t)mtp_max_b_;
  mtp_taps_ = static_cast<float*>(mtp_dalloc(arena_, (size_t)4 * mr_ * ink2::D * 4));
  mtp_frnn_ = static_cast<float*>(mtp_dalloc(arena_, (size_t)nal * ink2::D * 4));
  mtp_ctx_kv_ = static_cast<float*>(mtp_dalloc(arena_, (size_t)mr_ * 2 * ink2::NKV * ink2::HD * 4));
  mtp_h_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::D * 4));
  mtp_qkv_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * (ink2::NH * ink2::HD + 2 * ink2::NKV * ink2::HD) * 4));
  mtp_q_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::NH * ink2::HD * 4));
  mtp_k_blk_ = static_cast<__half*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::NKV * ink2::HD * 2));
  mtp_v_blk_ = static_cast<__half*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::NKV * ink2::HD * 2));
  mtp_gu_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * 2 * ink2::MTP_INTER * 4));
  mtp_swi_ = static_cast<__half*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::MTP_INTER * 2));
  mtp_cur_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::D * 4));
  mtp_cur16_ = static_cast<__half*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * ink2::D * 2));
  mtp_base_logits_ = static_cast<float*>(mtp_dalloc(arena_, mb * (ink2::MTP_BLOCK - 1) * padded_vocab_ * 4));
  mtp_bias_logits_ = static_cast<float*>(mtp_dalloc(arena_, mb * padded_vocab_ * 4));
  mtp_col_logits_ = static_cast<float*>(mtp_dalloc(arena_, mb * padded_vocab_ * 4));
  mtp_rnn_state_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_MRANK * 4));
  mtp_joint_in_ = static_cast<__half*>(mtp_dalloc(arena_, mb * (2 * ink2::MTP_MRANK + 2 * ink2::D) * 2));
  mtp_joint_out_ = static_cast<float*>(mtp_dalloc(arena_, mb * 3 * ink2::MTP_MRANK * 4));
  mtp_m16_ = static_cast<__half*>(mtp_dalloc(arena_, mb * ink2::MTP_MRANK * 2));
  mtp_prev_tok_ = static_cast<int*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * 4));
  mtp_conf_dev_ = static_cast<float*>(mtp_dalloc(arena_, mb * ink2::MTP_BLOCK * 4));
  mtp_args_dev_ = static_cast<int*>(mtp_dalloc(arena_, mb * 4 * 4));

  VE_CUDA(cudaFuncSetAttribute(ink2::mtp_block_attn_part<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::mtp_block_attn_part<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::mtp_block_attn_part_b<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(ink2::mtp_block_attn_part_b<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ink2::ATT_SMEM));
  std::fprintf(stderr, "[inkling2] 8-token MTP block drafter enabled (3 layers + Markov RNN-hidden, dense=%s, max_batch=%d)\n",
               fp4_mode_ >= 1 ? "nvfp4" : (use_fp8_dense_ ? "mxfp8" : "f16w"), mtp_max_b_);
}

template <int R>
static void mtp_gemm_fixed(int kind, const __half* fw, float fo, int fn, int fk, const Mx8Matrix& mw, const Fp4Matrix& fp4,
                           const __half* x, uint8_t* xq8, uint8_t* xs8, float* y, cudaStream_t st) {
  if (kind == 2) {
    fp4_gemm_dense<R><<<fp4.n / 16, FP4_THREADS, fp4_smem<R>(), st>>>(fp4, x, y);
    return;
  }
  if (kind == 0) {
    if constexpr (R == 1) {
      if (fn <= 1024) ink2::f16w_gemm_direct_m16<1><<<fn / 16, 32, 0, st>>>(fw, fn, fk, x, y, fo);
      else f16w::gemm_direct<1><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo);
    } else {
      f16w::gemm_direct<R><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo);
    }
    return;
  }
  const size_t nel = (size_t)R * mw.k;
  fp8::quant_mx8<<<(nel / 32 + 255) / 256, 256, 0, st>>>(x, nel, xq8, xs8);
  fp8::gemm_dec<R><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y);
}

static void mtp_gemm_dyn(int kind, const __half* fw, float fo, int fn, int fk, const Mx8Matrix& mw, const Fp4Matrix& fp4,
                         const __half* x, int R, uint8_t* xq8, uint8_t* xs8, float* y, cudaStream_t st) {
  if (kind == 2) {
    switch (R) {
      case 1: fp4_gemm_dense<1><<<fp4.n / 16, FP4_THREADS, fp4_smem<1>(), st>>>(fp4, x, y); return;
      case 2: fp4_gemm_dense<2><<<fp4.n / 16, FP4_THREADS, fp4_smem<2>(), st>>>(fp4, x, y); return;
      case 3: fp4_gemm_dense<3><<<fp4.n / 16, FP4_THREADS, fp4_smem<3>(), st>>>(fp4, x, y); return;
      case 4: fp4_gemm_dense<4><<<fp4.n / 16, FP4_THREADS, fp4_smem<4>(), st>>>(fp4, x, y); return;
      case 5: fp4_gemm_dense<5><<<fp4.n / 16, FP4_THREADS, fp4_smem<5>(), st>>>(fp4, x, y); return;
      case 6: fp4_gemm_dense<6><<<fp4.n / 16, FP4_THREADS, fp4_smem<6>(), st>>>(fp4, x, y); return;
      case 7: fp4_gemm_dense<7><<<fp4.n / 16, FP4_THREADS, fp4_smem<7>(), st>>>(fp4, x, y); return;
      case 8: fp4_gemm_dense<8><<<fp4.n / 16, FP4_THREADS, fp4_smem<8>(), st>>>(fp4, x, y); return;
      default:
        fp4_gemm_wide<<<dim3((R + 63) / 64, (fp4.n + WIDE_ROWS - 1) / WIDE_ROWS), WIDE_WARPS * 32, WIDE_SMEM, st>>>(
            fp4, x, R, y);
        return;
    }
  }
  if (kind == 0) {
    switch (R) {
      case 1: f16w::gemm_direct<1><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 2: f16w::gemm_direct<2><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 3: f16w::gemm_direct<3><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 4: f16w::gemm_direct<4><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 5: f16w::gemm_direct<5><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 6: f16w::gemm_direct<6><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 7: f16w::gemm_direct<7><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      case 8: f16w::gemm_direct<8><<<fn / 64, 128, 0, st>>>(fw, fn, fk, x, y, fo); return;
      default:
        f16w::gemm_tile2<64, false><<<dim3((R + f16w::T2_ROWS - 1) / f16w::T2_ROWS, fn / 64), 256, f16w::T2_SMEM, st>>>(
            fw, fn, fk, x, R, y, fo);
        return;
    }
  }
  const size_t nel = (size_t)R * mw.k;
  fp8::quant_mx8<<<(nel / 32 + 255) / 256, 256, 0, st>>>(x, nel, xq8, xs8);
  switch (R) {
    case 1: fp8::gemm_dec<1><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 2: fp8::gemm_dec<2><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 3: fp8::gemm_dec<3><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 4: fp8::gemm_dec<4><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 5: fp8::gemm_dec<5><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 6: fp8::gemm_dec<6><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 7: fp8::gemm_dec<7><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    case 8: fp8::gemm_dec<8><<<mw.n / 16, 128, 0, st>>>(mw, xq8, xs8, y); return;
    default:
      fp8::gemm_wide<<<dim3((R + 63) / 64, (mw.n + 127) / 128), 512, fp8::SMEM, st>>>(mw, xq8, xs8, R, y);
      return;
  }
}

void Inkling2::mtp_absorb_range(int sl, int pos0, int n, int tap_row0) {
  if (!has_mtp_ || n <= 0) return;
  const size_t tap_stride = (size_t)mr_ * ink2::D;
  const int nal = nslots_ + 1;
  const float* tap_base = mtp_taps_ + (size_t)tap_row0 * ink2::D;

  // Update f_rnn[sl] from the last absorbed position (row n - 1) using fuse_alpha[3]
  ink2::mtp_mix_norm<<<1, 256, 0, st_>>>(tap_base + (size_t)(n - 1) * ink2::D, tap_stride,
                                         mtp_fuse_alpha_ + 3 * 4, mtp_mk_dflare_norm_,
                                         mtp_frnn_ + (size_t)sl * ink2::D, nullptr);

  // Inject K_ctx / V_ctx into each MTP layer's KV cache for rows 0..n-1 at positions pos0..pos0+n-1
  for (int ml = 0; ml < ink2::MTP_LAYERS; ml++) {
    const MtpLayer& L = mtp_layers_[ml];
    ink2::mtp_mix_norm<<<n, 256, 0, st_>>>(tap_base, tap_stride, mtp_fuse_alpha_ + ml * 4, L.dflare_norm, nullptr, x16_);
    mtp_gemm_dyn(L.kv_ctx.kind, L.kv_ctx.f16.w, L.kv_ctx.f16.oscale, L.kv_ctx.f16.n, L.kv_ctx.f16.k, L.kv_ctx.mx8,
                 L.kv_ctx.fp4, x16_, n, xq8_, xs8_, mtp_ctx_kv_, st_);
    if (L.is_swa) {
      __half* kc = mtp_swa_kc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      __half* vc = mtp_swa_vc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      ink2::mtp_ctx_kv_store<true><<<dim3(ink2::NKV, n), ink2::HD, 0, st_>>>(
          mtp_ctx_kv_, L.k_norm_ctx, mtp_rope_inv_freq_, pos0, sl, kc, vc, swa_kv_sl_);
    } else {
      ink2::mtp_ctx_kv_store<false><<<dim3(ink2::NKV, n), ink2::HD, 0, st_>>>(
          mtp_ctx_kv_, L.k_norm_ctx, mtp_rope_inv_freq_, pos0, sl, mtp_full_kc_, mtp_full_vc_, full_kv_sl_);
    }
  }
}

void Inkling2::block_absorb(int n) {
  if (!has_mtp_) return;
  if (n < 0) {
    if (mtp_absorbed_last_) return;
    n = last_step_R_;
  }
  if (n <= 0) return;
  mtp_absorb_range(slot_, last_step_pos0_, n, 0);
  mtp_absorbed_last_ = true;
}

void Inkling2::mtp_draft_kernels() {
  constexpr int B = ink2::MTP_BLOCK;  // 8
  const int nal = nslots_ + 1;

  // 1. Initialize 8-token block + prev_tok[0]=tok + zero rnn_state (all device-side from mtp_args_dev_)
  ink2::mtp_init_block<<<B, 256, 0, st_>>>(embed_, embed_norm_, mtp_mask_embed_, mtp_args_dev_, mtp_h_, mtp_prev_tok_,
                                           mtp_rnn_state_);

  // 2. Run 3 dense MTP transformer layers (non-causal over block + absorbed context [win_lo, pos))
  for (int ml = 0; ml < ink2::MTP_LAYERS; ml++) {
    const MtpLayer& L = mtp_layers_[ml];
    ink2::rms_norm_f16<<<B, 256, 0, st_>>>(mtp_h_, L.in_norm, x16_);
    mtp_gemm_fixed<B>(L.qkv.kind, L.qkv.f16.w, L.qkv.f16.oscale, L.qkv.f16.n, L.qkv.f16.k, L.qkv.mx8, L.qkv.fp4, x16_, xq8_,
                      xs8_, mtp_qkv_, st_);
    ink2::mtp_prep_block_qkv<<<dim3(ink2::NH + ink2::NKV, B), ink2::HD, 0, st_>>>(
        mtp_qkv_, L.q_norm, L.k_norm, mtp_rope_inv_freq_, mtp_args_dev_, mtp_q_, mtp_k_blk_, mtp_v_blk_);
    if (L.is_swa) {
      __half* kc = mtp_swa_kc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      __half* vc = mtp_swa_vc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      constexpr int NS = 1;
      ink2::mtp_block_attn_part<true><<<dim3(NS, ink2::NKV), 256, ink2::ATT_SMEM, st_>>>(
          mtp_q_, kc, vc, swa_kv_sl_, mtp_k_blk_, mtp_v_blk_, mtp_args_dev_, att_part_);
      ink2::mtp_block_attn_combine<<<dim3(ink2::NH, B), ink2::HD, 0, st_>>>(att_part_, NS, att_h16_);
    } else {
      constexpr int NS = 4;  // fixed split count for CUDA graph validity across all context lengths
      ink2::mtp_block_attn_part<false><<<dim3(NS, ink2::NKV), 256, ink2::ATT_SMEM, st_>>>(
          mtp_q_, mtp_full_kc_, mtp_full_vc_, full_kv_sl_, mtp_k_blk_, mtp_v_blk_, mtp_args_dev_, att_part_);
      ink2::mtp_block_attn_combine<<<dim3(ink2::NH, B), ink2::HD, 0, st_>>>(att_part_, NS, att_h16_);
    }
    mtp_gemm_fixed<B>(L.o.kind, L.o.f16.w, L.o.f16.oscale, L.o.f16.n, L.o.f16.k, L.o.mx8, L.o.fp4, att_h16_, xq8_, xs8_,
                      ao_raw_, st_);
    ink2::add_f32<<<(B * ink2::D + 255) / 256, 256, 0, st_>>>(mtp_h_, ao_raw_, mtp_h_, (size_t)B * ink2::D);

    ink2::rms_norm_f16<<<B, 256, 0, st_>>>(mtp_h_, L.post_norm, x16_);
    mtp_gemm_fixed<B>(L.gate_up.kind, L.gate_up.f16.w, L.gate_up.f16.oscale, L.gate_up.f16.n, L.gate_up.f16.k,
                      L.gate_up.mx8, L.gate_up.fp4, x16_, xq8_, xs8_, mtp_gu_, st_);
    ink2::mtp_swiglu_f16<<<dim3(ink2::MTP_INTER / 256, B), 256, 0, st_>>>(mtp_gu_, mtp_swi_);
    mtp_gemm_fixed<B>(L.down.kind, L.down.f16.w, L.down.f16.oscale, L.down.f16.n, L.down.f16.k, L.down.mx8, L.down.fp4, mtp_swi_,
                      xq8_, xs8_, ao_raw_, st_);
    ink2::add_f32<<<(B * ink2::D + 255) / 256, 256, 0, st_>>>(mtp_h_, ao_raw_, mtp_h_, (size_t)B * ink2::D);
  }

  // 3. Final norm + ONE unembed GEMM over rows 1..7 -> mtp_base_logits_ [7, PADDED_VOCAB]
  ink2::rms_norm_f32_f16<<<B, 256, 0, st_>>>(mtp_h_, mtp_norm_, mtp_cur_, mtp_cur16_);
  mtp_gemm_fixed<B - 1>(unembed_.kind, unembed_.f16.w, unembed_.f16.oscale, unembed_.f16.n, unembed_.f16.k,
                        unembed_.mx8, unembed_.fp4, mtp_cur16_ + ink2::D, xq8_, xs8_, mtp_base_logits_, st_);

  // 4. Markov RNN head: 7 sequential steps (zero host syncs inside loop!)
  for (int i = 1; i < B; i++) {
    ink2::mtp_markov_prep<<<20, 256, 0, st_>>>(mtp_rnn_state_, mtp_mk_w1_, mtp_prev_tok_ + (i - 1),
                                               mtp_cur_ + (size_t)i * ink2::D, mtp_frnn_, mtp_args_dev_, mtp_joint_in_);
    mtp_gemm_fixed<1>(mtp_mk_rnn_.kind, mtp_mk_rnn_.f16.w, mtp_mk_rnn_.f16.oscale, mtp_mk_rnn_.f16.n,
                      mtp_mk_rnn_.f16.k, mtp_mk_rnn_.mx8, mtp_mk_rnn_.fp4, mtp_joint_in_, xq8_, xs8_, mtp_joint_out_, st_);
    ink2::mtp_markov_update<<<1, ink2::MTP_MRANK, 0, st_>>>(mtp_joint_out_, mtp_mk_rnn_b_, mtp_rnn_state_, mtp_m16_);
    mtp_gemm_fixed<1>(mtp_mk_w2_.kind, mtp_mk_w2_.f16.w, mtp_mk_w2_.f16.oscale, mtp_mk_w2_.f16.n, mtp_mk_w2_.f16.k,
                      mtp_mk_w2_.mx8, mtp_mk_w2_.fp4, mtp_m16_, xq8_, xs8_, mtp_bias_logits_, st_);
    ink2::mtp_combine_logits<<<(padded_vocab_ + 255) / 256, 256, 0, st_>>>(
        mtp_base_logits_ + (size_t)(i - 1) * padded_vocab_, mtp_bias_logits_, mtp_mk_w2_b_, mtp_col_logits_);
    ink2::mtp_argmax_prob<<<1, 1024, 0, st_>>>(mtp_col_logits_, mtp_prev_tok_ + i, mtp_conf_dev_ + (i - 1));
  }
}

int Inkling2::block_draft(int tok, int pos, int* out, float* conf) {
  if (!has_mtp_) return 0;
  constexpr int B = ink2::MTP_BLOCK;  // 8
  const int args[3] = {tok, pos, slot_};
  VE_CUDA(cudaMemcpyAsync(mtp_args_dev_, args, sizeof args, cudaMemcpyHostToDevice, st_));
  if (!use_graphs_) {
    mtp_draft_kernels();
  } else {
    if (!mtp_draft_graph_) {
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      mtp_draft_kernels();
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&mtp_draft_graph_, g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(mtp_draft_graph_, st_));
  }
  VE_CUDA(cudaMemcpyAsync(out, mtp_prev_tok_ + 1, (B - 1) * 4, cudaMemcpyDeviceToHost, st_));
  if (conf) {
    VE_CUDA(cudaMemcpyAsync(conf, mtp_conf_dev_, (B - 1) * 4, cudaMemcpyDeviceToHost, st_));
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  return B - 1;
}

int Inkling2::block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                           const ops::RowSample* rs) {
  if (!has_mtp_) return -1;
  const int R = (int)rows.size();
  VE_CHECK(R >= 1 && R <= logits_rows_, "inkling2 block_verify(%d): logits_rows=%d", R, logits_rows_);
  if (rs && rs->temp > 0.f) {
    sample_all(R, rs->temp, rs->top_k, rs->top_p, rs->seed, picks);
  } else {
    argmax_all(R, picks);
  }
  int a = 0;
  while (a + 1 < R && picks[a] == rows[a + 1]) a++;
  accept(1 + a);
  block_absorb(1 + a);
  if (drafts && nd) {
    const int bonus_pos = pos + 1 + a;
    if (bonus_pos < max_pos_) {
      *nd = block_draft(picks[a], bonus_pos, drafts, conf);
    } else {
      *nd = 0;
    }
  }
  return a;
}

void Inkling2::mtp_draft_multi(int nseg, const int* toks, const int* pos, const int* slots, int* out, float* conf) {
  if (nseg <= 0) return;
  if (nseg == 1) {
    const int saved = slot_;
    slot_ = slots[0];
    block_draft(toks[0], pos[0], out, conf);
    slot_ = saved;
    return;
  }
  constexpr int B = ink2::MTP_BLOCK;  // 8
  constexpr int ND = B - 1;           // 7
  const int nal = nslots_ + 1;
  const int Rtot = nseg * B;

  int h_args[8 * 3];
  for (int b = 0; b < nseg; b++) {
    h_args[b * 3 + 0] = toks[b];
    h_args[b * 3 + 1] = pos[b];
    h_args[b * 3 + 2] = slots[b];
  }
  VE_CUDA(cudaMemcpyAsync(mtp_args_dev_, h_args, (size_t)nseg * 3 * 4, cudaMemcpyHostToDevice, st_));

  // 1. Initialize nseg x 8-token blocks + prev_tok[b,0] + zero rnn_state[b]
  ink2::mtp_init_block_b<<<dim3(B, nseg), 256, 0, st_>>>(embed_, embed_norm_, mtp_mask_embed_, mtp_args_dev_, mtp_h_,
                                                         mtp_prev_tok_, mtp_rnn_state_);

  // 2. Run 3 dense MTP transformer layers ONCE across all nseg*8 rows (shares 100% of weight reads!)
  for (int ml = 0; ml < ink2::MTP_LAYERS; ml++) {
    const MtpLayer& L = mtp_layers_[ml];
    ink2::rms_norm_f16<<<Rtot, 256, 0, st_>>>(mtp_h_, L.in_norm, x16_);
    mtp_gemm_dyn(L.qkv.kind, L.qkv.f16.w, L.qkv.f16.oscale, L.qkv.f16.n, L.qkv.f16.k, L.qkv.mx8, L.qkv.fp4, x16_, Rtot,
                 xq8_, xs8_, mtp_qkv_, st_);
    ink2::mtp_prep_block_qkv_b<<<dim3(ink2::NH + ink2::NKV, B, nseg), ink2::HD, 0, st_>>>(
        mtp_qkv_, L.q_norm, L.k_norm, mtp_rope_inv_freq_, mtp_args_dev_, mtp_q_, mtp_k_blk_, mtp_v_blk_);
    if (L.is_swa) {
      __half* kc = mtp_swa_kc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      __half* vc = mtp_swa_vc_ + (size_t)L.kv_idx * nal * swa_kv_sl_;
      constexpr int NS = 1;
      ink2::mtp_block_attn_part_b<true><<<dim3(NS, ink2::NKV, nseg), 256, ink2::ATT_SMEM, st_>>>(
          mtp_q_, kc, vc, swa_kv_sl_, mtp_k_blk_, mtp_v_blk_, mtp_args_dev_, att_part_);
      ink2::mtp_block_attn_combine<<<dim3(ink2::NH, Rtot), ink2::HD, 0, st_>>>(att_part_, NS, att_h16_);
    } else {
      constexpr int NS = 4;
      ink2::mtp_block_attn_part_b<false><<<dim3(NS, ink2::NKV, nseg), 256, ink2::ATT_SMEM, st_>>>(
          mtp_q_, mtp_full_kc_, mtp_full_vc_, full_kv_sl_, mtp_k_blk_, mtp_v_blk_, mtp_args_dev_, att_part_);
      ink2::mtp_block_attn_combine<<<dim3(ink2::NH, Rtot), ink2::HD, 0, st_>>>(att_part_, NS, att_h16_);
    }
    mtp_gemm_dyn(L.o.kind, L.o.f16.w, L.o.f16.oscale, L.o.f16.n, L.o.f16.k, L.o.mx8, L.o.fp4, att_h16_, Rtot, xq8_,
                 xs8_, ao_raw_, st_);
    ink2::add_f32<<<((size_t)Rtot * ink2::D + 255) / 256, 256, 0, st_>>>(mtp_h_, ao_raw_, mtp_h_,
                                                                         (size_t)Rtot * ink2::D);

    ink2::rms_norm_f16<<<Rtot, 256, 0, st_>>>(mtp_h_, L.post_norm, x16_);
    mtp_gemm_dyn(L.gate_up.kind, L.gate_up.f16.w, L.gate_up.f16.oscale, L.gate_up.f16.n, L.gate_up.f16.k,
                 L.gate_up.mx8, L.gate_up.fp4, x16_, Rtot, xq8_, xs8_, mtp_gu_, st_);
    ink2::mtp_swiglu_f16<<<dim3(ink2::MTP_INTER / 256, Rtot), 256, 0, st_>>>(mtp_gu_, mtp_swi_);
    mtp_gemm_dyn(L.down.kind, L.down.f16.w, L.down.f16.oscale, L.down.f16.n, L.down.f16.k, L.down.mx8, L.down.fp4,
                 mtp_swi_, Rtot, xq8_, xs8_, ao_raw_, st_);
    ink2::add_f32<<<((size_t)Rtot * ink2::D + 255) / 256, 256, 0, st_>>>(mtp_h_, ao_raw_, mtp_h_,
                                                                         (size_t)Rtot * ink2::D);
  }

  // 3. Final norm + ONE batched unembed GEMM over all nseg*7 rows!
  ink2::rms_norm_f32_f16<<<Rtot, 256, 0, st_>>>(mtp_h_, mtp_norm_, mtp_cur_, mtp_cur16_);
  ink2::mtp_pack_unembed_in<<<dim3(ink2::D / 256, nseg * ND), 256, 0, st_>>>(mtp_cur16_, x16_);
  mtp_gemm_dyn(unembed_.kind, unembed_.f16.w, unembed_.f16.oscale, unembed_.f16.n, unembed_.f16.k, unembed_.mx8,
               unembed_.fp4, x16_, nseg * ND, xq8_, xs8_, mtp_base_logits_, st_);

  // 4. Batched Markov RNN head: 7 steps, each step runs ALL nseg slots in ONE GEMM!
  for (int i = 1; i < B; i++) {
    ink2::mtp_markov_prep_b<<<dim3(20, nseg), 256, 0, st_>>>(mtp_rnn_state_, mtp_mk_w1_, mtp_prev_tok_, mtp_cur_,
                                                             mtp_frnn_, mtp_args_dev_, i, mtp_joint_in_);
    mtp_gemm_dyn(mtp_mk_rnn_.kind, mtp_mk_rnn_.f16.w, mtp_mk_rnn_.f16.oscale, mtp_mk_rnn_.f16.n, mtp_mk_rnn_.f16.k,
                 mtp_mk_rnn_.mx8, mtp_mk_rnn_.fp4, mtp_joint_in_, nseg, xq8_, xs8_, mtp_joint_out_, st_);
    ink2::mtp_markov_update_b<<<nseg, ink2::MTP_MRANK, 0, st_>>>(mtp_joint_out_, mtp_mk_rnn_b_, mtp_rnn_state_,
                                                                 mtp_m16_);
    mtp_gemm_dyn(mtp_mk_w2_.kind, mtp_mk_w2_.f16.w, mtp_mk_w2_.f16.oscale, mtp_mk_w2_.f16.n, mtp_mk_w2_.f16.k,
                 mtp_mk_w2_.mx8, mtp_mk_w2_.fp4, mtp_m16_, nseg, xq8_, xs8_, mtp_bias_logits_, st_);
    ink2::mtp_combine_logits_b<<<dim3((padded_vocab_ + 255) / 256, nseg), 256, 0, st_>>>(
        mtp_base_logits_, mtp_bias_logits_, mtp_mk_w2_b_, i, mtp_col_logits_);
    ink2::mtp_argmax_prob_b<<<nseg, 1024, 0, st_>>>(mtp_col_logits_, i, mtp_prev_tok_, mtp_conf_dev_);
  }

  // Single host sync for all nseg slots!
  int h_toks[8 * B];
  VE_CUDA(cudaMemcpyAsync(h_toks, mtp_prev_tok_, (size_t)nseg * B * 4, cudaMemcpyDeviceToHost, st_));
  if (conf) {
    VE_CUDA(cudaMemcpyAsync(conf, mtp_conf_dev_, (size_t)nseg * ND * 4, cudaMemcpyDeviceToHost, st_));
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int b = 0; b < nseg; b++) {
    for (int k = 0; k < ND; k++) out[b * ND + k] = h_toks[b * B + 1 + k];
  }
}

bool Inkling2::block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts,
                                  float* conf, const std::vector<ops::RowSample>* rs) {
  if (!has_mtp_) return false;
  const int nseg = (int)segs.size();
  int R = 0;
  for (const auto& s : segs) R += (int)s.tokens.size();
  VE_CHECK(R >= 1 && R <= logits_rows_, "inkling2 block_verify_multi(%d): logits_rows=%d", R, logits_rows_);
  if (rs) {
    sample_rows_multi(R, *rs, picks);
  } else {
    argmax_all(R, picks);
  }
  acc.resize(nseg);
  std::vector<int> acc_n(nseg);
  int off = 0;
  for (int i = 0; i < nseg; i++) {
    const int len = (int)segs[i].tokens.size();
    int a = 0;
    while (a + 1 < len && picks[off + a] == segs[i].tokens[a + 1]) a++;
    acc[i] = a;
    acc_n[i] = 1 + a;
    off += len;
  }
  accept_multi(acc_n);

  // Absorb all segments' accepted rows into MTP KV cache (no host syncs)
  constexpr int ND = ink2::MTP_BLOCK - 1;
  std::vector<int> act_idx, act_tok, act_pos, act_slot;
  act_idx.reserve(nseg);
  act_tok.reserve(nseg);
  act_pos.reserve(nseg);
  act_slot.reserve(nseg);
  off = 0;
  for (int i = 0; i < nseg; i++) {
    const int sl = segs[i].slot;
    const int len = (int)segs[i].tokens.size();
    mtp_absorb_range(sl, segs[i].pos0, 1 + acc[i], off);
    const int bonus_pos = segs[i].pos0 + 1 + acc[i];
    if (bonus_pos < max_pos_) {
      act_idx.push_back(i);
      act_tok.push_back(picks[off + acc[i]]);
      act_pos.push_back(bonus_pos);
      act_slot.push_back(sl);
    }
    off += len;
  }

  // Batched MTP drafting across all active slots in chunks of mtp_max_b_ (up to 8 slots in ONE pass!)
  const int nact = (int)act_idx.size();
  std::vector<int> tmp_out(std::min(nact, mtp_max_b_) * ND);
  std::vector<float> tmp_cf(std::min(nact, mtp_max_b_) * ND);
  for (int base = 0; base < nact; base += mtp_max_b_) {
    const int nb = std::min(mtp_max_b_, nact - base);
    mtp_draft_multi(nb, act_tok.data() + base, act_pos.data() + base, act_slot.data() + base, tmp_out.data(),
                    conf ? tmp_cf.data() : nullptr);
    for (int k = 0; k < nb; k++) {
      const int orig = act_idx[base + k];
      std::copy_n(tmp_out.data() + k * ND, ND, drafts + orig * ND);
      if (conf) std::copy_n(tmp_cf.data() + k * ND, ND, conf + orig * ND);
    }
  }
  return true;
}

}  // namespace ve
