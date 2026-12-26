#pragma once
// Modular Slipstream Model SDK (Fase 5.1): reusable building blocks for Day-0 frontier model bringup.
//
// Every new model (Gemma 4/5, Llama 5, Qwen 4.5, DeepSeek V5, GLM-6) composes these tested blocks
// instead of duplicating 3,000+ lines of boilerplate — automatically inheriting:
//   * Unified paged KV-pool + NVMe prefix cache (KvPoolAdapter)
//   * Optional FP8 / INT4 compressed KV (kernels/kv_quant.cuh)
//   * Mixed NVFP4 / MXFP8 / EXL3 (2, 2.5, 3, 3.5, 4 bpw) MoE & dense linear execution
//   * 0-ms runtime steering (kernels/steer.cuh) & 0-ms hot-swap LoRA (blocks/lora.cuh)
//   * Telemetry decode_bytes accounting & CUDA-graph-safe dispatch
#include <cstdint>
#include <string>
#include <vector>

#include "core/kv_pages.h"

namespace ve::blocks {

enum class WeightFmt : uint8_t {
  BF16 = 0,
  MXFP8 = 1,
  NVFP4 = 2,
  EXL3_K2 = 3,
  EXL3_K25 = 4,
  EXL3_K3 = 5,
  EXL3_K35 = 6,
  EXL3_K4 = 7,
};

enum class KvFmt : uint8_t {
  BF16 = 0,
  FP8_E4M3 = 1,   // 2x KV capacity & bandwidth savings (kernels/kv_quant.cuh)
  INT4_G32 = 2,   // ~3.56x KV capacity & bandwidth savings (kernels/kv_quant.cuh)
};

// Declarative model geometry used to auto-compute decode_bytes(), KV page budgets, and TP splits.
struct ModelSpec {
  std::string model_type;
  int layers = 0;
  int hidden_dim = 0;
  int vocab_size = 0;
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int moe_experts = 0;          // 0 = dense model
  int moe_topk = 0;
  int moe_inter_dim = 0;
  int dense_inter_dim = 0;
  int tp_world = 1;             // 1, 2, or 4 DGX Sparks
  WeightFmt dense_fmt = WeightFmt::NVFP4;
  WeightFmt expert_fmt = WeightFmt::EXL3_K3;
  KvFmt kv_fmt = KvFmt::BF16;

  static double bytes_per_weight(WeightFmt f) {
    switch (f) {
      case WeightFmt::BF16:     return 2.0;
      case WeightFmt::MXFP8:    return 1.03125;
      case WeightFmt::NVFP4:    return 0.5625;
      case WeightFmt::EXL3_K2:  return 0.25;
      case WeightFmt::EXL3_K25: return 0.3125;
      case WeightFmt::EXL3_K3:  return 0.375;
      case WeightFmt::EXL3_K35: return 0.4375;
      case WeightFmt::EXL3_K4:  return 0.50;
    }
    return 1.0;
  }

  static double kv_bytes_per_elem(KvFmt f) {
    switch (f) {
      case KvFmt::BF16:     return 2.0;
      case KvFmt::FP8_E4M3: return 1.02;
      case KvFmt::INT4_G32: return 0.5625;
    }
    return 2.0;
  }

  // Estimated DRAM bytes read per R=1 decode step on THIS rank (for Telemetry::eff_gb_s)
  size_t estimate_decode_bytes() const {
    const double tp = (double)std::max(1, tp_world);
    const double attn_p = (double)layers * hidden_dim * ((num_q_heads + 2 * num_kv_heads) * head_dim + num_q_heads * head_dim);
    const double ffn_p = moe_experts > 0
        ? (double)layers * moe_topk * 3.0 * hidden_dim * moe_inter_dim
        : (double)layers * 3.0 * hidden_dim * dense_inter_dim;
    const double head_p = (double)vocab_size * hidden_dim;
    const double bytes = (attn_p * bytes_per_weight(dense_fmt) +
                          ffn_p * bytes_per_weight(moe_experts > 0 ? expert_fmt : dense_fmt) +
                          head_p * bytes_per_weight(dense_fmt)) / tp;
    return (size_t)bytes;
  }

  // KV cache bytes per token across all layers on THIS rank
  size_t kv_bytes_per_token() const {
    const double tp = (double)std::max(1, tp_world);
    return (size_t)((double)layers * 2.0 * num_kv_heads * head_dim * kv_bytes_per_elem(kv_fmt) / tp);
  }
};

// Reusable host-side KvPages adapter wrapping pool-mode CoW prefix sharing for any Model subclass.
struct KvPoolAdapter {
  ve::KvPages kv;
  int page_pos = 512;

  void init(int num_pages, int slots, int pos_per_page = 512, bool pool_mode = true) {
    page_pos = pos_per_page;
    kv.init(num_pages, slots, pos_per_page);
    kv.pool = pool_mode;
  }

  int resident_tokens(int slot) const { return kv.ext(slot); }
};

}  // namespace ve::blocks
