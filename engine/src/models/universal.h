#pragma once
// Universal Transformer / MoE Specification & DGX Spark Resource Planner (Fase 12).
// Parses standard Hugging Face `config.json` for Llama 3/4, Qwen 2.5/3, Gemma 2/3, Mistral,
// Mixtral, Phi, and standard MoE architectures into ve::blocks::ModelSpec, and automatically
// computes optimal DGX Spark (64 GB, 128 GB, 2x128 GB, 4x128 GB) budgets:
//   * Optimal weight format (NVFP4 / EXL3 2.5-3.5 bpw)
//   * Optimal KV format (BF16 / FP8 E4M3 / INT4 group-32) + max_context
//   * Hot/Cold NVMe MoE ExpertCache residency when total weights exceed Unified Memory
//   * Expert Parallelism (EP2/EP4) vs Tensor Parallelism (TP1/TP2/TP4) partitioning
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

#include "blocks/model_sdk.h"
#include "core/json.h"
#include "runtime/model.h"

namespace ve {
class Comm;
class Arena;
class Loader;
class VBin;
}  // namespace ve

namespace ve::models {

// Universal standard Transformer / MoE GPU runner (Llama 3/4, Qwen 2.5/3, Gemma 2/3, Mistral, Mixtral, Phi).
// Composes Slipstream's Blackwell sm_121a kernels (RMSNorm, RoPE, GQA + optional FP8 KV, SwiGLU,
// 0-ms .vlora hot-swap, and GpuExpertCache for >RAM MoE models).
class UniversalModel : public Model {
 public:
  UniversalModel(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  ~UniversalModel() override;

  const float* step(const std::vector<int>& tokens, int pos0) override;
  void accept(int n) override;
  int max_rows() const override { return 64; }
  int slots() const override { return 1; }
  int slot() const override { return 0; }
  void select_slot(int) override {}
  const float* step_multi(const std::vector<SeqRows>& segs) override {
    return segs.empty() ? nullptr : step(segs[0].tokens, segs[0].pos0);
  }
  void accept_multi(const std::vector<int>& n) override {
    if (!n.empty()) accept(n[0]);
  }
  int logits_rows() const override { return last_r_; }
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override {
    if (rs.empty() || rs[0].temp <= 0.f) argmax_all(R, out);
    else sample_all(R, rs[0].temp, rs[0].top_k, rs[0].top_p, rs[0].seed, out);
  }
  void serve_follower() override {}
  void stop_follower() override {}
  void reset() override;
  int vocab() const override { return spec_.vocab_size; }
  int max_pos() const override { return max_pos_; }
  size_t decode_bytes() const override { return spec_.estimate_decode_bytes(); }
  bool has_mtp() const override { return false; }
  int mtp_run(const std::vector<int>&, int, bool, int = 0, const ops::RowSample* = nullptr) override { return -1; }
  float mtp_conf() const override { return 0.f; }
  void mtp_run_multi(const std::vector<MtpSeg>&, std::vector<int>&, std::vector<float>&) override {}
  const blocks::ModelSpec& spec() const { return spec_; }

 private:
  struct Impl;
  blocks::ModelSpec spec_;
  int max_pos_ = 4096;
  int last_r_ = 1;
  std::unique_ptr<Impl> impl_;
};

struct SparkPlan {
  blocks::ModelSpec spec;
  int max_context = 32768;
  bool use_nvme_expert_cache = false;
  int hot_experts_per_layer = 0;     // resident in LPDDR5x Unified Memory
  int cold_experts_per_layer = 0;    // streamed from NVMe via ExpertCache
  double est_weights_gb = 0.0;
  double est_kv_gb = 0.0;
  double est_decode_gb_step = 0.0;
};

// Parse standard Hugging Face config.json (supports nested `text_config` for VLM checkpoints).
inline blocks::ModelSpec parse_hf_config(const Json& root, int tp_world = 1) {
  const Json& c = (root.has("text_config") && root["text_config"].type == Json::Object) ? root["text_config"] : root;
  auto gi = [&](const char* k, int dflt) -> int {
    return (c.has(k) && c[k].type == Json::Number) ? (int)c[k].num : dflt;
  };
  blocks::ModelSpec s;
  s.model_type = (c.has("model_type") && c["model_type"].type == Json::String) ? c["model_type"].str : "llama";
  s.layers = gi("num_hidden_layers", 32);
  s.hidden_dim = gi("hidden_size", 4096);
  s.vocab_size = gi("vocab_size", 128256);
  s.num_q_heads = gi("num_attention_heads", 32);
  s.num_kv_heads = gi("num_key_value_heads", s.num_q_heads);
  s.head_dim = gi("head_dim", s.num_q_heads > 0 ? s.hidden_dim / s.num_q_heads : 128);
  s.dense_inter_dim = gi("intermediate_size", s.hidden_dim * 4);
  s.moe_experts = gi("num_local_experts", gi("num_experts", gi("n_routed_experts", 0)));
  s.moe_topk = gi("num_experts_per_tok", gi("num_experts_per_token", s.moe_experts > 0 ? 2 : 0));
  s.moe_inter_dim = gi("moe_intermediate_size", s.dense_inter_dim);
  s.tp_world = std::max(1, tp_world);
  s.dense_fmt = blocks::WeightFmt::NVFP4;
  s.expert_fmt = blocks::WeightFmt::EXL3_K3;
  s.kv_fmt = blocks::KvFmt::FP8_E4M3;
  return s;
}

// Compute optimal DGX Spark deployment plan (supports 1x 64 GB, 1x 128 GB, 2x 128 GB, 4x 128 GB).
inline SparkPlan plan_spark_deployment(blocks::ModelSpec spec, double node_total_gb, int tp_world = 1,
                                       int desired_ctx = 65536) {
  SparkPlan p;
  spec.tp_world = std::max(1, tp_world);
  const double reserve_gb = node_total_gb <= 72.0 ? 5.0 : 8.0;
  const double usable_node_gb = std::max(8.0, node_total_gb - reserve_gb);
  const double cluster_usable_gb = usable_node_gb * spec.tp_world;

  // Estimate dense + attention + head footprint vs routed experts footprint
  const double attn_p = (double)spec.layers * spec.hidden_dim *
                        ((spec.num_q_heads + 2 * spec.num_kv_heads) * spec.head_dim + spec.num_q_heads * spec.head_dim);
  const double head_p = 2.0 * (double)spec.vocab_size * spec.hidden_dim;
  const double dense_ffn_p = spec.moe_experts > 0 ? 0.0 : (double)spec.layers * 3.0 * spec.hidden_dim * spec.dense_inter_dim;
  const double dense_bytes = (attn_p + dense_ffn_p + head_p) * blocks::ModelSpec::bytes_per_weight(spec.dense_fmt);

  const double one_expert_bytes = spec.moe_experts > 0
      ? 3.0 * (double)spec.hidden_dim * spec.moe_inter_dim * blocks::ModelSpec::bytes_per_weight(spec.expert_fmt)
      : 0.0;
  const double all_experts_bytes = one_expert_bytes * (double)spec.moe_experts * spec.layers;
  const double total_w_gb = (dense_bytes + all_experts_bytes) / 1e9;

  // Auto-select KV compression for tight unified memory (64 GB Spark or large model footprint)
  double kv_budget_gb = cluster_usable_gb - total_w_gb;
  if (kv_budget_gb < 10.0) spec.kv_fmt = blocks::KvFmt::INT4_G32;
  else if (node_total_gb <= 72.0 || kv_budget_gb < 24.0) spec.kv_fmt = blocks::KvFmt::FP8_E4M3;
  else spec.kv_fmt = blocks::KvFmt::BF16;

  // If routed experts exceed available cluster unified memory, activate Hot/Cold NVMe MoE ExpertCache!
  if (spec.moe_experts > 0 && total_w_gb > cluster_usable_gb * 0.85) {
    p.use_nvme_expert_cache = true;
    const double expert_ram_gb = std::max(4.0, cluster_usable_gb * 0.78 - dense_bytes / 1e9);
    const double bytes_per_layer_expert = one_expert_bytes * spec.layers;
    int hot = bytes_per_layer_expert > 0.0 ? (int)((expert_ram_gb * 1e9) / bytes_per_layer_expert) : 0;
    hot = std::max(spec.moe_topk, std::min(spec.moe_experts, hot));
    p.hot_experts_per_layer = hot;
    p.cold_experts_per_layer = spec.moe_experts - hot;
    p.est_weights_gb = (dense_bytes + hot * bytes_per_layer_expert) / 1e9;
    spec.kv_fmt = blocks::KvFmt::FP8_E4M3;
  } else {
    p.use_nvme_expert_cache = false;
    p.hot_experts_per_layer = spec.moe_experts;
    p.cold_experts_per_layer = 0;
    p.est_weights_gb = total_w_gb;
  }

  const double rem_kv_gb = std::max(1.0, cluster_usable_gb - p.est_weights_gb);
  const size_t kv_bpt_cluster = std::max<size_t>(1, spec.kv_bytes_per_token() * (size_t)spec.tp_world);
  const int fit_ctx = (int)((rem_kv_gb * 1e9) / (double)kv_bpt_cluster);
  p.max_context = std::max(4096, std::min(desired_ctx, (fit_ctx / 512) * 512));
  p.est_kv_gb = ((double)p.max_context * kv_bpt_cluster) / 1e9;
  p.est_decode_gb_step = (double)spec.estimate_decode_bytes() / 1e9;
  p.spec = spec;
  return p;
}

}  // namespace ve::models
