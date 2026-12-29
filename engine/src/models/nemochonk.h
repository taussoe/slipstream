#pragma once
// Mistral Large 5 / NemoChonk engine (Nano-95B-A7B & Flash-422B-A24B):
//   - 3-stream Wide Residual (max_forget=0.1)
//   - Hybrid GDP (Gated DeltaProduct, num_householder=3, DK=128, DV=64, conv1d k=4 + silu, lazy-commit)
//     and DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256, FP8 KV cache, FP8 Lightning Indexer, topk=2048)
//   - Clamped Squared-ReLU dense FFNs + Shortcut Latent MoE (512 native MXFP4 experts, top-10, scale=3.16)
//   - 1-layer MoE+DSA MTP drafter (depth=3, Megatron norm_e/norm_h, coupled speculative sampling)
//   - TP1 (single DGX Spark) and TP2 (dual DGX Spark ConnectX-7 RoCEv2 allreduce)
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "runtime/model.h"

namespace ve {

namespace nc { struct GdpToken; }
class Comm;

class NemoChonk : public Model {
 public:
  static constexpr int MAX_R = 16;
  static constexpr int MAX_ROWS = 2048;
  static constexpr int IDX_CHUNK = 64;
  static constexpr int MAX_DEC = 32;

  NemoChonk(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr, int max_pos = 0);
  ~NemoChonk() override;

  // ---- Model interface ----
  int max_rows() const override { return mr_; }
  int max_r() const override { return MAX_R; }
  int max_dec() const override { return MAX_DEC; }
  int max_pos() const override { return max_pos_; }
  int vocab() const override { return vocab_; }
  int slots() const override { return nslots_; }
  int slot() const override { return slot_; }
  void select_slot(int s) override;
  void reset() override;
  const float* step(const std::vector<int>& tokens, int pos0) override;
  void accept(int n) override;
  const float* step_multi(const std::vector<SeqRows>& segs) override;
  void accept_multi(const std::vector<int>& n) override;
  int logits_rows() const override { return logits_rows_; }
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override;
  bool mask_logits(int R, const uint32_t* bits, int words, const char* on) override;
  bool can_mask() const override { return true; }
  bool can_penalize() const override { return true; }
  bool can_logprobs() const override { return true; }
  bool penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) override;
  bool row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) override;

  // ---- MTP drafter ----
  bool has_mtp() const override { return has_mtp_; }
  int mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0 = 0,
              const ops::RowSample* draw = nullptr) override;
  int mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) override;
  float mtp_conf() const override { return mtp_conf_; }
  void mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) override;

  // ---- Prefix snapshots ----
  int snap_count() const override { return nsnap_; }
  void snap_save(int id) override;
  void snap_restore(int id, int pos) override;

  // ---- TP2 follower ----
  void serve_follower() override;
  void stop_follower() override;
  void set_graphs(bool on) { use_graphs_ = on; }
  void set_trace(bool on) { trace_ = on; }
  int tp() const { return tp_; }
  int rank() const { return rank_; }

 private:
  struct Block {
    bool is_gdp = true;
    int ffn_kind = 0;   // 0=none, 1=dense, 2=moe
    int gi = -1, di = -1;  // index among GDP / DSA layers
    // Wide residual
    const float *attn_r = nullptr, *attn_w = nullptr, *attn_ret = nullptr, *attn_norm = nullptr;
    const float *ffn_r = nullptr, *ffn_w = nullptr, *ffn_ret = nullptr, *ffn_norm = nullptr;
    const float *sc_r = nullptr, *sc_norm = nullptr;
    // GDP
    const __nv_bfloat16 *gdp_wqkvg_bf = nullptr, *gdp_wo_bf = nullptr, *gdp_wdb = nullptr;
    Mx8Matrix gdp_wqkvg_mx8, gdp_wo_mx8;
    const float *gdp_conv = nullptr, *gdp_A_log = nullptr, *gdp_dt_bias = nullptr, *gdp_o_norm = nullptr;
    // DSA
    Mx8Matrix dsa_wqkv, dsa_wo, dsa_idx_wqb;
    const __nv_bfloat16 *dsa_idx_wk = nullptr, *dsa_idx_wproj = nullptr;
    const float *dsa_idx_qn_w = nullptr, *dsa_idx_qn_b = nullptr;
    const float *dsa_idx_kn_w = nullptr, *dsa_idx_kn_b = nullptr;
    // Dense FFN
    Mx8Matrix dense_w1, dense_w2;
    // MoE
    bool moe_h3 = false;
    const __nv_bfloat16 *moe_gate = nullptr, *moe_down = nullptr, *moe_up = nullptr;
    const float *moe_bias = nullptr, *moe_rnorm = nullptr;
    Mx8Matrix moe_sh_w1, moe_sh_w2;
    const uint8_t *moe_w1_c = nullptr, *moe_w1_s = nullptr, *moe_w2_c = nullptr, *moe_w2_s = nullptr;
  };

  struct MtpLayer {
    bool moe_h3 = false;
    const float *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr;
    Mx8Matrix linear;
    Mx8Matrix dsa_wqkv, dsa_wo, dsa_idx_wqb;
    const __nv_bfloat16 *dsa_idx_wk = nullptr, *dsa_idx_wproj = nullptr;
    const float *dsa_idx_qn_w = nullptr, *dsa_idx_qn_b = nullptr;
    const float *dsa_idx_kn_w = nullptr, *dsa_idx_kn_b = nullptr;
    const __nv_bfloat16 *moe_gate = nullptr, *moe_down = nullptr, *moe_up = nullptr;
    const float *moe_bias = nullptr, *moe_rnorm = nullptr;
    Mx8Matrix moe_sh_w1, moe_sh_w2;
    const uint8_t *moe_w1_c = nullptr, *moe_w1_s = nullptr, *moe_w2_c = nullptr, *moe_w2_s = nullptr;
  };

  struct SlotState {
    int gdp_buf = 0;       // current lazy-commit token buffer (0 or 1)
    int gdp_pending = 0;   // number of pending tokens in gdp_buf ^ 1
    int cur_R = 0;         // rows of last step
    int pos0 = 0;
    int end = 0;
    bool needs_accept = false;  // true when last step used lazy-commit (R <= MAX_R) and accept() hasn't run yet
  };

  Mx8Matrix load_mx8(const std::string& name) const;
  void mm_bf16(const __nv_bfloat16* W, int N, int K, const __nv_bfloat16* x, int R, float* y);
  void mm_mx8(const Mx8Matrix& m, const __half* x, int R, float* y);
  void allreduce(float* y, size_t n);
  void run_gdp(const Block& b, int R, int pos0, bool commit, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out);
  void run_dsa(int di, const Mx8Matrix& wqkv, const Mx8Matrix& wo, const Mx8Matrix& idx_wqb,
               const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
               const float* idx_qn_w, const float* idx_qn_b, const float* idx_kn_w, const float* idx_kn_b,
               int idx_heads, bool use_fp8_kv, int R, int pos0, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out);
  void run_moe(const __nv_bfloat16* gate, const float* bias, const __nv_bfloat16* down, const float* rnorm,
               const __nv_bfloat16* up, const Mx8Matrix& sh_w1, const Mx8Matrix& sh_w2,
               const uint8_t* w1_c, const uint8_t* w1_s, const uint8_t* w2_c, const uint8_t* w2_s,
               bool is_h3, int R, const __nv_bfloat16* ffn_bf, const __half* ffn_h, const __nv_bfloat16* sc_bf,
               float* routed_out, float* shared_out);

  void run_gdp_graph(const Block& b, int R, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out);
  void run_dsa_graph(const Block& b, int R, bool sparse, const __nv_bfloat16* x_bf, const __half* x_h, float* y_out);
  void device_step_graph(int R, bool sparse);

  const float* step_local(const std::vector<int>& tokens, int pos0);
  void accept_local(int n);
  void reset_local();
  void pick(const float* logits, int R, int pos0, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_host, const ops::RowSample* rs_dev = nullptr);
  int mtp_run_local(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0, const ops::RowSample* draw);

  bool leader() const { return tp_ > 1 && rank_ == 0; }
  void send_cmd(int op, const std::vector<int>& data, int pos0 = 0, int a = 0, float temp = 0.f,
                int top_k = 0, float top_p = 1.f, unsigned long long seed = 0);
  enum { CMD_STOP, CMD_STEP, CMD_ACCEPT, CMD_RESET, CMD_ARGMAX, CMD_SAMPLE, CMD_SAMPLE_MULTI,
         CMD_SLOT, CMD_MTP, CMD_MTP_DRAW, CMD_MASK, CMD_PENALIZE, CMD_LOGPROBS,
         CMD_SNAP_SAVE, CMD_SNAP_RESTORE };

  Arena arena_;
  Loader loader_;
  VBin vb_;
  cudaStream_t st_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  Comm* comm_ = nullptr;
  int tp_ = 1, rank_ = 0;

  // Dimensions (per rank where TP-sharded)
  int D_ = 0, n_blocks_ = 0, vocab_ = 0, vocab_local_ = 0, vocab_off_ = 0;
  int H_dsa_loc_ = 0, HD_dsa_ = 256, F_dense_loc_ = 0;
  int H_gdp_loc_ = 0, gdp_conv_dim_ = 0, gdp_wqkvg_n_ = 0;
  int idx_topk_ = 2048, idx_heads_ = 4, mtp_idx_heads_ = 4;
  int NE_ = 512, TOPK_ = 10, F_moe_loc_ = 0, LAT_ = 768;
  size_t w1_cs_ = 0, w1_ss_ = 0, w2_cs_ = 0, w2_ss_ = 0;
  size_t w1_h3_cs_ = 0, w2_h3_cs_ = 0;
  float norm_eps_ = 1e-5f, idx_eps_ = 1e-6f, max_forget_ = 0.1f, clamp_scale_ = 16.f, routed_scale_ = 3.16f;
  float decay_lb_ = -1e30f;
  bool has_decay_lb_ = false, bias_on_logits_ = false, residual_fp32_ = false, gdp_mxfp8_ = false, head_mxfp8_ = false;
  bool dsa_fp8_kv_ = true, has_mtp_ = false, mtp_shortcut_ = false;
  int n_gdp_ = 0, n_dsa_ = 0;
  int max_pos_ = 16384, mr_ = MAX_ROWS;
  bool use_graphs_ = true, trace_ = false;
  static constexpr int GRAPH_MAX_R = 8;
  cudaGraphExec_t dec_graph_[GRAPH_MAX_R + 1] = {};
  cudaGraphExec_t dec_graph_sparse_[GRAPH_MAX_R + 1] = {};
  int* ctl_dev_ = nullptr;   // [4]: pos0, P, cur, slot

  // Weights
  const __nv_bfloat16 *embed_ = nullptr, *head_ = nullptr;
  Mx8Matrix head_mx8_;
  const float *final_norm_ = nullptr, *readout_ = nullptr;
  std::vector<Block> blocks_;
  MtpLayer mtp_;

  // Slots & sequence states
  int nslots_ = 1, slot_ = 0;
  std::vector<SlotState> sh_;
  int logits_rows_ = 0, last_pos0_ = 0;
  float mtp_conf_ = 0.f;
  int mtp_last_pos_ = 0;

  // Per-slot persistent state (GDP S + conv + lazy-commit token buffers, DSA KV + indexer K)
  size_t gdp_S_sl_ = 0, gdp_conv_sl_ = 0, gdp_raw_sl_ = 0;
  float* gdp_S_ = nullptr;            // [nslots][n_gdp][H_gdp_loc][128][64]
  float* gdp_conv_st_ = nullptr;      // [nslots][n_gdp][3][gdp_conv_dim]
  float* gdp_conv_raw_ = nullptr;     // [nslots][n_gdp][MAX_R][gdp_conv_dim]
  // Lazy-commit buffers [nslots][n_gdp][2][MAX_R]
  float *gdp_q_buf_ = nullptr, *gdp_k_buf_ = nullptr, *gdp_v_buf_ = nullptr, *gdp_g_buf_ = nullptr, *gdp_b_buf_ = nullptr;
  nc::GdpToken* gdp_tok_tab_ = nullptr;  // [nslots][n_gdp][2][MAX_R]
  nc::GdpToken* gdp_pf_tab_ = nullptr;   // [MAX_ROWS] for prefill
  // DSA caches: [nslots][n_dsa + (has_mtp?1:0)][max_pos][528 B] (FP8) + MTP BF16 [nslots][max_pos][512 bf16]
  uint8_t* dsa_kv_fp8_ = nullptr;
  __nv_bfloat16* mtp_kv_bf16_ = nullptr;
  uint8_t* dsa_idx_k_ = nullptr;         // [nslots][n_dsa + (has_mtp?1:0)][max_pos][132 B]
  size_t dsa_kv_sl_ = 0, dsa_idx_sl_ = 0, mtp_kv_sl_ = 0;

  // Prefix snapshots (host pinned copies of GDP states + slot metadata)
  int nsnap_ = 0;
  size_t snap_bytes_ = 0;
  uint8_t* snap_host_ = nullptr;
  std::vector<SlotState> snap_meta_;

  // Activation scratch buffers
  int* tok_dev_ = nullptr;
  int* pos_dev_ = nullptr;
  float* streams_ = nullptr;       // [MAX_ROWS][3][D]
  __nv_bfloat16 *x_bf_ = nullptr, *sc_bf_ = nullptr, *act_bf_ = nullptr;
  __half *x_h_ = nullptr, *act_h_ = nullptr;
  uint8_t *xq_ = nullptr, *xs_ = nullptr;  // MXFP8 quantized activations
  float *buf_a_ = nullptr, *buf_b_ = nullptr, *buf_c_ = nullptr;
  float *y_attn_ = nullptr, *y_ffn_ = nullptr, *y_extra_ = nullptr;
  float *h_main_last_ = nullptr;   // [MAX_ROWS][D] final readout hidden (for MTP!)
  float *h_mtp_last_ = nullptr;    // [MAX_ROWS][D] MTP output hidden (for chained MTP depth 2/3!)
  float *logits_ = nullptr;        // [MAX_R][vocab_local]
  float *mtp_logits_ = nullptr;    // [MAX_R][vocab_local]
  // DSA scratch
  float *idx_scores_ = nullptr;    // [MAX_ROWS][max_pos] (allocated lazily or chunked for long ctx)
  int *topk_idx_ = nullptr;        // [MAX_ROWS][idx_topk]
  float *mqa_part_ = nullptr;
  float2 *mqa_ml_ = nullptr;
  // MoE scratch
  float *moe_logits_ = nullptr, *moe_z_f32_ = nullptr, *moe_ypair_ = nullptr, *moe_routed_ = nullptr;
  __nv_bfloat16 *moe_z_bf_ = nullptr, *moe_hpair_ = nullptr;
  int *pair_e_ = nullptr, *group_e_ = nullptr, *group_off_ = nullptr, *group_cnt_ = nullptr, *pair_list_ = nullptr, *n_groups_ = nullptr;
  float *pair_w_ = nullptr;
  // Sampling / picking scratch
  float* pick_val_ = nullptr;
  int* pick_id_ = nullptr;
  ops::RowSample* rs_dev_ = nullptr;
  uint32_t* mask_bits_ = nullptr;
  char* mask_on_ = nullptr;
  float *pen_prm_ = nullptr, *pen_cnt_ = nullptr;
  int *pen_off_ = nullptr, *pen_tok_ = nullptr;
  float* lp_buf_ = nullptr;
};

}  // namespace ve
