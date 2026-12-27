// DeepSeek-V4.1-Flash's DSpark block drafter (research/21; the reference's DSparkBlock / forward_spec in
// ref/dsv41/model.py): three stages after the target, each a block with window attention only (DSparkAttention) and a
// 128-expert top-3 MoE. Context: the target's hiddens (mean over the hc streams after layers 37, 38, 39) of every
// accepted position -> main_norm(main_proj(.)) -> each stage's window KV (kv_norm(wkv(.)), RoPE at its position) in a
// ring. A draft: the bonus token and block - 1 noise tokens at the next positions run through the stages (each row sees
// the window and the whole block), the target's head gives logits, and a Markov bias (embed / head of rank 256) chains
// the picks o_1 .. o_block left to right; a confidence per draft (sigmoid of a linear head) lets the Generator choose
// how many to verify.
#include "models/dsv41.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <array>

#include "comm/comm.h"
#include "core/check.h"
#include "kernels/dsv41_ops.cuh"
#include "kernels/exl3.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/ops.cuh"

namespace ve {

using ds::D;
using ds::LAT;
using bf16 = __nv_bfloat16;

void Dsv41::dspark_load(const std::string& dir) {
  // VE_DS_DSPX3 (a prefix + _r<k>, tools/dsv41_dense_quant.py mtp + convert_dsv41.py --part dense_x3): the stages'
  // wq_a, wq_b, wo_a, wo_b and shared expert in EXL3 4-bit (only the block draft uses them: the absorb needs main_proj
  // and wkv alone); their MXFP8 copies then stay on the host
  std::vector<std::string> host_only;
  if (const char* e = std::getenv("VE_DS_DSPX3"); e && *e) {
    std::string d = e;
    if (d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
    d += "_r" + std::to_string(rank_);
    vbsx_ = std::make_unique<VBin>(d, arena_, loader_, std::vector<std::string>{});
    VE_CHECK(vbsx_->index()["model"].as_str() == "deepseek_v41.dense_x3", "%s: not a DeepSeek dense EXL3 overlay", d.c_str());
    VE_CHECK(vbsx_->index()["tp"]["rank"].as_int() == rank_, "%s: rank differs", d.c_str());
    host_only = {"attn.wq_a.mx8", "attn.wq_b.mx8", "attn.wo_a.mx8", "attn.wo_b.mx8", "ffn.shared.w13.mx8", "ffn.shared.w2.mx8"};
  }
  vbs_ = std::make_unique<VBin>(dir, arena_, loader_, host_only);
  const Json& ix = vbs_->index();
  VE_CHECK(ix["model"].as_str() == "deepseek_v41.dspark", "%s: not a DeepSeek DSpark dir", dir.c_str());
  VE_CHECK(ix["tp"]["rank"].as_int() == rank_, "%s: rank differs", dir.c_str());
  const Json& c = ix["config"];
  auto d = std::make_unique<Dspark>();
  d->ne = (int)ix["dspark_experts"].as_int();
  d->topk = (int)c["dspark_n_activated_experts"].as_int();
  d->block = (int)c["dspark_block_size"].as_int();
  d->noise = (int)c["dspark_noise_token_id"].as_int();
  d->mrank = (int)c["dspark_markov_rank"].as_int();
  for (int k = 0; k < 3; k++) d->tgt[k] = (int)c["dspark_target_layer_ids"].arr[k].as_int();
  VE_CHECK(d->ne == 128 && d->topk == 3 && d->block + 1 <= DEC_R, "DSpark: %d experts top-%d, block %d", d->ne, d->topk, d->block);
  const int S = (int)c["n_mtp_layers"].as_int();
  auto mx = [&](const std::string& name) {
    const VTensor& w = vbs_->get(name + ".mx8");
    const VTensor& s = vbs_->get(name + ".mx8s");
    return Mx8Matrix{static_cast<const uint8_t*>(w.dev), static_cast<const uint8_t*>(s.dev), (int)w.shape[0], (int)w.shape[1]};
  };
  std::vector<exl3::Mat> x3h((size_t)S * 3 * XS), dxh(vbsx_ ? (size_t)S * DX_N : 0);
  auto dmat = [&](const std::string& n) {   // a dense overlay matrix (K, N from its suh / svh)
    const uint64_t tb = vbsx_->get(n + ".trellis").bytes, K = vbsx_->get(n + ".suh").bytes / 4, N = vbsx_->get(n + ".svh").bytes / 4;
    const int bits = exl3::infer_bits(tb, K, N);
    VE_CHECK(exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits), "%s: unexpected EXL3 shape", n.c_str());
    return exl3::Mat{vbsx_->dev<uint32_t>(n + ".trellis"), vbsx_->dev<float>(n + ".suh"), vbsx_->dev<float>(n + ".svh"), bits};
  };
  d->st.resize(S);
  for (int s = 0; s < S; s++) {
    Layer& y = d->st[s];
    const std::string p = "D" + std::to_string(s) + ".";
    auto f = [&](const std::string& n) { return vbs_->dev<float>(p + n); };
    y.hc_attn = {f("hc_attn_fn"), f("hc_attn_base"), f("hc_attn_scale")};
    y.hc_ffn = {f("hc_ffn_fn"), f("hc_ffn_base"), f("hc_ffn_scale")};
    y.attn_norm = f("attn_norm");
    y.ffn_norm = f("ffn_norm");
    y.q_norm = f("attn.q_norm");
    y.wkv = mx(p + "attn.wkv");
    y.kv_norm = f("attn.kv_norm");
    y.sink = f("attn.sink");
    y.gate = vbs_->dev<bf16>(p + "ffn.gate");
    y.bias = f("ffn.bias");
    if (vbsx_) {   // the shared expert as the decode MoE's slot above the routed ones (as the main layers' overlay)
      exl3::Mat* m = dxh.data() + (size_t)s * DX_N;
      m[DX_QA] = dmat(p + "attn.wq_a");
      m[DX_QB] = dmat(p + "attn.wq_b");
      for (int g = 0; g < G_; g++) m[DX_OA + g] = dmat(p + "attn.wo_a.g" + std::to_string(g));
      m[DX_OB] = dmat(p + "attn.wo_b");
      for (int k = 0; k < 3; k++)
        x3h[((size_t)s * 3 + k) * XS + ds::NE] = dmat(p + "ffn.shared." + (k == 0 ? "w1" : k == 1 ? "w3" : "w2"));
    } else {
      y.wq_a = mx(p + "attn.wq_a");
      y.wq_b = mx(p + "attn.wq_b");
      y.wo_a = mx(p + "attn.wo_a");
      y.wo_b = mx(p + "attn.wo_b");
      y.sh13 = mx(p + "ffn.shared.w13");
      y.sh2 = mx(p + "ffn.shared.w2");
    }
    for (int k = 0; k < 3; k++) {
      const char* role = k == 0 ? "gate" : k == 1 ? "up" : "down";
      const uint64_t K = k < 2 ? D : I_, N = k < 2 ? I_ : D;
      for (int e = 0; e < d->ne; e++) {
        const std::string q = p + "mlp.experts." + std::to_string(e) + "." + role + ".";
        const uint64_t tb = vbs_->get(q + "trellis").bytes;
        const int bits = exl3::infer_bits(tb, K, N);
        VE_CHECK(exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits), "%s: unexpected EXL3 shape", q.c_str());
        x3h[((size_t)s * 3 + k) * XS + e] = {vbs_->dev<uint32_t>(q + "trellis"), vbs_->dev<float>(q + "suh"),
                                             vbs_->dev<float>(q + "svh"), bits};
      }
    }
    if (s == 0) {
      d->main_proj = mx(p + "main_proj");
      d->main_norm = f("main_norm");
    }
    if (s == S - 1) {
      d->norm = f("norm");
      d->mk_embed = vbs_->dev<bf16>(p + "markov.embed");
      d->mk_head = vbs_->dev<bf16>(p + "markov.head");
      d->conf = f("conf");
    }
  }
  d->x3 = static_cast<exl3::Mat*>(arena_.alloc(x3h.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(d->x3, x3h.data(), x3h.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  for (int s = 0; s < S; s++) d->st[s].x3 = d->x3 + (size_t)s * 3 * XS;
  if (vbsx_) {
    VE_CHECK(G_ == 4 && (dx_ || head3_), "DSpark dense EXL3: needs the main dense overlay's slot tables");
    d->dx = static_cast<exl3::Mat*>(arena_.alloc(dxh.size() * sizeof(exl3::Mat)));
    VE_CUDA(cudaMemcpy(d->dx, dxh.data(), dxh.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
    for (int s = 0; s < S; s++) d->st[s].dx = d->dx + (size_t)s * DX_N;
  }
  auto z = [&](size_t bytes) {
    void* q = arena_.alloc(bytes);
    VE_CUDA(cudaMemset(q, 0, bytes));
    return q;
  };
  d->ring = static_cast<bf16*>(z((size_t)S * ds::RING * LAT * 2));
  d->mh = static_cast<bf16*>(z((size_t)pf_max_ * 3 * D * 2));
  // (up to kmax sequences' blocks at once: dspark_draft_multi)
  const int kmax = std::max(DSP_KMAX, DEC_R / d->block);
  d->xc = static_cast<bf16*>(z((size_t)kmax * d->block * D * 2));
  d->lg = static_cast<float*>(z((size_t)kmax * d->block * vocab_local_ * 4));
  d->bias = static_cast<float*>(z((size_t)kmax * vocab_local_ * 4));
  d->cf = static_cast<float*>(z((size_t)kmax * d->block * 4));
  d->memb = static_cast<__half*>(z((size_t)kmax * d->mrank * 2));
  d->ids = static_cast<int*>(z((size_t)kmax * (d->block + 1) * 4));   // per sequence the chain [tok, o_1 .. o_B]
  d->ring_ptrs = static_cast<const bf16**>(z((size_t)DSP_KMAX * sizeof(void*)));
  d->rope_ptrs = static_cast<const float2**>(z((size_t)DSP_KMAX * sizeof(void*)));
  d->xq = static_cast<uint8_t*>(z((size_t)ds::RING * 3 * D));
  d->xs = static_cast<uint8_t*>(z((size_t)ds::RING * 3 * D / 32));
  dsp_ = std::move(d);
  VE_CUDA(ds::set_rope_mask(rope_n_ - 1));   // this file's copy of the ring mask
  std::fprintf(stderr, "[dsv41] DSpark drafter: %d stages, %d experts top-%d, block %d, target layers %d %d %d\n", S,
               dsp_->ne, dsp_->topk, dsp_->block, dsp_->tgt[0], dsp_->tgt[1], dsp_->tgt[2]);
}

// the last step's first n rows (positions step_pos0_ ..) into every stage's window KV (only the newest RING matter);
// n <= DEC_R through one CUDA graph per n (the positions are on the device)
void Dsv41::dspark_absorb(int n) {
  Dspark& d = *dsp_;
  n = n < 0 ? step_R_ : std::min(n, step_R_);
  if (n <= 0) return;
  static const bool no_graphs = std::getenv("VE_NO_GRAPHS") != nullptr;
  if (n <= DEC_R && !no_graphs) {
    if (!abs_graph_[n]) abs_graph_[n] = ds_capture(st_, [&] { dspark_absorb_dev(n); });
    VE_CUDA(cudaGraphLaunch(abs_graph_[n], st_));
  } else {
    dspark_absorb_dev(n);
  }
  d.last = step_pos0_ + n - 1;
}

void Dsv41::dspark_absorb_dev(int n, int a) {   // a: the rows' first index in the last step (a multi step's segment)
  Dspark& d = *dsp_;
  const int r0 = a + std::max(0, n - ds::RING), m = a + n - r0;
  const size_t K = (size_t)3 * D;
  ds::quant_mx8_bf<<<(unsigned)((m * K / 32 + 255) / 256), 256, 0, st_>>>(d.mh + r0 * K, m * K, d.xq, d.xs);
  mm8q(d.main_proj, d.xq, d.xs, m, t32_);
  ds::rms_rows<__half><<<m, 256, 0, st_>>>(t32_, D, D, d.main_norm, eps_, x16_, D);
  for (size_t s = 0; s < d.st.size(); s++) {
    const Layer& y = d.st[s];
    mm8(y.wkv, x16_, m, t32b_);
    ds::kv_window<<<m, 128, 0, st_>>>(t32b_, y.kv_norm, eps_, pos_ + r0, rope0_, kvw_);
    ds::ring_write<<<m, 64, 0, st_>>>(kvw_, pos_ + r0, m, d.ring + s * (size_t)ds::RING * LAT);
  }
}

// DSparkAttention of stage s for the B block rows (positions in pos_), window up to pos_[0] - 1
void Dsv41::dspark_attention(const Layer& y, int s, int B) {
  const bool dd = y.dx != nullptr;   // EXL3 overlay (VE_DS_DSPX3)
  if (dd) dmm(y.dx + DX_QA, 1, x16_, 0, B, D, ds::QL, t32_);
  else mm8(y.wq_a, x16_, B, t32_);
  ds::rms_rows<__half><<<B, 256, 0, st_>>>(t32_, ds::QL, ds::QL, y.q_norm, eps_, qr16_, ds::QL);
  if (dd) dmm(y.dx + DX_QB, 1, qr16_, 0, B, ds::QL, H_ * LAT, t32_);
  else mm8(y.wq_b, qr16_, B, t32_);
  ds::rope_heads<<<dim3(B, H_), 128, 0, st_>>>(t32_, H_, LAT, pos_, rope0_, q_);
  mm8(y.wkv, x16_, B, t32b_);
  ds::kv_window<<<B, 128, 0, st_>>>(t32b_, y.kv_norm, eps_, pos_, rope0_, kvw_);
  ds::dspark_attn<<<dim3(B, H_), 128, 0, st_>>>(q_, H_, kvw_, B, dsp_->ring + s * (size_t)ds::RING * LAT, pos_, y.sink,
                                                 rope0_, o_);
  ds::group_rows<<<dim3(B, G_), 256, 0, st_>>>(o_, B, G_, g16_);
  if (dd) dmm(y.dx + DX_OA, G_, g16_, (size_t)B * 8 * LAT, B, 8 * LAT, 1024, t32_);   // the groups as 4 slots
  else
    for (int g = 0; g < G_; g++) {
      Mx8Matrix wg = y.wo_a;
      const size_t tiles = (size_t)(1024 / 16) * (wg.k / 32);
      wg.w += g * tiles * 512;
      wg.s += g * tiles * 16;
      wg.n = 1024;
      mm8(wg, g16_ + (size_t)g * B * 8 * LAT, B, t32_ + (size_t)g * B * 1024);
    }
  ds::ungroup_rows<<<dim3(B, G_), 256, 0, st_>>>(t32_, B, G_, h16_);
  if (dd) dmm(y.dx + DX_OB, 1, h16_, 0, B, G_ * 1024, D, y_);
  else mm8(y.wo_b, h16_, B, y_);
  allreduce(y_, (size_t)B * D);
}

// drafts after token tok at position pos (the window must hold pos - 1): out[0 .. block), conf[0 .. block)
// global argmax of one row of this rank's vocabulary half into *out on the device (both ranks: the halves' best
// candidates exchanged)
void Dsv41::argmax_dev(const float* row, int* out) {
  if (tp_ == 1) {
    ops::argmax_rows<<<1, 1024, 0, st_>>>(row, vocab_local_, out);
  } else {
    ops::launch_topk(row, 1, vocab_local_, vocab_off_, 1, cand_local_, st_);
    comm_->exchange(cand_local_, cand_remote_, 2, st_);
    const float* c0 = rank_ == 0 ? cand_local_ : cand_remote_;
    const float* c1 = rank_ == 0 ? cand_remote_ : cand_local_;
    ops::merge_pick<<<1, 32, 0, st_>>>(c0, c1, 1, 0.f, 0, 1.f, 0, lpos_, out, nullptr);
  }
}

int Dsv41::dspark_draft(int tok, int pos, int* out, float* conf) {
  Dspark& d = *dsp_;
  const int B = d.block;
  VE_CHECK(d.last == pos - 1, "DSpark draft at %d: the window holds up to %d", pos, d.last);
  std::vector<int> ids(B, d.noise), ps(B);
  ids[0] = tok;
  for (int i = 0; i < B; i++) ps[i] = pos + i;
  VE_CHECK(pos + B <= cap_, "DSpark draft beyond the slot's positions");
  rope_fill(pos, pos + B);
  VE_CUDA(cudaMemcpyAsync(tok_, ids.data(), B * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pos_, ps.data(), B * 4, cudaMemcpyHostToDevice, st_));
  static const bool no_graphs = std::getenv("VE_NO_GRAPHS") != nullptr;
  if (!no_graphs) {
    if (!dsp_graph_) dsp_graph_ = ds_capture(st_, [&] { dspark_draft_dev(); });
    VE_CUDA(cudaGraphLaunch(dsp_graph_, st_));
  } else {
    dspark_draft_dev();
  }
  VE_CUDA(cudaMemcpyAsync(out, d.ids + 1, B * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(conf, d.cf, B * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return B;
}

// the block draft's kernels (tok_ = [tok, noise ..], pos_ = its positions; one CUDA graph): out in d.ids + 1, d.cf
void Dsv41::dspark_draft_dev() {
  Dspark& d = *dsp_;
  const int B = d.block;
  ds::embed4<<<B, 256, 0, st_>>>(embed_, tok_, h_);
  ds::one_hot_pre<<<(B * 4 + 255) / 256, 256, 0, st_>>>(pre_prev_, B);
  for (size_t s = 0; s < d.st.size(); s++) {
    const Layer& y = d.st[s];
    if (s == 0) ds::hc_mix<<<dim3(ds::MIX_KS, B), 128, 0, st_>>>(h_, y.hc_attn.fn, mix_);   // later stages: hc_post_mix
    ds::hc_coef_collapse<<<B, ds::CN_T, 0, st_>>>(mix_, y.hc_attn.scale, y.hc_attn.base, eps_, hc_eps_, 20, pre_a_, post_,
                                                comb_, h_, pre_prev_, y.attn_norm, eps_, x16_);
    dspark_attention(y, (int)s, B);
    ds::hc_post_mix<<<dim3(D / 128, B), 128, 0, st_>>>(y_, post_, comb_, h_, y.hc_ffn.fn, mix_);
    ds::hc_coef_collapse<<<B, ds::CN_T, 0, st_>>>(mix_, y.hc_ffn.scale, y.hc_ffn.base, eps_, hc_eps_, 20, pre_f_, post_,
                                                comb_, h_, pre_a_, y.ffn_norm, eps_, x16_);
    moe(y, B, d.ne, d.topk);
    if (s + 1 < d.st.size()) ds::hc_post_mix<<<dim3(D / 128, B), 128, 0, st_>>>(y_, post_, comb_, h_, d.st[s + 1].hc_attn.fn, mix_);
    else ds::hc_post<<<dim3(D / 256, B), 256, 0, st_>>>(y_, post_, comb_, h_);
    std::swap(pre_prev_, pre_f_);
  }
  if (d.st.size() % 2) std::swap(pre_prev_, pre_f_);   // keep the main step's buffer roles (graphs captured them)
  const float* pre_out = d.st.size() % 2 ? pre_f_ : pre_prev_;
  // forward_head: the collapse (confidence input), its norm -> the target's head
  ds::hc_collapse_norm<<<B, ds::CN_T, 0, st_>>>(h_, pre_out, nullptr, eps_, h16_, d.xc);
  ds::hc_collapse_norm<<<B, ds::CN_T, 0, st_>>>(h_, pre_out, d.norm, eps_, x16_, nullptr);
  if (head3_) dmm(head3_, 1, x16_, 0, B, D, vocab_local_, d.lg);   // the EXL3 head (only the acceptance rate moves)
  else mmbf(head_, vocab_local_, D, x16_, B, d.lg);
  // the Markov chain: o_{i+1} = argmax(logits[i] + head(embed(o_i))), on the device (ids = [tok, o_1 .. o_B]). The
  // rank-mrank head in EXL3 when the overlay has it (VE_DS_HEAD3: only the acceptance rate moves)
  VE_CUDA(cudaMemcpyAsync(d.ids, tok_, 4, cudaMemcpyDeviceToDevice, st_));
  for (int i = 0; i < B; i++) {
    ds::row_bf_to_h_id<<<1, 256, 0, st_>>>(d.mk_embed, d.ids + i, d.mrank, d.memb);
    if (mk3_) dmm(mk3_, 1, d.memb, 0, 1, d.mrank, vocab_local_, d.bias);
    else mmbf(d.mk_head, vocab_local_, d.mrank, d.memb, 1, d.bias);
    float* row = d.lg + (size_t)i * vocab_local_;
    ds::add_vec<<<(vocab_local_ + 255) / 256, 256, 0, st_>>>(row, d.bias, vocab_local_);
    argmax_dev(row, d.ids + i + 1);
  }
  ds::dspark_conf<<<B, 256, 0, st_>>>(d.xc, d.mk_embed, d.ids, d.mrank, d.conf, d.cf);
}

// the blocks of k sequences at once (captured once per k as a PDL CUDA graph): req[j] = (slot, token, position) as
// dspark_draft's; out / conf [k][block]. All per-slot pointers go through d.ring_ptrs / d.rope_ptrs so a single graph
// per k serves any combination of active slots with zero eager launch overhead.
void Dsv41::dspark_draft_multi_dev(int k) {
  Dspark& d = *dsp_;
  const int B = d.block, Rr = k * B;
  // the decode MoE and the EXL3 dense/head kernels take <= DEC_R rows: above, two halves (each row's values as in one call)
  const int h1 = Rr <= DEC_R ? Rr : Rr / 2;
  auto dmm1 = [&](const exl3::Mat* m, const __half* x, int K, int N, float* y) {
    dmm(m, 1, x, 0, h1, K, N, y);
    if (h1 < Rr) dmm(m, 1, x + (size_t)h1 * K, 0, Rr - h1, K, N, y + (size_t)h1 * N);
  };
  auto moe_rows = [&](const Layer& y) {
    moe(y, h1, d.ne, d.topk);
    if (h1 == Rr) return;
    __half* x0 = x16_;
    float* y0 = y_;
    x16_ += (size_t)h1 * D;
    y_ += (size_t)h1 * D;
    moe(y, Rr - h1, d.ne, d.topk);
    x16_ = x0;
    y_ = y0;
  };
  ds::embed4<<<Rr, 256, 0, st_>>>(embed_, tok_, h_);
  ds::one_hot_pre<<<(Rr * 4 + 255) / 256, 256, 0, st_>>>(pre_prev_, Rr);
  for (size_t s = 0; s < d.st.size(); s++) {
    const Layer& y = d.st[s];
    if (s == 0) ds::hc_mix<<<dim3(ds::MIX_KS, Rr), 128, 0, st_>>>(h_, y.hc_attn.fn, mix_);
    ds::hc_coef_collapse<<<Rr, ds::CN_T, 0, st_>>>(mix_, y.hc_attn.scale, y.hc_attn.base, eps_, hc_eps_, 20, pre_a_, post_,
                                                 comb_, h_, pre_prev_, y.attn_norm, eps_, x16_);
    const bool dd = y.dx != nullptr;   // EXL3 overlay (VE_DS_DSPX3)
    if (dd) dmm1(y.dx + DX_QA, x16_, D, ds::QL, t32_);
    else mm8(y.wq_a, x16_, Rr, t32_);
    ds::rms_rows<__half><<<Rr, 256, 0, st_>>>(t32_, ds::QL, ds::QL, y.q_norm, eps_, qr16_, ds::QL);
    if (dd) dmm1(y.dx + DX_QB, qr16_, ds::QL, H_ * LAT, t32_);
    else mm8(y.wq_b, qr16_, Rr, t32_);
    ds::rope_heads_multi<<<dim3(Rr, H_), 128, 0, st_>>>(t32_, H_, LAT, B, pos_, d.rope_ptrs, q_);
    mm8(y.wkv, x16_, Rr, t32b_);
    ds::kv_window_multi<<<Rr, 128, 0, st_>>>(t32b_, y.kv_norm, eps_, B, pos_, d.rope_ptrs, kvw_);
    ds::dspark_attn_multi<<<dim3(Rr, H_), 128, 0, st_>>>(q_, H_, kvw_, B, s * (size_t)ds::RING * LAT, d.ring_ptrs, pos_,
                                                         y.sink, d.rope_ptrs, o_);
    if (dd) {
      for (int a = 0; a < Rr;) {
        const int n = a == 0 ? h1 : Rr - h1;
        ds::group_rows<<<dim3(n, G_), 256, 0, st_>>>(o_ + (size_t)a * H_ * LAT, n, G_, g16_);
        dmm(y.dx + DX_OA, G_, g16_, (size_t)n * 8 * LAT, n, 8 * LAT, 1024, t32_);
        ds::ungroup_rows<<<dim3(n, G_), 256, 0, st_>>>(t32_, n, G_, h16_);
        dmm(y.dx + DX_OB, 1, h16_, 0, n, G_ * 1024, D, y_ + (size_t)a * D);
        a += n;
      }
    } else {
      ds::group_rows<<<dim3(Rr, G_), 256, 0, st_>>>(o_, Rr, G_, g16_);
      for (int g = 0; g < G_; g++) {
        Mx8Matrix wg = y.wo_a;
        const size_t tiles = (size_t)(1024 / 16) * (wg.k / 32);
        wg.w += g * tiles * 512;
        wg.s += g * tiles * 16;
        wg.n = 1024;
        mm8(wg, g16_ + (size_t)g * Rr * 8 * LAT, Rr, t32_ + (size_t)g * Rr * 1024);
      }
      ds::ungroup_rows<<<dim3(Rr, G_), 256, 0, st_>>>(t32_, Rr, G_, h16_);
      mm8(y.wo_b, h16_, Rr, y_);
    }
    allreduce(y_, (size_t)Rr * D);
    ds::hc_post_mix<<<dim3(D / 128, Rr), 128, 0, st_>>>(y_, post_, comb_, h_, y.hc_ffn.fn, mix_);
    ds::hc_coef_collapse<<<Rr, ds::CN_T, 0, st_>>>(mix_, y.hc_ffn.scale, y.hc_ffn.base, eps_, hc_eps_, 20, pre_f_, post_,
                                                 comb_, h_, pre_a_, y.ffn_norm, eps_, x16_);
    moe_rows(y);
    if (s + 1 < d.st.size()) ds::hc_post_mix<<<dim3(D / 128, Rr), 128, 0, st_>>>(y_, post_, comb_, h_, d.st[s + 1].hc_attn.fn, mix_);
    else ds::hc_post<<<dim3(D / 256, Rr), 256, 0, st_>>>(y_, post_, comb_, h_);
    std::swap(pre_prev_, pre_f_);
  }
  if (d.st.size() % 2) std::swap(pre_prev_, pre_f_);   // keep the main step's buffer roles (graphs captured them)
  const float* pre_out = d.st.size() % 2 ? pre_f_ : pre_prev_;
  ds::hc_collapse_norm<<<Rr, ds::CN_T, 0, st_>>>(h_, pre_out, nullptr, eps_, h16_, d.xc);
  ds::hc_collapse_norm<<<Rr, ds::CN_T, 0, st_>>>(h_, pre_out, d.norm, eps_, x16_, nullptr);
  if (head3_) {
    dmm(head3_, 1, x16_, 0, h1, D, vocab_local_, d.lg);
    if (h1 < Rr) dmm(head3_, 1, x16_ + (size_t)h1 * D, 0, Rr - h1, D, vocab_local_, d.lg + (size_t)h1 * vocab_local_);
  } else {
    mmbf(head_, vocab_local_, D, x16_, Rr, d.lg);
  }
  // the Markov chains, one step of all k at once: ids [k][B + 1] = [tok, o_1 .. o_B]
  for (int j = 0; j < k; j++)
    VE_CUDA(cudaMemcpyAsync(d.ids + j * (B + 1), tok_ + j * B, 4, cudaMemcpyDeviceToDevice, st_));
  for (int i = 0; i < B; i++) {
    for (int j = 0; j < k; j++)
      ds::row_bf_to_h_id<<<1, 256, 0, st_>>>(d.mk_embed, d.ids + j * (B + 1) + i, d.mrank, d.memb + (size_t)j * d.mrank);
    if (mk3_) dmm(mk3_, 1, d.memb, 0, k, d.mrank, vocab_local_, d.bias);
    else mmbf(d.mk_head, vocab_local_, d.mrank, d.memb, k, d.bias);
    for (int j = 0; j < k; j++) {
      float* row = d.lg + ((size_t)j * B + i) * vocab_local_;
      ds::add_vec<<<(vocab_local_ + 255) / 256, 256, 0, st_>>>(row, d.bias + (size_t)j * vocab_local_, vocab_local_);
      argmax_dev(row, d.ids + j * (B + 1) + i + 1);
    }
  }
  for (int j = 0; j < k; j++)
    ds::dspark_conf<<<B, 256, 0, st_>>>(d.xc + (size_t)j * B * D, d.mk_embed, d.ids + j * (B + 1), d.mrank, d.conf, d.cf + j * B);
}

void Dsv41::dspark_draft_multi(const std::vector<std::array<int, 3>>& req, int* out, float* conf) {
  Dspark& d = *dsp_;
  const int B = d.block, k = (int)req.size(), Rr = k * B;
  VE_CHECK(k >= 1 && k <= DSP_KMAX && Rr <= 2 * DEC_R, "dspark_draft_multi: %d blocks", k);
  const int home = slot_;
  std::vector<int> ids(Rr, d.noise), ps(Rr);
  const bf16* rptrs[DSP_KMAX] = {};
  const float2* tptrs[DSP_KMAX] = {};
  for (int j = 0; j < k; j++) {
    use_slot_dev(req[j][0]);
    const int pos = req[j][2];
    VE_CHECK(d.last == pos - 1 && pos + B <= cap_, "DSpark draft at %d: the window holds up to %d", pos, d.last);
    rope_fill(pos, pos + B);
    rptrs[j] = d.ring;
    tptrs[j] = rope0_;
    ids[j * B] = req[j][1];
    for (int i = 0; i < B; i++) ps[j * B + i] = pos + i;
  }
  use_slot_dev(home);
  VE_CUDA(cudaMemcpyAsync(tok_, ids.data(), Rr * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pos_, ps.data(), Rr * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(d.ring_ptrs, rptrs, (size_t)k * sizeof(void*), cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(d.rope_ptrs, tptrs, (size_t)k * sizeof(void*), cudaMemcpyHostToDevice, st_));
  static const bool no_graphs = std::getenv("VE_NO_GRAPHS") != nullptr;
  if (!no_graphs) {
    if (!dsp_multi_graph_[k]) dsp_multi_graph_[k] = ds_capture(st_, [&] { dspark_draft_multi_dev(k); });
    VE_CUDA(cudaGraphLaunch(dsp_multi_graph_[k], st_));
  } else {
    dspark_draft_multi_dev(k);
  }
  std::vector<int> oi(k * (B + 1));
  VE_CUDA(cudaMemcpyAsync(oi.data(), d.ids, oi.size() * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(conf, d.cf, Rr * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int j = 0; j < k; j++)
    for (int i = 0; i < B; i++) out[j * B + i] = oi[j * (B + 1) + 1 + i];
}

const __nv_bfloat16* Dsv41::dspark_mh() const { return dsp_ ? dsp_->mh : nullptr; }

int Dsv41::block_draft(int tok, int pos, int* out, float* conf) {
  if (!dsp_ || pos + dsp_->block > cap_) return 0;   // no block past the slot's positions (both ranks: before the command)
  if (leader()) send_cmd(CMD_DF_DRAFT, {}, pos, tok);
  return dspark_draft(tok, pos, out, conf);
}

void Dsv41::block_absorb(int n) {
  if (!dsp_) return;
  if (leader()) send_cmd(CMD_DF_ABSORB, {}, 0, n);
  dspark_absorb(n);
}

// verify of [next, d_1 .. d_k] (the last step's rows at pos): picks of every row (greedy, or rs: the request's
// sampling rule, the same position-keyed samples as sample_all -- drafts kept when they equal their row's sample, as
// serial), the accepted drafts a, accept (1 + a) and absorb on both ranks, then the next block's drafts from the bonus
// token picks[a] at pos + 1 + a
int Dsv41::block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                        const ops::RowSample* rs) {
  if (!dsp_) return -1;
  const ops::RowSample g = rs ? *rs : ops::RowSample{0.f, 0, 1.f, 0, 0};
  const int R = (int)rows.size();
  if (leader()) send_cmd(CMD_DF_VERIFY, rows, pos, R, g.temp, g.top_k, g.top_p, g.seed);
  VE_CHECK(R >= 1 && R <= logits_rows_ && pos == step_pos0_, "block_verify(%d at %d): the last step kept %d rows at %d", R,
           pos, logits_rows_, step_pos0_);
  pick(R, g.temp, g.top_k, g.top_p, g.seed, nullptr, picks);
  if (forced_) std::copy(forced_, forced_ + R, picks);
  int a = 0;
  while (a + 1 < R && picks[a] == rows[a + 1]) a++;
  accept_local(1 + a);
  dspark_absorb(1 + a);
  *nd = pos + 1 + a + dsp_->block <= cap_ ? dspark_draft(picks[a], pos + 1 + a, drafts, conf) : 0;
  return a;
}

bool Dsv41::block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                               const std::vector<ops::RowSample>* rs) {
  if (!dsp_) return false;
  VE_CHECK(segs.size() == segs_.size(), "block_verify_multi: %zu segments, the last step had %zu", segs.size(), segs_.size());
  if (leader()) {
    std::vector<int> d{rs ? 1 : 0};
    if (rs) {
      static_assert(sizeof(ops::RowSample) % 4 == 0, "RowSample in ints");
      const size_t w = rs->size() * sizeof(ops::RowSample) / 4;
      d.resize(1 + w);
      std::memcpy(d.data() + 1, rs->data(), rs->size() * sizeof(ops::RowSample));
    }
    send_cmd(CMD_DF_VERIFY_MULTI, d);
  }
  block_verify_multi_local(rs ? rs->data() : nullptr, picks, acc, drafts, conf);
  return true;
}

// the multi step's picks (greedy, or each row's rule: drafts kept when they equal their row's sample, as serial),
// accept + absorb per segment, then each sequence's next block (DSpark per slot)
void Dsv41::block_verify_multi_local(const ops::RowSample* rs, int* picks, std::vector<int>& acc, int* drafts, float* conf) {
  int R = 0;
  for (const Seg& g : segs_) R += g.n;
  if (rs) {
    VE_CUDA(cudaMemcpyAsync(rs_dev_, rs, R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
    pick(R, 1.f, 0, 1.f, 0, rs_dev_, picks);
  } else {
    pick(R, 0.f, 0, 1.f, 0, nullptr, picks);
  }
  acc.assign(segs_.size(), 0);
  std::vector<int> keep(segs_.size());
  for (size_t k = 0; k < segs_.size(); k++) {
    const Seg& g = segs_[k];
    int a = 0;
    while (a + 1 < g.n && picks[g.a + a] == g.tok[a + 1]) a++;
    acc[k] = a;
    keep[k] = 1 + a;
  }
  accept_multi_local(keep);
  // the next blocks, kmax sequences per drafter pass (VE_DS_DRAFT1=1: one pass per sequence)
  // (VE_DS_DRAFT_K: at most that many per pass, default 4: four 5-row blocks are 20 rows, above DEC_R; the drafter's
  // MoE and head then run in two halves)
  static const bool one = std::getenv("VE_DS_DRAFT1") != nullptr;
  static const int dk = [] { const char* e = std::getenv("VE_DS_DRAFT_K"); return e ? std::atoi(e) : DSP_KMAX; }();
  const int B = dsp_->block, kmax = one ? 1 : std::max(1, std::min({dk, DSP_KMAX, 2 * DEC_R / B}));
  for (int k = 0; k < (int)segs_.size(); k++)
    for (int j = 0; j < 7; j++) { drafts[7 * k + j] = 0; conf[7 * k + j] = 0.f; }
  std::vector<std::array<int, 3>> req;
  std::vector<int> who;
  auto flush = [&] {
    if (req.empty()) return;
    std::vector<int> out(req.size() * B);
    std::vector<float> cf(req.size() * B);
    dspark_draft_multi(req, out.data(), cf.data());
    for (size_t q = 0; q < req.size(); q++)
      for (int j = 0; j < B && j < 7; j++) {
        drafts[7 * who[q] + j] = out[q * B + j];
        conf[7 * who[q] + j] = cf[q * B + j];
      }
    req.clear();
    who.clear();
  };
  for (int k = 0; k < (int)segs_.size(); k++) {
    const Seg& g = segs_[k];
    const int p = g.pos0 + keep[k];
    const int cap = g.slot == slot_ ? cap_ : slot_st_[g.slot].cap;
    if (p + B > cap) continue;   // no block past the slot's positions
    req.push_back({g.slot, picks[g.a + acc[k]], p});
    who.push_back(k);
    if ((int)req.size() == kmax) flush();
  }
  flush();
}

}  // namespace ve
