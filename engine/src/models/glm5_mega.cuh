#pragma once
// GLM-5.3 decode megakernel (research/12-glm-megakernel.md): the op kinds of a decode step and the persistent kernel
// that runs an op list (Glm5::build_mega) with the same device bodies as the kernel path. 256-thread blocks; 128-thread
// bodies run two virtual blocks side by side (one per block half).
#include "comm/comm_dev.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/glm5_ops.cuh"
#include "kernels/kda.cuh"
#include "kernels/mega.cuh"
#include "kernels/ops.cuh"

namespace ve::glm_mega {

using mega::arg;
using mega::Op;

enum Kind : int {
  EMBED = 1, HC_MIX, HC_PRE, FP4, KDA_LR_IN, KDA_PREP, KDA_COMMIT, KDA_OUT, MLA_PREP, MLA_POOL, MLA_RING, ABSORB_Q,
  IDX_SCORES, IDX_SELECT, ATTN_PART, ATTN_COMBINE, ABSORB_V, POST_COPY, POST_PUBLISH, COMM_WAIT, HC_POST, COMM_DONE,
  ROUTER_LOGITS, ROUTER_SELECT, MOE_GU, MOE_DOWN, REDUCE_SLOTS, FINAL_NORM,
};
constexpr int BLOCK = 256;
#ifndef VE_MEGA_MINB
#define VE_MEGA_MINB 1   // resident blocks per SM the register budget is capped for (__launch_bounds__)
#endif

// dynamic shared memory: two 128-thread halves of HALF_SMEM each; full-block ops use all of it
template <int R> constexpr size_t half_smem_bytes() {
  return fp4_direct_smem<R>() > glm::IDX_SCORES_SMEM ? fp4_direct_smem<R>() : glm::IDX_SCORES_SMEM;
}
template <int R> constexpr size_t smem_bytes() {
  return 2 * half_smem_bytes<R>() > KDA_COMMIT_SMEM ? 2 * half_smem_bytes<R>() : KDA_COMMIT_SMEM;
}

// 128-thread op kinds (two virtual blocks per 256-thread block)
__host__ __device__ constexpr bool half_kind(int k) {
  return k == HC_MIX || k == FP4 || k == KDA_PREP || k == KDA_OUT || k == MLA_POOL || k == MLA_RING ||
         k == IDX_SCORES || k == ATTN_COMBINE || k == HC_POST || k == MOE_GU || k == MOE_DOWN;
}

__device__ __forceinline__ Fp4Matrix fp4_arg(const Op& op, int i) {   // words i .. i+2: w, s, (scale2, n, k packed)
  Fp4Matrix W;
  W.w = arg<const uint8_t*>(op, i);
  W.s = arg<const uint8_t*>(op, i + 1);
  const unsigned long long p = op.a[i + 2];
  W.scale2 = __uint_as_float((unsigned)(p & 0xffffffffu));
  W.n = (int)((p >> 32) & 0xffff) * 16;   // n / 16 (<= 65535 tiles)
  W.k = (int)(p >> 48) * 64;              // k / 64
  return W;
}
__device__ __forceinline__ CommFinish finish_arg(const Op& op, int i) {   // words i .. i+2
  CommFinish cf;
  cf.ctrl = arg<CommCtrl*>(op, i);
  cf.recv = arg<const uint8_t*>(op, i + 1);
  cf.slot_bytes = op.a[i + 2] & 0xffffffffffffull;
  cf.rank = (int)(op.a[i + 2] >> 48);
  return cf;
}

// one virtual block of op `op` (vb: linear virtual block index)
// VE_MEGA_PROF: per-op event marks (POST_PUBLISH: published; HC_POST: the peer's message seen by virtual block 0)
static __device__ unsigned long long* g_mark = nullptr;
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

// the GEMV bodies as separate functions: their register allocation stays their own under the megakernel's cap
// (inlined into the big dispatch they lose memory-level parallelism at 2 blocks per SM)
template <int R>
__device__ __noinline__ void op_fp4(const Op& op, int x, unsigned char* hsm) {
  fp4_dense_body<R>(fp4_arg(op, 0), arg<const __half*>(op, 3), arg<float*>(op, 4), x, hsm);
}
template <int R>
__device__ __noinline__ void op_moe_gu(const Op& op, int x, int y, unsigned char* hsm) {
  fp4_moe_gate_up_body<R, true>(arg<const Fp4Matrix*>(op, 0), arg<const int*>(op, 1), arg<const int*>(op, 2),
                                arg<const __half*>(op, 3), arg<__half*>(op, 4), arg<int>(op, 5), arg<float>(op, 6), x, y, hsm);
}
template <int R>
__device__ __noinline__ void op_moe_down(const Op& op, int x, int y, unsigned char* hsm) {
  fp4_moe_down_body<R, true>(arg<const Fp4Matrix*>(op, 0), arg<const int*>(op, 1), arg<const int*>(op, 2),
                             arg<const __half*>(op, 3), arg<const float*>(op, 4), arg<float*>(op, 5), x, y, hsm);
}

template <int R>
__device__ __forceinline__ void run_op(const Op& op, int vb, unsigned char* smem, int oi = 0) {   // oi: op index (marks)
  const uint3 bi = make_uint3(vb % op.gx, (vb / op.gx) % op.gy, vb / (op.gx * op.gy));
  const dim3 gd(op.gx, op.gy, op.gz);
  static_assert(R <= 8, "decode megakernel: direct GEMV paths only");
  unsigned char* hsm = mega::half_smem(smem, half_smem_bytes<R>());
  switch (op.kind) {
    case EMBED:
      ops::embed_rows_body(bi, gd, arg<const __nv_bfloat16*>(op, 0), arg<const int*>(op, 1), arg<float*>(op, 2), glm::D, glm::S);
      break;
    case HC_MIX:
      glm::hc_mix_partial_body<float>(bi.x, bi.y, arg<const float*>(op, 0), arg<const __nv_bfloat16*>(op, 1), arg<float*>(op, 2), hsm);
      break;
    case HC_PRE:
      glm::hc_pre_body<float>(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<const float*>(op, 2),
                              arg<const float*>(op, 3), arg<const float*>(op, 4), arg<float>(op, 5), arg<float>(op, 6),
                              arg<int>(op, 7), arg<float*>(op, 8), arg<__half*>(op, 9), nullptr);
      break;
    case FP4:
      op_fp4<R>(op, bi.x, hsm);
      break;
    case KDA_LR_IN:
      glm::kda_lr_in_body(bi, gd, arg<const float*>(op, 0), glm::KdaDims{arg<int>(op, 1)}, arg<__half*>(op, 2), arg<__half*>(op, 3));
      break;
    case KDA_PREP:
      glm::kda_prep_body(bi, gd, glm::KdaDims{arg<int>(op, 0)}, arg<const float*>(op, 1), arg<const float*>(op, 2),
                         arg<const float*>(op, 3), arg<size_t>(op, 4), arg<const int*>(op, 5), arg<const float*>(op, 6),
                         arg<const float*>(op, 7), arg<const float*>(op, 8), arg<float*>(op, 9), arg<size_t>(op, 10),
                         arg<int>(op, 11), arg<const int*>(op, 12), arg<const int*>(op, 13), arg<float*>(op, 14));
      break;
    case KDA_COMMIT:
      kda_lazy_commit_ctl_body(bi, gd, arg<float*>(op, 0), arg<size_t>(op, 1), arg<const KdaToken*>(op, 2), arg<size_t>(op, 3),
                               arg<int>(op, 4), arg<const int*>(op, 5), arg<int>(op, 6), arg<float*>(op, 7), smem);
      break;
    case KDA_OUT:
      glm::kda_out_body(bi, gd, glm::KdaDims{arg<int>(op, 0)}, arg<const float*>(op, 1), arg<const float*>(op, 2),
                        arg<const float*>(op, 3), arg<float>(op, 4), arg<__half*>(op, 5));
      break;
    case MLA_PREP:
      glm::mla_prep_body(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<const float*>(op, 2),
                         arg<const float*>(op, 3), arg<const float*>(op, 4), arg<float>(op, 5), arg<const int*>(op, 6),
                         arg<const int*>(op, 7), arg<__half*>(op, 8), arg<__nv_bfloat16*>(op, 9), arg<const glm::KvMap*>(op, 10),
                         arg<float*>(op, 11), arg<float*>(op, 12), arg<float*>(op, 13), nullptr);
      break;
    case MLA_POOL:
      glm::mla_pool_body(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<const float*>(op, 2), arg<size_t>(op, 3),
                         arg<const float*>(op, 4), arg<const int*>(op, 5), arg<const int*>(op, 6), arg<__nv_bfloat16*>(op, 7),
                         arg<const glm::KvMap*>(op, 8));
      break;
    case MLA_RING:
      glm::mla_ring_store_body(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<float*>(op, 2), arg<size_t>(op, 3),
                               arg<const int*>(op, 4), arg<int>(op, 5), arg<const int*>(op, 6));
      break;
    case ABSORB_Q:
      glm::mla_absorb_q_body(bi, gd, arg<const __nv_bfloat16*>(op, 0), arg<const float*>(op, 1), arg<int>(op, 2), arg<int>(op, 3),
                             arg<int>(op, 4), arg<__nv_bfloat16*>(op, 5));
      break;
    case IDX_SCORES:
      glm::idx_scores_body(bi, gd, arg<const float*>(op, 0), arg<int>(op, 1), arg<int>(op, 2), arg<const float*>(op, 3),
                           arg<const __nv_bfloat16*>(op, 4), arg<const glm::KvMap*>(op, 5), arg<const int*>(op, 6), arg<float*>(op, 7), arg<int>(op, 8),
                           hsm);
      break;
    case IDX_SELECT:
      glm::idx_select_body(bi, gd, arg<const float*>(op, 0), arg<int>(op, 1), arg<const int*>(op, 2), arg<int*>(op, 3), arg<int*>(op, 4));
      break;
    case ATTN_PART:
      glm::mla_attn_part_body<1>(bi, gd, arg<const __nv_bfloat16*>(op, 0), arg<int>(op, 1), arg<const __nv_bfloat16*>(op, 2),
                                 arg<const glm::KvMap*>(op, 3), arg<const int*>(op, 4), arg<const int*>(op, 5), arg<const int*>(op, 6),
                                 arg<int>(op, 7), arg<float*>(op, 8), arg<float*>(op, 9), arg<int>(op, 10), arg<int>(op, 11));
      break;
    case ATTN_COMBINE:
      glm::mla_attn_combine_body(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<int>(op, 2), arg<int>(op, 3),
                                 arg<const int*>(op, 4), arg<const int*>(op, 5), arg<float*>(op, 6), arg<int>(op, 7));
      break;
    case ABSORB_V:
      glm::mla_absorb_v_body(bi, gd, arg<const __nv_bfloat16*>(op, 0), arg<const float*>(op, 1), arg<int>(op, 2), arg<int>(op, 3),
                             arg<__half*>(op, 4));
      break;
    case POST_COPY: {   // the local partial into the send slot of the next sequence
      CommCtrl* ctrl = arg<CommCtrl*>(op, 0);
      uint8_t* send = arg<uint8_t*>(op, 1);
      const size_t slot = arg<size_t>(op, 2), n4 = arg<size_t>(op, 4);
      const float4* src = arg<const float4*>(op, 3);
      float4* dst = reinterpret_cast<float4*>(send + (size_t)((ctrl->post_seq + 1) % COMM_SLOTS) * slot);
      for (size_t i = (size_t)vb * BLOCK + threadIdx.x; i < n4; i += (size_t)op.gx * BLOCK) dst[i] = src[i];
      __threadfence_system();   // every writer's slot bytes visible to the proxy before POST_PUBLISH (after the barrier)
      break;
    }
    case POST_PUBLISH:
      if (threadIdx.x == 0) {
        CommCtrl* ctrl = arg<CommCtrl*>(op, 0);
        const uint32_t seq = ctrl->post_seq + 1;
        __threadfence_system();
        ctrl->post_seq = seq;
        ctrl->bytes[seq % COMM_SLOTS] = (uint32_t)arg<size_t>(op, 1);
        __threadfence_system();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->send_seq).store(seq, cuda::memory_order_release);
        if (g_mark) g_mark[oi] = gtimer();
      }
      break;
    case COMM_WAIT:
      if (threadIdx.x == 0) {
        CommCtrl* ctrl = arg<CommCtrl*>(op, 0);
        const uint32_t seq = *(volatile uint32_t*)&ctrl->seq + 1;
        while (cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->recv_seq).load(cuda::memory_order_acquire) < seq) {}
      }
      break;
    case HC_POST: {
      const CommFinish cf = finish_arg(op, 3);
      // one thread per half reads the sequence and acquires the peer's message (system scope, as the kernel path's
      // comm_finish_begin): the slot reads after it are ordered behind the acquire
      __shared__ uint32_t sq2[2];
      const float* rem = nullptr;
      if (cf.ctrl && !op.pad[1]) {
        if (mega::t128() == 0) {
          const uint32_t sq = *(volatile uint32_t*)&cf.ctrl->seq + 1;
          while (cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(cf.ctrl->recv_seq).load(cuda::memory_order_acquire) < sq) {}
          sq2[(threadIdx.x >> 7) & 1] = sq;
          if (g_mark && vb == 0) g_mark[oi] = gtimer();
        }
        mega::sync128();
        rem = reinterpret_cast<const float*>(cf.recv + (size_t)(sq2[(threadIdx.x >> 7) & 1] % COMM_SLOTS) * cf.slot_bytes);
      }
      glm::hc_post_mix_body<float>(bi, gd, arg<float*>(op, 0), arg<const float*>(op, 1), arg<const float*>(op, 2), rem, cf.rank,
                                   nullptr, arg<const __nv_bfloat16*>(op, 6), arg<float*>(op, 7), 20);
      break;
    }
    case COMM_DONE:
      if (threadIdx.x == 0) {
        CommCtrl* ctrl = arg<CommCtrl*>(op, 0);
        ctrl->seq = ctrl->seq + 1;
        __threadfence();
      }
      break;
    case ROUTER_LOGITS:
      glm::router_logits_body<R>(bi, arg<const __nv_bfloat16*>(op, 0), arg<const __half*>(op, 1), arg<float*>(op, 2), arg<int>(op, 3));
      break;
    case ROUTER_SELECT:
      glm::router_select_body<R>(arg<const float*>(op, 0), arg<const float*>(op, 1), arg<int>(op, 2), arg<int>(op, 3),
                                 arg<float>(op, 4), arg<int>(op, 5), arg<float>(op, 6), arg<int*>(op, 7), arg<float*>(op, 8),
                                 arg<int*>(op, 9), arg<int*>(op, 10), arg<float*>(op, 11), arg<int*>(op, 12));
      break;
    case MOE_GU:
      op_moe_gu<R>(op, bi.x, bi.y, hsm);
      break;
    case MOE_DOWN:
      op_moe_down<R>(op, bi.x, bi.y, hsm);
      break;
    case REDUCE_SLOTS:
      ops::reduce_row_slots_body(bi, gd, arg<const float*>(op, 0), arg<const int*>(op, 1), arg<float*>(op, 2), arg<int>(op, 3),
                                 arg<int>(op, 4), arg<int>(op, 5));
      break;
    case FINAL_NORM:
      glm::final_norm_body<float>(bi, gd, arg<const float*>(op, 0), arg<const float*>(op, 1), arg<float>(op, 2),
                                  arg<__half*>(op, 3), arg<float*>(op, 4), arg<float*>(op, 5));
      break;
  }
}

// prefetch (L2) of op `op`'s weight rows for this block's (half's) virtual blocks: dense FP4 (word 0..2) only
__device__ __forceinline__ void prefetch_op(const Op& op) {
  if (op.kind != FP4) return;
  const Fp4Matrix W = fp4_arg(op, 0);
  const int wrow = 16 * W.k / 2, srow = 16 * W.k / 16;
  for (int v = blockIdx.x + (threadIdx.x >> 7) * gridDim.x; v < op.gx; v += gridDim.x * 2) {   // as step_kernel
    for (int o = (threadIdx.x & 127) * 128; o < wrow; o += 128 * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(W.w + (size_t)v * wrow + o));
    for (int o = (threadIdx.x & 127) * 128; o < srow; o += 128 * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(W.s + (size_t)v * srow + o));
  }
}

// The persistent kernel: every block walks the op list; Op::pad[0] = index of the next FP4 op (prefetch target) or -1
template <int R>
__global__ void __launch_bounds__(BLOCK, VE_MEGA_MINB) step_kernel(const Op* __restrict__ ops, int nops, mega::Barrier* bar, int prefetch,
                                                     unsigned long long* prof) {
  // prof (VE_MEGA_PROF): [nops][gridDim.x] barrier arrival times, then [nops + 1] release times (block 0; [0] = start)
  extern __shared__ __align__(16) unsigned char smem[];
  int pf_done = -1;
  auto now = [] { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; };
  if (prof && blockIdx.x == 0 && threadIdx.x == 0) prof[(size_t)nops * gridDim.x] = now();
  for (int i = 0; i < nops; i++) {
    const Op& op = ops[i];
    const int nv = op.gx * op.gy * op.gz;
    if (half_kind(op.kind)) {
      // half h of block b takes v = b + h * gridDim.x, then + 2 * gridDim.x: small ops spread over all SMs first
      for (int v = blockIdx.x + (threadIdx.x >> 7) * gridDim.x; v < nv; v += gridDim.x * 2) {
        run_op<R>(op, v, smem, i);
        mega::sync128();
      }
    } else {
      for (int v = blockIdx.x; v < nv; v += gridDim.x) {
        run_op<R>(op, v, smem, i);
        __syncthreads();
      }
    }
    if (op.barrier_after) {
      const int nx = op.pad[0];
      if (prof) { __syncthreads(); if (threadIdx.x == 0) prof[(size_t)i * gridDim.x + blockIdx.x] = now(); }
      if (prefetch && nx > pf_done) { prefetch_op(ops[nx]); pf_done = nx; }
      mega::grid_barrier(bar, gridDim.x);
      if (prof && blockIdx.x == 0 && threadIdx.x == 0) prof[(size_t)nops * gridDim.x + 1 + i] = now();
    }
  }
}

}  // namespace ve::glm_mega
