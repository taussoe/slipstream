// DFlash2 block drafter (research/14-dflash2-spec.md). See dflash2.h.
#include "models/dflash2.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

#include "comm/comm.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/fp4_gemm.cuh"
#include "kernels/ops.cuh"

namespace ve {

// shared-memory opt-in of the staged FP4 GEMMs (9..32 rows) the drafter launches
template <int N>
static void set_st_attr() {
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<N, (N > 16 ? 4 : 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)fp4_st_smem<N, (N > 16 ? 4 : 2)>()));
}
template <int... I>
static void set_st_attrs(std::integer_sequence<int, I...>) { (set_st_attr<I + 9>(), ...); }

namespace df {

constexpr int D = Dflash2::D, HD = Dflash2::HD;

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

// y[r] = w * bf16(x[r] * rsqrt(mean(x^2) + eps)) (Qwen3 RMSNorm: fp32 statistics, normalized value rounded to the
// activation dtype, then the weight). grid rows, block 256
__global__ void rmsnorm(const float* __restrict__ x, int ld_in, const __nv_bfloat16* __restrict__ w, int n, float eps,
                        float* __restrict__ out, __half* __restrict__ out_h) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * ld_in;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = round_bf16(xr[i] * rs) * bf(w[i]);
    if (out) out[(size_t)blockIdx.x * n + i] = v;
    if (out_h) out_h[(size_t)blockIdx.x * n + i] = __float2half(v);
  }
}

// two-tap grouped dynamic conv along the block rows (spec 3.4): coef_{s,tap}[t][c] = base[s][tap][c] + kd[t][s][tap][c/16];
// out[t] = coef0 * y[t] + coef1 * y[t-1] (y[-1] = 0) [+ resid[t]]. grid (D / 256, rows), block 256
__global__ void conv2(const float* __restrict__ y, const float* __restrict__ kd, const __nv_bfloat16* __restrict__ base,
                      int side, const float* resid, float* out, __half* __restrict__ out_h) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, g = c >> 4;
  const float* k = kd + (size_t)t * Dflash2::KP + side * 512;
  const float c0 = round_bf16(bf(base[(side * 2 + 0) * D + c]) + k[g]);
  const float c1 = round_bf16(bf(base[(side * 2 + 1) * D + c]) + k[256 + g]);
  float v = c0 * y[(size_t)t * D + c];
  if (t % Dflash2::B > 0) v += c1 * y[(size_t)(t - 1) * D + c];   // rows of several blocks: taps stay inside a block
  v = round_bf16(v);
  if (resid) v += resid[(size_t)t * D + c];
  out[(size_t)t * D + c] = v;
  if (out_h) out_h[(size_t)t * D + c] = __float2half(v);
}

// per-head RMSNorm (128 dims, weight w) then NeoX RoPE (theta 10000) at position pos0 + row. In: x [rows][nh][128]
// fp32. Out: fp32 in place, or bf16 into a ring ([pos % RING][nh * 128]). grid (nh, rows), block 128
__global__ void head_norm_rope(float* x, const __nv_bfloat16* __restrict__ w, int nh, int pos0,
                               __nv_bfloat16* __restrict__ ring, const int* __restrict__ pos_dev = nullptr) {
  __shared__ float sh[32];
  __shared__ float v[HD];
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = pos_dev ? pos_dev[r / Dflash2::B] + r % Dflash2::B : pos0 + r;   // block rows: their block's P + row
  float* xr = x + ((size_t)r * nh + h) * HD;
  const float a = xr[d];
  const float rs = rsqrtf(ops::block_sum(a * a, sh) / HD + 1e-5f);
  v[d] = round_bf16(round_bf16(a * rs) * bf(w[d]));
  __syncthreads();
  const int j = d & 63;
  const float inv = powf(10000.f, -(float)(2 * j) / HD), ang = (float)pos * inv;
  const float cs = round_bf16(cosf(ang)), sn = round_bf16(sinf(ang));
  const float o = d < 64 ? v[d] * cs - v[d + 64] * sn : v[d] * cs + v[d - 64] * sn;
  if (ring) ring[(size_t)(pos % Dflash2::RING) * nh * HD + h * HD + d] = __float2bfloat16(o);
  else xr[d] = round_bf16(o);
}

// V rows (fp32 [rows][nh*128]) -> bf16 ring at positions pos0 + row. grid rows, block 256
__global__ void v_to_ring(const float* __restrict__ v, int n, int pos0, __nv_bfloat16* __restrict__ ring) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    ring[(size_t)((pos0 + r) % Dflash2::RING) * n + i] = __float2bfloat16(v[(size_t)r * n + i]);
}

// attention of block row i (query position P + i) and head h over the context positions p in [max(0, P+i-WIN), P)
// (ring) and the 8 block keys (non-causal). 4 warps split the keys (online softmax each), merged at the end.
// q fp32 [8][H][128]; kb/vb fp32 [8][HKV][128]; out f16 [8][H*128]. grid (H, 8), block 128
__global__ void attn(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                     const __nv_bfloat16* __restrict__ ck, const __nv_bfloat16* __restrict__ cv, size_t slot_stride,
                     __half* __restrict__ out, int H, int HKV, const int* __restrict__ P_dev, const int* __restrict__ slot_dev) {
  // this rank's heads; several blocks: grid y = blocks * 8, block b's first position P_dev[b] and context ring of slot
  // slot_dev[b] (ck / cv: this layer's ring of slot 0, slot_stride apart)
  const int KV = HKV * HD;   // (GQA ratio 4 either way)
  const int blk = blockIdx.y / Dflash2::B, P = P_dev[blk];
  ck += (size_t)slot_dev[blk] * slot_stride; cv += (size_t)slot_dev[blk] * slot_stride;
  q += (size_t)blk * Dflash2::B * H * HD; kb += (size_t)blk * Dflash2::B * KV; vb += (size_t)blk * Dflash2::B * KV;
  out += (size_t)blk * Dflash2::B * H * HD;
  const int h = blockIdx.x, i = blockIdx.y % Dflash2::B, hk = h / (H / HKV), lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int lo = max(0, P + i - Dflash2::WIN), nctx = P - lo, nk = nctx + Dflash2::B;
  const float scale = rsqrtf((float)HD);
  float qv[4];
#pragma unroll
  for (int e = 0; e < 4; e++) qv[e] = q[((size_t)i * H + h) * HD + lane * 4 + e];
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = w; k < nk; k += 4) {
    float kv[4], vv[4];
    if (k < nctx) {
      const size_t off = (size_t)((lo + k) % Dflash2::RING) * KV + hk * HD + lane * 4;
#pragma unroll
      for (int e = 0; e < 4; e++) { kv[e] = bf(ck[off + e]); vv[e] = bf(cv[off + e]); }
    } else {
      const size_t off = (size_t)(k - nctx) * KV + hk * HD + lane * 4;
#pragma unroll
      for (int e = 0; e < 4; e++) { kv[e] = kb[off + e]; vv[e] = vb[off + e]; }
    }
    float s = qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
    s = ops::warp_sum(s) * scale;
    const float mn = fmaxf(m, s), cf = __expf(m - mn), p = __expf(s - mn);
    l = l * cf + p;
#pragma unroll
    for (int e = 0; e < 4; e++) acc[e] = acc[e] * cf + p * vv[e];
    m = mn;
  }
  __shared__ float sm[4], sl[4], sacc[4][HD];
  if (lane == 0) { sm[w] = m; sl[w] = l; }
#pragma unroll
  for (int e = 0; e < 4; e++) sacc[w][lane * 4 + e] = acc[e];
  __syncthreads();
  const int d = threadIdx.x;
  float M = -INFINITY;
  for (int u = 0; u < 4; u++) M = fmaxf(M, sm[u]);
  float L = 0.f, A = 0.f;
  for (int u = 0; u < 4; u++) {
    if (sm[u] == -INFINITY) continue;
    const float f = __expf(sm[u] - M);
    L += sl[u] * f;
    A += sacc[u][d] * f;
  }
  out[(size_t)i * H * HD + h * HD + d] = __float2half(round_bf16(A / L));
}

__global__ void swiglu(const float* __restrict__ g, const float* __restrict__ u, int n, __half* __restrict__ out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float a = round_bf16(g[i]), b = round_bf16(u[i]);
  out[i] = __float2half(round_bf16(round_bf16(a / (1.f + __expf(-a))) * b));
}

// rows 1..7 of every block (the draft positions), RMSNorm with weight w -> f16 [blocks * 7][D]. grid blocks * 7, block 256
__global__ void rmsnorm_drafts(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, float eps,
                               __half* __restrict__ out_h) {
  __shared__ float sh[32];
  const int r = blockIdx.x, src = (r / (Dflash2::B - 1)) * Dflash2::B + 1 + r % (Dflash2::B - 1);
  const float* xr = x + (size_t)src * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out_h[(size_t)r * D + i] = __float2half(round_bf16(xr[i] * rs) * bf(w[i]));
}

// block rows: row 0 = embed(tok), rows 1..7 = embed(MASK) (ids [blocks][8]). grid blocks * 8, block 256
__global__ void embed_block(const __nv_bfloat16* __restrict__ E, const int* __restrict__ ids, float* __restrict__ x) {
  const int r = blockIdx.x, id = ids[r];
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[(size_t)r * D + i] = bf(E[(size_t)id * D + i]);
}

__global__ void bf16_to_half(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __float2half(bf(in[i]));
}

// greedy selector walk (spec 5): slot e (position P+1+e), candidates (value, id) descending; score(c) = U[c] +
// sum_j A[prev][j] hp[e][j] B[cand_c][j]; pick = argmax (lowest index on ties); conf = softmax(score)[pick].
// grid blocks, block 256 (8 warps x 2 candidates)
__global__ void select_walk(const float* __restrict__ cand, const float* __restrict__ hp, const __nv_bfloat16* __restrict__ A,
                            const __nv_bfloat16* __restrict__ Bc, const int* __restrict__ tok, int slots_n,
                            int* __restrict__ out, float* __restrict__ conf) {
  constexpr int K = Dflash2::TOPK, R = Dflash2::RANK;
  {   // several blocks: grid x = blocks, each walks its own 7 slots
    const int b = blockIdx.x;
    cand += (size_t)b * slots_n * K * 2; hp += (size_t)b * slots_n * R; tok += (size_t)b * Dflash2::B;
    out += (size_t)b * slots_n; conf += (size_t)b * slots_n;
  }
  __shared__ float S[K];
  __shared__ int prev;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (threadIdx.x == 0) prev = tok[0];
  __syncthreads();
  for (int e = 0; e < slots_n; e++) {
    const float* ce = cand + (size_t)e * K * 2;
    for (int c = w; c < K; c += 8) {
      const int id = __float_as_int(ce[2 * c + 1]);
      float s = 0.f;
      if (id >= 0 && id != 0x7fffffff)
        for (int j = lane; j < R; j += 32)
          s += bf(A[(size_t)prev * R + j]) * hp[(size_t)e * R + j] * bf(Bc[(size_t)id * R + j]);
      s = ops::warp_sum(s);
      if (lane == 0) S[c] = ce[2 * c] + s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int c = 1; c < K; c++) if (S[c] > S[best]) best = c;
      float z = 0.f;
      for (int c = 0; c < K; c++) z += __expf(S[c] - S[best]);
      out[e] = __float_as_int(ce[2 * best + 1]);
      conf[e] = 1.f / z;
      prev = out[e];
    }
    __syncthreads();
  }
}


// top-16 of two descending (value, id) lists per row (ties: lower id), into a. grid 1, block rows
__global__ void merge_cand(float* __restrict__ a, const float* __restrict__ b) {
  constexpr int K = Dflash2::TOPK;
  float* ra = a + (size_t)threadIdx.x * K * 2;
  const float* rb = b + (size_t)threadIdx.x * K * 2;
  float v[K], id[K];
  int i = 0, j = 0;
  for (int o = 0; o < K; o++) {
    const float va = ra[2 * i], vb = rb[2 * j];
    const int ia = __float_as_int(ra[2 * i + 1]), ib = __float_as_int(rb[2 * j + 1]);
    const bool take_a = va > vb || (va == vb && ia < ib);
    if (take_a) { v[o] = va; id[o] = ra[2 * i + 1]; i++; } else { v[o] = vb; id[o] = rb[2 * j + 1]; j++; }
  }
  for (int o = 0; o < K; o++) { ra[2 * o] = v[o]; ra[2 * o + 1] = id[o]; }
}

// ---- NVFP4 quantization at load (tools/vpack.py quantize_nvfp4 + pack_fragment numerics, on the GPU) ----
__global__ void absmax(const __nv_bfloat16* __restrict__ w, int rows, int cols, int ld, unsigned* __restrict__ out) {
  float m = 0.f;
  const size_t n = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(bf(w[(i / cols) * ld + i % cols])));
  m = ops::warp_max(m);
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));   // non-negative floats order as uints
}

__device__ __forceinline__ uint8_t e2m1_code(float q) {   // nearest E2M1 (saturating at 6), ties to the even code
  const float a = fabsf(q);
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;
  idx = min(idx, 7);
  return (uint8_t)(idx | (q < 0.f ? 8 : 0));
}

// one block per tile (mt, kt) = rows mt*16..+15 x k kt*64..+63; thread (rr, j) = row rr, 16-block j. grid (k/64, n/16), block 64
__global__ void quant_fp4_tiles(const __nv_bfloat16* __restrict__ w, int ld, const unsigned* __restrict__ amax,
                                uint8_t* __restrict__ wq, uint8_t* __restrict__ sq) {
  const int kt = blockIdx.x, mt = blockIdx.y, KT = gridDim.x, rr = threadIdx.x >> 2, j = threadIdx.x & 3;
  float s2 = __uint_as_float(*amax) / (6.f * 448.f);
  if (s2 == 0.f) s2 = 1.f / (6.f * 448.f);
  const __nv_bfloat16* src = w + (size_t)(mt * 16 + rr) * ld + kt * 64 + j * 16;
  float v[16], bm = 0.f;
#pragma unroll
  for (int e = 0; e < 16; e++) { v[e] = bf(src[e]); bm = fmaxf(bm, fabsf(v[e])); }
  const __nv_fp8_e4m3 sc(bm / 6.f / s2);   // round to nearest even, saturating
  float scf = (float)sc * s2;
  if (scf == 0.f) scf = 1.f;
  const size_t tile = (size_t)mt * KT + kt;
  sq[tile * 64 + rr * 4 + j] = sc.__x;
  const int g = rr & 7, rhi = rr >> 3;
#pragma unroll
  for (int e = 0; e < 16; e += 2) {   // k-in-16 e, e+1 -> one byte: 2t + 8*hi8 = e
    const int hi8 = e >> 3, t = (e & 7) >> 1, b = rhi + 2 * hi8, lane = g * 4 + t;
    const uint8_t lo = e2m1_code(v[e] / scf), hi = e2m1_code(v[e + 1] / scf);
    wq[tile * 512 + lane * 16 + j * 4 + b] = (uint8_t)(lo | (hi << 4));
  }
}
}  // namespace df

const __nv_bfloat16* Dflash2::load(const std::string& name, const std::vector<int64_t>& shape) {
  const SafeTensors& st = *static_cast<SafeTensors*>(name == "lm_head.weight" ? stt_ : sts_);
  const TensorInfo& t = st.get(name);
  VE_CHECK(t.dtype == DType::BF16 && t.shape == shape, "dflash2: %s: unexpected dtype / shape", name.c_str());
  void* p = arena_.alloc(t.nbytes);
  loader_.read_to_device(t.file, t.offset, t.nbytes, p);
  weight_bytes_ += t.nbytes;
  return static_cast<const __nv_bfloat16*>(p);
}

Dflash2::DM Dflash2::load_dm(const std::string& name, int n, int k, int row0, int nr, int col0, int nc) {
  if (nr < 0) nr = n;
  if (nc < 0) nc = k;
  DM m;
  m.n = nr; m.k = nc;
  const SafeTensors& st = *static_cast<SafeTensors*>(name == "lm_head.weight" ? stt_ : sts_);
  const TensorInfo& t = st.get(name);
  VE_CHECK(t.dtype == DType::BF16 && t.shape == std::vector<int64_t>({n, k}) && nr % 16 == 0 && nc % 64 == 0 &&
           row0 + nr <= n && col0 + nc <= k, "dflash2: %s: unexpected dtype / shape / slice", name.c_str());
  // the rows of the slice (contiguous), then the column range inside them
  const uint64_t rb = (uint64_t)k * 2;
  void* tmp;
  VE_CUDA(cudaMalloc(&tmp, (size_t)nr * rb));
  loader_.read_to_device(t.file, t.offset + (uint64_t)row0 * rb, (uint64_t)nr * rb, tmp);
  const auto* w = static_cast<const __nv_bfloat16*>(tmp) + col0;
  if (!fp4_) {
    auto* dst = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)nr * nc * 2));
    VE_CUDA(cudaMemcpy2DAsync(dst, (size_t)nc * 2, w, rb, (size_t)nc * 2, nr, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    VE_CUDA(cudaFree(tmp));
    m.bf = dst;
    weight_bytes_ += (size_t)nr * nc * 2;
    return m;
  }
  unsigned* amax;
  VE_CUDA(cudaMalloc(&amax, 4));
  VE_CUDA(cudaMemsetAsync(amax, 0, 4, st_));
  df::absmax<<<1024, 256, 0, st_>>>(w, nr, nc, k, amax);
  uint8_t* wq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 2));
  uint8_t* sq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 16));
  df::quant_fp4_tiles<<<dim3(nc / 64, nr / 16), 64, 0, st_>>>(w, k, amax, wq, sq);
  unsigned a = 0;
  VE_CUDA(cudaMemcpyAsync(&a, amax, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaFree(tmp));
  VE_CUDA(cudaFree(amax));
  float am;
  std::memcpy(&am, &a, 4);
  m.f4.w = wq; m.f4.s = sq; m.f4.n = nr; m.f4.k = nc;
  m.f4.scale2 = am > 0.f ? am / (6.f * 448.f) : 1.f / (6.f * 448.f);
  weight_bytes_ += (size_t)nr * nc / 2 + (size_t)nr * nc / 16;
  return m;
}

Dflash2::Dflash2(const std::string& dir, const std::string& target_dir, const __nv_bfloat16* embed, int vocab, int slots,
                 Arena& arena, Loader& loader, cudaStream_t st, int rank, int tp, Comm* comm)
    : dir_(dir), arena_(arena), loader_(loader), st_(st), embed_(embed), vocab_(vocab), slots_(slots), rank_(rank), tp_(tp),
      comm_(comm) {
  VE_CHECK(tp == 1 || (tp == 2 && comm), "dflash2: tp %d", tp);
  Hl_ = H / tp; HKVl_ = HKV / tp; Fl_ = F / tp; Vl_ = vocab / tp;
  VE_CHECK(Vl_ * tp == vocab && Vl_ % 16 == 0, "dflash2: vocab %d over %d ranks", vocab, tp);
  const int r = rank;
  if (const char* e = std::getenv("VE_DFLASH_BF16")) fp4_ = std::atoi(e) == 0;
  auto* sts = new SafeTensors(dir);
  auto* stt = new SafeTensors(target_dir);
  sts_ = sts; stt_ = stt;
  for (int l = 0; l < NL; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer y;
    y.in_norm = load(p + "input_layernorm.weight", {D});
    y.post_norm = load(p + "post_attention_layernorm.weight", {D});
    y.q_norm = load(p + "self_attn.q_norm.weight", {HD});
    y.k_norm = load(p + "self_attn.k_norm.weight", {HD});
    y.wq = load_dm(p + "self_attn.q_proj.weight", H * HD, D, r * Hl_ * HD, Hl_ * HD);
    y.wk = load_dm(p + "self_attn.k_proj.weight", HKV * HD, D, r * HKVl_ * HD, HKVl_ * HD);
    y.wv = load_dm(p + "self_attn.v_proj.weight", HKV * HD, D, r * HKVl_ * HD, HKVl_ * HD);
    y.wo = load_dm(p + "self_attn.o_proj.weight", D, H * HD, 0, -1, r * Hl_ * HD, Hl_ * HD);
    y.wg = load_dm(p + "mlp.gate_proj.weight", F, D, r * Fl_, Fl_);
    y.wu = load_dm(p + "mlp.up_proj.weight", F, D, r * Fl_, Fl_);
    y.wd = load_dm(p + "mlp.down_proj.weight", D, F, 0, -1, r * Fl_, Fl_);
    y.a_base = load(p + "attention_conv.base_kernel", {2, 2, D});
    y.a_kp = load_dm(p + "attention_conv.kernel_projection.weight", KP, D);
    y.m_base = load(p + "mlp_conv.base_kernel", {2, 2, D});
    y.m_kp = load_dm(p + "mlp_conv.kernel_projection.weight", KP, D);
    L_.push_back(y);
  }
  fc_ = load_dm("fc.weight", D, NTAP * D);
  hidden_norm_ = load("hidden_norm.weight", {D});
  norm_ = load("norm.weight", {D});
  if (rank == 0) {   // the selector walks on rank 0 only
    hp_w_ = load_dm("candidate_selector.hidden_projection.weight", RANK, D);
    codeA_ = load("candidate_selector.predecessor_codebook", {vocab, RANK});
    codeB_ = load("candidate_selector.successor_codebook", {vocab, RANK});
  }
  lm_head_ = load_dm("lm_head.weight", vocab, D, r * Vl_, Vl_);
  set_st_attrs(std::make_integer_sequence<int, 24>{});
  auto falloc = [&](size_t n) { float* p = static_cast<float*>(arena_.alloc(n * 4)); VE_CUDA(cudaMemset(p, 0, n * 4)); return p; };
  auto halloc = [&](size_t n) { return static_cast<__half*>(arena_.alloc(n * 2)); };
  const size_t ring = (size_t)slots * NL * RING * HKVl_ * HD;
  ck_ = static_cast<__nv_bfloat16*>(arena_.alloc(ring * 2));
  cv_ = static_cast<__nv_bfloat16*>(arena_.alloc(ring * 2));
  constexpr int RB = NBMAX * B, RD = NBMAX * (B - 1);   // block rows / draft rows of NBMAX blocks
  x_ = falloc(RB * D); u_ = falloc(RB * D); t_ = falloc(RB * D); kd_ = falloc(RB * KP); q_ = falloc((size_t)RB * Hl_ * HD);
  kb_ = falloc((size_t)RB * HKVl_ * HD); vb_ = falloc((size_t)RB * HKVl_ * HD); o_ = falloc(RB * D); g_ = falloc((size_t)RB * Fl_);
  up_ = falloc((size_t)RB * Fl_);
  logits_ = falloc((size_t)RD * Vl_); cand_ = falloc(RD * TOPK * 2); cand_peer_ = falloc(RD * TOPK * 2);
  hp_ = falloc(RD * RANK);
  uh_ = halloc(RB * D); ah_ = halloc((size_t)RB * Hl_ * HD); acth_ = halloc((size_t)RB * Fl_); hh_ = halloc((size_t)RD * D);
  tok_dev_ = static_cast<int*>(arena_.alloc((RB + 2 * NBMAX) * 4));   // ids [blocks][8], then P [blocks], slots [blocks]
  par_dev_ = tok_dev_ + RB;
  slot_dev_ = par_dev_ + NBMAX;
  out_dev_ = static_cast<int*>(arena_.alloc(RD * 4));
  conf_dev_ = falloc(RD);
  tapsh_ = halloc((size_t)ABSORB_MAX * NTAP * D);
  cproj_ = falloc((size_t)ABSORB_MAX * D);
  ckv_ = falloc((size_t)ABSORB_MAX * HKVl_ * HD);
  ch_ = halloc((size_t)ABSORB_MAX * D);
  VE_CUDA(cudaStreamSynchronize(st_));
  std::fprintf(stderr, "[dflash2] %s: %.2f GB on rank %d of %d (%s, with the target's lm_head), context ring %.1f MB, %d slot(s)\n",
               dir.c_str(), weight_bytes_ / 1e9, rank, tp, fp4_ ? "nvfp4" : "bf16", ring * 4 / 1e6, slots);
}

// y[rows][N] = W x (f16 activations, fp32 out). NVFP4: the direct GEMV (rows <= 32 per launch, the weights read once
// per launch); bf16: warp-per-row GEMV, 32-row chunks share activations
void Dflash2::gemv(const DM& W, const __half* x, float* y, int rows) {
  const int N = W.n, K = W.k;
  int r0 = 0;
  if (W.bf) {
    const dim3 g((N + 7) / 8);
    for (; rows - r0 >= 32; r0 += 32) ops::bf16_gemv_shared<32><<<g, 256, 0, st_>>>(W.bf, x + (size_t)r0 * K, y + (size_t)r0 * N, N, K);
    for (; rows - r0 >= 8; r0 += 8) ops::bf16_gemv<8><<<g, 256, 0, st_>>>(W.bf, x + (size_t)r0 * K, y + (size_t)r0 * N, N, K);
    const __half* xr = x + (size_t)r0 * K;
    float* yr = y + (size_t)r0 * N;
    switch (rows - r0) {
#define VE_G(n) case n: ops::bf16_gemv<n><<<g, 256, 0, st_>>>(W.bf, xr, yr, N, K); break;
      VE_G(1) VE_G(2) VE_G(3) VE_G(4) VE_G(5) VE_G(6) VE_G(7)
#undef VE_G
      default: break;
    }
    return;
  }
  const dim3 g(N / 16);
  if (rows > 8 && rows <= 32) {   // one pass over the weights (staged activations, fp4_gemm_dense_st)
    switch (rows) {
#define VE_S(n) case n: { constexpr int MT = n > 16 ? 4 : 2;                                                                \
      fp4_gemm_dense_st<n, MT><<<(N / 16 + MT - 1) / MT, 128 * MT, fp4_st_smem<n, MT>(), st_>>>(W.f4, x, y); break; }
      VE_S(9) VE_S(10) VE_S(11) VE_S(12) VE_S(13) VE_S(14) VE_S(15) VE_S(16) VE_S(17) VE_S(18) VE_S(19) VE_S(20)
      VE_S(21) VE_S(22) VE_S(23) VE_S(24) VE_S(25) VE_S(26) VE_S(27) VE_S(28) VE_S(29) VE_S(30) VE_S(31) VE_S(32)
#undef VE_S
      default: break;
    }
    return;
  }
  for (; rows - r0 >= 32; r0 += 32)
    fp4_gemm_dense<32><<<g, FP4_THREADS, fp4_direct_smem<32>(), st_>>>(W.f4, x + (size_t)r0 * K, y + (size_t)r0 * N);
  for (; rows - r0 >= 8; r0 += 8)
    fp4_gemm_dense<8><<<g, FP4_THREADS, fp4_direct_smem<8>(), st_>>>(W.f4, x + (size_t)r0 * K, y + (size_t)r0 * N);
  const __half* xr = x + (size_t)r0 * K;
  float* yr = y + (size_t)r0 * N;
  switch (rows - r0) {
#define VE_G(n) case n: fp4_gemm_dense<n><<<g, FP4_THREADS, fp4_direct_smem<n>(), st_>>>(W.f4, xr, yr); break;
    VE_G(1) VE_G(2) VE_G(3) VE_G(4) VE_G(5) VE_G(6) VE_G(7)
#undef VE_G
    default: break;
  }
}

void Dflash2::absorb(int slot, const __nv_bfloat16* taps, int n, int pos0) {
  if (n <= 0) return;
  if (n > ABSORB_MAX) { taps += (size_t)(n - ABSORB_MAX) * NTAP * D; pos0 += n - ABSORB_MAX; n = ABSORB_MAX; }   // the window
  df::bf16_to_half<<<1024, 256, 0, st_>>>(taps, tapsh_, (size_t)n * NTAP * D);
  gemv(fc_, tapsh_, cproj_, n);
  df::rmsnorm<<<n, 256, 0, st_>>>(cproj_, D, hidden_norm_, D, 1e-5f, nullptr, ch_);
  const size_t lsz = (size_t)RING * HKVl_ * HD;
  for (int l = 0; l < NL; l++) {
    __nv_bfloat16* rk = ck_ + ((size_t)slot * NL + l) * lsz;
    __nv_bfloat16* rv = cv_ + ((size_t)slot * NL + l) * lsz;
    gemv(L_[l].wk, ch_, ckv_, n);
    df::head_norm_rope<<<dim3(HKVl_, n), HD, 0, st_>>>(ckv_, L_[l].k_norm, HKVl_, pos0, rk);
    gemv(L_[l].wv, ch_, ckv_, n);
    df::v_to_ring<<<n, 256, 0, st_>>>(ckv_, HKVl_ * HD, pos0, rv);
  }
}

void Dflash2::layer_forward(int l, int nb) {
  const Layer& y = L_[l];
  const size_t lsz = (size_t)RING * HKVl_ * HD;
  const __nv_bfloat16* rk = ck_ + (size_t)l * lsz;   // slot 0's ring of this layer; slots NL * lsz apart
  const __nv_bfloat16* rv = cv_ + (size_t)l * lsz;
  const int R = nb * B;
  const dim3 cg(D / 256, R);
  // attention sub-block: dynamic kernels from the normed input, conv before (side 0) and after (side 1)
  df::rmsnorm<<<R, 256, 0, st_>>>(x_, D, y.in_norm, D, 1e-5f, u_, uh_);
  gemv(y.a_kp, uh_, kd_, R);
  df::conv2<<<cg, 256, 0, st_>>>(u_, kd_, y.a_base, 0, nullptr, t_, uh_);
  gemv(y.wq, uh_, q_, R);
  gemv(y.wk, uh_, kb_, R);
  gemv(y.wv, uh_, vb_, R);
  df::head_norm_rope<<<dim3(Hl_, R), HD, 0, st_>>>(q_, y.q_norm, Hl_, 0, nullptr, par_dev_);
  df::head_norm_rope<<<dim3(HKVl_, R), HD, 0, st_>>>(kb_, y.k_norm, HKVl_, 0, nullptr, par_dev_);
  df::attn<<<dim3(Hl_, R), 128, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_);
  gemv(y.wo, ah_, o_, R);
  if (tp_ > 1) comm_->allreduce(o_, (size_t)R * D, st_);   // the heads' partial sums
  df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.a_base, 1, x_, x_, nullptr);
  // MLP sub-block
  df::rmsnorm<<<R, 256, 0, st_>>>(x_, D, y.post_norm, D, 1e-5f, u_, uh_);
  gemv(y.m_kp, uh_, kd_, R);
  df::conv2<<<cg, 256, 0, st_>>>(u_, kd_, y.m_base, 0, nullptr, t_, uh_);
  gemv(y.wg, uh_, g_, R);
  gemv(y.wu, uh_, up_, R);
  df::swiglu<<<(R * Fl_ + 255) / 256, 256, 0, st_>>>(g_, up_, R * Fl_, acth_);
  gemv(y.wd, acth_, o_, R);
  if (tp_ > 1) comm_->allreduce(o_, (size_t)R * D, st_);
  df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.m_base, 1, x_, x_, nullptr);
}

// the forward of nb blocks (+ merge / selector on rank 0) as one CUDA graph per block count: the token ids, the blocks'
// P and slots come from device memory (tok_dev_ / par_dev_ / slot_dev_), so a replay serves every round
// (VE_DFLASH_GRAPH=0: eager). The weights are read once for all blocks.
void Dflash2::draft_kernels(int nb) {
  const int RD = nb * (B - 1);
  df::embed_block<<<nb * B, 256, 0, st_>>>(embed_, tok_dev_, x_);
  for (int l = 0; l < NL; l++) layer_forward(l, nb);
  df::rmsnorm_drafts<<<RD, 256, 0, st_>>>(x_, norm_, 1e-5f, hh_);   // rows 1..7 of each block
  gemv(lm_head_, hh_, logits_, RD);
  ops::topk_rows<<<RD, 1024, 0, st_>>>(logits_, Vl_, rank_ * Vl_, TOPK, cand_);
  if (tp_ > 1) {   // both ranks' lists; rank 0 merges and walks
    comm_->exchange(cand_, cand_peer_, (size_t)RD * TOPK * 2, st_);
    if (rank_ != 0) return;
    df::merge_cand<<<1, RD, 0, st_>>>(cand_, cand_peer_);
  }
  gemv(hp_w_, hh_, hp_, RD);
  df::select_walk<<<nb, 256, 0, st_>>>(cand_, hp_, codeA_, codeB_, tok_dev_, B - 1, out_dev_, conf_dev_);
}

int Dflash2::draft_multi(const int* slots, const int* toks, const int* P, int nb, int* out, float* conf) {
  static const bool use_graph = [] { const char* e = std::getenv("VE_DFLASH_GRAPH"); return !e || std::atoi(e); }();
  VE_CHECK(nb >= 1 && nb <= NBMAX, "dflash2: %d blocks (1..%d)", nb, NBMAX);
  int ids[NBMAX * B + 2 * NBMAX];
  for (int b = 0; b < nb; b++) {
    ids[b * B] = toks[b];
    for (int i = 1; i < B; i++) ids[b * B + i] = MASK;
  }
  for (int b = 0; b < NBMAX; b++) {
    ids[NBMAX * B + b] = b < nb ? P[b] : 0;
    ids[NBMAX * B + NBMAX + b] = b < nb ? slots[b] : 0;
  }
  VE_CUDA(cudaMemcpyAsync(tok_dev_, ids, nb * B * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(par_dev_, ids + NBMAX * B, 2 * NBMAX * 4, cudaMemcpyHostToDevice, st_));
  if (!use_graph) {
    draft_kernels(nb);
  } else {
    if (!graphs_[nb - 1]) {
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      draft_kernels(nb);
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&graphs_[nb - 1], g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(graphs_[nb - 1], st_));
  }
  if (rank_ != 0) { VE_CUDA(cudaStreamSynchronize(st_)); return 0; }
  VE_CUDA(cudaMemcpyAsync(out, out_dev_, nb * (B - 1) * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(conf, conf_dev_, nb * (B - 1) * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return B - 1;
}

int Dflash2::draft(int slot, int tok, int P, int* out, float* conf) { return draft_multi(&slot, &tok, &P, 1, out, conf); }

void Dflash2::ctx_copy(int slot, void* buf, bool save) {
  const size_t half = ctx_bytes() / 2, off = (size_t)slot * NL * RING * HKVl_ * HD;
  uint8_t* b = static_cast<uint8_t*>(buf);
  if (save) {
    VE_CUDA(cudaMemcpyAsync(b, ck_ + off, half, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(b + half, cv_ + off, half, cudaMemcpyDeviceToDevice, st_));
  } else {
    VE_CUDA(cudaMemcpyAsync(ck_ + off, b, half, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(cv_ + off, b + half, half, cudaMemcpyDeviceToDevice, st_));
  }
}

}  // namespace ve
