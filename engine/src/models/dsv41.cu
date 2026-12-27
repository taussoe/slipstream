#include "models/dsv41.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <sys/uio.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/io_uring.h>

#include "comm/comm.h"
#include "core/check.h"
#include "core/l2_pin.cuh"
#include "kernels/dsv41_ops.cuh"
#include "kernels/exl3.cuh"
#include "kernels/dsv41_x3.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/moe_grouped.cuh"
#include "kernels/ops.cuh"
#include "models/pfile.cuh"

namespace ve {

using ds::D;
using ds::LAT;
using bf16 = __nv_bfloat16;

// A/B (VE_DS_NO_DEC=1): small steps through the prefill kernels (the grouped MoE, gemm_wide2), as the first version
static bool no_dec() {
  static const bool v = std::getenv("VE_DS_NO_DEC") != nullptr;
  return v;
}

// consecutive 256-byte aligned buffers carved from one allocation
struct Carve {
  uint8_t* base;
  size_t off = 0;
  template <class T> T* take(size_t n) {
    off = (off + 255) / 256 * 256;
    T* p = reinterpret_cast<T*>(base + off);
    off += n * sizeof(T);
    return p;
  }
};

static void* dz(Arena& a, size_t bytes) {
  void* p = a.alloc(bytes);
  VE_CUDA(cudaMemset(p, 0, bytes));
  return p;
}

// RoPE frequencies of the reference's precompute_freqs_cis (dim 64): YaRN when orig > 0; position p's (cos, sin) of
// pair i are (cos(float(p) * f[i]), sin(..)) in float (Dsv41::rope_fill)
static std::vector<float> rope_freqs(double base, int orig, double factor, double beta_fast, double beta_slow) {
  const int dim = ds::RD;
  std::vector<float> f(dim / 2);
  for (int i = 0; i < dim / 2; i++) f[i] = (float)(1.0 / std::pow(base, (double)(2 * i) / dim));
  if (orig > 0) {
    auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(corr(beta_fast)), 0.0), high = std::min(std::ceil(corr(beta_slow)), (double)dim - 1);
    for (int i = 0; i < dim / 2; i++) {
      const float ramp = std::min(1.f, std::max(0.f, (float)((i - low) / std::max(high - low, 1e-3))));
      const float smooth = 1.f - ramp;
      f[i] = f[i] / (float)factor * (1.f - smooth) + f[i] * smooth;
    }
  }
  return f;
}

// the positions [a, b) into the RoPE rings (tables 0, 1): the ring holds [rope_lo_, rope_hi_); new positions are
// computed into the pinned mirror and copied (stream-ordered: before the step's kernels or graph)
void Dsv41::rope_fill(int a, int b) {
  a = std::max(a, 0);
  if (a >= rope_lo_ && b <= rope_hi_) return;
  if (a < rope_lo_ || a > rope_hi_) rope_lo_ = rope_hi_ = a;   // a jump: start over at a
  VE_CHECK(b - a <= rope_n_, "rope_fill: %d positions > ring %d", b - a, rope_n_);
  constexpr int H = ds::RD / 2;
  for (int p = rope_hi_; p < b; p++)
    for (int t = 0; t < 2; t++)
      for (int i = 0; i < H; i++) {
        const float x = (float)p * rope_f_[t][i];
        rope_h_[((size_t)t * rope_n_ + (p & (rope_n_ - 1))) * H + i] = make_float2(std::cos(x), std::sin(x));
      }
  for (int p = rope_hi_; p < b;) {   // contiguous slot runs
    const int s0 = p & (rope_n_ - 1), n = std::min(b - p, rope_n_ - s0);
    for (int t = 0; t < 2; t++)
      VE_CUDA(cudaMemcpyAsync((t ? rope1_ : rope0_) + (size_t)s0 * H, rope_h_ + ((size_t)t * rope_n_ + s0) * H,
                              (size_t)n * H * sizeof(float2), cudaMemcpyHostToDevice, st_));
    p += n;
  }
  rope_hi_ = b;
  rope_lo_ = std::max(rope_lo_, b - rope_n_);
}

Mx8Matrix Dsv41::mx8(const std::string& name) const {
  const VTensor& w = vb_.get(name + ".mx8");
  const VTensor& s = vb_.get(name + ".mx8s");
  Mx8Matrix m;
  m.w = static_cast<const uint8_t*>(w.dev);
  m.s = static_cast<const uint8_t*>(s.dev);
  m.n = (int)w.shape[0];
  m.k = (int)w.shape[1];
  return m;
}

// a decode step's Engram reads (24) through io_uring: submitted together, each READV straight into the staging, a
// layer published as soon as its reads completed (the thread pool's wake-ups and check-ins took ~1.2 ms per batch)
struct Dsv41::Uring {
  int fd = -1;
  unsigned n = 0;
  unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
  unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
  io_uring_sqe* sqes = nullptr;
  io_uring_cqe* cqes = nullptr;
  void *sq_ptr = nullptr, *cq_ptr = nullptr;
  size_t sq_sz = 0, cq_sz = 0, sqe_sz = 0;
  std::vector<iovec> iov;
  bool init(unsigned entries) {
    io_uring_params p{};
    fd = (int)::syscall(__NR_io_uring_setup, entries, &p);
    if (fd < 0) return false;
    n = p.sq_entries;
    sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    sqe_sz = p.sq_entries * sizeof(io_uring_sqe);
    void* se = ::mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || se == MAP_FAILED) return false;
    auto at = [](void* b, unsigned off) { return reinterpret_cast<unsigned*>(static_cast<char*>(b) + off); };
    sq_head = at(sq_ptr, p.sq_off.head); sq_tail = at(sq_ptr, p.sq_off.tail); sq_mask = at(sq_ptr, p.sq_off.ring_mask);
    sq_array = at(sq_ptr, p.sq_off.array);
    cq_head = at(cq_ptr, p.cq_off.head); cq_tail = at(cq_ptr, p.cq_off.tail); cq_mask = at(cq_ptr, p.cq_off.ring_mask);
    sqes = static_cast<io_uring_sqe*>(se);
    cqes = reinterpret_cast<io_uring_cqe*>(static_cast<char*>(cq_ptr) + p.cq_off.cqes);
    iov.resize(2 * (size_t)n);
    return true;
  }
  ~Uring() {
    if (sqes) ::munmap(sqes, sqe_sz);
    if (sq_ptr && sq_ptr != MAP_FAILED) ::munmap(sq_ptr, sq_sz);
    if (cq_ptr && cq_ptr != MAP_FAILED) ::munmap(cq_ptr, cq_sz);
    if (fd >= 0) ::close(fd);
  }
  // jobs [0, split) and [split, size): done(0) / done(1) once each part's reads completed (size <= n). submit()
  // queues them without waiting (the kernel and the NVMe work while the host launches the step); complete() reaps
  unsigned pend = 0;
  size_t pend_split = 0;
  template <class F> void run(const std::vector<EngRead>& js, size_t split, F&& done) {
    if (js.size() > n) { run_big(js, split, done); return; }
    submit(js, split);
    complete(done);
  }
  // any number of reads, n in flight (a prompt chunk's ~100K: the NVMe's queue kept full)
  template <class F> void run_big(const std::vector<EngRead>& js, size_t split, F&& done) {
    std::vector<unsigned> free_slots(n);
    for (unsigned i = 0; i < n; i++) free_slots[i] = n - 1 - i;
    size_t next = 0, got = 0, left[2] = {split, js.size() - split};
    if (!left[0]) done(0);
    if (!left[1]) done(1);
    while (got < js.size()) {
      unsigned queued = 0, tail = *sq_tail;
      for (; next < js.size() && !free_slots.empty(); next++, queued++) {
        const unsigned sl = free_slots.back();
        free_slots.pop_back();
        const EngRead& j = js[next];
        iov[2 * sl] = {j.q, 256};
        iov[2 * sl + 1] = {j.s, 8};
        const unsigned idx = tail & *sq_mask;
        io_uring_sqe& e = sqes[idx];
        std::memset(&e, 0, sizeof e);
        e.opcode = IORING_OP_READV;
        e.fd = j.fd;
        e.addr = reinterpret_cast<uint64_t>(&iov[2 * sl]);
        e.len = 2;
        e.off = (uint64_t)j.off;
        e.user_data = (uint64_t)next << 16 | sl;
        sq_array[idx] = idx;
        tail++;
      }
      __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
      int r;
      do r = (int)::syscall(__NR_io_uring_enter, fd, queued, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      while (r < 0 && errno == EINTR);
      VE_CHECK(r >= 0, "uring: enter (%d)", errno);
      unsigned head = *cq_head;
      const unsigned ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      for (; head != ctail; head++, got++) {
        const io_uring_cqe& c = cqes[head & *cq_mask];
        VE_CHECK(c.res == 264, "engram row read: %d", c.res);
        free_slots.push_back((unsigned)(c.user_data & 0xFFFF));
        const int part = (c.user_data >> 16) < split ? 0 : 1;
        if (--left[part] == 0) done(part);
      }
      __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
    }
  }
  void submit(const std::vector<EngRead>& js, size_t split) {
    const unsigned m = (unsigned)js.size();
    VE_CHECK(m <= n, "uring: %u reads > %u", m, n);
    unsigned tail = *sq_tail;
    for (unsigned i = 0; i < m; i++) {
      const EngRead& j = js[i];
      iov[2 * i] = {j.q, 256};
      iov[2 * i + 1] = {j.s, 8};
      const unsigned idx = tail & *sq_mask;
      io_uring_sqe& e = sqes[idx];
      std::memset(&e, 0, sizeof e);
      e.opcode = IORING_OP_READV;
      e.fd = j.fd;
      e.addr = reinterpret_cast<uint64_t>(&iov[2 * i]);
      e.len = 2;
      e.off = (uint64_t)j.off;
      e.user_data = i;
      sq_array[idx] = idx;
      tail++;
    }
    __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
    int r;
    do r = (int)::syscall(__NR_io_uring_enter, fd, m, 0, 0, nullptr, 0); while (r < 0 && errno == EINTR);
    VE_CHECK(r == (int)m, "uring: submit %d of %u (%d)", r, m, errno);
    pend = m;
    pend_split = split;
  }
  template <class F> void complete(F&& done) {
    const unsigned m = pend;
    const size_t split = pend_split;
    pend = 0;
    size_t left[2] = {split, m - split};
    if (!left[0]) done(0);
    if (!left[1]) done(1);
    unsigned got = 0;
    while (got < m) {
      unsigned head = *cq_head;
      if (head == __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE)) {
        const int r = (int)::syscall(__NR_io_uring_enter, fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
        VE_CHECK(r >= 0 || errno == EINTR, "uring: wait (%d)", errno);
      }
      const unsigned ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      for (; head != ctail; head++, got++) {
        const io_uring_cqe& c = cqes[head & *cq_mask];
        VE_CHECK(c.res == 264, "engram row read: %d", c.res);
        const int part = c.user_data < split ? 0 : 1;
        if (--left[part] == 0) done(part);
      }
      __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
    }
  }
};

Dsv41::Dsv41(const std::string& dense_dir, const std::string& x3_dir, double arena_gb, Comm* comm, int max_pos, int pf_max)
    : arena_((size_t)(arena_gb * 1e9)), vb_(dense_dir, arena_, loader_, {}), comm_(comm), max_pos_(max_pos), pf_max_(pf_max) {
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  const Json& idx = vb_.index();
  VE_CHECK(idx["model"].as_str() == "deepseek_v41", "%s: not a DeepSeek-V4.1 weight set", dense_dir.c_str());
  tp_ = (int)idx["tp"]["size"].as_int();
  rank_ = (int)idx["tp"]["rank"].as_int();
  VE_CHECK(tp_ == 1 || comm_, "tensor parallel weights need a Comm");
  const Json& c = idx["config"];
  L_ = (int)idx["layers"].as_int();
  vocab_ = (int)c["vocab_size"].as_int();
  vocab_local_ = vocab_ / tp_;
  H_ = 64 / tp_;
  G_ = 8 / tp_;
  I_ = 2304 / tp_;
  eps_ = (float)c["norm_eps"].as_double();
  hc_eps_ = (float)c["hc_eps"].as_double();
  route_scale_ = (float)c["route_scale"].as_double();
  limit_ = (float)c["swiglu_limit"].as_double();
  max_pos_ = (max_pos + 255) / 256 * 256;

  vbx_ = std::make_unique<VBin>(x3_dir, arena_, loader_, std::vector<std::string>{});
  VE_CHECK(vbx_->index()["model"].as_str() == "deepseek_v41.exl3_overlay", "%s: not a DeepSeek EXL3 overlay", x3_dir.c_str());
  VE_CHECK(vbx_->index()["tp"]["rank"].as_int() == rank_, "%s: rank differs from %s", x3_dir.c_str(), dense_dir.c_str());
  const std::string cb = vbx_->index()["exl3_cb"].as_str();
  if (const char* e = std::getenv("VE_DS_DX3"); e && *e) {   // dense EXL3 decode copies: a prefix, as VE_EXL3
    std::string d = e;
    if (d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
    d += "_r" + std::to_string(rank_);
    vbd_ = std::make_unique<VBin>(d, arena_, loader_, std::vector<std::string>{});
    VE_CHECK(vbd_->index()["model"].as_str() == "deepseek_v41.dense_x3", "%s: not a DeepSeek dense EXL3 overlay", d.c_str());
    VE_CHECK(vbd_->index()["tp"]["rank"].as_int() == rank_, "%s: rank differs", d.c_str());
    dx_ = true;
  }
  if (const char* e = std::getenv("VE_DS_HEAD3"); e && *e) {   // EXL3 head (tools/dsv41_head_quant.py): a prefix
    std::string d = e;
    if (d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
    d += "_r" + std::to_string(rank_);
    vbh_ = std::make_unique<VBin>(d, arena_, loader_, std::vector<std::string>{});
    VE_CHECK(vbh_->index()["model"].as_str() == "deepseek_v41.dense_x3" && vbh_->index()["tp"]["rank"].as_int() == rank_,
             "%s: not this rank's DeepSeek EXL3 head", d.c_str());
    const uint64_t tb = vbh_->get("head.trellis").bytes, K = vbh_->get("head.suh").bytes / 4, N = vbh_->get("head.svh").bytes / 4;
    const int bits = exl3::infer_bits(tb, K, N);
    VE_CHECK(K == (uint64_t)D && exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits),
             "%s: unexpected EXL3 head shape", d.c_str());
    const exl3::Mat hm{vbh_->dev<uint32_t>("head.trellis"), vbh_->dev<float>("head.suh"), vbh_->dev<float>("head.svh"), bits};
    head3_ = static_cast<exl3::Mat*>(arena_.alloc(sizeof(exl3::Mat)));
    VE_CUDA(cudaMemcpy(head3_, &hm, sizeof hm, cudaMemcpyHostToDevice));
    if (vbh_->has("mk_head.trellis")) {   // the DSpark Markov head (rank 256 -> this rank's vocabulary half)
      const uint64_t mb = vbh_->get("mk_head.trellis").bytes, mk = vbh_->get("mk_head.suh").bytes / 4,
                     mn = vbh_->get("mk_head.svh").bytes / 4;
      const int mbits = exl3::infer_bits(mb, mk, mn);
      VE_CHECK(mn == N && exl3::valid_bits(mbits) && mb == exl3::expected_trellis_bytes(mk, mn, mbits),
               "%s: unexpected EXL3 Markov head", d.c_str());
      const exl3::Mat mm{vbh_->dev<uint32_t>("mk_head.trellis"), vbh_->dev<float>("mk_head.suh"), vbh_->dev<float>("mk_head.svh"), mbits};
      mk3_ = static_cast<exl3::Mat*>(arena_.alloc(sizeof(exl3::Mat)));
      VE_CUDA(cudaMemcpy(mk3_, &mm, sizeof mm, cudaMemcpyHostToDevice));
    }
    const char* hm_main = std::getenv("VE_DS_HEAD3_MAIN");
    head3_main_ = hm_main && std::atoi(hm_main) != 0;
  }
  VE_CHECK(cb == "mcg", "EXL3 codebook %s not supported (mcg only)", cb.c_str());

  std::vector<int> kvs, ids;
  for (auto& v : c["kv_source_layers"].arr) kvs.push_back((int)v.as_int());
  for (auto& v : c["index_source_layers"].arr) ids.push_back((int)v.as_int());
  for (auto& v : c["engram_layer_ids"].arr) eng_layers_.push_back((int)v.as_int());
  const int cand = (int)c["candidate_source_layer"].as_int();
  std::vector<int> ratios;
  for (auto& v : c["compress_ratios"].arr) ratios.push_back((int)v.as_int());

  // ---- weights
  std::vector<exl3::Mat> x3h((size_t)L_ * 3 * XS), dxh((size_t)L_ * DX_N);
  auto dmat = [&](const std::string& n) {   // a dense overlay matrix (K, N from its suh / svh)
    const uint64_t tb = vbd_->get(n + ".trellis").bytes, K = vbd_->get(n + ".suh").bytes / 4, N = vbd_->get(n + ".svh").bytes / 4;
    const int bits = exl3::infer_bits(tb, K, N);
    VE_CHECK(exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits), "%s: unexpected EXL3 shape", n.c_str());
    return exl3::Mat{vbd_->dev<uint32_t>(n + ".trellis"), vbd_->dev<float>(n + ".suh"), vbd_->dev<float>(n + ".svh"), bits};
  };
  layers_.resize(L_);
  int cur_src = -1;
  for (int i = 0; i < L_; i++) {
    Layer& y = layers_[i];
    const std::string p = "L" + std::to_string(i) + ".";
    auto f = [&](const std::string& n) { return vb_.dev<float>(p + n); };
    auto b = [&](const std::string& n) { return vb_.dev<bf16>(p + n); };
    y.ratio = ratios[i];
    y.kv_src = std::find(kvs.begin(), kvs.end(), i) != kvs.end();
    y.idx_src = std::find(ids.begin(), ids.end(), i) != ids.end();
    y.cand_src = i == cand;
    y.uses_cand = cand >= 0 && cand < i && y.idx_src;
    if (y.kv_src) cur_src++;
    y.src = y.ratio ? cur_src : -1;
    for (size_t e = 0; e < eng_layers_.size(); e++)
      if (eng_layers_[e] == i) y.eng = (int)e;
    y.hc_attn = {f("hc_attn_fn"), f("hc_attn_base"), f("hc_attn_scale")};
    y.hc_ffn = {f("hc_ffn_fn"), f("hc_ffn_base"), f("hc_ffn_scale")};
    y.attn_norm = f("attn_norm");
    y.ffn_norm = f("ffn_norm");
    y.wq_a = mx8(p + "attn.wq_a");
    y.q_norm = f("attn.q_norm");
    y.wq_b = mx8(p + "attn.wq_b");
    y.wkv = mx8(p + "attn.wkv");
    y.kv_norm = f("attn.kv_norm");
    y.sink = f("attn.sink");
    y.wo_a = mx8(p + "attn.wo_a");
    y.wo_b = mx8(p + "attn.wo_b");
    if (y.kv_src) {
      y.cmp_wkv = b("attn.cmp_wkv");
      if (y.ratio > 1) y.cmp_wgate = b("attn.cmp_wgate");
      y.cmp_norm = f("attn.cmp_norm");
      y.idx_wk = b("attn.idx_wk");
      y.idx_knorm = f("attn.idx_knorm");
      src_ratio_[cur_src] = y.ratio;
    }
    if (y.idx_src) {
      y.idx_wq_b = mx8(p + "attn.idx_wq_b");
      y.idx_wproj = b("attn.idx_wproj");
    }
    y.gate = b("ffn.gate");
    y.bias = f("ffn.bias");
    if (vb_.has(p + "ffn.bias_vl")) y.bias_vl = f("ffn.bias_vl");
    y.sh13 = mx8(p + "ffn.shared.w13");
    y.sh2 = mx8(p + "ffn.shared.w2");
    if (y.eng >= 0) {
      y.eng_wkv = mx8(p + "engram.wkv");
      y.eng_qk = f("engram.qk");
    }
    for (int k = 0; k < 3; k++) {
      const char* role = k == 0 ? "gate" : k == 1 ? "up" : "down";
      const uint64_t K = k < 2 ? D : I_, N = k < 2 ? I_ : D;
      for (int e = 0; e < ds::NE; e++) {
        const std::string q = p + "mlp.experts." + std::to_string(e) + "." + role + ".";
        const uint64_t tb = vbx_->get(q + "trellis").bytes;
        const int bits = exl3::infer_bits(tb, K, N);
        VE_CHECK(exl3::valid_bits(bits) && tb == exl3::expected_trellis_bytes(K, N, bits), "%s: unexpected EXL3 shape", q.c_str());
        x3h[((size_t)i * 3 + k) * XS + e] = {vbx_->dev<uint32_t>(q + "trellis"), vbx_->dev<float>(q + "suh"),
                                             vbx_->dev<float>(q + "svh"), bits};
      }
    }
    if (dx_) {
      const std::string o = "L" + std::to_string(i) + ".";
      for (int k = 0; k < 3; k++)
        x3h[((size_t)i * 3 + k) * XS + ds::NE] = dmat(o + "ffn.shared." + (k == 0 ? "w1" : k == 1 ? "w3" : "w2"));
      exl3::Mat* m = dxh.data() + (size_t)i * DX_N;
      m[DX_QA] = dmat(o + "attn.wq_a");
      m[DX_KV] = dmat(o + "attn.wkv");
      m[DX_QB] = dmat(o + "attn.wq_b");
      if (layers_[i].idx_src) m[DX_IQB] = dmat(o + "attn.idx_wq_b");
      for (int g = 0; g < G_; g++) m[DX_OA + g] = dmat(o + "attn.wo_a.g" + std::to_string(g));
      m[DX_OB] = dmat(o + "attn.wo_b");
    }
  }
  x3_all_ = static_cast<exl3::Mat*>(arena_.alloc(x3h.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(x3_all_, x3h.data(), x3h.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  for (int i = 0; i < L_; i++) layers_[i].x3 = x3_all_ + (size_t)i * 3 * XS;
  if (dx_) {
    VE_CHECK(G_ == 4, "dense EXL3: %d wo_a groups per rank", G_);
    dx_all_ = static_cast<exl3::Mat*>(arena_.alloc(dxh.size() * sizeof(exl3::Mat)));
    VE_CUDA(cudaMemcpy(dx_all_, dxh.data(), dxh.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
    for (int i = 0; i < L_; i++) layers_[i].dx = dx_all_ + (size_t)i * DX_N;
  }
  if (dx_ || head3_) {   // dmm's slot tables
    const int sl[4] = {0, 1, 2, 3}, ns[2] = {1, G_};
    dslot_ = static_cast<int*>(arena_.alloc(16));
    dns_ = static_cast<int*>(arena_.alloc(8));
    VE_CUDA(cudaMemcpy(dslot_, sl, 16, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(dns_, ns, 8, cudaMemcpyHostToDevice));
  }
  embed_ = vb_.dev<bf16>("embed");
  head_ = vb_.dev<bf16>("head");
  norm_ = vb_.dev<float>("norm");
  if (const char* e = std::getenv("VE_DS_LOOP"); e && *e) loop_load(e);

  // ---- RoPE rings: a step reads positions pos0 - 2 .. pos0 + R + the drafter's block
  rope_f_[0] = rope_freqs(c["rope_theta"].as_double(), 0, 1, 1, 1);
  rope_f_[1] = rope_freqs(c["compress_rope_theta"].as_double(), (int)c["original_seq_len"].as_int(),
                          c["rope_factor"].as_double(), c["beta_fast"].as_double(), c["beta_slow"].as_double());
  rope_n_ = 1;
  while (rope_n_ < pf_max_ + 64) rope_n_ *= 2;
  VE_CUDA(ds::set_rope_mask(rope_n_ - 1));
  nsrc_ = cur_src + 1;
  alloc_seq(max_pos_);   // slot 0 (the others at the end, after the drafter)

  // ---- Engram: hashing constants (host) and this rank's row files
  {
    auto host_i64 = [&](const std::string& n, std::vector<int64_t>& v) {
      const VTensor& t = vb_.get(n);
      v.resize(t.bytes / 8);
      VE_CUDA(cudaMemcpy(v.data(), t.dev, t.bytes, cudaMemcpyDeviceToHost));
    };
    host_i64("engram.token_map", tmap_);
    // <｜deepseek_image｜>: every position of an image span carries it; DEAD (-1) in the n-gram hash, so no n-gram spans
    // an image (ref/dsv41/engram.py NgramHashState; the placeholder occurs nowhere else)
    if (tmap_.size() > (size_t)IMAGE_TOKEN) tmap_[IMAGE_TOKEN] = -1;
    host_i64("engram.mult", mult_);
    host_i64("engram.prime", prime_);
    host_i64("engram.offset", offset_);
    const Json& e = idx["engram"];
    ecol0_ = (int)e["cols"].arr[0].as_int();
    ecol1_ = (int)e["cols"].arr[1].as_int();
    ncol_ = (int)e["ncol"].as_int();
    eng_pad_ = (int)e["pad_id"].as_int();
    for (size_t li = 0; li < eng_layers_.size(); li++) {
      const std::string rf = dense_dir + "/engram_L" + std::to_string(eng_layers_[li]) + ".rows";
      eng_path_[li] = rf;
      eng_fd_[li] = ::open(rf.c_str(), O_RDONLY);
      VE_CHECK(eng_fd_[li] >= 0, "open %s (convert_dsv41.py --part engram, linked next to the dense weights)", rf.c_str());
      ::posix_fadvise(eng_fd_[li], 0, 0, POSIX_FADV_RANDOM);   // 264 B reads: no readahead
      const Json m = Json::parse_file(rf + ".json");
      eng_row0_[li] = m["row0"].as_int();
    }
    const int nc = ecol1_ - ecol0_;
    for (int st = 0; st < 2; st++)
      for (int k = 0; k < 2; k++) {
        VE_CUDA(cudaMallocHost(&exq_h_[st][k], (size_t)pf_max_ * nc * 256));
        VE_CUDA(cudaMallocHost(&exs_h_[st][k], (size_t)pf_max_ * nc * 8));
      }
    VE_CUDA(cudaHostAlloc(&eng_flag_h_, 2 * sizeof(int), cudaHostAllocMapped));
    eng_flag_h_[0] = eng_flag_h_[1] = 0;
    VE_CUDA(cudaHostGetDevicePointer(&eng_flag_d_, eng_flag_h_, 0));
    eng_wseq_ = static_cast<int*>(dz(arena_, 2 * sizeof(int)));
    exq_ = static_cast<uint8_t*>(dz(arena_, (size_t)pf_max_ * nc * 256));
    exs_ = static_cast<uint8_t*>(dz(arena_, (size_t)pf_max_ * nc * 8));
    const char* nt = std::getenv("VE_DS_IO_THREADS");
    // two pools: every worker of a pool takes part in each batch, so a decode step's few reads (24) go to a small one
    // (32 workers there cost decode bench C1 structured 114.6 -> 100.7), a prompt chunk's (~100K) to a large one
    // (15 -> 32 workers: 8K prefill +4 %, the first chunk's reads)
    const char* nd = std::getenv("VE_DS_IO_THREADS_DEC");
    io_ = std::make_unique<IoPool>(nt ? std::atoi(nt) : 32);
    io_dec_ = std::make_unique<IoPool>(nd ? std::atoi(nd) : 15);
    const char* ur = std::getenv("VE_DS_URING");   // 0: the decode pool
    if (!(ur && std::atoi(ur) == 0)) {
      uring_ = std::make_unique<Uring>();
      if (!uring_->init(256)) {
        std::fprintf(stderr, "[dsv41] io_uring unavailable (%d): Engram reads through the thread pool\n", errno);
        uring_.reset();
      }
    }
  }

  // ---- step buffers
  const size_t R = pf_max_;
  // every step buffer is recorded for VE_DS_POISON (all but those carrying state from one step to the next)
  std::vector<std::pair<void*, size_t>> bufs;
  auto rec = [&](void* p, size_t b) { bufs.push_back({p, b}); return p; };
  auto af = [&](size_t n) { return static_cast<float*>(rec(dz(arena_, n * 4), n * 4)); };
  auto ah = [&](size_t n) { return static_cast<__half*>(rec(dz(arena_, n * 2), n * 2)); };
  auto ab = [&](size_t n) { return static_cast<bf16*>(rec(dz(arena_, n * 2), n * 2)); };
  auto ai = [&](size_t n) { return static_cast<int*>(rec(dz(arena_, n * 4), n * 4)); };
  tok_ = ai(R); pos_ = ai(R); sv_ = ai(8);
  h_ = ab(R * 4 * D);
  mix_ = af(R * ds::MIX_KS * (ds::NMIX + 1)); pre_prev_ = af(R * 4); pre_a_ = af(R * 4); pre_f_ = af(R * 4); post_ = af(R * 4); comb_ = af(R * 16);
  x16_ = ah(R * D);
  h16_ = ah(R * std::max<size_t>(4096, I_));
  ve::l2::pin_stream(st_, h_, 16ull << 20, "dsv41");
  // the attention's own buffers and the MoE's share one region: they are never live at once (the drafter's steps run
  // between the target's)
  const size_t moe_np = R * ds::TOPK;
  const size_t att_bytes = (2 * R * H_ * LAT + R * ds::IH * ds::IHD + R * ds::QL + 2 * R * LAT) * 2 + R * ds::IH * ds::IHD +
                           R * ds::IH * 4 + R * LAT * 4 + 10 * 256;
  const size_t moe_bytes = (moe_np * D + moe_np * 3 * I_) * 2 + 4 * 256;
  uint8_t* region = static_cast<uint8_t*>(rec(dz(arena_, std::max(att_bytes, moe_bytes)), std::max(att_bytes, moe_bytes)));
  {
    Carve a{region};
    q_ = a.take<bf16>(R * H_ * LAT);
    o_ = a.take<bf16>(R * H_ * LAT);
    qi_ = a.take<bf16>(R * ds::IH * ds::IHD);
    qr16_ = a.take<__half>(R * ds::QL);
    kvw_ = a.take<bf16>(R * LAT);
    lat_ = a.take<bf16>(R * LAT);
    qc_ = a.take<uint8_t>(R * ds::IH * ds::IHD);
    qe_ = a.take<uint8_t>(R * ds::IH * 4);
    t32b_ = a.take<float>(R * LAT);
    VE_CHECK(a.off <= att_bytes, "attention region");
    Carve m{region};
    // z_ [2][np][I] the gate / up outputs, hp_ [np][I] the down input, xh_ [np][D] the gate's, then the up's input
    // (one GEMM per matrix), then the down GEMM's output (zd_), after post_pairs the shared expert's output (ysh_).
    // y_ (attention / MoE output, [R][D] fp32) is the region's start in both phases: over q_ once wo_b runs (q_ and
    // its alias g16_ are read by then), over z_ once post_pairs runs (z_ is read by mid_pairs)
    z_ = m.take<__half>(moe_np * 2 * I_);
    hp_ = m.take<__half>(moe_np * I_);
    xh_ = m.take<__half>(moe_np * D);
    VE_CHECK(m.off <= moe_bytes, "MoE region");
    ysh_ = reinterpret_cast<float*>(xh_);
    y_ = reinterpret_cast<float*>(region);
    VE_CHECK(R * D * 4 <= moe_np * 2 * I_ * 2 && R * D * 4 <= R * H_ * LAT * 2, "y_ within z_ and q_");
  }
  // wo_a's grouped input [G_][rows][4096]: behind o_ in the region (the indexer's and the window's buffers there are
  // dead once the attention ran), not over q_, which y_ shares: row pieces write y_ while later pieces still group
  {
    Carve a{region};
    a.take<bf16>(R * H_ * LAT);
    a.take<bf16>(R * H_ * LAT);
    g16_ = a.take<__half>(R * G_ * 8 * LAT);
    VE_CHECK(a.off <= std::max(att_bytes, moe_bytes), "g16_ within the region (%zu > %zu)", a.off, std::max(att_bytes, moe_bytes));
  }
  // wq_b (H_ * LAT outputs per row) and Engram's [rows][5 D] projection go through t32_ in row pieces (attention(),
  // engram()), at least a decode step's rows at once
  const size_t t32n = std::max(R * std::max<size_t>({(size_t)ds::IH * ds::IHD, 2 * (size_t)I_, (size_t)G_ * 1024}),
                               (size_t)DEC_R * 5 * D);
  t32n_ = t32n;
  t32_ = af(t32n);
  wh_ = af(R * ds::IH);
  // the indexer's scores go through in row pieces of ipr_ rows (attention()): ~32 MB of scores at most, a decode
  // step's rows at once
  ipr_ = (int)std::min<size_t>(R, std::max<size_t>(DEC_R, ((size_t)8 << 20) / max_pos_));
  sc_ = af((size_t)ipr_ * std::max(max_pos_, ds::CTOPK * ds::CBLK));   // (candidate slots: index_scores with keep)
  const int nb = max_pos_ / ds::CBLK;
  cbs_ = af((size_t)ipr_ * nb);
  ckeep_ = ai(R * ds::CTOPK);   // every row's candidate blocks (layer 20 -> 24 .. 36)
  topk_ = ai(R * ds::ITOPK);
  sa_part_ = af((size_t)DEC_R * H_ * ((ds::WIN + ds::ITOPK) / ds::SA_CH) * LAT);
  sa_ml_ = reinterpret_cast<float2*>(af((size_t)DEC_R * H_ * ((ds::WIN + ds::ITOPK) / ds::SA_CH) * 2));
  logits_ = logits_few_ = af((size_t)DEC_R * vocab_local_);   // a long chunk keeps one row (all_logits: set_all_logits)
  lg_ = af(R * ds::NE);
  const size_t np = R * ds::TOPK;
  pair_e_ = ai(np); pair_w_ = af(np);
  n_groups_ = ai(1); group_expert_ = ai(np + ds::NE); group_off_ = ai(np + ds::NE); group_cnt_ = ai(np + ds::NE);
  pair_list_ = ai(np);
  zd_ = xh_;   // the down GEMM's output: xh_ (gate / up input) is dead by then
  {
    const size_t ms = (size_t)DEC_R * ds::TOPK + 1;   // decode slots (+ the shared expert)
    n_slots_ = ai(1); slot_expert_ = ai(ms); row_slot_ = ai((size_t)DEC_R * (ds::TOPK + 1)); x3_cnt_ = ai(ms);
    x3_rows_ = ai(ms * DEC_R); x3_jpos_ = ai((size_t)DEC_R * (ds::TOPK + 1)); slot_w_ = af(ms * DEC_R);
    x3_xh_ = ah(ms * 2 * DEC_R * D); x3_z_ = af(ms * 2 * DEC_R * I_); x3_h_ = ah(ms * DEC_R * I_);
    x3_part_ = af(ms * DEC_R * D);
  }
  xq8_ = static_cast<uint8_t*>(rec(dz(arena_, R * D), R * D));   // mm8's inputs: K <= D
  xs8_ = static_cast<uint8_t*>(rec(dz(arena_, R * D / 32), R * D / 32));
  pos_h_.resize(R);
  vocab_off_ = rank_ * vocab_local_;
  lpos_ = ai(R);
  pick_dev_ = ai(R);
  cand_local_ = af(R * ops::SAMPLE_K * 2);
  cand_remote_ = af(R * ops::SAMPLE_K * 2);
  rs_dev_ = static_cast<ops::RowSample*>(dz(arena_, R * sizeof(ops::RowSample)));
  if (loop_depth_ > 1 || loop_control_) {
    if (loop_depth_ > 1) {
      anchor_h_ = ab(R * ds::HC * D);
      anchor_pre_ = af(R * ds::HC);
      loop_rms_ = af(R * ds::HC * 3);
      if (loop_omega_ != 0.f) loop_ref_ = ab(R * ds::HC * D);
    }
    const size_t lm = std::max((size_t)ds::HC * (size_t)std::max(loop_entry_rank_, 1), (size_t)std::max(loop_lora_rank_, 1));
    loop_mid_ = af(R * lm);
  }
  // VE_DS_POISON=1 (tests): the step buffers filled with 0xFF (NaN / -1) before every step, so a kernel that reads a
  // buffer before writing it in that step (stale rows of an earlier step, an alloc's zeros) shows in the outputs
  if (const char* e = std::getenv("VE_DS_POISON"); e && std::atoi(e)) {
    for (const auto& b : bufs)
      if (b.first != tok_ && b.first != pos_ && b.first != sv_ && b.first != logits_ && b.first != lpos_ && b.first != pick_dev_)
        poison_.push_back(b);
    size_t tot = 0;
    for (const auto& b : poison_) tot += b.second;
    std::fprintf(stderr, "[dsv41] VE_DS_POISON: %zu step buffers, %.0f MB, filled before every step\n", poison_.size(), tot / 1e6);
  }
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  VE_CUDA(cudaFuncSetAttribute(ds::index_scores_tcc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ds::IXC_SMEM));
  VE_CUDA(cudaFuncSetAttribute(ds::sparse_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ds::SAT_SMEM));
  VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<64, 8, 2, 64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               exl3::g4_smem<64, 16, 64, 4>()));
  VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<64, 8, 1, 64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               exl3::g4_smem<64, 8, 64, 4>()));
  VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups5<64, 8, 2, 32, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               exl3::g4_smem<64, 16, 32, 3>()));
  VE_CHECK((I_ / 16) % 8 == 0 && (D / 16) % 16 == 0, "EXL3 grouped GEMM tiling");
  if (const char* e = std::getenv("VE_DS_DSPARK"); e && *e) {   // the DSpark drafter: a prefix + _r<k>
    std::string d = e;
    if (d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
    dspark_load(d + "_r" + std::to_string(rank_));
  }
  {   // vision (VE_VISION=<dir>: rank 0 encodes, the follower only takes the rows) and the image-row staging buffers
    img_stage_ = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)pf_max_ * D * 2));
    img_rows_ = static_cast<int*>(arena_.alloc((size_t)pf_max_ * 4));
    img_flag_ = static_cast<uint8_t*>(arena_.alloc((size_t)pf_max_));
    if (rank_ == 0)
      if (const char* e = std::getenv("VE_VISION"); e && *e) {
        std::string d = e;
        if (d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
        const char* mt = std::getenv("VE_VISION_MAX_TOKENS");
        vis_ = std::make_unique<VisionTower>(d, arena_, loader_, mt ? std::atoi(mt) : 1024);
        VE_CHECK(vis_->kind() == VisionTower::DSV41 && vis_->out_dim() == D, "%s: not a DeepSeek-V4.1 vision tower", d.c_str());
      }
  }
  // further slots (VE_SLOTS, each VE_SLOT_POS positions; a list "a,b,..": slot 1 a, slot 2 b, ..., the rest the last
  // one): allocated into the members, then parked in slot_st_
  if (const char* e = std::getenv("VE_SLOTS")) nslots_ = std::max(1, std::atoi(e));
  slot_st_.resize(nslots_);
  {
    std::vector<int> pos;
    if (const char* sp = std::getenv("VE_SLOT_POS"))
      for (const char* q = sp; *q; q += (*q == ',')) {
        char* end = nullptr;
        pos.push_back(std::min(max_pos_, (int)std::strtol(q, &end, 10)));
        VE_CHECK(end != q && pos.back() > 0, "VE_SLOT_POS=%s: positions per slot, or a list a,b,...", sp);
        q = end;
      }
    if (pos.empty()) pos.push_back(std::min(max_pos_, 16384));
    // the arena's chunk tails before the slots: a slot's caches (~890 bytes per position) fit there or open a chunk
    std::vector<size_t> t = arena_.tails();
    std::sort(t.rbegin(), t.rend());
    size_t tot = 0;
    std::string top;
    for (size_t i = 0; i < t.size(); i++) {
      tot += t[i];
      if (i < 12) top += " " + std::to_string(t[i] >> 20);
    }
    std::fprintf(stderr, "[dsv41] arena before the slots: %.2f GB reserved of %.2f, %.0f MB free in chunk tails (MB:%s)\n",
                 arena_.reserved() / 1e9, arena_.cap() / 1e9, tot / 1048576.0, top.c_str());
    for (int k = 1; k < nslots_; k++) {
      slot_xchg(slot_st_[k]);
      alloc_seq(pos[std::min(k - 1, (int)pos.size() - 1)]);
      slot_xchg(slot_st_[k]);
    }
  }
  steer_.init(L_, D, pf_max_, nslots_);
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
  capture_slot_graphs();
  nsnap_ = 4 * nslots_;
  if (const char* e = std::getenv("VE_PREFIX_SNAPS")) nsnap_ = std::max(0, std::atoi(e));
  snap_parts([&](void*, size_t b) { snap_sz_ += b; });
  if (nsnap_ > 0) VE_CUDA(cudaMallocHost(&snap_h_, (size_t)nsnap_ * snap_sz_));
  snap_host_.assign(nsnap_, SnapHost{});
  if (const char* e = std::getenv("VE_PREFIX_DISK"); e && *e && nsnap_ > 0) {
    // the entries' configuration: what decides the caches' contents (weights by directory name without the rank
    // suffix, the overlays, the profile switches); entries of another configuration sit in another directory
    auto base = [](std::string d) {
      while (!d.empty() && d.back() == '/') d.pop_back();
      d = d.substr(d.find_last_of('/') + 1);
      const size_t u = d.rfind("_r");
      return u != std::string::npos && u + 2 < d.size() && d.find_first_not_of("0123456789", u + 2) == std::string::npos
                 ? d.substr(0, u) : d;
    };
    std::string key = "dsv41 persist 1 L" + std::to_string(L_) + " tp" + std::to_string(tp_) + " " + base(dense_dir) +
                      " " + base(x3_dir);
    // (only settings ctl.sh forwards to the follower: both ranks name the same directory)
    for (const char* v : {"VE_EXL3", "VE_DS_DSPARK", "VE_DS_HEAD3", "VE_DS_HEAD3_MAIN", "VE_DS_DX3", "VE_DS_DSPX3",
                          "VE_DS_LOOP"})
      if (const char* x = std::getenv(v)) key += std::string(" ") + v + "=" + base(x);
    for (const char* v : {"VE_DS_LOOP_DEPTH", "VE_DS_LOOP_OMEGA", "VE_DS_LOOP_REF", "VE_DS_LOOP_ZERO"})
      if (const char* x = std::getenv(v)) key += std::string(" ") + v + "=" + x;
    unsigned long long h = 1469598103934665603ull;
    for (unsigned char ch : key) h = (h ^ ch) * 1099511628211ull;
    char hx[24];
    std::snprintf(hx, sizeof hx, "%016llx", h);
    pdir_ = std::string(e) + "/" + hx;
    std::string mk = "mkdir -p '" + pdir_ + "'";
    if (std::system(mk.c_str()) == 0) {
      if (std::FILE* f = std::fopen((pdir_ + "/KEY.txt").c_str(), "w")) { std::fprintf(f, "%s\n", key.c_str()); std::fclose(f); }
      VE_CUDA(cudaMallocHost(&pst_, PST_BYTES));
      pok_ = static_cast<float*>(dz(arena_, 64));
      std::fprintf(stderr, "[dsv41] prefix cache on disk: %s (rank %d)\n", pdir_.c_str(), rank_);
    } else {
      std::fprintf(stderr, "[dsv41] VE_PREFIX_DISK: cannot create %s, off\n", pdir_.c_str());
      pdir_.clear();
    }
  }
  {
    static const bool on = [] { const char* e = std::getenv("VE_DS_ENGRAM_WARM"); return !(e && std::atoi(e) == 0); }();
    if (on && eng_fd_[0] >= 0) eng_warm_ = std::thread([this] { engram_warm(); });
  }
  {   // bounded prefill (prefill_ends): from the last compressed-KV source on, a layer keeps only its window ring
    static const bool on = [] { const char* e = std::getenv("VE_DS_BOUNDED"); return !e || std::atoi(e) != 0; }();
    int j = -1;
    for (int i = 0; i < L_; i++)
      if (layers_[i].kv_src) j = i;
    for (int i = std::max(j, 0); i < L_ && j >= 0; i++)
      if ((i > j && layers_[i].kv_src) || layers_[i].eng >= 0) j = -1;
    j0_ = (on && j >= 0 && (loop_depth_ <= 1 || loop_core_start_ >= j)) ? j : -1;
  }
  std::fprintf(stderr, "[dsv41] %d layers, tp %d rank %d, EXL3 %s, max_pos %d, rows %d, arena %.2f GB used, %.2f reserved, "
               "bounded prefill from layer %d\n", L_, tp_, rank_, cb.c_str(), max_pos_, pf_max_, arena_.used() / 1e9,
               arena_.reserved() / 1e9, j0_);
}

void Dsv41::loop_load(const std::string& prefix) {
  std::string d = prefix;
  if (!d.empty() && d[0] == '~') d = std::string(std::getenv("HOME")) + d.substr(1);
  if (tp_ > 1) d += "_r" + std::to_string(rank_);
  vbl_ = std::make_unique<VBin>(d, arena_, loader_, std::vector<std::string>{});
  const Json& ix = vbl_->index();
  VE_CHECK(ix["model"].as_str() == "deepseek_v41.loop", "%s: not a DeepSeek-V4.1 loop adapter", d.c_str());
  VE_CHECK((int)ix["tp"]["size"].as_int() == tp_ && (int)ix["tp"]["rank"].as_int() == rank_,
           "%s: TP (%d/%d) differs from model (%d/%d)", d.c_str(), (int)ix["tp"]["rank"].as_int(),
           (int)ix["tp"]["size"].as_int(), rank_, tp_);
  loop_core_start_ = (int)ix["core_start"].as_int();
  loop_core_end_ = (int)ix["core_end"].as_int();
  loop_trained_passes_ = (int)ix["trained_passes"].as_int();
  loop_entry_rank_ = (int)ix["entry_rank"].as_int();
  loop_lora_rank_ = (int)ix["lora_rank"].as_int();
  loop_lora_scale_ = (float)ix["lora_scale"].as_double();
  loop_control_ = ix.has("control") && ix["control"].b;
  VE_CHECK(loop_core_start_ >= 0 && loop_core_end_ <= L_ && loop_core_start_ < loop_core_end_,
           "loop core [%d, %d) out of range [0, %d)", loop_core_start_, loop_core_end_, L_);
  VE_CHECK(loop_trained_passes_ >= 2 && loop_entry_rank_ > 0 && loop_entry_rank_ <= 128 &&
           loop_lora_rank_ > 0 && loop_lora_rank_ <= 64,
           "loop ranks/passes unsupported (passes=%d entry_r=%d lora_r=%d)",
           loop_trained_passes_, loop_entry_rank_, loop_lora_rank_);
  VE_CHECK(layers_[loop_core_start_].idx_src, "loop core_start=%d must be an index source layer", loop_core_start_);
  for (int i = loop_core_start_; i < loop_core_end_; i++)
    VE_CHECK(!layers_[i].kv_src && layers_[i].eng < 0, "loop core layer %d cannot be a KV source or Engram layer", i);

  loop_depth_ = 2;
  if (const char* e = std::getenv("VE_DS_LOOP_DEPTH"); e && *e) loop_depth_ = std::atoi(e);
  VE_CHECK(loop_depth_ >= 1, "VE_DS_LOOP_DEPTH=%d must be >= 1", loop_depth_);
  if (const char* e = std::getenv("VE_DS_LOOP_OMEGA"); e && *e) loop_omega_ = std::strtof(e, nullptr);
  if (const char* e = std::getenv("VE_DS_LOOP_REF"); e && *e) {
    VE_CHECK(!std::strcmp(e, "prev") || !std::strcmp(e, "first"), "VE_DS_LOOP_REF=%s (expected prev or first)", e);
    loop_ref_first_ = !std::strcmp(e, "first");
  }
  if (const char* e = std::getenv("VE_DS_LOOP_ZERO"); e && std::atoi(e) != 0) {
    loop_zero_ = true;
    loop_lora_scale_ = 0.f;
  }

  loop_entries_.resize(loop_trained_passes_ - 1);
  std::vector<float> tmp((size_t)ds::HC * D);
  auto all_zero = [&](const float* dev) {
    VE_CUDA(cudaMemcpy(tmp.data(), dev, tmp.size() * 4, cudaMemcpyDeviceToHost));
    for (float v : tmp)
      if (v != 0.f) return false;
    return true;
  };
  for (int q = 1; q < loop_trained_passes_; q++) {
    const std::string ep = "entry.p" + std::to_string(q) + ".";
    LoopEntry& e = loop_entries_[q - 1];
    e.gs = vbl_->dev<float>(ep + "gs");
    e.gm = vbl_->dev<float>(ep + "gm");
    e.a_t = vbl_->dev<float>(ep + "a_t");
    e.b = vbl_->dev<float>(ep + "b");
    e.is_zero = loop_zero_ || (all_zero(e.gs) && all_zero(e.gm));
  }

  int n_core = 0, n_coda = 0;
  auto load_pair = [&](const std::string& name) -> LoraPair {
    if (!vbl_->has(name + ".a_t")) return {};
    return {vbl_->dev<float>(name + ".a_t"), vbl_->dev<float>(name + ".b")};
  };
  for (int i = 0; i < L_; i++) {
    const std::string lp = "L" + std::to_string(i) + ".";
    LayerLora& ll = layers_[i].lora;
    ll.wq_a = load_pair(lp + "wq_a");
    ll.wq_b = load_pair(lp + "wq_b");
    ll.wkv = load_pair(lp + "wkv");
    ll.wo_a = load_pair(lp + "wo_a");
    ll.wo_b = load_pair(lp + "wo_b");
    ll.w1 = load_pair(lp + "w1");
    ll.w3 = load_pair(lp + "w3");
    ll.w2 = load_pair(lp + "w2");
    if (ll.any()) {
      if (i >= loop_core_start_ && i < loop_core_end_) n_core++;
      else n_coda++;
    }
  }
  std::fprintf(stderr, "[dsv41] loop adapter %s: core [%d,%d) (%d layers) coda (%d layers), depth %d (trained %d), "
               "entry_r %d, lora_r %d, scale %.2f, omega %.3f (%s)%s\n",
               d.c_str(), loop_core_start_, loop_core_end_, n_core, n_coda, loop_depth_, loop_trained_passes_,
               loop_entry_rank_, loop_lora_rank_, loop_lora_scale_, loop_omega_, loop_ref_first_ ? "first" : "prev",
               loop_zero_ ? " [ZERO]" : "");
}

bf16* Dsv41::layer_ring(int i) const {
  if (cur_pass_ > 0 && i >= loop_core_start_ && i < loop_core_end_)
    return ring_loop_ + ((size_t)(cur_pass_ - 1) * (loop_core_end_ - loop_core_start_) + (i - loop_core_start_)) * ds::RING * LAT;
  return ring_ + (size_t)i * ds::RING * LAT;
}

void Dsv41::lora_add(const LoraPair& lp, const __half* x, int R, int K, int N, float* y, int ldy) {
  if (!lp.a_t || !lp.b || R <= 0) return;
  if (ldy <= 0) ldy = N;
  ds::lora_proj_a<<<dim3(loop_lora_rank_, (R + 7) / 8), 256, 0, st_>>>(x, lp.a_t, R, K, loop_lora_rank_, loop_mid_);
  ds::lora_proj_b<float><<<dim3((N + 127) / 128, (R + 7) / 8), 128, 0, st_>>>(loop_mid_, lp.b, R, N, ldy,
                                                                               loop_lora_rank_, loop_lora_scale_, y);
}

void Dsv41::lora_add_bf16(const LoraPair& lp, const __half* x, int R, int K, int N, bf16* y) {
  if (!lp.a_t || !lp.b || R <= 0) return;
  ds::lora_proj_a<<<dim3(loop_lora_rank_, (R + 7) / 8), 256, 0, st_>>>(x, lp.a_t, R, K, loop_lora_rank_, loop_mid_);
  ds::lora_proj_b<bf16><<<dim3((N + 127) / 128, (R + 7) / 8), 128, 0, st_>>>(loop_mid_, lp.b, R, N, N,
                                                                              loop_lora_rank_, loop_lora_scale_, y);
}

std::string Dsv41::overlay_dir(const std::string& dense_dir) {
  std::string d = dense_dir;
  while (!d.empty() && d.back() == '/') d.pop_back();
  const size_t n = d.size();
  const bool ranked = n > 3 && d[n - 3] == '_' && d[n - 2] == 'r' && d[n - 1] >= '0' && d[n - 1] <= '9';
  const std::string suf = ranked ? d.substr(n - 3) : "";
  if (const char* e = std::getenv("VE_EXL3"); e && *e) {
    std::string p = e;
    if (p[0] == '~') p = std::string(std::getenv("HOME")) + p.substr(1);
    return p + suf;
  }
  const size_t sl = d.rfind('/');
  return (sl == std::string::npos ? std::string(".") : d.substr(0, sl)) + "/x3" + suf;
}

// a fixed set of threads reading a batch of Engram rows (pread, 264 B: 256 fp8 codes + 8 UE8M0 scales) concurrently:
// random reads of the 50 GB row files go to the NVMe (page cache cannot hold them beside the arena), ~100 us each
struct Dsv41::IoPool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, done;
  const std::vector<EngRead>* jobs = nullptr;
  std::atomic<size_t> next{0};
  int finished = 0;   // workers through the current batch (each takes part in every batch: no late reader)
  uint64_t gen = 0;
  bool stop = false;
  explicit IoPool(int n) {
    for (int i = 0; i < n; i++) th.emplace_back([this] { loop(); });
  }
  ~IoPool() {
    { std::lock_guard<std::mutex> l(mu); stop = true; }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
  static void read1(const EngRead& j) {
    uint8_t buf[264];
    const ssize_t got = ::pread(j.fd, buf, 264, j.off);
    VE_CHECK(got == 264, "engram row read (offset %lld)", (long long)j.off);
    std::memcpy(j.q, buf, 256);
    std::memcpy(j.s, buf + 256, 8);
  }
  void drain() {
    for (size_t i; (i = next.fetch_add(1)) < jobs->size();) read1((*jobs)[i]);
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return stop || gen != seen; });
        if (stop) return;
        seen = gen;
      }
      drain();
      std::lock_guard<std::mutex> l(mu);
      if (++finished == (int)th.size()) done.notify_all();
    }
  }
  void run(const std::vector<EngRead>& js) {
    if (js.size() < 4 || th.empty()) {
      for (const auto& j : js) read1(j);
      return;
    }
    {
      std::lock_guard<std::mutex> l(mu);
      jobs = &js;
      next = 0;
      finished = 0;
      gen++;
    }
    cv.notify_all();
    drain();   // this thread too
    std::unique_lock<std::mutex> l(mu);
    done.wait(l, [&] { return finished == (int)th.size(); });
  }
};

// the rows files' resident pages (mincore over a read-only mapping, no memory of its own) as page indices
void Dsv41::engram_hot_save() {
  static const bool on = [] { const char* e = std::getenv("VE_DS_ENGRAM_WARM"); return !(e && std::atoi(e) == 0); }();
  if (!on) return;
  for (int li = 0; li < 2; li++) {
    if (eng_fd_[li] < 0) continue;
    const off_t n = ::lseek(eng_fd_[li], 0, SEEK_END);
    void* p = n > 0 ? ::mmap(nullptr, (size_t)n, PROT_READ, MAP_SHARED, eng_fd_[li], 0) : MAP_FAILED;
    if (p == MAP_FAILED) continue;
    const size_t pg = 4096, np = ((size_t)n + pg - 1) / pg;
    std::vector<unsigned char> v(np);
    std::vector<uint32_t> hot;
    if (::mincore(p, (size_t)n, v.data()) == 0)
      for (size_t i = 0; i < np; i++)
        if (v[i] & 1) hot.push_back((uint32_t)i);
    ::munmap(p, (size_t)n);
    const std::string tmp = eng_path_[li] + ".hot.tmp";
    if (std::FILE* f = std::fopen(tmp.c_str(), "wb")) {
      const bool ok = std::fwrite(hot.data(), 4, hot.size(), f) == hot.size();
      std::fclose(f);
      if (ok && !hot.empty()) ::rename(tmp.c_str(), (eng_path_[li] + ".hot").c_str());
      else ::unlink(tmp.c_str());
    }
  }
}

// WILLNEED over the saved hot pages (runs of consecutive pages merged), at most what MemAvailable leaves 2 GB beside
void Dsv41::engram_warm() {
  long avail_kb = 0;
  if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, f))
      if (std::sscanf(line, "MemAvailable: %ld kB", &avail_kb) == 1) break;
    std::fclose(f);
  }
  const auto t = std::chrono::steady_clock::now();
  size_t budget = avail_kb > (2l << 20) ? (size_t)(avail_kb - (2l << 20)) * 1024 : 0, done = 0;
  for (int li = 0; li < 2 && budget; li++) {
    std::FILE* f = std::fopen((eng_path_[li] + ".hot").c_str(), "rb");
    if (!f) continue;
    std::vector<uint32_t> hot;
    uint32_t buf[4096];
    size_t k;
    while ((k = std::fread(buf, 4, 4096, f)) > 0) hot.insert(hot.end(), buf, buf + k);
    std::fclose(f);
    for (size_t i = 0; i < hot.size() && budget > 0 && !eng_warm_stop_; ) {
      size_t j = i + 1;
      while (j < hot.size() && hot[j] == hot[j - 1] + 1) j++;
      const size_t bytes = std::min(budget, (j - i) * (size_t)4096);
      ::posix_fadvise(eng_fd_[li], (off_t)hot[i] * 4096, (off_t)bytes, POSIX_FADV_WILLNEED);
      budget -= bytes; done += bytes;
      i = j;
    }
  }
  if (done)
    std::fprintf(stderr, "[dsv41] Engram hot rows: %.2f GB read ahead (rank %d, %.1f s to queue)\n", done / 1e9, rank_,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
}

Dsv41::~Dsv41() {
  eng_warm_stop_ = true;
  if (eng_warm_.joinable()) eng_warm_.join();
  pf_join();
  engram_hot_save();
  for (int f : eng_fd_)
    if (f >= 0) ::close(f);
  for (int st = 0; st < 2; st++)
    for (int k = 0; k < 2; k++) {
      if (exq_h_[st][k]) cudaFreeHost(exq_h_[st][k]);
      if (exs_h_[st][k]) cudaFreeHost(exs_h_[st][k]);
    }
  if (eng_flag_h_) cudaFreeHost(eng_flag_h_);
  if (snap_h_) cudaFreeHost(snap_h_);
  if (rope_h_) cudaFreeHost(rope_h_);
  for (SlotState& st : slot_st_) {   // the parked slots' graphs and RoPE mirrors
    for (auto& row : st.graph)
      for (cudaGraphExec_t g : row)
        if (g) cudaGraphExecDestroy(g);
    if (st.dsp_graph) cudaGraphExecDestroy(st.dsp_graph);
    for (cudaGraphExec_t g : st.abs_graph)
      if (g) cudaGraphExecDestroy(g);
    if (st.rope_h) cudaFreeHost(st.rope_h);
  }
  for (auto& row : graph_)
    for (cudaGraphExec_t g : row)
      if (g) cudaGraphExecDestroy(g);
  if (dsp_graph_) cudaGraphExecDestroy(dsp_graph_);
  for (cudaGraphExec_t g : abs_graph_)
    if (g) cudaGraphExecDestroy(g);
}

// the selected slot's sequence state: RoPE rings (+ pinned mirror), window ring, compressed KV / index keys for cap
// positions, compressor state; the drafter's window ring
void Dsv41::alloc_seq(int cap) {
  cap_ = (cap + 255) / 256 * 256;
  rope0_ = static_cast<float2*>(dz(arena_, (size_t)rope_n_ * (ds::RD / 2) * sizeof(float2)));
  rope1_ = static_cast<float2*>(dz(arena_, (size_t)rope_n_ * (ds::RD / 2) * sizeof(float2)));
  VE_CUDA(cudaMallocHost(&rope_h_, (size_t)2 * rope_n_ * (ds::RD / 2) * sizeof(float2)));
  rope_lo_ = rope_hi_ = 0;
  ring_ = static_cast<bf16*>(dz(arena_, (size_t)L_ * ds::RING * LAT * 2));
  if (loop_depth_ > 1)
    ring_loop_ = static_cast<bf16*>(dz(arena_, (size_t)(loop_depth_ - 1) * (loop_core_end_ - loop_core_start_) * ds::RING * LAT * 2));
  for (int s = 0; s < nsrc_; s++) {
    const size_t T = (size_t)cap_ / src_ratio_[s];
    ckv_[s] = static_cast<uint8_t*>(dz(arena_, T * ds::CKV_B));
    ikq_[s] = static_cast<uint8_t*>(dz(arena_, T * ds::IKQ_B));
    iks_[s] = static_cast<uint8_t*>(dz(arena_, T * ds::IKS_B));
    cst_kv_[s] = static_cast<float*>(dz(arena_, LAT * 4));
    cst_g_[s] = static_cast<float*>(dz(arena_, LAT * 4));
    if (src_ratio_[s] == 2) cmp_save_[s] = static_cast<float*>(dz(arena_, (size_t)2 * DEC_R * LAT * 4));
  }
  if (dsp_) {
    dsp_->ring = static_cast<bf16*>(dz(arena_, dsp_->st.size() * (size_t)ds::RING * LAT * 2));
    dsp_->last = -1;
  }
}

void Dsv41::slot_xchg(SlotState& st) {
  std::swap(ring_, st.ring);
  std::swap(ring_loop_, st.ring_loop);
  for (int s = 0; s < 4; s++) {
    std::swap(ckv_[s], st.ckv[s]); std::swap(ikq_[s], st.ikq[s]); std::swap(iks_[s], st.iks[s]);
    std::swap(cst_kv_[s], st.cst_kv[s]); std::swap(cst_g_[s], st.cst_g[s]); std::swap(cmp_save_[s], st.cmp_save[s]);
  }
  hist_.swap(st.hist);
  std::swap(step_pos0_, st.step_pos0); std::swap(step_R_, st.step_R); std::swap(cap_, st.cap);
  std::swap(rope0_, st.rope0); std::swap(rope1_, st.rope1); std::swap(rope_h_, st.rope_h);
  std::swap(rope_lo_, st.rope_lo); std::swap(rope_hi_, st.rope_hi);
  if (dsp_) { std::swap(dsp_->ring, st.dsp_ring); std::swap(dsp_->last, st.dsp_last); }
  std::swap(graph_, st.graph); std::swap(dsp_graph_, st.dsp_graph); std::swap(abs_graph_, st.abs_graph);
}

// the slot's sequence state into the members, within a step (no synchronization: the stream orders the launches)
void Dsv41::use_slot_dev(int s) {
  if (s == slot_) return;
  slot_xchg(slot_st_[slot_]);
  slot_xchg(slot_st_[s]);
  slot_ = s;
}

static void pdl_edges(cudaGraph_t g);

// the further slots' decode graphs (every R <= max_r, the drafter's block and absorbs), captured at load: a slot's
// first request would otherwise capture them mid-decode (the generator's calibration captures slot 0's)
void Dsv41::capture_slot_graphs() {
  static const bool no_graphs = std::getenv("VE_NO_GRAPHS") != nullptr;
  if (no_graphs || no_dec() || nslots_ < 2) return;
  for (int s = 1; s < nslots_; s++) {
    use_slot_dev(s);
    for (int R = 1; R <= max_r(); R++) {
      cudaGraphExec_t& gx = graph_[0][R];
      if (gx) continue;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_step(R, 0, 0);
      cudaGraph_t g;
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      pdl_edges(g);
      VE_CUDA(cudaGraphInstantiate(&gx, g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    if (dsp_) {
      if (!dsp_graph_) dsp_graph_ = ds_capture(st_, [&] { dspark_draft_dev(); });
      for (int n = 1; n <= max_r(); n++)
        if (!abs_graph_[n]) abs_graph_[n] = ds_capture(st_, [&] { dspark_absorb_dev(n); });
    }
  }
  use_slot_dev(0);
}

void Dsv41::select_local(int s) {
  VE_CHECK(s >= 0 && s < nslots_, "select_slot %d of %d", s, nslots_);
  if (s == slot_) return;
  pf_join();
  pf_pos_ = -1;   // a hinted chunk's rows hash the previous slot's history
  VE_CUDA(cudaStreamSynchronize(st_));
  use_slot_dev(s);
}

void Dsv41::pf_join() {
  if (pf_th_.joinable()) pf_th_.join();
}

void Dsv41::step_hint(const std::vector<int>& next, int pos0) {
  if (leader()) send_cmd(CMD_HINT, next, pos0);
  step_hint_local(next, pos0);
}

void Dsv41::step_hint_local(const std::vector<int>& next, int pos0) {
  hint_tok_ = next;
  hint_pos_ = pos0;
}

void Dsv41::reset_local() {
  pf_join();
  pf_pos_ = -1;
  hist_.clear();
  step_pos0_ = step_R_ = 0;
  if (dsp_) dsp_->last = -1;
  for (int s = 0; s < 4; s++)
    if (cst_kv_[s]) {
      VE_CUDA(cudaMemsetAsync(cst_kv_[s], 0, LAT * 4, st_));
      VE_CUDA(cudaMemsetAsync(cst_g_[s], 0, LAT * 4, st_));
    }
}

void Dsv41::mm8(const Mx8Matrix& m, const __half* x, int R, float* y, bool accum, bf16* yb) {
  const size_t n = (size_t)R * m.k;
  fp8::quant_mx8<<<(unsigned)((n / 32 + 255) / 256), 256, 0, st_>>>(x, n, xq8_, xs8_);
  mm8q(m, xq8_, xs8_, R, y, accum, yb);
}

// y = x . W^T (accum: y +=; bf16 output on long steps only)
void Dsv41::mm8q(const Mx8Matrix& m, const uint8_t* xq, const uint8_t* xs, int R, float* y, bool accum, bf16* yb) {
  VE_CHECK(!yb || R > DEC_R || no_dec(), "mm8q: bf16 output on a decode step");
  if (R <= DEC_R && !no_dec()) {   // decode: single-tile passes of <= 8 rows, the weights streamed once per pass
    for (int r0 = 0; r0 < R; r0 += 8) {
      const uint8_t *q = xq + (size_t)r0 * m.k, *sc = xs + (size_t)r0 * m.k / 32;
      float* yr = y + (size_t)r0 * m.n;
      if (accum) {
        switch (std::min(8, R - r0)) {
#define VE_R(c) case c: fp8::gemm_dec<c, 8, true><<<m.n / 16, 128, 0, st_>>>(m, q, sc, yr); break;
          VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
#undef VE_R
        }
      } else {
        switch (std::min(8, R - r0)) {
#define VE_R(c) case c: fp8::gemm_dec<c, 8, false><<<m.n / 16, 128, 0, st_>>>(m, q, sc, yr); break;
          VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
#undef VE_R
        }
      }
    }
    return;
  }
  fp8::gemm_wide2<<<dim3((R + 127) / 128, (m.n + fp8::M2 * 16 - 1) / (fp8::M2 * 16)), 256, fp8::SMEM2, st_>>>(m, xq, xs, R, y,
                                                                                                         accum ? 1 : 0, 0, 0, 0, yb);
}

void Dsv41::set_all_logits(bool on) {
  if (on && !logits_all_) logits_all_ = static_cast<float*>(dz(arena_, (size_t)pf_max_ * vocab_local_ * 4));
  logits_ = on ? logits_all_ : logits_few_;
  all_logits_ = on;
}

// y[r][n] = x[r] . W[n] (bf16 weights, fp32 accumulation): decode GEMVs, long steps on tensor cores. K % 256 == 0
void Dsv41::mmbf(const bf16* W, int N, int K, const __half* x, int R, float* y) {
  if (R <= DEC_R && !no_dec()) {   // decode: the weights read once for all rows
    switch (R) {
#define VE_R(c) case c: ops::bf16_gemv<c><<<(N + 7) / 8, 256, 0, st_>>>(W, x, y, N, K); return;
      VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
      VE_R(9) VE_R(10) VE_R(11) VE_R(12) VE_R(13) VE_R(14) VE_R(15) VE_R(16)
#undef VE_R
    }
  }
  if (R >= 32 && K % ds::BG_K == 0 && N % 2 == 0) {   // tensor cores, the weights read once per 128 rows
    ds::bf16_gemm_tc<<<dim3((N + ds::BG_N - 1) / ds::BG_N, (R + ds::BG_M - 1) / ds::BG_M), 256, 0, st_>>>(W, x, y, R, N, K);
    return;
  }
  for (int r0 = 0; r0 < R; r0++) ops::bf16_gemv<1><<<(N + 7) / 8, 256, 0, st_>>>(W, x + (size_t)r0 * K, y + (size_t)r0 * N, N, K);
}

template <int R>
void Dsv41::dgemv(const exl3::Mat* m, int ns, int K, int N, int kparts) {
  const int* nsp = dns_ + (ns == 1 ? 0 : 1);
  // EARLY (VE_DS_EARLY=0: off): the dense weights' first tiles load before the PDL wait
  static const bool early = [] { const char* e = std::getenv("VE_DS_EARLY"); return !(e && std::atoi(e) == 0); }();
  if (N >= 4096) {
    if (early) exl3::gemv<R, 4, 2, false, true, false, true><<<dim3(N / 16 / 4, ns, kparts), exl3::KW * 32, 0, st_>>>(m, nullptr, dslot_, nsp, -1, x3_xh_, x3_z_, K, N, nullptr);
    else exl3::gemv<R, 4, 2, false, true><<<dim3(N / 16 / 4, ns, kparts), exl3::KW * 32, 0, st_>>>(m, nullptr, dslot_, nsp, -1, x3_xh_, x3_z_, K, N, nullptr);
  } else {
    if (early) exl3::gemv<R, 2, 4, false, true, false, true><<<dim3(N / 16 / 2, ns, kparts), exl3::KW * 32, 0, st_>>>(m, nullptr, dslot_, nsp, -1, x3_xh_, x3_z_, K, N, nullptr);
    else exl3::gemv<R, 2, 4, false, true><<<dim3(N / 16 / 2, ns, kparts), exl3::KW * 32, 0, st_>>>(m, nullptr, dslot_, nsp, -1, x3_xh_, x3_z_, K, N, nullptr);
  }
}

// few n-tiles (wkv 16 blocks, wq_a 40, wo_b 80): K split over blocks too, ~200 blocks in all (48 SMs)
int Dsv41::dkparts(int N, int ns) const {
  const int blocks = N / 16 / (N >= 4096 ? 4 : 2) * ns;
  return std::max(1, std::min(8, 200 / blocks));
}

// z (x3_z_) = xh (x3_xh_) . Q for ns dense slots
void Dsv41::dgemv_r(const exl3::Mat* m, int ns, int R, int K, int N, int kparts) {
  switch (R) {
#define VE_R(c) case c: dgemv<c>(m, ns, K, N, kparts); break;
    VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
    VE_R(9) VE_R(10) VE_R(11) VE_R(12) VE_R(13) VE_R(14) VE_R(15) VE_R(16)
#undef VE_R
  }
}

void Dsv41::dmm(const exl3::Mat* m, int ns, const __half* x, size_t xslot, int R, int K, int N, float* y) {
  const int kparts = dkparts(N, ns);
  exl3::had_in_dense<<<dim3(R, ns, (K / 128 + 7) / 8), 256, 0, st_>>>(m, x, xslot, R, K, x3_xh_);
  dgemv_r(m, ns, R, K, N, kparts);
  exl3::had_out_dense<<<dim3(R, ns, (N / 128 + 7) / 8), 256, 0, st_>>>(m, x3_z_, R, N, y, kparts);
}

void Dsv41::allreduce(float* y, size_t n) {
  if (tp_ == 1) return;
  const size_t piece = comm_->slot_bytes() / 4;   // floats per message
  for (size_t o = 0; o < n; o += piece) {
    ar_post(y + o, std::min(piece, n - o));
    ar_finish(y + o, std::min(piece, n - o));
  }
}

// split all-reduce (finishes in post order), fp32 on the wire. VE_DS_AR16=1: long steps' partials as bf16 (half the
// bytes, but not exact enough: the two ranks' partials can cancel, and bf16's rounding of large partials then swamps
// their small sum; reference eval 2026-10-19: one row's KL 21.5, seq 3 mean 0.0087 -> 0.0299)
static bool ar_wide(size_t n) {
  static const bool ar16 = [] { const char* e = std::getenv("VE_DS_AR16"); return e && std::atoi(e); }();
  return !ar16 || n <= (size_t)16 * 5 * 5120;
}
void Dsv41::allreduce_defer(float* y, size_t n) {
  static const bool on = [] { const char* e = std::getenv("VE_DS_FUSE_FIN"); return !(e && std::atoi(e) == 0); }();
  if (!on || tp_ == 1 || on_sub || on_layer || n > comm_->slot_bytes() / 4 || !ar_wide(n)) { allreduce(y, n); return; }
  ar_post(y, n);
  fin_pending_ = true; fin_y_ = y; fin_n_ = n;
}
void Dsv41::fin_now() {
  if (!fin_pending_) return;
  fin_pending_ = false;
  ar_finish(fin_y_, fin_n_);
}

void Dsv41::ar_post(float* y, size_t n) {
  if (tp_ == 1) return;
  VE_CHECK(!fin_pending_, "an all-reduce posted while a deferred finish is pending");
  if (ar_wide(n)) comm_->allreduce_post(y, n, st_);
  else comm_->allreduce_post_bf16(y, n, st_);
}
void Dsv41::ar_finish(float* y, size_t n) {
  if (tp_ == 1) return;
  if (ar_wide(n)) comm_->allreduce_finish(y, n, st_);
  else comm_->allreduce_finish_bf16(y, n, st_);
}

// Engram rows of the step for Engram layer li (host, before the step's kernels: a captured step reads the pinned
// staging): this rank's 12 hash columns per row -> rows (pread) as MXFP8 activations (the table's fp8 codes and UE8M0
// scales are the reference's per-32 activation quantization, exactly)
void Dsv41::engram_rows(int li, int R, int pos0, int set, const int* next, std::vector<EngRead>& out, int r0) {
  const int nc = ecol1_ - ecol0_, NG = 4, NH = ncol_ / 3;
  for (int r = 0; r < R; r++) {
    const int p = pos0 + r;
    int64_t t[NG];
    bool blocked = false;   // the look-back stops at the sequence start and at a DEAD (image) token: pad from there on
    for (int s = 0; s < NG; s++) {
      const int q = p - s;
      const int64_t v = q < 0 ? -1 : next && q >= pos0 ? tmap_[next[q - pos0]] : hist_[q];
      blocked = blocked || v < 0;
      t[s] = blocked ? (int64_t)eng_pad_ : v;
    }
    int64_t roll = t[0] * mult_[li * NG + 0];
    for (int s = 1; s < NG; s++) {
      roll ^= t[s] * mult_[li * NG + s];
      for (int h = 0; h < NH; h++) {
        const int col = (s - 1) * NH + h;
        if (col < ecol0_ || col >= ecol1_) continue;
        const int64_t row = roll % prime_[li * ncol_ + col] + offset_[li * ncol_ + col] - eng_row0_[li];
        out.push_back({eng_fd_[li], row * 264, exq_h_[set][li] + ((size_t)(r0 + r) * nc + col - ecol0_) * 256,
                       exs_h_[set][li] + ((size_t)(r0 + r) * nc + col - ecol0_) * 8});
      }
    }
  }
}

// Engram add of layer i into h_ (rows staged by engram_rows): wkv partial -> all-reduce -> gated add
void Dsv41::engram(int i, int R, int rb) {
  const Layer& y = layers_[i];
  const int li = y.eng, nc = ecol1_ - ecol0_;
  ds::host_wait<<<1, 32, 0, st_>>>(eng_flag_d_ + li, eng_wseq_ + li);   // this layer's rows are read (step_local)
  VE_CUDA(cudaMemcpyAsync(exq_, exq_h_[eng_set_][li] + (size_t)rb * nc * 256, (size_t)R * nc * 256, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(exs_, exs_h_[eng_set_][li] + (size_t)rb * nc * 8, (size_t)R * nc * 8, cudaMemcpyHostToDevice, st_));
  // rows per piece (t32_ holds two pieces of [es][5 D] for long steps: a piece's all-reduce travels while the next
  // one's projection runs), pieces of equal size (a short last one would take the decode GEMM)
  const bool two = R > DEC_R && tp_ > 1 && !on_sub;
  const int cap = (int)std::min<size_t>({(size_t)R, t32n_ / ((two ? 2 : 1) * 5 * (size_t)D),
                                         tp_ > 1 ? comm_->slot_bytes() / (5 * (size_t)D * 4) : (size_t)R}),
            npc = (R + cap - 1) / cap,
            es = (R + npc - 1) / npc, base = R / npc, extra = R % npc;   // sizes base + (k < extra): all > DEC_R
  auto buf = [&](int k) { return t32_ + (two ? (size_t)(k & 1) * es * 5 * D : 0); };
  auto gate = [&](int k, int r0, int n) {
    ar_finish(buf(k), (size_t)n * 5 * D);
    if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ek", i, buf(k), n); }
    ds::engram_gate<<<dim3(n, 4), 256, 0, st_>>>(buf(k), y.eng_qk, eps_, h_ + (size_t)r0 * 4 * D, img_cur_ ? img_cur_ + r0 : nullptr);
  };
  int k = 0, pr0 = 0, pn = 0;
  for (int r0 = 0; r0 < R; r0 += base + (k < extra), k++) {
    const int n = base + (k < extra);
    mm8q(y.eng_wkv, exq_ + (size_t)r0 * nc * 256, exs_ + (size_t)r0 * nc * 8, n, buf(k));
    if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("e0", i, buf(k), n); }
    ar_post(buf(k), (size_t)n * 5 * D);
    if (!two) gate(k, r0, n);
    else if (k > 0) gate(k - 1, pr0, pn);
    pr0 = r0; pn = n;
  }
  if (two && k > 0) gate(k - 1, pr0, pn);
}

// hc_post + the next sub-block's mix parts: 8 rows per block for long steps (the fn columns read once per 8 rows)
void Dsv41::hc_post_mix(int R, const float* y, bf16* h, const float* fn) {
  CommFinish cf;   // a deferred all-reduce of y finishes in the kernel
  if (fin_pending_) {
    VE_CHECK(R <= DEC_R && y == fin_y_ && fin_n_ == (size_t)R * D, "deferred finish: unexpected consumer");
    cf = comm_->finish_desc();
    fin_pending_ = false;
  }
  // (decode too: a block's fn columns read once for its rows; VE_DS_HPM1=1: the row-per-block kernel)
  static const bool one = [] { const char* e = std::getenv("VE_DS_HPM1"); return e && std::atoi(e); }();
  if (R <= DEC_R && one) ds::hc_post_mix<<<dim3(D / 128, R), 128, 0, st_>>>(y, post_, comb_, h, fn, mix_, cf);
  else ds::hc_post_mix_rb<8><<<dim3(D / 128, (R + 7) / 8), 128, 0, st_>>>(y, post_, comb_, h, fn, mix_, R, cf);
}

static bool sa_old() {   // VE_DS_SA_OLD=1: long steps' attention on the scalar kernel (a block per (row, head))
  static const bool on = [] { const char* e = std::getenv("VE_DS_SA_OLD"); return e && std::atoi(e); }();
  return on;
}


void Dsv41::attention(int i, int R, int pos0) {
  const Layer& y = layers_[i];
  const bool dd = dx_ && R <= DEC_R && !no_dec();   // decode: the dense EXL3 copies
  const bool dev = R <= DEC_R;
  const bool lora_on = cur_lora_ && y.lora.any();
  // the sequence-dependent parts (RoPE, window KV, compressor, indexer, attention, ring) run per segment of a
  // multi-sequence decode step with that segment's slot selected (its caches and RoPE rings); a one-sequence step is
  // one segment of the selected slot. The row-wise GEMMs run over all rows at once
  const int home = slot_;
  std::vector<Seg> one;
  if (segs_.empty()) one.push_back({slot_, pos0, R, 0});
  const std::vector<Seg>& runs = segs_.empty() ? one : segs_;
  const bool multi = runs.size() > 1;
  auto tab = [&] { return y.ratio ? rope1_ : rope0_; };   // the selected slot's RoPE ring
  // window KV of this step's rows
  auto window_kv = [&] {
    if (dd) dmm(y.dx + DX_KV, 1, x16_, 0, R, D, LAT, t32b_);
    else mm8(y.wkv, x16_, R, t32b_);
    if (lora_on && y.lora.wkv.a_t) lora_add(y.lora.wkv, x16_, R, D, LAT, t32b_);
    for (const Seg& g : runs) {
      use_slot_dev(g.slot);
      ds::kv_window<<<g.n, 128, 0, st_>>>(t32b_ + (size_t)g.a * LAT, y.kv_norm, eps_, pos_ + g.a, tab(), kvw_ + (size_t)g.a * LAT);
    }
  };
  auto compressor = [&] {   // a KV source: new compressed positions of this step, their index keys
    // a replay's positions have their compressed KV and index keys already (and P is even: no ratio-2 group pends
    // there). Recomputed, they need not be bit-identical (the GEMMs' tiling follows the step's row count), and a changed
    // fp4 entry moves the indexer's picks
    if (replay_) return;
    const int s = y.src, ratio = y.ratio;
    // positions are read on the device (one captured step serves every position): small steps launch upper-bound
    // grids whose surplus blocks return; long ones the exact counts
    mmbf(y.cmp_wkv, LAT, D, x16_, R, t32_);
    if (ratio == 2) mmbf(y.cmp_wgate, LAT, D, x16_, R, t32b_);
    for (const Seg& g : runs) {
      use_slot_dev(g.slot);
      const int n = g.n, a0 = g.a;
      const int ng = ratio == 2 ? (dev ? (n + 1) / 2 : (g.pos0 + n) / 2 - g.pos0 / 2) : n;
      float *kv = t32_ + (size_t)a0 * LAT, *gt = t32b_ + (size_t)a0 * LAT;
      if (ratio == 2) {
        if (dev && cmp_save_[s]) {   // a verify step's rows: accept_local re-derives the pending state of a shorter prefix
          VE_CUDA(cudaMemcpyAsync(cmp_save_[s], kv, (size_t)n * LAT * 4, cudaMemcpyDeviceToDevice, st_));
          VE_CUDA(cudaMemcpyAsync(cmp_save_[s] + (size_t)DEC_R * LAT, gt, (size_t)n * LAT * 4, cudaMemcpyDeviceToDevice, st_));
        }
        if (ng > 0)
          ds::compress2<<<ng, 128, 0, st_>>>(kv, gt, pos_ + a0, n, cst_kv_[s], cst_g_[s], y.cmp_norm, eps_, tab(), lat_, ckv_[s]);
        ds::keep_pending<<<1, 256, 0, st_>>>(kv, gt, pos_ + a0, n, cst_kv_[s], cst_g_[s]);   // after compress2 read it
      } else {
        ds::compress1<<<n, 128, 0, st_>>>(kv, pos_ + a0, y.cmp_norm, eps_, tab(), lat_, ckv_[s]);
      }
      if (ng > 0)
        ds::index_keys<<<ng, 128, 0, st_>>>(lat_, y.idx_wk, y.idx_knorm, eps_, pos_ + a0, n, ratio, tab(), ikq_[s], iks_[s]);
    }
  };
  // bounded prefill (qskip_): every row's window KV (+ compressed KV, index keys) first, the leading rows' KV into the
  // ring (the rest reads it there), then the queries' part on the rows after them as a step of its own
  const int qs = qskip_;
  struct Shift {   // the query part's view: x16_, kvw_, pos_, topk_, ckeep_ from row qs (undone on return)
    Dsv41* m; int d;
    ~Shift() {
      m->x16_ -= (ptrdiff_t)d * D; m->kvw_ -= (ptrdiff_t)d * LAT; m->pos_ -= d;
      m->topk_ -= (ptrdiff_t)d * ds::ITOPK; m->ckeep_ -= (ptrdiff_t)d * ds::CTOPK;
    }
  } shift{this, 0};
  if (qs > 0) {
    VE_CHECK(!dev && !dd && !multi && qs <= R, "attention: bounded rows in a long one-sequence step only");
    window_kv();
    if (y.ratio && y.kv_src) compressor();
    ds::ring_write<<<qs, 64, 0, st_>>>(kvw_, pos_, qs, layer_ring(i));
    if (qs == R) return;
    x16_ += (size_t)qs * D; kvw_ += (size_t)qs * LAT; pos_ += qs;
    topk_ += (size_t)qs * ds::ITOPK; ckeep_ += (size_t)qs * ds::CTOPK;
    shift.d = qs;
    R -= qs;
    pos0 += qs;
    one[0] = {slot_, pos0, R, 0};
  }
  // queries: qr = q_norm(wq_a x), q = rope(wq_b qr)
  if (dd) dmm(y.dx + DX_QA, 1, x16_, 0, R, D, ds::QL, t32_);
  else mm8(y.wq_a, x16_, R, t32_);
  if (lora_on && y.lora.wq_a.a_t) lora_add(y.lora.wq_a, x16_, R, D, ds::QL, t32_);
  ds::rms_rows<__half><<<R, 256, 0, st_>>>(t32_, ds::QL, ds::QL, y.q_norm, eps_, qr16_, ds::QL);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("aq", i, qr16_, R); }   // wq_b / idx_wq_b input
  if (!dev && !no_dec()) {   // bf16 straight into q_, then RoPE on each head's tail in place (as rope_heads)
    mm8(y.wq_b, qr16_, R, nullptr, false, q_);
    if (lora_on && y.lora.wq_b.a_t) lora_add_bf16(y.lora.wq_b, qr16_, R, ds::QL, H_ * LAT, q_);
    ds::rope_tail<<<dim3(R, H_), ds::RD / 2, 0, st_>>>(q_, H_, LAT, pos_, tab());
  } else {
    if (dd) dmm(y.dx + DX_QB, 1, qr16_, 0, R, ds::QL, H_ * LAT, t32_);
    else mm8(y.wq_b, qr16_, R, t32_);
    if (lora_on && y.lora.wq_b.a_t) lora_add(y.lora.wq_b, qr16_, R, ds::QL, H_ * LAT, t32_);
    for (const Seg& g : runs) {
      use_slot_dev(g.slot);
      ds::rope_heads<<<dim3(g.n, H_), 128, 0, st_>>>(t32_ + (size_t)g.a * H_ * LAT, H_, LAT, pos_ + g.a, tab(),
                                                     q_ + (size_t)g.a * H_ * LAT);
    }
  }
  if (qs == 0) window_kv();
  if (y.ratio) {
    const int s = y.src, ratio = y.ratio;
    if (y.kv_src && qs == 0) compressor();
    if (y.idx_src) {
      if (!dev && !no_dec() && !dd) {   // bf16 straight into qi_, RoPE on the tails in place
        mm8(y.idx_wq_b, qr16_, R, nullptr, false, qi_);
        ds::rope_tail<<<dim3(R, ds::IH), ds::RD / 2, 0, st_>>>(qi_, ds::IH, ds::IHD, pos_, tab());
      } else {
        if (dd) dmm(y.dx + DX_IQB, 1, qr16_, 0, R, ds::QL, ds::IH * ds::IHD, t32_);
        else mm8(y.idx_wq_b, qr16_, R, t32_);
        for (const Seg& g : runs) {
          use_slot_dev(g.slot);
          ds::rope_heads<<<dim3(g.n, ds::IH), 64, 0, st_>>>(t32_ + (size_t)g.a * ds::IH * ds::IHD, ds::IH, ds::IHD, pos_ + g.a,
                                                            tab(), qi_ + (size_t)g.a * ds::IH * ds::IHD);
        }
      }
      ds::fp4q32_rows<<<R * ds::IH, 4, 0, st_>>>(qi_, qc_, qe_);
      mmbf(y.idx_wproj, ds::IH, D, x16_, R, wh_);
      const float wscale = 1.f / std::sqrt((float)ds::IHD) / std::sqrt((float)ds::IH);
      // row pieces (one for a decode step). The layers after the candidate source score only their rows' candidate
      // blocks (CTOPK * CBLK slots), the others every visible position on tensor cores
      constexpr int NS = ds::CTOPK * ds::CBLK;
      for (const Seg& g : runs) {
        use_slot_dev(g.slot);
        if (multi) ds::step_scalars<<<1, 32, 0, st_>>>(pos_ + g.a, g.n, sv_);   // this segment's visible positions
        const int T = (g.pos0 + g.n) / ratio;   // compressed positions visible to the segment's last row (host: grids)
        const int ld = dev ? max_pos_ / ratio : T, nbl = dev ? max_pos_ / ratio / ds::CBLK : (T + ds::CBLK - 1) / ds::CBLK;
        const int* Tp = sv_ + ratio;
        const int ntile = (ld + ds::IXT_N - 1) / ds::IXT_N, gy = std::max(1, (ntile + 7) / 8);
        // rows per piece: as many as sc_ / cbs_ hold at this layer's row length (ipr_ is sized for max_pos_ visible
        // positions; a chunk early in a long window has far fewer). A row's scores and picks do not depend on the
        // piece it is in
        int ppr = ipr_;
        static const bool ipr_old = std::getenv("VE_DS_IPR_OLD") != nullptr;   // A/B: ipr_ rows always
        static const auto topk = std::getenv("VE_DS_TOPK_OLD") ? ds::topk_rows : ds::topk_rows16;   // A/B: the generic one
        if (!dev && !ipr_old) {
          const size_t scap = (size_t)ipr_ * std::max(max_pos_, NS), ccap = (size_t)ipr_ * (max_pos_ / ds::CBLK);
          size_t m = y.uses_cand ? scap / NS : scap / std::max(ld, 1);
          if (y.cand_src && !y.uses_cand) m = std::min(m, ccap / std::max(nbl, 1));
          ppr = (int)std::clamp<size_t>(m, ipr_, std::max(g.n, ipr_));
        }
        for (int a = g.a; a < g.a + g.n; a += ppr) {
          const int pr = std::min(ppr, g.a + g.n - a);
          int* kp = ckeep_ + (size_t)a * ds::CTOPK;
          int* tk = topk_ + (size_t)a * ds::ITOPK;
          if (y.uses_cand) {
            ds::index_scores_tcc<<<dim3((pr + ds::IXT_R - 1) / ds::IXT_R, dev ? 64 : 8), 256, ds::IXC_SMEM, st_>>>(
                qc_ + (size_t)a * ds::IH * ds::IHD, qe_ + (size_t)a * ds::IH * 4, ikq_[s], iks_[s], wh_ + (size_t)a * ds::IH,
                wscale, pos_ + a, pr, ratio, kp, NS, sc_);
            topk<<<pr, 1024, 0, st_>>>(sc_, NS, NS, ds::ITOPK, tk, nullptr);
            ds::cand_map<<<pr, ds::ITOPK, 0, st_>>>(kp, tk);
            continue;
          }
          if (ld > 0)
            ds::index_scores_tc<<<dim3((pr + ds::IXT_R - 1) / ds::IXT_R, gy), 256, 0, st_>>>(
                qc_ + (size_t)a * ds::IH * ds::IHD, qe_ + (size_t)a * ds::IH * 4, ikq_[s], iks_[s], wh_ + (size_t)a * ds::IH,
                wscale, pos_ + a, pr, ratio, Tp, ld, sc_);
          if (y.cand_src) {
            ds::cand_block_scores<<<pr, 256, 0, st_>>>(sc_, ld, Tp, pos_ + a, ratio, cbs_, nbl, sv_ + 2 + ratio);
            topk<<<pr, 1024, 0, st_>>>(cbs_, 0, nbl, ds::CTOPK, kp, sv_ + 2 + ratio);
          }
          topk<<<pr, 1024, 0, st_>>>(sc_, 0, ld, ds::ITOPK, tk, Tp);   // T == 0: all -1
        }
      }
    }
  }
  const bool fused = dd && !on_sub && !lora_on;   // attention output straight into wo_a's / wo_b's transforms (dsv41_x3.cuh)
  for (const Seg& g : runs) {
    use_slot_dev(g.slot);
    const int n = g.n, a0 = g.a;
    const int* idx = y.ratio ? topk_ + (size_t)a0 * ds::ITOPK : nullptr;
    const uint8_t* cache = y.ratio ? ckv_[y.src] : nullptr;
    bf16* ring = layer_ring(i);
    if (dev) {   // decode: split over the entries (each KV row loaded once for SA_HG heads)
      static const bool hg8 = std::getenv("VE_DS_SA8") != nullptr;   // the 8-heads-per-block kernel
      static const bool s32 = std::getenv("VE_DS_SA32") != nullptr;   // sa_part32 instead of the split TC kernel
      // the TC kernel split over the entries, 8 blocks per row whatever the step's rows (a row's sums do not depend on
      // how many rows the step has: drafted decoding stays equal to plain). test_dsattn, sa_combine included: R 1 / 4 /
      // 6 / 16 rows 16 / 16 / 19 / 45 us against sa_part32's 33 / 49 / 76 / 216
      const bool tcs = H_ == 32 && !hg8 && !s32;
      const int nch = (ds::WIN + (idx ? ds::ITOPK : 0)) / ds::SA_CH;
      const int nc = tcs ? std::min(nch, 8) : nch;
      float* part = sa_part_ + (size_t)a0 * H_ * nc * LAT;
      float2* ml = sa_ml_ + (size_t)a0 * H_ * nc;
      if (tcs)
        ds::sparse_attn_tc<<<dim3(n, nc), 256, ds::SAT_SMEM, st_>>>(q_ + (size_t)a0 * H_ * LAT, kvw_ + (size_t)a0 * LAT, ring,
                                                                    pos_ + a0, idx, cache, y.sink, tab(), o_, nullptr, part, ml);
      else if (H_ % 32 == 0 && !hg8)   // each KV row loaded once for 32 heads
        ds::sa_part32<<<dim3(n, nc, H_ / 32), 256, 0, st_>>>(q_ + (size_t)a0 * H_ * LAT, H_, kvw_ + (size_t)a0 * LAT, ring,
                                                             pos_ + a0, idx, cache, nc, part, ml);
      else
        ds::sa_part<<<dim3(n, nc, H_ / ds::SA_HG), 256, 0, st_>>>(q_ + (size_t)a0 * H_ * LAT, H_, kvw_ + (size_t)a0 * LAT, ring,
                                                                 pos_ + a0, idx, cache, nc, part, ml);
      if (fused)
        ds::sa_combine_x3<<<dim3(n, H_), 128, 0, st_>>>(sa_part_, sa_ml_, H_, nc, y.sink, pos_, tab(), y.dx + DX_OA, R, x3_xh_, a0);
      else
        ds::sa_combine<<<dim3(n, H_), 128, 0, st_>>>(part, ml, H_, nc, y.sink, pos_ + a0, tab(), o_ + (size_t)a0 * H_ * LAT);
    } else {
      // tensor cores, all heads of a row in one block (VE_DS_SA_OLD=1: the scalar kernel, a block per (row, head))
      // the TC kernel writes wo_a's grouped f16 input itself (as group_rows; debug hooks see o_)
      // (into o_'s place: g16_ lies over kvw_, which the attention still reads)
      if (H_ == 32 && !sa_old()) ds::sparse_attn_tc<<<n, 256, ds::SAT_SMEM, st_>>>(q_, kvw_, ring, pos_, idx, cache, y.sink, tab(), o_,
                                                                                 on_sub ? nullptr : reinterpret_cast<__half*>(o_));
      else ds::sparse_attn<<<dim3(n, H_), 128, 0, st_>>>(q_, H_, kvw_, ring, pos_, idx, cache, y.sink, tab(), o_);
    }
    ds::ring_write<<<n, 64, 0, st_>>>(kvw_ + (size_t)a0 * LAT, pos_ + a0, n, ring);
  }
  use_slot_dev(home);
  // output: wo_a per group (block-diagonal), wo_b row-parallel
  if (fused) {
    const int ka = dkparts(1024, G_), kb = dkparts(D, 1);
    dgemv_r(y.dx + DX_OA, G_, R, 8 * LAT, 1024, ka);
    ds::oa_ob_mid<<<dim3(R, G_), 256, 0, st_>>>(y.dx + DX_OA, x3_z_, ka, R, G_, y.dx + DX_OB, x3_xh_);
    dgemv_r(y.dx + DX_OB, 1, R, G_ * 1024, D, kb);
    exl3::had_out_dense<<<dim3(R, 1, (D / 128 + 7) / 8), 256, 0, st_>>>(y.dx + DX_OB, x3_z_, R, D, y_, kb);
    allreduce_defer(y_, (size_t)R * D);   // device_step's hc_post_mix finishes it
    return;
  }
  // in row pieces for long steps: each piece's all-reduce travels while the next piece computes
  // wo_a's input [G_][R][4096]: the TC attention kernel's grouped output in o_'s place, else group_rows into g16_
  const bool grouped = R > DEC_R && H_ == 32 && !on_sub && !sa_old();
  __half* gin = grouped ? reinterpret_cast<__half*>(o_) : g16_;
  if (!grouped) ds::group_rows<<<dim3(R, G_), 256, 0, st_>>>(o_, R, G_, g16_);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ag", i, gin, R); }   // wo_a inputs [G_][R][4096]
  const int npc = ar_pieces(R), pr = (R + npc - 1) / npc;
  for (int a = 0; a < R; a += pr) {
    const int n = std::min(pr, R - a);
    if (dd) dmm(y.dx + DX_OA, G_, gin, (size_t)R * 8 * LAT, n, 8 * LAT, 1024, t32_);   // the groups as 4 slots (n == R)
    else {
      Mx8Matrix wg = y.wo_a;
      const size_t tiles = (size_t)(1024 / 16) * (wg.k / 32), kx = (size_t)n * wg.k;
      wg.n = 1024;
      if (n <= DEC_R || no_dec() || (size_t)G_ * kx > (size_t)pf_max_ * D) {
        for (int g = 0; g < G_; g++) {
          Mx8Matrix w1 = wg;
          w1.w += g * tiles * 512;
          w1.s += g * tiles * 16;
          mm8(w1, gin + ((size_t)g * R + a) * 8 * LAT, n, t32_ + (size_t)g * n * 1024);
        }
      } else {   // the groups' inputs quantized side by side, one launch over the block-diagonal set (grid z)
        for (int g = 0; g < G_; g++)
          fp8::quant_mx8<<<(unsigned)((kx / 32 + 255) / 256), 256, 0, st_>>>(gin + ((size_t)g * R + a) * 8 * LAT, kx,
                                                                              xq8_ + g * kx, xs8_ + g * kx / 32);
        fp8::gemm_wide2<<<dim3((n + 127) / 128, 1024 / (fp8::M2 * 16), G_), 256, fp8::SMEM2, st_>>>(
            wg, xq8_, xs8_, n, t32_, 0, tiles * 512, kx, (size_t)n * 1024);
      }
    }
    if (lora_on && y.lora.wo_a.a_t) {
      for (int g = 0; g < G_; g++) {
        LoraPair gp{y.lora.wo_a.a_t + (size_t)g * loop_lora_rank_ * (8 * LAT),
                    y.lora.wo_a.b + (size_t)g * loop_lora_rank_ * 1024};
        lora_add(gp, gin + ((size_t)g * R + a) * 8 * LAT, n, 8 * LAT, 1024, t32_ + (size_t)g * n * 1024);
      }
    }
    __half* hb = h16_ + (size_t)a * G_ * 1024;
    ds::ungroup_rows<<<dim3(n, G_), 256, 0, st_>>>(t32_, n, G_, hb);
    if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ah", i, hb, n); }   // wo_b input [n][G_ * 1024]
    if (dd) dmm(y.dx + DX_OB, 1, hb, 0, n, G_ * 1024, D, y_ + (size_t)a * D);
    else mm8(y.wo_b, hb, n, y_ + (size_t)a * D);
    if (lora_on && y.lora.wo_b.a_t) lora_add(y.lora.wo_b, hb, n, G_ * 1024, D, y_ + (size_t)a * D);
    ar_post(y_ + (size_t)a * D, (size_t)n * D);
  }
  for (int a = 0; a < R; a += pr) ar_finish(y_ + (size_t)a * D, (size_t)std::min(pr, R - a) * D);
}

// row pieces of a long step's sub-block output (their all-reduces overlap the next piece's work): pieces of >= 512
// rows, at most 4; one with debug hooks or a short step
int Dsv41::ar_pieces(int R) const {
  static const bool one = [] { const char* e = std::getenv("VE_DS_ARP"); return e && std::atoi(e) == 1; }();
  if (tp_ == 1 || R <= DEC_R) return 1;
  // a piece's message must fit the comm slot (VE_COMM_SLOT_MB)
  const int need = (int)(((size_t)R * D * 4 + comm_->slot_bytes() - 1) / comm_->slot_bytes());
  if (one || on_sub || on_layer) return need;
  static const int maxp = [] { const char* e = std::getenv("VE_DS_ARP"); return e && std::atoi(e) > 1 ? std::atoi(e) : 8; }();   // 4 -> 8: 8K +2-5 %
  return std::max(need, std::min(maxp, R / 512));
}

// decode MoE: the rows' expert union as slots, exl3::gemv per slot (glm5.cu's EXL3 decode path)
template <int R>
void Dsv41::moe_dec(const Layer& y, int K1, bool use_shared_dx) {
  // with the dense overlay (y.dx) the shared expert is slot 0 (EXL3; weight 1 for every row) unless shared LoRA is active
  const int sx = use_shared_dx ? 1 : 0, KS = K1 + sx, ms = R * K1 + sx;
  const exl3::Mat *G = y.x3, *U = y.x3 + XS, *Dn = y.x3 + 2 * XS;
  ds::pairs_slots_and_rows<<<1, 128, 0, st_>>>(pair_e_, pair_w_, R, K1, sx ? ds::NE : -1, n_slots_, slot_expert_, slot_w_,
                                               row_slot_, x3_cnt_, x3_rows_, x3_jpos_);
  exl3::had_in<R><<<dim3(ms, R, 2 * D / 128 / 8), 256, 0, st_>>>(G, U, slot_expert_, n_slots_, -1, x16_, x3_xh_, D, x3_cnt_,
                                                                  x3_rows_);
  constexpr int GU_NTB = R > 8 ? 4 : 2;
  exl3::gemv<R, GU_NTB, 8 / GU_NTB, false, false, true><<<dim3(2 * I_ / 16 / GU_NTB, ms), exl3::KW * 32, 0, st_>>>(G, U, slot_expert_, n_slots_, -1,
                                                                                  x3_xh_, x3_z_, D, I_, x3_cnt_);
  exl3::mid<R><<<dim3(ms, R), 32 * I_ / 128, 0, st_>>>(G, U, Dn, slot_expert_, n_slots_, -1, x3_z_, x3_h_, I_, limit_,
                                                         x3_cnt_);
  exl3::gemv<R, 2, 4, false, false, true><<<dim3(D / 16 / 2, ms), exl3::KW * 32, 0, st_>>>(Dn, nullptr, slot_expert_, n_slots_, -1, x3_h_,
                                                                     x3_part_, I_, D, x3_cnt_);
  exl3::post<R><<<dim3(D / 1024, R), 256, 0, st_>>>(Dn, slot_expert_, -1, x3_part_, row_slot_, slot_w_, y_, D, KS,
                                                     x3_jpos_);
}

// MoE of layer y: ne routed experts top-k1 (the main layers' 384 / 6, the drafter's 128 / 3) + the shared expert
void Dsv41::moe(const Layer& y, int R, int ne, int k1, bool defer) {
  const bool lora_on = cur_lora_ && (y.lora.w1.a_t || y.lora.w3.a_t || y.lora.w2.a_t);
  const bool use_shared_dx = y.dx != nullptr && !lora_on;
  mmbf(y.gate, ne, D, x16_, R, lg_);
  if (ne == ds::NE) ds::route<ds::NE, ds::TOPK><<<(R + 7) / 8, 256, 0, st_>>>(lg_, y.bias, R, route_scale_, pair_e_, pair_w_,
                                                                            y.bias_vl, img_cur_, moe_topk_thresh_);
  else ds::route<128, 3><<<(R + 7) / 8, 256, 0, st_>>>(lg_, y.bias, R, route_scale_, pair_e_, pair_w_);
  const bool dec = R <= DEC_R && !no_dec();
  VE_CHECK(dec || ne == ds::NE, "drafter MoE: %d rows", R);
  if (dec) {
    switch (R) {
#define VE_R(n) case n: moe_dec<n>(y, k1, use_shared_dx); break;
      VE_R(1) VE_R(2) VE_R(3) VE_R(4) VE_R(5) VE_R(6) VE_R(7) VE_R(8)
      VE_R(9) VE_R(10) VE_R(11) VE_R(12) VE_R(13) VE_R(14) VE_R(15) VE_R(16)
#undef VE_R
    }
  } else {
    const int K1 = ds::TOPK, np = R * K1;
    const exl3::Mat *G = y.x3, *U = y.x3 + XS, *Dn = y.x3 + 2 * XS;
    // groups of <= 64 rows per expert (the trellis decode is free beside the MMAs: bench_dsx3pf); gemm_groups5
    // <64, 8, 2, 32, 3>: the rank's gate / up N = 1152 = 72 n-tiles in blocks of 16 (the last one partial)
    moe::build_groups<<<1, 1024, 0, st_>>>(pair_e_, np, ds::NE, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, 64, -1);
    const int max_groups = std::min(np, ds::NE + np / 64);
    constexpr int sm5 = exl3::g4_smem<64, 16, 32, 3>();
    __half *zg = z_, *zu = z_ + (size_t)np * I_;
    for (int mm = 0; mm < 2; mm++) {   // gate, then up (one input buffer of [np][D])
      const exl3::Mat* W = mm ? U : G;
      exl3::had_in_pairs<<<np, 256, 0, st_>>>(W, nullptr, pair_e_, K1, -1, x16_, xh_, D);
      exl3::gemm_groups5<64, 8, 2, 32, 3><<<dim3((I_ / 16 + 15) / 16, max_groups), 256, sm5, st_>>>(
          W, nullptr, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, -1, xh_, mm ? zu : zg, D, I_);
    }
    exl3::mid_pairs_split<<<np, 32 * I_ / 128, 0, st_>>>(G, U, Dn, pair_e_, -1, zg, zu, hp_, I_, limit_);
    exl3::gemm_groups5<64, 8, 2, 32, 3><<<dim3(D / 16 / 16, max_groups), 256, sm5, st_>>>(
        Dn, nullptr, n_groups_, group_expert_, group_off_, group_cnt_, pair_list_, -1, hp_, zd_, I_, D);
    exl3::post_pairs<<<dim3(D / 1024, R), 256, 0, st_>>>(Dn, pair_e_, pair_w_, -1, zd_, y_, D, K1);
  }
  if (dec && use_shared_dx) {   // the decode overlay's shared expert is a slot above
    if (defer) allreduce_defer(y_, (size_t)R * D);   // the caller's hc_post_mix (or fin_now) finishes it
    else allreduce(y_, (size_t)R * D);
    return;
  }
  // shared expert (MXFP8, this rank's intermediate slice), in row pieces whose all-reduces overlap the next piece
  const int npc = ar_pieces(R), pr = (R + npc - 1) / npc;
  for (int a = 0; a < R; a += pr) {
    const int n = std::min(pr, R - a);
    mm8(y.sh13, x16_ + (size_t)a * D, n, t32_);
    if (lora_on && y.lora.w1.a_t) lora_add(y.lora.w1, x16_ + (size_t)a * D, n, D, I_, t32_, 2 * I_);
    if (lora_on && y.lora.w3.a_t) lora_add(y.lora.w3, x16_ + (size_t)a * D, n, D, I_, t32_ + I_, 2 * I_);
    ds::swiglu_rows<<<n, 256, 0, st_>>>(t32_, I_, limit_, h16_);
    if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("sm", (int)(&y - layers_.data()), h16_, n); }   // shared w2 input [n][I_]
    if (!no_dec()) {
      mm8(y.sh2, h16_, n, y_ + (size_t)a * D, true);   // y += (fused into gemm_dec/gemm_wide2: 0 extra add_rows launches)
    } else {
      mm8(y.sh2, h16_, n, ysh_ + (size_t)a * D);
      ds::add_rows<<<(unsigned)(((size_t)n * D + 255) / 256), 256, 0, st_>>>(y_ + (size_t)a * D, ysh_ + (size_t)a * D, (size_t)n * D);
    }
    if (lora_on && y.lora.w2.a_t) lora_add(y.lora.w2, h16_, n, I_, D, y_ + (size_t)a * D);
    ar_post(y_ + (size_t)a * D, (size_t)n * D);
  }
  for (int a = 0; a < R; a += pr) ar_finish(y_ + (size_t)a * D, (size_t)std::min(pr, R - a) * D);
}

// a kernel of ours that calls pdl_wait() before its first read (every kernel in ds:: and exl3::)
static bool pdl_kernel(const void* func) {
  static std::unordered_map<const void*, bool> known;
  if (auto it = known.find(func); it != known.end()) return it->second;
  const char* name = nullptr;
  bool ok = false;
  if (cudaFuncGetName(&name, func) == cudaSuccess && name) {
    const std::string n(name);
    ok = n.find("2ve2ds") != std::string::npos || n.find("2ve4exl3") != std::string::npos ||
         n.find("gemm_dec") != std::string::npos;
  }
  return known[func] = ok;
}

// a captured step's kernel -> kernel edges into such kernels become programmatic launch-completion edges: the next
// kernel is scheduled once the previous one's blocks have all started (instead of after its last block ended) and
// waits in pdl_wait() for its completion, so the launch latency between dependent kernels overlaps the work
// (VE_DS_PDL=0: plain edges)
static void pdl_edges(cudaGraph_t g) {
  static const bool on = [] { const char* e = std::getenv("VE_DS_PDL"); return !(e && std::atoi(e) == 0); }();
  if (!on) return;
  size_t ne = 0;
  VE_CUDA(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne));
  std::vector<cudaGraphNode_t> from(ne), to(ne);
  std::vector<cudaGraphEdgeData> ed(ne);
  VE_CUDA(cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne));
  int n_pdl = 0;
  for (size_t i = 0; i < ne; i++) {
    if (ed[i].type != cudaGraphDependencyTypeDefault) continue;
    cudaGraphNodeType ta, tb;
    VE_CUDA(cudaGraphNodeGetType(from[i], &ta));
    VE_CUDA(cudaGraphNodeGetType(to[i], &tb));
    if (ta != cudaGraphNodeTypeKernel || tb != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams kp{};
    VE_CUDA(cudaGraphKernelNodeGetParams(to[i], &kp));
    if (!pdl_kernel(kp.func)) continue;
    VE_CUDA(cudaGraphRemoveDependencies(g, &from[i], &to[i], &ed[i], 1));
    cudaGraphEdgeData e{};
    e.from_port = cudaGraphKernelNodePortLaunchCompletion;
    e.type = cudaGraphDependencyTypeProgrammatic;
    VE_CUDA(cudaGraphAddDependencies(g, &from[i], &to[i], &e, 1));
    n_pdl++;
  }
  static bool once = false;
  if (!once) { once = true; std::fprintf(stderr, "[dsv41] PDL: %d of %zu graph edges programmatic\n", n_pdl, ne); }
}

// f's kernels captured on st into an instantiated graph (programmatic edges as for the steps)
cudaGraphExec_t ds_capture(cudaStream_t st, const std::function<void()>& f) {
  VE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  f();
  cudaGraph_t g;
  VE_CUDA(cudaStreamEndCapture(st, &g));
  pdl_edges(g);
  cudaGraphExec_t gx;
  VE_CUDA(cudaGraphInstantiate(&gx, g, 0));
  VE_CUDA(cudaGraphDestroy(g));
  return gx;
}

void Dsv41::poison() {
  for (const auto& b : poison_) VE_CUDA(cudaMemsetAsync(b.first, 0xFF, b.second, st_));
}

const float* Dsv41::step_local(const std::vector<int>& tokens, int pos0) {
  const int R = (int)tokens.size();
  poison();
  pf_join();
  segs_.clear();   // the reads behind the last step (its rows, the hinted chunk's) use the staging sets
  if (pos0 == 0) reset_local();
  // a step behind the sequence's end continues after a prefix of the last step's rows: accept that prefix (the
  // follower needs no accept command; an explicit accept() made it a no-op)
  if (pos0 > 0 && pos0 < (int)hist_.size() && pos0 > step_pos0_) accept_local(pos0 - step_pos0_);
  VE_CHECK(R > 0 && R <= pf_max_ && pos0 + R <= cap_, "step: %d rows at %d (rows %d, slot %d holds %d positions)", R, pos0,
           pf_max_, slot_, cap_);
  VE_CHECK(pos0 == (int)hist_.size(), "step: position %d, the sequence holds %zu", pos0, hist_.size());
  for (int r = 0; r < R; r++) {
    pos_h_[r] = pos0 + r;
    hist_.push_back(tmap_[tokens[r]]);
  }
  step_pos0_ = pos0;
  step_R_ = R;
  rope_fill(pos0 - 2, pos0 + R);
  using hclk = std::chrono::steady_clock;
  static const bool htime = std::getenv("VE_DS_HTIME") != nullptr;   // host phases of small steps (stderr)
  const auto h0 = hclk::now();
  // the rows' reads, layer by layer, each published to the GPU's host_wait (the layers before them run meanwhile):
  // behind a graph's launch; for eager steps on a helper thread while the kernels launch (the host may block in a
  // launch while the GPU waits for rows), after which the thread reads the hinted next chunk's rows into the other
  // staging set (a prompt's chunks: their rows are ready when their step starts); before the launch with debug hooks
  // (they synchronize mid-step)
  static const bool no_graphs = std::getenv("VE_NO_GRAPHS") != nullptr;
  const bool graphed = R <= DEC_R && !no_graphs && !no_dec() && !on_sub && !on_layer && !steer_.capturing();
  const bool overlap = !on_sub && !on_layer && !steer_.capturing();
  const bool pre = io_ && overlap && !graphed && pf_pos_ == pos0 && pf_tok_ == tokens;   // read behind the last step
  eng_set_ = pre ? pf_set_ : 0;
  eng_reads_.clear();
  if (!pre)
    for (size_t li = 0; li < eng_layers_.size(); li++) {
      engram_rows((int)li, R, pos0, eng_set_, nullptr, eng_reads_);
      if (li == 0) eng_split_ = eng_reads_.size();
    }
  pf_reads_.clear();
  pf_pos_ = -1;
  if (io_ && overlap && !graphed && hint_pos_ == pos0 + R && (int)hint_tok_.size() > DEC_R &&
      hint_pos_ + (int)hint_tok_.size() <= cap_) {
    pf_set_ = eng_set_ ^ 1;
    for (size_t li = 0; li < eng_layers_.size(); li++)
      engram_rows((int)li, (int)hint_tok_.size(), hint_pos_, pf_set_, hint_tok_.data(), pf_reads_);
    pf_tok_ = std::move(hint_tok_);
    pf_pos_ = hint_pos_;
  }
  hint_tok_.clear();
  hint_pos_ = -1;
  auto publish = [this](int li) {
    std::atomic_thread_fence(std::memory_order_release);
    reinterpret_cast<volatile int*>(eng_flag_h_)[li] = eng_flag_h_[li] + 1;
  };
  auto own_reads = [this, publish] {
    if (uring_) {   // io_uring: both layers' reads at once (a prompt chunk's with the queue kept full)
      uring_->run(eng_reads_, eng_split_, publish);
      return;
    }
    const std::vector<EngRead> a(eng_reads_.begin(), eng_reads_.begin() + eng_split_),
        b(eng_reads_.begin() + eng_split_, eng_reads_.end());
    for (int li = 0; li < 2; li++) {
      const std::vector<EngRead>& v = li ? b : a;
      (v.size() >= 1024 ? io_ : io_dec_)->run(v);
      publish(li);
    }
  };
  if (io_ && !overlap) own_reads();
  if (pre) { publish(0); publish(1); }
  const auto h1 = hclk::now();
  VE_CUDA(cudaMemcpyAsync(tok_, tokens.data(), R * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pos_, pos_h_.data(), R * 4, cudaMemcpyHostToDevice, st_));
  steer_.upload_uniform(R, slot_, st_);
  const int r0 = all_logits_ || R <= max_r() ? 0 : R - 1;   // a prefill chunk keeps its last row
  logits_rows_ = R - r0;
  // bounded prefill: per layer >= j0_ the step's first row an end's state needs (empty: every row everywhere)
  row0_.clear();
  // a replay (ends hold REPLAY, Generator::prefix_replay) bounds every layer: the rows' compressed KV and index keys are
  // resident already (the compressors skip them)
  const bool replay = std::find(ends_.begin(), ends_.end(), Model::REPLAY) != ends_.end();
  jb_ = replay ? 0 : j0_;
  replay_ = replay;
  VE_CHECK(!replay || (R > DEC_R && r0 == R - 1 && !graphed), "replay: a %d-row step", R);
  if (jb_ >= 0 && !ends_.empty() && !graphed && R > DEC_R && r0 == R - 1 && !on_sub && !on_layer) {
    long first = -1;   // the earliest end after pos0
    for (int E : ends_)
      if (E > pos0 && (first < 0 || E < first)) first = E;
    if (first > 0) {
      const int V = (loop_depth_ > 1) ? L_ + (loop_depth_ - 1) * (loop_core_end_ - loop_core_start_) : L_;
      row0_.assign(V, 0);
      for (int v = jb_; v < V; v++)
        row0_[v] = (int)std::clamp(first - (long)ds::WIN * (V - v) - pos0, 0L, (long)R);
      // a layer visit's full rows are none or a long step's (> DEC_R rows: the decode kernels differ), and each visit's
      // start at least WIN after the one below it (its window KV rows come from that visit's full rows)
      for (int v = V - 1; v >= jb_; v--) {
        if (R - row0_[v] > 0 && R - row0_[v] <= DEC_R) row0_[v] = R - DEC_R - 1;
        if (v > jb_) row0_[v - 1] = std::min(row0_[v - 1], std::max(0, row0_[v] - ds::WIN));
      }
      if (row0_[V - 1] == 0) row0_.clear();   // the whole step lies in the last visit's window: nothing to skip
    }
  }
  ends_.clear();
  // small steps: one CUDA graph per R (positions on the device), captured at first use; debug hooks run eagerly
  VE_CHECK(!graphed || n_img_ == 0, "step: image rows in a %d-row (graphed decode) step", R);
  if (graphed) {
    cudaGraphExec_t& gx = graph_[all_logits_][R];
    if (!gx) {
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      device_step(R, r0, pos0);
      cudaGraph_t g;
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      pdl_edges(g);
      VE_CUDA(cudaGraphInstantiate(&gx, g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    if (loop_depth_ > 1) {
      // A looped graph (~2940 nodes) can block inside cudaGraphLaunch if the GPU queue fills while layer 1's
      // host_wait spins for publish(); finish Engram reads before launching the graph.
      if (io_) own_reads();
      VE_CUDA(cudaGraphLaunch(gx, st_));
    } else {
      const bool early = io_ && uring_ && eng_reads_.size() <= 256;   // reads queued before the launch (which takes ~1 ms)
      if (early) uring_->submit(eng_reads_, eng_split_);
      VE_CUDA(cudaGraphLaunch(gx, st_));
      if (early) uring_->complete(publish);
      else if (io_) own_reads();
    }
  } else {
    if (io_ && overlap)
      pf_th_ = std::thread([this, pre, own_reads] {
        if (!pre) own_reads();
        if (!pf_reads_.empty()) {
          if (uring_) uring_->run(pf_reads_, pf_reads_.size(), [](int) {});
          else io_->run(pf_reads_);
        }
      });
    device_step(R, r0, pos0);
    n_img_ = 0;
    img_cur_ = nullptr;
  }
  const auto h2 = hclk::now();
  VE_CUDA(cudaStreamSynchronize(st_));
  if (htime && R <= DEC_R) {
    static double t_io, t_ln, t_sy, t_gap;
    static int n;
    static hclk::time_point last_end;
    const auto h3 = hclk::now();
    auto ms = [](hclk::time_point a, hclk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (n) t_gap += ms(last_end, h0);
    t_io += ms(h0, h1); t_ln += ms(h1, h2); t_sy += ms(h2, h3);
    last_end = h3;
    if (++n % 100 == 0) {
      std::fprintf(stderr, "[htime r%d] per step: engram io %.3f, prep + launch %.3f, sync wait %.3f, outside step %.3f ms (%zu reads)\n",
                   rank_, t_io / 100, t_ln / 100, t_sy / 100, t_gap / 100, eng_reads_.size());
      t_io = t_ln = t_sy = t_gap = 0;
    }
  }
  return logits_;
}

void Dsv41::run_layer(int i, int R, int pos0, int base, bool& mixed, bool allow_fuse_next, bool emit_on_layer) {
  const Layer& y = layers_[i];
  const int Ra = R - base;
  if (y.eng >= 0) engram(i, Ra, base);
  if (dsp_)   // the drafter's context: the INPUT of target layers tgt (after Engram), mean over the hc streams
    for (int k = 0; k < 3; k++)
      if (dsp_->tgt[k] == i) ds::hc_mean<<<dim3(D / 256, Ra), 256, 0, st_>>>(h_, k, dsp_->mh);
  // attention sub-block: own mixes from its input; collapse with the previous FFN's pre
  if (!mixed) ds::hc_mix<<<dim3(ds::MIX_KS, Ra), 128, 0, st_>>>(h_, y.hc_attn.fn, mix_);
  ds::hc_coef_collapse<<<Ra, ds::CN_T, 0, st_>>>(mix_, y.hc_attn.scale, y.hc_attn.base, eps_, hc_eps_, 20, pre_a_, post_,
                                                 comb_, h_, pre_prev_, y.attn_norm, eps_, x16_);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ax", i, x16_, R); }
  attention(i, Ra, pos0 + base);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ay", i, y_, R); }
  // FFN sub-block (its mixes with the attention's hc_post): collapse with the attention's pre
  hc_post_mix(Ra, y_, h_, y.hc_ffn.fn);
  ds::hc_coef_collapse<<<Ra, ds::CN_T, 0, st_>>>(mix_, y.hc_ffn.scale, y.hc_ffn.base, eps_, hc_eps_, 20, pre_f_, post_,
                                                 comb_, h_, pre_a_, y.ffn_norm, eps_, x16_);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fx", i, x16_, R); }
  moe(y, Ra, ds::NE, ds::TOPK, true);
  if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fy", i, y_, R); }
  mixed = allow_fuse_next && i + 1 < L_ && layers_[i + 1].eng < 0;   // an Engram layer adds to h before its mixes
  if (mixed) hc_post_mix(Ra, y_, h_, layers_[i + 1].hc_attn.fn);
  else {
    fin_now();
    ds::hc_post<<<dim3(D / 256, Ra), 256, 0, st_>>>(y_, post_, comb_, h_);
  }
  std::swap(pre_prev_, pre_f_);
  if (emit_on_layer && on_layer) {
    VE_CUDA(cudaStreamSynchronize(st_));
    on_layer(i, h_, R);
  }
}

// the step's kernels. pos0 sizes the grids of long steps only (R > DEC_R); small ones read positions on the device
void Dsv41::device_step(int R, int r0, int pos0) {
  ds::step_scalars<<<1, 32, 0, st_>>>(pos_, R, sv_);
  ds::embed4<<<R, 256, 0, st_>>>(embed_, tok_, h_);
  if (n_img_) {   // image-span rows (stage_images): the tower's rows, flagged
    VE_CUDA(cudaMemsetAsync(img_flag_, 0, R, st_));
    ds::inject_rows<<<n_img_, 256, 0, st_>>>(img_stage_, img_rows_, h_, img_flag_);
    img_cur_ = img_flag_;
  }
  ds::one_hot_pre<<<(R * 4 + 255) / 256, 256, 0, st_>>>(pre_prev_, R);   // block 0 collapses with stream 0
  bool mixed = false;   // mix_ holds this layer's attention mixes (the previous FFN's hc_post_mix)
  // bounded prefill (row0_): from layer j0_ on the rows before base are no layer's any more; the row-indexed buffers
  // are shifted to start at base (rebase_rows), so a layer runs on R - base rows from position pos0 + base
  const bool bounded = !row0_.empty();
  int base = 0;
  bool head = true;
  if (loop_depth_ > 1 || loop_control_) {
    int visit = 0;
    auto run_visit = [&](int i, bool allow_fuse_next, bool emit_on_layer) -> bool {
      const int v = visit++;
      if (bounded && v >= jb_) {
        const int k = v == jb_ ? 0 : row0_[v - 1];
        if (k >= R) { head = false; return false; }
        rebase_rows(k - base);
        base = k;
        qskip_ = row0_[v] - k;
      }
      const Layer& y = layers_[i];
      const int Ra = R - base;
      if (y.eng >= 0) engram(i, Ra, base);
      if (dsp_)
        for (int kk = 0; kk < 3; kk++)
          if (dsp_->tgt[kk] == i) ds::hc_mean<<<dim3(D / 256, Ra), 256, 0, st_>>>(h_, kk, dsp_->mh);
      if (!mixed) ds::hc_mix<<<dim3(ds::MIX_KS, Ra), 128, 0, st_>>>(h_, y.hc_attn.fn, mix_);
      ds::hc_coef_collapse<<<Ra, ds::CN_T, 0, st_>>>(mix_, y.hc_attn.scale, y.hc_attn.base, eps_, hc_eps_, 20, pre_a_, post_,
                                                     comb_, h_, pre_prev_, y.attn_norm, eps_, x16_);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ax", i, x16_, R); }
      attention(i, Ra, pos0 + base);
      if (bounded && v >= jb_) {
        const int a = row0_[v];
        qskip_ = 0;
        if (a >= R) { head = false; return false; }
        rebase_rows(a - base);
        base = a;
      }
      const int Rf = R - base;
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ay", i, y_, R); }
      if (steer_.active(i, 0)) {
        fin_now();
        ds::hc_post<<<dim3(D / 256, Rf), 256, 0, st_>>>(y_, post_, comb_, h_);
        steer_.apply(h_, Rf, ds::HC, i, 0, st_, base);
        ds::hc_mix<<<dim3(ds::MIX_KS, Rf), 128, 0, st_>>>(h_, y.hc_ffn.fn, mix_);
      } else {
        hc_post_mix(Rf, y_, h_, y.hc_ffn.fn);
      }
      ds::hc_coef_collapse<<<Rf, ds::CN_T, 0, st_>>>(mix_, y.hc_ffn.scale, y.hc_ffn.base, eps_, hc_eps_, 20, pre_f_, post_,
                                                     comb_, h_, pre_a_, y.ffn_norm, eps_, x16_);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fx", i, x16_, R); }
      moe(y, Rf, ds::NE, ds::TOPK, true);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fy", i, y_, R); }
      mixed = allow_fuse_next && i + 1 < L_ && layers_[i + 1].eng < 0 && !steer_.active(i, 1);
      if (mixed) hc_post_mix(Rf, y_, h_, layers_[i + 1].hc_attn.fn);
      else {
        fin_now();
        ds::hc_post<<<dim3(D / 256, Rf), 256, 0, st_>>>(y_, post_, comb_, h_);
        if (steer_.active(i, 1)) steer_.apply(h_, Rf, ds::HC, i, 1, st_, base);
      }
      std::swap(pre_prev_, pre_f_);
      if (emit_on_layer && steer_.capturing()) steer_.capture(h_, ds::HC, i, st_, Rf - 1);
      if (emit_on_layer && on_layer) {
        VE_CUDA(cudaStreamSynchronize(st_));
        on_layer(i, h_, R);
      }
      return true;
    };
    cur_pass_ = 0;
    cur_lora_ = false;
    // 1. Prelude: [0, core_start), never adapted; do not fuse hc_post_mix across core_start boundary
    for (int i = 0; i < loop_core_start_ && head; i++)
      run_visit(i, i + 1 < loop_core_start_, true);
    if (head && loop_depth_ > 1) {
      const int Ra = R - base;
      VE_CUDA(cudaMemcpyAsync(anchor_h_, h_, (size_t)Ra * ds::HC * D * 2, cudaMemcpyDeviceToDevice, st_));
      VE_CUDA(cudaMemcpyAsync(anchor_pre_, pre_prev_, (size_t)Ra * ds::HC * 4, cudaMemcpyDeviceToDevice, st_));
    }
    // 2. Core passes p = 0 .. loop_depth_ - 1 over [core_start, core_end)
    for (int p = 0; p < loop_depth_ && head; p++) {
      if (p >= 1) {
        const int Ra = R - base;
        if (loop_ref_) {
          if ((loop_ref_first_ && p == 1) || (!loop_ref_first_ && p == loop_depth_ - 1))
            VE_CUDA(cudaMemcpyAsync(loop_ref_, h_, (size_t)Ra * ds::HC * D * 2, cudaMemcpyDeviceToDevice, st_));
        }
        const int slot = std::min(p, loop_trained_passes_ - 1);
        const LoopEntry& ew = loop_entries_[slot - 1];
        if (ew.is_zero) {
          VE_CUDA(cudaMemcpyAsync(h_, anchor_h_, (size_t)Ra * ds::HC * D * 2, cudaMemcpyDeviceToDevice, st_));
        } else {
          const int M = Ra * ds::HC;
          ds::loop_entry_rms<<<M, 256, 0, st_>>>(anchor_h_, h_, M, loop_rms_);
          ds::loop_entry_proj_a<<<dim3(loop_entry_rank_, (M + 7) / 8), 256, 0, st_>>>(
              anchor_h_, h_, loop_rms_, ew.a_t, M, loop_entry_rank_, loop_mid_);
          ds::loop_entry_apply<<<dim3(D / 128, (M + 7) / 8), 128, 0, st_>>>(
              anchor_h_, h_, loop_rms_, loop_mid_, ew.b, ew.gs, ew.gm, M, loop_entry_rank_, h_);
        }
        VE_CUDA(cudaMemcpyAsync(pre_prev_, anchor_pre_, (size_t)Ra * ds::HC * 4, cudaMemcpyDeviceToDevice, st_));
      }
      cur_pass_ = p;
      cur_lora_ = (p >= 1) || loop_control_;
      mixed = false;
      const bool last_pass = (p == loop_depth_ - 1);
      for (int i = loop_core_start_; i < loop_core_end_ && head; i++)
        run_visit(i, i + 1 < loop_core_end_, last_pass);
    }
    // 3. Optional LoopCD-Hidden contrast before coda layer core_end
    if (head && loop_depth_ >= 2 && loop_omega_ != 0.f) {
      const int Ra = R - base;
      ds::loop_cd_apply<<<Ra * ds::HC, 256, 0, st_>>>(h_, loop_ref_, Ra * ds::HC, loop_omega_);
    }
    // 4. Coda: [core_end, L_), LoRA active iff depth > 1 or control
    cur_pass_ = 0;
    cur_lora_ = (loop_depth_ > 1) || loop_control_;
    mixed = false;
    for (int i = loop_core_end_; i < L_ && head; i++)
      run_visit(i, i + 1 < L_, true);
    cur_pass_ = 0;
    cur_lora_ = false;
  } else {
    for (int i = 0; i < L_; i++) {
      const Layer& y = layers_[i];
      if (bounded && i >= jb_) {   // rows [k, R): k .. row0_[i] add only their window KV (layer jb_: every row)
        const int k = i == jb_ ? 0 : row0_[i - 1];
        if (k >= R) { head = false; break; }
        rebase_rows(k - base);
        base = k;
        qskip_ = row0_[i] - k;
      }
      const int Ra = R - base;
      if (y.eng >= 0) engram(i, R - base, base);
      if (dsp_)   // the drafter's context: the INPUT of target layers tgt (after Engram), mean over the hc streams
        for (int k = 0; k < 3; k++)
          if (dsp_->tgt[k] == i) ds::hc_mean<<<dim3(D / 256, Ra), 256, 0, st_>>>(h_, k, dsp_->mh);
      // attention sub-block: own mixes from its input; collapse with the previous FFN's pre
      if (!mixed) ds::hc_mix<<<dim3(ds::MIX_KS, Ra), 128, 0, st_>>>(h_, y.hc_attn.fn, mix_);
      ds::hc_coef_collapse<<<Ra, ds::CN_T, 0, st_>>>(mix_, y.hc_attn.scale, y.hc_attn.base, eps_, hc_eps_, 20, pre_a_, post_,
                                                   comb_, h_, pre_prev_, y.attn_norm, eps_, x16_);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ax", i, x16_, R); }
      attention(i, Ra, pos0 + base);
      if (bounded && i >= jb_) {   // the FFN on the full rows only
        const int a = row0_[i];
        qskip_ = 0;
        if (a >= R) { head = false; break; }
        rebase_rows(a - base);
        base = a;
      }
      const int Rf = R - base;
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("ay", i, y_, R); }
      // FFN sub-block (its mixes with the attention's hc_post): collapse with the attention's pre
      if (steer_.active(i, 0)) {
        fin_now();
        ds::hc_post<<<dim3(D / 256, Rf), 256, 0, st_>>>(y_, post_, comb_, h_);
        steer_.apply(h_, Rf, ds::HC, i, 0, st_, base);
        ds::hc_mix<<<dim3(ds::MIX_KS, Rf), 128, 0, st_>>>(h_, y.hc_ffn.fn, mix_);
      } else {
        hc_post_mix(Rf, y_, h_, y.hc_ffn.fn);
      }
      ds::hc_coef_collapse<<<Rf, ds::CN_T, 0, st_>>>(mix_, y.hc_ffn.scale, y.hc_ffn.base, eps_, hc_eps_, 20, pre_f_, post_,
                                                   comb_, h_, pre_a_, y.ffn_norm, eps_, x16_);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fx", i, x16_, R); }
      moe(y, Rf, ds::NE, ds::TOPK, true);
      if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("fy", i, y_, R); }
      mixed = i + 1 < L_ && layers_[i + 1].eng < 0 && !steer_.active(i, 1);   // an Engram layer adds to h before its mixes
      if (mixed) hc_post_mix(Rf, y_, h_, layers_[i + 1].hc_attn.fn);
      else {
        fin_now();
        ds::hc_post<<<dim3(D / 256, Rf), 256, 0, st_>>>(y_, post_, comb_, h_);
        if (steer_.active(i, 1)) steer_.apply(h_, Rf, ds::HC, i, 1, st_, base);
      }
      std::swap(pre_prev_, pre_f_);
      if (steer_.capturing()) steer_.capture(h_, ds::HC, i, st_, Rf - 1);
      if (on_layer) {
        VE_CUDA(cudaStreamSynchronize(st_));
        on_layer(i, h_, R);
      }
    }
  }
  qskip_ = 0;
  if (head) {   // (a bounded step whose last row no end needs computes no logits: not the prompt's last chunk)
    const int Rh = R - base, rh = r0 - base;
    ds::hc_collapse_norm<<<Rh, ds::CN_T, 0, st_>>>(h_, pre_prev_, norm_, eps_, x16_, nullptr);
    if (on_sub) { VE_CUDA(cudaStreamSynchronize(st_)); on_sub("hd", L_, x16_ + (size_t)rh * D, Rh - rh); }   // head input
    if (head3_ && head3_main_ && R <= DEC_R && !no_dec()) dmm(head3_, 1, x16_ + (size_t)rh * D, 0, Rh - rh, D, vocab_local_, logits_);
    else mmbf(head_, vocab_local_, D, x16_ + (size_t)rh * D, Rh - rh, logits_);
    VE_CUDA(cudaMemcpyAsync(lpos_, pos_ + rh, (Rh - rh) * 4, cudaMemcpyDeviceToDevice, st_));
  }
  rebase_rows(-base);
  row0_.clear();   // this step's only (a multi-sequence step does not recompute it)
}

// bounded prefill: the step's row-indexed buffers (those a row's state passes through from layer to layer) shifted by
// d rows; the per-sub-block scratch is indexed from the first live row anyway
void Dsv41::rebase_rows(int d) {
  if (!d) return;
  h_ += (ptrdiff_t)d * ds::HC * D;
  mix_ += (ptrdiff_t)d * ds::MIX_KS * (ds::NMIX + 1);
  pre_prev_ += (ptrdiff_t)d * 4; pre_a_ += (ptrdiff_t)d * 4; pre_f_ += (ptrdiff_t)d * 4; post_ += (ptrdiff_t)d * 4;
  comb_ += (ptrdiff_t)d * 16;
  pos_ += d;
  topk_ += (ptrdiff_t)d * ds::ITOPK;
  ckeep_ += (ptrdiff_t)d * ds::CTOPK;
  if (dsp_) dsp_->mh += (ptrdiff_t)d * 3 * D;
  if (img_cur_) img_cur_ += d;
  if (anchor_h_) anchor_h_ += (ptrdiff_t)d * ds::HC * D;
  if (anchor_pre_) anchor_pre_ += (ptrdiff_t)d * ds::HC;
  if (loop_ref_) loop_ref_ += (ptrdiff_t)d * ds::HC * D;
}

// the next prefill step's image-span rows (both ranks: the follower gets the embeddings over the host channel)
void Dsv41::stage_images(const std::vector<int>& rows, const uint16_t* emb) {
  if (leader()) {
    send_cmd(CMD_IMG, rows, 0, (int)rows.size());
    comm_->send_host(emb, rows.size() * D * 2);
  }
  stage_images_local(rows, emb);
}

void Dsv41::stage_images_local(const std::vector<int>& rows, const uint16_t* emb) {
  VE_CHECK((int)rows.size() <= pf_max_, "stage_images: %zu rows (max %d)", rows.size(), pf_max_);
  if (rows.empty()) return;
  VE_CUDA(cudaMemcpyAsync(img_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(img_stage_, emb, rows.size() * D * 2, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaStreamSynchronize(st_));   // emb is the caller's host buffer
  n_img_ = (int)rows.size();
}

void Dsv41::prefill_ends(const std::vector<int>& ends) {
  if (j0_ < 0 && std::find(ends.begin(), ends.end(), Model::REPLAY) == ends.end()) return;
  if (leader()) send_cmd(CMD_ENDS, ends);
  ends_ = ends;
}

// ---------------------------------------------------------------- serving (Model)

namespace {
struct Cmd {
  int op, n, pos0, a;
  float temp, top_p;
  int top_k, pad;
  unsigned long long seed;
};
}

void Dsv41::send_cmd(int op, const std::vector<int>& data, int pos0, int a, float temp, int top_k, float top_p,
                     unsigned long long seed) {
  Cmd c{op, (int)data.size(), pos0, a, temp, top_p, top_k, 0, seed};
  comm_->send_host(&c, sizeof c);
  if (c.n) comm_->send_host(data.data(), (size_t)c.n * 4);
}

const float* Dsv41::step(const std::vector<int>& tokens, int pos0) {
  if (leader()) send_cmd(CMD_STEP, tokens, pos0);
  return step_local(tokens, pos0);
}

// the generator calls this at every request's start, before it may restore a snapshot into the sequence: the state stays
// (a step at position 0 starts a new sequence: reset_local)
void Dsv41::reset() {}

void Dsv41::select_slot(int s) {
  if (s == slot_) return;
  if (leader()) send_cmd(CMD_SELECT, {}, 0, s);
  select_local(s);
}

void Dsv41::accept(int n) { accept_local(n); }

// keep the first n rows of the last step: the Engram history and the ratio-2 compressors' pending state follow; the
// position-indexed caches (window ring of RING >= WIN + 16, compressed KV, index keys) are rewritten before any read
void Dsv41::accept_local(int n) {
  VE_CHECK(n >= 1 && n <= step_R_, "accept %d of %d rows", n, step_R_);
  if (n == step_R_) return;
  VE_CHECK(step_R_ <= DEC_R, "accept %d of a %d-row step", n, step_R_);
  pf_join();
  pf_pos_ = -1;
  hist_.resize(step_pos0_ + n);
  if ((step_pos0_ + n) % 2)   // the kept prefix ends on an even position: its row waits in the state
    for (int s = 0; s < 4; s++)
      if (cmp_save_[s] && src_ratio_[s] == 2) {
        VE_CUDA(cudaMemcpyAsync(cst_kv_[s], cmp_save_[s] + (size_t)(n - 1) * LAT, LAT * 4, cudaMemcpyDeviceToDevice, st_));
        VE_CUDA(cudaMemcpyAsync(cst_g_[s], cmp_save_[s] + (size_t)(DEC_R + n - 1) * LAT, LAT * 4, cudaMemcpyDeviceToDevice, st_));
      }
  step_R_ = n;
}

// ---- prefix cache: the state after the last step (a prompt's end) that is not position-indexed. The compressed KV and
// index keys of positions before it are not rewritten by later steps; the window rings (pos % RING) are
template <class F> void Dsv41::snap_parts(F&& f) {
  f(ring_, (size_t)L_ * ds::RING * LAT * 2);
  if (ring_loop_) f(ring_loop_, (size_t)(loop_depth_ - 1) * (loop_core_end_ - loop_core_start_) * ds::RING * LAT * 2);
  if (dsp_) f(dsp_->ring, dsp_->st.size() * (size_t)ds::RING * LAT * 2);
  for (int s = 0; s < 4; s++)
    if (cst_kv_[s] && src_ratio_[s] == 2) {
      f(cst_kv_[s], (size_t)LAT * 4);
      f(cst_g_[s], (size_t)LAT * 4);
    }
  f(logits_, (size_t)vocab_local_ * 4);   // restored as row 0; saved from the last row (snap_save)
}

void Dsv41::snap_save(int id) {
  if (leader()) send_cmd(CMD_SNAP_SAVE, {}, 0, id);
  VE_CHECK(id >= 0 && id < nsnap_, "snap_save: snapshot %d of %d", id, nsnap_);
  VE_CHECK(logits_rows_ >= 1 && step_R_ >= 1, "snap_save: no step to snapshot");
  uint8_t* p = snap_h_ + (size_t)id * snap_sz_;
  const float* last_row = logits_ + (size_t)(logits_rows_ - 1) * vocab_local_;
  snap_parts([&](void* src, size_t b) {
    VE_CUDA(cudaMemcpyAsync(p, src == logits_ ? last_row : src, b, cudaMemcpyDeviceToHost, st_));
    p += b;
  });
  snap_host_[id] = {(int)hist_.size(), dsp_ ? dsp_->last : -1, slot_};
  VE_CUDA(cudaStreamSynchronize(st_));
}

// back as if a step had just ended at position pos (= the snapshot's last position): one logits row
void Dsv41::snap_restore(int id, int pos) {
  if (leader()) send_cmd(CMD_SNAP_RESTORE, {}, pos, id);
  VE_CHECK(id >= 0 && id < nsnap_ && snap_host_[id].n > 0 && snap_host_[id].slot == slot_, "snap_restore: snapshot %d is not slot %d's",
           id, slot_);
  const SnapHost& sh = snap_host_[id];
  VE_CHECK(pos == sh.n - 1 && (int)hist_.size() >= sh.n, "snap_restore: snapshot of %d positions at %d (the sequence holds %zu)",
           sh.n, pos, hist_.size());
  if (all_logits_) set_all_logits(false);
  pf_join();
  pf_pos_ = -1;
  const uint8_t* p = snap_h_ + (size_t)id * snap_sz_;
  snap_parts([&](void* dst, size_t b) {
    VE_CUDA(cudaMemcpyAsync(dst, p, b, cudaMemcpyHostToDevice, st_));
    p += b;
  });
  VE_CUDA(cudaMemcpyAsync(lpos_, &pos, 4, cudaMemcpyHostToDevice, st_));
  hist_.resize(sh.n);   // a function of the tokens, which the generator found to be the snapshot's
  if (dsp_) dsp_->last = sh.last;
  step_pos0_ = sh.n - 1;
  step_R_ = 1;
  logits_rows_ = 1;
  VE_CUDA(cudaStreamSynchronize(st_));
}

// ---- prefix cache on disk: an entry is one file per rank, every part padded to 4 KB and written / read with
// O_DIRECT through the pinned staging buffer (the page cache is not filled with entries; it holds the Engram rows):
// a 4 KB header, per compressed-KV source its first n / ratio entries (compressed KV, index key codes, their scales),
// then the snapshot's parts (snap_parts order). The tokens (Engram history) come from the generator.
namespace {
using pfile::PALIGN;
using pfile::PFile;
struct PHeader {
  char magic[8];          // "VEPCDS1\0"
  int n, last, nsrc;      // positions, the drafter's newest absorbed position, compressed-KV sources
  int ratio[4];
  unsigned long long snap_sz, total;
};
}  // namespace

std::string Dsv41::persist_path(int entry) const {
  return pdir_ + "/" + std::to_string(entry) + ".r" + std::to_string(rank_);
}

bool Dsv41::persist_agree(bool ok) {
  if (tp_ == 1) return ok;
  const float v[16] = {ok ? 0.f : 1.f};
  VE_CUDA(cudaMemcpyAsync(pok_, v, sizeof v, cudaMemcpyHostToDevice, st_));
  comm_->allreduce(pok_, 16, st_);
  float r[16];
  VE_CUDA(cudaMemcpyAsync(r, pok_, sizeof r, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  return r[0] == 0.f;
}

bool Dsv41::persist_save(int snap_id, int entry) {
  if (leader()) send_cmd(CMD_PERSIST_SAVE, {}, entry, snap_id);
  return persist_agree(persist_save_local(snap_id, entry));
}

bool Dsv41::persist_save_local(int snap_id, int entry) {
  if (pdir_.empty() || snap_id < 0 || snap_id >= nsnap_) return false;
  const SnapHost& sh = snap_host_[snap_id];
  if (sh.n <= 0 || sh.slot != slot_ || (int)hist_.size() < sh.n) return false;   // its caches are this slot's
  const std::string path = persist_path(entry), tmp = path + ".tmp";
  bool ok;
  {
    PFile f(tmp, true, pst_, PST_BYTES);
    PHeader h{};
    std::memcpy(h.magic, "VEPCDS1", 8);
    h.n = sh.n; h.last = sh.last; h.nsrc = nsrc_;
    for (int s = 0; s < nsrc_; s++) h.ratio[s] = src_ratio_[s];
    h.snap_sz = snap_sz_;
    f.put(&h, sizeof h, false, st_);
    f.align_w();
    pf_join();
    VE_CUDA(cudaStreamSynchronize(st_));
    for (int s = 0; s < nsrc_; s++) {
      const size_t T = (size_t)sh.n / src_ratio_[s];
      f.put(ckv_[s], T * ds::CKV_B, true, st_); f.align_w();
      f.put(ikq_[s], T * ds::IKQ_B, true, st_); f.align_w();
      f.put(iks_[s], T * ds::IKS_B, true, st_); f.align_w();
    }
    f.put(snap_h_ + (size_t)snap_id * snap_sz_, snap_sz_, false, st_);
    ok = f.finish_w();
  }
  ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool Dsv41::persist_load(int entry, const std::vector<int>& tokens) {
  if (leader()) send_cmd(CMD_PERSIST_LOAD, tokens, 0, entry);
  return persist_agree(persist_load_local(entry, tokens));
}

// into the selected slot, as snap_restore: a step just ended at position n - 1. A failed load leaves the slot's state
// unusable past its positions: the generator then drops what it knew of the slot and prefills from 0
bool Dsv41::persist_load_local(int entry, const std::vector<int>& tokens) {
  if (pdir_.empty()) return false;
  const int n = (int)tokens.size();
  if (n <= 0 || n > cap_) return false;
  PFile f(persist_path(entry), false, pst_, PST_BYTES);
  if (!f.ok) return false;
  PHeader h{};
  f.get(&h, sizeof h, false, st_);
  f.align_r();
  bool ok = f.ok && !std::memcmp(h.magic, "VEPCDS1", 8) && h.n == n && h.nsrc == nsrc_ && h.snap_sz == snap_sz_;
  for (int s = 0; ok && s < nsrc_; s++) ok = h.ratio[s] == src_ratio_[s];
  if (!ok) return false;
  if (all_logits_) set_all_logits(false);
  pf_join();
  pf_pos_ = -1;
  VE_CUDA(cudaStreamSynchronize(st_));
  for (int s = 0; s < nsrc_; s++) {
    const size_t T = (size_t)n / src_ratio_[s];
    f.get(ckv_[s], T * ds::CKV_B, true, st_); f.align_r();
    f.get(ikq_[s], T * ds::IKQ_B, true, st_); f.align_r();
    f.get(iks_[s], T * ds::IKS_B, true, st_); f.align_r();
  }
  snap_parts([&](void* dst, size_t b) { f.get(dst, b, true, st_); });
  if (!f.ok) return false;
  const int pos = n - 1;
  VE_CUDA(cudaMemcpyAsync(lpos_, &pos, 4, cudaMemcpyHostToDevice, st_));
  hist_.resize(n);
  for (int i = 0; i < n; i++) hist_[i] = tmap_[tokens[i]];
  if (dsp_) dsp_->last = h.last;
  step_pos0_ = n - 1;
  step_R_ = 1;
  logits_rows_ = 1;
  VE_CUDA(cudaStreamSynchronize(st_));
  return true;
}

void Dsv41::persist_drop(int entry) {
  if (leader()) send_cmd(CMD_PERSIST_DROP, {}, 0, entry);
  if (!pdir_.empty()) ::unlink(persist_path(entry).c_str());
}

// the slot's sequence back to its first pos positions (a replay follows: Generator::prefix_replay); the compressed KV
// and index keys of those positions stay, the rest of the state is rebuilt by the replay's steps
int Dsv41::replay_rows() const { return loop_depth_ > 1 ? 0 : ds::WIN * (L_ + 1); }

void Dsv41::rewind(int pos) {
  if (leader()) send_cmd(CMD_REWIND, {}, pos);
  rewind_local(pos);
}

void Dsv41::rewind_local(int pos) {
  VE_CHECK(pos > 0 && pos <= (int)hist_.size(), "rewind to %d: the sequence holds %zu", pos, hist_.size());
  if (all_logits_) set_all_logits(false);
  pf_join();
  pf_pos_ = -1;
  hist_.resize(pos);
  step_pos0_ = pos - 1;
  step_R_ = 1;
}

// several sequences in one decode step (<= DEC_R rows, one segment per slot): the row-wise work over all rows, the
// sequence-dependent kernels per segment (attention()); eager (the segment layout varies from step to step)
const float* Dsv41::step_multi(const std::vector<SeqRows>& segs) {
  if (segs.size() == 1) {
    select_slot(segs[0].slot);
    return step(segs[0].tokens, segs[0].pos0);
  }
  if (leader()) {   // [nseg, (slot, pos0, rows) x nseg, tokens]
    std::vector<int> d{(int)segs.size()};
    for (const SeqRows& g : segs) { d.push_back(g.slot); d.push_back(g.pos0); d.push_back((int)g.tokens.size()); }
    for (const SeqRows& g : segs) d.insert(d.end(), g.tokens.begin(), g.tokens.end());
    send_cmd(CMD_STEP_MULTI, d);
  }
  return step_multi_local(segs);
}

const float* Dsv41::step_multi_local(const std::vector<SeqRows>& segs) {
  poison();
  pf_join();
  segs_.clear();
  std::vector<int> toks;
  int R = 0;
  for (const SeqRows& g : segs) {
    for (const Seg& o : segs_) VE_CHECK(o.slot != g.slot, "step_multi: slot %d twice", g.slot);
    segs_.push_back({g.slot, g.pos0, (int)g.tokens.size(), R, g.tokens});
    R += (int)g.tokens.size();
    toks.insert(toks.end(), g.tokens.begin(), g.tokens.end());
  }
  VE_CHECK(R >= 1 && R <= DEC_R, "step_multi: %d rows", R);
  const int home = slot_;
  for (size_t k = 0; k < segs_.size(); k++) {   // each sequence's host state, as step_local does for one
    const Seg& g = segs_[k];
    use_slot_dev(g.slot);
    if (g.pos0 == 0) reset_local();
    if (g.pos0 > 0 && g.pos0 < (int)hist_.size() && g.pos0 > step_pos0_) accept_local(g.pos0 - step_pos0_);
    VE_CHECK(g.pos0 == (int)hist_.size() && g.pos0 + g.n <= cap_, "step_multi: slot %d at %d (holds %zu of %d)", g.slot, g.pos0,
             hist_.size(), cap_);
    for (int j = 0; j < g.n; j++) {
      pos_h_[g.a + j] = g.pos0 + j;
      hist_.push_back(tmap_[segs[k].tokens[j]]);
    }
    step_pos0_ = g.pos0;
    step_R_ = g.n;
    rope_fill(g.pos0 - 2, g.pos0 + g.n);
  }
  eng_set_ = 0;
  eng_reads_.clear();
  for (size_t li = 0; li < eng_layers_.size(); li++) {   // layer 0's reads of every segment, then layer 1's
    for (const Seg& g : segs_) {
      use_slot_dev(g.slot);
      engram_rows((int)li, g.n, g.pos0, 0, nullptr, eng_reads_, g.a);
    }
    if (li == 0) eng_split_ = eng_reads_.size();
  }
  use_slot_dev(home);
  if (io_) {
    auto publish = [this](int li) {
      std::atomic_thread_fence(std::memory_order_release);
      reinterpret_cast<volatile int*>(eng_flag_h_)[li] = eng_flag_h_[li] + 1;
    };
    if (uring_) uring_->run(eng_reads_, eng_split_, publish);
    else {
      const std::vector<EngRead> a(eng_reads_.begin(), eng_reads_.begin() + eng_split_), b(eng_reads_.begin() + eng_split_, eng_reads_.end());
      io_dec_->run(a); publish(0);
      io_dec_->run(b); publish(1);
    }
  }
  VE_CUDA(cudaMemcpyAsync(tok_, toks.data(), R * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pos_, pos_h_.data(), R * 4, cudaMemcpyHostToDevice, st_));
  steer_.upload_segs(segs, R, st_);
  logits_rows_ = R;   // every row's logits
  // eager: a graph per segment layout gave nothing measurable, and the layouts' instantiated graphs piled up in memory
  // (a C4 run with sampling took the node's free memory to 0)
  device_step(R, 0, segs_[0].pos0);
  VE_CUDA(cudaStreamSynchronize(st_));
  return logits_;
}

void Dsv41::accept_multi(const std::vector<int>& n) {
  if (segs_.empty()) {
    for (int k : n) accept(k);
    return;
  }
  if (leader()) send_cmd(CMD_ACCEPT_MULTI, n);
  accept_multi_local(n);
}

// per segment of the last multi step: keep its first n[k] rows, and feed them to the slot's drafter window (the
// one-sequence rounds that follow draft from it)
void Dsv41::accept_multi_local(const std::vector<int>& n) {
  VE_CHECK(n.size() == segs_.size(), "accept_multi: %zu counts for %zu segments", n.size(), segs_.size());
  const int home = slot_;
  for (size_t k = 0; k < segs_.size(); k++) {
    const Seg& g = segs_[k];
    use_slot_dev(g.slot);
    if (n[k] < g.n) accept_local(n[k]);
    if (dsp_) {
      dspark_absorb_dev(n[k], g.a);
      dsp_->last = g.pos0 + n[k] - 1;
    }
  }
  use_slot_dev(home);
  VE_CUDA(cudaStreamSynchronize(st_));
}

// the picks of the last step's first R logits rows: greedy (temperature <= 0), seeded sampling with u = Philox(seed,
// position), or per-row rules rs_dev. Two ranks: each its vocabulary half's top candidates, exchanged and merged
void Dsv41::pick(int R, float temperature, int top_k, float top_p, unsigned long long seed, const ops::RowSample* rs_dev,
                 int* out) {
  VE_CHECK(R >= 1 && R <= logits_rows_, "pick: %d rows (%d kept)", R, logits_rows_);
  if (rs_dev) temperature = 1.f;
  if (tp_ == 1) {
    if (temperature <= 0.f) ops::argmax_rows<<<R, 1024, 0, st_>>>(logits_, vocab_local_, pick_dev_);
    else ops::sample_rows<<<R, 128, 0, st_>>>(logits_, vocab_local_, temperature, top_k, top_p, seed, lpos_, pick_dev_, rs_dev);
  } else {
    const int K = temperature <= 0.f ? 1 : ops::SAMPLE_K;
    ops::launch_topk(logits_, R, vocab_local_, vocab_off_, K, cand_local_, st_);
    comm_->exchange(cand_local_, cand_remote_, (size_t)R * K * 2, st_);
    const float* c0 = rank_ == 0 ? cand_local_ : cand_remote_;
    const float* c1 = rank_ == 0 ? cand_remote_ : cand_local_;
    ops::merge_pick<<<R, 32, 0, st_>>>(c0, c1, K, temperature, top_k, top_p, seed, lpos_, pick_dev_, rs_dev);
  }
  VE_CUDA(cudaMemcpyAsync(out, pick_dev_, R * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

void Dsv41::argmax_all(int R, int* out) {
  if (leader()) send_cmd(CMD_ARGMAX, {}, 0, R);
  pick(R, 0.f, 0, 1.f, 0, nullptr, out);
}

void Dsv41::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (leader()) send_cmd(CMD_SAMPLE, {}, 0, R, temperature, top_k, top_p, seed);
  pick(R, temperature, top_k, top_p, seed, nullptr, out);
}

void Dsv41::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  static_assert(sizeof(ops::RowSample) % 4 == 0, "RowSample in ints");
  if (leader()) {
    std::vector<int> d(R * sizeof(ops::RowSample) / 4);
    std::memcpy(d.data(), rs.data(), R * sizeof(ops::RowSample));
    send_cmd(CMD_SAMPLE_MULTI, d, 0, R);
  }
  VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), R * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
  pick(R, 1.f, 0, 1.f, 0, rs_dev_, out);
}

void Dsv41::serve_follower() {
  VE_CHECK(tp_ > 1 && rank_ == 1, "serve_follower: only tp rank 1 follows");
  std::vector<int> d, out(pf_max_);
  for (;;) {
    Cmd c;
    comm_->recv_host(&c, sizeof c);
    d.resize(c.n);
    if (c.n) comm_->recv_host(d.data(), (size_t)c.n * 4);
    switch (c.op) {
      case CMD_STOP: return;
      case CMD_STEP: step_local(d, c.pos0); break;
      case CMD_RESET: reset_local(); break;
      case CMD_ARGMAX: pick(c.a, 0.f, 0, 1.f, 0, nullptr, out.data()); break;
      case CMD_SAMPLE: pick(c.a, c.temp, c.top_k, c.top_p, c.seed, nullptr, out.data()); break;
      case CMD_SAMPLE_MULTI: {
        std::vector<ops::RowSample> rs(c.a);
        std::memcpy(rs.data(), d.data(), c.a * sizeof(ops::RowSample));
        VE_CUDA(cudaMemcpyAsync(rs_dev_, rs.data(), c.a * sizeof(ops::RowSample), cudaMemcpyHostToDevice, st_));
        pick(c.a, 1.f, 0, 1.f, 0, rs_dev_, out.data());
        break;
      }
      case CMD_DF_DRAFT: { int o[DEC_R]; float f[DEC_R]; dspark_draft(c.a, c.pos0, o, f); break; }
      case CMD_DF_ABSORB: dspark_absorb(c.a); break;
      case CMD_DF_VERIFY: {
        int o[DEC_R], dn[DEC_R], nd; float f[DEC_R];
        const ops::RowSample g{c.temp, c.top_k, c.top_p, 0, c.seed};
        block_verify(d, c.pos0, o, dn, f, &nd, &g);
        break;
      }
      case CMD_HINT: step_hint_local(d, c.pos0); break;
      case CMD_SELECT: select_local(c.a); break;
      case CMD_STEP_MULTI: {
        std::vector<SeqRows> sg(d[0]);
        size_t o = 1 + 3 * (size_t)d[0];
        for (int k = 0; k < d[0]; k++) {
          sg[k].slot = d[1 + 3 * k];
          sg[k].pos0 = d[2 + 3 * k];
          sg[k].tokens.assign(d.begin() + o, d.begin() + o + d[3 + 3 * k]);
          o += d[3 + 3 * k];
        }
        step_multi_local(sg);
        break;
      }
      case CMD_ACCEPT_MULTI: accept_multi_local(d); break;
      case CMD_DF_VERIFY_MULTI: {   // [sampled, RowSample ints of every row]
        std::vector<int> pk(DEC_R), acc;
        std::vector<int> dr(7 * segs_.size());
        std::vector<float> cf(7 * segs_.size());
        std::vector<ops::RowSample> rs;
        if (d[0]) {
          rs.resize((d.size() - 1) * 4 / sizeof(ops::RowSample));
          std::memcpy(rs.data(), d.data() + 1, rs.size() * sizeof(ops::RowSample));
        }
        block_verify_multi_local(d[0] ? rs.data() : nullptr, pk.data(), acc, dr.data(), cf.data());
        break;
      }
      case CMD_SNAP_SAVE: snap_save(c.a); break;
      case CMD_SNAP_RESTORE: snap_restore(c.a, c.pos0); break;
      case CMD_ENDS: ends_ = d; break;
      case CMD_REWIND: rewind_local(c.pos0); break;
      case CMD_PERSIST_SAVE: persist_save(c.a, c.pos0); break;
      case CMD_PERSIST_LOAD: persist_load(c.a, d); break;
      case CMD_PERSIST_DROP: persist_drop(c.a); break;
      case CMD_IMG: {
        std::vector<uint16_t> e((size_t)c.a * D);
        comm_->recv_host(e.data(), e.size() * 2);
        stage_images_local(d, e.data());
        break;
      }
      case CMD_STEER: steer_.set_slot(c.a, c.temp); break;
      case CMD_STEER_LOAD: {
        std::vector<uint8_t> raw(c.a);
        if (c.a > 0) comm_->recv_host(raw.data(), raw.size());
        if (steer_.load_bytes(raw.data(), raw.size(), st_)) clear_graphs();
        break;
      }
      case CMD_STEER_CAP: steer_.enable_capture(c.a != 0); break;
      default: VE_CHECK(false, "follower: unknown command %d", c.op);
    }
  }
}

void Dsv41::clear_graphs() {
  VE_CUDA(cudaStreamSynchronize(st_));
  for (SlotState& st : slot_st_) {
    for (auto& row : st.graph)
      for (cudaGraphExec_t& g : row)
        if (g) { cudaGraphExecDestroy(g); g = nullptr; }
  }
  for (auto& row : graph_)
    for (cudaGraphExec_t& g : row)
      if (g) { cudaGraphExecDestroy(g); g = nullptr; }
  for (cudaGraphExec_t& g : dsp_multi_graph_)
    if (g) { cudaGraphExecDestroy(g); g = nullptr; }
}

void Dsv41::set_steer(float alpha) {
  if (leader()) send_cmd(CMD_STEER, {}, 0, slot_, alpha);
  steer_.set_slot(slot_, alpha);
}

bool Dsv41::load_steer(const std::string& path) {
  std::vector<uint8_t> raw;
  if (rank_ == 0) {
    if (!steer_.read_file_bytes(path, raw)) return false;
    if (leader()) {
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

void Dsv41::set_hidden_capture(bool on) {
  if (leader()) send_cmd(CMD_STEER_CAP, {}, 0, on ? 1 : 0);
  steer_.enable_capture(on);
}

bool Dsv41::get_hidden_last(std::vector<float>& out) {
  return steer_.read_capture(out, st_);
}

void Dsv41::stop_follower() {
  if (leader()) send_cmd(CMD_STOP, {});
}

}  // namespace ve
