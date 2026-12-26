#!/usr/bin/env python3
"""Multi-domain calibration corpus generator for Slipstream EXL3 v2 quantization & KL healing.

Prevents WikiText2 overfitting by mixing five balanced domains critical for real-world DGX Spark
usage:
  1. Code (Python, C++/CUDA, Rust, TypeScript)
  2. Agentic JSON tool calls & schemas
  3. Step-by-step mathematical & algorithmic reasoning
  4. English + Danish / Nordic technical and natural prose
  5. Long-context structured logs & diffs

Zero external downloads required; deterministic seed; exports JSONL or raw text chunks ready for
`exl3_quant.py` Hessian collection and `exl3_heal.py` forward-KL healing.
"""
import argparse
import json
import random

DOMAINS = {
    "code": [
        """__global__ void fused_rmsnorm_fp8(const half* x, const float* w, uint8_t* q, half* sc, int D, float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x, tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < D; i += blockDim.x) { float v = __half2float(x[r*D+i]); ss += v*v; }
    float inv = rsqrtf(block_reduce_sum(ss, sh) / D + eps);
    float amax = 0.f;
    for (int i = tid; i < D; i += blockDim.x) amax = fmaxf(amax, fabsf(__half2float(x[r*D+i]) * inv * w[i]));
    float s = block_reduce_max(amax, sh) / 448.f;
    if (tid == 0) sc[r] = __float2half(s > 0.f ? s : 1.f);
}""",
        """def viterbi_decode(trellis, k_bits, codebook):
    states = 1 << 16
    prev = [0.0] * states
    for t, row in enumerate(trellis):
        nxt = [float('inf')] * states
        for s in range(states):
            for step in range(1 << k_bits):
                ns = ((s << k_bits) | step) & 0xFFFF
                cost = prev[s] + (row - codebook[ns]) ** 2
                if cost < nxt[ns]:
                    nxt[ns] = cost
        prev = nxt
    return min(range(states), key=lambda s: prev[s])""",
        """pub struct RadixNode {
    pub tokens: Vec<u32>,
    pub page_ids: Vec<i32>,
    pub ref_count: usize,
    pub children: std::collections::HashMap<u32, Box<RadixNode>>,
}
impl RadixNode {
    pub fn longest_prefix(&self, query: &[u32]) -> usize {
        self.tokens.iter().zip(query.iter()).take_while(|(a, b)| a == b).count()
    }
}""",
    ],
    "tool_calls": [
        '{"role":"assistant","tool_calls":[{"id":"call_01","type":"function","function":{"name":"run_benchmark","arguments":"{\\"model\\":\\"Qwen4-35B-A3B\\",\\"suites\\":[\\"decode_c1\\",\\"prefix_cache\\"],\\"max_tokens\\":256}"}}]}',
        '{"role":"assistant","tool_calls":[{"id":"call_02","type":"function","function":{"name":"edit_file","arguments":"{\\"path\\":\\"engine/src/runtime/generator.cpp\\",\\"line\\":210,\\"replacement\\":\\"best_step_ms_[R] = std::min(best_step_ms_[R], ms);\\"}"}}]}',
        '{"type":"object","required":["status","metrics","warnings"],"properties":{"status":{"enum":["ok","warn","fail"]},"metrics":{"type":"object","properties":{"tok_s":{"type":"number"},"gb_s":{"type":"number"}}},"warnings":{"type":"array","items":{"type":"string"}}}}',
    ],
    "reasoning": [
        "Problem: A DGX Spark GB10 has 273 GB/s LPDDR5x bandwidth. A 35B MoE model activates 3.2B parameters per token. At 3.0 bpw EXL3, each decode step reads 3.2e9 * 3.0 / 8 = 1.20 GB. At 85% memory efficiency (232 GB/s), theoretical decode throughput is 232 / 1.20 = 193.3 tok/s before attention and overhead.",
        "Proof sketch: Let Q be a frozen discrete trellis matrix and D_u, D_v diagonal positive scale matrices. Because forward KL(p_T || p_S) is convex in the student logits and smooth in log(d_u), log(d_v), projected AdamW with cosine decay converges to a stationary point without changing a single trellis bit (+0 B memory overhead).",
    ],
    "danish_and_english": [
        "På en enkelt NVIDIA DGX Spark med 64 GB eller 128 GB samlet LPDDR5x-hukommelse er båndbredden den primære flaskehals under token-generering. Ved at kombinere halv-bit EXL3 kvantisering (2,5 og 3,5 bpw) med FP8 KV-cache og spekulativ dekodning opnår man både højere kvalitet pr. gigabyte og markant hurtigere svartider i daglig brug.",
        "When two DGX Sparks are linked over 200 GbE ConnectX-7 RoCEv2 with jumbo frames (MTU 9000), tensor-parallel all-reduce latency drops to a few dozen microseconds per layer, allowing 100B+ models to stream at nearly 2x single-node bandwidth.",
    ],
    "logs_and_diffs": [
        """diff --git a/engine/src/kernels/exl3.cuh b/engine/src/kernels/exl3.cuh
@@ -24,3 +24,8 @@
 template <int B> constexpr int bits_to_x2() { return B == 25 ? 5 : (B == 35 ? 7 : 2 * B); }
+__host__ inline int infer_bits(uint64_t trellis_bytes, uint64_t K, uint64_t N) {
+  const uint64_t bx2 = (trellis_bytes * 16) / (K * N);
+  return bx2 == 5 ? 25 : (bx2 == 7 ? 35 : (int)(bx2 / 2));
+}""",
        "[2026-12-26T18:45:12Z] INFO router: model=Qwen4-35B-A3B tp=2 best_r1_ms=11.4 eff_gb_s=441.2 slow_state=false prefix_hit=32768 kv_mode=fp8 expert_cache_hit=96.4%",
    ],
}


def generate_samples(n_samples=64, target_chars=1800, seed=42, weights=None):
    """Generate deterministic balanced multi-domain calibration samples."""
    rng = random.Random(seed)
    names = list(DOMAINS.keys())
    w = [weights.get(k, 1.0) for k in names] if weights else [1.0] * len(names)
    out = []
    for idx in range(n_samples):
        dom = names[idx % len(names)] if not weights else rng.choices(names, weights=w, k=1)[0]
        parts = []
        pool = DOMAINS[dom]
        while sum(len(p) for p in parts) < target_chars:
            parts.append(rng.choice(pool))
            # Mix in cross-domain glue so activations see realistic transitions
            if rng.random() < 0.25:
                other = rng.choice(names)
                parts.append(rng.choice(DOMAINS[other]))
        text = "\n\n".join(parts)[:target_chars]
        out.append({"id": idx, "domain": dom, "text": text})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate balanced multi-domain calibration corpus for Slipstream EXL3 v2")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--chars", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rows = generate_samples(a.samples, a.chars, a.seed)
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} calibration samples across {len(DOMAINS)} domains to {a.out}")
    else:
        counts = {}
        for r in rows:
            counts[r["domain"]] = counts.get(r["domain"], 0) + 1
        print(json.dumps({"samples": len(rows), "chars_each": a.chars, "domains": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
