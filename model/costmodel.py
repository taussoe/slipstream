"""
slipstream cost model: bytes-per-accepted-token (BPAT) for batch-1 decode on 1-2 DGX Sparks.

Everything at batch 1 on GB10 is bandwidth-bound, so the engine's single currency is
bytes read from LPDDR5x per *accepted* token. This model estimates tok/s for the three
target models under different quantization, speculation and two-node strategies.

All parameter values come from research/04 (hardware) and research/06 (model configs).
They are estimates; every assumption is a named constant so measurements can replace it.
"""
from dataclasses import dataclass, replace
import itertools

# ---------------- hardware (research/04) ----------------
BW = 245e9            # measured: our FP4 GEMV streams 242-250 GB/s on chip (bench/phase0, 2026-10-03)
LINK_BW = 7.2e9        # measured effective per-message rate of c2c_allreduce (64 KB: 13.3 us - 4.2 us); raw link ~13.6 GB/s per half
LAT_NCCL = 30e-6      # NCCL small all-reduce over RoCE, measured 22-40 us
LAT_CUSTOM = 4.2e-6    # measured: c2c_allreduce GPU-to-GPU, <=1 KB (bench/phase0, 2026-10-03); size term added below
MEM_USABLE = 115e9    # usable for weights+KV per Spark


@dataclass(frozen=True)
class Model:
    name: str
    layers: int           # all layers (attention collectives under TP)
    moe_layers: int
    E: int                # routed experts
    k: int                # top-k
    shared: int           # shared experts
    p_expert: float       # params per expert
    p_nonexpert_active: float  # attention/linear-attn/dense FFN/embeddings/lm_head read per step
    p_lm_head: float
    p_total_nonexpert: float   # resident non-expert params (excluding n-gram/Engram tables)
    hidden: int
    state_bytes: float    # recurrent state read+write per round (fp32), linear-attn hybrids


GLM = Model("GLM-5.3-Flash", 45, 42, 288, 8, 1, 25.17e6, 8.3e9, 0.63e9, 16.8e9, 4096, 0.28e9)
# non-expert active 4.31B incl. 0.64B gated-residual mixers (research/08, verified from checkpoint)
QWEN = Model("Qwen3.8-Flash-Next", 48, 48, 512, 10, 1, 4.915e6, 4.31e9, 0.64e9, 5.1e9, 2560, 0.23e9)
DSK = Model("DeepSeek-V4.1-Flash", 40, 40, 384, 6, 1, 35.39e6, 6.0e9, 0.66e9, 8.4e9, 5120, 0.01e9)
MODELS = [GLM, QWEN, DSK]


@dataclass(frozen=True)
class Quant:
    name: str
    bits_expert_hot: float     # bits/weight incl. scales for frequently routed experts
    bits_expert_cold: float    # bits/weight for rarely routed experts (capacity tier)
    hot_fraction_mass: float   # fraction of routing *mass* that lands on hot experts
    hot_fraction_count: float  # fraction of experts that are hot
    bits_nonexpert: float


Q_BASE = Quant("NVFP4 experts + FP8 rest", 4.5, 4.5, 1.0, 1.0, 8.25)
Q_FP4ALL = Quant("NVFP4 everywhere (W4A16)", 4.5, 4.5, 1.0, 1.0, 4.5)
Q_TRELLIS = Quant("trellis 3.25b experts, 4.5b rest", 3.25, 3.25, 1.0, 1.0, 4.5)
# Byte-economy: hot experts (carry ~80% of routing mass, ~35% of experts) at 3.25b,
# cold experts at 2.25b (they cost capacity but little bandwidth).
Q_BYTEECON = Quant("byte-economy hot3.25/cold2.25, 4.5 rest", 3.25, 2.25, 0.80, 0.35, 4.5)
QUANTS = [Q_BASE, Q_FP4ALL, Q_TRELLIS, Q_BYTEECON]


def resident_bytes(m: Model, q: Quant) -> float:
    n_exp = m.moe_layers * (m.E + m.shared)
    exp_params = n_exp * m.p_expert
    hot = exp_params * q.hot_fraction_count
    cold = exp_params - hot
    return hot * q.bits_expert_hot / 8 + cold * q.bits_expert_cold / 8 + m.p_total_nonexpert * q.bits_nonexpert / 8


def distinct_experts(m: Model, rows: int, beta: float) -> float:
    """Distinct routed experts touched per layer by a verify window of `rows` rows.
    beta=1 -> independent routing (worst case); beta<1 -> routing locality between
    consecutive tokens. Capped by the independent-uniform expectation."""
    indep = m.E * (1 - (1 - m.k / m.E) ** rows)
    return min(indep, m.k * rows ** beta)


def round_bytes(m: Model, q: Quant, rows: int, beta: float) -> float:
    bits_exp = q.hot_fraction_mass * q.bits_expert_hot + (1 - q.hot_fraction_mass) * q.bits_expert_cold
    experts = m.moe_layers * (distinct_experts(m, rows, beta) + m.shared) * m.p_expert * bits_exp / 8
    return experts + m.p_nonexpert_active * q.bits_nonexpert / 8 + m.state_bytes


def draft_bytes(m: Model, q: Quant, depth: int, vocab_prune: float) -> float:
    """MTP chain: each step ~ one layer's active weights + lm_head (optionally vocab-pruned)."""
    per_layer = (m.p_nonexpert_active - 2 * m.p_lm_head) / m.layers + (m.k + m.shared) * m.p_expert
    step = per_layer * q.bits_nonexpert / 8 + m.p_lm_head * vocab_prune * q.bits_nonexpert / 8
    return depth * step


def expected_accepted(p: float, depth: int) -> float:
    """Chain draft of `depth` tokens, per-token acceptance p -> expected tokens per round (incl. bonus)."""
    return sum(p ** i for i in range(depth + 1))


@dataclass(frozen=True)
class Strategy:
    name: str
    nodes: int
    expert_split: bool      # experts sharded across nodes (expert-TP on intermediate dim)
    attn_split: bool        # non-expert weights TP-sharded across nodes
    lat: float              # per-collective latency
    overhead: float         # fixed per-round host/launch overhead (s)


STRATS = [
    Strategy("1 Spark, CUDA graphs (today-ish)", 1, False, False, 0, 2.0e-3),
    Strategy("1 Spark, megakernel", 1, False, False, 0, 0.4e-3),
    Strategy("2 Sparks TP2, NCCL", 2, True, True, LAT_NCCL, 2.0e-3),
    Strategy("2 Sparks TP2, custom RDMA + megakernel", 2, True, True, LAT_CUSTOM, 0.5e-3),
    Strategy("2 Sparks expert-split only, custom RDMA", 2, True, False, LAT_CUSTOM, 0.5e-3),
]


def tok_per_s(m, q, s, depth, p, beta, vocab_prune=1.0):
    rows = depth + 1
    rb = round_bytes(m, q, rows, beta)
    bits_exp = q.hot_fraction_mass * q.bits_expert_hot + (1 - q.hot_fraction_mass) * q.bits_expert_cold
    exp_part = m.moe_layers * (distinct_experts(m, rows, beta) + m.shared) * m.p_expert * bits_exp / 8
    non_part = rb - exp_part
    if s.nodes == 2:
        node_bytes = (exp_part / 2 if s.expert_split else exp_part) + (non_part / 2 if s.attn_split else non_part)
        n_coll = (2 * m.layers if s.attn_split else 0) + (m.moe_layers if s.expert_split else 0)
        if s.attn_split and s.expert_split:
            n_coll = 2 * m.layers  # attn out + MoE out, one each per layer
        comm = n_coll * (s.lat + rows * m.hidden * 2 / LINK_BW)
    else:
        node_bytes, comm = rb, 0.0
    t = node_bytes / BW + comm + s.overhead + (draft_bytes(m, q, depth, vocab_prune) / BW / s.nodes if depth else 0)
    return expected_accepted(p, depth) / t if depth else 1 / t


def fits(m, q, s):
    return resident_bytes(m, q) <= MEM_USABLE * s.nodes


if __name__ == "__main__":
    print("Resident weight footprint (GB), excluding n-gram/Engram tables (kept on NVMe/host map):")
    for m in MODELS:
        print(f"  {m.name:22s} " + "  ".join(f"{q.name.split(' ')[0]}={resident_bytes(m, q)/1e9:6.0f}" for q in QUANTS))
    print()
    for m in MODELS:
        print(f"=== {m.name} ===")
        print(f"{'quant':42s}{'strategy':42s}{'no-spec':>9s}{'best spec (p=.8,b=.7)':>24s}{'(p=.8,b=1)':>12s}{'prose p=.6':>12s}{'code p=.9':>11s}")
        for q, s in itertools.product(QUANTS, STRATS):
            if not fits(m, q, s):
                continue
            base = tok_per_s(m, q, s, 0, 0, 1)
            best = max((tok_per_s(m, q, s, d, 0.8, 0.7, 0.25), d) for d in range(1, 8))
            worst = max(tok_per_s(m, q, s, d, 0.8, 1.0, 0.25) for d in range(1, 8))
            prose = max(tok_per_s(m, q, s, d, 0.6, 0.7, 0.25) for d in range(1, 8))
            code = max(tok_per_s(m, q, s, d, 0.9, 0.7, 0.25) for d in range(1, 10))
            print(f"{q.name:42s}{s.name:42s}{base:9.1f}{best[0]:18.1f} (d={best[1]}){worst:12.1f}{prose:12.1f}{code:11.1f}")
        print()
