"""Slipstream numpy reference for Muse Glimmer 1.5 (`muse_glimmer`, 30B dense hybrid SWA+NoPE).

Matches Hugging Face `transformers` `modeling_muse_glimmer.py` and supports both ModelOpt NVFP4
(`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) and BF16 (`meta-models/Muse-Glimmer-1.5-30B`) checkpoints.

    python engine/ref/glimmer.py --snapshot <dir> --prompt "The capital of Denmark is" --top 10
    python engine/ref/glimmer.py --snapshot <dir> --prompt "The capital of Denmark is" --greedy 12
    python engine/ref/glimmer.py --snapshot <dir> --prompt "..." --dump out.npz
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import bf16_to_f32, dequant_nvfp4  # noqa: E402
from st import Checkpoint  # noqa: E402

DEFAULT_SNAPSHOT = "~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/*"
PFX = "model.language_model."
F32 = np.float32


def silu(x):
    with np.errstate(over="ignore"):
        return x / (F32(1.0) + np.exp(-x))


def sigmoid(x):
    with np.errstate(over="ignore"):
        return F32(1.0) / (F32(1.0) + np.exp(-x))


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps))


def topk(x, k):
    idx = np.argpartition(-x, k - 1, axis=-1)[:, :k]
    v = np.take_along_axis(x, idx, -1)
    o = np.argsort(-v, axis=-1, kind="stable")
    return np.take_along_axis(idx, o, -1), np.take_along_axis(v, o, -1)


class Model:
    def __init__(self, snapshot=DEFAULT_SNAPSHOT, layers=None, verbose=True):
        matches = sorted(glob.glob(os.path.expanduser(snapshot)))
        assert matches, f"snapshot not found: {snapshot}"
        self.snapshot = matches[-1]
        self.c = c = json.load(open(f"{self.snapshot}/config.json"))["text_config"]
        self.ck = Checkpoint(self.snapshot)
        self.verbose = verbose
        self.D = c["hidden_size"]
        self.nL = layers or c["num_hidden_layers"]
        self.kinds = c["layer_types"]
        self.thetas = c["layer_rope_theta"]
        self.win = c["sliding_window"]
        self.eps = c["rms_norm_eps"]
        self.post_eps = c.get("post_norm_eps", 1e-8)
        self.n_h = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.hd = c["head_dim"]
        self.qk_scale = F32(c.get("qk_scale_factor", 1.0))
        self.out_mult = F32(c.get("output_multiplier", 1.0))
        self.softcap = F32(c.get("final_logit_softcapping", 0.0))
        theta = c["rope_parameters"]["rope_theta"]
        self.inv_freq = 1.0 / (theta ** (np.arange(0, self.hd, 2, dtype=np.float64) / self.hd))

    def mat(self, name):
        """Load linear or embedding weight as fp32 [N, K], dequantizing ModelOpt NVFP4 if needed."""
        w = self.ck.get(name)
        dt = self.ck.index[name][3]
        if dt == "U8":
            sc = self.ck.get(name + "_scale")
            s2 = float(self.ck.get(name + "_scale_2").reshape(()))
            return dequant_nvfp4(w, sc, s2)
        if dt == "BF16":
            return bf16_to_f32(w)
        if dt in ("F32", "F16"):
            return w.astype(F32)
        raise ValueError(f"{name}: unexpected dtype {dt}")

    def vec(self, name):
        t = self.ck.get(name)
        dt = self.ck.index[name][3]
        return bf16_to_f32(t) if dt == "BF16" else t.astype(F32)

    def embed_rows(self, ids):
        """Lookup only the needed rows from embed_tokens (works for both NVFP4 and BF16)."""
        name = PFX + "embed_tokens.weight"
        dt = self.ck.index[name][3]
        if dt == "U8":
            # Read full NVFP4 packed table (~1.35 GB) once and dequantize only requested rows
            if not hasattr(self, "_emb_cache"):
                self._emb_cache = (
                    self.ck.get(name),
                    self.ck.get(name + "_scale"),
                    float(self.ck.get(name + "_scale_2").reshape(())),
                )
            w, sc, s2 = self._emb_cache
            raw = dequant_nvfp4(w[ids], sc[ids], s2)
        else:
            raw = self.mat(name)[ids]
        return rms(raw, self.eps)

    def rope(self, x, pos):
        """NeoX rotate_half over full head_dim (128). x: [T, nh, hd]."""
        ang = pos[:, None].astype(np.float64) * self.inv_freq[None, :]
        c = np.cos(ang).astype(F32)[:, None, :]
        s = np.sin(ang).astype(F32)[:, None, :]
        half = self.hd // 2
        x1, x2 = x[:, :, :half], x[:, :, half:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def forward(self, ids, trace_row=None):
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        pos = np.arange(T, dtype=np.int64)
        h = self.embed_rows(ids)
        traces = {}
        if trace_row is not None:
            traces["embed"] = h[trace_row].copy()

        t0 = time.time()
        scale = F32(self.hd ** -0.5)
        rep = self.n_h // self.n_kv

        for l in range(self.nL):
            lp = f"{PFX}layers.{l}."
            # Input centered RMSNorm
            x = rms(h, self.eps) * (F32(1.0) + self.vec(lp + "input_layernorm.weight"))

            # Self-attention
            sa = lp + "self_attn."
            q = (x @ self.mat(sa + "q_proj.weight").T).reshape(T, self.n_h, self.hd)
            k = (x @ self.mat(sa + "k_proj.weight").T).reshape(T, self.n_kv, self.hd)
            v = (x @ self.mat(sa + "v_proj.weight").T).reshape(T, self.n_kv, self.hd)
            gate = x @ self.mat(sa + "gate_proj.weight").T

            q = rms(q, self.eps) * self.qk_scale
            k = rms(k, self.eps)
            if self.thetas[l]:
                q = self.rope(q, pos)
                k = self.rope(k, pos)

            k_rep = np.repeat(k, rep, axis=1)  # [T, n_h, hd]
            v_rep = np.repeat(v, rep, axis=1)
            scores = np.einsum("thd,shd->hts", q, k_rep) * scale  # [n_h, T, T]
            diff = pos[:, None] - pos[None, :]
            if self.kinds[l] == "sliding_attention":
                mask = (diff < 0) | (diff >= self.win)
            else:
                mask = diff < 0
            scores = np.where(mask[None, :, :], F32(-1e30), scores)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            attn_out = np.einsum("hts,shd->thd", probs, v_rep).reshape(T, self.n_h * self.hd)
            attn_out = attn_out * sigmoid(gate)
            o = attn_out @ self.mat(sa + "o_proj.weight").T
            o = rms(o, self.post_eps) * (F32(1.0) + self.vec(lp + "post_attention_layernorm.weight"))
            h = h + o

            # MLP
            x = rms(h, self.eps) * (F32(1.0) + self.vec(lp + "pre_feedforward_layernorm.weight"))
            g = x @ self.mat(lp + "mlp.gate_proj.weight").T
            u = x @ self.mat(lp + "mlp.up_proj.weight").T
            m = (silu(g) * u) @ self.mat(lp + "mlp.down_proj.weight").T
            m = rms(m, self.post_eps) * (F32(1.0) + self.vec(lp + "post_feedforward_layernorm.weight"))
            h = h + m

            if trace_row is not None and l in (0, 1, 3, 25, self.nL - 1):
                traces[f"l{l}"] = h[trace_row].copy()
            if self.verbose and ((l + 1) % 13 == 0 or l == 0):
                print(f"  layer {l + 1}/{self.nL} ({time.time() - t0:.1f}s)", flush=True)

        # Final RMSNorm (plain weight, NOT 1+w!)
        h_final = rms(h, self.eps) * self.vec(PFX + "norm.weight")
        logits = h_final @ self.mat("lm_head.weight").T
        if self.out_mult != 1.0:
            logits = logits * self.out_mult
        if self.softcap > 0.0:
            logits = self.softcap * np.tanh(logits / self.softcap)
        return logits, h_final, traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--prompt", default="The capital of Denmark is")
    ap.add_argument("--ids", default="", help="comma-separated token ids instead of prompt")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--greedy", type=int, default=0)
    ap.add_argument("--dump", default="")
    a = ap.parse_args()

    m = Model(a.snapshot, layers=a.layers)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(m.snapshot, "tokenizer.json"))
    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        ids = [m.c["bos_token_id"]] + tok.encode(a.prompt, add_special_tokens=False).ids
    print(f"ids ({len(ids)}): {ids}", flush=True)

    logits, h_final, traces = m.forward(ids, trace_row=len(ids) - 1)
    top_ids, top_vals = topk(logits, max(a.top, 20))
    print(f"Top {a.top} for last pos ({len(ids) - 1}):")
    for tid, val in zip(top_ids[-1, :a.top], top_vals[-1, :a.top]):
        print(f"  {int(tid):7d}  {val:8.4f}  {tok.decode([int(tid)])!r}")

    if a.dump:
        np.savez(
            a.dump,
            prompt_ids=np.array(ids, dtype=np.int32),
            top20_ids=top_ids.astype(np.int32),
            top20_logits=top_vals.astype(np.float32),
            logits_last=logits[-1].astype(np.float32),
            hidden_post_last=h_final[-1].astype(np.float32),
            **{f"trace_{k}": v for k, v in traces.items()},
        )
        print(f"dumped {a.dump}")

    for step in range(a.greedy):
        nxt = int(top_ids[-1, 0])
        ids.append(nxt)
        print(f"step {step + 1}: {nxt} -> {tok.decode([nxt])!r}", flush=True)
        if step + 1 < a.greedy:
            logits, _, _ = m.forward(ids)
            top_ids, top_vals = topk(logits, 5)


if __name__ == "__main__":
    main()
