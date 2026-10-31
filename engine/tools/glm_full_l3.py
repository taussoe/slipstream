"""Calibration activations of the full GLM-5.3's first MoE layer (layer 3) from the BF16 checkpoint, for the research/17
layer test on the full model (does it take K2 better than Flash?): embedding and layers 0-3 (3 dense layers, then MLA
+ router of layer 3) in torch fp32 from the BF16 weights, the MoE input rows and the routing appended like the engine's
VE_CALIB_DUMP (L3.x16 f16 [n][6144], L3.ids int32 [n][9] (8 routed + the shared expert's index 256), L3.w f32 [n][9]).
Only the shards holding the embedding and layers 0-3 are needed (tools: ~/vquant/q2/full_dl.py).

GlmMoeDsa as DeepSeek-V3: MLA (q_lora 2048, kv_lora 512, 64 heads, nope 192 + rope 64 interleaved, v 256, scale
256^-0.5, theta 8e6), RMSNorm eps 1e-5, sigmoid router with e_score_correction_bias (n_group 1), top-8 normalized x 2.5.
The DSA indexer keeps the top 2048 keys, so sequences of <= 2048 tokens attend densely: the corpus (token ids, the
Flash calibration's corpus_{0,1,2}.txt, 55k ids each) runs as independent 2048-token sequences.
    python glm_full_l3.py <snapshot> <out_dir> corpus_0.txt corpus_1.txt corpus_2.txt [--device cuda]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open

PART = 55000
SEQ = 2048


class W:
    def __init__(self, snap, dev):
        self.ix = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
        self.snap, self.dev, self.h = snap, dev, {}

    def __call__(self, name):
        f = self.ix[name]
        if f not in self.h:
            self.h[f] = safe_open(f"{self.snap}/{f}", "pt")
        return self.h[f].get_tensor(name).to(self.dev).float()


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_interleave(x, cos, sin):   # x [..., S, 64] interleaved pairs -> half-split, then the usual rotation
    s = x.shape
    x = x.reshape(*s[:-1], s[-1] // 2, 2).transpose(-1, -2).reshape(s)
    h = s[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snap"); ap.add_argument("out"); ap.add_argument("corpus", nargs="+")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = a.device
    torch.set_num_threads(os.cpu_count())
    c = json.load(open(f"{a.snap}/config.json"))
    c = c.get("text_config", c)
    H, D = c["num_attention_heads"], c["hidden_size"]
    NOPE, ROPE, VD, KVL = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    eps = c["rms_norm_eps"]
    assert c["n_group"] == 1 and c["scoring_func"] == "sigmoid" and c["norm_topk_prob"] and c["first_k_dense_replace"] == 3
    w = W(a.snap, dev)
    E = w("model.embed_tokens.weight")
    L = []
    for i in range(4):
        p = f"model.layers.{i}."
        y = {k: w(p + k + ".weight") for k in ("input_layernorm", "post_attention_layernorm", "self_attn.q_a_proj",
                                               "self_attn.q_a_layernorm", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
                                               "self_attn.kv_a_layernorm", "self_attn.kv_b_proj", "self_attn.o_proj")}
        if i < 3:
            y.update({k: w(p + "mlp." + k + ".weight") for k in ("gate_proj", "up_proj", "down_proj")})
        else:
            y["router"] = w(p + "mlp.gate.weight")
            y["bias"] = w(p + "mlp.gate.e_score_correction_bias")
        L.append(y)
    inv = 1.0 / (c["rope_parameters"]["rope_theta"] ** (torch.arange(0, ROPE, 2, device=dev).float() / ROPE))
    pos = torch.arange(SEQ, device=dev).float()
    fr = torch.outer(pos, inv)
    emb = torch.cat([fr, fr], -1)
    COS, SIN = emb.cos(), emb.sin()
    scale = (NOPE + ROPE) ** -0.5
    os.makedirs(a.out, exist_ok=True)
    fx, fi, fw = (open(f"{a.out}/L3.{s}", "wb") for s in ("x16", "ids", "w"))
    t0, done = time.time(), 0
    for part in a.corpus:
        ids = [int(t) for t in open(part).read().split()][:PART]
        for s0 in range(0, len(ids), SEQ):
            t = torch.tensor(ids[s0:s0 + SEQ], device=dev)
            S = len(t)
            cos, sin = COS[:S], SIN[:S]
            h = E[t]
            for i, y in enumerate(L):
                x = rms(h, y["input_layernorm"], eps)
                q = (rms(x @ y["self_attn.q_a_proj"].T, y["self_attn.q_a_layernorm"], eps) @ y["self_attn.q_b_proj"].T)
                q = q.view(S, H, NOPE + ROPE).transpose(0, 1)                                      # [H, S, 256]
                ckv = x @ y["self_attn.kv_a_proj_with_mqa"].T
                kv = rms(ckv[:, :KVL], y["self_attn.kv_a_layernorm"], eps) @ y["self_attn.kv_b_proj"].T
                kv = kv.view(S, H, NOPE + VD).transpose(0, 1)
                kpe = rope_interleave(ckv[:, KVL:][None], cos, sin)                                 # [1, S, 64]
                qq = torch.cat([q[..., :NOPE], rope_interleave(q[..., NOPE:], cos, sin)], -1)
                kk = torch.cat([kv[..., :NOPE], kpe.expand(H, S, ROPE)], -1)
                att = torch.nn.functional.scaled_dot_product_attention(qq[None], kk[None], kv[None, ..., NOPE:],
                                                                       is_causal=True, scale=scale)[0]
                h = h + att.transpose(0, 1).reshape(S, H * VD) @ y["self_attn.o_proj"].T
                x = rms(h, y["post_attention_layernorm"], eps)
                if i < 3:
                    h = h + (torch.nn.functional.silu(x @ y["gate_proj"].T) * (x @ y["up_proj"].T)) @ y["down_proj"].T
                    continue
                sc = torch.sigmoid(x @ y["router"].T)
                top = torch.topk(sc + y["bias"], 8, -1).indices
                wt = sc.gather(-1, top)
                wt = wt / wt.sum(-1, keepdim=True) * c["routed_scaling_factor"]
                n_exp = y["router"].shape[0]
                ids9 = torch.cat([top, torch.full((S, 1), n_exp, device=dev)], -1).int()
                w9 = torch.cat([wt, torch.ones(S, 1, device=dev)], -1).float()
                fx.write(x.half().cpu().numpy().tobytes())
                fi.write(ids9.cpu().numpy().tobytes())
                fw.write(w9.cpu().numpy().tobytes())
            done += S
        print(f"{part}: {done} tokens, {time.time() - t0:.0f} s", flush=True)
    for f in (fx, fi, fw):
        f.close()
    open(f"{a.out}/done", "w").write(str(done))
    print("FULL_L3_DONE", done, flush=True)


if __name__ == "__main__":
    main()
