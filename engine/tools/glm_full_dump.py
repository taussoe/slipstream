"""Calibration activations of the full GLM-5.3's MoE layers from the BF16 checkpoint, for the research/17 layer test on
the full model (does it take K2 better than Flash?), streamed layer by layer on the CPU: the 1.5 TB checkpoint never
has to be on disk at once. The whole corpus' hidden states (the Flash calibration's corpus_{0,1,2}.txt, token ids, 55k
each) go through layer after layer in torch fp32; at the --dump layers the MoE input rows and the routing are written
like the engine's VE_CALIB_DUMP (L<n>.x16 f16 [n][6144], L<n>.ids int32 [n][9] (8 routed + the shared expert's index
256), L<n>.w f32 [n][9]), the input of tools/exl3_layer_test.py. --ppl: at the end the corpus perplexity per part (the
end-to-end check of this reference).

GlmMoeDsa as DeepSeek-V3: MLA (q_lora 2048, kv_lora 512, 64 heads, nope 192 + rope 64 interleaved, v 256, scale
256^-0.5, theta 8e6), RMSNorm eps 1e-5, 3 dense layers, then sigmoid router with e_score_correction_bias (n_group 1),
top-8 normalized x 2.5 plus the shared expert. The DSA indexer keeps the top 2048 keys, so sequences of <= 2048 tokens
attend densely: the corpus runs as independent 2048-token sequences.

Two processes (both in the pytorch image, it has huggingface_hub):
    python glm_full_dump.py fetch <shard_dir> <last_layer> [--ahead 50]
        downloads zai-org/GLM-5.3-BF16's shards in layer order into <shard_dir> (marker <shard>.ok when complete),
        at most --ahead shards on disk
    python glm_full_dump.py run <shard_dir> <out_dir> corpus_0.txt corpus_1.txt corpus_2.txt --dump 3,10,20 [--ppl]
        waits for each layer's shards, deletes a shard after its last layer; the hidden state is saved after every
        layer (<out_dir>/h.pt), a restart resumes there
"""
import argparse
import json
import os
import re
import time

import torch

REPO = "zai-org/GLM-5.3-BF16"
PART = 55000
SEQ = 2048
META = ("config.json", "model.safetensors.index.json")


def shard_layers(d):
    """shard file -> layers using it (-1: embedding, final norm, lm_head)"""
    ix = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
    use = {}
    for k, f in ix.items():
        m = re.match(r"model\.layers\.(\d+)\.", k)
        use.setdefault(f, set()).add(int(m.group(1)) if m else -1)
    return ix, use


def fetch(a):
    from huggingface_hub import hf_hub_download
    os.makedirs(a.shards, exist_ok=True)
    for f in META:
        hf_hub_download(REPO, f, local_dir=a.shards)
    _, use = shard_layers(a.shards)
    need = sorted((min(ls), f) for f, ls in use.items() if min(ls) <= a.last)
    for _, f in need:
        if os.path.exists(f"{a.shards}/{f}.ok") or os.path.exists(f"{a.shards}/{f}.used"):
            continue
        while len([x for x in os.listdir(a.shards) if x.endswith(".ok")]) >= a.ahead:
            time.sleep(10)
        t0 = time.time()
        for i in range(5):
            try:
                hf_hub_download(REPO, f, local_dir=a.shards)
                break
            except Exception as ex:   # noqa: BLE001 -- network hiccups: retry
                print(f"{f}: {ex}, retry", flush=True)
                time.sleep(30)
        open(f"{a.shards}/{f}.ok", "w").close()
        print(f"{f}: {os.path.getsize(f'{a.shards}/{f}') / (time.time() - t0) / 1e6:.0f} MB/s", flush=True)
    print("FETCH_DONE", flush=True)


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_interleave(x, cos, sin):   # x [..., S, 64] interleaved pairs -> half-split, then the usual rotation
    s = x.shape
    x = x.reshape(*s[:-1], s[-1] // 2, 2).transpose(-1, -2).reshape(s)
    h = s[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


def run(a):
    from safetensors import safe_open
    torch.set_num_threads(a.threads)
    while not os.path.exists(f"{a.shards}/{META[1]}"):
        time.sleep(5)
    c = json.load(open(f"{a.shards}/config.json"))
    c = c.get("text_config", c)
    H, D = c["num_attention_heads"], c["hidden_size"]
    NOPE, ROPE, VD, KVL = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    eps, NE, K = c["rms_norm_eps"], c["n_routed_experts"], c["num_experts_per_tok"]
    assert c["n_group"] == 1 and c["scoring_func"] == "sigmoid" and c["norm_topk_prob"] and c["first_k_dense_replace"] == 3
    dumps = sorted(int(x) for x in a.dump.split(","))
    last = c["num_hidden_layers"] - 1 if a.ppl else dumps[-1]
    ix, use = shard_layers(a.shards)
    last_use = {f: max(ls) for f, ls in use.items()}
    handles = {}

    def get(name):
        f = ix[name]
        while not os.path.exists(f"{a.shards}/{f}.ok"):
            time.sleep(5)
        if f not in handles:
            handles[f] = safe_open(f"{a.shards}/{f}", "pt")
        return handles[f].get_tensor(name)

    def done_with(L):
        for f, lu in last_use.items():
            if lu <= L and os.path.exists(f"{a.shards}/{f}.ok"):
                handles.pop(f, None)
                os.remove(f"{a.shards}/{f}")
                os.replace(f"{a.shards}/{f}.ok", f"{a.shards}/{f}.used")

    os.makedirs(a.out, exist_ok=True)
    ids = []
    for part in a.corpus:
        ids.append(torch.tensor([int(t) for t in open(part).read().split()][:PART]))
    seqs = [(p, s0, min(s0 + SEQ, len(t))) for p, t in enumerate(ids) for s0 in range(0, len(t), SEQ)]
    off = torch.cumsum(torch.tensor([0] + [len(t) for t in ids]), 0).tolist()
    N = off[-1]
    hp = f"{a.out}/head.pt"
    if a.ppl and not os.path.exists(hp):
        torch.save({"norm": get("model.norm.weight").float(), "head": get("lm_head.weight")}, hp)   # bf16, 1.9 GB
    ck = f"{a.out}/h.pt"
    if os.path.exists(ck):
        st = torch.load(ck)
        h, L0 = st["h"], st["layer"] + 1
        print(f"resume at layer {L0}", flush=True)
    else:
        E = get("model.embed_tokens.weight")
        h = torch.cat([E[t].float() for t in ids])
        del E
        L0 = 0
    done_with(-1)
    inv = 1.0 / (c["rope_parameters"]["rope_theta"] ** (torch.arange(0, ROPE, 2).float() / ROPE))
    fr = torch.outer(torch.arange(SEQ).float(), inv)
    emb = torch.cat([fr, fr], -1)
    COS, SIN = emb.cos(), emb.sin()
    scale = (NOPE + ROPE) ** -0.5
    t0 = time.time()
    for L in range(L0, last + 1):
        p = f"model.layers.{L}."
        y = {k: get(p + k + ".weight").float() for k in ("input_layernorm", "post_attention_layernorm", "self_attn.q_a_proj",
                                                        "self_attn.q_a_layernorm", "self_attn.q_b_proj",
                                                        "self_attn.kv_a_proj_with_mqa", "self_attn.kv_a_layernorm",
                                                        "self_attn.kv_b_proj", "self_attn.o_proj")}
        for (pp, s0, s1) in seqs:
            r0, r1 = off[pp] + s0, off[pp] + s1
            S = s1 - s0
            cos, sin = COS[:S], SIN[:S]
            x = rms(h[r0:r1], y["input_layernorm"], eps)
            q = rms(x @ y["self_attn.q_a_proj"].T, y["self_attn.q_a_layernorm"], eps) @ y["self_attn.q_b_proj"].T
            q = q.view(S, H, NOPE + ROPE).transpose(0, 1)                                     # [H, S, 256]
            ckv = x @ y["self_attn.kv_a_proj_with_mqa"].T
            kv = rms(ckv[:, :KVL], y["self_attn.kv_a_layernorm"], eps) @ y["self_attn.kv_b_proj"].T
            kv = kv.view(S, H, NOPE + VD).transpose(0, 1)
            kpe = rope_interleave(ckv[:, KVL:][None], cos, sin)                                # [1, S, 64]
            qq = torch.cat([q[..., :NOPE], rope_interleave(q[..., NOPE:], cos, sin)], -1)
            kk = torch.cat([kv[..., :NOPE], kpe.expand(H, S, ROPE)], -1)
            att = torch.nn.functional.scaled_dot_product_attention(qq[None], kk[None], kv[None, ..., NOPE:],
                                                                   is_causal=True, scale=scale)[0]
            h[r0:r1] += att.transpose(0, 1).reshape(S, H * VD) @ y["self_attn.o_proj"].T
        x = rms(h, y["post_attention_layernorm"], eps)
        del y
        if L < 3:
            g, u, d = (get(p + f"mlp.{m}_proj.weight").float() for m in ("gate", "up", "down"))
            for i in range(0, N, 8192):
                xi = x[i:i + 8192]
                h[i:i + 8192] += (torch.nn.functional.silu(xi @ g.T) * (xi @ u.T)) @ d.T
            del g, u, d
        else:
            sc = torch.sigmoid(x @ get(p + "mlp.gate.weight").float().T)
            top = torch.topk(sc + get(p + "mlp.gate.e_score_correction_bias").float(), K, -1).indices
            wt = sc.gather(-1, top)
            wt = wt / wt.sum(-1, keepdim=True) * c["routed_scaling_factor"]
            del sc
            if L in dumps:
                ids9 = torch.cat([top, torch.full((N, 1), NE)], -1).int()
                w9 = torch.cat([wt, torch.ones(N, 1)], -1).float()
                for s, t in (("x16", x.half()), ("ids", ids9), ("w", w9)):
                    t.numpy().tofile(f"{a.out}/L{L}.{s}")
            for e in range(NE + 1):
                q = p + (f"mlp.experts.{e}." if e < NE else "mlp.shared_experts.")
                g, u, d = (get(q + f"{m}_proj.weight").float() for m in ("gate", "up", "down"))
                if e < NE:
                    tok, slot = torch.nonzero(top == e, as_tuple=True)
                    if len(tok):
                        xi = x[tok]
                        h.index_add_(0, tok, ((torch.nn.functional.silu(xi @ g.T) * (xi @ u.T)) @ d.T) * wt[tok, slot][:, None])
                else:
                    for i in range(0, N, 8192):
                        xi = x[i:i + 8192]
                        h[i:i + 8192] += (torch.nn.functional.silu(xi @ g.T) * (xi @ u.T)) @ d.T
            del top, wt
        del x
        torch.save({"h": h, "layer": L}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        done_with(L)
        print(f"layer {L}: {time.time() - t0:.0f} s, |h| {h.norm(dim=-1).mean():.1f}" + (" (dumped)" if L in dumps else ""),
              flush=True)
    if a.ppl:
        st = torch.load(hp)
        norm, hd = st["norm"], st["head"].float()
        for pp in range(len(ids)):
            nll, n = 0.0, 0
            for (q_, s0, s1) in seqs:
                if q_ != pp:
                    continue
                r0, r1 = off[pp] + s0, off[pp] + s1
                lg = rms(h[r0:r1 - 1], norm, eps) @ hd.T
                nll += float(torch.nn.functional.cross_entropy(lg, ids[pp][s0 + 1:s1], reduction="sum"))
                n += s1 - s0 - 1
            print(f"{a.corpus[pp]}: ppl {torch.exp(torch.tensor(nll / n)):.3f} ({n} tokens)", flush=True)
    open(f"{a.out}/done", "w").write(str(N))
    print("FULL_DUMP_DONE", N, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch"); f.add_argument("shards"); f.add_argument("last", type=int)
    f.add_argument("--ahead", type=int, default=50)
    r = sp.add_parser("run"); r.add_argument("shards"); r.add_argument("out"); r.add_argument("corpus", nargs="+")
    r.add_argument("--dump", required=True); r.add_argument("--ppl", action="store_true")
    r.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    fetch(a) if a.cmd == "fetch" else run(a)


if __name__ == "__main__":
    main()
