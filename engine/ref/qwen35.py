"""slipstream numpy reference for Qwen3.8-27B (`qwen3_5`, dense hybrid GDN + gated full attention), whole-prompt.

Written from research/22-qwen35-27b.md, the checkpoint's config/tokenizer/template and safetensors
headers, with the official HF transformers `qwen3_5` code as math reference only.

Slow but exact: all math is float32 (BF16 weights widen to float32 exactly). Memory stays small: the prompt's T rows
go through the model one decoder layer at a time; each layer's weights are read, widened, applied to all T rows and
dropped (peak ~3 GB plus the lm_head chunk). The GDN recurrence runs token by token (fine for T <= a few hundred).

    python qwen35.py --snapshot <dir> --prompt "The capital of Denmark is" --top 10
    python qwen35.py --snapshot <dir> --chat --prompt "What is the capital of Denmark?" --dump out.npz
    python qwen35.py --snapshot <dir> --prompt "..." --greedy 8          # re-runs the whole prompt per new token
    python qwen35.py --snapshot <dir> --prompt-file data/ppl_passage.txt --max-tokens 64 --nll
    python qwen35.py --snapshot <dir> --prompt "..." --mtp [--mtp-hidden pre|post|both]

--dump writes: prompt_ids [T]; top20_ids / top20_logits [T, 20] (final logits of every prompt position);
logits_last [V]; hidden_pre_last / hidden_post_last [D] (last row before / after the final norm); with --mtp also
mtp_<variant>_top20_ids / _logits [T, 20] (row i drafts token i+2) and mtp_<variant>_hidden_last [D] (post mtp.norm).
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402

DEFAULT_SNAPSHOT = "~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/*"
PFX = "model.language_model."
F32 = np.float32


# ---------------------------------------------------------------------------------------------------
# small ops
def silu(x):
    with np.errstate(over="ignore"):          # exp(-x) -> inf for very negative x gives the correct limit 0
        return x / (F32(1.0) + np.exp(-x))


def sigmoid(x):
    with np.errstate(over="ignore"):
        return F32(1.0) / (F32(1.0) + np.exp(-x))


def softplus(x):
    return np.logaddexp(F32(0.0), x).astype(F32)


def rms(x, eps):
    """x / sqrt(mean(x^2) + eps) over the last axis (no weight)."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps))


def l2n(x, eps=1e-6):
    """x / sqrt(sum(x^2) + eps) over the last axis (GDN q/k)."""
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + F32(eps))


def lin(x, w):
    """nn.Linear without bias: x [..., in] @ w[out, in]^T."""
    return x @ w.T


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def topk(x, k):
    """Top-k of every row of a [N, V] matrix, sorted descending: (ids [N, k], values [N, k])."""
    idx = np.argpartition(-x, k - 1, axis=-1)[:, :k]
    v = np.take_along_axis(x, idx, -1)
    o = np.argsort(-v, axis=-1, kind="stable")
    return np.take_along_axis(idx, o, -1), np.take_along_axis(v, o, -1)


# ---------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, snapshot=DEFAULT_SNAPSHOT, verbose=True):
        snapshot = sorted(glob.glob(os.path.expanduser(snapshot)))[-1]
        self.snapshot = snapshot
        self.c = c = json.load(open(f"{snapshot}/config.json"))["text_config"]
        self.ck = Checkpoint(snapshot)
        self.verbose = verbose
        self.D = c["hidden_size"]
        self.nL = c["num_hidden_layers"]
        self.kinds = c["layer_types"]
        self.eps = c["rms_norm_eps"]
        self.n_h, self.n_kv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.key_dim, self.val_dim = self.nk * self.dk, self.nv * self.dv
        self.kconv = c["linear_conv_kernel_dim"]
        rp = c["rope_parameters"]
        self.rot = int(self.hd * rp["partial_rotary_factor"])                  # 64
        # mrope sections [11, 11, 10] interleave T/H/W over the 32 frequencies; for text all three position
        # components are equal, so the recomposed table is plain 1-D RoPE with these frequencies
        assert sum(rp["mrope_section"]) == self.rot // 2
        self.inv_freq = (1.0 / (rp["rope_theta"] ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot)))
        self._check()

    # ------------------------------------------------------------------ weights
    def w(self, name):
        t = self.ck.get(name)
        dt = self.ck.index[name][3]
        if dt == "BF16":
            return bf16_to_f32(t)
        if dt == "F32":
            return t.astype(F32)
        raise ValueError(f"{name}: unexpected dtype {dt}")

    def shape(self, name):
        return self.ck.index[name][4]

    def _check(self):
        """Shapes the math below relies on (research/22 §2)."""
        D, H, KV, hd = self.D, self.n_h, self.n_kv, self.hd
        conv_dim = 2 * self.key_dim + self.val_dim
        for i in range(self.nL):
            p = f"{PFX}layers.{i}."
            if self.kinds[i] == "linear_attention":
                a = p + "linear_attn."
                assert self.shape(a + "in_proj_qkv.weight") == (conv_dim, D)
                assert self.shape(a + "in_proj_z.weight") == (self.val_dim, D)
                assert self.shape(a + "in_proj_a.weight") == (self.nv, D)
                assert self.shape(a + "in_proj_b.weight") == (self.nv, D)
                assert self.shape(a + "conv1d.weight") == (conv_dim, 1, self.kconv)
                assert self.shape(a + "A_log") == (self.nv,) and self.shape(a + "dt_bias") == (self.nv,)
                assert self.shape(a + "norm.weight") == (self.dv,)
                assert self.shape(a + "out_proj.weight") == (D, self.val_dim)
            else:
                assert self.kinds[i] == "full_attention"
                self._check_attn(p + "self_attn.")
        self._check_attn("mtp.layers.0.self_attn.")
        assert self.shape("mtp.fc.weight") == (D, 2 * D)

    def _check_attn(self, a):
        D, H, KV, hd = self.D, self.n_h, self.n_kv, self.hd
        assert self.shape(a + "q_proj.weight") == (2 * H * hd, D)               # per head [q | gate]
        assert self.shape(a + "k_proj.weight") == (KV * hd, D)
        assert self.shape(a + "v_proj.weight") == (KV * hd, D)
        assert self.shape(a + "o_proj.weight") == (D, H * hd)
        assert self.shape(a + "q_norm.weight") == (hd,) and self.shape(a + "k_norm.weight") == (hd,)

    # ------------------------------------------------------------------ blocks
    def norm(self, x, w):
        """Zero-centered RMSNorm: rms(x) * (1 + w) (every norm except the GDN gated norm)."""
        return rms(x, self.eps) * (F32(1.0) + w)

    def embed(self, ids):
        return bf16_to_f32(self.ck.rows(PFX + "embed_tokens.weight", [int(t) for t in ids]))

    def rope(self, x, pos):
        """NeoX rotate-half RoPE on the first `rot` dims (pairs j <-> j + rot/2); x [T, heads, hd], pos [T]."""
        r, h = self.rot, self.rot // 2
        ang = np.asarray(pos, np.float64)[:, None] * self.inv_freq[None, :]   # [T, 32]
        cos = np.cos(ang).astype(F32)[:, None, :]
        sin = np.sin(ang).astype(F32)[:, None, :]
        out = x.copy()
        x1, x2 = x[..., :h], x[..., h:r]
        out[..., :h] = x1 * cos - x2 * sin
        out[..., h:r] = x2 * cos + x1 * sin
        return out

    def gdn(self, a, x):
        """Gated DeltaNet over T rows (fresh state). x [T, D] (already normed)."""
        T = len(x)
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        qkv = lin(x, self.w(a + "in_proj_qkv.weight"))                         # [T, 10240]
        z = lin(x, self.w(a + "in_proj_z.weight")).reshape(T, nv, dv)
        b = lin(x, self.w(a + "in_proj_b.weight"))                             # [T, 48]
        al = lin(x, self.w(a + "in_proj_a.weight"))
        cw = self.w(a + "conv1d.weight")[:, 0, :]                              # [C, 4]; tap K-1 = current token
        K = self.kconv
        pad = np.concatenate([np.zeros((K - 1, qkv.shape[1]), F32), qkv])     # causal: zeros before token 0
        u = sum(pad[j:j + T] * cw[:, j] for j in range(K))
        u = silu(u)
        q = l2n(u[:, :self.key_dim].reshape(T, nk, dk)) / F32(math.sqrt(dk))
        k = l2n(u[:, self.key_dim:2 * self.key_dim].reshape(T, nk, dk))
        v = u[:, 2 * self.key_dim:].reshape(T, nv, dv)
        rep = nv // nk
        q = np.repeat(q, rep, axis=1)                                          # v-head h uses qk-head h // rep
        k = np.repeat(k, rep, axis=1)
        beta = sigmoid(b)
        g = -np.exp(self.w(a + "A_log")) * softplus(al + self.w(a + "dt_bias"))   # [T, 48], <= 0
        S = np.zeros((nv, dk, dv), F32)
        o = np.empty((T, nv, dv), F32)
        for t in range(T):
            S *= np.exp(g[t])[:, None, None]
            mem = np.einsum("hij,hi->hj", S, k[t])
            S += k[t][:, :, None] * ((v[t] - mem) * beta[t][:, None])[:, None, :]
            o[t] = np.einsum("hij,hi->hj", S, q[t])
        o = rms(o, self.eps) * self.w(a + "norm.weight") * silu(z)             # gated norm: plain w, silu(z)
        return lin(o.reshape(T, -1), self.w(a + "out_proj.weight"))

    def attn(self, a, x, pos):
        """Gated full attention, causal over the T rows. x [T, D] (already normed)."""
        T = len(x)
        H, KV, hd = self.n_h, self.n_kv, self.hd
        qg = lin(x, self.w(a + "q_proj.weight")).reshape(T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, H * hd)                # per head [256 q | 256 gate]
        k = lin(x, self.w(a + "k_proj.weight")).reshape(T, KV, hd)
        v = lin(x, self.w(a + "v_proj.weight")).reshape(T, KV, hd)
        q = self.rope(self.norm(q, self.w(a + "q_norm.weight")), pos)
        k = self.rope(self.norm(k, self.w(a + "k_norm.weight")), pos)
        grp = H // KV
        mask = np.triu(np.full((T, T), -np.inf, F32), 1)
        o = np.empty((T, H, hd), F32)
        for h in range(H):
            g = h // grp                                                        # GQA: q head h -> kv head h // 6
            sc = (q[:, h] @ k[:, g].T) / F32(math.sqrt(hd)) + mask
            sc = np.exp(sc - sc.max(axis=1, keepdims=True))
            o[:, h] = (sc / sc.sum(axis=1, keepdims=True)) @ v[:, g]
        o = o.reshape(T, H * hd) * sigmoid(gate)
        return lin(o, self.w(a + "o_proj.weight"))

    def mlp(self, m, x):
        return lin(silu(lin(x, self.w(m + "gate_proj.weight"))) * lin(x, self.w(m + "up_proj.weight")),
                   self.w(m + "down_proj.weight"))

    def layer(self, p, kind, h, pos):
        """Plain pre-norm decoder layer: h += mixer(norm1(h)); h += mlp(norm2(h))."""
        x = self.norm(h, self.w(p + "input_layernorm.weight"))
        if kind == "linear_attention":
            h = h + self.gdn(p + "linear_attn.", x)
        else:
            h = h + self.attn(p + "self_attn.", x, pos)
        x = self.norm(h, self.w(p + "post_attention_layernorm.weight"))
        return h + self.mlp(p + "mlp.", x)

    # ------------------------------------------------------------------ whole model
    def body(self, ids):
        """All T prompt rows through the 64 layers. Returns the last layer's output (before the final norm) [T, D]."""
        t0 = time.time()
        h = self.embed(ids)
        pos = np.arange(len(ids))
        for i in range(self.nL):
            h = self.layer(f"{PFX}layers.{i}.", self.kinds[i], h, pos)
            if self.verbose and (i + 1) % 16 == 0:
                print(f"  [body] layer {i + 1}/{self.nL} {time.time() - t0:.0f}s |h| {np.sqrt((h[-1] ** 2).mean()):.3f}",
                      flush=True)
        return h

    def final_norm(self, h):
        return self.norm(h, self.w(PFX + "norm.weight"))

    def head(self, x, chunk=16384):
        """lm_head over rows x [N, D] -> logits [N, V]; the BF16 matrix is widened chunk by chunk."""
        W = self.ck.get("lm_head.weight")                                       # uint16 [V, D], 2.5 GB
        out = np.empty((len(x), W.shape[0]), F32)
        for s in range(0, W.shape[0], chunk):
            out[:, s:s + chunk] = lin(x, bf16_to_f32(W[s:s + chunk]))
        return out

    # ------------------------------------------------------------------ MTP draft layer
    def mtp(self, h_main, next_ids, order="eh"):
        """MTP over T rows: row i takes the main hidden h_i and the embedding of x_{i+1} (next_ids[i]) and drafts
        token i+2. Fusion fc · [(1+w_e) rms(embed) ; (1+w_h) rms(h)], one full-attention decoder layer with its own
        causal KV over the T rows (positions 0..T-1; RoPE is relative so a common offset does not matter),
        then mtp.norm. Returns the normed MTP hidden [T, D] (feed to head()). order 'he' swaps the concat halves
        (negative control)."""
        e = self.norm(self.embed(next_ids), self.w("mtp.pre_fc_norm_embedding.weight"))
        hn = self.norm(h_main, self.w("mtp.pre_fc_norm_hidden.weight"))
        x = lin(np.concatenate([e, hn] if order == "eh" else [hn, e], axis=1), self.w("mtp.fc.weight"))
        x = self.layer("mtp.layers.0.", "full_attention", x, np.arange(len(x)))
        return self.norm(x, self.w("mtp.norm.weight"))


# ---------------------------------------------------------------------------------------------------
class Tok:
    """Tokenizer (HF `tokenizers`, tokenization only) + chat template (jinja2) from the checkpoint."""

    def __init__(self, snapshot):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(f"{snapshot}/tokenizer.json")
        self.template_src = open(f"{snapshot}/chat_template.jinja").read()
        gc = json.load(open(f"{snapshot}/generation_config.json"))
        e = gc["eos_token_id"]
        self.stop = set(e if isinstance(e, list) else [e])

    def encode(self, s):
        return self.tk.encode(s, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=False)

    def chat(self, user, think=False):
        import jinja2
        def raise_exception(msg):
            raise jinja2.TemplateError(msg)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        return env.from_string(self.template_src).render(messages=[{"role": "user", "content": user}],
                                                        add_generation_prompt=True, enable_thinking=think)


def show_top(tok, ids, vals, title):
    print(title)
    for r, (i, v) in enumerate(zip(ids, vals)):
        print(f"  {r + 1:2d}. {int(i):6d} {float(v):9.4f} {tok.decode([i])!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None, help="read the prompt text from this file")
    ap.add_argument("--ids", default=None, help="file with whitespace-separated prompt token ids")
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate the tokenized prompt to this many tokens")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    ap.add_argument("--think", action="store_true", help="with --chat: thinking enabled (default off)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--dump", default=None, help=".npz with per-position top-20 logits and last-row hidden states")
    ap.add_argument("--greedy", type=int, default=0, help="greedily extend N tokens (re-runs the whole prompt per token)")
    ap.add_argument("--nll", action="store_true", help="teacher-forced next-token NLL / top-1 accuracy over the prompt")
    ap.add_argument("--mtp", action="store_true", help="MTP draft for the last position (and every prompt position)")
    ap.add_argument("--mtp-hidden", default="both", choices=["pre", "post", "both"],
                    help="MTP hidden input: main last-layer output before (pre) or after (post) the final norm")
    ap.add_argument("--mtp-swap", action="store_true", help="also run the swapped-concat negative control")
    a = ap.parse_args()

    m = Model(a.snapshot)
    tok = Tok(m.snapshot)
    if a.ids:
        ids = [int(x) for x in open(a.ids).read().split()]
    else:
        text = open(a.prompt_file).read() if a.prompt_file else a.prompt
        ids = tok.encode(tok.chat(text, a.think) if a.chat else text)
    if a.max_tokens:
        ids = ids[:a.max_tokens]
    print(f"prompt: {len(ids)} tokens: {tok.decode(ids)!r}", flush=True)

    t0 = time.time()
    hpre = m.body(ids)
    hpost = m.final_norm(hpre)
    rows = [hpost]
    variants = []
    if a.mtp:
        nxt_main = None                    # x_T for the last row = main greedy token; needs main logits first
        lg = m.head(hpost[-1:])[0]
        nxt_main = int(np.argmax(lg))
        nxt = list(ids[1:]) + [nxt_main]
        hv = {"pre": hpre, "post": hpost}
        for hsrc in (["pre", "post"] if a.mtp_hidden == "both" else [a.mtp_hidden]):
            for order in (["eh", "he"] if a.mtp_swap else ["eh"]):
                name = hsrc + ("" if order == "eh" else "_swap")
                rows.append(m.mtp(hv[hsrc], nxt, order))
                variants.append(name)
    allx = np.concatenate(rows)
    logits_all = m.head(allx)
    T = len(ids)
    logits = logits_all[:T]
    print(f"forward {T} tokens in {time.time() - t0:.0f}s", flush=True)

    ti, tv = topk(logits, 20)
    show_top(tok, ti[-1, :a.top], tv[-1, :a.top], f"top-{a.top} next token after the last prompt position:")
    out = {"prompt_ids": np.array(ids), "top20_ids": ti.astype(np.int32), "top20_logits": tv,
           "logits_last": logits[-1], "hidden_pre_last": hpre[-1], "hidden_post_last": hpost[-1]}

    if a.nll and T > 1:
        lp = log_softmax(logits[:-1])
        tgt = np.array(ids[1:])
        nll = -lp[np.arange(T - 1), tgt]
        acc = (np.argmax(logits[:-1], axis=1) == tgt).mean()
        print(f"teacher-forced over {T - 1} predicted tokens: mean NLL {nll.mean():.4f} (ppl {math.exp(nll.mean()):.3f}), "
              f"top-1 acc {acc:.3f}")
        out["nll"] = nll

    if a.mtp:
        greedy = np.argmax(logits, axis=1)                  # main greedy at row j predicts token j+1
        print(f"MTP: last-row input token x_T = main greedy {nxt_main} {tok.decode([nxt_main])!r}")
        for k, name in enumerate(variants):
            ml = logits_all[(k + 1) * T:(k + 2) * T]
            mi, mv = topk(ml, 20)
            out[f"mtp_{name}_top20_ids"] = mi.astype(np.int32)
            out[f"mtp_{name}_top20_logits"] = mv
            out[f"mtp_{name}_hidden_last"] = rows[k + 1][-1]
            show_top(tok, mi[-1, :a.top], mv[-1, :a.top], f"MTP[{name}] draft for token T+1 (after main greedy):")
            if T > 2:
                # row i drafts token i+2; the main model's greedy for token i+2 is row i+1 (it has seen x_{i+1})
                tgt = greedy[1:]
                lp = log_softmax(ml[:-1])
                agree = (mi[:-1, 0] == tgt).mean()
                nll = -lp[np.arange(T - 1), tgt].mean()
                agree_txt = (mi[:-2, 0] == np.array(ids[2:])).mean()
                print(f"MTP[{name}] over {T - 1} positions: top-1 agreement with main greedy {agree:.3f}, "
                      f"NLL of main greedy {nll:.4f}; top-1 = actual text token i+2: {agree_txt:.3f}")

    if a.dump:
        np.savez_compressed(a.dump, **out)
        print(f"dump -> {a.dump}")

    if a.greedy:
        seq = list(ids)
        gen = [int(np.argmax(logits[-1]))]
        m.verbose = False
        while len(gen) < a.greedy and gen[-1] not in tok.stop:
            t1 = time.time()
            lg = m.head(m.final_norm(m.body(seq + gen)[-1:]))[0]
            gen.append(int(np.argmax(lg)))
            print(f"  [greedy] {len(gen)}/{a.greedy} {time.time() - t1:.0f}s {tok.decode(gen)!r}", flush=True)
        print("greedy:", gen)
        print("=" * 80)
        print(tok.decode(seq) + tok.decode(gen))
        print("=" * 80)


if __name__ == "__main__":
    main()
