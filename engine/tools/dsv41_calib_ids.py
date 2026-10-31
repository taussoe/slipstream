"""Calibration ids for DeepSeek-V4.1-Flash expert quantization (research/21), from research/17's GLM-tokenized data:
corpus parts (repo docs + code, ~55k GLM tokens each) and the r17 prose chats (GLM-5.3's own replies to code / math /
Danish / English prompts, one chat per line). Each is decoded with GLM's tokenizer and re-encoded with DeepSeek's; chats
get DeepSeek's turn format (<BOS><User>q<Assistant><think>r</think>a<EOS>).

Out: <out>.ids (one sequence per line, dsrun's input) and <out>.json: per sequence its source and token count, and
"cal" = the number of leading sequences used for Hessians (corpus 0 + the chats); the rest (corpus 2) is held out for
the error measurement.

    python dsv41_calib_ids.py <glm_tokenizer.json> <ds_tokenizer.json> <vquant_dir> <out> [--seq 8192]
"""
import argparse
import json
import os

import tokenizers

BOS, EOS, USER, ASSIST = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"


def chat_to_ds(text):
    """GLM-5.3 chat text -> DeepSeek-V4.1's turn format (the system line is GLM's reasoning-effort header: dropped)"""
    t = text.replace("[gMASK]<sop>", "")
    if t.startswith("<|system|>"):
        t = t[t.index("<|user|>"):]
    t = (t.replace("<|user|>", USER).replace("<|observation|>", USER).replace("<|assistant|>", ASSIST)
          .replace("<|endoftext|>", EOS))
    if not t.endswith(EOS):
        t += EOS
    return BOS + t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glm_tok"); ap.add_argument("ds_tok"); ap.add_argument("vquant"); ap.add_argument("out")
    ap.add_argument("--seq", type=int, default=8192)
    a = ap.parse_args()
    g = tokenizers.Tokenizer.from_file(a.glm_tok)
    d = tokenizers.Tokenizer.from_file(a.ds_tok)
    bos = d.token_to_id(BOS)
    seqs = []

    def corpus(part):
        ids = [int(x) for x in open(os.path.join(a.vquant, "calib", f"corpus_{part}.txt")).read().split()]
        ds = d.encode(g.decode(ids, skip_special_tokens=False), add_special_tokens=False).ids
        for i in range(0, len(ds), a.seq - 1):
            seqs.append((f"corpus_{part}", [bos] + ds[i:i + a.seq - 1]))

    corpus(0)
    for name in ("code", "math", "prose_da", "prose_en"):
        for line in open(os.path.join(a.vquant, "prose", name + ".txt")):
            if line.strip():
                ids = [int(x) for x in line.split()]
                text = chat_to_ds(g.decode(ids, skip_special_tokens=False))
                seqs.append((name, d.encode(text, add_special_tokens=False).ids[:a.seq]))
    cal = len(seqs)
    corpus(2)
    with open(a.out + ".ids", "w") as f:
        for _, s in seqs:
            f.write(" ".join(map(str, s)) + "\n")
    meta = {"cal": cal, "seqs": [{"src": n, "tokens": len(s)} for n, s in seqs]}
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    n_cal = sum(len(s) for _, s in seqs[:cal])
    print(f"{len(seqs)} sequences: calibration {cal} ({n_cal} tokens), held out {len(seqs) - cal} "
          f"({sum(len(s) for _, s in seqs[cal:])} tokens)")
    print(repr(d.decode(seqs[cal - 1][1][:120], skip_special_tokens=False)))


if __name__ == "__main__":
    main()
