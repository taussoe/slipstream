"""Draft vocabulary for the MTP head: token ids ranked by frequency over a text corpus (most frequent first), then the
remaining ids in id order. The engine's MTP drafter computes logits for the first N of them only
(VE_DRAFT_VOCAB, kernels: a row subset of lm_head); verification still uses the full vocabulary, so the output is
unchanged -- a token outside the subset just cannot be drafted.

    python3 draft_vocab.py TOKENIZER_JSON OUT.txt CORPUS_GLOB [CORPUS_GLOB ...]

Measured (GLM-5.3 tokenizer, 4.65M corpus tokens: repo docs + code, tool-eval-bench, recipes): coverage of held-out
model replies (tool-eval traces) 95.4% / 99.1% / 99.6% for the top 16k / 32k / 48k tokens (id order: 80 / 87 / 90%).
"""
import collections
import glob
import sys

from tokenizers import Tokenizer


def main():
    tk = Tokenizer.from_file(sys.argv[1])
    cnt = collections.Counter()
    files = sorted({f for pat in sys.argv[3:] for f in glob.glob(pat, recursive=True)})
    for f in files:
        try:
            cnt.update(tk.encode(open(f, errors="ignore").read()).ids)
        except (OSError, UnicodeError):
            continue
    ranked = [t for t, _ in cnt.most_common()]
    seen = set(ranked)
    # added (special) tokens right after the corpus tokens: end-of-turn, </think>, <tool_call> must stay draftable
    vocab = tk.get_vocab(with_added_tokens=True)
    base = tk.get_vocab(with_added_tokens=False)
    added = sorted(i for t, i in vocab.items() if t not in base)
    for t in added:
        if t not in seen:
            ranked.append(t); seen.add(t)
    for t in range(tk.get_vocab_size(with_added_tokens=True)):
        if t not in seen:
            ranked.append(t)
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(map(str, ranked)) + "\n")
    print(f"{len(files)} files, {sum(cnt.values())} tokens, {len(cnt)} distinct; {len(added)} added tokens; "
          f"{len(ranked)} ids written to {sys.argv[2]}")


if __name__ == "__main__":
    main()
