# 23 — Parallel writers: several streams writing one answer

Status: 2026-11-11. Step 1 (an experiment over the existing API) is done on Qwen3.8-Flash-Next (one Spark) and on
Qwen3.8-27B (both Sparks, §1.3); step 2 (a shared KV cache in the engine) is a design for approval. **Nothing in the
engine has been built.**

The idea: four streams give more tokens per second in total than one, so let four writers produce the parts of ONE
answer at the same time. A short outline comes first. Each writer owns one part and sees what the others have written
so far. The answer is the parts in order.

## 1. Step 1: the experiment

`bench/parallel_writers.py` over the router (chip:8080), Qwen3.8-Flash-Next on chip alone (TP1, 2 slots; chap ran a
video job, so only the chip-only placement was allowed). Thinking off, the model's sampling defaults, seeds 1 and 2.
Four tasks: code over four files (`models.py`, `storage.py`, `service.py`, `test_service.py`), a report of about 1800
words, an explanation of about 1600 words, and a short story. Five conditions:

| | what | engine analogue |
|---|---|---|
| A | one normal answer | today |
| B | one answer that follows the outline | outline effect alone |
| C | 4 writers in rounds of 64 tokens; each round every writer's prompt holds the outline and everything the others have written so far, and its own part continues in its reply (prefill) | the shared KV cache, synced every 64 tokens |
| D | 4 writers that see only the outline | no sharing at all |
| E | C, plus every round each writer is told how many of its part's planned words remain (cut at 1.5 x the plan) | C with a length plan |

Each part may run to 40 rounds (2560 tokens); single answers get up to 6000 tokens. Documents and per-run JSON:
`bench/results/parallel_writers/Qwen3.8-Flash-Next-s{1,2}/`.

D is the control: if C is no better than D, seeing the others buys nothing and no shared cache is needed. The outline
is one call that returns JSON: per part a plan, the facts every part must share (names, numbers, decisions), a word
count, and for code the file's exact interface.

Measures: words and tokens; the longest part's tokens (the steps an engine version needs after the outline); the
largest share of a part's 6-grams that also occurs in another part; for code, pytest on the four files; and a blind
judge (the same model, thinking on, one sample per document; it sees only the task and the document) scoring
repetition, consistency, flow, completeness and overall from 1 to 10. Table: `bench/parallel_writers_table.py`.

### 1.1 Results

| model x writers | task | cond | runs | words | tokens | longest part | outline words | time s | max overlap | tests | judged | repetition | consistency | flow | completeness | overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next x4 | code | A | 2 | 922 | 2757 | 2757 | 0 | 52 | 0.072 | 14/14; 13/13 | 2 | 8.0 | 8.5 | 9.0 | 8.5 | 8.5 |
| Qwen3.8-Flash-Next x4 | code | B | 2 | 1418 | 3826 | 3826 | 325 | - | 0.034 | 24/24; 8/8 | 2 | 7.0 | 8.0 | 8.5 | 9.0 | 8.5 |
| Qwen3.8-Flash-Next x4 | code | C | 2 | 914 | 2706 | 980 | 325 | - | 0.073 | 7/14; 8/8 | 2 | 7.5 | 8.0 | 9.0 | 8.0 | 7.5 |
| Qwen3.8-Flash-Next x4 | code | D | 2 | 1544 | 3866 | 1848 | 325 | - | 0.045 | 17/21; 8/8 | 2 | 8.0 | 5.5 | 7.0 | 7.5 | 6.5 |
| Qwen3.8-Flash-Next x4 | report | A | 2 | 1780 | 2928 | 2928 | 0 | 116 | 0.011 | - | 2 | 7.0 | 6.5 | 8.5 | 8.5 | 8.0 |
| Qwen3.8-Flash-Next x4 | report | B | 2 | 2225 | 3091 | 3091 | 436 | - | 0.254 | - | 2 | 7.5 | 6.5 | 9.0 | 9.5 | 8.0 |
| Qwen3.8-Flash-Next x4 | report | C | 2 | 3412 | 4678 | 1664 | 436 | - | 0.002 | - | 2 | 5.0 | 4.5 | 7.5 | 9.0 | 6.5 |
| Qwen3.8-Flash-Next x4 | report | D | 2 | 3593 | 4834 | 1490 | 436 | - | 0.007 | - | 2 | 5.5 | 4.0 | 7.0 | 6.5 | 5.5 |
| Qwen3.8-Flash-Next x4 | report | E | 2 | 2232 | 2907 | 905 | 436 | - | 0.002 | - | 2 | 7.0 | 6.5 | 8.5 | 9.0 | 8.0 |
| Qwen3.8-Flash-Next x4 | explain | A | 2 | 1990 | 2982 | 2982 | 0 | 108 | 0.000 | - | 2 | 4.5 | 4.5 | 8.5 | 8.5 | 6.5 |
| Qwen3.8-Flash-Next x4 | explain | B | 2 | 1726 | 2407 | 2407 | 774 | - | 0.003 | - | 2 | 7.0 | 5.0 | 8.0 | 8.0 | 6.5 |
| Qwen3.8-Flash-Next x4 | explain | C | 2 | 3330 | 4585 | 1296 | 774 | - | 0.005 | - | 2 | 7.0 | 4.5 | 8.5 | 9.0 | 6.5 |
| Qwen3.8-Flash-Next x4 | explain | D | 2 | 3291 | 4760 | 1561 | 774 | - | 0.004 | - | 2 | 6.5 | 2.5 | 6.0 | 8.0 | 4.5 |
| Qwen3.8-Flash-Next x4 | explain | E | 2 | 2174 | 2906 | 875 | 774 | - | 0.007 | - | 2 | 6.0 | 4.0 | 7.0 | 8.5 | 6.0 |
| Qwen3.8-Flash-Next x4 | story | A | 2 | 2081 | 2750 | 2750 | 0 | 64 | 0.000 | - | 2 | 7.0 | 4.5 | 7.0 | 6.0 | 5.5 |
| Qwen3.8-Flash-Next x4 | story | B | 2 | 2222 | 2908 | 2908 | 704 | - | 0.000 | - | 2 | 7.5 | 6.0 | 8.5 | 8.0 | 8.0 |
| Qwen3.8-Flash-Next x4 | story | C | 2 | 4738 | 5996 | 1880 | 704 | - | 0.011 | - | 2 | 2.5 | 2.0 | 3.0 | 5.5 | 3.5 |
| Qwen3.8-Flash-Next x4 | story | D | 2 | 4808 | 6140 | 1752 | 704 | - | 0.003 | - | 2 | 3.5 | 2.5 | 5.0 | 7.0 | 4.5 |
| Qwen3.8-Flash-Next x4 | story | E | 2 | 2130 | 2760 | 832 | 704 | - | 0.019 | - | 2 | 4.5 | 2.5 | 2.5 | 2.0 | 2.5 |

Tests: passed / total per run, run again with Python 3.13 (the generated code uses current Python). The time
column is filled where it is real (§1.3).

### 1.2 What the runs show

Means over 2 runs (seeds 1, 2), one judge sample each. The judge is noisy: the same cell scored 8 and 5 on the two
seeds (report C). Read differences under ~1.5 points as noise. Overlap is near zero everywhere (B's 0.254 is a
split artifact: the short title piece before the first heading); the repetitions the judge finds are restated
facts, not copied text.

- **Seeing the others helps (C against D).** Overall C - D: code +1.0, report +1.0, explain +2.0, story -1.0. In code
  it is the interfaces. D's tests call a `service.get_item` that `service.py` does not have and expect a validation
  `service.py` does not do. C's single failure was a missing `from datetime import timezone` inside one file, not
  a mismatch between files. In the explanation, D's parts contradict each other's numbers (8 tokens in one part, five in the next; a
  200-token example that becomes 2000) and score consistency 2.5 against C's 4.5.
- **The outline carries most of the consistency.** All of B-E use the outline's shared facts (the report's 15-20k
  USD hardware, 1000-1500 USD a month to run). The outline's own mistakes spread the same way: the explanation's
  outline set "2.6 MB per token" and "5.2 TB for 1000 users", and every outlined answer, B included, was marked
  down for them.
- **Without a length plan the writers write far too much.** C and D are 1.5-2.2 times as long as one answer on
  prose (story: 4738 words for a 1600-word task). Each part runs to 2-3 times its planned words. That costs quality
  (report C 6.5, D 5.5 against A 8.0: more restated facts, more room for contradictions) and it eats the speed
  ceiling.
- **With a length plan (E) sectioned prose matches one answer:** report E 8.0 = A 8.0, explanation E 6.0 against A
  6.5. The total length is A's (2907 against 2928 tokens), and the longest part is ~900 tokens, a step ceiling of
  ~3.3x.
- **Narrative fails in every parallel form** (C 3.5, D 4.5, E 2.5 against A 5.5 and B 8.0). The cause is the
  seam: part k + 1 must start where part k ends, but that end is not written yet. Writer 2 starts while writer 1
  is still before the event that ends part 1, so the event is told twice (the bottle is opened in part 1 and is
  still sealed in part 2 in three of the four C and E runs). Seeing the others does not fix it, because there is nothing to see
  yet. E's cut at 1.5x left parts ending mid-sentence.
- **Code:** C passed its tests in 1 of 2 runs and D in 1 of 2, A and B in 2 of 2. The judge: A 8.5, B 8.5, C 7.5,
  D 6.5.
- **B (one answer that follows the outline) is the best or equal best everywhere**, notably story 8.0 against A's
  5.5. The outline on its own is a quality lever for long answers, independent of parallelism.

### 1.3 Qwen3.8-27B on both Sparks: real wall time

The dense model is where §2 predicts a gain, so the experiment ran again on it (TP2 through the router, with
temporarily 15 slots and a 32768-position window; see the end of this section). New in this run:
- **F**: D plus the length plan, one call per writer, all at once and capped at 1.5x the plan. Its wall time
  (outline included) is what an engine version without sharing (O1, §4) takes. A's wall time is today's answer.
- **x8**: eight writers, with an outline of eight parts.
- **lean**: a short outline (one sentence of plan and one line of shared facts per part, ~300 tokens for four parts
  against 450-1060) for the prose tasks.
- **code1**: ONE file (`minisheet.py`, a small spreadsheet engine with formulas, ranges, cycles, errors and CSV),
  tested with 14 hidden tests (`bench/parallel_writers_tests/`) that a reference implementation passes. Its parts are
  consecutive sections of the file.

Decode throughput against the number of streams (`bench/concurrency.py`: 400 tokens each, thinking off, the model's
sampling defaults; this prompt set gives a lower single-stream speed than research/22's):

| type | streams | aggregate tok/s | per stream tok/s |
|---|---|---|---|
| structured | 1 | 49.4 | 49.4 |
| structured | 2 | 90.6 | 45.3 |
| structured | 4 | 158.0 | 39.5 |
| structured | 8 | 256.0 | 32.0 |
| structured | 15 | 356.7 | 23.8 |
| prose | 1 | 42.4 | 42.4 |
| prose | 2 | 81.2 | 40.6 |
| prose | 4 | 137.4 | 34.3 |
| prose | 8 | 232.0 | 29.0 |
| prose | 15 | 333.0 | 22.2 |
| code | 1 | 69.8 | 69.8 |
| code | 2 | 114.4 | 57.2 |
| code | 4 | 197.3 | 49.3 |
| code | 8 | 330.2 | 41.3 |
| code | 15 | 383.3 | 25.6 |

| model x writers | task | cond | runs | words | tokens | longest part | outline words | time s | max overlap | tests | judged | repetition | consistency | flow | completeness | overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B x4 | code | A | 2 | 1557 | 4813 | 4813 | 0 | 47 | 0.033 | 29/29; 37/37 | 2 | 7.5 | 9.0 | 9.5 | 10.0 | 9.0 |
| Qwen3.8-27B x4 | code | B | 2 | 1134 | 3080 | 3080 | 264 | 43 | 0.026 | 0/1; 9/9 | 2 | 7.0 | 6.5 | 8.5 | 6.5 | 6.5 |
| Qwen3.8-27B x4 | code | E | 2 | 856 | 2422 | 850 | 264 | - | 0.084 | 0/6; 9/9 | 2 | 7.5 | 7.5 | 9.0 | 7.0 | 6.5 |
| Qwen3.8-27B x4 | code | F | 2 | 1060 | 2754 | 1030 | 264 | 26 | 0.051 | 6/6; 5/9 | 2 | 7.5 | 5.0 | 7.0 | 5.5 | 5.0 |
| Qwen3.8-27B x4 | code1 | A | 2 | 2038 | 4771 | 4771 | 0 | 58 | 0.000 | 9/14; 12/14 | 2 | 4.5 | 3.0 | 5.0 | 3.0 | 3.0 |
| Qwen3.8-27B x4 | code1 | B | 2 | 1682 | 4210 | 4210 | 208 | 58 | 0.000 | 12/14; timeout | 2 | 5.5 | 3.0 | 5.5 | 3.5 | 3.0 |
| Qwen3.8-27B x4 | code1 | E | 2 | 1406 | 3486 | 2046 | 208 | - | 0.003 | 11/14; 3/14 | 2 | 5.5 | 3.0 | 3.0 | 2.5 | 2.5 |
| Qwen3.8-27B x4 | code1 | F | 2 | 1378 | 4163 | 1910 | 208 | 37 | 0.007 | 3/14; 0/1 | 2 | 5.0 | 2.0 | 2.0 | 1.5 | 1.5 |
| Qwen3.8-27B x4 | report | A | 2 | 1734 | 2856 | 2856 | 0 | 57 | 0.033 | - | 2 | 6.0 | 4.0 | 8.0 | 8.5 | 6.5 |
| Qwen3.8-27B x4 | report | B | 2 | 2186 | 3035 | 3035 | 588 | 82 | 0.000 | - | 2 | 5.5 | 4.5 | 8.0 | 9.0 | 7.0 |
| Qwen3.8-27B x4 | report | E | 2 | 2073 | 2682 | 843 | 588 | - | 0.006 | - | 2 | 6.5 | 6.0 | 8.5 | 8.0 | 7.0 |
| Qwen3.8-27B x4 | report | F | 2 | 2466 | 3166 | 884 | 588 | 46 | 0.012 | - | 2 | 5.0 | 4.0 | 7.5 | 7.0 | 6.0 |
| Qwen3.8-27B x4 | explain | A | 2 | 1388 | 2012 | 2012 | 0 | 41 | 0.000 | - | 2 | 6.5 | 7.0 | 8.5 | 7.5 | 7.5 |
| Qwen3.8-27B x4 | explain | B | 2 | 1410 | 1818 | 1818 | 544 | 53 | 0.004 | - | 2 | 7.0 | 6.5 | 8.0 | 6.5 | 7.0 |
| Qwen3.8-27B x4 | explain | E | 2 | 1758 | 2112 | 592 | 544 | - | 0.005 | - | 2 | 7.0 | 7.0 | 9.0 | 8.5 | 8.0 |
| Qwen3.8-27B x4 | explain | F | 2 | 2292 | 2836 | 755 | 544 | 38 | 0.001 | - | 2 | 6.5 | 5.5 | 8.0 | 8.0 | 7.0 |
| Qwen3.8-27B x4 lean | report | E | 2 | 1947 | 2513 | 766 | 138 | - | 0.010 | - | 2 | 4.5 | 3.5 | 8.0 | 8.5 | 6.5 |
| Qwen3.8-27B x4 lean | report | F | 2 | 2540 | 3312 | 966 | 138 | 33 | 0.004 | - | 2 | 4.5 | 3.5 | 6.5 | 7.0 | 5.5 |
| Qwen3.8-27B x4 lean | explain | E | 2 | 1714 | 2092 | 600 | 142 | - | 0.003 | - | 2 | 7.0 | 6.5 | 8.0 | 8.0 | 7.5 |
| Qwen3.8-27B x4 lean | explain | F | 2 | 2216 | 2700 | 760 | 142 | 27 | 0.000 | - | 2 | 5.0 | 4.0 | 6.5 | 6.5 | 6.0 |
| Qwen3.8-27B x8 | code1 | E | 2 | 2713 | 6032 | 1689 | 572 | - | 0.062 | 10/14; 5/14 | 2 | 5.0 | 2.0 | 2.5 | 3.0 | 2.0 |
| Qwen3.8-27B x8 | code1 | F | 2 | 2436 | 6400 | 2456 | 572 | 78 | 0.009 | 3/14; 0/1 | 2 | 7.0 | 2.0 | 2.5 | 3.0 | 2.0 |
| Qwen3.8-27B x8 | report | E | 2 | 2250 | 2966 | 636 | 974 | - | 0.013 | - | 2 | 4.0 | 3.5 | 7.5 | 8.5 | 6.0 |
| Qwen3.8-27B x8 | report | F | 2 | 2724 | 3512 | 650 | 974 | 58 | 0.018 | - | 2 | 5.5 | 3.0 | 6.5 | 7.0 | 5.5 |
| Qwen3.8-27B x8 | explain | E | 2 | 2032 | 2504 | 418 | 1008 | - | 0.014 | - | 2 | 5.5 | 7.0 | 9.0 | 9.0 | 7.5 |
| Qwen3.8-27B x8 | explain | F | 2 | 2724 | 3388 | 653 | 1008 | 60 | 0.019 | - | 2 | 6.0 | 6.0 | 7.5 | 7.5 | 7.0 |
| Qwen3.8-27B x8 lean | report | E | 2 | 3606 | 4603 | 661 | 214 | - | 0.026 | - | 2 | 4.0 | 4.0 | 8.5 | 9.0 | 6.0 |
| Qwen3.8-27B x8 lean | report | F | 2 | 4810 | 6131 | 871 | 214 | 45 | 0.013 | - | 2 | 3.5 | 3.0 | 6.5 | 7.5 | 5.5 |
| Qwen3.8-27B x8 lean | explain | E | 2 | 3508 | 4330 | 672 | 220 | - | 0.015 | - | 2 | 4.5 | 5.0 | 6.5 | 7.5 | 6.5 |
| Qwen3.8-27B x8 lean | explain | F | 2 | 4210 | 5116 | 727 | 220 | 35 | 0.010 | - | 2 | 3.5 | 3.5 | 6.0 | 6.0 | 5.0 |

What it shows:
- **The dense model scales:** prose 42 → 137 → 232 → 333 tok/s at 1 / 4 / 8 / 15 streams. Each stream still runs at
  34 tok/s with four and at 29 with eight.
- **The outline is what eats the gain.** It is generated at one stream's speed. With the full outline (450-1060 tokens,
  8-20 s; with eight parts 980-1770 tokens, 18-33 s) F finishes the report in 46 s against A's 57 (1.24x) and the
  explanation in 38 against 41 (1.08x). Eight writers are slower than one answer (58 and 60 s).
- **With the lean outline (4-5 s) four writers take 33 s for the report (1.7x) and 27 s for the explanation (1.5x).**
  Eight writers gain less: 45 and 35 s (1.27x and 1.17x), judged 6.0 and 6.5 for E. The outline is longer, each
  stream is slower, and the writers copied the example's 400 words per part, so the documents doubled.
- **Quality on prose needs the sharing.** E (sharing + length plan) judged as A or better: report 7.0 against 6.5,
  explanation 8.0 against 7.5, and with the lean outline 6.5 and 7.5. F (no sharing) is 1-1.5 lower: 6.0 / 7.0 with
  the full outline, 5.5 / 6.0 with the lean one.
- **Code breaks in every parallel form.**
  - Four files: A passes 66 of 66 tests (judge 9.0); E passes 9 of 15 (one run 0 of 6) and F 11 of 15 (judge 6.5 and
    5.0).
  - One file: A passes 9 and 12 of 14; E 11 and 3; F 3 and an import error (judge 3.0, 2.5, 1.5; the task is hard for
    all of them).
  - The parallel failures are contracts between parts: which part strips the formula's `=`, a helper called with
    four arguments that takes three, a relative import as if the file were a package.
- **What an engine version would take:** E's parts are as long as F's (longest part with the lean outline: 766 / 600
  tokens against F's 966 / 760), so with sharing in the engine it would take about F's wall time: **~1.5-1.7x on
  sectioned prose at A's judged quality, with four writers and a short outline.** That holds only if the engine's
  sharing gives what the API's full re-read gives. On Qwen3.8-27B, O3 reaches the 16 attention layers of 64 (§3),
  and O2 pays the re-prefill.

Found on the way:
- **VE_SLOTS=16 aborts the server.** `MAX_SEQ_SLOTS` is 16, but `Qwen35::step_multi` checks `nseg < MAX_SEG`
  (16), so the first batched step with 16 segments ends in `check failed ... step_multi: 16 segments`
  (qwen35.cu:630). Either cap VE_SLOTS at 15 or allow 16 segments. The run used 15.
- **The router kept that dead backend as "ready"** (leader and follower both gone). This is the open health-check item.
- **The router's `hang_up_when_gone` watch thread** catches only `OSError`. `select` on a connection the client
  has already closed raises `ValueError` (fd -1), so the thread dies and the backend sockets are not shut. An
  abandoned request then keeps generating.
- The temporary settings were a saved choice file `~/.config/slipstream/qwen3.8-27b.json` on chip (the router reads
  it at each model start). It was removed and the model unloaded afterwards.

## 2. How much speed is there to win

A memory-bound decode step has room for more rows. Our speculative decoders (MTP, DFlash2, DSpark) already fill that
room with drafts of the same stream. Four streams take the room from the drafts: at C4 each stream drafts less. So
the measured gain from one to four streams is small on the large MoE models:

| model | C1 → C4 aggregate tok/s | ratio | source |
|---|---|---|---|
| GLM-5.3-Flash, prose / code / structured | 60 → 101 / 79 → 100 / 108 → 230 | 1.7 / 1.27 / 2.1 | bench/results/2026-10-22 |
| DeepSeek-V4.1-Flash (fast), prose / code / structured | 62 → 101 / 97 → 129 / 125 → 135 | 1.6 / 1.33 / 1.08 | research/21 |
| Qwen3.8-27B (dense), prose / code / structured | 70.5 → 189 / 93 → 238 / 119 → 255 | 2.7 / 2.6 / 2.1 | research/22 |
| Qwen3.8-27B, 15 slots, prose / code / structured | 42 → 137 / 70 → 197 / 49 → 158 (C15: 333 / 383 / 357) | 3.2 / 2.8 / 3.2 | §1.3 |

Time of one answer with N = 4 writers: outline tokens at C1 speed, then the longest part at C4 / 4 per stream (the
parts' prompts share the task and the outline, so their prefill is short). From the measured token counts (report: A
2928 tokens; E: outline ~580 tokens, longest part ~905):

| | one answer | 4 writers (E, outline as measured) | 4 writers, outline cut to ~150 tokens |
|---|---|---|---|
| GLM-5.3-Flash, report (prose) | 48.8 s | 9.7 + 35.8 = 45.5 s (1.07x) | 2.5 + 35.8 = 38.3 s (1.27x) |
| DeepSeek-V4.1-Flash, report | 47.2 s | 9.4 + 35.8 = 45.2 s (1.04x) | 2.4 + 35.8 = 38.2 s (1.24x) |
| Qwen3.8-27B, report | 41.5 s | 8.2 + 19.2 = 27.4 s (1.5x) | 2.1 + 19.2 = 21.3 s (1.95x) |
| GLM-5.3-Flash, code (C: outline 432, longest file 980 of 2757) | 34.9 s | 5.5 + 39.2 = 44.7 s (0.78x) | 1.9 + 39.2 = 41.1 s (0.85x) |

The ceiling in steps (one answer's tokens over the longest part) is ~3.2-3.4x with the length plan (E), and
1.5-2.8x without it (C and D write 1.5-2.2 times as many tokens as one answer on prose). On GLM and DeepSeek the per-stream speed at four
streams, not the step count, is the limit: the gain is at most ~1.1-1.3x on prose and negative on code, and only
if the parts come out balanced and the writers keep to the plan. On a dense model whose C4 is 2-2.7x its C1 it is 1.5-2x.
Measured on Qwen3.8-27B (§1.3): 1.5-1.7x on prose with four writers and a short outline, 1.1-1.25x with the full one.
Eight writers gain less than four.

Two other costs:
- Time to the first token rises by the outline (2-10 s), and part 1 streams at C4 / 4 per stream instead of C1 (GLM
  prose 25 instead of 60 tok/s). The later parts arrive at once when part 1 ends. A chat user sees a slower start;
  an agent client that waits for the whole answer gains.
- Other users: the four writers take four slots, the whole decode batch of a 4-slot server. Under load there are no
  spare slots, and the throughput argument is gone.

## 3. Layer types: what can be shared

A writer can only read another writer's text through layers whose state is indexed by position (KV caches). Layers
with a running state (linear attention) hold their own sequence in order. Another writer's text enters that state
only if it runs through the recurrence before the writer's own continuation.

| model | layers | position-indexed (shareable) | running state (not shareable) |
|---|---|---|---|
| GLM-5.3-Flash | 45 | 11 MLA + DSA indexer (layers 3, 7, ..., 43). **NoPE**: no RoPE at all, so a key's score does not depend on its position | 34 KDA: state 64 x 128 x 128 fp32 per layer + short conv. All position information comes from these layers |
| Qwen3.8-Flash-Next | 48 | 12 QSA full attention (RoPE / MRoPE, sparse block indexer beyond 2050 positions) | 36 Gated DeltaNet: state 48 x 128 x 128 fp32 per layer + conv |
| Qwen3.8-27B | 64 | 16 full attention (RoPE) | 48 Gated DeltaNet |
| DeepSeek-V4.1-Flash | 40 | everything long-range: compressed KV (layers 2-39, from four source layers) chosen by the indexer (top-512), RoPE + YaRN | nothing long-range. Local per token: window ring 128 (all layers), the ratio-2 compressors' pending group, Engram's hash of the 3 previous tokens; all of it the writer's own recent text |

Consequences:
- **DeepSeek** is the clean case. All long-range information flows through the compressed KV and the indexer. If a
  writer's indexer and attention read the other writers' compressed rows, it sees their text the way it would in one
  sequence. Its local state is its own recent text, which is what a writer continuing its own part should have.
- **GLM and Qwen**: shared attention reaches only 11 of 45 (GLM) or 12 of 48 (Qwen) layers. The other three quarters
  never see the other writers. The models were never trained on that ("attention-only visibility"), and its quality
  is unknown. GLM's NoPE MLA at least does not care where a shared key sits.
- The step 1 experiment (C) is the exact form: every round each writer re-reads the others' text through every
  layer. In the engine that means re-prefilling the others' parts and the writer's own part every round, because the
  recurrence needs them in order before the continuation. That is ~N x (doc length) prefill tokens per round: for the
  report ~5800 tokens per round, ~14 rounds, ~80k tokens ≈ 35 s at ~2300 tok/s. That is most of a single answer's
  time. In the API run C took 2-8 minutes against A's 1-2.5.

## 4. Engine designs (for approval; none built)

### O1: outline + independent writers (D / E), no shared cache

A request option (e.g. `"parallel_parts": 4`, opt-in) in vserve:
1. Generate the outline in the request's slot (JSON grammar: we have constrained decoding).
2. Fork it into N slots that share the prompt + outline pages (GLM pool mode: `seq_map` with `src_slot`; Qwen /
   DeepSeek: a prefix-cache snapshot restored into each slot).
3. Each slot gets a short suffix ("write part k; plan; length") and decodes in one `step_multi` batch.
4. Assembly: part 1 streams live, parts 2..N are buffered and flushed in order.

Works on all models, with no kernel change, and the scheduler already batches slots. Quality is what D / E measure.

### O2: periodic re-sync (C in the engine)

O1 plus every R tokens a fork: each writer's sequence is rebuilt as [prompt + outline] + [the others' parts so far]
+ [own part], from the shared snapshot after the outline. It is exact for every layer type and costs the re-prefill
of §3. It is only reasonable with long rounds (R ≥ 256) or a single sync at part boundaries. Kernels unchanged.

### O3: live shared KV (the original idea)

Writer k's attention layers read the other writers' KV directly while it grows:
- **GLM** (pool mode, 512-position pages, refcounted): each part starts on a page boundary. Writer k's page table
  maps the other parts' page ranges read-only. MLA attention and the DSA indexer get a segment list (start, valid
  length) per slot instead of "positions 0..pos", so the unwritten ends of the other parts' last pages are masked.
  NoPE means no position fix-up. The KDA layers see only the writer's own sequence (attention-only visibility).
- **DeepSeek**: per-slot buffers (compressed KV, index keys). The indexer and `sparse_attn_tc` take a list of
  (slot, row range) instead of one slot's rows. RoPE: give part j a fixed base position in each reader's view, with
  the reader's own part last, and rotate shared keys by a fixed per-(reader, part) delta (keys are stored after
  RoPE; a delta rotation is exact). Otherwise later parts look like keys from the future, which the model has never
  seen.
- **Qwen**: KV is contiguous per slot (layer-major), not paged. It needs the same segment list in the QSA kernels and
  the sparse block indexer, the RoPE delta as for DeepSeek, and it has attention-only visibility as GLM.
- In every model, the speculative drafter's context (DFlash2, MTP, DSpark) stays the writer's own.

Cost: new kernel variants (segmented attention + indexer) per model, scheduler support for a writer group, and tests
that one writer with no peers is bit-identical to today. Quality is unknown for GLM and Qwen until it runs (§3), and
it cannot be measured over the API.

## 5. Recommendation

**Do not build the shared KV cache (O3) for GLM-5.3-Flash or DeepSeek-V4.1-Flash.** Speculative decoding already
uses most of the spare room in their decode steps, so four streams give only 1.3-1.7x one stream's tokens per
second. After the outline, the best case is ~1.1-1.3x on prose, and code gets slower.

**Qwen3.8-27B (dense) is the one case with a real gain.** Four writers, a short outline and a length plan finish
sectioned prose (reports, explanations) 1.5-1.7x sooner. The quality depends on the sharing:
- **O1 (no sharing, no kernel work; F):** the judge scores it 1-1.5 points below one answer.
- **O3 / O2 (sharing; E):** one answer's quality in the API test. In the engine, O3 would reach only Qwen's 16
  attention layers of 64, which is untested and cannot be measured over the API. O2 is exact but pays the re-prefill.

None of the variants is usable for code or narrative, and eight writers gain less than four.

So the decision is whether 1.5-1.7x on long sectioned prose, for the dense model only, is worth it:
- **If yes:** O1 as an opt-in request option (`"parallel_parts": 4`) in vserve for Qwen3.8-27B, prose only. It is
  a scheduler / server change with no kernel work, and it is reversible. Its quality cost (F) should be checked on
  more tasks than two first.
- **If no:** park the idea until a dense model is the main model.

Separately: B (outline first, then one answer) was best or equal best on Flash-Next, but not on Qwen3.8-27B (report
7.0 and explanation 7.0 against A's 6.5 and 7.5). It is not a clear quality lever.
