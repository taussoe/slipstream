# GLM-5.3-Flash: prefix cache owned by the KV pool, with a disk tier — before / after (2026-10-22)

Design: `docs/superpowers/specs/2026-10-22-glm-pool-prefix-cache-design.md`.
Plan: `docs/superpowers/plans/2026-10-22-glm-pool-prefix-cache.md`.

Setup:
- chip + chap, TP2, 4 slots, DFlash2 drafter, `balanced` profile.
- **Before** is the deployed build, through the router.
- **After** is a feature branch, built in a separate build tree and started with `start_model.py` on
  port 18090 (the router was stopped for the run).

## The logged case: a conversation whose slot other requests used

`bench/prefix_churn.py`:
1. Conversation A grows to 52k tokens over 4 turns.
2. Then one 4.4k request and four 6.5k requests at once.
3. Then A's next turn (`max_tokens` 1).

| | A's next turn: cached | time to first token |
|---|---|---|
| before (deployed) | 0 of 52,257 | 46.95 s |
| after (pool mode) | 51,896 of 52,257 | 0.47 s |
| after, then a server restart (disk tier) | 52,255 of 52,257 | 0.23 s |

Before, one of the four side requests took A's slot:
```
[prefix] slot 0: prompt 6480, the slot held 51899, common 9, restores 0; snapshots at 20740 31131 41491 51896
[prefix] slot 2: prompt 52257, the slot held 6475, common 9, restores 0; snapshots at 6474
```
After, A's turns ran in slots 1, 2, 3 and 1, and each restored the previous turn's snapshot. Then the restart:
```
[prefix] slot 1: prompt 52257, restores 51896 (handed over); branch snapshot at 0
[prefix] 52255 positions on disk (entry 0, 822 MB), 0.14 s            <- written at shutdown
[prefix] slot 0: 52255 positions from disk (entry 0) for a prompt of 52257, 0.11 s
```
The disk entry holds 688 MB of pages and a 134 MB snapshot per rank, about 13 KB per position. Writing took 0.14 s and
reading took 0.11 s. A cold prefill of the same prompt takes ~47 s.

## Exactness

- **`server/tests/prefix_cache.py`** (50 requests, greedy and sampled; the new pool cases are cross-slot restores
  after five parallel requests, and a branch far into a 14k prompt, twice):
  - pool build against `VE_PREFIX=0`: 44/50 identical;
  - deployed build against `VE_PREFIX=0`: 46/50 identical;
  - pool build against deployed build: 48/50 identical.

  Every difference is a "+ext" case: a restore followed by a 4-token tail. With fast prefill, that is not
  bit-identical to a cold prefill, and the deployed build differs on the same cases (`medium+ext`, `long+ext`). The 2
  cases that differ between the two builds are `pool:long+ext`. The deployed build prefilled it cold (its slot was
  taken); the pool build restored it.
- **Disk.** A 16.8k chat prompt, greedy and sampled, gave identical text three ways: cold, restored from memory, and
  restored from disk after a restart. The background write (`VE_PREFIX_DISK_IDLE=5`) ran while the server was idle:
  `16771 positions on disk (entry 1, 354 MB), 0.20 s`.
- **grun** (single sequence, `VE_EXL3`), deployed build against pool build. Both generated ids are identical (md5):
  - `ids_code.txt` with 128 new tokens: decode 35.77 / 35.70 tok/s.
  - An 8k prompt with 64 new tokens: prefill 186.8 / 186.3 tok/s, decode 34.90 / 35.27 tok/s.

  (`ids8k.txt` holds ids above GLM's vocabulary and fails in both builds alike; it was run as ids mod 150000.)
- **Other checks on the pool build:**
  - `needle.py` found the code at 1.7k, 6k, 17k and 51k tokens, and at 51k with depth 0.5. Prefill ran at
    1640-1690 tok/s.
  - `bench/prefix_share.py` passed.

## Memory

- A compact snapshot is 133.7 MB per rank, of which 21 MB is the DFlash2 context ring (112.8 MB without the drafter).
  A full snapshot was 196 MB without the drafter.
- Pool mode keeps 6 snapshots per slot (24 at 4 slots), against 2 per slot before. That brings the KV pool down from
  1,249,280 to 1,123,840 tokens (−10 %).
- Most of a compact snapshot is fixed: the KDA state (71 MB) and the worst-case pending-record block (36 MB).
  `VE_PREFIX_SNAPS` sets the count.

## Decode speed through the server

Request types structured, prose and code; 400 tokens; median of 3 waves; aggregate tok/s.

| | deployed | pool build |
|---|---|---|
| structured x1 | 108.1 | 110.0 |
| structured x4 | 230.5 | 219.3 |
| prose x1 | 59.9 | 59.6 |
| prose x4 | 101.2 | 99.6 |
| code x1 | 79.3 | 78.7 |
| code x4 | 100.0 | 99.7 |

I re-ran structured x4 alternating the builds (deployed, pool, deployed, pool; 5 waves each). The four runs gave
230.0, 238.3, 239.6 and 229.9. The first gap was run-to-run noise: the 4-stream cells vary by up to 8 %. No
regression.

## After the review fixes (commit e3c6f82)

A whole-branch review found three faults that the host tests had missed:
1. A restore from a running request's snapshot mapped no pages.
2. A disk entry could be appended with another branch's positions after a cut.
3. A disk load could overwrite the snapshot buffer of a running background write.

All three are fixed. `tests/fake_model.h` now checks the KV content after every restore. Re-run on GPU after the fixes:
- **Concurrent share.** Two requests that restore the same 12k prefix at the same time, the second from the running
  first, give the same text as when they run one after the other. This holds for greedy and sampled output.
- **`prefix_cache.py`.** 50/50 identical to the first pool run; against the deployed build, the same 48/50.
- **`prefix_churn.py`.** A's next turn cached 51,896 tokens and its first token came after 0.48 s. After a restart,
  52,255 tokens came from disk and the first token after 0.23 s.
- **Disk exactness.** Cold, memory and disk restores still give identical text.
