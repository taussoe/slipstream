# Prefill / decode interleaving and keep-alives, GLM-5.3-Flash on two Sparks (2026-10-11)

`bench/prefill_interleave.py --decoders 2 --tool-call [--long-words 70000]` against a separate instance (port 18095,
the router instance's env without prompt dumps: VE_SLOTS=4, VE_PF_ROWS=8192, DFlash2, EXL3). Two greedy decoders
(3000 tokens each) and a chat request writing a long file through a forced tool call (4545 tokens) are streaming
when an uncached prompt of random words arrives. "Before": VE_DECODE_STARVE_MS=-1 and VE_KEEPALIVE_S=100000 (the
behaviour before c675b59 / 2de0cf5); "after": the defaults (2000 ms; keep-alive 5 s at 54k, 2 s at 70k).

| prompt | policy | TTFT | decoders' longest silence | decoders tok/s during the prefill | tool-call stream's longest gap |
|---|---|---|---|---|---|
| 54k tokens | before | 31.3 s | 31.2 s | 0.1 / 0.1 | 135.7 s (4 events) |
| 54k tokens | after  | 31.7 s (+1.3%) | 4.9 s | 0.3 / 0.4 | 9.7 s (29 events, keep-alive 5 s) |
| 70k tokens | before | 41.0 s | 40.8 s | 0.1 / 0.1 | 147.3 s (4 events) |
| 70k tokens | after  | 41.3 s (+0.7%) | 5.0 s | 0.3 / 0.4 | 5.7 s (64 events, keep-alive 2 s) |

- Decoders' tok/s outside the prefill: 17.8-26.1 in every run (same policy there; the spread is the tool-call stream
  sharing the steps).
- Output digests of both decoders identical in all four runs (9862971519f7, 87359646adfd): the interleaving changes
  no output.
- A decoder's silence is one prompt chunk (8192 rows, ~5 s at these positions); its throughput during the prefill
  stays low (one decode round per chunk). More rounds per chunk would trade TTFT for it; not done.
- Keep-alive 5 s left a 9.7 s gap: during another prompt's prefill the callbacks come once per chunk (~5 s), so the
  gap is up to the interval plus that. Default lowered to 2 s.
- A first run with 3 decoders + the tool call filled all 4 slots: the long prompt queued (TTFT 72.7 s), not a policy
  effect. Five Glyph conversations on 4 slots (the 2026-10-11 incident) queue the same way.
