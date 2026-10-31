# GLM-5.3-Flash: a prefix cache owned by the KV pool, with a disk tier

Status: design, 2026-10-22. Awaiting the person's approval before any code is written.

## Why

Glyph runs long agent sessions against GLM-5.3-Flash (TP2 on chip + chap, `VE_SLOTS=4`, KV pool 2440 pages =
1,249,280 tokens = 16.31 GB per rank). A cold prefill is expensive (measured 2026-10-22: 25k 15 s, 94k 58 s, 298k
217 s, 598k 537 s); a warm call is under 1 s at any size. Glyph is moving to an append-only transcript with a 300k
budget, so every cold start of a long conversation will cost minutes. Since Glyph master cb5ba2cd, run-start prompts
have a median of ~130k tokens (was ~30k), so a lost conversation now costs ~85 s instead of ~14 s.

Two things make conversations go cold today. Both are in the engine, not in the client.

1. **A slot is handed out by recency, and the cache lives in the slot.** `/tmp/vserve-glm-5-3-flash.log` on chip:
   - Run A grew to 76,292 tokens in slot 0. A 4,983-token request then took slot 0, because all four free slots
     tied on cached tokens (0) and slot 0 was least recently used. Slot 1 held only 4,218 tokens.
     The log line is `[prefix] slot 0: prompt 4983, the slot held 76292, common 1447, restores 0`.
   - The next run (59,896 tokens, ~58.7k in common with A) landed on slot 2 and prefilled everything.
   - Further down the same log, four parallel 7.4k side requests (35 messages, 9 tools) wiped all four slots in a
     row. The slots held 37,572, 13,100, 39,531 and 73,181 tokens.
   - Together these held ~163k tokens; the pool holds 1.25M. The memory was there. Only the slot ownership threw it
     away.
2. **The process restarts.** The router stops GLM after 30 idle minutes (`idle_ttl_s: 1800`), or sooner when
   another model needs the memory (GLM holds 120 GB on both nodes, so any other model evicts it). Everything cached
   is lost. A week-long Glyph session crosses many such restarts. This is a likely part of the 68 mostly-cold runs,
   though the split between the two causes was not measured.

The fix for (1) is to make the cache belong to the pool, not to a slot. The fix for (2) is a disk tier, like
DeepSeek's `VE_PREFIX_DISK`.

## Goals

- A conversation whose slot was used by other requests in between restores instead of prefilling, as long as the
  pool has room. With 1.25M tokens of pool, that is almost always.
- A conversation survives a GLM restart (router idle stop, model swap, deploy) and restores from NVMe in seconds
  instead of minutes.
- When the pool really is full, the least valuable cached data goes first. Value is the time to rebuild it, weighted
  by how recently it was used. A small request never costs a big conversation its cache just because it needed a slot.
- Outputs stay bit-identical. A restored request produces exactly what a cold prefill would (the existing
  `server/tests/prefix_cache.py` contract).

## Non-goals

- Changing how Qwen3.8-Flash-Next or DeepSeek-V4.1-Flash cache. They keep their current behaviour and outputs, except
  that stage 1's slot choice also applies to them. Stage 1 only changes which slot a request gets, never what a slot
  computes.
- Restoring at arbitrary positions in GLM. KDA is recurrent and GLM has no replay (`replay_rows()` is 0), so a
  restore point must be a snapshot. Snapshot points are today's (the prompt end, `snap_at` before the generation
  prompt for prompts >= `VE_SNAP_MIN` = 8192, the point 32 tokens before the last image) plus, if the person
  approves, a *branch snapshot*: when a prompt parts from a cached sequence at P, more than `VE_SNAP_MIN` tokens past
  what it restores, a prefill chunk ends at P and P is snapshotted, so the next prompt that parts there (an edited
  history, a second sub-agent on the same transcript) restores at P. Cost: one extra chunk boundary on that one
  prefill. `VE_SNAP_MIN` is not lowered (the person's earlier decision).
- Holding a request back until a parallel request with the same long prefix has reached its snapshot. Parallel
  requests that start together each prefill; one that starts after the first has snapshotted shares it.
- Prefill speed. This is about not prefilling, not about prefilling faster.

## Anti-goals (a failure even if it works)

- Any decode or prefill step slower than today. Cache bookkeeping must stay off the step
  path, except page-table writes the step already does.
- A step that stalls on disk I/O. Disk work must not hold up the scheduler for more than ~50 ms at a time.
- A leader and follower that disagree about which pages hold what. Every page decision must be made identically on
  both ranks, as today: commands are mirrored, and the decisions are deterministic.
- Wearing the SSDs out by rewriting a 4 GB conversation on every agent turn.

## Constraints and measured facts

- Positional caches are all paged: the MLA latent pool `lat_` and the indexer key pool `kpool_`. A page is
  `glm::KV_PG` = 512 positions of every MLA layer, 6.68 MB per rank. Each slot has a page table
  (`kv_slot_`, `kv_pt_dev_`). Pages are only ever reached through the page table.
- Per-slot state that is not positional: KDA `S` (34 layers x 32 local heads x 128 x 128 fp32 = 71 MB), the conv ring
  (`CONV_RING` 32 rows, 53 MB), the lazy-commit records (2 x 16 rows, 71 MB), the indexer ring `ikr_`, `mtp_chain_`,
  the logits row and the hidden row. The snapshot copies all of these: ~196 MB per rank.
  - Only the last 3 conv-ring rows (conv width 4) and the `pending` records matter at a snapshot point. A compact
    snapshot is ~76 MB (an estimate: the pending records at a prompt end are measured in the build).
  - The DFlash2 drafter's per-slot context ring (2048 positions, ~21 MB per slot, leader only) is not in the
    snapshot today. The production GLM runs with DFlash2 (`router.json` `choices.drafter: dflash2`).
- `Glm5::snap_restore` checks that a snapshot goes back into the slot it came from. Everything it copies is
  slot-relative, so a restore into another slot is valid once that check is lifted and the pages are mapped.
- NVMe on chip, measured with `dd` and O_DIRECT, 32 MB blocks, 4 GiB: read 12.6-14.4 GB/s, write 5.0 GB/s (random
  data). Free space: chip 509 GB, chap 377 GB.
  - A 300k conversation is ~3.9 GB per rank. Each rank reads its own half on its own node, in parallel: ~0.3 s raw,
    against 217 s of prefill.
  - Writing it takes ~0.8 s.
  - The disk tier is worth building. Its real restore time is measured in stage 3, with the real code path.
- Today the generator keeps `resident_[slot]` (tokens whose caches the slot holds) and `snaps_` (each tagged with a
  slot). The scheduler picks a free slot by `prefix_hit`, then capacity, then `slot_last_use`. The model's
  `kv_reserve` releases pages when the pool runs dry: first surplus pages past each slot's extent, then the least
  recently used idle slot.

## The design

The idea is paged prefix caching with reference-counted pages, plus snapshots for the recurrent (KDA) layers, plus a disk tier. It is
built in three stages. Each stage is tested on its own. Stage 1 (scheduler only) goes out with stage 2 in one
deploy rather than alone, because it would not have saved the logged run (see below) and every deploy restarts the
router and drops the live caches (my call; the person can ask for it alone). Stage 3 is a second deploy.

### Stage 1: give away the slot that costs least to rebuild (all models; scheduler only)

`Scheduler::loop` admits a request to the free slot with the best `prefix_hit`, as today. Among slots with an equal
hit, it now picks the one whose loss costs least, not the least recently used one.

- **Loss** is the restorable prefix the slot would lose: its longest snapshot past the common prefix with the new
  prompt (or, with replay, the replayable prefix).
- **The cost of a loss** is `rebuild_s(common, lost_n) x w(idle)`, where:
  - `rebuild_s(a, b) = t(b) - t(a)`, with `t(n) = 5.87e-4 n + 5.2e-10 n^2` seconds. This is fitted to the 2026-10-22
    GLM cold prefills (25k / 94k / 298k / 598k within 3 %).
  - `w(idle) = 1 / (1 + idle / 900 s)`.
  - The absolute numbers do not matter; only the order does.
- On a disk-backed model (DeepSeek today, GLM after stage 3), a loss already on disk costs its disk restore time
  instead.

In the logged case this alone keeps the 76k conversation: slot 1, with 4,218 tokens, is given away instead. It does
not save the four slots from four parallel side requests. Stage 2 does.

### Stage 2: the cache belongs to the pool (GLM)

**Terms.** A *sequence* is a run of positions whose KV pages are in the pool, keyed by its tokens, with zero or more
snapshots at points along it. A *slot* is an execution lane: at most one running request, with its own KDA state
buffers and its own page table. A running request's sequence is pinned to its slot. When the request ends, its
sequence is *parked*: no slot, still in the pool, evictable.

**Model side (Glm5, mirrored to the follower like every other command; same decisions on both ranks):**
- Pages get reference counts.
  - A page is free, owned by one sequence, or shared by several sequences that share its positions.
  - A page is shared only if every position written in it lies below the point where the sequences part.
- `seq_park(seq, slot, n)`: the slot's pages covering `[0, n)` become sequence `seq`'s; the slot's table is emptied.
  - `n` is the sequence's highest snapshot point. GLM cannot restore past its last snapshot, so pages past it are
    released at once.
- `seq_map(slot, seq, n)`: the slot's page table gets the sequence's pages covering `[0, n)`.
  - Full pages below `n` are shared (refcount + 1).
  - The page holding position `n`, when `n` is not page-aligned, is copied to a fresh page (copy on write), because
    the running request will write positions `>= n` into it.
  - If the request would leave nothing of value behind in the sequence, the generator may ask for a *move* instead
    (the sequence is consumed and no copy is made). An example is a retry from the sequence's own last snapshot.
  - Whether to share or move is the generator's call per request.
- `seq_cut(seq, n)` releases the sequence's pages past `n` (a tail eviction down to a lower snapshot point).
  `seq_drop(seq)` releases them all.
- `snap_restore(id, pos)` restores into the selected slot from any sequence (the same-slot check is lifted).
  - Snapshots become compact (only the conv-ring rows and records that are live), so the same memory holds about
    2.5 times as many.
  - On the leader, a snapshot also carries the DFlash2 context ring when the drafter is on. Without it, a restore
    into another slot would draft from another conversation's context until the ring refills. That costs only
    acceptance, never correctness, but it is cheap to keep.
- **Eviction stays lazy and deterministic.** The generator keeps an *eviction order* on the model: a list of steps
  such as `(seq 7, cut to 33747)`, `(seq 3, drop)`. It resends the list whenever it changes (at request start and
  end).
  - When `kv_reserve` runs dry, both ranks take steps from the front of the same list until enough pages are free.
  - Pinned sequences (running requests) are never in the list.
  - The generator reads back what was evicted after the step and updates its index.
  - The pool still fills completely before anything is evicted.

**Generator side:**
- `resident_[slot]` and slot-tagged `snaps_` become one global index of sequences. Each sequence records:
  - its key tokens,
  - its snapshot ids and points,
  - its page extent,
  - its last use,
  - the slot it runs in (or none),
  - its disk extent (stage 3).
- **`begin`**:
  - Find the longest snapshot over all sequences, running ones included, whose tokens prefix the prompt.
  - Map that sequence into the request's slot (share or move), and `snap_restore` there.
  - A running sequence can be shared from, because its positions below a snapshot point never change. This lets
    parallel requests with the same long prefix reuse it once the first has prefilled.
- **`finish`**: park the slot's sequence.
- **Snapshot budget.** The snapshot store stays a fixed set of buffers (`VE_PREFIX_SNAPS`).
  - The default for GLM rises from 8 x 196 MB (1.57 GB) to 24 compact x 76 MB (1.8 GB). The pool shrinks by about
    0.25 GB (~19k tokens).
  - Snapshots are spent across sequences by value. Every parked sequence keeps its end snapshot first. Then the
    spread-out earlier points (the geometric spacing of e864b90) are kept as the budget allows, so that a client
    that edits further back restores most of the way.
  - When snapshots run out, the least valuable goes. An inner one costs only the edit-back case. An end snapshot
    makes the pages after the next lower snapshot useless, so they are cut too.
- **Eviction order** is by value per page: `rebuild_s(lower snapshot, this snapshot) x w(idle) / pages freed`, the
  same `rebuild_s` and `w` as stage 1.
  - Tails go before heads: a long conversation that is cut back to an earlier snapshot loses only its last turns.
  - With the disk tier, a sequence that is already on disk costs its disk read time, not its prefill time. So it goes
    first, and it is nearly free to lose.
- **Scheduler**: for GLM every free slot is equal, so the admission loop takes the first free one that fits.
  Matching happens in `begin` over the global index.
- Models without page mapping (Qwen, DeepSeek) keep the current per-slot path unchanged. The model reports the
  capability.

**The MTP row before a restore point.** After a restore at n, `prefill_step` runs the MTP layer at position n - 1,
which writes that layer's paged MLA cache there. So the page holding n - 1 is copied on write as well as the page
holding n (they differ when n is page-aligned), or two sequences would write the same shared page.

**What the log would have looked like.**
- The 4,983-token request takes slot 0. Run A's 76k sequence is parked in the pool.
- The 59,896-token run parts from A at ~58.7k. It restores from A's highest snapshot below that point. Today A kept
  only 73,659 / 74,022 / 74,669 (the per-slot budget), all above it, so even a kept slot would have prefilled
  everything; stage 1 alone would not have saved this run. With 24 snapshots spread over the conversation, a few
  thousand tokens below 58.7k is expected, and with branch snapshots the next run that parts there restores exactly.
- With Glyph's append-only transcript, a run's prompt extends the previous one, so it parts at A's latest snapshot
  (`snap_at`) and restores almost everything.
- The four 7.4k side requests take four slots, and every parked conversation stays parked.

**Pool pressure from one huge conversation (the expected Glyph case).** Glyph compacts GLM's history only at
0.75 x 1,048,576 tokens. In the replay of its week-long session, run-start prompts have a median of 467k and a
maximum of 754k, so one conversation is 37-60 % of the 1,249,280-token pool, and a miss is a 7-11 min prefill.
How the rule handles it:
- The main conversation running beside sub-agents. It is pinned while it runs. Parked sub-agent sequences go first:
  their positions are shallow, so their rebuild cost per page is a fraction of the main conversation's (`t(n)` is
  quadratic).
- The main conversation parked while sub-agents run. Its rebuild cost per page is the highest in the pool, so it is
  the last to go. If it must give way, it is cut back from the tail to a lower snapshot rather than dropped. A cut
  loses its most expensive positions, so the order also weighs how idle it is.
- With the disk tier, it is written within 60 idle seconds. After that, losing it from memory costs a disk read of
  ~6-10 GB per rank (~1 s at the measured 13 GB/s, both ranks in parallel), not 7-11 min. Sequences already on disk
  then go in recency order, because their cost per page is about the same.
- Two such conversations cannot both fit. The disk tier is what keeps the second.

### Stage 3: disk tier for GLM

The Generator's disk logic (`disk_*`, `VE_PREFIX_DISK`, `.tok` index, size cap, LRU) is reused, adapted to sequences.
Glm5 implements `persist_dir` / `persist_save` / `persist_load` / `persist_drop` per rank, on its own node, as
`dsv41` does: O_DIRECT through a pinned buffer, and both ranks agree on success with a one-word all-reduce.

- **What is written.** A sequence's pages `[0, n)` (latent + indexer keys of every MLA layer) and its end snapshot
  (plus the drafter ring on the leader).
- **Append-only.**
  - A sequence that was written before and has grown since writes only the new pages (and rewrites the old last
    partial page), plus the new end snapshot.
  - An entry whose key a newer entry extends is superseded and dropped. A week-long conversation then occupies one
    entry, not a growing pile of near-duplicates.
  - Per agent turn, that is ~26 MB of pages plus a ~76 MB snapshot, not 4 GB.
- **When it is written.**
  - In the background, once a parked sequence has been idle for `VE_PREFIX_DISK_IDLE` seconds (default 60). Agent
    loops come back within seconds, so mostly the resting state of a conversation is written.
  - Never inside a step. Under pool pressure the eviction order takes sequences already on disk first (losing them
    costs a disk read). A sequence not yet written that must go is lost; that takes over 1.25M tokens of other demand
    within its first 60 idle seconds. (My call: it keeps eviction lazy and in `kv_reserve`, with no disk stall.)
  - At shutdown (SIGTERM from the router's idle stop or a model swap), everything not yet written.
  - Background writes copy pages out at a step boundary (pages of a parked sequence do not change; a page shared
    with a running request is below its write point). They write from an I/O thread.
- **Load.** A prompt whose prefix a disk entry covers by `DISK_GAIN` (4096) tokens more than memory restores gets
  that entry read into fresh pool pages plus a snapshot buffer. The sequence it creates is also parked in memory.
- **Budget.** `VE_PREFIX_DISK_GB` per node, default 64 for GLM (about sixteen 300k conversations, or six of 750k). The directory is
  named by a hash of the configuration, as DeepSeek's is (`~/vepc`). That needs `VE_PREFIX_DISK` in GLM's
  `models.json` `base_env`.

## Tests and measurements

- **Exactness.**
  - `server/tests/prefix_cache.py` against a server with the cache and with `VE_PREFIX=0`: every reply identical.
  - New cases cover a restore into another slot, a shared prefix with copy on write, a tail cut, and a load from
    disk.
  - `engine/tests/regress.sh` and the GLM TP2 runs (`glm_tp2_run.sh`) stay bit-identical. Kernels do not change.
- **Unit level.** `engine/tests/test_scheduler.cpp` is extended for the stage 1 slot choice and the stage 2
  park / map / evict index logic against a fake model.
- **Scenario (before / after, live, via the router).** A new `bench/prefix_churn.py`:
  1. Conversation A grows to ~60-76k over several turns.
  2. Then come one 5k request and four parallel 7.4k requests (more requests than slots).
  3. Then A's next turn.

  Recorded: the `[prefix]` lines and the time to first token of A's turn.
  - Before (today's build): A prefills (~40-45 s).
  - After stage 2: A restores (< 1 s).
  - Then GLM is restarted (`ctl.sh stop/start`, or the router's stop) and A's next turn is sent again. After stage 3
    it restores from disk in a few seconds.
- **No regression.** `bench/prefix_share.py`, `server/tests/needle.py`, and a decode run through the server (1 / 4 streams)
  against the numbers before the change.

## Deploy rules

- Building and restarting the router on chip / chap needs the person's go each time.
- Check first that no other Slipstream session is using the Sparks (`ps` for vserve / grun / dsrun, the shared notes).
- Build both targets on both nodes (`libslipstream.so` + `vrun`).
- Bump `PROTO_VERSION` if the command protocol changes. The new commands change it.

## Left to the builder

- The exact layout of the compact snapshot and of the disk entry.
- How the eviction-order list is encoded as a command.
- How the I/O thread hands buffers over.
- Whether the index matches with a token-block hash or a plain prefix compare. A plain compare stops at the first
  mismatch, which comes early for unrelated conversations.
