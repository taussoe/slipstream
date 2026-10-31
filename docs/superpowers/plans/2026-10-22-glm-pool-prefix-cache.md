# GLM Pool-Owned Prefix Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GLM-5.3-Flash keeps conversations in its KV pool, independent of slots, and on NVMe across restarts. A
conversation whose slot was used by other requests, or whose process restarted, then restores instead of prefilling.

**Architecture:**
- The Generator keeps one global index of *sequences*: token keys, the snapshots on them, and their disk entries.
- Glm5 owns refcounted KV pages per sequence and executes park / map / cut commands, mirrored to the follower. When
  the pool runs dry, it evicts lazily by an order the Generator sends.
- A slot is only an execution lane.
- Models without page mapping (Qwen, DeepSeek) keep today's per-slot path. They only gain the stage 1 slot choice.

**Tech Stack:** C++17 / CUDA (engine), host-only tests linked against `veqwen`, Python server tests and benches.

**Spec:** `docs/superpowers/specs/2026-10-22-glm-pool-prefix-cache-design.md` (approved 2026-10-22, with branch
snapshots).

## Global Constraints

- Outputs are bit-identical to a cold prefill (`server/tests/prefix_cache.py` against `VE_PREFIX=0`). No kernel
  changes.
- No decode or prefill step gets slower. Disk work never runs inside a step, and never holds the scheduler for more
  than ~50 ms.
- Leader and follower make identical page decisions. Every page-changing call is a command mirrored by `send_cmd`.
  Bump `PROTO_VERSION` in `glm5.cu` from 6 to 7.
- Snapshot points:
  - The prompt end.
  - `snap_at`.
  - 32 tokens before the last image.
  - A branch point P, when P - restored > `VE_SNAP_MIN` (8192) and P is not inside an image.
  - `VE_SNAP_MIN` is not lowered.
- Defaults:
  - `VE_PREFIX_SNAPS` 24 for GLM in pool mode.
  - `VE_PREFIX_DISK_IDLE` 60 s.
  - `VE_PREFIX_DISK_GB` 64.
  - `VE_PREFIX_DISK_MIN` 16384.
  - `DISK_GAIN` 4096.
  - `VE_PREFIX_POOL=0` turns pool mode off, back to today's path, for A/B on one build.
- `rebuild_s(a, b) = t(b) - t(a)`, with `t(n) = 5.87e-4 n + 5.2e-10 n^2` seconds.
- `disk_s(a, b) = (b - a) * 1.0e-6` seconds (13 KB per token at 13 GB/s).
- `w(idle_s) = 1 / (1 + idle_s / 900)`.
- Deploy rules:
  - Build in a separate tree on chip / chap (build dir `build`). Never in the deployed `~/slipstream`
    without the person's go.
  - Any GPU run, server test, router restart or deploy needs the person's go first. Check `ps` for
    vserve / grun / dsrun / vrun on both nodes first.
- Code and commits in English. Match the surrounding comment density and naming (snake_case, trailing `_` members).

## Review Focus

1. **Pool full with only running sequences.** This must fail the step with today's clear "KV pool full" error, never
   by evicting a running slot's pages. Today's `kv_reserve` can release an idle-looking slot that is mid-prefill
   between chunks. Pool mode must not. Test in Task 3.
2. **A sequence evicted between the index read and the map.** `begin` must refresh evictions (`seq_evicted`) before
   matching, so it never maps a cut sequence. Test in Task 4.
3. **The model error path.** `prefix_clear` after an exception must drop every sequence on both ranks
   (`seq_clear`). The next request then prefills from 0 instead of mapping stale pages. Test in Task 4.
4. **A client leaving mid-prefill.** `finish` parks only up to the highest snapshot reached, and the pages past it are
   released. Test in Task 4.
5. **Two requests sharing one sequence at once** (parallel side requests after the first has snapshotted). Refcounts
   go up twice and down twice, and no shared page is written. Test in Task 3 (the fake model asserts writes only to
   pages with refcount 1).

---

### Task 1: Stage 1 — give away the slot that is cheapest to rebuild

**Files:**
- Modify: `engine/src/runtime/generator.h` (Generator public section, near `slot_last_use`)
- Modify: `engine/src/runtime/generator.cpp` (`Scheduler::loop` admission at ~1610-1626; `prefix_begin` sets the
  slot's wall-clock use)
- Create: `engine/tests/fake_model.h`. Move `FakeModel` out of `test_scheduler.cpp`. Add `int snaps = 0` (returned by
  `snap_count()`), a no-op `snap_save` / `snap_restore`, a record of every `select_slot`
  (`std::vector<int> selected`), and members `int chunk = 1000, row_us = 200` replacing the constants (the prefix tests
  use `chunk = 4096, row_us = 0`).
- Modify: `engine/tests/test_scheduler.cpp` (use `fake_model.h`; new case)

**Interfaces:**
- Produces:
  - `double rebuild_s(int a, int b)` and `double recency_w(double idle_s)`, free functions declared in
    `generator.h`, namespace `ve`.
  - `double Generator::slot_loss(int slot, const std::vector<int>& key) const`. This is the cost of giving `slot` to a
    prompt with `key`:
    - It is the slot's longest snapshot past `common_prefix(resident_[slot], key)`.
    - `rebuild_s(common, n) * recency_w(idle)` when that snapshot is in memory only.
    - `disk_s(common, n) * recency_w(idle)` when a disk entry already holds it.
    - 0 when the slot holds nothing.
  - `std::vector<double> slot_used_s_` per slot (steady-clock seconds at its last `prefix_begin`).

- [ ] **Step 1: Write the failing test** `slot_choice_by_rebuild_cost` in `test_scheduler.cpp`.
  - Set up a FakeModel with 4 slots and 8 snapshots.
  - Send four sequential requests so that the slots hold: slot 0 a 60,000-token prompt (`chunk = 4096, row_us = 0`), slot 1 4,000 tokens, slot 2 8,000, slot 3 6,000. Use distinct token values per
    request, so the common prefix with the next prompt is 0.
  - Send slot 0's request first, so that it is the least recently used.
  - Then submit a 5,000-token prompt of new tokens.
  - Assert: `m.selected.back() == 1` (the cheapest slot), not 0.
- [ ] **Step 2: Run it to verify it fails.** On chip in the separate build tree:
  `cmake --build build -j 20 --target test_scheduler && build/test_scheduler`. Expected: `FAIL: slot_choice_by_rebuild_cost`
  (today it picks slot 0).
- [ ] **Step 3: Implement.**
  - In `Scheduler::loop`, the tie-break among equal `prefix_hit` and capacity becomes the lowest `gen_.slot_loss(t, key)`.
  - Further ties fall back to `slot_last_use`.
  - `prefix_begin` records `slot_used_s_[slot]`.
- [ ] **Step 4: Run the tests.** Expected: `test_scheduler: all tests pass`.
- [ ] **Step 5: Commit.**
  `git commit -m "Scheduler: give away the slot that is cheapest to rebuild, not the least recently used"`

### Task 2: Shared on-disk file helper (no behaviour change)

**Files:**
- Create: `engine/src/models/pfile.cuh`. Move `PALIGN` and `struct PFile` out of `dsv41.cu`'s anonymous namespace,
  verbatim, into `namespace ve::pfile`. Add `bool seek(off_t at)` for the append writes of Task 6.
- Modify: `engine/src/models/dsv41.cu` (include it; use `pfile::PFile`)

**Interfaces:**
- Produces:
  - `ve::pfile::PFile(const std::string& path, bool wr, uint8_t* buf, size_t cap)`, with `put`, `align_w`,
    `finish_w`, `get`, `align_r` as today.
  - New `bool PFile::seek(off_t at)`: `at` is PALIGN-aligned; it flushes or drops the buffer and continues there.
  - A write mode that keeps the file: `PFile(path, wr, buf, cap, /*trunc=*/false)`.

- [ ] **Step 1: Move the code; build `dsrun` and `vrun` on chip** (`cmake --build build -j 20`). Expected: it
  compiles, with no diff in `dsv41.cu` behaviour.
- [ ] **Step 2: Commit.** `git commit -m "pfile.cuh: DeepSeek's O_DIRECT entry file helper, shared"`

### Task 3: Glm5 — sequences of refcounted pages, lazy eviction by order, cross-slot compact snapshots

**Files:**
- Modify: `engine/src/runtime/model.h` (new virtuals, below the snapshot block)
- Modify: `engine/src/models/glm5.h` (members, CMDs)
- Modify: `engine/src/models/glm5.cu`:
  - `kv_reserve` (1503-1543),
  - `snap_save` / `snap_restore` (2397-2438),
  - snapshot sizing (209-213),
  - `serve_follower` switch,
  - `PROTO_VERSION` 7.
- Modify: `engine/src/models/dflash2.h/.cu`. Add
  `size_t ctx_bytes() const` (one slot's `ck_` + `cv_` bytes on this rank), and
  `void ctx_copy(int slot, void* dst, bool save, cudaStream_t st)`.
- Modify: `engine/tests/fake_model.h`. Implement the same virtuals on the host:
  - page ids,
  - refcounts,
  - an assert in `step` / `step_multi` that every written position's page has refcount 1,
  - and the same eviction semantics.

**Interfaces (model.h; a default means "unsupported"):**
```cpp
// ---- pool-owned prefix cache (Glm5): a sequence id (the generator's) owns KV pages of positions [0, n); a slot is a lane
virtual bool seq_pages() const { return false; }
virtual void seq_park(int seq, int n) {}             // selected slot's pages covering [0, n) -> seq; pages past n freed; slot table empty
virtual void seq_map(int seq, int n, bool move) {}   // selected slot's table := seq's pages covering [0, n); full pages below the
                                                     // page of n - 1 shared (refcount + 1), the pages holding n - 1 and n copied;
                                                     // move: seq consumed (its pages handed over, nothing copied)
virtual void seq_cut(int seq, int n) {}              // seq keeps pages covering [0, n) (n = 0: dropped); shared pages only lose a ref
virtual void seq_order(const std::vector<std::pair<int, int>>& steps) {}   // eviction order: (seq, cut to n), taken from the front
                                                                           // while kv_reserve finds no free page
virtual std::vector<std::pair<int, int>> seq_evicted() { return {}; }      // steps taken since the last call (leader)
virtual void seq_clear() {}                          // every sequence dropped (model error)
```
- `snap_restore(id, pos)` restores into the selected slot from any slot or sequence (the `snap_slot_[id] == slot_`
  check goes in pool mode).
- **Compact snapshot layout:**
  - `S`,
  - the conv-ring rows of positions `pos-2 .. pos` (3 rows),
  - `pending` records only,
  - `ikr_` rows of the open pool group,
  - the logits row,
  - the hidden row,
  - and, with `df_`, `ctx_bytes()` of drafter context (both ranks: the drafter is tensor-parallel).
- Pool mode in Glm5: `seq_pages()` is true unless `VE_PREFIX_POOL=0`. In pool mode, `kv_reserve`:
  - keeps today's "surplus past extents" release,
  - drops the "least recently used idle slot" release,
  - then takes `seq_order` steps,
  - then fails with today's `KV pool full` message.

- [ ] **Step 1: Write the failing host tests** in a new `engine/tests/test_prefix_pool.cpp` (CMake target
  `test_prefix_pool`, linked to `veqwen` like `test_scheduler`). They drive the FakeModel's seq API directly:
  - `park_releases_past_n`: a slot written to 5,000 positions, `seq_park(1, 3000)` → seq 1 holds 6 pages (512
    each), and `kv_free` gains the rest.
  - `map_shares_and_copies_edges`: `seq_map(1, 3000, false)` into another slot → 5 pages refcount 2, the page of 2999
    copied. Writing positions 3000+ in the new slot passes the refcount-1 assert.
  - `cut_drops_refs`.
  - `order_taken_when_dry`: a pool of 20 pages, two parked sequences, an order `[(2, 0), (1, 1024)]`, a step needing
    15 pages → `seq_evicted() == {(2,0)}` or both, as pages require.
  - `running_slot_never_evicted`: Review Focus 1. Two slots running and filling the pool, nothing parked → the step
    throws `KV pool full`, and the other slot's page table is unchanged.
- [ ] **Step 2: Run to verify they fail** (the virtuals are missing): `build/test_prefix_pool` does not compile, or
  it FAILs.
- [ ] **Step 3: Implement the FakeModel side, then Glm5.**
  - Each `seq_*` sends its CMD first on the leader (`CMD_SEQ_PARK`, `CMD_SEQ_MAP`, `CMD_SEQ_CUT`, `CMD_SEQ_ORDER`,
    `CMD_SEQ_CLEAR`), then runs locally.
  - `seq_order` serialises its steps as token pairs.
  - The page copy for `seq_map` is a `cudaMemcpyAsync` per MLA layer (`lat_`, `kpool_`) on `st_`.
  - Page tables are re-uploaded for the dirty slot as `kv_reserve` does.
- [ ] **Step 4: Run the host tests.** Expected: `test_prefix_pool: all tests pass`. `test_scheduler` still passes.
- [ ] **Step 5: Commit.**
  `git commit -m "Glm5: KV pages owned by sequences (park / map / cut, refcounts, eviction order); compact snapshots restore into any slot"`

### Task 4: Generator — the global sequence index, branch snapshots, parking

**Files:**
- Modify: `engine/src/runtime/generator.h`:
  - `GenState`: `int seq = -1`, and `std::vector<int> snap_pts` replacing `int snap_img`.
  - Generator private: the index.
- Modify: `engine/src/runtime/generator.cpp`:
  - `calibrate` (pool mode, snapshot default),
  - `prefix_begin`, `prefix_save`, `prefill_step` (chunk ends at every `snap_pts`), `finish`, `prefix_hit`,
    `prefix_clear`,
  - `Scheduler::loop` (pool mode: the first free slot that fits).
- Modify: `engine/tests/test_prefix_pool.cpp` (Generator-level cases through `Scheduler::submit`)

**Interfaces:**
- Consumes: Task 3's `seq_*`, `snap_restore` into any slot. Task 1's `rebuild_s`, `recency_w`.
- Produces (generator.h, private unless noted):
```cpp
struct Seq { int id; std::vector<int> key; int slot = -1; int n = 0; double used_s = 0; int disk = -1; int disk_n = 0; };
std::vector<Seq> seqs_;               // pool mode (m_.seq_pages()): every sequence with pages, running or parked
int seq_next_ = 1;
bool pooled() const;                  // public: the Scheduler skips per-slot matching
void seq_sync();                      // apply m_.seq_evicted() to seqs_ and their snapshots
void seq_send_order();                // eviction order from the value rule -> m_.seq_order
```
- `Snap` gains `int seq = -1`. In pool mode, a snapshot belongs to a sequence, not a slot.
- **Value rule** (`seq_send_order`). For each parked sequence with snapshots `n_1 < ... < n_k`:
  - Its steps are `(seq, cut to n_{k-1})`, ..., `(seq, 0)`.
  - The cost per page of a step from `a` to `b` is `c(a, b) * recency_w(now - used_s) / max(1, pages(b) - pages(a))`.
    `c` is `disk_s` if `disk_n >= b`, else `rebuild_s`.
  - Merge across sequences by repeatedly taking the cheapest next step of any sequence (each sequence's steps stay
    top-down).
  - Running sequences send no steps.
- **Snapshot eviction in `prefix_save` (pool mode):**
  - A free buffer first.
  - Else the lowest `value(s)`:
    - For a top snapshot of a parked sequence: `rebuild_s(lower, n) * w`, with `seq_cut(seq, lower)` when it goes.
    - For an inner snapshot: `0.25 * rebuild_s(lower, n) * w`.
    - The snapshots of the running request in this slot are never chosen.
- **Branch snapshot** (`prefix_begin`, pool mode):
  - `P = common_prefix(best sequence's key, prompt) & ~1`.
  - If `P - restored > VE_SNAP_MIN` and `P < prompt.size()` and no image spans P, add P to `g.snap_pts`.
  - `prefill_step` ends a chunk at each `snap_pts` entry and `prefix_save`s there (as `snap_img` does today), and
    passes it in `prefill_ends`.
- **Share or move:** move when the source sequence is parked and has no snapshot above the restore point. Otherwise
  share.

- [ ] **Step 1: Write the failing tests** (FakeModel with seq support, 4 slots, 24 snapshots, `VE_SNAP_MIN` 8192):
  - `churn_restores`, the scenario of the logged run:
    1. Conversation A sends 3 turns that grow to 60,000 tokens.
    2. Then one 5,000-token request.
    3. Then four parallel 7,400-token requests.
    4. Then A's turn 4 (the A prefix + 1,000 tokens).

    Assert `st.cached_tokens` of A's turn 4 == A's turn 3 prompt length. Today it is 0.
  - `branch_snapshot`: A at 60,000. Then B = A[0..40,000) + 5,000 new tokens → B prefills 40,000..45,000 from A's
    best snapshot below 40,000, and a snapshot at 40,000 is saved. Then C = A[0..40,000) + other tokens →
    `cached_tokens == 40,000`.
  - `share_two_at_once`: Review Focus 5.
  - `evicted_then_begin`: Review Focus 2. Force an eviction step during a step, and check that the next `begin`
    does not map the cut part.
  - `clear_after_error`: Review Focus 3. A fake throws once in `step`. The next request has `cached_tokens == 0`, and
    `seq_clear` was called.
  - `client_gone_mid_prefill`: Review Focus 4.
  - `pool_off_is_old_path`: with `VE_PREFIX_POOL=0`, the logged scenario behaves as today (A's turn 4 cached 0 when its
    slot was taken).
- [ ] **Step 2: Run to verify they fail.** Expected: FAIL in `churn_restores` and `branch_snapshot`.
- [ ] **Step 3: Implement the index as specified.**
  - `prefix_begin` (pool mode):
    1. `seq_sync`.
    2. Find the best (sequence, snapshot) over `seqs_`.
    3. `seq_map`, then `snap_restore`.
    4. Create the request's sequence (or keep the moved one).
    5. Set `g.seq`.
    6. Branch point.
    7. `seq_send_order`.
  - `finish`: `seq_park(g.seq, top snapshot n)`, `used_s = now`, `seq_send_order`.
  - Keep the old per-slot path for `!pooled()`, untouched.
- [ ] **Step 4: Run the host tests.** Expected: `all tests pass` in `test_prefix_pool` and `test_scheduler`.
- [ ] **Step 5: Commit.**
  `git commit -m "Generator: a global index of pooled sequences (pool mode), branch snapshots, eviction by rebuild cost"`

### Task 5: GPU exactness of pool mode on GLM (needs the person's go for the Sparks)

**Files:**
- Modify: `server/tests/prefix_cache.py`. Add a sequence that forces cross-slot restores:
  - a long prompt,
  - then `slots + 1` other prompts in parallel (threads),
  - then the long prompt extended,
  - plus a branch (a prefix + a different tail, twice).

  It runs with greedy and sampled settings, like the existing cases.
- No engine changes unless a test fails.

- [ ] **Step 1: Ask the person for the Sparks.** Then check `ps` on chip and chap.
- [ ] **Step 2: Build the separate tree on both nodes.** Start GLM with `server/ctl.sh` on a spare port
  (`VE_INSTANCE`, not the router's 18080), then:
  - `python3 server/tests/prefix_cache.py run /tmp/pc_pool.json http://127.0.0.1:<port>/v1/chat/completions`,
  - the same with `VE_PREFIX=0` → `/tmp/pc_off.json`,
  - `compare`. Expected: `identical`.
- [ ] **Step 3: Check the startup log.** `engine/tests/regress.sh` (GLM weights, `glm_tp2_run.sh`) is bit-identical
  to the deployed build. Expected: `ALL PASS`. Check that the startup log reports the compact snapshot size; record
  it in the spec.
- [ ] **Step 4: Commit the test.**
  `git commit -m "prefix_cache.py: cross-slot restores, shares and branches"`

### Task 6: Stage 3 — GLM disk tier

**Files:**
- Modify: `engine/src/runtime/model.h` (virtuals below)
- Modify: `engine/src/models/glm5.h/.cu`:
  - `persist_dir` (directory = `VE_PREFIX_DISK` / FNV-1a hash of `"glm5 persist 1"` + layers + tp + weight dir bases
    + `VE_EXL3` / `VE_GLM_FMT` / `VE_DFLASH`, as in `dsv41.cu` 660-685),
  - the writer thread,
  - CMDs `CMD_PERSIST_SEQ`, `CMD_PERSIST_WAIT`, `CMD_PERSIST_LOAD`, `CMD_PERSIST_DROP`.
- Modify: `engine/src/runtime/generator.h/.cpp`:
  - disk logic for pool mode (`disk_*` reused: `DiskEnt` gains `int n` for the written extent),
  - `prefix_tick()`, called by `Scheduler::loop` once per iteration,
  - `prefix_flush` for pool mode.
- Modify: `server/models.json` (GLM `base_env`: `"VE_PREFIX_DISK": "~/vepc"`, `"VE_PREFIX_SNAPS": "24"`).
  `ctl.sh` already forwards both.
- Modify: `engine/tests/fake_model.h`, `engine/tests/test_prefix_pool.cpp`.

**Interfaces (model.h):**
```cpp
// pool mode disk tier: entry files per rank (<entry>.p<rank>: pages, append-only, one page = every MLA layer's latent then
// indexer-key block, 4 KB aligned; <entry>.s<rank>: header {magic "VEPCGL1", n, snap bytes} + snapshot, replaced whole).
// Writes seq's positions [from, n) (pages from the one holding `from`) and snapshot snap_id (at n). async: a writer thread
// on every rank with its own stream; seq's pages stay pinned (never evicted) until persist_wait
virtual bool persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) { return false; }
virtual bool persist_busy() const { return false; }   // this rank's writer still runs (the leader polls)
virtual bool persist_wait() { return true; }          // every rank joins its writer; true: every rank wrote the entry
// persist_load (existing signature): fresh pages for tokens.size() positions into the selected slot + the snapshot
```
- **The `prefix_tick` rule** (leader, between scheduler iterations):
  - If `persist_busy()` is false and a write is in flight → `persist_wait()`. Update `disk_n`, the `.tok` file, and
    the byte cap (LRU out past `VE_PREFIX_DISK_GB`).
  - Else, if no write is in flight, pick the parked sequence with
    `now - used_s >= VE_PREFIX_DISK_IDLE`, `top n >= VE_PREFIX_DISK_MIN` and `disk_n < top n`, and
    `persist_seq(seq, top snap, entry, disk_n, top n, true)`.
  - A sequence keeps one entry: appends go to `seq.disk`. A sequence with no entry gets a new id, `from` 0.
- **Load in `prefix_begin`:** a disk entry whose key prefixes the prompt by `DISK_GAIN` more than the memory best →
  `persist_load`, creating a running sequence with `disk = entry`, `disk_n = n`.
- **Shutdown:** `prefix_flush` waits for an in-flight write, then writes every parked sequence that is behind,
  synchronously.
- The eviction value already uses `disk_s` when `disk_n >= b` (Task 4).

- [ ] **Step 1: Write the failing host tests** (the FakeModel writes "entries" to a temp dir as plain files, async
  via a thread):
  - `idle_seq_written`: a parked sequence idle past `VE_PREFIX_DISK_IDLE=1` gets `persist_seq(..., from 0, ...)`,
    and a later growth appends with `from == previous n`.
  - `restart_loads`: a new Generator on the same dir → the next prompt with that prefix has
    `cached_tokens == n` via `persist_load`.
  - `evict_on_disk_first`: of two parked sequences of equal size, the one on disk is cut first.
  - `flush_on_shutdown`: `prefix_flush` writes a behind sequence.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement the FakeModel side and the Generator.** Then Glm5:
  - `PFile` from Task 2.
  - Pages are copied D2H by the writer thread on its own stream from pinned page ids.
  - Load reads into pages from `kv_free_` (with the eviction order if dry), then restores the snapshot like
    `snap_restore`.
  - Both ranks agree through a one-word all-reduce, as `Dsv41::persist_agree`.
- [ ] **Step 4: Run the host tests.** Expected: all pass, the other tests too.
- [ ] **Step 5: Commit.**
  `git commit -m "GLM prefix cache on disk: append-only entries written in the background, read back after a restart"`

### Task 7: Before / after measurement and the deploy (needs the person's go)

**Files:**
- Create: `bench/prefix_churn.py`. Usage: `python3 bench/prefix_churn.py [url] [model] [--restart-cmd CMD]`.
  1. Conversation A: 4 turns growing to ~60k tokens (filler like `prefix_share.py`).
  2. Then one 5k request, and four parallel 7.4k requests.
  3. Then A's next turn.
  4. Optionally run CMD (a GLM restart) and send A's turn again.

  It prints, per A turn: prompt tokens, `cached` (from `usage.prompt_tokens_details.cached_tokens`) and time to first
  token.
- Create: `bench/results/2026-10-2x-glm-pool-prefix-cache.md`.

- [ ] **Step 1: Ask for the go.** Check the Sparks are free.
- [ ] **Step 2: Before.** Run against the deployed router build (today's): `python3 bench/prefix_churn.py
  http://chip.local:8080/v1/chat/completions GLM-5.3-Flash`. Save the `[prefix]` lines from
  `/tmp/vserve-glm-5-3-flash.log`. Expected: A's last turn `cached 0`, TTFT ~40 s.
- [ ] **Step 3: After** (the separate build tree on a spare port via `ctl.sh`, same settings as the router's GLM, including
  DFlash2). Run the same command, then with `--restart-cmd "ctl.sh stop; ctl.sh start"`. Expected:
  - A's last turn cached ≈ its previous prompt, TTFT < 1 s.
  - After the restart: `[prefix] ... from disk`, TTFT a few seconds.
- [ ] **Step 4: No regression.**
  - `bench/prefix_share.py` passes.
  - `server/tests/needle.py` passes.
  - Decode through the server (1 / 4 streams) is within run-to-run noise of the deployed build's numbers in the same session.
- [ ] **Step 5: Write the results file and commit.** `git commit -m "GLM pool prefix cache: before / after"`.
- [ ] **Step 6: Deploy.** Merge to main and deploy to `~/slipstream` + a router restart **only on the person's
  explicit go**.
