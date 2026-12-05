#pragma once
// Several sequences (slots) in one engine: per-step row and segment layout shared by the model and its kernels.
//
// Step input (device, staged per step): tok[STEP_MR] | pos[STEP_MR] | rslot[STEP_MR] | spos[STEP_MR] | 6 x rope
// offsets[STEP_MR] (models with 3D rope positions; see row_rope) | ctl A | ctl B.
// A step's rows form segments of consecutive positions of one sequence each (one segment in prefill and plain
// decode; several in a batched decode step). Per row r (addressed relative to the row's pos pointer, so pointers
// offset to a sub-range of rows stay consistent): rslot = pos[STEP_MR + r] is the row's sequence slot and
// spos = pos[2 * STEP_MR + r] the position of its segment's first row. Causal taps over earlier positions (GDN conv,
// PLE conv) read position pp < p from this call's row r - (p - pp) when pp >= spos and that row is in the call,
// else from the slot's ring.
// 3D rope positions (Qwen's MRoPE, models that stage them): pos[k * STEP_MR + r] for k = ROW_RT..ROW_RT+2 hold row r's
// rope offsets: t = p + dt, h = t + dh, w = t + dw (text rows: dh = dw = 0 and dt the sequence's shift after its
// images); k = ROW_BT.. the same for position p - 3, the first of the 4-position indexer block that row r completes.
// ctl block: [0] pending rows and [1] lazy-commit buffer of segment 0, [2] pend (positions >= pend are padding),
// [3] number of segments, [4] image rows staged for this (prefill) step, then per segment s < MAX_SEG: first row, rows, slot, pending rows, buffer; per slot the
// buffer it writes this step. ctl B (second half of a pipelined prefill) = ctl A with nothing pending.
namespace ve {

constexpr int STEP_MR = 16384;   // == Qwen4Exp::MAX_ROWS
constexpr int CTL_INTS = 128, MAX_SEG = 16, MAX_CTL_SEG = 17, MAX_SEQ_SLOTS = 16;   // + 1 internal slot for padding rows
enum : int {
  CTL_P = 0, CTL_BUF = 1, CTL_PEND = 2, CTL_NSEG = 3, CTL_NIMG = 4,
  CTL_SFIRST = 8, CTL_SLEN = 25, CTL_SSLOT = 42, CTL_SP = 59, CTL_SBUF = 76, CTL_SLOTBUF = 96
};
static_assert(CTL_SBUF + MAX_CTL_SEG <= CTL_SLOTBUF, "ctl segment arrays");
static_assert(CTL_SLOTBUF + MAX_SEQ_SLOTS + 1 <= CTL_INTS, "ctl block");

enum : int { ROW_RT = 3, ROW_BT = 6, STEP_ROW_ARRAYS = 10 };   // tok + pos + rslot + spos + 2 x 3 rope offsets
__device__ __forceinline__ int row_slot(const int* pos, int r) { return pos[STEP_MR + r]; }
__device__ __forceinline__ int row_spos(const int* pos, int r) { return pos[2 * STEP_MR + r]; }

// rope position (t, h, w) of position p (row r's, or ROW_BT: the block start p = pos[r] - 3); mrope false: (p, p, p)
__device__ __forceinline__ int3 row_rope(const int* pos, int r, int p, bool mrope, int k = ROW_RT) {
  if (!mrope) return make_int3(p, p, p);
  const int t = p + pos[k * STEP_MR + r];
  return make_int3(t, t + pos[(k + 1) * STEP_MR + r], t + pos[(k + 2) * STEP_MR + r]);
}
// interleaved MRoPE sections [11, 11, 10] over 32 frequencies: frequency j rotates by h if j % 3 == 1, by w if
// j % 3 == 2 and j < 30, else by t (transformers' apply_interleaved_mrope)
__device__ __forceinline__ int mrope_pick(int3 p, int j) { return j % 3 == 1 ? p.y : (j % 3 == 2 && j < 30) ? p.z : p.x; }

// row of this call that holds position pp (< p = pos[r]) of row r's sequence, or -1 (older: read the ring)
__device__ __forceinline__ int tap_row(const int* pos, int r, int pp) {
  const int rr = r - (pos[r] - pp);
  return (pp >= row_spos(pos, r) && rr >= 0) ? rr : -1;
}

}  // namespace ve
