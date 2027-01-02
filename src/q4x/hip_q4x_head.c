/* Qwen4's target head by need (osmos/gpu/m5_head.h): a step leaves its kept rows unscored in f->head.xn, and the first
   reader says how much of a row decides its pick - screened through a Q4_0 copy, or the full head. either way a score
   has the bits of the full head's kernel: mm_tokens on AMD, mv_strided on CUDA's raw BF16 */
#include <math.h>

#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"

#define HEAD_NONE (-2.0f)
#define HEAD_ROUGH (-1.0f)
#define HEAD_X16_ROWS ((uint64_t)(M5_HEAD_MAX_ROWS + MM_TILE - 1u) / MM_TILE * MM_TILE) /* mm_x16's whole tiles */

static uint32_t q4x_raw_out_type(const Q4xForward *f)
{
  const GgufTensor *t = f->w->output;
  const uint32_t dqt = f->dq_m || f->dq_ov ? q4x_dq_type(f, t) : q4x_dq_target(f, t);
  return dqt ? dqt : t->type;
}

/* whether the output head stays row-major BF16 for a screen of mv's sums. AMD's screens mm's, in mm's own layout */
bool q4x_head_wants_raw_output(const Q4xForward *f)
{
#ifdef __HIP_PLATFORM_AMD__
  (void)f;
  return false;
#else
  /* On discrete CUDA GPUs, Q4_0 screening wins heavily on BF16 heads (970 MiB -> 223 us vs 605 us); Q8_0 heads keep
     mm's multi-token verify advantage without +300 MiB VRAM overhead. */
  return f && f->is_primary && f->w && f->w->output && !(f->w4_m && q4x_is_w4a4(f, f->w->output)) &&
         q4x_raw_out_type(f) == QTYPE_BF16 &&
         m5_head_shape(QTYPE_BF16, (uint32_t)f->w->geo.n_vocab, (uint32_t)f->w->geo.n_embd);
#endif
}

/* whether the output head is screened, its type as it is or will be once repacked (q4x_repack_bf16r) */
bool q4x_head_screens(const Q4xForward *f)
{
#ifdef __HIP_PLATFORM_AMD__
  if (!f || !f->is_primary || !f->w || !f->w->output || (f->w4_m && q4x_is_w4a4(f, f->w->output)) ||
      ledger_is_discrete(f->ledger))
    return false;
  const uint32_t ty = q4x_raw_out_type(f);
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const bool repacks = ty == QTYPE_BF16 && f->bf16_mm && f->w->output != f->w->embed && (V % MM_TILE) == 0u &&
                       quant_bf16r_cols_ok(D);
  return m5_head_mm_shape(repacks ? QUANT_BF16R : ty, V, D);
#else
  return q4x_head_wants_raw_output(f);
#endif
}

bool q4x_head_make(Q4xForward *f, uint64_t budget, char *err)
{
  if (!f || !f->is_primary || !f->whole || !q4x_head_screens(f))
    return true;
  const GgufTensor *t = f->w->output;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = q4x_type(f, t);
  const void *w_dev = q4x_dev(f, t);
  const bool mm = m5_head_mm_shape(ty, V, D);
#ifdef __HIP_PLATFORM_AMD__
  if (!w_dev || !mm)
    return true;
#else
  if (!w_dev || !(mm || (ty == QTYPE_BF16 && m5_head_shape(ty, V, D))))
    return true;
#endif

  const uint64_t q4 = (uint64_t)V * (D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  const uint64_t bounds = m5_head_bound_bytes(V, D);
  const uint64_t scratch = m5_head_scratch(M5_HEAD_MAX_ROWS);
  const uint64_t xn_bytes = (uint64_t)M5_HEAD_MAX_ROWS * D * sizeof(float);
  const uint64_t built = f->fixed_bytes + f->pinned_bytes;
  const bool shared = f->mtp_head && f->mtp_head_type == QTYPE_Q4_0 && f->mtp_head_rows == V;
  const uint64_t w_row = gpu_tensor_bytes_dq(t, q4x_dq_type(f, t)) / (uint64_t)V;
  Q4xHead *h = &f->head;
  const GpuArenaSlice slices[] = {
      {&h->bounds, bounds},
      {&h->scratch, scratch},
      {(void **)&h->xn, xn_bytes},
      {&h->x16, mm ? HEAD_X16_ROWS * D * sizeof(_Float16) : 0u},
      {&h->x16s, mm ? HEAD_X16_ROWS * D * sizeof(_Float16) : 0u},
  };
  const uint64_t slab_b = gpu_arena_align(gpu_arena_bytes(0, slices, sizeof slices / sizeof *slices));
  const uint64_t tmp_b = shared ? 0u : 4096ull * D * sizeof(float); /* gpu_q4_rows temporary F32 dequant chunk */
  const uint64_t need = (shared ? 0u : q4) + (tmp_b > slab_b ? tmp_b : slab_b);
  if (budget > 0u && built + need > budget)
    return true; /* experts first: full head needs no extra copy */
#ifndef __HIP_PLATFORM_AMD__
  if (f->ledger && ledger_is_discrete(f->ledger))
  {
    const uint32_t nl = f->lanes ? f->lanes : 1u;
    const uint64_t vres = (uint64_t)nl * q4x_seq_vram_bytes(f) + (256ull << 20);
    if (ledger_vram_left(f->ledger) < need + vres)
      return true; /* keep discrete VRAM headroom for sequences & drafters */
  }
#endif

  void *q4_own = NULL, *slab = NULL;
  void *q4_use = shared ? f->mtp_head : NULL;
  if (!shared)
  {
    if (!gpu_q4_rows(f->ledger, ty, w_dev, w_row, V, D, &q4_own))
      return osmos_clear(err), true; /* tight memory: fall back to full head */
    q4_use = q4_own;
  }
  if (ledger_malloc(f->ledger, &slab, slab_b) != hipSuccess)
  {
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    return osmos_clear(err), true; /* tight memory: fall back to full head */
  }
  gpu_arena_carve(slab, 0, slices, sizeof slices / sizeof *slices);
  if (!mm)
    h->x16 = h->x16s = NULL;
  if (!(mm ? m5_head_mm_bounds : m5_head_bounds)(ty, w_dev, q4_use, V, D, h->bounds, f->s0) || !gpu_stream_drain(f->s0))
  {
    (void)ledger_free(f->ledger, slab);
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    *h = (Q4xHead){0};
    return osmos_fail(err, "q4x: GPU call failed building head bounds");
  }
  h->q4 = q4_use, h->slab = slab;
  if (q4_own && !gpu_bufs_adopt(&f->bufs, f->ledger, &h->q4, q4))
  {
    (void)ledger_free(f->ledger, q4_own);
    (void)ledger_free(f->ledger, slab);
    *h = (Q4xHead){0};
    return osmos_fail(err, "out of memory (the head's Q4_0 copy)");
  }
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &h->slab, slab_b))
  {
    (void)ledger_free(f->ledger, slab);
    h->slab = NULL, h->bounds = NULL, h->scratch = NULL, h->xn = NULL, h->x16 = h->x16s = NULL;
    if (shared)
      h->q4 = NULL;
    return osmos_fail(err, "out of memory (the head's bounds)");
  }
  return true;
}

bool q4x_head_can_defer(const Q4xForward *f, uint32_t kept, bool compact, uint32_t row0, uint32_t ns, uint32_t sp0_t)
{
  const Q4xHead *h = &f->head;
#ifdef __HIP_PLATFORM_AMD__
  const uint32_t cap = q4x_type(f, f->w->output) == QUANT_BF16R ? M5_HEAD_MAX_ROWS : 12u;
#else
  const uint32_t cap = q4x_type(f, f->w->output) == QTYPE_BF16 ? 8u : 4u;
#endif
  if (!h->q4 || !kept || kept > cap || f->probe || f->tap || g_osmos_calib_tap)
    return false;
  if (!compact && (row0 != 0u || ns != 1u || sp0_t != 0u))
    return false;
  return true;
}

/* the kept rows in head.xn as mm reads them too: within the step, so its overflow check covers them */
bool q4x_head_keep(Q4xForward *f, uint32_t kept)
{
  const uint32_t D = (uint32_t)f->w->geo.n_embd;
  return !f->head.x16 || mm_x16(f->head.xn, D, kept, D, f->head.x16, f->b.overflow, f->s0);
}

void q4x_head_arm(Q4xForward *f, uint32_t kept)
{
  Q4xHead *h = &f->head;
  h->rows = kept;
  for (uint32_t i = 0; i < kept; i++)
    h->have[i] = HEAD_NONE;
}

bool q4x_head_need(void *ctx, uint32_t slot, uint32_t n, float margin)
{
  Q4xForward *f = ctx;
  Q4xHead *h = &f->head;
  if (!h->rows)
    return true; /* scored in step */
  if (!n || slot >= f->logit_rows || n > f->logit_rows - slot)
    return false;
  if (f->logit_rows < f->max_tokens)
  {
    if (slot >= h->rows || n > h->rows - slot)
      return false;
  }
  else
  {
    /* Non-compact table: slots [0, h->rows) are deferred; slots [h->rows, logit_rows) were already scored in place */
    if (slot >= h->rows)
      return true;
    if (n > h->rows - slot)
      n = h->rows - slot;
  }
  if (!(margin >= 0.0f && margin <= M5_HEAD_MARGIN_MAX))
    margin = INFINITY;
  bool have = true, rough = true;
  for (uint32_t i = slot; i < slot + n; i++)
    have = have && h->have[i] >= margin, rough = rough && h->have[i] <= HEAD_ROUGH;
  if (have)
    return true;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = q4x_type(f, f->w->output);
  const void *w_dev = q4x_dev(f, f->w->output);
  const float *x = h->xn;
  bool ok = x != NULL;
  const bool full = isinf(margin) || !rough;
  if (full && h->x16)
  { /* mm's tiles are 16 rows: every row at once, the rows screened before to the same bits and more of them */
    ok = ok && mm_tokens_x16(ty, w_dev, V, f->b.logits, V, NULL, 0, NULL, 0, D, h->x16, h->rows, f->s0);
    slot = 0, n = h->rows;
  }
  else if (h->have[slot] == HEAD_NONE)
  {
    ok = ok && (full ? mv_strided(ty, w_dev, V, D, x, D, h->rows, f->b.logits, V, f->s0)
                     : mv_strided(QTYPE_Q4_0, h->q4, V, D, x, D, h->rows, f->b.logits, V, f->s0));
    for (uint32_t i = 0; i < h->rows; i++)
      h->have[i] = full ? INFINITY : HEAD_ROUGH;
  }
  else if (full)
    ok = ok && mv_strided(ty, w_dev, V, D, x + (uint64_t)slot * D, D, n, f->b.logits + (uint64_t)slot * V, V, f->s0);
  if (!full)
  {
    const float *xs = x + (uint64_t)slot * D;
    float *y = f->b.logits + (uint64_t)slot * V;
    if (h->x16 && slot)
      ok = ok && mm_x16(xs, D, n, D, h->x16s, f->b.overflow, f->s0); /* tiles from the slot on */
    ok = ok && (h->x16 ? m5_head_mm_screen(ty, w_dev, h->bounds, V, D, xs, slot ? h->x16s : h->x16, n, margin, y,
                                           h->scratch, f->s0)
                       : m5_head_screen(ty, w_dev, h->bounds, V, D, xs, n, margin, y, h->scratch, NULL, NULL, f->s0));
  }
  for (uint32_t i = slot; i < slot + n; i++)
    h->have[i] = full ? INFINITY : margin;
  for (uint32_t i = 0; !ok && i < h->rows; i++)
    h->have[i] = HEAD_NONE;
  return ok;
}
