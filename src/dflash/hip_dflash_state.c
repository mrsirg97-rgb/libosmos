/* a drafter's ring rows in a sequence's saved state (osmos/dflash/dflash_state.h) */
#include "dflash_impl.h"
#include "osmos/dflash/dflash_state.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

static uint64_t row_bytes(const Q4xDflashGeometry *g, uint32_t ring)
{
  return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim * (df_ring_f16(g, ring) ? sizeof(uint16_t) : DF_F);
}

uint64_t df_state_identity(const Q4xDflash *df, uint32_t window, uint32_t ring)
{
  if (!df)
    return 0;
  uint64_t h = fnv_u64(row_bytes(&df->geo, ring), fnv_u64(window, FNV_SEED));
  for (int i = 0; i < df->model->n_files; i++)
    h = fnv_file(df->model->paths[i], h);
  return h ? h : 1u;
}

bool df_state_settle(DfOvfTracker *t, OverflowFlag *flag, const int32_t *pin, void *stream, bool *st_busy,
                     char err[OSMOS_ERR])
{
  if (!df_ovf_has_unverified(t))
    return true;
  if (!gpu_stream_drain(stream))
    return osmos_fail(err, "a GPU call failed (the drafter's overflow check)");
  *st_busy = false;
  if (!*pin)
    return df_ovf_mark_clean(t), true;
  df_ovf_record_overflow(t);
  return overflow_reset(flag, err);
}

DfStateHead df_state_fill(const DfStateView *v, const DfCursor *c, int32_t pos)
{
  const DfStateHead none = {0};
  if (!v->df || pos <= 0 || c->pos != pos || c->lo >= pos || df_ovf_is_poisoned(v->ovf, c->seed_gen))
    return none;
  return (DfStateHead){v->drafter, df_ctx_from(pos, v->window, c->lo), 0};
}

const char *df_state_check(const DfStateView *v, const DfStateHead *h, int32_t pos)
{
  if (h->pad)
    return "a drafter's saved head has a nonzero pad";
  if (!h->drafter)
    return h->lo ? "a drafter's saved head names rows but no drafter" : NULL;
  if (!v->df || h->drafter != v->drafter)
    return "saved with a drafter this engine does not run";
  const uint32_t most = v->window < v->ring ? v->window : v->ring;
  if (h->lo < 0 || h->lo >= pos || (uint32_t)(pos - h->lo) > most)
    return "a drafter's saved rows are out of range";
  return NULL;
}

int df_state_parts(const DfStateView *v, const DfStateHead *h, int32_t pos, StatePart *p, int n, int cap)
{
  if (n < 0 || !h->drafter)
    return n;
  const uint64_t row = row_bytes(&v->df->geo, v->ring);
  for (int l = 0; l < v->df->geo.n_layers; l++)
  {
    n = state_part_ring(v->dk[l], row, v->ring, h->lo, pos, p, n, cap);
    n = state_part_ring(v->dv[l], row, v->ring, h->lo, pos, p, n, cap);
  }
  return n;
}

void df_state_commit(const DfStateHead *h, DfCursor *c, int32_t pos, uint64_t next_gen)
{
  df_cursor_reset(c, pos, next_gen);
  if (h->drafter)
    c->lo = h->lo;
}
