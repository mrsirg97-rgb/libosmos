/* Inkling-2's MTP head's context in a sequence's saved state or mark: a local layer's ring, a global layer's rows in
   the sequence's KV pages (a mark leaves them there: later tokens write past them), and the last token's taps */
#include "ink2_impl.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/fnv.h"

static uint64_t row_bytes(const Ink2Mtp *m) { return (uint64_t)m->n_kv_heads * INK2_MTP_HEAD * sizeof(uint16_t); }

uint64_t ink2_mtp_state_identity(const Ink2Mtp *m)
{
  if (!m)
    return 0;
  uint64_t h = fnv_u64((uint64_t)m->window, FNV_SEED);
  for (int i = 0; i < m->model->n_files; i++)
    h = fnv_file(m->model->paths[i], h);
  return h ? h : 1u;
}

DfStateHead ink2_mtp_state_fill(const Ink2Seq *s)
{
  if (s->pos <= 0 || !s->mlast_ok || s->mend != s->pos || s->mfrom >= s->mend)
    return (DfStateHead){0};
  return (DfStateHead){s->f->drafter_id, s->mfrom, 0};
}

const char *ink2_mtp_state_check(const Ink2Seq *s, const DfStateHead *h, int32_t pos)
{
  if (h->pad || (!h->drafter && h->lo))
    return "the MTP head's saved context is damaged";
  if (!h->drafter)
    return NULL;
  if (h->drafter != s->f->drafter_id)
    return "saved with a drafter this engine does not run";
  return h->lo < 0 || h->lo >= pos ? "the MTP head's saved rows are out of range" : NULL;
}

int ink2_mtp_state_parts(const Ink2Seq *s, const DfStateHead *h, int32_t pos, bool is_mark, StatePart *p, int n, int cap)
{
  if (n < 0 || !h->drafter)
    return n;
  const Ink2Forward *f = s->f;
  const Ink2Mtp *m = f->mtp;
  const uint64_t row = row_bytes(m);
  const uint32_t page0 = (uint32_t)h->lo / KV_PAGE_TOKENS;
  for (int l = 0; l < m->n_layers; l++)
    if (m->local[l])
    {
      const int32_t ring = (int32_t)s->mrows[l], lo = pos - h->lo > ring ? pos - ring : h->lo;
      n = state_part_ring(s->mk[l], row, s->mrows[l], lo, pos, p, n, cap);
      n = state_part_ring(s->mv[l], row, s->mrows[l], lo, pos, p, n, cap);
    }
    else if (!is_mark)
    {
      if (n < 0 || n + 2 > cap)
        return -1;
      const uint64_t bytes = ((uint64_t)pos - (uint64_t)page0 * KV_PAGE_TOKENS) * row;
      p[n++] = state_part_paged(f->mk_pool[l], bytes, s->kv.h_pages + page0, KV_PAGE_TOKENS * row);
      p[n++] = state_part_paged(f->mv_pool[l], bytes, s->kv.h_pages + page0, KV_PAGE_TOKENS * row);
    }
  if (n < 0 || n + 1 > cap)
    return -1;
  p[n++] = state_part(s->mlast, (uint64_t)m->n_taps * (uint64_t)m->n_embd * sizeof(float));
  return n;
}

void ink2_mtp_state_commit(Ink2Seq *s, const DfStateHead *h, int32_t pos)
{
  if (h->drafter)
    s->mfrom = h->lo, s->mend = pos, s->mlast_ok = true;
}
