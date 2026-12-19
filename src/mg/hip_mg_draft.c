/* Muse-Glimmer-1.5 DFlash-2 (B=16) seeding and batched drafting adapter over shared DfStdHost + df_*_exec.
   Borrows target raw tok_embd (no embd_norm) and target raw output head (no logit_scale or softcap). */
#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

typedef struct MgDfAdapter
{
  MgForward *f;
  DfStdHost std;
} MgDfAdapter;

/* Raw token embedding lookup (llama.cpp dflash2: no embd_norm applied to drafter tokens) */
static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const MgForward *f = ((MgDfAdapter *)c)->f;
  return ops_embed(f->w->embed->type, mg_dev(f, f->w->embed), (uint32_t)f->w->geo.n_embd, tok, n, 1u, h, f->st);
}

/* Raw target output head (no logit_scale, no softcap: drafter trained on unscaled logits) */
static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  const MgDfAdapter *a = c;
  MgForward *f = a->f;
  const GgufTensor *t = f->w->output;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const void *fw = mg_fq4(f, t);
  if (fw && f->act_d.q && n <= f->act_d.cap_rows)
    return fq4_quant_x(x, xs, n, D, &f->act_d, f->st) && fq4_mat(fw, V, D, &f->act_d, n, logits, V, f->st);
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool mm = a->std.mm && (t->type == QTYPE_BF16 || mm_known(t->type)) && mm_fits(t->type, v16, D);
  if (v16 && (!rem || !(V % 8)) && mm)
  {
    const uint8_t *w = mg_dev(f, t);
    if (!mm_tokens(t->type, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16, f->df_overflow, ready, f->st))
      return false;
    return !rem || mv_strided(t->type, w + (uint64_t)v16 * (t->bytes / V), rem, D, x, xs, n, logits + v16, V, f->st);
  }
  return mv_strided(t->type, mg_dev(f, t), V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool a_make_host(void *c, bool use_mm, DfHost *out)
{
  MgDfAdapter *a = c;
  MgForward *f = a->f;
  a->std = (DfStdHost){.df = f->df,
                       .df_dev = f->df_dev,
                       .df_type = NULL,
                       .stream = f->st,
                       .x16 = f->x16,
                       .x16_rows = f->x16_rows,
                       .df_overflow = f->df_overflow,
                       .df_pin_overflow = f->df_pin_overflow,
                       .mm = use_mm,
                       .all_mm = f->df_all_mm,
                       .fam_ctx = a,
                       .embed = h_embed,
                       .head = h_head,
                       .head_ready = h_head_ready};
  df_std_host_init(&a->std);
  *out = a->std.host;
  return true;
}

static bool a_ovf_hit(void *c) { return ((const MgDfAdapter *)c)->std.ovf_hit; }
static bool a_settle_ovf(void *c, char err[OSMOS_ERR]) { return overflow_settle(&((MgDfAdapter *)c)->f->df_ovf, err); }
static bool a_reset_ovf(void *c, char err[OSMOS_ERR]) { return overflow_reset(&((MgDfAdapter *)c)->f->df_ovf, err); }
static uint64_t a_next_gen(void *c) { return ++((MgDfAdapter *)c)->f->df_gen; }

static void a_cleanup_err(void *c)
{
  MgForward *f = ((MgDfAdapter *)c)->f;
  if (gpu_stream_drain(f->st))
  {
    f->st_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  else
    f->df_ovf.owed = true;
}

static DfBatchCtx batch_ctx(MgForward *f, MgDfAdapter *a)
{
  const uint32_t tok_cap = f->max_tokens > 1u ? f->max_tokens - 1u : 0u;
  const uint32_t back_cap = MG_MAX_BACK - 1u;
  return (DfBatchCtx){.df = f->df,
                      .d = &f->d,
                      .df_ring = f->df_ring,
                      .window_override = f->df_window,
                      .max_ctx = f->max_ctx,
                      .max_draft_cap = tok_cap < back_cap ? tok_cap : back_cap,
                      .seed_mm_min = MV_MAX_TOKENS,
                      .seed_mm_retry = true,
                      .draft_mm_retry = true,
                      .require_seeded = true,
                      .f_steps = f->steps,
                      .taps_base = f->taps,
                      .stage_buf = f->h, /* idle between target steps; holds max_tokens/n_taps non-contig tap rows */
                      .stage_floats = (uint64_t)f->max_tokens * (uint64_t)f->w->geo.n_embd,
                      .stream = f->st,
                      .st_busy = &f->st_busy,
                      .df_pin_overflow = f->df_pin_overflow,
                      .ovf = &f->df_ovf_trk,
                      .host_ctx = a,
                      .make_host = a_make_host,
                      .ovf_hit = a_ovf_hit,
                      .settle_ovf = a_settle_ovf,
                      .reset_ovf = a_reset_ovf,
                      .cleanup_err = a_cleanup_err,
                      .next_gen = a_next_gen};
}

static DfSeqView seq_view(const MgForward *f, MgSeq *s)
{
  return (DfSeqView){.id = s,
                     .broken = s->broken,
                     .step_id = s->step_id,
                     .step_n = s->step_n,
                     .step_t0 = s->step_t0,
                     .step_pos0 = s->step_pos0,
                     .pos = s->pos,
                     .cursor = &s->df,
                     .rings = {s->dk, s->dv, f->df_ring}};
}

bool mg_dflash_seed_all(MgForward *f, MgSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                        char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > MG_MAX_RUNS)
    return osmos_fail(err, "mg: no drafter, invalid seed arguments, or past MG_MAX_RUNS");
  DfSeqView views[MG_MAX_RUNS];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "mg: invalid sequence for drafter seed");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? mg_now() : 0.0;
  MgDfAdapter a = {f, {0}};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_seed_all_exec(&b, views, from, to, lanes, err))
    return false;
  if (f->pf.on > 0)
  {
    if (f->pf.on > 1 && f->st_busy && gpu_stream_drain(f->st))
      f->st_busy = false;
    f->pf.seed_calls++, f->pf.seed_wall_s += mg_now() - t0;
  }
  return true;
}

bool mg_dflash_seed(MgForward *f, MgSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return mg_dflash_seed_all(f, &s, &from, &to, 1, err);
}

bool mg_dflash_draft_all(MgForward *f, MgSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max, float conf_min,
                         float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > MG_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "mg: no drafter, invalid draft arguments, or past MG_DRAFT_LANES");
  DfSeqView views[MG_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "mg: invalid sequence for drafting");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? mg_now() : 0.0;
  MgDfAdapter a = {f, {0}};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err))
    return false;
  if (f->pf.on > 0)
    f->pf.draft_calls++, f->pf.draft_wall_s += mg_now() - t0;
  return true;
}

int mg_dflash_draft(MgForward *f, MgSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                    float *conf, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (max && (!drafts || !conf))
    return osmos_fail(err, "mg: no room for drafts"), -1;
  int count = 0;
  return mg_dflash_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &count, err) ? count : -1;
}
