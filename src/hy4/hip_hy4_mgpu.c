/* Hy4 multi-GPU bandwidth-weighted pipeline layer split (hy4_impl.h) */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>
#include <string.h>

#include "hy4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/qtype.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define HY4_DFLY_VRAM_EST (1408ull << 20) /* DFly2/DFly2.1 Q8_0 weights + scratch estimate */

static uint64_t plan_tensor_bytes(const Hy4Forward *f, const GgufTensor *t, bool dq_elig, bool w4_elig)
{
  if (!t)
    return 0;
  if (w4_elig && f->int4 && t->n_dims == 2 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  if (dq_elig && f->dq_mode != OSMOS_DQ_NONE && t->n_dims == 2)
    return gpu_tensor_bytes_dq(t, osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]));
  return t->bytes;
}

static uint64_t output_bytes_est(const Hy4Forward *f)
{
  const GgufTensor *t = f->w->output;
  if (!t)
    return 0;
  if (f->skip_output)
    return (t->dims[0] * t->dims[1]) / QTYPE_Q8_0_VALUES * QTYPE_Q8_0_BYTES;
  return plan_tensor_bytes(f, t, true, false);
}

static uint64_t layer_total_bytes(const Hy4Forward *f, int l, uint32_t kv_pages, uint32_t lanes)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const Hy4Layer *L = &w->layer[l];
  const bool w4_exp = f->int4 && !f->int4_dense;
  const GgufTensor *const *p = (const GgufTensor *const *)L;
  const size_t n = sizeof(*L) / sizeof(*p);
  uint64_t b = 0;
  for (size_t i = 0; i < n; i++)
  {
    const GgufTensor *t = p[i];
    if (!t)
      continue;
    if (t == L->exp_gate || t == L->exp_up || t == L->exp_down)
    {
      b += w4_exp && t->n_dims == 3 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
                   w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0])
               ? t->dims[2] * w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0])
               : t->bytes;
      continue;
    }
    const bool w4 = t == L->q_a || t == L->gate || t == L->q_b ||
                    (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)) ||
                    (l >= g->n_dense && (t == L->routed_down || t == L->routed_up || t == L->sh_gate ||
                                         t == L->sh_up || t == L->sh_down));
    const bool dq = t == L->q_a || t == L->q_b || t == L->gate || t == L->out ||
                    (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)) ||
                    (l >= g->n_dense && (t == L->routed_up || t == L->sh_gate || t == L->sh_up || t == L->sh_down));
    b += plan_tensor_bytes(f, t, dq, w4);
  }
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  if (g->sliding[l])
    b += (uint64_t)lanes * (uint64_t)f->ring * row;
  else
  {
    const uint64_t key = (uint64_t)g->ix_dim * F;
    b += (uint64_t)kv_pages * KV_PAGE_TOKENS * row +
         (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * key + (uint64_t)lanes * (uint64_t)f->kring * key;
  }
  return b;
}

static bool split_with_slack(uint32_t n_layers, const uint64_t *lbytes, uint32_t ng, uint64_t *vram,
                             const uint64_t *fixed, const double *bw, uint64_t slack, uint32_t *layer_lo,
                             uint32_t *layer_hi)
{
  uint64_t total_layers = 0, total_avail = 0;
  for (uint32_t l = 0; l < n_layers; l++)
    total_layers += lbytes[l];
  for (uint32_t d = 0; d < ng; d++)
    total_avail += vram[d] > fixed[d] ? vram[d] - fixed[d] : 0;
  if (total_avail < total_layers)
  {
    const uint64_t deficit = total_layers - total_avail + slack * ng;
    for (uint32_t d = 0; d < ng; d++)
    {
      const uint64_t a = vram[d] > fixed[d] ? vram[d] - fixed[d] : 0;
      const uint64_t add =
          total_avail ? (uint64_t)((__uint128_t)deficit * a / total_avail) + slack : deficit / ng + slack;
      vram[d] += add;
    }
  }
  bool ok = mem_gpu_layer_split(n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  for (int retry = 0; !ok && retry < 4; retry++)
  {
    for (uint32_t d = 0; d < ng; d++)
      vram[d] += slack;
    ok = mem_gpu_layer_split(n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  }
  return ok;
}

bool hy4_mgpu_plan(const Hy4Forward *f, const Hy4Options *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                   uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ng = o->n_devices;
  if (ng < 2u || ng > OSMOS_MAX_GPUS)
    return osmos_fail(err, "hy4: invalid multi-GPU count %u", ng);
  if (g->n_layers < (int)ng)
    return osmos_fail(err, "hy4: model has %d layers, fewer than %u requested GPUs", g->n_layers, ng);

  const uint32_t nl = f->lanes ? f->lanes : 1u;
  uint64_t lbytes[HY4_MAX_LAYERS];
  uint64_t max_layer = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    lbytes[l] = layer_total_bytes(f, l, kv_pages, nl);
    if (lbytes[l] > max_layer)
      max_layer = lbytes[l];
  }

  const uint64_t emb_b = f->w->embed ? f->w->embed->bytes : 0;
  const uint64_t out_b = output_bytes_est(f);
  const uint64_t log_b = (uint64_t)f->logit_rows * (uint64_t)g->n_vocab * F;
  const uint64_t stage_scr = (1280ull << 20) + FIT_HEADROOM;
  uint64_t vram[OSMOS_MAX_GPUS], fixed[OSMOS_MAX_GPUS], vram_orig[OSMOS_MAX_GPUS];
  double bw[OSMOS_MAX_GPUS];
  for (uint32_t d = 0; d < ng; d++)
  {
    GpuDeviceInfo info;
    if (!gpu_device_info(o->devices[d], &info))
      return osmos_fail(err, "hy4: GPU device %d not available", o->devices[d]);
    vram_orig[d] = vram[d] = info.free_bytes;
    bw[d] = info.bw_gbps > 0.0 ? info.bw_gbps : 1.0;
    uint64_t fx = stage_scr;
    if (d == 0u)
      fx += emb_b + out_b + log_b;
    if (d + 1u == ng && o->dfly)
      fx += HY4_DFLY_VRAM_EST + emb_b + out_b;
    if (fx >= vram[d])
      fx = vram[d] / 4u;
    fixed[d] = fx;
  }

  const uint64_t slack = max_layer > (256ull << 20) ? max_layer : (256ull << 20);
  if (!split_with_slack((uint32_t)g->n_layers, lbytes, ng, vram, fixed, bw, slack, layer_lo, layer_hi))
    return osmos_fail(err, "hy4: could not partition %d layers across %u GPUs", g->n_layers, ng);

  /* DFly2 / DFly2.1 attends directly to target sparse layers {25,29,33,37,41}: keep all of them on the last stage */
  if (o->dfly)
  {
    int min_t = HY4_DFLY_TARGETS[0];
    for (int i = 1; i < HY4_DFLY_LAYERS; i++)
      if (HY4_DFLY_TARGETS[i] < min_t)
        min_t = HY4_DFLY_TARGETS[i];
    if (min_t >= g->n_layers)
      return osmos_fail(err, "hy4: DFly2 target layer %d past model layers %d", min_t, g->n_layers);
    if (layer_lo[ng - 1u] > (uint32_t)min_t)
    {
      if (min_t < (int)(ng - 1u))
        return osmos_fail(err, "hy4: DFly2 requires target layers >= %d on the last GPU (too many GPUs: %u)", min_t,
                          ng);
      if (ng == 2u)
        layer_hi[0] = (uint32_t)min_t, layer_lo[1] = (uint32_t)min_t;
      else
      {
        uint64_t vsub[OSMOS_MAX_GPUS];
        memcpy(vsub, vram_orig, sizeof vsub);
        if (!split_with_slack((uint32_t)min_t, lbytes, ng - 1u, vsub, fixed, bw, slack, layer_lo, layer_hi))
          return osmos_fail(err, "hy4: could not partition layers 0..%d before DFly2 stage across %u GPUs", min_t - 1,
                            ng - 1u);
        layer_lo[ng - 1u] = (uint32_t)min_t;
        layer_hi[ng - 1u] = (uint32_t)g->n_layers;
      }
    }
  }

  for (uint32_t d = 0; d < ng; d++)
    if (layer_lo[d] >= layer_hi[d])
      return osmos_fail(err, "hy4: GPU %d received empty layer range (too many GPUs for model)", o->devices[d]);
  return true;
}

bool hy4_mgpu_create_stages(Hy4Forward *f, const int *fds, const Hy4Options *o, const uint32_t layer_lo[OSMOS_MAX_GPUS],
                            const uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t bounce_b = (uint64_t)f->max_tokens * (uint64_t)g->hc * (uint64_t)g->n_embd * F;
  if (!gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_h, bounce_b))
    return gpu_fail_alloc(f->ledger, err, "hy4: pinned host memory refused (multi-GPU bounce buffer)");

  f->stages[0] = f;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    if (hipSetDevice(o->devices[d]) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "hy4: hipSetDevice(%d) failed", o->devices[d]);
    Hy4Forward *s = calloc(1, sizeof *s);
    if (!s)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (multi-GPU stage)");
    if (f->ledger)
    {
      if (!(s->stage_ledger = ledger_create(ledger_ram_kept(f->ledger), err)))
        return free(s), (void)hipSetDevice(f->device_id), false;
      ledger_share_ram(s->stage_ledger, f->ledger);
    }
    f->stages[d] = s;
    hy4_stage_init_fields(s, f, f->w, o, s->stage_ledger, o->devices[d], (int)layer_lo[d], (int)layer_hi[d], false,
                          d + 1u == f->n_stages);
    s->eg_row_bytes = f->eg_row_bytes;
    if (!hy4_stage_build_resident(s, fds, o, err))
      return (void)hipSetDevice(f->device_id), false;
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void hy4_mgpu_destroy_stages(Hy4Forward *f)
{
  if (!f || f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Hy4Forward *s = f->stages[d];
    if (!s)
      continue;
    if (f->pf.on > 1)
      for (int k = 0; k < 28; k++)
        f->pf.part_s[k] += s->pf.part_s[k];
    (void)hipSetDevice(s->device_id);
    hy4_stage_destroy_body(s);
    ledger_destroy(s->stage_ledger);
    free(s);
    f->stages[d] = NULL;
  }
  (void)hipSetDevice(f->device_id);
}

bool hy4_mgpu_drain_all(const Hy4Forward *f)
{
  if (!f)
    return true;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  MgpuStageStream st[OSMOS_MAX_GPUS];
  uint32_t cnt = 0;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Hy4Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s && s->st)
      st[cnt++] = (MgpuStageStream){s->device_id, s->st, NULL};
  }
  return mgpu_drain_all(st, cnt);
}

const Hy4Forward *hy4_mgpu_stage_for_layer(const Hy4Forward *f, int l, uint32_t *idx_out)
{
  if (!f || f->n_stages <= 1u)
  {
    if (idx_out)
      *idx_out = 0u;
    return f;
  }
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const Hy4Forward *s = f->stages[d];
    if (s && l >= s->layer_lo && l < s->layer_hi)
    {
      if (idx_out)
        *idx_out = d;
      return s;
    }
  }
  if (idx_out)
    *idx_out = 0u;
  return f;
}

bool hy4_mgpu_seq_create(Hy4Forward *f, Hy4Seq *s, char err[OSMOS_ERR])
{
  s->stage_seq[0] = s;
  if (f->n_stages <= 1u)
    return true;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t max_pg = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t sw_each = gpu_arena_align((uint64_t)f->ring * row);
  const uint64_t sp_each = gpu_arena_align((uint64_t)f->kring * (uint64_t)g->ix_dim * F);
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Hy4Forward *st = f->stages[d];
    if (hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "hy4: hipSetDevice(%d) failed", st->device_id);
    Hy4Seq *ss = calloc(1, sizeof *ss);
    if (!ss)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (stage sequence)");
    ss->f = st, ss->bufs.ledger = st->ledger;
    s->stage_seq[d] = ss;
    uint64_t n_sw = 0, n_sp = 0;
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      if (g->sliding[l])
        n_sw++;
      else
        n_sp++;
    bool ok = true;
    if (n_sp)
      ok = hy4_alloc(&ss->bufs, &ss->kv.d_pages, (uint64_t)(max_pg ? max_pg : 1u) * sizeof(int32_t));
    if (ok && n_sw)
      ok = hy4_alloc(&ss->bufs, &ss->sw_slab, n_sw * sw_each);
    if (ok && n_sp)
      ok = hy4_alloc(&ss->bufs, &ss->sp_slab, n_sp * sp_each);
    if (ok)
    {
      uint64_t isw = 0, isp = 0;
      for (int l = st->layer_lo; l < st->layer_hi; l++)
        if (g->sliding[l])
          ss->cache[l] = ss->sw_slab + (isw++) * sw_each;
        else
          ss->keys[l] = (float *)(ss->sp_slab + (isp++) * sp_each);
    }
    if (ok && st->dfly)
    {
      const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
      const uint64_t b_sel = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * top * 4);
      const uint64_t b_dn = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * 4);
      const uint64_t b_hid = gpu_arena_align((uint64_t)HY4_DFLY_KEEP * (uint64_t)g->n_embd * F);
      ok = hy4_alloc(&ss->bufs, &ss->df_slab, b_sel + b_dn + b_hid);
      if (ok)
        ss->dsel = (int32_t *)ss->df_slab, ss->dn = (int32_t *)(ss->df_slab + b_sel),
        ss->dhid = (float *)(ss->df_slab + b_sel + b_dn);
    }
    if (!ok)
      return (void)hipSetDevice(f->device_id),
             gpu_fail_alloc(st->ledger, err, "hy4: GPU memory refused (multi-GPU sequence state)");
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void hy4_mgpu_seq_destroy(Hy4Seq *s)
{
  if (!s || !s->f || s->f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
  {
    Hy4Seq *ss = s->stage_seq[d];
    if (!ss)
      continue;
    (void)hipSetDevice(ss->f->device_id);
    if (ss->f->st)
      (void)gpu_stream_drain(ss->f->st);
    gpu_bufs_free(&ss->bufs);
    free(ss);
    s->stage_seq[d] = NULL;
  }
  (void)hipSetDevice(s->f->device_id);
}

bool hy4_mgpu_step(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept, bool read,
                   char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  const size_t h_bytes = (size_t)n * hc * D * F;
  const bool dense_kept = kept == n;
  bool ok = true;
  bool last_dot_ready = false;
  Hy4Run srun[HY4_MAX_RUNS];

  for (uint32_t d = 1; ok && d < f->n_stages; d++)
  {
    Hy4Forward *prev = f->stages[d - 1u];
    Hy4Forward *cur = f->stages[d];
    ok = hipMemcpyAsync(f->h_bounce_h, prev->h, h_bytes, hipMemcpyDeviceToHost, (hipStream_t)prev->st) == hipSuccess &&
         gpu_stream_wait(prev->wait_ev, prev->st, !read);
    if (prev->ex.mem && ok)
      membrane_end(prev->ex.mem);
    if (ok && (prev->pin_flags[0] || prev->pin_flags[1]))
    {
      if (prev->pin_flags[0])
        f->pin_flags[0] = prev->pin_flags[0];
      if (prev->pin_flags[1])
        f->pin_flags[1] = prev->pin_flags[1];
      break;
    }
    if (!ok)
      break;
    if (hipSetDevice(cur->device_id) != hipSuccess)
    {
      ok = osmos_fail(err, "hy4: hipSetDevice(%d) failed", cur->device_id);
      break;
    }
    if (!overflow_settle(&cur->ovf, err))
    {
      ok = false;
      break;
    }
    memcpy(cur->pin_pos, f->pin_pos, (size_t)n * 4);
    for (uint32_t r = 0; r < runs; r++)
    {
      const Hy4Seq *s0 = run[r].s;
      Hy4Seq *sd = s0->stage_seq[d];
      srun[r] = (Hy4Run){sd, run[r].off, run[r].len};
      if (sd->kv.d_pages && s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
      {
        const uint32_t from = s0->kv.n_pages > sd->kv_synced ? sd->kv_synced : 0u;
        const uint32_t cnt = s0->kv.n_pages - from;
        if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, (hipStream_t)cur->st) != hipSuccess)
        {
          ok = false;
          break;
        }
        sd->kv_synced = s0->kv.n_pages;
      }
    }
    ok = ok && hipMemcpyAsync(cur->h, f->h_bounce_h, h_bytes, hipMemcpyHostToDevice, (hipStream_t)cur->st) == hipSuccess;
    cur->pf.read = read;
    bool dot_ready = false;
    for (int l = cur->layer_lo; ok && l < cur->layer_hi; l++)
    {
      const float *next_fn = NULL;
      uint32_t next_rows = 0;
      if (!f->tap)
      {
        if (l + 1 < cur->layer_hi)
        {
          if (!g->engram[l + 1])
            next_fn = cur->fn_attn[l + 1], next_rows = 2 * hc;
        }
        else if (cur->is_last && dense_kept && kept)
          next_fn = cur->fn_out, next_rows = hc;
      }
      ok = hy4_layer(cur, srun, runs, n, l, read, dot_ready, next_fn, next_rows);
      dot_ready = next_fn != NULL;
      if (ok && f->tap && (ok = gpu_stream_drain(cur->st)))
        f->tap(f->tap_arg, l, cur->h, n, hc, D);
    }
    if (cur->is_last)
      last_dot_ready = dot_ready;
  }

  /* Final iHC + output_norm + DFly2/DFly2.1 hidden snapshot run locally on the last stage, bouncing only [kept, D] */
  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
  {
    Hy4Forward *last = f->stages[f->n_stages - 1u];
    if (kept && !dense_kept)
      for (uint32_t row = 0; ok && row < n; row++)
        if (f->slot[row] >= 0)
          ok = hipMemcpyAsync(last->hx + (uint64_t)f->slot[row] * hc * D, last->h + (uint64_t)row * hc * D,
                              (uint64_t)hc * D * F, hipMemcpyDeviceToDevice, (hipStream_t)last->st) == hipSuccess;
    ok = ok && (!kept || (last_dot_ready && dense_kept
                              ? hy4_hc_pre_from_dot(last->h, hy4_fv(last, last->w->out_hc_scale),
                                                    hy4_fv(last, last->w->out_hc_base), hc, hc, D, g->rms_eps,
                                                    g->hc_eps, g->hc_magnitude, hy4_fv(last, last->w->output_norm),
                                                    kept, last->xn, NULL, last->hcs, last->st)
                              : hy4_hc_pre(dense_kept ? last->h : last->hx, last->fn_out,
                                           hy4_fv(last, last->w->out_hc_scale), hy4_fv(last, last->w->out_hc_base), hc,
                                           hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                           hy4_fv(last, last->w->output_norm), kept, last->xn, NULL, last->hcs,
                                           last->st)));
    if (ok && last->dfly)
    {
      Hy4DflySnapHidRun hsnaps[HY4_MAX_RUNS];
      uint32_t nh = 0;
      for (uint32_t r = 0; r < runs; r++)
      {
        const uint32_t len = run[r].len, keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
        bool any = false;
        Hy4DflySnapHidRun hr = {.dst = srun[r].s->dhid, .src = last->xn, .keep = keep};
        for (uint32_t i = 0; i < keep; i++)
        {
          const int32_t sl = f->slot[run[r].off + len - keep + i];
          run[r].s->dhid_ok[i] = sl >= 0;
          hr.slots[i] = sl;
          if (sl >= 0)
            any = true;
        }
        if (any)
          hsnaps[nh++] = hr;
      }
      if (nh)
        ok = hy4_dfly_snap_hid_runs(hsnaps, nh, D, last->st);
    }
    if (ok && kept)
      ok = hipMemcpyAsync(f->h_bounce_h, last->xn, (size_t)kept * D * F, hipMemcpyDeviceToHost,
                          (hipStream_t)last->st) == hipSuccess;
    ok = ok && gpu_stream_wait(last->wait_ev, last->st, !read);
    if (last->ex.mem && ok)
      membrane_end(last->ex.mem);
    if (ok)
    {
      if (last->pin_flags[0])
        f->pin_flags[0] = last->pin_flags[0];
      if (last->pin_flags[1])
        f->pin_flags[1] = last->pin_flags[1];
    }
  }
  (void)hipSetDevice(f->device_id);
  if (ok && !f->pin_flags[0] && !f->pin_flags[1] && kept)
    ok = hipMemcpyAsync(f->xn, f->h_bounce_h, (size_t)kept * D * F, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
         hipSuccess;
  return ok;
}
