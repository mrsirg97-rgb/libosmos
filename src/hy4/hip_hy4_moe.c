/* the hy4 latent MoE (hy4_impl.h's hy4_moe) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>

#include "hy4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"

static MoeHostScratch host_scratch(Hy4Forward *f)
{
  MoeHostScratch sc = f->moe_sc;
  sc.moe_dev = f->moe_dev, sc.h_ex = f->h_ex;
  return sc;
}

static uint32_t moe_local_slot(const Hy4Forward *f, int l)
{
  return (uint32_t)(l - f->w->geo.n_dense) - f->moe_slot0;
}

static void count_host_picks(Hy4Forward *f, int l, uint32_t nk, uint32_t E)
{
  const uint32_t ml = moe_local_slot(f, l);
  if (!f->picks_all || ml >= f->n_moe_slots || !f->moe_sc.pin_idx)
    return;
  uint64_t *dst = f->picks_all + (size_t)ml * E;
  for (uint32_t i = 0; i < nk; i++)
    if ((uint32_t)f->moe_sc.pin_idx[i] < E)
      dst[(uint32_t)f->moe_sc.pin_idx[i]]++;
}

static bool route(Hy4Forward *f, int l, uint32_t n, uint32_t *entries, uint32_t *slots, MoeReadTab *out)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, true, &rt, NULL))
    return false;
  count_host_picks(f, l, nk, E);
  if (!moe_stage_read(f->ex.mem, f->whole, f->h_tab, moe_local_slot(f, l), E, nk, (uint32_t)g->latent,
                      (uint32_t)g->ff_exp, &rt, &sc, f->st, entries, out, NULL))
    return false;
  *slots = rt.slots;
  return true;
}

static bool mv_experts(const GgufTensor *t, const void *const *w, const int32_t *cnt, const int32_t *xrow,
                       const Hy4Forward *f, uint32_t entries, uint32_t chunk, uint32_t rows, uint32_t cols,
                       const float *x, float *y)
{
  return mv_group_tok(t->type, w, cnt, xrow, entries, chunk, rows, cols, x, cols, y, rows, f->st);
}

static bool decode_tables(Hy4Forward *f, int l, uint32_t n, uint32_t chunk, MoeDecTab *out)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL))
    return false;
  count_host_picks(f, l, nk, E);
  return moe_stage_decode(f->ex.mem, f->whole, f->h_tab, moe_local_slot(f, l), E, nk, K, chunk, &rt, &sc, f->st, out,
                          NULL);
}

static bool seen_experts(Hy4Forward *f, int l, uint32_t nk, const float *wsel, const int32_t *rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ffe = (uint32_t)g->ff_exp;
  return !f->probe || (ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], wsel, nk, f->eg_h, f->st) &&
                       hy4_seen(f, "route_idx", l, f->idx, nk, true) &&
                       hy4_seen(f, "route_rows", l, (void *)rows, nk, true) &&
                       hy4_seen(f, "exp_h", l, f->eg_h, (uint64_t)nk * ffe, false));
}

static bool moe_can_prestage(const Hy4Forward *f, uint32_t n, int l)
{
  const Hy4Geometry *g = &f->w->geo;
  if (l < g->n_dense || l < f->layer_lo || l >= f->layer_hi)
    return false;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  const uint32_t ml = moe_local_slot(f, l);
  if (!f->whole || f->w4a4_experts || f->probe || n > f->x16_tokens ||
      L->exp_gate->type != L->exp_up->type || !mm_group_swiglu_ok(L->exp_gate->type, ffe, lat) ||
      (uint64_t)n * K < E || !f->copy_st || !f->ram_batches || f->ram_batch_cnt[ml] == 0u)
    return false;
  Q4xExpertBounds bd;
  q4x_expert_bounds(n * K, E, &bd);
  return bd.entries <= f->stage_entries;
}

static int moe_next_prestage_layer(const Hy4Forward *f, uint32_t n, int from_layer)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  for (int nl = from_layer; nl < f->layer_hi; nl++)
  {
    if (moe_can_prestage(f, n, nl))
      return nl;
    /* Stop priming past an intervening non-fused_gu MoE layer: its fallback writes f->eg_u (== moe_stage_vram[0]). */
    if (nl >= g->n_dense && !f->w4a4_experts)
    {
      const Hy4Layer *L = &f->w->layer[nl];
      if (f->probe || n > f->x16_tokens || L->exp_gate->type != L->exp_up->type ||
          !mm_group_swiglu_ok(L->exp_gate->type, ffe, lat))
        return -1;
    }
  }
  return -1;
}

static void stage_runs_init(Hy4StageRuns *sr, const Q4xExpertBounds *bd, uint32_t batch_exp)
{
  _Static_assert(Q4X_TILE_RUNS == 4, "Hy4StageRuns holds Q4X_TILE_RUNS buckets");
  sr->n_runs = Q4X_TILE_RUNS;
  for (uint32_t r = 0; r < Q4X_TILE_RUNS; r++)
  {
    sr->first[r] = bd->first[r];
    sr->count[r] = bd->count[r];
    /* Runs 0..Q4X_TILE_RUNS-2 hold at most 1 remainder entry per expert; the last run splits hot experts into
       multiple 128-token chunks, so keep bd->count[r] there to never drop split entries. */
    sr->cap[r] = (r + 1u < Q4X_TILE_RUNS && batch_exp < bd->count[r]) ? batch_exp : bd->count[r];
  }
}

void hy4_moe_abort_stage(Hy4Forward *f)
{
  if (!f)
    return;
  if (f->s2)
    (void)gpu_stream_drain(f->s2);
  if (f->copy_st)
    (void)gpu_stream_drain(f->copy_st);
#ifndef __HIP_PLATFORM_AMD__
  if (f->cpu_q4)
    (void)hy4_cpu_q4_wait(f->cpu_q4);
#endif
  f->staged_layer = -1;
  f->staged_slot0 = 0;
}

bool hy4_moe_prime_step(Hy4Forward *f, uint32_t n, bool read)
{
  f->staged_layer = -1;
  f->staged_slot0 = 0;
  if (!read || !f->stage_disjoint || !f->copy_st)
    return true;
  const int l0 = moe_next_prestage_layer(f, n, f->layer_lo);
  if (l0 < 0)
    return true;
  const uint32_t ml = moe_local_slot(f, l0);
  const uint32_t nb = f->ram_batch_cnt[ml];
  const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
  const uint32_t prime = nb < 2u ? nb : 2u;
  if (hipEventRecord((hipEvent_t)f->stage_start_ev, (hipStream_t)f->st) != hipSuccess ||
      hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->stage_start_ev, 0) != hipSuccess)
    return false;
  for (uint32_t bi = 0; bi < prime; bi++)
  {
    if (hipMemcpyAsync(f->moe_stage_vram[bi], (const void *)(uintptr_t)bs[bi].lo,
                       (size_t)(bs[bi].hi - bs[bi].lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
            hipSuccess ||
        hipEventRecord((hipEvent_t)f->copy_done_ev[bi], (hipStream_t)f->copy_st) != hipSuccess)
    {
      hy4_moe_abort_stage(f);
      return false;
    }
  }
  f->staged_layer = l0;
  f->staged_slot0 = 0u;
  return true;
}

static bool routed(Hy4Forward *f, int l, uint32_t n, bool read, bool pre_staged, uint32_t base_slot,
                   const float *logit, const float *rin, const int32_t **sidx_out)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  const uint32_t ml = moe_local_slot(f, l);
  uint32_t *picks_slot = f->picks_d ? f->picks_d + (uint64_t)ml * E : NULL;
  if (f->w4a4_experts)
  {
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
    const void *const *tab = f->exp_tab + (uint64_t)ml * 3 * E;
    const W4a4Act x_act = {f->w4_x_q, f->w4_x_sx, lat, f->chunk_tokens};
    const W4a4Act h_act = {f->w4_q, f->w4_sx, ffe, f->chunk_tokens * K};
    double t = f->pf.on > 1 ? osmos_now_s() : 0;
    *sidx_out = f->sidx;
    if (!w4a4_route(f->idx, f->wtok, n, K, E, chunk, tab, NULL, f->w4_gidx, f->sidx, f->wsel, NULL, NULL,
                    f->w4_cnt, f->w4_xrow, f->w4_wptr, f->fault, picks_slot, f->st) ||
        !hy4_part_done(f, 17, &t) || !w4a4_quant_x(rin, lat, n, lat, &x_act, f->st))
      return false;
    const bool gu_ok =
        f->probe ? (w4a4_group(f->w4_wptr, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat, &x_act,
                               f->eg_g, ffe, f->st) &&
                    hy4_part_done(f, 18, &t) &&
                    w4a4_group(f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat,
                               &x_act, f->eg_u, ffe, f->st) &&
                    hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, f->wsel, f->sidx) &&
                    ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], f->wsel, nk, f->eg_h, f->st) &&
                    w4a4_quant_x(f->eg_h, ffe, nk, ffe, &h_act, f->st))
                 : (w4a4_group_gate_up_swiglu(f->w4_wptr, f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, f->w4_gidx,
                                              max_ent, chunk, ffe, lat, &x_act, g->clamp[l], f->wsel, &h_act, f->st) &&
                    hy4_part_done(f, 18, &t));
    return gu_ok &&
           w4a4_group(f->w4_wptr + 2 * (uint64_t)max_ent, f->w4_cnt, f->w4_xrow, NULL, max_ent, chunk, lat, ffe,
                      &h_act, f->eg_y, lat, f->st) &&
           hy4_part_done(f, 20, &t);
  }
  if (!read)
  {
    const bool use_q8 = f->q8 && q8_enabled() && !(lat % 32) && !(ffe % 32) && q8_takes(L->exp_gate->type) &&
                        q8_takes(L->exp_up->type) && q8_takes(L->exp_down->type);
    const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
    const void *const *tab = f->exp_tab + (uint64_t)ml * 3 * E;
    double t = f->pf.on > 1 ? osmos_now_s() : 0;
    MoeDecTab dt = {(const void **)f->wptr, (const void **)f->wptr + nk, (const void **)f->wptr + 2 * nk,
                    f->gidx, f->sidx, f->cnt, f->xrow, f->wsel, nk};
    const bool fused_route = f->whole && !f->probe;
    const bool tables = fused_route
                            ? route_tok_scored_q8(logit, hy4_fv(f, L->router_bias), n, K, E, g->expert_scale,
                                                  OPS_SCORE_SIGMOID, chunk, tab, nk > ROUTE_MAX_EXPERTS ? f->idx : NULL,
                                                  nk > ROUTE_MAX_EXPERTS ? f->wtok : NULL, f->gidx, f->sidx, f->wsel,
                                                  f->cnt, f->xrow, dt.wg, f->fault, picks_slot, use_q8 ? rin : NULL, lat,
                                                  f->xq, f->xqd, f->st)
                            : f->whole ? route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel,
                                                   f->cnt, f->xrow, dt.wg, f->fault, f->st)
                                       : decode_tables(f, l, n, chunk, &dt);
    *sidx_out = dt.sidx;
    if (use_q8)
    {
      const bool fused_round = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, lat, ffe, Q8_ACT_LANE);
      const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                           .wg = dt.wg, .wu = dt.wu, .wd = dt.wd, .cnt = dt.cnt, .xrow = dt.xrow, .xin = dt.gidx,
                           .n = dt.ne, .max_cnt = chunk, .max_entries = f->whole ? route_tok_max_entries(nk, E, chunk) : 0,
                           .by_count = f->whole, .h_cnt = f->whole ? NULL : f->moe_sc.h_rcnt,
                           .d = lat, .ff = ffe, .x = fused_route ? NULL : rin, .x_rows = n, .xq = f->xq, .xqd = f->xqd,
                           .scale = dt.wsel, .lim = g->clamp[l], .ga = f->eg_g, .up = f->eg_u,
                           .h = fused_round ? NULL : f->eg_h, .h_rows = nk, .hq = f->hq, .hqd = f->hqd, .y = f->eg_y};
      return tables && hy4_part_done(f, 17, &t) && q8_experts(&e, f->st) && hy4_part_done(f, 20, &t);
    }
    return tables &&
           ops_gather_rows(f->xg, rin, dt.gidx, nk, lat, f->st) && hy4_part_done(f, 17, &t) &&
           mv_experts(L->exp_gate, dt.wg, dt.cnt, dt.xrow, f, dt.ne, chunk, ffe, lat, f->xg, f->eg_g) && hy4_part_done(f, 18, &t) &&
           mv_experts(L->exp_up, dt.wu, dt.cnt, dt.xrow, f, dt.ne, chunk, ffe, lat, f->xg, f->eg_u) && hy4_part_done(f, 19, &t) &&
           ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], dt.wsel, nk, f->eg_h, f->st) &&
           mv_experts(L->exp_down, dt.wd, dt.cnt, dt.xrow, f, dt.ne, chunk, lat, ffe, f->eg_h, f->eg_y) && hy4_part_done(f, 20, &t);
  }
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  if (f->whole)
  {
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx, .wtok = f->wtok, .wsel = f->wsel, .fault = f->fault, .picks = picks_slot};
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + ((uint64_t)ml * 3 + (uint64_t)j) * E;
    MoeStage st = {NULL, f->moe_dev, 0, f->moe_dev_cap};
    if (!moe_stage_carve_tiles(&st, &bd, E, &et))
      return false;
    *sidx_out = f->sidx;
    const bool fused_gu = !f->probe && n <= f->x16_tokens && L->exp_gate->type == L->exp_up->type &&
                          mm_group_swiglu_ok(L->exp_gate->type, ffe, lat);
    if (fused_gu)
    {
      if (pre_staged)
      {
        const uint32_t nb = f->ram_batch_cnt[ml];
        const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
        if (!q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) ||
            !mm_x16_whole(rin, lat, n, lat, f->x16, f->overflow, f->st) || !hy4_part_done(f, 17, &t))
          return false;
        /* Run compacted Tier-0 VRAM experts first while copy_st DMAs RAM batches into disjoint staging slots */
        if (f->ram_vram_cnt[ml] > 0u)
        {
          Hy4StageRuns sr;
          stage_runs_init(&sr, &bd, f->ram_vram_cnt[ml]);
          if (!hy4_moe_stage_remap(et.ptr[0], et.ptr[1], et.ptr[2], et.cnt, et.xg, et.yg, et.xd, et.yd, &sr, 0, 0, NULL,
                                   true, f->ram_lo, f->ram_hi, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_ptr_d[2],
                                   f->stage_cnt_d, f->stage_xg_d, f->stage_yg_d, f->stage_xd_d, f->stage_yd_d, f->st) ||
              !mm_group_tile_runs_swiglu_vram(L->exp_gate->type, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_cnt_d,
                                              sr.first, sr.cap, Q4X_TILE_RUNS, n, ffe, lat, f->x16, f->stage_xg_d,
                                              et.gidx, f->wsel, f->stage_yg_d, g->clamp[l], f->xe16, f->overflow,
                                              f->st) ||
              !hy4_part_done(f, 18, &t) ||
              !mm_group_tile_runs_vram(L->exp_down->type, f->stage_ptr_d[2], f->stage_cnt_d, sr.first, sr.cap,
                                       Q4X_TILE_RUNS, n, lat, ffe, f->xe16, f->stage_xd_d, f->eg_y, f->stage_yd_d,
                                       f->st) ||
              !hy4_part_done(f, 20, &t))
            return false;
        }
        /* When staging slots do not alias attention, prime the next MoE layer's first 1..2 batches on copy_st as soon
           as this layer's last 1..2 ping-pong slots finish compute — overlapping next layer's entire attention. */
        const int l_next = f->stage_disjoint ? moe_next_prestage_layer(f, n, l + 1) : -1;
        const uint32_t next_ml = l_next >= 0 ? moe_local_slot(f, l_next) : 0u;
        const uint32_t next_nb = l_next >= 0 ? f->ram_batch_cnt[next_ml] : 0u;
        const Hy4RamBatch *next_bs = l_next >= 0 ? f->ram_batches + f->ram_batch_off[next_ml] : NULL;
        const uint32_t next_prime = next_nb < 2u ? next_nb : 2u;
        uint32_t next_kicked = 0u;
        /* Consume double-buffered RAM batches, pipelining bi+2 (or next layer's batches 0..1) on copy_st */
        for (uint32_t bi = 0; bi < nb; bi++)
        {
          const uint32_t slot = (base_slot + bi) & 1u;
          Hy4StageRuns sr;
          stage_runs_init(&sr, &bd, bs[bi].n_exp);
          if (hipStreamWaitEvent((hipStream_t)f->st, (hipEvent_t)f->copy_done_ev[slot], 0) != hipSuccess ||
              !hy4_moe_stage_remap(et.ptr[0], et.ptr[1], et.ptr[2], et.cnt, et.xg, et.yg, et.xd, et.yd, &sr, bs[bi].lo,
                                   bs[bi].hi, f->moe_stage_vram[slot], false, f->ram_lo, f->ram_hi, f->stage_ptr_d[0],
                                   f->stage_ptr_d[1], f->stage_ptr_d[2], f->stage_cnt_d, f->stage_xg_d, f->stage_yg_d,
                                   f->stage_xd_d, f->stage_yd_d, f->st) ||
              !hy4_part_done(f, 19, &t) ||
              !mm_group_tile_runs_swiglu_vram(L->exp_gate->type, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_cnt_d,
                                              sr.first, sr.cap, Q4X_TILE_RUNS, n, ffe, lat, f->x16, f->stage_xg_d,
                                              et.gidx, f->wsel, f->stage_yg_d, g->clamp[l], f->xe16, f->overflow,
                                              f->st) ||
              !hy4_part_done(f, 18, &t) ||
              !mm_group_tile_runs_vram(L->exp_down->type, f->stage_ptr_d[2], f->stage_cnt_d, sr.first, sr.cap,
                                       Q4X_TILE_RUNS, n, lat, ffe, f->xe16, f->stage_xd_d, f->eg_y, f->stage_yd_d,
                                       f->st) ||
              !hy4_part_done(f, 20, &t))
            return false;
          if (bi + 2u < nb)
          {
            const Hy4RamBatch nxt = bs[bi + 2u];
            if (hipEventRecord((hipEvent_t)f->comp_done_ev[slot], (hipStream_t)f->st) != hipSuccess ||
                hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->comp_done_ev[slot], 0) != hipSuccess ||
                hipMemcpyAsync(f->moe_stage_vram[slot], (const void *)(uintptr_t)nxt.lo, (size_t)(nxt.hi - nxt.lo),
                               hipMemcpyHostToDevice, (hipStream_t)f->copy_st) != hipSuccess ||
                hipEventRecord((hipEvent_t)f->copy_done_ev[slot], (hipStream_t)f->copy_st) != hipSuccess)
              return false;
          }
          else if (l_next >= 0 && next_kicked < next_prime)
          {
            const Hy4RamBatch nxt = next_bs[next_kicked];
            if (hipEventRecord((hipEvent_t)f->comp_done_ev[slot], (hipStream_t)f->st) != hipSuccess ||
                hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->comp_done_ev[slot], 0) != hipSuccess ||
                hipMemcpyAsync(f->moe_stage_vram[slot], (const void *)(uintptr_t)nxt.lo, (size_t)(nxt.hi - nxt.lo),
                               hipMemcpyHostToDevice, (hipStream_t)f->copy_st) != hipSuccess ||
                hipEventRecord((hipEvent_t)f->copy_done_ev[slot], (hipStream_t)f->copy_st) != hipSuccess)
              return false;
            if (next_kicked == 0u)
            {
              f->staged_layer = l_next;
              f->staged_slot0 = slot;
            }
            next_kicked++;
            if (nb == 1u && next_kicked < next_prime)
            {
              const uint32_t other = slot ^ 1u;
              const Hy4RamBatch nxt2 = next_bs[next_kicked];
              if (hipMemcpyAsync(f->moe_stage_vram[other], (const void *)(uintptr_t)nxt2.lo,
                                 (size_t)(nxt2.hi - nxt2.lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
                      hipSuccess ||
                  hipEventRecord((hipEvent_t)f->copy_done_ev[other], (hipStream_t)f->copy_st) != hipSuccess)
                return false;
              next_kicked++;
            }
          }
        }
        return true;
      }
      const bool vram_exp = f->ram_batch_cnt[ml] == 0u && f->ram_vram_cnt[ml] == E;
      return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) && hy4_part_done(f, 17, &t) &&
             mm_x16_whole(rin, lat, n, lat, f->x16, f->overflow, f->st) &&
             (vram_exp
                  ? mm_group_tile_runs_swiglu_vram(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                                   Q4X_TILE_RUNS, n, ffe, lat, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                                   g->clamp[l], f->xe16, f->overflow, f->st)
                  : mm_group_tile_runs_swiglu(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                              Q4X_TILE_RUNS, n, ffe, lat, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                              g->clamp[l], f->xe16, f->overflow, f->st)) &&
             hy4_part_done(f, 18, &t) &&
             (vram_exp
                  ? mm_group_tile_runs_vram(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n,
                                            lat, ffe, f->xe16, et.xd, f->eg_y, et.yd, f->st)
                  : mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, lat,
                                       ffe, f->xe16, et.xd, f->eg_y, et.yd, f->st)) &&
             hy4_part_done(f, 20, &t);
    }
    const bool pair_gu = L->exp_gate->type == L->exp_up->type;
    return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) && hy4_part_done(f, 17, &t) &&
           mm_x16_rows(rin, lat, et.gidx, bd.slots, lat, f->xe16, f->overflow, f->st) &&
           (pair_gu ? mm_group_tile_runs_pair(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                              Q4X_TILE_RUNS, nk, ffe, lat, f->xe16, et.xg, f->eg_g, f->eg_u, et.yg,
                                              f->st) &&
                          hy4_part_done(f, 18, &t)
                    : mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                         ffe, lat, f->xe16, et.xg, f->eg_g, et.yg, f->st) &&
                          hy4_part_done(f, 18, &t) &&
                          mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                             ffe, lat, f->xe16, et.xg, f->eg_u, et.yg, f->st)) &&
           hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, f->wsel, f->sidx) &&
           ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, g->clamp[l], f->wsel, et.hidx, bd.slots, f->xe16, f->overflow,
                               f->st) &&
           mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, lat, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st) &&
           hy4_part_done(f, 20, &t);
  }
  uint32_t entries = 0, slots = 0;
  MoeReadTab rt = {0};
  if (!route(f, l, n, &entries, &slots, &rt))
    return false;
  *sidx_out = rt.sidx;
  return hy4_part_done(f, 17, &t) && mm_x16_rows(rin, lat, rt.rgidx, slots, lat, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_gate->type, rt.wg, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx, f->eg_g,
                       rt.ry, ffe, f->st) &&
         hy4_part_done(f, 18, &t) &&
         mm_group_runs(L->exp_up->type, rt.wu, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx, f->eg_u,
                       rt.ry, ffe, f->st) &&
         hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, rt.wsel, rt.sidx) &&
         ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, g->clamp[l], rt.wsel, rt.rhidx, slots, f->xe16, f->overflow,
                             f->st) &&
         mm_group_runs(L->exp_down->type, rt.wd, f->moe_sc.h_rcnt, rt.rcnt, entries, lat, ffe, f->xe16, rt.rxd,
                       f->eg_y, rt.ryd, lat, f->st) &&
         hy4_part_done(f, 20, &t);
}

#ifndef __HIP_PLATFORM_AMD__
/* Hybrid CUDA + CPU AVX-512 VNNI decode MoE: VRAM experts run on GPU q8_experts while Tier-1 pinned-RAM Q4_128
   experts execute concurrently on the persistent Threadripper CPU pool (0-ULP bit-exact vs GPU q8_experts). */
static bool hy4_moe_cpu_decode(Hy4Forward *f, int l, uint32_t n, const float *logit, const float *rin, const float *ga,
                               const float *up, const int32_t **sidx_out, bool *shared_done, bool *bad_route)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp, sh = ffe * (uint32_t)g->n_shexp;
  const uint32_t nk = n * K;
  const uint32_t ml = moe_local_slot(f, l);
  const uint64_t rlo = f->ram_lo, rhi = f->ram_hi;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;

  /* 1. Route directly into coherent mapped cpu_idx/cpu_wtok + round xq/xqd & async D2H */
  if (!ops_router_scored(logit, hy4_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n, f->cpu_idx_d,
                         f->cpu_wtok_d, f->st) ||
      !q8_round(rin, n, lat, lat, f->xq, f->xqd, f->st) ||
      hipMemcpyAsync(f->cpu_xq_h, f->xq, (size_t)n * lat, hipMemcpyDeviceToHost, (hipStream_t)f->st) != hipSuccess ||
      hipMemcpyAsync(f->cpu_xqd_h, f->xqd, (size_t)n * (lat / 32u) * F, hipMemcpyDeviceToHost, (hipStream_t)f->st) !=
          hipSuccess ||
      hipEventRecord((hipEvent_t)f->cpu_d2h_ev, (hipStream_t)f->st) != hipSuccess)
    return false;

  /* 2. Overlap shared expert on GPU stream while CPU wakes on cpu_d2h_ev and launches AVX-512 VNNI */
  if (!ops_swiglu(ga, up, sh, INFINITY, NULL, n, f->sh_act, f->st) ||
      !hy4_mat(f, L->sh_down, D, sh, f->sh_act, n, f->sh, false))
    return false;
  *shared_done = true;

  /* 3. Spin-wait for D2H completion & ensure prior layer's CPU job fully retired */
  if (!gpu_event_wait(f->cpu_d2h_ev, true) || !hy4_cpu_q4_wait(f->cpu_q4))
    return false;

  /* 4. Validate bounds + per-token uniqueness, count picks, and bucket by expert in O(nk) */
  int32_t *eslot = f->cpu_eslot;
  uint32_t u_eid[HY4_CPU_Q4_MAX_ROWS];
  uint32_t u_cnt[HY4_CPU_Q4_MAX_ROWS];
  int32_t u_head[HY4_CPU_Q4_MAX_ROWS];
  int32_t u_tail[HY4_CPU_Q4_MAX_ROWS];
  int32_t p_next[HY4_CPU_Q4_MAX_ROWS];
  uint32_t nu = 0u;
  uint64_t *pdst = f->picks_all && ml < f->n_moe_slots ? f->picks_all + (size_t)ml * E : NULL;

  for (uint32_t ti = 0; ti < n; ti++)
  {
    const uint32_t base_p = ti * K;
    for (uint32_t k = 0; k < K; k++)
    {
      const int32_t eid = f->cpu_idx_h[base_p + k];
      if (eid < 0 || (uint32_t)eid >= E)
      {
        for (uint32_t u = 0; u < nu; u++)
          eslot[u_eid[u]] = -1;
        f->pin_flags[1] = 1;
        *bad_route = true;
        return true;
      }
      for (uint32_t j = 0; j < k; j++)
        if (f->cpu_idx_h[base_p + j] == eid)
        {
          for (uint32_t u = 0; u < nu; u++)
            eslot[u_eid[u]] = -1;
          f->pin_flags[1] = 1;
          *bad_route = true;
          return true;
        }
      const uint32_t p = base_p + k;
      if (pdst)
        pdst[(uint32_t)eid]++;
      int32_t s = eslot[(uint32_t)eid];
      if (s < 0)
      {
        s = (int32_t)nu;
        eslot[(uint32_t)eid] = s;
        u_eid[nu] = (uint32_t)eid;
        u_cnt[nu] = 1u;
        u_head[nu] = (int32_t)p;
        u_tail[nu] = (int32_t)p;
        p_next[p] = -1;
        nu++;
      }
      else
      {
        u_cnt[s]++;
        p_next[u_tail[s]] = (int32_t)p;
        u_tail[s] = (int32_t)p;
        p_next[p] = -1;
      }
    }
  }
  for (uint32_t u = 0; u < nu; u++)
    eslot[u_eid[u]] = -1;

  /* 5. Partition unique experts into Tier-0 VRAM (grouped by count 1..Q8_MAX_TOKENS) and Tier-1 pinned RAM (CPU) */
  const size_t tab_base = (size_t)ml * 3u * E;
  uint32_t bhead[Q8_MAX_TOKENS + 1];
  uint32_t btail[Q8_MAX_TOKENS + 1];
  for (uint32_t c = 0; c <= Q8_MAX_TOKENS; c++)
    bhead[c] = UINT32_MAX, btail[c] = UINT32_MAX;

  uint32_t ve_eid[HY4_CPU_Q4_MAX_ROWS];
  int32_t ve_p0[HY4_CPU_Q4_MAX_ROWS];
  uint32_t ve_next[HY4_CPU_Q4_MAX_ROWS];
  uint32_t nve = 0u;

  uint32_t cpu_u[HY4_CPU_Q4_MAX_ROWS];
  uint32_t ncu = 0u;

  for (uint32_t u = 0; u < nu; u++)
  {
    const uint32_t eid = u_eid[u];
    const uint64_t p0 = (uint64_t)(uintptr_t)f->h_tab[tab_base + eid];
    if (p0 >= rlo && p0 < rhi)
    {
      cpu_u[ncu++] = u;
      continue;
    }
    int32_t cur = u_head[u];
    uint32_t rem = u_cnt[u];
    while (rem > 0u)
    {
      const uint32_t c = rem > Q8_MAX_TOKENS ? Q8_MAX_TOKENS : rem;
      const uint32_t idx = nve++;
      ve_eid[idx] = eid;
      ve_p0[idx] = cur;
      ve_next[idx] = UINT32_MAX;
      if (bhead[c] == UINT32_MAX)
        bhead[c] = btail[c] = idx;
      else
        ve_next[btail[c]] = idx, btail[c] = idx;
      for (uint32_t j = 0; j < c; j++)
        cur = p_next[cur];
      rem -= c;
    }
  }

  Hy4CpuGpuTab *th = f->cpu_tab_h;
  Hy4CpuGpuTab *td = f->cpu_tab_d;
  uint32_t ng = 0u, n_gpu = 0u, max_vram_cnt = 0u;
  for (uint32_t c = Q8_MAX_TOKENS; c >= 1u; c--)
  {
    for (uint32_t idx = bhead[c]; idx != UINT32_MAX; idx = ve_next[idx])
    {
      const uint32_t eid = ve_eid[idx];
      th->wg[ng] = f->h_tab[tab_base + eid];
      th->wu[ng] = f->h_tab[tab_base + E + eid];
      th->wd[ng] = f->h_tab[tab_base + 2u * E + eid];
      th->cnt[ng] = (int32_t)c;
      th->xrow[ng] = (int32_t)n_gpu;
      if (c > max_vram_cnt)
        max_vram_cnt = c;
      int32_t p = ve_p0[idx];
      for (uint32_t j = 0; j < c; j++)
      {
        const uint32_t r = n_gpu + j;
        th->gidx[r] = (int32_t)((uint32_t)p / K);
        th->wsel[r] = f->cpu_wtok_h[p];
        th->sidx[p] = (int32_t)r;
        p = p_next[p];
      }
      n_gpu += c;
      ng++;
    }
  }

  uint32_t nc = 0u, n_cpu = 0u;
  for (uint32_t i = 0; i < ncu; i++)
  {
    const uint32_t u = cpu_u[i];
    const uint32_t eid = u_eid[u];
    const uint32_t c = u_cnt[u];
    f->cpu_experts[nc] = (Hy4CpuQ4Expert){f->h_tab[tab_base + eid], f->h_tab[tab_base + E + eid],
                                          f->h_tab[tab_base + 2u * E + eid], n_cpu, c};
    int32_t p = u_head[u];
    for (uint32_t j = 0; j < c; j++)
    {
      const uint32_t cr = n_cpu + j;
      f->cpu_row_tok[cr] = (uint32_t)p / K;
      f->cpu_row_scale[cr] = f->cpu_wtok_h[p];
      th->sidx[p] = (int32_t)(n_gpu + cr);
      p = p_next[p];
    }
    n_cpu += c;
    nc++;
  }

  /* 6. Submit Tier-1 RAM Q4_128 experts to Threadripper AVX-512 VNNI workers BEFORE launching GPU VRAM experts */
  if (n_cpu > 0u)
  {
    f->cpu_seq_val = (f->cpu_seq_val + 1u) & 0x7FFFFFFFu;
    if (!f->cpu_seq_val)
      f->cpu_seq_val = 1u;
    const Hy4CpuQ4Job job = {
        .dim = lat,
        .ff = ffe,
        .lim = g->clamp[l],
        .n_tok = n,
        .xq = f->cpu_xq_h,
        .xqd = f->cpu_xqd_h,
        .experts = f->cpu_experts,
        .n_experts = nc,
        .total_rows = n_cpu,
        .row_tok = f->cpu_row_tok,
        .row_scale = f->cpu_row_scale,
        .y_out = f->cpu_y_h,
        .seq = f->cpu_seq_h,
        .seq_val = f->cpu_seq_val,
    };
    if (!hy4_cpu_q4_submit(f->cpu_q4, &job))
      return false;
  }

  /* 7. H2D routing table, launch GPU VRAM q8_experts (concurrent with CPU!), then ops_wait + ops_copy CPU outputs */
  bool ok = true;
  if (ng > 0u)
  {
    ok = hipMemcpyAsync(td, th, sizeof *td, hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess;
    const bool fused_round = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, lat, ffe, Q8_ACT_LANE);
    const Q8Experts e = {
        .gate_type = L->exp_gate->type,
        .up_type = L->exp_up->type,
        .down_type = L->exp_down->type,
        .wg = td->wg,
        .wu = td->wu,
        .wd = td->wd,
        .cnt = td->cnt,
        .xrow = td->xrow,
        .xin = td->gidx,
        .n = ng,
        .max_cnt = max_vram_cnt,
        .max_entries = 0u,
        .by_count = false,
        .h_cnt = th->cnt,
        .d = lat,
        .ff = ffe,
        .x = NULL,
        .x_rows = n,
        .xq = f->xq,
        .xqd = f->xqd,
        .scale = td->wsel,
        .lim = g->clamp[l],
        .ga = f->eg_g,
        .up = f->eg_u,
        .h = fused_round ? NULL : f->eg_h,
        .h_rows = n_gpu,
        .hq = f->hq,
        .hqd = f->hqd,
        .y = f->eg_y,
    };
    ok = ok && hy4_part_done(f, 17, &t) && q8_experts(&e, f->st);
  }
  else
  {
    ok = hipMemcpyAsync(td->sidx, th->sidx, (size_t)nk * sizeof(int32_t), hipMemcpyHostToDevice, (hipStream_t)f->st) ==
             hipSuccess &&
         hy4_part_done(f, 17, &t);
  }
  if (ok && n_cpu > 0u)
  {
    ok = ops_wait(f->cpu_seq_d, f->cpu_seq_val, f->st) &&
         ops_copy(f->eg_y + (size_t)n_gpu * lat, f->cpu_y_d, (uint64_t)n_cpu * lat * F, f->st);
  }
  if (!ok)
  {
    if (n_cpu > 0u)
      (void)hy4_cpu_q4_wait(f->cpu_q4);
    return false;
  }
  *sidx_out = td->sidx;
  return hy4_part_done(f, 20, &t);
}
#endif

bool hy4_moe(Hy4Forward *f, uint32_t n, int l, bool read, bool on_xn, const float *next_fn, uint32_t next_rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp, sh = ffe * (uint32_t)g->n_shexp;
  f->x16 = f->x16_moe;
  const uint32_t ml = moe_local_slot(f, l);
  bool pre_staged = false;
  uint32_t base_slot = 0u;
  if (read && f->staged_layer == l)
  {
    pre_staged = true;
    base_slot = f->staged_slot0;
    f->staged_layer = -1;
  }
  else if (read && moe_can_prestage(f, n, l))
  {
    /* Fallback when staging wasn't cross-layer primed: kick off first 1..2 RAM->VRAM H2D DMAs now */
    const uint32_t nb = f->ram_batch_cnt[ml];
    const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
    const uint32_t prime = nb < 2u ? nb : 2u;
    if (hipEventRecord((hipEvent_t)f->stage_start_ev, (hipStream_t)f->st) != hipSuccess ||
        hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->stage_start_ev, 0) != hipSuccess)
      return false;
    for (uint32_t bi = 0; bi < prime; bi++)
    {
      if (hipMemcpyAsync(f->moe_stage_vram[bi], (const void *)(uintptr_t)bs[bi].lo,
                         (size_t)(bs[bi].hi - bs[bi].lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
              hipSuccess ||
          hipEventRecord((hipEvent_t)f->copy_done_ev[bi], (hipStream_t)f->copy_st) != hipSuccess)
      {
        hy4_moe_abort_stage(f);
        return false;
      }
    }
    pre_staged = true;
  }
  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  const GpuJoint *J = &f->j_ffn[l];
  float *logit = joint1 ? f->jo_ffn + J->off[0] : f->logit_r, *rin = joint1 ? f->jo_ffn + J->off[1] : f->rin;
  float *ga = joint1 ? f->jo_ffn + J->off[2] : f->sh_ga, *up = joint1 ? f->jo_ffn + J->off[3] : f->sh_up;
  float *dsts[4] = {logit, rin, ga, up};
  const bool fused_route = !read && f->whole && !f->probe && !f->w4a4_experts;
  const bool rup_mm = read && n <= f->x16_tokens && !(lat % MM_TILE) && hy4_mm_ok(f, L->routed_up, D, lat);
  const bool sh_mm = read && n <= f->x16_tokens && !(sh % MM_TILE) && hy4_mm_ok(f, L->sh_down, D, sh);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const bool sh_fused = sh_mm && on_xn && !f->probe && n16 * 2u <= (uint64_t)f->chunk_tokens * 4u &&
                        hy4_type(f, L->sh_gate) == hy4_type(f, L->sh_up) &&
                        mm_swiglu_x16_ok(hy4_type(f, L->sh_gate), sh, D);
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  const bool on_x =
      joint1    ? hy4_joint(f, J, D, f->xn, f->jo_ffn)
      : joint_n ? hy4_joint_n(f, J, D, f->xn, n, dsts)
                : /* F32 x at every step size, whatever type the router is held in: a prompt's picks are a decode's */
                hy4_mat_raw(f, hy4_type(f, L->router), hy4_dev(f, L->router), E, D, f->xn, n, logit, false) &&
                      hy4_mat_pair(f, L->routed_down, lat, rin, NULL, 0, NULL, f->xn, D, n, read, &on_xn) &&
                      (sh_fused ? mm_tokens_swiglu_x16(hy4_type(f, L->sh_gate), hy4_dev(f, L->sh_gate),
                                                       hy4_dev(f, L->sh_up), sh, D, f->x16, n, INFINITY, f->sh_ga,
                                                       f->overflow, f->st) &&
                                      mm_tokens_x16(hy4_mm_type(f, L->sh_down), hy4_dev(f, L->sh_down), D, f->sh, D, NULL,
                                                    0, NULL, 0, sh, f->sh_ga, n, f->st)
                                : hy4_mat_pair(f, L->sh_gate, sh, ga, L->sh_up, sh, up, f->xn, D, n, read, &on_xn));
  const int32_t *sidx = f->sidx;
#ifndef __HIP_PLATFORM_AMD__
  bool shared_done = sh_fused;
  bool bad_route = false;
  const bool use_cpu_q4 = !read && f->cpu_q4 && f->cpu_q4_slot[ml] && f->whole && f->q8 && q8_enabled() &&
                          !f->probe && !f->w4a4_experts && n <= HY4_CPU_Q4_MAX_TOK &&
                          (uint64_t)n * K <= HY4_CPU_Q4_MAX_ROWS;
#endif
  MvOut tail_out[2];
  MvSlab tail[2];
  const bool tail_slabs =
      !read && !f->probe && f->pf.on <= 1 && !rup_mm && !sh_mm && !sh_fused && f->is_unified && n <= MV_MAX_TOKENS &&
      !hy4_is_w4(f, L->routed_up) && !hy4_is_w4(f, L->sh_down) &&
      (tail_out[0] = (MvOut){f->out_moe, D, D}, tail_out[1] = (MvOut){f->sh, D, D},
       tail[0] = (MvSlab){hy4_type(f, L->routed_up), lat, hy4_dev(f, L->routed_up), f->rsum, lat, 1u, &tail_out[0]},
       tail[1] = (MvSlab){hy4_type(f, L->sh_down), sh, hy4_dev(f, L->sh_down), f->sh_act, sh, 1u, &tail_out[1]},
       mv_slabs_ok(tail, 2u, n));
  /* Overlap shared-expert ops_swiglu + sh_down on scope-owned side stream s2 behind routed experts + gather_sum +
     routed_up whenever tail_slabs is inactive (S=4/8 drafted n > MV_MAX_TOKENS, or discrete decode) and all buffers
     are strictly disjoint (s2 reads ga/up and writes sh_act/sh; st runs router/q8_experts/gather_sum/routed_up). */
  const bool side_sh = !read && !tail_slabs && !sh_fused && !sh_mm && !f->probe && f->pf.on <= 1 && f->s2 &&
                       !f->w4a4_experts && !hy4_is_w4(f, L->sh_down)
#ifndef __HIP_PLATFORM_AMD__
                       && !use_cpu_q4
#endif
      ;
  bool side_live = false;
  bool side_ok = true;
  if (on_x && side_sh)
  {
    side_ok = hipEventRecord((hipEvent_t)f->e_sh_in, (hipStream_t)f->st) == hipSuccess &&
              hipStreamWaitEvent((hipStream_t)f->s2, (hipEvent_t)f->e_sh_in, 0) == hipSuccess &&
              ops_swiglu(ga, up, sh, INFINITY, NULL, n, f->sh_act, f->s2) &&
              hy4_mat_stream(f, L->sh_down, D, sh, f->sh_act, n, f->sh, false, f->s2) &&
              hipEventRecord((hipEvent_t)f->e_sh_out, (hipStream_t)f->s2) == hipSuccess;
    side_live = true;
  }
  const bool routed_ok =
      on_x && side_ok && hy4_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
      hy4_seen(f, "rin", l, rin, (uint64_t)n * lat, false) && hy4_part_done(f, 15, &t) &&
#ifndef __HIP_PLATFORM_AMD__
      (use_cpu_q4 ? hy4_moe_cpu_decode(f, l, n, logit, rin, ga, up, &sidx, &shared_done, &bad_route)
                  : ((fused_route || ops_router_scored(logit, hy4_fv(f, L->router_bias), E, K, g->expert_scale,
                                                       OPS_SCORE_SIGMOID, n, f->idx, f->wtok, f->st)) &&
                     hy4_part_done(f, 16, &t) && routed(f, l, n, read, pre_staged, base_slot, logit, rin, &sidx)));
#else
      (fused_route || ops_router_scored(logit, hy4_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n,
                                        f->idx, f->wtok, f->st)) &&
      hy4_part_done(f, 16, &t) && routed(f, l, n, read, pre_staged, base_slot, logit, rin, &sidx);
#endif
  if (!routed_ok)
  {
    if (side_live || pre_staged || f->staged_layer >= 0)
      hy4_moe_abort_stage(f);
    return false;
  }
#ifndef __HIP_PLATFORM_AMD__
  if (bad_route)
  {
    if (side_live)
      hy4_moe_abort_stage(f);
    return true;
  }
#endif
  if (tail_slabs)
    return ((K == 16u && lat == sh && !(lat & 3u) &&
             !(((uintptr_t)f->rsum | (uintptr_t)f->eg_y | (uintptr_t)ga | (uintptr_t)up | (uintptr_t)f->sh_act) & 15u))
                ? hy4_gather_sum_swiglu(f->rsum, f->eg_y, sidx, ga, up, f->sh_act, n, lat, f->st)
                : (ops_gather_sum(f->rsum, f->eg_y, sidx, K, n, lat, f->st) &&
                   ops_swiglu(ga, up, sh, INFINITY, NULL, n, f->sh_act, f->st))) &&
           mv_slabs(tail, 2u, n, f->st) &&
           (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->out_moe, n, D, f->st)) &&
           (!(f->ad.sites & (OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP)) ||
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh, n, D, f->st)) &&
           (next_fn ? hy4_rms_hc_post_dot_r(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                            (uint32_t)g->hc, D, n, next_fn, next_rows, f->hcs, f->hc_r, f->st)
                    : hy4_rms_hc_post(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                      (uint32_t)g->hc, D, n, f->st));
  const bool tail_ok =
      (t = f->pf.on > 1 ? osmos_now_s() : 0, true) &&
      (rup_mm ? ops_gather_sum_x16(f->probe ? f->rsum : NULL, f->eg_y, sidx, K, n, lat, f->x16, f->overflow, f->st)
              : ops_gather_sum(f->rsum, f->eg_y, sidx, K, n, lat, f->st)) &&
      hy4_part_done(f, 23, &t) && hy4_seen(f, "routed_up_x", l, f->rsum, (uint64_t)n * lat, false) &&
      (rup_mm ? mm_tokens_x16(hy4_mm_type(f, L->routed_up), hy4_dev(f, L->routed_up), D, f->out_moe, D, NULL, 0, NULL,
                              0, lat, f->x16, n, f->st)
              : hy4_mat(f, L->routed_up, D, lat, f->rsum, n, f->out_moe, read)) &&
      (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
       osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->out_moe, n, D, f->st)) &&
      hy4_part_done(f, 21, &t) &&
      (side_live ? hipStreamWaitEvent((hipStream_t)f->st, (hipEvent_t)f->e_sh_out, 0) == hipSuccess
                 : (
#ifndef __HIP_PLATFORM_AMD__
                       shared_done ||
#else
                       sh_fused ||
#endif
                       ((sh_mm ? ops_swiglu_x16(ga, up, sh, INFINITY, NULL, n, f->probe ? f->sh_act : NULL, f->x16,
                                                f->overflow, f->st)
                               : ops_swiglu(ga, up, sh, INFINITY, NULL, n, f->sh_act, f->st)) &&
                        hy4_seen(f, "sh_down_x", l, f->sh_act, (uint64_t)n * sh, false) &&
                        (sh_mm ? mm_tokens_x16(hy4_mm_type(f, L->sh_down), hy4_dev(f, L->sh_down), D, f->sh, D, NULL, 0,
                                               NULL, 0, sh, f->x16, n, f->st)
                               : hy4_mat(f, L->sh_down, D, sh, f->sh_act, n, f->sh, read))))) &&
      (!(f->ad.sites & (OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP)) ||
       osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh, n, D, f->st)) &&
      (next_fn ? hy4_rms_hc_post_dot_r(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                       (uint32_t)g->hc, D, n, next_fn, next_rows, f->hcs, f->hc_r, f->st)
               : hy4_rms_hc_post(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                 (uint32_t)g->hc, D, n, f->st)) &&
      hy4_part_done(f, 22, &t);
  if (!tail_ok && side_live)
    hy4_moe_abort_stage(f);
  return tail_ok;
}
