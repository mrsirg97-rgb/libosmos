/* Muse-Glimmer-1.5 projection dispatch (FQ4 W4A8 + XDNA 2 NpuDense overlap + W4A16 fallback) and probe hook */
#include "mg_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/npu_atb_pack.h"
#include "osmos/run/gpu.h"

bool mg_mm_takes(const MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  const uint32_t type = mg_type(f, t);
  return t && mm_known(type) && mm_fits(type, rows, cols);
}

typedef struct MgFq4TailOne
{
  Fq4Mat w_tail;
  uint32_t gpu_r, cols, n, ys;
  const Fq4Act *act;
  float *y_tail;
  void *st;
} MgFq4TailOne;

static bool mg_fq4_tail_one_fn(void *ctx)
{
  const MgFq4TailOne *t = (const MgFq4TailOne *)ctx;
  return !t->gpu_r || fq4_mat(&t->w_tail, t->gpu_r, t->cols, t->act, t->n, t->y_tail, t->ys, t->st);
}

typedef struct MgFq4TailPair
{
  Fq4Mat w_tail[2];
  Fq4Out outs[2];
  uint32_t n_out, cols, n;
  const Fq4Act *act;
  void *st;
} MgFq4TailPair;

static bool mg_fq4_tail_pair_fn(void *ctx)
{
  const MgFq4TailPair *t = (const MgFq4TailPair *)ctx;
  if (!t->n_out)
    return true;
  if (t->n_out == 1u)
    return fq4_mat(t->outs[0].w, t->outs[0].rows, t->cols, t->act, t->n, t->outs[0].y, t->outs[0].ys, t->st);
  return fq4_mat_multi(t->outs, t->n_out, t->cols, t->act, t->n, t->st);
}

static bool mg_fq4_split_one(MgForward *f, const Fq4Mat *fw, uint32_t rows, uint32_t cols, const float *x,
                             const Fq4Act *act, uint32_t n, float *y)
{
  const uint32_t ty = npu_atb_fq4_type(fw->base);
  if (!f->npu || !x || !npu_dense_takes(f->npu, ty, rows, cols, rows))
    return fq4_mat(fw, rows, cols, act, n, y, rows, f->st);
  const uint32_t nc = npu_dense_cols(rows, npu_dense_share(f->npu));
  const uint32_t gpu_r = rows - nc;
  MgFq4TailOne gt = {
      .w_tail = {(uint8_t *)fw->w + fq4_mat_bytes(fw->base, nc, cols), fw->base},
      .gpu_r = gpu_r,
      .cols = cols,
      .n = n,
      .ys = rows,
      .act = act,
      .y_tail = y + nc,
      .st = f->st,
  };
  char nerr[OSMOS_ERR] = "";
  return npu_dense_mat(f->npu, ty, fw->w, rows, cols, x, cols, NULL, n, y, rows, f->max_tokens, f->st,
                       gpu_r ? mg_fq4_tail_one_fn : NULL, gpu_r ? &gt : NULL, nerr);
}

static bool mg_fq4_split_pair(MgForward *f, const Fq4Mat *fw0, uint32_t r0, float *y0, const Fq4Mat *fw1, uint32_t r1,
                              float *y1, uint32_t cols, const float *x, const Fq4Act *act, uint32_t n)
{
  const uint32_t ty0 = npu_atb_fq4_type(fw0->base), ty1 = npu_atb_fq4_type(fw1->base);
  if (f->npu && x && npu_dense_takes(f->npu, ty0, r0, cols, r0) && npu_dense_takes(f->npu, ty1, r1, cols, r1))
  {
    const float sh = npu_dense_share(f->npu);
    const uint32_t nc0 = npu_dense_cols(r0, sh), nc1 = npu_dense_cols(r1, sh);
    const uint32_t gr0 = r0 - nc0, gr1 = r1 - nc1;
    MgFq4TailPair gt = {.n_out = 0, .cols = cols, .n = n, .act = act, .st = f->st};
    if (gr0)
    {
      gt.w_tail[gt.n_out] = (Fq4Mat){(uint8_t *)fw0->w + fq4_mat_bytes(fw0->base, nc0, cols), fw0->base};
      gt.outs[gt.n_out] = (Fq4Out){&gt.w_tail[gt.n_out], gr0, y0 + nc0, r0};
      gt.n_out++;
    }
    if (gr1)
    {
      gt.w_tail[gt.n_out] = (Fq4Mat){(uint8_t *)fw1->w + fq4_mat_bytes(fw1->base, nc1, cols), fw1->base};
      gt.outs[gt.n_out] = (Fq4Out){&gt.w_tail[gt.n_out], gr1, y1 + nc1, r1};
      gt.n_out++;
    }
    char nerr[OSMOS_ERR] = "";
    return npu_dense_pair(f->npu, ty0, fw0->w, r0, y0, r0, f->max_tokens, ty1, fw1->w, r1, y1, r1, f->max_tokens, cols,
                          x, cols, NULL, n, f->st, gt.n_out ? mg_fq4_tail_pair_fn : NULL, gt.n_out ? &gt : NULL, nerr);
  }
  const bool t0_npu = f->npu && x && npu_dense_takes(f->npu, ty0, r0, cols, r0);
  const bool t1_npu = f->npu && x && npu_dense_takes(f->npu, ty1, r1, cols, r1);
  if (t0_npu || t1_npu)
    return mg_fq4_split_one(f, fw0, r0, cols, x, act, n, y0) && mg_fq4_split_one(f, fw1, r1, cols, x, act, n, y1);
  const Fq4Out outs[2] = {{fw0, r0, y0, r0}, {fw1, r1, y1, r1}};
  return fq4_mat_multi(outs, 2, cols, act, n, f->st);
}

bool mg_mat_fq4_or_fb(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x,
                      const Fq4Act *act, const W4a4Act *w4, uint32_t n, float *y, bool read, bool *x16_ready)
{
  const void *mw = mg_w4a4(f, t);
  if (mw && w4 && w4->q)
    return w4a4_mat(mw, rows, cols, w4, n, y, rows, f->st);
  const Fq4Mat *fw = mg_fq4(f, t);
  if (fw && act && act->q)
    return read && f->npu ? mg_fq4_split_one(f, fw, rows, cols, x, act, n, y)
                          : fq4_mat(fw, rows, cols, act, n, y, rows, f->st);
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = false,
                       .prefer_mm_tile = true,
                       .npu = read ? f->npu : NULL,
                       .npu_y_rows = f->max_tokens};
  return gpu_mat_on(&c, mg_type(f, t), false, mg_dev(f, t), rows, cols, x, cols, n, y, rows, true, x16_ready);
}

bool mg_mat_pair_or_fb(MgForward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                       float *y1, uint32_t cols, const float *x, const Fq4Act *act, const W4a4Act *w4, uint32_t n,
                       bool read, bool *x16_ready)
{
  const Fq4Mat *fw0 = (act && act->q) ? mg_fq4(f, t0) : NULL;
  const Fq4Mat *fw1 = (act && act->q) ? mg_fq4(f, t1) : NULL;
  if (read && f->npu && fw0 && fw1)
    return mg_fq4_split_pair(f, fw0, r0, y0, fw1, r1, y1, cols, x, act, n);
  const bool p0 = (mg_w4a4(f, t0) && w4 && w4->q) || fw0 != NULL;
  const bool p1 = (mg_w4a4(f, t1) && w4 && w4->q) || fw1 != NULL;
  if (p0 || p1)
    return mg_mat_fq4_or_fb(f, t0, r0, cols, x, act, w4, n, y0, read, x16_ready) &&
           mg_mat_fq4_or_fb(f, t1, r1, cols, x, act, w4, n, y1, read, x16_ready);
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = false,
                       .prefer_mm_tile = true,
                       .npu = read ? f->npu : NULL,
                       .npu_y_rows = f->max_tokens};
  return gpu_mat_pair(&c, mg_type(f, t0), false, mg_dev(f, t0), r0, y0, r0, mg_type(f, t1), false, mg_dev(f, t1), r1,
                      y1, r1, cols, x, cols, n, true, x16_ready);
}

bool mg_seen(MgForward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain(f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

bool mg_adapt(MgForward *f, OsmosAdapterSite site, int layer, float *y, uint32_t n)
{
  return osmos_adapter_gpu_apply(&f->ad, site, layer, y, n, (uint32_t)f->w->geo.n_embd, f->st);
}
