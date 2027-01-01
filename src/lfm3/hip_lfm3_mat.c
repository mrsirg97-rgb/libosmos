/* LFM3 matrix, FFN, and universal XDNA 2 NpuDense dispatch helpers (lfm3_impl.h) */
#include <stdio.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"

static GpuMatCtx lfm3_mat_ctx(Lfm3Forward *f, bool read)
{
  return (GpuMatCtx){
      .stream = f->st,
      .x16 = f->x16,
      .overflow = f->overflow,
      .x16_tokens = f->x16_rows,
      .allow_bf16_mm = f->bf16_mm,
      .bf16_split = false,
      .prefer_mm_tile = false,
      .npu = read ? f->npu : NULL,
      .npu_y_rows = f->max_tokens,
  };
}

bool lfm3_mm_takes(const Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  const uint32_t ty = t ? lfm3_type(f, t) : 0u;
  return t && lfm3_dev(f, t) && (mm_known(ty) || (ty == QTYPE_BF16 && f->bf16_mm)) && mm_fits(ty, rows, cols);
}

void lfm3_op_w4a4(const Lfm3Forward *f, int l, bool *all_w4, bool *any_w4)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  if (g->kind[l] == LFM3_CONV)
  {
    const bool w = lfm3_w4a4(f, L->in_proj) != NULL;
    *all_w4 = w, *any_w4 = w;
    return;
  }
  const bool wq = lfm3_w4a4(f, L->q) != NULL, wk = lfm3_w4a4(f, L->k) != NULL;
  const bool wv = lfm3_w4a4(f, L->v) != NULL, wg = lfm3_w4a4(f, L->gate) != NULL;
  *all_w4 = wq && wk && wv && wg;
  *any_w4 = wq || wk || wv || wg;
}

bool lfm3_op_takes(const Lfm3Forward *f, int l, uint32_t D)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  if (g->kind[l] == LFM3_CONV)
    return lfm3_mm_takes(f, L->in_proj, 3 * D, D);
  const uint32_t H = (uint32_t)g->n_heads, q = H * (uint32_t)g->head_dim;
  const uint32_t kv = (uint32_t)g->n_kv_heads * (uint32_t)g->head_dim;
  return lfm3_mm_takes(f, L->q, q, D) && lfm3_mm_takes(f, L->k, kv, D) && lfm3_mm_takes(f, L->v, kv, D) &&
         lfm3_mm_takes(f, L->gate, H, D);
}

bool lfm3_mat(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
              bool read)
{
  const GpuMatCtx c = lfm3_mat_ctx(f, read);
  return gpu_mat_one(&c, lfm3_type(f, t), false, lfm3_dev(f, t), rows, cols, x, cols, n, y, rows, read);
}

bool lfm3_x16_once(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   bool read)
{
  return read && lfm3_mm_takes(f, t, rows, cols) && n <= f->x16_rows &&
         mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st);
}

bool lfm3_mat16(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
                bool read, bool have16)
{
  const GpuMatCtx c = lfm3_mat_ctx(f, read);
  bool ready = have16;
  return gpu_mat_on(&c, lfm3_type(f, t), false, lfm3_dev(f, t), rows, cols, x, cols, n, y, rows, read, &ready);
}

bool lfm3_mat2_16(Lfm3Forward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                  float *y1, uint32_t cols, const float *x, uint32_t n, bool read, bool have16)
{
  const GpuMatCtx c = lfm3_mat_ctx(f, read);
  bool ready = have16;
  return gpu_mat_pair(&c, lfm3_type(f, t0), false, lfm3_dev(f, t0), r0, y0, r0, lfm3_type(f, t1), false,
                      lfm3_dev(f, t1), r1, y1, r1, cols, x, cols, n, read, &ready);
}

bool lfm3_ffn_in(Lfm3Forward *f, const Lfm3Layer *L, uint32_t ff, uint32_t D, uint32_t n, float *ga, float *up,
                 bool read, bool have16, char *err)
{
  const bool ok = lfm3_mat2_16(f, L->ffn_gate, ff, ga, L->ffn_up, ff, up, D, f->xn, n, read, have16);
  if (!ok && f->npu && npu_dense_err(f->npu)[0])
    osmos_fail(err, "lfm3: %s", npu_dense_err(f->npu));
  return ok;
}
