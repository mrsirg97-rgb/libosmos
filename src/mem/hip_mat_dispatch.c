/* osmos/gpu/mat_dispatch.h: shared dense single and paired matrix projection dispatch,
   with optional XDNA 2 NpuDense column-split overlap on prompt reads (read == true). */
#include <stddef.h>

#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
#include "osmos/npu/npu_dense.h"

bool gpu_mat_mm_ok(const GpuMatCtx *c, uint32_t type, uint32_t rows, uint32_t cols)
{
  return (mm_known(type) || (c->allow_bf16_mm && type == QTYPE_BF16)) && mm_fits(type, rows, cols);
}

static uint32_t mm_type(const GpuMatCtx *c, uint32_t type)
{
  return c->bf16_split && type == QTYPE_BF16 ? MM_BF16_SPLIT : type;
}

static bool w_row_offset(uint32_t type, uint32_t nc, uint32_t cols, uint64_t *off_out)
{
  if (type == QUANT_Q5_KR)
  {
    *off_out = QUANT_Q5_KR_BYTES(nc, cols);
    return true;
  }
  if (type == QUANT_BF16R || type == MM_BF16_SPLIT)
  {
    *off_out = (uint64_t)nc * cols * 2u;
    return true;
  }
  const QTypeInfo *qi = qtype_info(type);
  if (!qi || !qi->values || (cols % (uint32_t)qi->values) != 0u)
    return false;
  *off_out = (uint64_t)nc * ((uint64_t)(cols / (uint32_t)qi->values) * (uint64_t)qi->bytes);
  return true;
}

typedef struct GpuTailOne
{
  const GpuMatCtx *c;
  uint32_t type, gpu_r, cols, xs, n, ys;
  const void *w_tail;
  const float *x;
  float *y_tail;
  bool use_x16;
} GpuTailOne;

static bool gpu_tail_one_fn(void *ctx)
{
  const GpuTailOne *t = (const GpuTailOne *)ctx;
  if (!t->gpu_r)
    return true;
  if (t->use_x16 && gpu_mat_mm_ok(t->c, t->type, t->gpu_r, t->cols))
    return mm_tokens_x16(mm_type(t->c, t->type), t->w_tail, t->gpu_r, t->y_tail, t->ys, NULL, 0, NULL, 0, t->cols,
                         t->c->x16, t->n, t->c->stream);
  if (gpu_mat_mm_ok(t->c, t->type, t->gpu_r, t->cols))
    return mm_tokens(mm_type(t->c, t->type), t->w_tail, t->gpu_r, t->y_tail, t->ys, NULL, 0, NULL, 0, t->cols, t->x,
                     t->xs, t->n, t->c->x16, t->c->overflow, false, t->c->stream);
  return mv_strided(t->type, t->w_tail, t->gpu_r, t->cols, t->x, t->xs, t->n, t->y_tail, t->ys, t->c->stream);
}

typedef struct GpuTailPair
{
  const GpuMatCtx *c;
  uint32_t ty0, gpu_r0, ys0;
  const void *w0_tail;
  float *y0_tail;
  uint32_t ty1, gpu_r1, ys1;
  const void *w1_tail;
  float *y1_tail;
  uint32_t cols, xs, n;
  const float *x;
  bool use_x16;
} GpuTailPair;

static bool gpu_tail_pair_fn(void *ctx)
{
  const GpuTailPair *t = (const GpuTailPair *)ctx;
  if (!t->gpu_r0 && !t->gpu_r1)
    return true;
  if (t->gpu_r0 && t->gpu_r1 && t->ty0 == t->ty1 && gpu_mat_mm_ok(t->c, t->ty0, t->gpu_r0, t->cols) &&
      gpu_mat_mm_ok(t->c, t->ty1, t->gpu_r1, t->cols))
  {
    if (t->use_x16)
      return mm_tokens_x16(mm_type(t->c, t->ty0), t->w0_tail, t->gpu_r0, t->y0_tail, t->ys0, t->w1_tail, t->gpu_r1,
                           t->y1_tail, t->ys1, t->cols, t->c->x16, t->n, t->c->stream);
    return mm_tokens(mm_type(t->c, t->ty0), t->w0_tail, t->gpu_r0, t->y0_tail, t->ys0, t->w1_tail, t->gpu_r1,
                     t->y1_tail, t->ys1, t->cols, t->x, t->xs, t->n, t->c->x16, t->c->overflow, false, t->c->stream);
  }
  const GpuTailOne t0 = {t->c, t->ty0, t->gpu_r0, t->cols, t->xs, t->n, t->ys0, t->w0_tail, t->x, t->y0_tail,
                         t->use_x16};
  const GpuTailOne t1 = {t->c, t->ty1, t->gpu_r1, t->cols, t->xs, t->n, t->ys1, t->w1_tail, t->x, t->y1_tail,
                         t->use_x16};
  return gpu_tail_one_fn((void *)&t0) && gpu_tail_one_fn((void *)&t1);
}

bool gpu_mat_one(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read)
{
  if (is_w4)
  {
    W4a4Act act = c->w4_act;
    act.cols = cols;
    return w4a4_quant_x(x, xs, n, cols, &act, c->stream) && w4a4_mat(w, rows, cols, &act, n, y, ys, c->stream);
  }
  if (read && c->npu && npu_dense_takes(c->npu, type, rows, cols, ys))
  {
    bool ready = false;
    return gpu_mat_on(c, type, false, w, rows, cols, x, xs, n, y, ys, true, &ready);
  }
  if (read && gpu_mat_mm_ok(c, type, rows, cols))
    return mm_tokens(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  return mv_strided(type, w, rows, cols, x, xs, n, y, ys, c->stream);
}

bool gpu_mat_on(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read, bool *ready)
{
  if (!is_w4 && read && c->npu && npu_dense_takes(c->npu, type, rows, cols, ys))
  {
    const uint32_t nc = npu_dense_cols(rows, npu_dense_share(c->npu));
    const uint32_t gpu_r = rows - nc;
    uint64_t w_off = 0;
    if (gpu_r && !w_row_offset(type, nc, cols, &w_off))
      return false;
    bool use_x16 = false;
    if (ready && *ready && c->x16 && n <= c->x16_tokens)
      use_x16 = true;
    else if (gpu_r && c->x16 && n <= c->x16_tokens && x)
    {
      if (!mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream))
        return false;
      use_x16 = true;
      if (ready)
        *ready = true;
    }
    GpuTailOne gt = {c, type, gpu_r, cols, xs, n, ys, (const uint8_t *)w + w_off, x, y + nc, use_x16};
    char nerr[OSMOS_ERR] = "";
    return npu_dense_mat(c->npu, type, w, rows, cols, x, xs, use_x16 ? c->x16 : NULL, n, y, ys, c->npu_y_rows,
                         c->stream, gpu_r ? gpu_tail_one_fn : NULL, gpu_r ? &gt : NULL, nerr);
  }
  if (is_w4 || !read || !gpu_mat_mm_ok(c, type, rows, cols))
    return gpu_mat_one(c, type, is_w4, w, rows, cols, x, xs, n, y, ys, read);
  if (ready && *ready && (c->prefer_mm_tile || n <= c->x16_tokens))
  {
    const bool ok = mm_tokens_x16(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, c->x16, n, c->stream);
    if (!c->prefer_mm_tile)
      *ready = ok;
    return ok;
  }
  if ((!c->prefer_mm_tile && n <= c->x16_tokens) || (c->prefer_mm_tile && n > MM_MAX_TOKENS && n <= c->x16_tokens))
  {
    const bool ok = mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream) &&
                    mm_tokens_x16(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, c->x16, n, c->stream);
    if (ready)
      *ready = ok;
    return ok;
  }
  const bool ok =
      mm_tokens(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  if (ready)
    *ready = c->prefer_mm_tile ? (ok && n <= MM_MAX_TOKENS) : false;
  return ok;
}

bool gpu_mat_pair(const GpuMatCtx *c, uint32_t ty0, bool w4_0, const void *w0, uint32_t r0, float *y0, uint32_t ys0,
                  uint32_t ty1, bool w4_1, const void *w1, uint32_t r1, float *y1, uint32_t ys1, uint32_t cols,
                  const float *x, uint32_t xs, uint32_t n, bool read, bool *ready)
{
  if (w4_0 && w1 && w4_1)
  {
    W4a4Act act = c->w4_act;
    act.cols = cols;
    const W4a4Out outs[2] = {{w0, r0, y0, ys0}, {w1, r1, y1, ys1}};
    return w4a4_quant_x(x, xs, n, cols, &act, c->stream) && w4a4_mat_multi(outs, 2, cols, &act, n, c->stream);
  }
  if (w1 && read && !w4_0 && !w4_1 && c->npu && npu_dense_takes(c->npu, ty0, r0, cols, ys0) &&
      npu_dense_takes(c->npu, ty1, r1, cols, ys1))
  {
    const float sh = npu_dense_share(c->npu);
    const uint32_t nc0 = npu_dense_cols(r0, sh), nc1 = npu_dense_cols(r1, sh);
    const uint32_t gpu_r0 = r0 - nc0, gpu_r1 = r1 - nc1;
    uint64_t off0 = 0, off1 = 0;
    if ((gpu_r0 && !w_row_offset(ty0, nc0, cols, &off0)) || (gpu_r1 && !w_row_offset(ty1, nc1, cols, &off1)))
      return false;
    const bool any_gpu = gpu_r0 > 0 || gpu_r1 > 0;
    bool use_x16 = false;
    if (ready && *ready && c->x16 && n <= c->x16_tokens)
      use_x16 = true;
    else if (any_gpu && c->x16 && n <= c->x16_tokens && x)
    {
      if (!mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream))
        return false;
      use_x16 = true;
      if (ready)
        *ready = true;
    }
    GpuTailPair gt = {c,
                      ty0,
                      gpu_r0,
                      ys0,
                      (const uint8_t *)w0 + off0,
                      y0 + nc0,
                      ty1,
                      gpu_r1,
                      ys1,
                      (const uint8_t *)w1 + off1,
                      y1 + nc1,
                      cols,
                      xs,
                      n,
                      x,
                      use_x16};
    char nerr[OSMOS_ERR] = "";
    return npu_dense_pair(c->npu, ty0, w0, r0, y0, ys0, c->npu_y_rows, ty1, w1, r1, y1, ys1, c->npu_y_rows, cols, x, xs,
                          use_x16 ? c->x16 : NULL, n, c->stream, any_gpu ? gpu_tail_pair_fn : NULL,
                          any_gpu ? &gt : NULL, nerr);
  }
  const bool any_npu = read && !w4_0 && !w4_1 && c->npu &&
                       (npu_dense_takes(c->npu, ty0, r0, cols, ys0) ||
                        (w1 && npu_dense_takes(c->npu, ty1, r1, cols, ys1)));
  const bool both = w1 && read && !w4_0 && !w4_1 && !any_npu && ty1 == ty0 && gpu_mat_mm_ok(c, ty0, r0, cols) &&
                    gpu_mat_mm_ok(c, ty1, r1, cols);
  if (!both)
    return gpu_mat_on(c, ty0, w4_0, w0, r0, cols, x, xs, n, y0, ys0, read, ready) &&
           (!w1 || gpu_mat_on(c, ty1, w4_1, w1, r1, cols, x, xs, n, y1, ys1, read, ready));
  if (ready && *ready && (c->prefer_mm_tile || n <= c->x16_tokens))
  {
    const bool ok = mm_tokens_x16(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, c->x16, n, c->stream);
    if (!c->prefer_mm_tile)
      *ready = ok;
    return ok;
  }
  if ((!c->prefer_mm_tile && n <= c->x16_tokens) || (c->prefer_mm_tile && n > MM_MAX_TOKENS && n <= c->x16_tokens))
  {
    const bool ok = mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream) &&
                    mm_tokens_x16(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, c->x16, n, c->stream);
    if (ready)
      *ready = ok;
    return ok;
  }
  const bool ok =
      mm_tokens(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  if (ready)
    *ready = c->prefer_mm_tile ? (ok && n <= MM_MAX_TOKENS) : false;
  return ok;
}
