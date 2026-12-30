#include "ds4_impl.h"

/* a weight's product by its type alone: mm for the quantized types (mm_tokens: MM_MAX_TOKENS a launch through the one
   x16, each token's sums its own), the matvec for the rest (past MV_MAX_TOKENS its wide tiles: n-invariant) */
bool fwd_mat(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
             uint32_t n, float *y, uint32_t ys)
{
  return fwd_mat_ready(f, t, w, rows, cols, x, xs, n, y, ys, false);
}

static W4a4Act w4_act_for(const Forward *f, uint32_t cols, void *stream)
{
  if (stream)
    return (W4a4Act){f->w4_s2_q, f->w4_s2_sx, cols, 2u};
  return (W4a4Act){f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
}

/* two matrices of one type on the same x (the shared expert's gate and up; q_a and kv): the x16 once and both in one
   launch (mm_run2: each the bits of fwd_mat alone); a type without mm, or two types, as fwd_mat each */
bool fwd_mat2_on(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
                 const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, bool ready, void *stream)
{
  const uint32_t ty0 = fwd_type(f, t0), ty1 = fwd_type(f, t1);
  if (ty0 == DS4_TYPE_W4A4 && ty1 == DS4_TYPE_W4A4)
  {
    const W4a4Act act = w4_act_for(f, cols, stream);
    const W4a4Out outs[2] = {{w0, rows0, y0, ys0}, {w1, rows1, y1, ys1}};
    return w4a4_quant_x(x, xs, n, cols, &act, stream) && w4a4_mat_multi(outs, 2, cols, &act, n, stream);
  }
  const bool m0 = fwd_mm_takes(ty0, rows0, cols), m1 = fwd_mm_takes(ty1, rows1, cols);
  if (m0 && m1 && ty0 == ty1)
    return mm_tokens(ty0, w0, rows0, y0, ys0, w1, rows1, y1, ys1, cols, x, xs, n, f->b.x16, f->ovf_dev, ready, stream);
  return fwd_mat_ready_on(f, t0, w0, rows0, cols, x, xs, n, y0, ys0, m0 && ready, stream) &&
         fwd_mat_ready_on(f, t1, w1, rows1, cols, x, xs, n, y1, ys1, m1 && ready && (!m0 || n <= MM_MAX_TOKENS),
                          stream);
}

bool fwd_mat2(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
              const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
              const float *x, uint32_t xs, uint32_t n, bool ready)
{
  return fwd_mat2_on(f, t0, w0, rows0, y0, ys0, t1, w1, rows1, y1, ys1, cols, x, xs, n, ready, NULL);
}

/* fwd_mat on an x whose x16 may be in f->b.x16 already (`ready`: an op wrote it beside x - ops_*_x16): the conversion
   skipped within one x16's tokens */
bool fwd_mat_ready_on(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                      uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready, void *stream)
{
  const uint32_t type = fwd_type(f, t);
  if (type == DS4_TYPE_W4A4)
  {
    const W4a4Act act = w4_act_for(f, cols, stream);
    return w4a4_quant_x(x, xs, n, cols, &act, stream) && w4a4_mat(w, rows, cols, &act, n, y, ys, stream);
  }
  if (!fwd_mm_takes(type, rows, cols))
    return mv_strided(type, w, rows, cols, x, xs, n, y, ys, stream);
  return mm_tokens(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->b.x16, f->ovf_dev, ready, stream);
}

bool fwd_mat_ready(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready)
{
  return fwd_mat_ready_on(f, t, w, rows, cols, x, xs, n, y, ys, ready, NULL);
}

/* Batch same-type projections sharing one input x: mm-eligible groups of >= 3 at n <= MM_BATCH_TOKENS run in one
   mm_batch launch (pairs use mm_run2 via mm_tokens), W4A4 groups share one w4a4_quant_x + w4a4_mat_multi, and non-mm
   same-type groups (e.g. BF16 comp_kv + comp_gate + ix_proj) merge into one mv_slabs launch at n <= MV_MAX_TOKENS. */
bool fwd_mat_group(Forward *f, const Ds4MatSpec *specs, uint32_t count, uint32_t cols, const float *x, uint32_t xs,
                   uint32_t n, bool ready)
{
  if (!f || !specs || !count || count > MM_BATCH_MAX || !x || !n)
    return false;
  uint32_t types[MM_BATCH_MAX];
  bool is_mm[MM_BATCH_MAX];
  bool done[MM_BATCH_MAX] = {false};
  for (uint32_t i = 0; i < count; i++)
  {
    types[i] = fwd_type(f, specs[i].t);
    is_mm[i] = types[i] != DS4_TYPE_W4A4 && fwd_mm_takes(types[i], specs[i].rows, cols);
  }
  bool x16_ready = ready && n <= MM_MAX_TOKENS;
  for (uint32_t i = 0; i < count; i++)
  {
    if (done[i])
      continue;
    uint32_t idx[MM_BATCH_MAX];
    uint32_t m = 0;
    const uint32_t ty = types[i];
    const bool mm_ok = is_mm[i];
    for (uint32_t j = i; j < count; j++)
      if (!done[j] && types[j] == ty && is_mm[j] == mm_ok)
        done[j] = true, idx[m++] = j;
    if (ty == DS4_TYPE_W4A4)
    {
      const W4a4Act act = w4_act_for(f, cols, NULL);
      if (!w4a4_quant_x(x, xs, n, cols, &act, NULL))
        return false;
      for (uint32_t k0 = 0; k0 < m; k0 += W4A4_JOINT_MAX)
      {
        const uint32_t g = m - k0 < W4A4_JOINT_MAX ? m - k0 : W4A4_JOINT_MAX;
        W4a4Out outs[W4A4_JOINT_MAX];
        for (uint32_t j = 0; j < g; j++)
        {
          const Ds4MatSpec *s = &specs[idx[k0 + j]];
          outs[j] = (W4a4Out){s->w, s->rows, s->y, s->ys};
        }
        if (!(g == 1u ? w4a4_mat(outs[0].w, outs[0].rows, cols, &act, n, outs[0].y, outs[0].ys, NULL)
                      : w4a4_mat_multi(outs, g, cols, &act, n, NULL)))
          return false;
      }
      continue;
    }
    if (mm_ok)
    {
      if (m >= 3u && n <= MM_BATCH_TOKENS)
      {
        if (!x16_ready)
        {
          if (!mm_x16(x, xs, n, cols, f->b.x16, f->ovf_dev, NULL))
            return false;
          x16_ready = true;
        }
        MmPart parts[MM_BATCH_MAX];
        for (uint32_t k = 0; k < m; k++)
        {
          const Ds4MatSpec *s = &specs[idx[k]];
          parts[k] = (MmPart){s->w, s->rows, f->b.x16, s->y, s->ys};
        }
        if (!mm_batch(ty, cols, parts, m, n, NULL))
          return false;
      }
      else
      {
        for (uint32_t k = 0; k < m; k += 2u)
        {
          const Ds4MatSpec *s0 = &specs[idx[k]];
          const Ds4MatSpec *s1 = (k + 1u < m) ? &specs[idx[k + 1u]] : NULL;
          if (!mm_tokens(ty, s0->w, s0->rows, s0->y, s0->ys, s1 ? s1->w : NULL, s1 ? s1->rows : 0u,
                         s1 ? s1->y : NULL, s1 ? s1->ys : 0u, cols, x, xs, n, f->b.x16, f->ovf_dev, x16_ready, NULL))
            return false;
          if (n <= MM_MAX_TOKENS)
            x16_ready = true;
        }
      }
      continue;
    }
    /* Non-mm same-type group (e.g. BF16 comp_kv + comp_gate + ix_proj): merge via mv_slabs when n <= MV_MAX_TOKENS */
    if (m >= 2u && n <= MV_MAX_TOKENS && m <= MV_SLABS_MAX)
    {
      MvOut outs[MV_SLABS_MAX];
      MvSlab slabs[MV_SLABS_MAX];
      for (uint32_t k = 0; k < m; k++)
      {
        const Ds4MatSpec *s = &specs[idx[k]];
        outs[k] = (MvOut){s->y, s->rows, s->ys};
        slabs[k] = (MvSlab){ty, cols, s->w, x, xs, 1u, &outs[k]};
      }
      if (mv_slabs_ok(slabs, m, n))
      {
        if (!mv_slabs(slabs, m, n, NULL))
          return false;
        continue;
      }
    }
    for (uint32_t k = 0; k < m; k++)
    {
      const Ds4MatSpec *s = &specs[idx[k]];
      if (!mv_strided(ty, s->w, s->rows, cols, x, xs, n, s->y, s->ys, NULL))
        return false;
    }
  }
  return true;
}
