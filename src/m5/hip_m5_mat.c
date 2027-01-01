/* Mistral 5 dense & paired matrix multiplications with optional XDNA 2 NpuDense overlap (m5_impl.h) */
#include "m5_impl.h"

static bool m5_in_scratch(const M5Forward *f, const void *y)
{
  const uint8_t *p = (const uint8_t *)y;
  return f->scratch && p >= f->scratch && (uint64_t)(p - f->scratch) < f->scratch_bytes;
}

static GpuMatCtx m5_mat_ctx(M5Forward *f, uint32_t cols, uint32_t n, bool use_npu)
{
  return (GpuMatCtx){.stream = f->st,
                     .x16 = f->x16,
                     .overflow = f->overflow,
                     .x16_tokens = f->x16_tokens,
                     .allow_bf16_mm = true,
                     .prefer_mm_tile = false,
                     .w4_act = {f->w4_q, f->w4_sx, cols, n},
                     .npu = use_npu ? f->npu : NULL,
                     .npu_y_rows = f->max_tokens};
}

bool m5_mat(M5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
            bool read)
{
  const bool use_npu = read && f->npu != NULL && m5_in_scratch(f, y);
  const GpuMatCtx c = m5_mat_ctx(f, cols, n, use_npu);
  const bool w4 = m5_is_w4a4(f, t);
  return gpu_mat_one(&c, w4 ? t->type : m5_type(f, t), w4, m5_dev(f, t), rows, cols, x, cols, n, y, rows, read);
}

bool m5_mat_on(M5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
               bool read, bool *ready)
{
  const bool use_npu = read && f->npu != NULL && m5_in_scratch(f, y);
  const GpuMatCtx c = m5_mat_ctx(f, cols, n, use_npu);
  const bool w4 = m5_is_w4a4(f, t);
  return gpu_mat_on(&c, w4 ? t->type : m5_type(f, t), w4, m5_dev(f, t), rows, cols, x, cols, n, y, rows, read, ready);
}

bool m5_mat_pair(M5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                 float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const bool use_npu = read && f->npu != NULL && m5_in_scratch(f, y0) && (!t1 || m5_in_scratch(f, y1));
  const GpuMatCtx c = m5_mat_ctx(f, cols, n, use_npu);
  const bool w4_0 = m5_is_w4a4(f, t0), w4_1 = t1 && m5_is_w4a4(f, t1);
  return gpu_mat_pair(&c, w4_0 ? t0->type : m5_type(f, t0), w4_0, m5_dev(f, t0), rows0, y0, rows0,
                      t1 ? (w4_1 ? t1->type : m5_type(f, t1)) : 0u, w4_1, t1 ? m5_dev(f, t1) : NULL, rows1, y1, rows1,
                      cols, x, cols, n, read, ready);
}
