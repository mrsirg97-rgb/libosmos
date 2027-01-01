/* Fail-closed stub for NpuDense when built without XRT (NPU=0 or CUDA build). */
#include "osmos/npu/npu_dense.h"

bool npu_dense_built(void) { return false; }

NpuDense *npu_dense_create(struct OsmosLedger *ledger, const char *dir, uint32_t max_tokens, uint32_t max_k,
                           uint64_t max_w_elems, uint32_t max_n_npu, float share, char err[OSMOS_ERR])
{
  (void)ledger, (void)dir, (void)max_tokens, (void)max_k, (void)max_w_elems, (void)max_n_npu, (void)share;
  osmos_fail(err, "npu_dense: this binary was built without NPU support (rebuild with NPU=1)");
  return NULL;
}

void npu_dense_destroy(NpuDense *d) { (void)d; }
float npu_dense_share(const NpuDense *d) { return (void)d, 0.0f; }
uint64_t npu_dense_bytes(const NpuDense *d) { return (void)d, 0u; }
NpuDenseStats npu_dense_stats(const NpuDense *d) { return (void)d, (NpuDenseStats){0}; }
const char *npu_dense_err(const NpuDense *d) { return (void)d, "npu_dense: built without NPU=1"; }

bool npu_dense_register(NpuDense *d, void *dev, uint64_t bytes, char err[OSMOS_ERR])
{
  (void)d, (void)dev, (void)bytes;
  return osmos_fail(err, "npu_dense: built without NPU=1");
}

bool npu_dense_takes(const NpuDense *d, uint32_t type, uint32_t rows, uint32_t cols, uint32_t ys)
{
  (void)d, (void)type, (void)rows, (void)cols, (void)ys;
  return false;
}

bool npu_dense_mat(NpuDense *d, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, const void *x16, uint32_t n, float *y, uint32_t ys, uint32_t y_cap_rows,
                   void *stream, NpuDenseGpuFn gpu_fn, void *gpu_ctx, char err[OSMOS_ERR])
{
  (void)d, (void)type, (void)w, (void)rows, (void)cols, (void)x, (void)xs, (void)x16, (void)n, (void)y, (void)ys,
      (void)y_cap_rows, (void)stream, (void)gpu_fn, (void)gpu_ctx;
  return osmos_fail(err, "npu_dense: built without NPU=1");
}

bool npu_dense_pair(NpuDense *d, uint32_t type0, const void *w0, uint32_t r0, float *y0, uint32_t ys0, uint32_t cap0,
                    uint32_t type1, const void *w1, uint32_t r1, float *y1, uint32_t ys1, uint32_t cap1, uint32_t cols,
                    const float *x, uint32_t xs, const void *x16, uint32_t n, void *stream, NpuDenseGpuFn gpu_fn,
                    void *gpu_ctx, char err[OSMOS_ERR])
{
  (void)d, (void)type0, (void)w0, (void)r0, (void)y0, (void)ys0, (void)cap0, (void)type1, (void)w1, (void)r1, (void)y1,
      (void)ys1, (void)cap1, (void)cols, (void)x, (void)xs, (void)x16, (void)n, (void)stream, (void)gpu_fn,
      (void)gpu_ctx;
  return osmos_fail(err, "npu_dense: built without NPU=1");
}
