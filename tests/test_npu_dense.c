/* Host unit tests for universal XDNA 2 dense GEMM contracts (include/osmos/npu/npu_dense.h).
   Verifies share bounds, deterministic static column partitioning, identity tagging, and kernel dir probing. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "osmos/gpu/quant.h"
#include "osmos/npu/npu_dense.h"
#include "osmos/run/engine.h"

_Static_assert(NPU_DENSE_M_WAVE == 512u, "M wave is 4x128");
_Static_assert(NPU_DENSE_N_WAVE == 1024u, "N wave is 8x128");
_Static_assert(NPU_DENSE_K_STEP == 64u, "K step is 64");

static void test_share_validation(void)
{
  assert(OSMOS_NPU_SHARE_DENSE == NPU_DENSE_DEFAULT_SHARE);
  assert(!npu_dense_share_ok(0.0f));
  assert(!npu_dense_share_ok(-0.0f));
  assert(!npu_dense_share_ok(-0.1f));
  assert(!npu_dense_share_ok(-1.0f));
  assert(!npu_dense_share_ok(1.0001f));
  assert(!npu_dense_share_ok(2.0f));
  assert(!npu_dense_share_ok(NAN));
  assert(!npu_dense_share_ok(INFINITY));
  assert(!npu_dense_share_ok(-INFINITY));

  assert(npu_dense_share_ok(1e-6f));
  assert(npu_dense_share_ok(0.06f));
  assert(npu_dense_share_ok(0.40f));
  assert(npu_dense_share_ok(0.50f));
  assert(npu_dense_share_ok(0.999999f));
  assert(npu_dense_share_ok(1.0f));
}

static void test_column_partition(void)
{
  /* Invalid shares or narrow matrices (< NPU_DENSE_N_WAVE) yield 0 */
  assert(npu_dense_cols(0, 0.5f) == 0);
  assert(npu_dense_cols(512, 1.0f) == 0);
  assert(npu_dense_cols(1023, 1.0f) == 0);
  assert(npu_dense_cols(4096, 0.0f) == 0);
  assert(npu_dense_cols(4096, -0.5f) == 0);
  assert(npu_dense_cols(4096, 1.1f) == 0);
  assert(npu_dense_cols(4096, NAN) == 0);

  /* Exact expected floor partitions (nc / rows <= share) for real model projection widths */
  /* osmos1.7b */
  assert(npu_dense_cols(2048, 0.40f) == 0);
  assert(npu_dense_cols(2048, 0.50f) == 1024);
  assert(npu_dense_cols(2048, 1.00f) == 2048);
  assert(npu_dense_cols(6144, 0.40f) == 2048);
  assert(npu_dense_cols(6144, 1.00f) == 6144);
  assert(npu_dense_cols(7680, 0.40f) == 3072);
  assert(npu_dense_cols(7680, 1.00f) == 7168);

  /* Muse-Glimmer-1.5 */
  assert(npu_dense_cols(6656, 0.50f) == 3072);
  assert(npu_dense_cols(6656, 1.00f) == 6144);
  assert(npu_dense_cols(18432, 0.40f) == 7168);
  assert(npu_dense_cols(19968, 0.50f) == 9216);
  assert(npu_dense_cols(19968, 1.00f) == 19456);

  /* NemoChonk-Nano 95B */
  assert(npu_dense_cols(4096, 0.40f) == 1024);
  assert(npu_dense_cols(4096, 0.50f) == 2048);
  assert(npu_dense_cols(4096, 1.00f) == 4096);
  assert(npu_dense_cols(16384, 0.50f) == 8192);
  assert(npu_dense_cols(16384, 1.00f) == 16384);

  /* Vision mmproj (Pixtral / Qwen3-VL / Muse) */
  assert(npu_dense_cols(1152, 0.50f) == 0);
  assert(npu_dense_cols(1152, 1.00f) == 1024);
  assert(npu_dense_cols(3456, 0.50f) == 1024);
  assert(npu_dense_cols(4304, 1.00f) == 4096);

  /* Floor boundary edge cases */
  assert(npu_dense_cols(1024, 0.01f) == 0);
  assert(npu_dense_cols(1024, 0.99f) == 0);
  assert(npu_dense_cols(1024, 1.00f) == 1024);

  /* Invariants across sweep: always multiple of 1024, <= rows, monotonic in share */
  const uint32_t widths[] = {1024, 1152, 2048, 3072, 4096, 6144, 6656, 7680, 16384, 19968, 32768};
  for (size_t wi = 0; wi < sizeof widths / sizeof *widths; wi++)
  {
    uint32_t prev = 0;
    for (int pct = 1; pct <= 100; pct++)
    {
      const float sh = (float)pct / 100.0f;
      const uint32_t c = npu_dense_cols(widths[wi], sh);
      assert((c % NPU_DENSE_N_WAVE) == 0);
      assert(c <= widths[wi]);
      assert(c >= prev);
      prev = c;
    }
    assert(prev == (widths[wi] / NPU_DENSE_N_WAVE) * NPU_DENSE_N_WAVE);
  }
}

static void test_identity_tag(void)
{
  const uint64_t t40 = npu_dense_identity_tag(0.40f);
  const uint64_t t50 = npu_dense_identity_tag(0.50f);
  const uint64_t t100 = npu_dense_identity_tag(1.00f);
  const uint64_t tbad0 = npu_dense_identity_tag(0.0f);
  const uint64_t tbadn = npu_dense_identity_tag(NAN);

  assert((t40 >> 32) == NPU_DENSE_ABI);
  assert((t50 >> 32) == NPU_DENSE_ABI);
  assert((t100 >> 32) == NPU_DENSE_ABI);
  assert(t40 != t50 && t50 != t100 && t40 != t100);
  assert(tbad0 == ((uint64_t)NPU_DENSE_ABI << 32));
  assert(tbadn == tbad0);
}

static void test_kernel_dir_probe(void)
{
  assert(!npu_dense_has_kernel(NULL));
  assert(!npu_dense_has_kernel(""));
  assert(!npu_dense_has_kernel("/nonexistent_osmos_npu_dir_12345"));

  char tmpl[] = "/tmp/osmos_npu_dense_probe_XXXXXX";
  char *dir = mkdtemp(tmpl);
  assert(dir != NULL);
  assert(!npu_dense_has_kernel(dir));

  /* Empty subdir or empty file must return false */
  char sub[512], xcl[560];
  snprintf(sub, sizeof sub, "%s/atb-bfp16", dir);
  assert(mkdir(sub, 0700) == 0);
  assert(!npu_dense_has_kernel(dir));

  snprintf(xcl, sizeof xcl, "%s/final.xclbin", sub);
  FILE *f = fopen(xcl, "wb");
  assert(f != NULL);
  fclose(f);
  assert(!npu_dense_has_kernel(dir)); /* 0-byte file refused */

  f = fopen(xcl, "wb");
  assert(f != NULL);
  const char dummy[8] = "xclbin2";
  assert(fwrite(dummy, 1, sizeof dummy, f) == sizeof dummy);
  fclose(f);
  assert(npu_dense_has_kernel(dir)); /* <dir>/atb-bfp16/final.xclbin found */
  assert(npu_dense_has_kernel(sub)); /* <dir>/final.xclbin directly found */

  assert(unlink(xcl) == 0);
  assert(rmdir(sub) == 0);
  assert(rmdir(dir) == 0);
}

/* The widths quant_repack_bf16r makes and npu_atb_pack_w reads: a narrower rule here drops those matrices to the GPU. */
static void test_bf16r_widths(void)
{
  const uint32_t yes[] = {2048, 3072, 4096, 5120, 8192, 12288, 16384};
  const uint32_t no[] = {0, 64, 1024, 1536, 2560, 3456, 4095, 9216, 17408, 32768};
  for (size_t i = 0; i < sizeof yes / sizeof *yes; i++)
    assert(quant_bf16r_cols_ok(yes[i]));
  for (size_t i = 0; i < sizeof no / sizeof *no; i++)
    assert(!quant_bf16r_cols_ok(no[i]));
}

int main(void)
{
  test_share_validation();
  test_column_partition();
  test_bf16r_widths();
  test_identity_tag();
  test_kernel_dir_probe();
  printf("test_npu_dense: ok\n");
  return 0;
}
