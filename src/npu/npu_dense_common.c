/* Host-side pure C utilities for universal XDNA 2 dense GEMM (include/osmos/npu/npu_dense.h).
   Compiled into libosmos.a with zero HIP or XRT dependencies. */
#include <stdio.h>
#include <sys/stat.h>

#include "osmos/npu/npu_dense.h"

static bool reg_nonempty(const char *path)
{
  struct stat st;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

bool npu_dense_has_kernel(const char *dir)
{
  if (!dir || !dir[0])
    return false;
  char path[1024];
  int n = snprintf(path, sizeof path, "%s/atb-bfp16/final.xclbin", dir);
  if (n > 0 && (size_t)n < sizeof path && reg_nonempty(path))
    return true;
  n = snprintf(path, sizeof path, "%s/final.xclbin", dir);
  return n > 0 && (size_t)n < sizeof path && reg_nonempty(path);
}
