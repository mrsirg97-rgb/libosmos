/* Strix Halo's PMFW version from sysfs (npu_firmware.h) */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/npu/npu_firmware.h"

#define AMD 0x1002u
#define STRIX_HALO 0x1586u

/* a sysfs file holding one hex number of 32 bits and nothing else */
static bool hex_file(const char *dir, const char *name, uint32_t *out)
{
  char path[1024], s[32];
  if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path)
    return false;
  FILE *f = fopen(path, "r");
  if (!f)
    return false;
  const bool got = fgets(s, sizeof s, f) != NULL;
  fclose(f);
  if (!got || !isxdigit((unsigned char)s[0]))
    return false;
  errno = 0;
  char *end = NULL;
  const unsigned long long v = strtoull(s, &end, 16);
  if (errno || end == s || (*end && *end != '\n') || v > UINT32_MAX)
    return false;
  return *out = (uint32_t)v, true;
}

/* the Strix Halo GPU's directory under sys_root, or false */
static bool halo_dir(const char *sys_root, char out[768])
{
  char base[512];
  if (snprintf(base, sizeof base, "%s/bus/pci/devices", sys_root) >= (int)sizeof base)
    return false;
  DIR *d = opendir(base);
  bool found = false;
  for (const struct dirent *e; d && !found && (e = readdir(d));)
  {
    uint32_t vendor = 0, device = 0;
    if (e->d_name[0] == '.' || snprintf(out, 768, "%s/%s", base, e->d_name) >= 768)
      continue;
    found = hex_file(out, "vendor", &vendor) && vendor == AMD && hex_file(out, "device", &device) && device == STRIX_HALO;
  }
  if (d)
    closedir(d);
  return found;
}

bool npu_firmware_ok(const char *sys_root, bool accept_old, char err[OSMOS_ERR])
{
  char dir[768];
  uint32_t v = 0;
  osmos_clear(err);
  if (accept_old || !halo_dir(sys_root, dir))
    return true;
  if (!hex_file(dir, "fw_version/smc_fw_version", &v))
    return osmos_fail(err, "--npu: cannot read this machine's power firmware version (smc_fw_version), and before 100.8.0 "
                           "the GPU and NPU together can hang it. run without --npu (" NPU_PMFW_OVERRIDE "=1 takes the risk)");
  if (v < NPU_PMFW_MIN)
    return osmos_fail(err, "--npu: power firmware %u.%u.%u.%u can hang or reset this machine with the GPU and NPU both busy; AMD's "
                           "fix is 10.100.8.0. update the BIOS or run without --npu (" NPU_PMFW_OVERRIDE "=1 takes the risk)",
                      v >> 24, v >> 16 & 255u, v >> 8 & 255u, v & 255u);
  return true;
}

bool npu_firmware_ready(char err[OSMOS_ERR])
{
  const char *s = getenv(NPU_PMFW_OVERRIDE);
  return npu_firmware_ok("/sys", s && !strcmp(s, "1"), err);
}
