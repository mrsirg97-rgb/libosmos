/* npu_firmware_ok on fake sysfs trees */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/npu/npu_firmware.h"

static void put(const char *root, const char *rel, const char *text)
{
  char p[512];
  snprintf(p, sizeof p, "%s/%s", root, rel);
  for (char *s = p + strlen(root) + 1; (s = strchr(s, '/')); *s++ = '/')
    *s = 0, mkdir(p, 0700);
  FILE *f = fopen(p, "w");
  assert(f && fputs(text, f) >= 0 && !fclose(f));
}

/* a tree with one AMD device (device NULL: none) and its PMFW (fw NULL: no file) */
static bool ask(const char *device, const char *fw, bool accept, char err[OSMOS_ERR])
{
  char root[] = "/tmp/osmos-fw-XXXXXX", cmd[64];
  assert(mkdtemp(root));
  put(root, "bus/pci/devices/0000:00:01.0/vendor", "0x1022\n");
  put(root, "bus/pci/devices/0000:00:01.0/device", "0x1586\n"); /* the id under another vendor: not it */
  if (device)
  {
    put(root, "bus/pci/devices/0000:c2:00.0/vendor", "0x1002\n");
    put(root, "bus/pci/devices/0000:c2:00.0/device", device);
  }
  if (fw)
    put(root, "bus/pci/devices/0000:c2:00.0/fw_version/smc_fw_version", fw);
  err[0] = 0;
  const bool ok = npu_firmware_ok(root, accept, err);
  snprintf(cmd, sizeof cmd, "rm -rf %s", root);
  assert(!system(cmd));
  return ok;
}

int main(void)
{
  char err[OSMOS_ERR];
  static const char *const good[] = {"0x0a640800\n", "0x0a640e00\n", "0x0a650000\n"};
  for (size_t i = 0; i < sizeof good / sizeof *good; i++)
    assert(ask("0x1586\n", good[i], false, err));
  /* the last is a Beelink in the issue: program 0's 100.112.0 */
  static const char *const old[] = {"0x0a6407ff\n", "0x0a640700\n", "0x0a640200\n", "0x00647000\n"};
  for (size_t i = 0; i < sizeof old / sizeof *old; i++)
  {
    assert(!ask("0x1586\n", old[i], false, err));
    assert(strlen(err) < OSMOS_ERR - 1 && strstr(err, "takes the risk)"));
    assert(strstr(err, "BIOS") && strstr(err, "100.8.0") && strstr(err, NPU_PMFW_OVERRIDE));
    assert(ask("0x1586\n", old[i], true, err));
  }
  assert(!ask("0x1586\n", "0x00647000\n", false, err) && strstr(err, "0.100.112.0"));
  /* unreadable: refused, not guessed */
  static const char *const bad[] = {NULL, "", "\n", "junk\n", "0x\n", "0x0a640e00zz\n", "0x1000a640e00\n", "-1\n"};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
  {
    assert(!ask("0x1586\n", bad[i], false, err) && strstr(err, "smc_fw_version") && strstr(err, "takes the risk)"));
    assert(ask("0x1586\n", bad[i], true, err));
  }
  assert(ask("0x150e\n", "0x00000001\n", false, err)); /* Strix Point: not the issue's */
  assert(ask(NULL, NULL, false, err));
  puts("[test_npu_firmware] ok");
  return 0;
}
