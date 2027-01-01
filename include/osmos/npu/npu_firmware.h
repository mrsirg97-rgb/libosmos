/* Strix Halo's power firmware (PMFW), asked before the NPU is opened: before 10.100.8.0 GPU and NPU work at once can
   hang or reset the machine (ROCm/TheRock#8709). A BIOS update carries the fix. Newer is less risk, not none: the
   issue's machine-check error was logged on 10.100.14.0 with both busy. */
#ifndef OSMOS_NPU_NPU_FIRMWARE_H
#define OSMOS_NPU_NPU_FIRMWARE_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* program.major.minor.rev, a byte each, compared whole: program 0's 100.112.0 is older, not newer */
#define NPU_PMFW_MIN 0x0a640800u
#define NPU_PMFW_OVERRIDE "OSMOS_NPU_OLD_FIRMWARE" /* environment: 1 takes the risk */

/* False with why when sys_root's (/sys) Strix Halo has an older PMFW, or one that cannot be read, unless accept_old.
   No Strix Halo there: true. */
bool npu_firmware_ok(const char *sys_root, bool accept_old, char err[OSMOS_ERR]);
/* The same of this machine and environment. */
bool npu_firmware_ready(char err[OSMOS_ERR]);

#ifdef __cplusplus
}
#endif
#endif
