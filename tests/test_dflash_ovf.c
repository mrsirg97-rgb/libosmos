/* DfOvfTracker & df_seed_clamp_from unit tests (osmos/q4x/dflash.h): verifies async-seed F16 overflow isolation
   across concurrent sequences, window history saturation, and prompt-range ring clamping. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "osmos/q4x/dflash.h"

int main(void)
{
  printf("[test_dflash_ovf] start\n");
  assert(df_seed_clamp_from(0, 100, 128) == 0);
  assert(df_seed_clamp_from(0, 500, 128) == 372);
  assert(df_seed_clamp_from(100, 500, 128) == 372);
  assert(df_seed_clamp_from(100, 200, 0) == 100);

  DfOvfTracker tr;
  memset(&tr, 0, sizeof tr);
  DfCursor s1 = {0}, s2 = {0}, s3 = {0};
  df_cursor_reset(&s1, 0);
  df_cursor_reset(&s2, 0);
  df_cursor_reset(&s3, 0);

  /* s2 and s3 seed cleanly, then a draft sync verifies both */
  df_ovf_mark_seeded(&tr, &s2.seed_gen);
  df_ovf_mark_seeded(&tr, &s3.seed_gen);
  assert(df_ovf_has_unverified(&tr));
  df_ovf_mark_clean(&tr);
  assert(!df_ovf_has_unverified(&tr));
  assert(!df_ovf_is_poisoned(&tr, s2.seed_gen) && !df_ovf_is_poisoned(&tr, s3.seed_gen));

  /* s1 seeds asynchronously and triggers F16 overflow: ONLY s1 is poisoned, s2 and s3 remain clean */
  df_ovf_mark_seeded(&tr, &s1.seed_gen);
  assert(df_ovf_has_unverified(&tr));
  df_ovf_record_overflow(&tr);
  assert(!df_ovf_has_unverified(&tr));
  assert(df_ovf_is_poisoned(&tr, s1.seed_gen));
  assert(!df_ovf_is_poisoned(&tr, s2.seed_gen));
  assert(!df_ovf_is_poisoned(&tr, s3.seed_gen));

  /* resetting s1 clears its poisoned seed_gen */
  df_cursor_reset(&s1, 10);
  assert(!df_ovf_is_poisoned(&tr, s1.seed_gen));

  /* saturating DF_OVF_BAD_MAX overflow windows falls back cleanly to bad_all_below */
  for (int i = 0; i <= DF_OVF_BAD_MAX + 2; i++)
  {
    df_ovf_mark_seeded(&tr, &s1.seed_gen);
    df_ovf_record_overflow(&tr);
    assert(df_ovf_is_poisoned(&tr, s1.seed_gen));
  }
  /* a fresh seed after saturation is not poisoned */
  df_ovf_mark_seeded(&tr, &s2.seed_gen);
  assert(!df_ovf_is_poisoned(&tr, s2.seed_gen));
  df_ovf_mark_clean(&tr);
  assert(!df_ovf_is_poisoned(&tr, s2.seed_gen));
  printf("  clamping, multi-sequence overflow isolation, reset, and window saturation ok\n");
  printf("[test_dflash_ovf] ok\n");
  return 0;
}
