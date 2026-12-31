#ifndef OSMOS_DFLASH_STATE_H
#define OSMOS_DFLASH_STATE_H

/* a DFlash2 / DSpark drafter's context inside a sequence's saved state or mark: the ring rows its next draft reads.
   a family puts a DfStateHead in its header and appends df_state_parts to its parts; the rules are here */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/state_parts.h"

typedef struct DfStateHead
{
  uint64_t drafter; /* df_state_identity of the drafter whose rows follow; 0: none saved */
  int32_t lo;       /* the rows' first position (they end at the state's own); 0 with none saved */
  uint32_t pad;
} DfStateHead;
_Static_assert(sizeof(DfStateHead) == 16, "DfStateHead has no implicit padding");

typedef struct DfStateView
{
  const Q4xDflash *df; /* NULL: no drafter here */
  uint64_t drafter;    /* df_state_identity, cached at the family's create */
  uint32_t ring, window;
  float *const *dk, *const *dv;
  const DfOvfTracker *ovf;
} DfStateView;

/* the drafter's file, window and row format; never 0 for a drafter, 0 for NULL */
uint64_t df_state_identity(const Q4xDflash *df, uint32_t window, uint32_t ring);
/* an async seed's overflow made known before its rows are sized or saved; false with the GPU call's cause */
bool df_state_settle(DfOvfTracker *t, OverflowFlag *flag, const int32_t *pin, void *stream, bool *st_busy,
                     char err[OSMOS_ERR]);
/* the head at pos: empty where the drafter lags pos, holds no row, or its last seed overflowed */
DfStateHead df_state_fill(const DfStateView *v, const DfCursor *c, int32_t pos);
/* NULL, or why the head is refused */
const char *df_state_check(const DfStateView *v, const DfStateHead *h, int32_t pos);
/* rows [h->lo, pos) appended at p[n], each ring in one or two slices: the new count, or -1 past cap */
int df_state_parts(const DfStateView *v, const DfStateHead *h, int32_t pos, StatePart *p, int n, int cap);
/* the cursor after the rows are in place (an empty head: a reset one) */
void df_state_commit(const DfStateHead *h, DfCursor *c, int32_t pos, uint64_t next_gen);

#endif
