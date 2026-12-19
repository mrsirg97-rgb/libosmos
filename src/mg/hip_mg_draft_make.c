/* Muse-Glimmer-1.5 DFlash-2 (B=16) drafter setup: tap/geometry validation, GPU upload, K+V/gate+up joint concat,
   coherent mapped overflow control, and DfBuf borrowing f->scratch */
#include <stdlib.h>

#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

#define MG_DF_READ_PIECE (64ull << 20)

bool mg_df_validate(MgForward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                    uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const MgGeometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, MG_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || dg->confidence || !dg->conv_group)
    return osmos_fail(err, "mg: drafter does not match model geometry or is not DFlash2");
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return osmos_fail(err, "mg: dflash_window below block size or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg;
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MG_DRAFT_LANES;
  f->df_window = (uint32_t)gw.window < f->max_ctx ? (uint32_t)gw.window : f->max_ctx;
  f->df_ring = df_ring_size((uint32_t)gw.window, MG_MAX_BACK + 1u, f->max_ctx);
  *gw_out = gw;
  *scratch_out = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "mg: invalid drafter buffer geometry");
}

static bool df_mm_takes_init(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  (void)ctx;
  return (type == QTYPE_BF16 || mm_known(type)) && mm_fits(type, rows, cols);
}

bool mg_df_make(MgForward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, char *err)
{
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  f->df = df;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!(f->df_in_joint = calloc(df->model->n_tensors ? df->model->n_tensors : 1, sizeof *f->df_in_joint)))
    return osmos_fail(err, "out of memory");
  if (!gpu_upload_table(f->ledger, df->model, MG_DF_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  f->df_all_mm = df_all_mm_ok(df, NULL, df_mm_takes_init, NULL);
  if (!df_join_kv(&f->bufs, f->ledger, df, f->df_dev, NULL, f->df_in_joint, f->df_joints, 2 * Q4X_DFLASH_MAX_LAYERS,
                  err))
    return false;
  f->df_bytes = gpu_table_bytes(df->model, f->df_dev, f->df_in_joint);
  if (!mg_alloc(&f->bufs, &f->taps, (uint64_t)f->max_tokens * T * MG_F) ||
      !mg_mapped(&f->bufs, &f->df_pin_overflow, &f->df_overflow, 4u) ||
      !df_buffers_on(&f->d, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch, f->scratch_bytes))
  {
    if (!err || !err[0])
      gpu_fail_alloc(f->ledger, err, "GPU memory refused (drafter buffers)");
    return false;
  }
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4u, false, NULL};
  return overflow_reset(&f->df_ovf, err);
}
