#ifndef OSMOS_VISION_MUSE_H
#define OSMOS_VISION_MUSE_H
/* Muse-Glimmer-1.5 ViT-G/14 host helpers: aspect-preserving factor resize, pgrid x pgrid sparse window permutation
   (sp_perm / inv_perm / 1-indexed RoPE positions / per-token window bounds), half-pixel bilinear position taps
   (matching ggml_interpolate GGML_SCALE_MODE_BILINEAR), and sp_perm-ordered CHW patch extraction */
#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/vision/image.h"

/* resize (height, width) to whole multiples of factor = patch * merge within max_pixels (no upscaling past factor,
   aspect ratio preserved; refuses zero dims or infeasible max_pixels) */
bool muse_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t max_pixels, uint32_t *h, uint32_t *w,
                 char err[OSMOS_ERR]);

/* build Muse-Glimmer's win x win sparse window permutation for a gh x gw patch grid (n = gh * gw, win = pos_side):
   sp_perm[t]  = orig raster patch index (gy * gw + gx) processed at position t
   inv_perm[o] = permuted index t of raster patch o
   rpos_w[t]   = 1-indexed column (gx + 1), rpos_h[t] = 1-indexed row (gy + 1)
   win_lo[t], win_hi[t] = contiguous key range [lo, hi) of token t's sparse window in permuted order
   (any output pointer may be NULL if not needed) */
void muse_sp_perm(uint32_t gh, uint32_t gw, uint32_t win, int32_t *sp_perm, int32_t *inv_perm, int32_t *rpos_w,
                  int32_t *rpos_h, int32_t *win_lo, int32_t *win_hi);

/* extract n = (h/patch) * (w/patch) CHW-normalized float patches in sp_perm order into out [n, 3 * patch * patch] */
bool muse_patches(const VisionImage *im, uint32_t patch, const int32_t *sp_perm, const float mean[3],
                  const float std[3], float *out, char err[OSMOS_ERR]);

/* 4 bilinear taps + weights per permuted patch t (half-pixel align_corners=false, matching ggml_interpolate) */
void muse_pos_taps(uint32_t gh, uint32_t gw, uint32_t side, const int32_t *sp_perm, int32_t *idx, float *wt);

#endif
