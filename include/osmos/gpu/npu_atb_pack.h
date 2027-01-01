/* GPU packing and unpack kernels for the universal 2D-ATB v3 XDNA 2 dense GEMM engine (kernels/npu_atb_pack.hip).
   Packs row-major float or tiled x16 _Float16 activations and ANY quant::Type weight matrix into 2D-ATB v3
   bfp16ebs8 tile layouts (M_WAVE=512, N_WAVE=1024, K_STEP=64), and unpacks contiguous block-linear bf16 C tiles
   into row-major strided float outputs, matching atb_bfp16.cc / atb_bfp16.py bit-for-bit. */
#ifndef OSMOS_GPU_NPU_ATB_PACK_H
#define OSMOS_GPU_NPU_ATB_PACK_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Virtual weight types for decoding Fq4Mat (osmos/gpu/fq4.h) directly into 2D-ATB bfp16ebs8 without keeping raw Q4_K. */
#define NPU_ATB_FQ4_WIDE 0x400u
#define NPU_ATB_FQ4_PACKED_BASE 0x500u
static inline uint32_t npu_atb_fq4_type(uint32_t fq4_base)
{
  return fq4_base ? (NPU_ATB_FQ4_PACKED_BASE | (fq4_base & 0xFFu)) : NPU_ATB_FQ4_WIDE;
}

/* True if quant type `type` is supported by npu_atb_pack_w. */
bool npu_atb_type_ok(uint32_t type);

/* Pack `n` rows of row-major float x [n, K] (stride xs >= K, K % 64 == 0) into 2D-ATB bfp16ebs8 A stream,
   zero-padding rows [n, round_up(n, 512)). */
bool npu_atb_pack_a_f32(const float *x, uint32_t xs, uint32_t n, uint32_t K, uint8_t *dst, void *stream);

/* Pack `n` rows of tiled _Float16 x16 (mm_x16_whole / ops_rms_x16 layout, K % 64 == 0) into 2D-ATB bfp16ebs8 A. */
bool npu_atb_pack_a_x16(const void *x16, uint32_t n, uint32_t K, uint8_t *dst, void *stream);

/* Decode & pack first `N` rows (N % 1024 == 0) of weight matrix w [N, K] of quant `type` into 2D-ATB bfp16ebs8 B. */
bool npu_atb_pack_w(uint32_t type, const void *w, uint32_t N, uint32_t K, uint8_t *dst, void *stream);

/* Copy `rows` valid rows (1..511) x `cols` floats from contiguous src (stride cols) to strided dst (stride dst_s). */
bool npu_atb_copy_tail(const float *src, float *dst, uint32_t rows, uint32_t cols, uint32_t dst_stride, void *stream);

/* Unpack `rows` valid rows x `cols` (multiple of 1024) from contiguous v3 block-linear bf16 C buffer
   (nw-outer, mw-inner, m_waves = ceil(rows/512)) into row-major float dst (stride dst_stride >= cols). */
bool npu_atb_unpack_c_bf16(const void *src_bf16, float *dst, uint32_t rows, uint32_t cols, uint32_t dst_stride,
                           void *stream);

#ifdef __cplusplus
}
#endif

#endif
