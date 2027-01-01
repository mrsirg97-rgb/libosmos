// Universal Dynamic-Shape 2D-ATB bfp16ebs8 -> bf16-acc -> f32 row-major drain (v2: zero-stall C drain).
// Per core: m=128, n=128, k=64, rho=4 (M_WAVE=512, N_WAVE=1024).
#include <aie_api/aie.hpp>
#include <cstdint>
#include "aie_kernel_utils.h"

template <typename T, unsigned N, aie_dm_resource R>
using InBufStream = aie::block_vector_restrict_input_buffer_stream<T, N, R>;

static constexpr int M_CORE = 128;
static constexpr int N_CORE = 128;
static constexpr int K_STEP = 64;
static constexpr int RHO = 4;
static constexpr int M_A = M_CORE / RHO; // 32
static constexpr int R = 8, S = 8, T = 8;

alignas(64) static bfloat16 C_acc[M_CORE * N_CORE]; // 32768 B

extern "C" {

void atb_zero_c() {
  const aie::vector<bfloat16, 64> z = aie::zeros<bfloat16, 64>();
  for (int i = 0; i < M_CORE * N_CORE; i += 64)
    aie::store_v(C_acc + i, z);
}

void atb_mac_stripe(const int32_t *__restrict a_words,
                    const int32_t *__restrict b_words,
                    int32_t stripe) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  using AStream = InBufStream<bfp16ebs8, R * S, aie_dm_resource::a>;
  using BStream = InBufStream<bfp16ebs8, S * T, aie_dm_resource::b>;
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  using MMUL = aie::mmul<R, S, T, bfp16ebs8>;

  const bfp16ebs8 *pA_base = (const bfp16ebs8 *)a_words;
  const bfp16ebs8 *pB_base = (const bfp16ebs8 *)b_words;
  CPtr const pC_base = (CPtr)(C_acc + stripe * (M_A * N_CORE));

  for (int br = 0; br < M_A / (2 * R); br++) {
    BStream b_stream(pB_base);
    CPtr pC = pC_base + br * (N_CORE / (2 * T)) * (4 * R * T);

    aie::vector<bfloat16, R * T> c0 = aie::load_v<R * T>(pC);
    aie::vector<bfloat16, R * T> c1 = aie::load_v<R * T>(pC + R * T);
    for (int blk = 0; blk < N_CORE / (2 * T); blk++) {
      CPtr pCb = pC + blk * (4 * R * T);
      CPtr pNext = (blk < N_CORE / (2 * T) - 1) ? pCb + 4 * R * T : pCb;

      MMUL acc0((aie::accum<accfloat, R * T>(c0)));
      MMUL acc1((aie::accum<accfloat, R * T>(c1)));
      MMUL acc2((aie::accum<accfloat, R * T>(aie::load_v<R * T>(pCb + 2 * R * T))));
      MMUL acc3((aie::accum<accfloat, R * T>(aie::load_v<R * T>(pCb + 3 * R * T))));

      c0 = aie::load_v<R * T>(pNext);
      c1 = aie::load_v<R * T>(pNext + R * T);

      AStream a_stream(pA_base);
      a_stream.seek(br * (2 * K_STEP / S));

      auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
        aie::block_vector<bfp16ebs8, R * S> A0, A1;
        aie::block_vector<bfp16ebs8, S * T> B0, B1;
        if constexpr (BFILL) {
          B0 = b_stream.pop(); B1 = b_stream.pop();
          A0 = a_stream.pop(); A1 = a_stream.pop();
        } else {
          A0 = a_stream.pop(); A1 = a_stream.pop();
          B0 = b_stream.pop(); B1 = b_stream.pop();
        }
        acc0.mac(A0, aie::op_transpose(B0));
        acc1.mac(A0, aie::op_transpose(B1));
        acc2.mac(A1, aie::op_transpose(B0));
        acc3.mac(A1, aie::op_transpose(B1));
      };
      kstep.operator()<true>();
      kstep.operator()<false>();
      kstep.operator()<false>();
      kstep.operator()<false>();
      kstep.operator()<true>();
      kstep.operator()<false>();
      kstep.operator()<false>();
      kstep.operator()<false>();

      aie::store_v(pCb, acc0.template to_vector<bfloat16>());
      aie::store_v(pCb + R * T, acc1.template to_vector<bfloat16>());
      aie::store_v(pCb + 2 * R * T, acc2.template to_vector<bfloat16>());
      aie::store_v(pCb + 3 * R * T, acc3.template to_vector<bfloat16>());
    }
  }
  aie::set_rounding(saved);
}

// Convert one 4-row strip (0..31) of C_acc (block-linear bf16) to row-major float32 [4][128].
// strip = (stripe*4 + br*2 + half)*2 + sub (sub=0 -> rows 0..3 of the 8-row block, sub=1 -> rows 4..7).
void atb_drain_f32_strip4(float *__restrict out_f32, int32_t strip) {
  const int strip8 = strip >> 1;
  const int sub = strip & 1;
  const int stripe = strip8 >> 2;
  const int br = (strip8 >> 1) & 1;
  const int half = strip8 & 1;
  const bfloat16 *pBr = C_acc + stripe * (M_A * N_CORE) + br * (2 * R * N_CORE);
  for (int blk = 0; blk < N_CORE / (2 * T); blk++) {
    const bfloat16 *p0 = pBr + blk * (4 * R * T) + (half ? 2 * R * T : 0) + sub * 32;
    const bfloat16 *p1 = p0 + R * T;
    const aie::vector<bfloat16, 32> v0 = aie::load_v<32>(p0);
    const aie::vector<bfloat16, 32> v1 = aie::load_v<32>(p1);
    const aie::vector<float, 32> f0 = aie::accum<accfloat, 32>(v0).template to_vector<float>();
    const aie::vector<float, 32> f1 = aie::accum<accfloat, 32>(v1).template to_vector<float>();
    float *dst = out_f32 + blk * 16;
    for (int r = 0; r < 4; r++) {
      aie::store_v(dst + r * N_CORE, f0.template extract<8>(r));
      aie::store_v(dst + r * N_CORE + 8, f1.template extract<8>(r));
    }
  }
}

} // extern "C"
