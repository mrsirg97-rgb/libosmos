// Universal Dynamic-Shape 2D-ATB bfp16ebs8 -> bf16-acc zero-copy bf16 drain XDNA 2 kernel (v3).
// Per core: m=128, n=128, k=64, rho=4 (M_WAVE=512, N_WAVE=1024).
// Improvements over v2:
//   - Zero-copy L1 C ObjectFifo (32 KiB bf16 -> 256 KiB MemTile double buffer -> contiguous DDR bf16 drain)
//   - Eliminates serialized 38 us/wave f32 drain & unlocks 72 GB/s full-duplex R+W Shim DMA
//   - First k_step uses .mul() (eliminates atb_zero_c + 4 C loads/blk on k=0)
//   - Rounding mode conv_even set once per core startup (no per-call crrnd save/restore)
//   - AIE_LOOP_GPR_REALLOC + Peano postpipeliner tuning -> 38.23 TF pure 32-core ceiling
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
static constexpr int NBC = N_CORE / (2 * T); // 8
static constexpr int K_ITERS = K_STEP / S;   // 8

template <bool FIRST_K>
static __attribute__((always_inline)) void atb_mac_impl(
    const int32_t *__restrict a_words,
    const int32_t *__restrict b_words,
    int32_t *__restrict c_words,
    int32_t stripe) {
  using AStream = InBufStream<bfp16ebs8, R * S, aie_dm_resource::a>;
  using BStream = InBufStream<bfp16ebs8, S * T, aie_dm_resource::b>;
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  using MMUL = aie::mmul<R, S, T, bfp16ebs8>;

  const bfp16ebs8 *pA_base = (const bfp16ebs8 *)a_words;
  const bfp16ebs8 *pB_base = (const bfp16ebs8 *)b_words;
  CPtr const pC_base = (CPtr)((bfloat16 *)c_words + stripe * (M_A * N_CORE));

  for (int br = 0; br < M_A / (2 * R); br++) {
    BStream b_stream(pB_base);
    CPtr pC = pC_base + br * NBC * (4 * R * T);

    aie::vector<bfloat16, R * T> c0, c1;
    if constexpr (!FIRST_K) {
      c0 = aie::load_v<R * T>(pC);
      c1 = aie::load_v<R * T>(pC + R * T);
    }

    AIE_LOOP_GPR_REALLOC
    for (int blk = 0; blk < NBC; blk++) {
      CPtr pCb = pC + blk * (4 * R * T);
      CPtr pNext = (blk < NBC - 1) ? pCb + 4 * R * T : pCb;

      MMUL acc0, acc1, acc2, acc3;
      if constexpr (!FIRST_K) {
        acc0 = MMUL(aie::accum<accfloat, R * T>(c0));
        acc1 = MMUL(aie::accum<accfloat, R * T>(c1));
        acc2 = MMUL(aie::accum<accfloat, R * T>(aie::load_v<R * T>(pCb + 2 * R * T)));
        acc3 = MMUL(aie::accum<accfloat, R * T>(aie::load_v<R * T>(pCb + 3 * R * T)));
        c0 = aie::load_v<R * T>(pNext);
        c1 = aie::load_v<R * T>(pNext + R * T);
      }

      AStream a_stream(pA_base);
      a_stream.seek(br * (2 * K_ITERS));

      auto kstep = [&]<bool BFILL, bool DO_MUL>() __attribute__((always_inline)) {
        aie::block_vector<bfp16ebs8, R * S> A0, A1;
        aie::block_vector<bfp16ebs8, S * T> B0, B1;
        if constexpr (BFILL) {
          B0 = b_stream.pop(); B1 = b_stream.pop();
          A0 = a_stream.pop(); A1 = a_stream.pop();
        } else {
          A0 = a_stream.pop(); A1 = a_stream.pop();
          B0 = b_stream.pop(); B1 = b_stream.pop();
        }
        if constexpr (DO_MUL) {
          acc0.mul(A0, aie::op_transpose(B0));
          acc1.mul(A0, aie::op_transpose(B1));
          acc2.mul(A1, aie::op_transpose(B0));
          acc3.mul(A1, aie::op_transpose(B1));
        } else {
          acc0.mac(A0, aie::op_transpose(B0));
          acc1.mac(A0, aie::op_transpose(B1));
          acc2.mac(A1, aie::op_transpose(B0));
          acc3.mac(A1, aie::op_transpose(B1));
        }
      };
      kstep.template operator()<true, FIRST_K>();
      kstep.template operator()<false, false>();
      kstep.template operator()<false, false>();
      kstep.template operator()<false, false>();
      kstep.template operator()<true, false>();
      kstep.template operator()<false, false>();
      kstep.template operator()<false, false>();
      kstep.template operator()<false, false>();

      aie::store_v(pCb, acc0.template to_vector<bfloat16>());
      aie::store_v(pCb + R * T, acc1.template to_vector<bfloat16>());
      aie::store_v(pCb + 2 * R * T, acc2.template to_vector<bfloat16>());
      aie::store_v(pCb + 3 * R * T, acc3.template to_vector<bfloat16>());
    }
  }
}

extern "C" {

void atb_init_rnd() {
  aie::set_rounding(aie::rounding_mode::conv_even);
}

void atb_mac_first(const int32_t *__restrict a_words,
                   const int32_t *__restrict b_words,
                   int32_t *__restrict c_words,
                   int32_t stripe) {
  atb_mac_impl<true>(a_words, b_words, c_words, stripe);
}

void atb_mac_acc(const int32_t *__restrict a_words,
                 const int32_t *__restrict b_words,
                 int32_t *__restrict c_words,
                 int32_t stripe) {
  atb_mac_impl<false>(a_words, b_words, c_words, stripe);
}

} // extern "C"
