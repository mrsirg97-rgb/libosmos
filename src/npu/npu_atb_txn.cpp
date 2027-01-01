/* Standalone dynamic TXN emitter for universal 2D-ATB bfp16ebs8 -> f32 XDNA 2 kernel (atb-bfp16/final.xclbin).
   Generated from spikes/npu/atb/atb_bfp16.py via MLIR-AIE IRON (no Python/MLIR/LLVM runtime dependency). */
#include "npu_atb_txn.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpessimizing-move"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpessimizing-move"
#pragma GCC diagnostic ignored "-Wredundant-move"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif

#include "atb_bfp16_dispatch.inc"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

bool npu_atb_txn_generate(int32_t m_waves, int32_t k_steps, int32_t n_waves, int32_t n_stride,
                          std::vector<uint32_t>& out, const char** refusal) {
  aie_runtime::txn_refusal = nullptr;
  auto res = generate_txn_main_sequence(m_waves, k_steps, n_waves, n_stride);
  if (!res) {
    if (refusal) *refusal = aie_runtime::txn_refusal ? aie_runtime::txn_refusal : "TXN generation refused";
    return false;
  }
  out = std::move(*res);
  if (refusal) *refusal = nullptr;
  return true;
}
