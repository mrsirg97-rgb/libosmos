/* Internal C++ wrapper around MLIR-AIE's generated standalone dynamic TXN emitter for atb-bfp16/final.xclbin.
   Zero Python, MLIR, or LLVM runtime dependencies. */
#pragma once

#include <cstdint>
#include <vector>

bool npu_atb_txn_generate(int32_t m_waves, int32_t k_steps, int32_t n_waves, int32_t n_stride,
                          std::vector<uint32_t>& out, const char** refusal);
