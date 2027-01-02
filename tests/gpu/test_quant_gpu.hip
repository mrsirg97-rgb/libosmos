// the weights' types decoded on the GPU against gguf-py's values (MXFP8: torch's float8_e4m3fn, dequant_ref.py),
// every float bit for bit: a model's own blocks (the first tensor of each type: its start, a middle, its end) and
// random ones (oracle/dequant_ref.py --model writes them to ~/osmos-oracle/dequant). every type the table decodes
// that has a file; the others named. needs a gfx1151 and at least one file; skipped (77) without them.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kSweep = 0x200;  // past every ggml type id and osmos's own (0x100 | id), as test_qtype's

struct Ref {
  uint32_t type = 0;
  std::vector<uint8_t> bytes;
  std::vector<float> values;
};

static bool load(const char* path, Ref* r) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  char magic[4];
  uint32_t version = 0;
  uint64_t n_values = 0, n_bytes = 0;
  CHECK(std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "SUBQ", 4) == 0);
  CHECK(std::fread(&version, 4, 1, f) == 1 && version == 1 && std::fread(&r->type, 4, 1, f) == 1);
  CHECK(std::fread(&n_values, 8, 1, f) == 1 && std::fread(&n_bytes, 8, 1, f) == 1);
  r->bytes.resize(n_bytes);
  r->values.resize(n_values);
  CHECK(std::fread(r->bytes.data(), 1, n_bytes, f) == n_bytes);
  CHECK(std::fread(r->values.data(), 4, n_values, f) == n_values);
  std::fclose(f);
  return true;
}

// the type decoded twice (the second into a buffer of other bytes): both bit for bit the reference's
static void check(const char* name, const Ref& r) {
  const uint64_t n = r.values.size();
  uint8_t* src = nullptr;
  float* dst = nullptr;
  CHECK(hipMalloc(&src, r.bytes.size()) == hipSuccess && hipMalloc(&dst, n * 4) == hipSuccess);
  CHECK(hipMemcpy(src, r.bytes.data(), r.bytes.size(), hipMemcpyHostToDevice) == hipSuccess);
  std::vector<float> got(n);
  for (int run = 0; run < 2; run++) {
    CHECK(hipMemset(dst, run ? 0xA5 : 0, n * 4) == hipSuccess);
    CHECK(quant_dequant(r.type, src, n, dst, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(got.data(), dst, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
    uint64_t bad = 0, first = n;
    for (uint64_t i = 0; i < n; i++)
      if (std::memcmp(&got[i], &r.values[i], 4) != 0 && bad++ == 0) first = i;
    if (bad) {
      uint32_t g, w;
      std::memcpy(&g, &got[first], 4);
      std::memcpy(&w, &r.values[first], 4);
      std::printf("  %s: %llu of %llu values differ; first at %llu: %g (0x%08x), the reference %g (0x%08x)\n", name,
                  (unsigned long long) bad, (unsigned long long) n, (unsigned long long) first, got[first], g,
                  r.values[first], w);
      std::exit(1);
    }
  }
  /* as f16 (the matmul's decode): gguf-py's value rounded to f16, every one bit for bit */
  _Float16* dh = nullptr;
  CHECK(hipMalloc(&dh, n * 2) == hipSuccess && hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_dequant_f16(r.type, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<_Float16> goth(n);
  CHECK(hipMemcpy(goth.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  uint64_t bad_h = 0, first_h = n;
  for (uint64_t i = 0; i < n; i++) {
    const _Float16 want = (_Float16) r.values[i];
    if (std::memcmp(&goth[i], &want, 2) != 0 && bad_h++ == 0) first_h = i;
  }

  if (bad_h) {
    std::printf("  %s as f16: %llu of %llu values differ; first at %llu: %g, gguf-py's rounded %g\n", name,
                (unsigned long long) bad_h, (unsigned long long) n, (unsigned long long) first_h,
                (double) goth[first_h], (double) (_Float16) r.values[first_h]);
    std::exit(1);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(dst) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  %-8s %9llu values, bit for bit the reference's, twice; as f16 its rounding\n", name, (unsigned long long) n);
}

// Exhaustive 0-ULP check of Q4_0 f16 decoder across all 65,536 IEEE-754 f16 scale bit patterns
// (0, -0, subnormals, normals, +/-Inf, NaN) and all 16 4-bit nibbles in both low & high positions.
static void check_q4_0_f16_exhaustive() {
  constexpr uint32_t kScales = 65536, kBlkVals = 32, kBlkBytes = 18;
  const uint64_t n = (uint64_t) kScales * kBlkVals;
  std::vector<uint8_t> raw((size_t) kScales * kBlkBytes);
  for (uint32_t s = 0; s < kScales; s++) {
    uint8_t* p = raw.data() + (size_t) s * kBlkBytes;
    p[0] = (uint8_t) (s & 0xFFu);
    p[1] = (uint8_t) ((s >> 8) & 0xFFu);
    for (uint32_t j = 0; j < 16; j++) p[2 + j] = (uint8_t) (j | (((15u - j) & 0x0Fu) << 4));
  }
  uint8_t* src = nullptr;
  float* df = nullptr;
  _Float16* dh = nullptr;
  CHECK(hipMalloc(&src, raw.size()) == hipSuccess && hipMalloc(&df, n * 4) == hipSuccess &&
        hipMalloc(&dh, n * 2) == hipSuccess);
  CHECK(hipMemcpy(src, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_dequant(QTYPE_Q4_0, src, n, df, nullptr));
  CHECK(quant_dequant_f16(QTYPE_Q4_0, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> vf(n);
  std::vector<_Float16> vh(n);
  CHECK(hipMemcpy(vf.data(), df, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(vh.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint64_t i = 0; i < n; i++) {
    const _Float16 want = (_Float16) vf[i];
    uint16_t gb = 0, wb = 0;
    std::memcpy(&gb, &vh[i], 2);
    std::memcpy(&wb, &want, 2);
    if ((wb & 0x7FFFu) > 0x7C00u)
      CHECK((gb & 0x7FFFu) > 0x7C00u);  // both NaN
    else
      CHECK(gb == wb);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  Q4_0 f16 exhaustive (all 65536 f16 scales x 16 nibbles, %llu values): 0-ULP ok\n",
              (unsigned long long) n);
}

// Exhaustive 0-ULP check of Q2_0 f16 LUT decoder across all 65,536 IEEE-754 f16 scale bit patterns
// (0, -0, subnormals, normals, 2*d overflows, +/-Inf, NaN) and all four 2-bit codes.
static void check_q2_0_f16_exhaustive() {
  constexpr uint32_t kScales = 65536;
  constexpr uint32_t kBlkVals = 64, kBlkBytes = 18;
  const uint64_t n = (uint64_t) kScales * kBlkVals;
  std::vector<uint8_t> raw((size_t) kScales * kBlkBytes);
  for (uint32_t s = 0; s < kScales; s++) {
    uint8_t* p = raw.data() + (size_t) s * kBlkBytes;
    p[0] = (uint8_t) (s & 0xFFu);
    p[1] = (uint8_t) ((s >> 8) & 0xFFu);
    for (uint32_t b = 0; b < 16; b++) p[2 + b] = (uint8_t) ((s + b * 17u) ^ 0xE4u);
  }
  uint8_t* src = nullptr;
  float* df = nullptr;
  _Float16* dh = nullptr;
  CHECK(hipMalloc(&src, raw.size()) == hipSuccess && hipMalloc(&df, n * 4) == hipSuccess &&
        hipMalloc(&dh, n * 2) == hipSuccess);
  CHECK(hipMemcpy(src, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_dequant(QTYPE_Q2_0, src, n, df, nullptr));
  CHECK(quant_dequant_f16(QTYPE_Q2_0, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> vf(n);
  std::vector<_Float16> vh(n);
  CHECK(hipMemcpy(vf.data(), df, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(vh.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint64_t i = 0; i < n; i++) {
    const _Float16 want = (_Float16) vf[i];
    uint16_t gb = 0, wb = 0;
    std::memcpy(&gb, &vh[i], 2);
    std::memcpy(&wb, &want, 2);
    if ((wb & 0x7FFFu) > 0x7C00u)
      CHECK((gb & 0x7FFFu) > 0x7C00u);  // both NaN
    else
      CHECK(gb == wb);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  Q2_0 f16 LUT exhaustive (all 65536 f16 scales, %llu values): 0-ULP ok\n", (unsigned long long) n);
}

// Exhaustive 0-ULP check of MXFP4 f16 decoder across all 256 E8M0 scales (e = 0 .. 255, covering underflow,
// subnormals, normals, fast path 104..133, fallback, and +/-Inf) and all 16 E2M1 codes in both low & high nibbles
// at both even and odd 17-byte block addresses.
static void check_mxfp4_f16_exhaustive() {
  constexpr uint32_t kBlocks = 512, kBlkVals = 32, kBlkBytes = 17;
  const uint64_t n = (uint64_t) kBlocks * kBlkVals;
  std::vector<uint8_t> raw((size_t) kBlocks * kBlkBytes);
  for (uint32_t e = 0; e < 256; e++) {
    uint8_t* p0 = raw.data() + (size_t) (2u * e) * kBlkBytes;
    uint8_t* p1 = raw.data() + (size_t) (2u * e + 1u) * kBlkBytes;
    p0[0] = (uint8_t) e;
    p1[0] = (uint8_t) e;
    for (uint32_t j = 0; j < 16; j++) {
      p0[1 + j] = (uint8_t) (j | (((15u - j) & 0x0Fu) << 4));
      p1[1 + j] = (uint8_t) (((j + 8u) & 0x0Fu) | (((j + 3u) & 0x0Fu) << 4));
    }
  }
  uint8_t* src = nullptr;
  float* df = nullptr;
  _Float16* dh = nullptr;
  CHECK(hipMalloc(&src, raw.size()) == hipSuccess && hipMalloc(&df, n * 4) == hipSuccess &&
        hipMalloc(&dh, n * 2) == hipSuccess);
  CHECK(hipMemcpy(src, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_dequant(QTYPE_MXFP4, src, n, df, nullptr));
  CHECK(quant_dequant_f16(QTYPE_MXFP4, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> vf(n);
  std::vector<_Float16> vh(n);
  CHECK(hipMemcpy(vf.data(), df, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(vh.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  static constexpr int8_t kMxfp4Lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (uint64_t i = 0; i < n; i++) {
    const uint32_t blk = (uint32_t) (i / kBlkVals), j = (uint32_t) (i % kBlkVals);
    const uint8_t* p = raw.data() + (size_t) blk * kBlkBytes;
    const uint32_t code = (p[1 + (j & 15u)] >> (4u * (j >> 4))) & 0x0Fu;
    const float want_f = std::ldexp(1.0f, (int) p[0] - 128) * (float) kMxfp4Lut[code];
    uint32_t gfb = 0, wfb = 0;
    std::memcpy(&gfb, &vf[i], 4);
    std::memcpy(&wfb, &want_f, 4);
    CHECK(gfb == wfb);
    const _Float16 want = (_Float16) vf[i];
    uint16_t gb = 0, wb = 0;
    std::memcpy(&gb, &vh[i], 2);
    std::memcpy(&wb, &want, 2);
    CHECK(gb == wb);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  MXFP4 f32+f16 exhaustive (all 256 E8M0 scales x 16 codes, %llu values): 0-ULP ok\n",
              (unsigned long long) n);
}

// Exhaustive 0-ULP check of MXFP8 F32 (branchless e8m0_m127) and f16 fast-path + slow-path decoders across all
// 256 E8M0 scales (e = 0 .. 255) x all 256 E4M3FN codes (including subnormals, normals, -0, NaN 0x7F/0xFF) at
// both even and odd 33-byte block offsets (65,536 values = 2,048 blocks).
static void check_mxfp8_f16_exhaustive() {
  constexpr uint32_t kBlocks = 256 * 8, kBlkVals = 32, kBlkBytes = 33;
  const uint64_t n = (uint64_t) kBlocks * kBlkVals;
  std::vector<uint8_t> raw((size_t) kBlocks * kBlkBytes);
  for (uint32_t e = 0; e < 256; e++) {
    for (uint32_t g = 0; g < 8; g++) {
      uint8_t* p = raw.data() + (size_t) (e * 8u + g) * kBlkBytes;
      p[0] = (uint8_t) e;
      for (uint32_t j = 0; j < 32; j++) p[1 + j] = (uint8_t) (g * 32u + j);
    }
  }
  uint8_t* src = nullptr;
  float* df = nullptr;
  _Float16* dh = nullptr;
  CHECK(hipMalloc(&src, raw.size()) == hipSuccess && hipMalloc(&df, n * 4) == hipSuccess &&
        hipMalloc(&dh, n * 2) == hipSuccess);
  CHECK(hipMemcpy(src, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_dequant(QTYPE_MXFP8, src, n, df, nullptr));
  CHECK(quant_dequant_f16(QTYPE_MXFP8, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> vf(n);
  std::vector<_Float16> vh(n);
  CHECK(hipMemcpy(vf.data(), df, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(vh.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  auto host_e4m3 = [](uint8_t c) -> float {
    const uint32_t s = (uint32_t) (c >> 7), exp = (uint32_t) ((c >> 3) & 0x0Fu), man = (uint32_t) (c & 0x07u);
    if (exp == 15u && man == 7u) return std::nanf("");
    const float v = exp == 0u ? std::ldexp((float) man, -9) : std::ldexp((float) (8u + man), (int) exp - 10);
    return s ? -v : v;
  };
  for (uint64_t i = 0; i < n; i++) {
    const uint32_t blk = (uint32_t) (i / kBlkVals), j = (uint32_t) (i % kBlkVals);
    const uint8_t* p = raw.data() + (size_t) blk * kBlkBytes;
    const float want_f = std::ldexp(1.0f, (int) p[0] - 127) * host_e4m3(p[1 + j]);
    uint32_t gfb = 0, wfb = 0;
    std::memcpy(&gfb, &vf[i], 4);
    std::memcpy(&wfb, &want_f, 4);
    if ((wfb & 0x7FFFFFFFu) > 0x7F800000u)
      CHECK((gfb & 0x7FFFFFFFu) > 0x7F800000u);  // both NaN
    else
      CHECK(gfb == wfb);
    const _Float16 want = (_Float16) vf[i];
    uint16_t gb = 0, wb = 0;
    std::memcpy(&gb, &vh[i], 2);
    std::memcpy(&wb, &want, 2);
    if ((wb & 0x7FFFu) > 0x7C00u)
      CHECK((gb & 0x7FFFu) > 0x7C00u);  // both NaN
    else
      CHECK(gb == wb);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  MXFP8 f32+f16 exhaustive (all 256 E8M0 scales x 256 E4M3 codes, %llu values): 0-ULP ok\n",
              (unsigned long long) n);
}

// Round-trip + refusal checks for quant_pack_q4_0 (ggml's Q4_0 layout, codes from the f16 d: max-abs signed scale d = amax / -8,
// codes in 0..15 with low/high nibble split, exact zero-block handling).
static void check_quant_pack_q4_0() {
  CHECK(!quant_pack_q4_0(nullptr, 32, nullptr, nullptr));
  float* df = nullptr;
  uint8_t* dq = nullptr;
  float* dout = nullptr;
  constexpr uint32_t kBlocks = 128, kN = kBlocks * 32;
  CHECK(hipMalloc(&df, kN * 4) == hipSuccess && hipMalloc(&dq, kBlocks * 18) == hipSuccess &&
        hipMalloc(&dout, kN * 4) == hipSuccess);
  CHECK(!quant_pack_q4_0(df, 0, dq, nullptr));
  CHECK(!quant_pack_q4_0(df, 31, dq, nullptr));
  CHECK(!quant_pack_q4_0(df, 33, dq, nullptr));
  CHECK(!quant_pack_q4_0(nullptr, 32, dq, nullptr));
  CHECK(!quant_pack_q4_0(df, 32, nullptr, nullptr));
  std::vector<float> in(kN, 0.0f);
  // Block 0: all zeros; Block 1: exact Q4_0 representable grid (d = 0.25 -> values -2.0 .. +1.75)
  for (int j = 0; j < 32; j++) in[32 + j] = (float) ((j % 16) - 8) * 0.25f;
  // Block 2..127: varied signed magnitudes & signs
  for (uint32_t b = 2; b < kBlocks; b++) {
    const float sc = std::ldexp(1.0f, (int) (b % 11) - 5);
    for (int j = 0; j < 32; j++) in[b * 32 + j] = sc * std::sin((float) (b * 37 + j * 13) * 0.31f);
  }
  CHECK(hipMemcpy(df, in.data(), kN * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(quant_pack_q4_0(df, kN, dq, nullptr));
  CHECK(quant_dequant(QTYPE_Q4_0, dq, kN, dout, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> got(kN);
  CHECK(hipMemcpy(got.data(), dout, kN * 4, hipMemcpyDeviceToHost) == hipSuccess);
  std::vector<uint8_t> raw_got(kBlocks * 18);
  CHECK(hipMemcpy(raw_got.data(), dq, raw_got.size(), hipMemcpyDeviceToHost) == hipSuccess);
  // Exact byte-for-byte check against the host's same quantizer + dequant error bound (<= 1/8 * max_abs)
  for (uint32_t b = 0; b < kBlocks; b++) {
    const float* x = in.data() + b * 32;
    float amax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < 32; i++) {
      const float av = std::fabs(x[i]);
      if (av > amax) amax = av, vmax = x[i];
    }
    const _Float16 dh = (_Float16) (vmax / -8.0f);
    const float df = (float) dh;
    const float id = df != 0.0f ? 1.0f / df : 0.0f;
    uint16_t want_bits = 0, got_bits = 0;
    std::memcpy(&want_bits, &dh, 2);
    std::memcpy(&got_bits, raw_got.data() + b * 18, 2);
    if (vmax == 0.0f) CHECK((got_bits & 0x7FFFu) == 0u);
    else CHECK(got_bits == want_bits);
    for (int j = 0; j < 16; j++) {
      int q0 = (int) std::floor(x[j] * id + 8.5f);
      int q1 = (int) std::floor(x[j + 16] * id + 8.5f);
      q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
      q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
      CHECK(raw_got[b * 18 + 2 + j] == (uint8_t) (q0 | (q1 << 4)));
    }
  }
  // Block 0: exact zero round-trip; Block 1: exact representable grid; Blocks 2..127: <= 1/8 max_abs + f16 scale err
  for (int j = 0; j < 32; j++) CHECK(got[j] == 0.0f);
  for (int j = 0; j < 32; j++) CHECK(std::fabs(got[32 + j] - in[32 + j]) <= 1e-6f);
  for (uint32_t b = 2; b < kBlocks; b++) {
    float mx = 0.0f;
    for (int j = 0; j < 32; j++) mx = std::fmax(mx, std::fabs(in[b * 32 + j]));
    for (int j = 0; j < 32; j++) CHECK(std::fabs(got[b * 32 + j] - in[b * 32 + j]) <= mx * 0.13f + 1e-6f);
  }
  CHECK(hipFree(df) == hipSuccess && hipFree(dq) == hipSuccess && hipFree(dout) == hipSuccess);
  std::printf("  quant_pack_q4_0 refusals + round-trip (%u blocks): ok\n", kBlocks);
}

static void check_bf16r_roundtrip() {
  constexpr uint32_t kRows = 32;
  for (uint32_t cols : {2048u, 3072u, 4096u, 12288u}) {
    const uint64_t n = (uint64_t) kRows * cols;
    std::vector<uint16_t> h(n);
    uint32_t s = 0x12345678u ^ cols;
    for (uint64_t i = 0; i < n; i++) {
      s = s * 1664525u + 1013904223u;
      uint16_t b = (uint16_t) (s >> 16);
      if ((b & 0x7F80u) == 0x7F80u) b &= 0x7F7Fu;
      h[i] = b;
    }
    uint16_t *dw = nullptr, *dr = nullptr, *dip = nullptr;
    float *df1 = nullptr, *df2 = nullptr;
    CHECK(hipMalloc(&dw, n * 2) == hipSuccess && hipMalloc(&dr, n * 2) == hipSuccess &&
          hipMalloc(&dip, n * 2) == hipSuccess && hipMalloc(&df1, n * 4) == hipSuccess &&
          hipMalloc(&df2, n * 4) == hipSuccess);
    CHECK(hipMemcpy(dw, h.data(), n * 2, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dip, h.data(), n * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(quant_repack_bf16r(dw, kRows, cols, dr, nullptr) && quant_repack_bf16r(dip, kRows, cols, dip, nullptr));
    CHECK(quant_dequant(QTYPE_BF16, dw, n, df1, nullptr) && quant_dequant_bf16r(dr, kRows, cols, df2, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint16_t> hr(n), hip_v(n);
    std::vector<uint32_t> f1(n), f2(n);
    CHECK(hipMemcpy(hr.data(), dr, n * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hip_v.data(), dip, n * 2, hipMemcpyDeviceToHost) == hipSuccess && hr == hip_v);
    CHECK(hipMemcpy(f1.data(), df1, n * 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(f2.data(), df2, n * 4, hipMemcpyDeviceToHost) == hipSuccess && f1 == f2);
    CHECK(!quant_repack_bf16r(dw, 15, cols, dr, nullptr) && !quant_repack_bf16r(dw, kRows, 1024, dr, nullptr) &&
          !quant_repack_bf16r(dw, kRows, 2304, dr, nullptr) && !quant_repack_bf16r(dw, kRows, 9216, dr, nullptr) &&
          !quant_repack_bf16r(dw, kRows, 17408, dr, nullptr) && !quant_dequant_bf16r(dr, kRows, 1024, df2, nullptr) &&
          !quant_dequant_bf16r(dr, kRows, 9216, df2, nullptr));
    CHECK(hipFree(dw) == hipSuccess && hipFree(dr) == hipSuccess && hipFree(dip) == hipSuccess &&
          hipFree(df1) == hipSuccess && hipFree(df2) == hipSuccess);
  }
  std::printf("  QUANT_BF16R repack/dequant round-trip (2048/3072/4096/12288) + refusals (incl. 9216): 0-ULP ok\n");
}

// Exhaustive 0-ULP check of QTYPE_F16 across all 65,536 IEEE-754 binary16 bit patterns (+/-0, subnormals, normals,
// +/-Inf, sNaN/qNaN) for both quant_dequant (exact half->float) and quant_dequant_f16 (exact 16-bit identity).
static void check_f16_exhaustive() {
  constexpr uint64_t n = 65536;
  std::vector<uint16_t> raw(n);
  for (uint64_t i = 0; i < n; i++) raw[i] = (uint16_t) i;
  uint16_t* src = nullptr;
  float* df = nullptr;
  uint16_t* dh = nullptr;
  CHECK(hipMalloc(&src, n * 2) == hipSuccess && hipMalloc(&df, n * 4) == hipSuccess &&
        hipMalloc(&dh, n * 2) == hipSuccess);
  CHECK(hipMemcpy(src, raw.data(), n * 2, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(df, 0xA5, n * 4) == hipSuccess && hipMemset(dh, 0xA5, n * 2) == hipSuccess);
  CHECK(quant_known(QTYPE_F16));
  CHECK(quant_dequant(QTYPE_F16, src, n, df, nullptr));
  CHECK(quant_dequant_f16(QTYPE_F16, src, n, dh, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> vf(n);
  std::vector<uint16_t> vh(n);
  CHECK(hipMemcpy(vf.data(), df, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(vh.data(), dh, n * 2, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint64_t i = 0; i < n; i++) {
    _Float16 h;
    std::memcpy(&h, &raw[i], 2);
    const float want = (float) h;
    uint32_t gb = 0, wb = 0;
    std::memcpy(&gb, &vf[i], 4);
    std::memcpy(&wb, &want, 4);
    if ((raw[i] & 0x7FFFu) > 0x7C00u)
      CHECK(std::isnan(vf[i]));
    else
      CHECK(gb == wb);
    CHECK(vh[i] == raw[i]);
  }
  CHECK(hipFree(src) == hipSuccess && hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
  std::printf("  F16 exhaustive (all 65536 binary16 patterns, F32 + F16 identity): 0-ULP ok\n");
}

int main() {
  std::printf("[test_quant_gpu] start\n");
  const char* home = std::getenv("HOME");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_quant_gpu] skipped: no GPU\n");
    return 77;
  }
  CHECK(!quant_known(0) && !quant_known(6) && quant_known(29));  // 6: Q5_0, no row
  CHECK(!quant_dequant(0, nullptr, 8, nullptr, nullptr) && !quant_dequant(99, nullptr, 8, nullptr, nullptr));
  CHECK(!quant_dequant(13, nullptr, 100, nullptr, nullptr) && !quant_dequant(30, nullptr, 9, nullptr, nullptr));
  CHECK(!quant_dequant_f16(0, nullptr, 8, nullptr, nullptr) && !quant_dequant_f16(16, nullptr, 100, nullptr, nullptr));
  std::printf("  refusals: F32 and unknown types, values not whole blocks\n");
  check_q4_0_f16_exhaustive();
  check_f16_exhaustive();
  check_quant_pack_q4_0();
  check_bf16r_roundtrip();
  check_q2_0_f16_exhaustive();
  check_mxfp4_f16_exhaustive();
  check_mxfp8_f16_exhaustive();
  // every type the table decodes; each with a reference file checked, the others named (a model holds some types)
  uint64_t total = 0;
  int checked = 0;
  std::string missing;
  for (uint32_t id = 0; id < kSweep; id++) {
    const QTypeInfo* t = qtype_info(id);
    if (!t || !(t->paths & QTYPE_DECODE)) continue;
    char path[512];
    std::snprintf(path, sizeof path, "%s/osmos-oracle/dequant/%s.bin", home ? home : "", t->name);
    Ref r;
    if (!load(path, &r)) {
      missing += std::string(" ") + t->name;
      continue;
    }
    CHECK(r.type == id);
    check(t->name, r);
    total += r.values.size();
    checked++;
  }
  // a reference for a type a file may hold that the table does not decode: a type a model of ours ships in (Q4_0,
  // vibes-flash's) the GPU cannot read yet - a failure, not a skip
  for (uint32_t id = 0; id < kSweep; id++) {
    const QTypeInfo* t = qtype_info(id);
    if (!t || (t->paths & QTYPE_DECODE) || !(t->paths & QTYPE_FILE)) continue;
    char path[512];
    std::snprintf(path, sizeof path, "%s/osmos-oracle/dequant/%s.bin", home ? home : "", t->name);
    Ref r;
    if (load(path, &r)) {
      std::fprintf(stderr, "  %s: a reference file, and the table does not decode it\n", t->name);
      std::exit(1);
    }
  }
  if (!checked) {
    std::printf("[test_quant_gpu] skipped: no reference in ~/osmos-oracle/dequant (oracle/dequant_ref.py)\n");
    return 77;
  }
  if (!missing.empty()) std::printf("  NOT CHECKED (no reference file: a model without them):%s\n", missing.c_str());
  std::printf("[test_quant_gpu] ok: %llu values\n", (unsigned long long) total);
  return 0;
}
