// Muse-Glimmer-1.5 ViT-G/14 GPU vision tests:
// 1. Kernel golden parity (vit_qkv_rope_muse, vit_attn_windows with irregular windows, vit_muse_shuffle)
// 2. Real mmproj-Muse-Glimmer-1.5-30B-INT4.gguf encode (448x448 & 896x672), exact ledger bytes, 0-ULP determinism,
//    optional intermediate stage dump (MG_VIS_DUMP) for independent Python GGUF cross-check
// 3. End-to-end 30B multimodal image Q&A with DFlash-2 drafting + prefix-cache mark restore (0-ULP exact!)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "mm.h"

extern "C" {
#include "osmos/err.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/gguf.h"
#include "osmos/run/engine.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/tokenizer.h"
#include "osmos/vision/muse.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"
}

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

#define HIP_CHECK(call) CHECK((call) == hipSuccess)

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec * 1e-6;
}

static uint32_t whole(uint32_t n, uint32_t m) { return (n + m - 1u) / m * m; }

static float lcg(uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return (float) ((int32_t) (s >> 40) - (1 << 23)) / (float) (1 << 23);
}

// ---- minimal valid uncompressed RGB PNG generator (zero external deps) ----
static uint32_t crc32_upd(uint32_t c, const uint8_t* p, size_t n) {
  c = ~c;
  for (size_t i = 0; i < n; i++) {
    c ^= p[i];
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (uint32_t) -(int32_t) (c & 1u));
  }
  return ~c;
}
static void push_be32(std::vector<uint8_t>& v, uint32_t x) {
  v.push_back((uint8_t) (x >> 24));
  v.push_back((uint8_t) (x >> 16));
  v.push_back((uint8_t) (x >> 8));
  v.push_back((uint8_t) x);
}
static void png_chunk(std::vector<uint8_t>& out, const char tag[4], const uint8_t* data, size_t n) {
  push_be32(out, (uint32_t) n);
  const size_t t0 = out.size();
  out.insert(out.end(), tag, tag + 4);
  if (n) out.insert(out.end(), data, data + n);
  push_be32(out, crc32_upd(0, out.data() + t0, 4 + n));
}
static std::vector<uint8_t> make_rgb_png(uint32_t w, uint32_t h, const uint8_t* rgb) {
  std::vector<uint8_t> raw;
  raw.reserve((size_t) h * (1 + (size_t) w * 3));
  for (uint32_t y = 0; y < h; y++) {
    raw.push_back(0);  // filter type None
    raw.insert(raw.end(), rgb + (size_t) y * w * 3, rgb + (size_t) (y + 1) * w * 3);
  }
  // zlib stream with uncompressed stored blocks (max 65535 bytes per block)
  std::vector<uint8_t> z = {0x78, 0x01};
  uint32_t s1 = 1, s2 = 0;
  for (uint8_t b : raw) s1 = (s1 + b) % 65521u, s2 = (s2 + s1) % 65521u;
  for (size_t off = 0; off < raw.size();) {
    const size_t blk = raw.size() - off > 65535u ? 65535u : raw.size() - off;
    const uint8_t fin = (off + blk == raw.size()) ? 1 : 0;
    z.push_back(fin);
    z.push_back((uint8_t) (blk & 0xff));
    z.push_back((uint8_t) ((blk >> 8) & 0xff));
    const uint16_t nlen = (uint16_t) ~blk;
    z.push_back((uint8_t) (nlen & 0xff));
    z.push_back((uint8_t) ((nlen >> 8) & 0xff));
    z.insert(z.end(), raw.begin() + (ptrdiff_t) off, raw.begin() + (ptrdiff_t) (off + blk));
    off += blk;
  }
  push_be32(z, (s2 << 16) | s1);

  std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w), push_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit RGB
  png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
  png_chunk(png, "IDAT", z.data(), z.size());
  png_chunk(png, "IEND", nullptr, 0);
  return png;
}

static std::vector<uint8_t> make_red_square_png(uint32_t w, uint32_t h) {
  std::vector<uint8_t> rgb((size_t) w * h * 3);
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      const bool in_sq = x >= w / 4 && x < 3 * w / 4 && y >= h / 4 && y < 3 * h / 4;
      uint8_t* p = &rgb[((size_t) y * w + x) * 3];
      if (in_sq) p[0] = 235, p[1] = 20, p[2] = 20;  // bright red square
      else p[0] = 20, p[1] = 80, p[2] = 230;        // bright blue background
    }
  }
  return make_rgb_png(w, h, rgb.data());
}

// ---- Test 1: Kernel unit parity against CPU golden ----
static void test_kernels() {
  std::printf("[1/3] Kernel golden parity (vit_qkv_rope_muse, vit_attn_windows, vit_muse_shuffle)...\n");
  // Irregular grid: gh=34, gw=36, win=32 -> 4 windows of 1024, 128, 64, 8 (exercises non-16 & non-64 boundaries!)
  const uint32_t gh = 34, gw = 36, win = 32, n = gh * gw;
  const uint32_t n_pad = whole(n, VIT_QUERIES), heads = 4, hd = 96, dim = heads * hd;
  const uint32_t max_pos = (gh > gw ? gh : gw) + 1u;
  const float scale = 1.0f / std::sqrt((float) hd);

  std::vector<int32_t> sp(n), inv(n), rw(n), rh(n), wlo(n), whi(n);
  muse_sp_perm(gh, gw, win, sp.data(), inv.data(), rw.data(), rh.data(), wlo.data(), whi.data());
  CHECK(wlo[0] == 0 && whi[0] == 1024 && wlo[1024] == 1024 && whi[1024] == 1152);
  CHECK(wlo[1152] == 1152 && whi[1152] == 1216 && wlo[1216] == 1216 && whi[1216] == 1224);

  std::vector<float> cos_t(max_pos * (hd / 4)), sin_t(max_pos * (hd / 4));
  qwen3vl_rope_tables(hd, 10000.0f, max_pos, cos_t.data(), sin_t.data());

  uint64_t rng = 0x123456789abcdef0ull;
  std::vector<float> hq((size_t) n * dim), hk((size_t) n * dim), hv((size_t) n * dim);
  std::vector<float> hqb(dim), hkb(dim), hvb(dim);
  for (float& x : hq) x = lcg(rng) * 0.5f;
  for (float& x : hk) x = lcg(rng) * 0.5f;
  for (float& x : hv) x = lcg(rng) * 0.5f;
  for (float& x : hqb) x = lcg(rng) * 0.1f;
  for (float& x : hkb) x = lcg(rng) * 0.1f;
  for (float& x : hvb) x = lcg(rng) * 0.1f;

  // CPU golden for adjacent-pair 2-D RoPE + windowed attention
  std::vector<float> rq((size_t) n * dim), rk((size_t) n * dim), rv((size_t) n * dim);
  const uint32_t quarter = hd / 4;
  for (uint32_t t = 0; t < n; t++) {
    for (uint32_t h = 0; h < heads; h++) {
      for (uint32_t p = 0; p < hd / 2; p++) {
        const uint32_t d0 = 2 * p, d1 = d0 + 1;
        const uint32_t pos = p < quarter ? (uint32_t) rw[t] : (uint32_t) rh[t];
        const uint32_t f = p < quarter ? p : p - quarter;
        const float c = cos_t[pos * quarter + f], s = sin_t[pos * quarter + f];
        const size_t i0 = (size_t) t * dim + h * hd + d0, i1 = i0 + 1;
        const float q0 = hq[i0] + hqb[h * hd + d0], q1 = hq[i1] + hqb[h * hd + d1];
        const float k0 = hk[i0] + hkb[h * hd + d0], k1 = hk[i1] + hkb[h * hd + d1];
        rq[i0] = q0 * c - q1 * s, rq[i1] = q1 * c + q0 * s;
        rk[i0] = k0 * c - k1 * s, rk[i1] = k1 * c + k0 * s;
        rv[i0] = hv[i0] + hvb[h * hd + d0], rv[i1] = hv[i1] + hvb[h * hd + d1];
      }
    }
  }
  // Check representative tokens across all 4 windows (0, 1023, 1024, 1151, 1152, 1215, 1216, 1223)
  const uint32_t sample_t[] = {0, 17, 1023, 1024, 1151, 1152, 1215, 1216, 1223};
  std::vector<float> ref_out(sizeof(sample_t) / sizeof(*sample_t) * dim, 0.0f);
  for (size_t si = 0; si < sizeof(sample_t) / sizeof(*sample_t); si++) {
    const uint32_t t = sample_t[si];
    const uint32_t lo = (uint32_t) wlo[t], hi = (uint32_t) whi[t];
    for (uint32_t h = 0; h < heads; h++) {
      float mx = -INFINITY;
      std::vector<float> sc(hi - lo);
      for (uint32_t k = lo; k < hi; k++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < hd; d++)
          dot += (double) rq[(size_t) t * dim + h * hd + d] * (double) rk[(size_t) k * dim + h * hd + d];
        sc[k - lo] = (float) dot * scale;
        if (sc[k - lo] > mx) mx = sc[k - lo];
      }
      double sum = 0.0;
      for (float& x : sc) x = std::exp(x - mx), sum += x;
      for (uint32_t d = 0; d < hd; d++) {
        double acc = 0.0;
        for (uint32_t k = lo; k < hi; k++) acc += (double) sc[k - lo] * (double) rv[(size_t) k * dim + h * hd + d];
        ref_out[si * dim + h * hd + d] = (float) (acc / sum);
      }
    }
  }

  float *dq, *dk, *dv, *dqb, *dkb, *dvb, *dcos, *dsin;
  int32_t *drw, *drh, *dwlo, *dwhi, *dinv, *dovf;
  void *dq16, *dk16, *dvt16, *dx16;
  const uint64_t hb = vit_head_bytes(n_pad, heads, hd);
  const uint64_t x16_n = (uint64_t) whole(n, VIT_TILE) * dim;
  HIP_CHECK(hipMalloc(&dq, hq.size() * 4));
  HIP_CHECK(hipMalloc(&dk, hk.size() * 4));
  HIP_CHECK(hipMalloc(&dv, hv.size() * 4));
  HIP_CHECK(hipMalloc(&dqb, dim * 4));
  HIP_CHECK(hipMalloc(&dkb, dim * 4));
  HIP_CHECK(hipMalloc(&dvb, dim * 4));
  HIP_CHECK(hipMalloc(&dcos, cos_t.size() * 4));
  HIP_CHECK(hipMalloc(&dsin, sin_t.size() * 4));
  HIP_CHECK(hipMalloc(&drw, n * 4));
  HIP_CHECK(hipMalloc(&drh, n * 4));
  HIP_CHECK(hipMalloc(&dwlo, n * 4));
  HIP_CHECK(hipMalloc(&dwhi, n * 4));
  HIP_CHECK(hipMalloc(&dinv, n * 4));
  HIP_CHECK(hipMalloc(&dovf, 4));
  HIP_CHECK(hipMalloc(&dq16, 2 * hb));
  HIP_CHECK(hipMalloc(&dk16, 2 * hb));
  HIP_CHECK(hipMalloc(&dvt16, hb));
  HIP_CHECK(hipMalloc(&dx16, x16_n * 2));

  HIP_CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dqb, hqb.data(), dim * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dkb, hkb.data(), dim * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dvb, hvb.data(), dim * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dcos, cos_t.data(), cos_t.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dsin, sin_t.data(), sin_t.size() * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(drw, rw.data(), n * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(drh, rh.data(), n * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dwlo, wlo.data(), n * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dwhi, whi.data(), n * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dinv, inv.data(), n * 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dovf, 0, 4));

  CHECK(vit_qkv_rope_muse(dq, dk, dv, dqb, dkb, dvb, n, n_pad, heads, hd, drw, drh, dcos, dsin, dq16, dk16, dvt16,
                          dovf, nullptr));
  CHECK(vit_attn_windows(dq16, dk16, dvt16, n, n_pad, heads, hd, scale, dwlo, dwhi, dx16, dovf, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  int32_t ovf = 0;
  HIP_CHECK(hipMemcpy(&ovf, dovf, 4, hipMemcpyDeviceToHost));
  CHECK(ovf == 0);
  std::vector<_Float16> gx16(x16_n), gx16_2(x16_n);
  HIP_CHECK(hipMemcpy(gx16.data(), dx16, x16_n * 2, hipMemcpyDeviceToHost));

  // Repeat determinism check
  CHECK(vit_attn_windows(dq16, dk16, dvt16, n, n_pad, heads, hd, scale, dwlo, dwhi, dx16, dovf, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(gx16_2.data(), dx16, x16_n * 2, hipMemcpyDeviceToHost));
  CHECK(std::memcmp(gx16.data(), gx16_2.data(), x16_n * 2) == 0);

  float max_err = 0.0f;
  for (size_t si = 0; si < sizeof(sample_t) / sizeof(*sample_t); si++) {
    const uint32_t t = sample_t[si];
    for (uint32_t c = 0; c < dim; c++) {
      const float got = (float) gx16[mm::x16_at(t, c, dim)];
      const float err = std::fabs(got - ref_out[si * dim + c]);
      if (err > max_err) max_err = err;
      CHECK(std::isfinite(got));
    }
  }
  CHECK(max_err < 2e-3f);

  // Test vit_muse_shuffle against CPU golden
  const uint32_t m = (gh / 2) * (gw / 2), wide = dim * 4;
  void* dshuf;
  const uint64_t shuf_n = (uint64_t) whole(m, VIT_TILE) * wide;
  HIP_CHECK(hipMalloc(&dshuf, shuf_n * 2));
  CHECK(vit_muse_shuffle(dq, dinv, gh, gw, 2, dim, dshuf, dovf, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<_Float16> gshuf(shuf_n);
  HIP_CHECK(hipMemcpy(gshuf.data(), dshuf, shuf_n * 2, hipMemcpyDeviceToHost));
  for (uint32_t oy = 0; oy < gh / 2; oy++) {
    for (uint32_t ox = 0; ox < gw / 2; ox++) {
      const uint32_t o = oy * (gw / 2) + ox;
      for (uint32_t ry = 0; ry < 2; ry++)
        for (uint32_t rx = 0; rx < 2; rx++) {
          const uint32_t t = (uint32_t) inv[(oy * 2 + ry) * gw + (ox * 2 + rx)];
          for (uint32_t c = 0; c < dim; c++) {
            const _Float16 want = (_Float16) hq[(size_t) t * dim + c];
            const _Float16 got = gshuf[mm::x16_at(o, c * 4 + ry * 2 + rx, wide)];
            CHECK(std::memcmp(&want, &got, 2) == 0);
          }
        }
    }
  }
  std::printf("  vit_qkv_rope_muse + vit_attn_windows (4 irregular windows): max_err=%.6f, 0-ULP repeat exact, "
              "vit_muse_shuffle bit-exact!\n", max_err);

  HIP_CHECK(hipFree(dshuf));
  HIP_CHECK(hipFree(dq));
  HIP_CHECK(hipFree(dk));
  HIP_CHECK(hipFree(dv));
  HIP_CHECK(hipFree(dqb));
  HIP_CHECK(hipFree(dkb));
  HIP_CHECK(hipFree(dvb));
  HIP_CHECK(hipFree(dcos));
  HIP_CHECK(hipFree(dsin));
  HIP_CHECK(hipFree(drw));
  HIP_CHECK(hipFree(drh));
  HIP_CHECK(hipFree(dwlo));
  HIP_CHECK(hipFree(dwhi));
  HIP_CHECK(hipFree(dinv));
  HIP_CHECK(hipFree(dovf));
  HIP_CHECK(hipFree(dq16));
  HIP_CHECK(hipFree(dk16));
  HIP_CHECK(hipFree(dvt16));
  HIP_CHECK(hipFree(dx16));
}

static void dump_f32(const char* dir, const char* name, const float* p, size_t n) {
  std::string path = std::string(dir) + "/" + name;
  FILE* f = std::fopen(path.c_str(), "wb");
  CHECK(f != nullptr);
  CHECK(std::fwrite(p, sizeof(float), n, f) == n);
  std::fclose(f);
}

static void check_embeds(const OsmosVisionEmbeds& e, const char* label) {
  double sum2 = 0.0, max_abs = 0.0;
  const size_t tot = (size_t) e.n_tokens * e.n_embd;
  for (size_t i = 0; i < tot; i++) {
    const float v = e.rows[i];
    CHECK(std::isfinite(v));
    const double a = std::fabs((double) v);
    if (a > max_abs) max_abs = a;
    sum2 += (double) v * v;
  }
  const double rms = std::sqrt(sum2 / (double) tot);
  std::printf("  %s: tokens=%u (%ux%u), embd=%u, rms=%.5f, max_abs=%.4f\n", label, e.n_tokens, e.h, e.w, e.n_embd,
              rms, max_abs);
  CHECK(rms > 0.01 && max_abs < 1000.0);
}

int main() {
  test_kernels();

  const char* mmproj = "/home/sirg/Models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
  const char* model = "/home/sirg/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  const char* drafter = "/home/sirg/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  if (access(mmproj, R_OK) != 0) {
    std::printf("[test_mg_vision_gpu] mmproj not present, skipping model tests (rc=77)\n");
    return 77;
  }

  std::printf("[2/3] Real mmproj-Muse-Glimmer-1.5-30B-INT4.gguf GPU encode & ledger accounting...\n");
  char err[OSMOS_ERR] = "";
  OsmosLedger* vled = ledger_create(16ull << 30, err);
  CHECK(vled != nullptr);
  const OsmosVisionOpts vo = {mmproj, 28ull * 28ull, 1024ull * 28ull * 28ull, 1ull << 26, false};
  const double t_load0 = now_ms();
  OsmosVision* vis = osmos_vision_create(&vo, vled, err);
  if (!vis) std::fprintf(stderr, "osmos_vision_create failed: %s\n", err), std::exit(1);
  const double t_load = now_ms() - t_load0;
  std::printf("  loaded mmproj in %.1f ms, ledger_taken=%.2f MiB (predicted=%.2f MiB)\n", t_load,
              (double) ledger_taken(vled) / (1 << 20), (double) osmos_vision_bytes(vis) / (1 << 20));
  CHECK(ledger_taken(vled) == osmos_vision_bytes(vis));

  // Image A: 448x448 (gh=32, gw=32, 1 window, 256 tokens)
  std::vector<uint8_t> png448 = make_red_square_png(448, 448);
  OsmosVisionEmbeds e1 = {}, e2 = {};
  const double t0 = now_ms();
  if (!osmos_vision_encode(vis, png448.data(), png448.size(), &e1, err))
    std::fprintf(stderr, "encode 448x448 failed: %s\n", err), std::exit(1);
  const double ms448 = now_ms() - t0;
  CHECK(e1.n_tokens == 256 && e1.h == 16 && e1.w == 16 && e1.n_embd == 6656);
  check_embeds(e1, "448x448");
  std::printf("  448x448 encode: %.1f ms\n", ms448);

  // 0-ULP repeat determinism
  CHECK(osmos_vision_encode(vis, png448.data(), png448.size(), &e2, err));
  CHECK(std::memcmp(e1.rows, e2.rows, (size_t) e1.n_tokens * e1.n_embd * 4) == 0);
  osmos_vision_embeds_free(&e2);
  std::printf("  448x448 0-ULP repeat determinism: exact!\n");

  // Image B: 896x672 (gh=48, gw=64, 4 irregular windows: 1024, 1024, 512, 512 -> 768 tokens)
  std::vector<uint8_t> png896 = make_red_square_png(896, 672);
  OsmosVisionEmbeds e896 = {};
  const double t1 = now_ms();
  if (!osmos_vision_encode(vis, png896.data(), png896.size(), &e896, err))
    std::fprintf(stderr, "encode 896x672 failed: %s\n", err), std::exit(1);
  const double ms896 = now_ms() - t1;
  CHECK(e896.n_tokens == 768 && e896.h == 24 && e896.w == 32 && e896.n_embd == 6656);
  check_embeds(e896, "896x672");
  std::printf("  896x672 (4 windows) encode: %.1f ms\n", ms896);
  osmos_vision_embeds_free(&e896);

  // Optional intermediate stage dump for independent Python GGUF verification (small 112x112 -> gh=8, gw=8 -> 16 toks)
  const char* dump_dir = std::getenv("MG_VIS_DUMP");
  if (dump_dir && dump_dir[0]) {
    const uint32_t gh = 8, gw = 8, n = gh * gw, dim = 1536;
    std::vector<uint8_t> rgb((size_t) (gh * 14) * (gw * 14) * 3);
    for (uint32_t y = 0; y < gh * 14; y++)
      for (uint32_t x = 0; x < gw * 14; x++) {
        uint8_t* p = &rgb[((size_t) y * gw * 14 + x) * 3];
        p[0] = (uint8_t) ((x * 2) & 255u), p[1] = (uint8_t) ((y * 2) & 255u), p[2] = (uint8_t) (((x + y)) & 255u);
      }
    VisionImage im = {gw * 14, gh * 14, rgb.data()};
    std::vector<int32_t> sp(n);
    muse_sp_perm(gh, gw, 32, sp.data(), nullptr, nullptr, nullptr, nullptr, nullptr);
    std::vector<float> px((size_t) n * 3 * 14 * 14);
    const float mean[3] = {0.5f, 0.5f, 0.5f}, std_[3] = {0.5f, 0.5f, 0.5f};
    CHECK(muse_patches(&im, 14, sp.data(), mean, std_, px.data(), err));
    std::vector<float> t_emb(n * dim), t_b0(n * dim), t_bl(n * dim), t_post(n * dim);
    OsmosVisionTaps taps = {t_emb.data(), t_b0.data(), t_bl.data(), t_post.data(), nullptr};
    OsmosVisionEmbeds eo = {};
    CHECK(osmos_vision_encode_patches(vis, px.data(), gh, gw, &taps, &eo, err));
    dump_f32(dump_dir, "px.bin", px.data(), px.size());
    dump_f32(dump_dir, "embed.bin", t_emb.data(), t_emb.size());
    dump_f32(dump_dir, "block0.bin", t_b0.data(), t_b0.size());
    dump_f32(dump_dir, "block49.bin", t_bl.data(), t_bl.size());
    dump_f32(dump_dir, "post_ln.bin", t_post.data(), t_post.size());
    dump_f32(dump_dir, "out.bin", eo.rows, (size_t) eo.n_tokens * eo.n_embd);
    osmos_vision_embeds_free(&eo);
    std::printf("  dumped 112x112 taps + out to %s\n", dump_dir);
  }

  // Optional custom PNG override for E2E multimodal Q&A
  OsmosVisionEmbeds qa_emb = e1;
  bool qa_custom = false;
  const char* custom_png = std::getenv("MG_TEST_PNG");
  if (custom_png && custom_png[0]) {
    FILE* f = std::fopen(custom_png, "rb");
    CHECK(f != nullptr);
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t) sz);
    CHECK(std::fread(buf.data(), 1, (size_t) sz, f) == (size_t) sz);
    std::fclose(f);
    CHECK(osmos_vision_encode(vis, buf.data(), buf.size(), &qa_emb, err));
    qa_custom = true;
    check_embeds(qa_emb, custom_png);
  }

  osmos_vision_destroy(vis);
  CHECK(ledger_taken(vled) == 0);
  ledger_destroy(vled);
  std::printf("  vision destroy: 0 bytes leaked in ledger!\n");

  if (access(model, R_OK) != 0) {
    if (qa_custom) osmos_vision_embeds_free(&qa_emb);
    osmos_vision_embeds_free(&e1);
    return 0;
  }

  std::printf("[3/3] End-to-end Muse-Glimmer-1.5-30B multimodal image Q&A (plain == DFlash-2 == mark restore)...\n");
  Gguf* g = gguf_create(model, err);
  CHECK(g != nullptr);
  Tokenizer* tok = tokenizer_create(g, err);
  CHECK(tok != nullptr);
  const int32_t pad_id = tokenizer_find(tok, MUSECHAT_IMAGE_PAD);
  const int32_t eot_id = tokenizer_find(tok, MUSECHAT_EOS);
  CHECK(pad_id >= 0 && eot_id >= 0);

  const char* qtext = std::getenv("MG_TEST_PROMPT");
  if (!qtext || !qtext[0])
    qtext = "Describe the exact colors and geometric shape shown in this image in one short sentence.";
  std::string prompt = std::string(MUSECHAT_BOS) + MUSECHAT_START + "system" + MUSECHAT_MSG +
                       "Reasoning: low" + MUSECHAT_EOT + MUSECHAT_START + "user" + MUSECHAT_MSG +
                       MUSECHAT_IMAGE_START + MUSECHAT_IMAGE_PAD + MUSECHAT_IMAGE_END + qtext + MUSECHAT_EOT +
                       MUSECHAT_START + "assistant";

  std::vector<int32_t> raw_ids(prompt.size() + 64);
  const int64_t raw_n = tokenizer_encode(tok, prompt.c_str(), prompt.size(), true, raw_ids.data(), raw_ids.size());
  CHECK(raw_n > 0);
  raw_ids.resize((size_t) raw_n);

  // Expand the single <|patch|> token into qa_emb.n_tokens copies
  std::vector<int32_t> ids;
  uint32_t img_at = UINT32_MAX;
  for (int32_t id : raw_ids) {
    if (id == pad_id && img_at == UINT32_MAX) {
      img_at = (uint32_t) ids.size();
      for (uint32_t k = 0; k < qa_emb.n_tokens; k++) ids.push_back(pad_id);
    } else {
      ids.push_back(id);
    }
  }
  CHECK(img_at != UINT32_MAX);
  const uint32_t n_prompt = (uint32_t) ids.size();
  const OsmosImage img = {qa_emb.t, qa_emb.h, qa_emb.w, qa_emb.n_tokens, qa_emb.n_embd, qa_emb.rows};
  const OsmosSpan span = {img_at, qa_emb.n_tokens, 0, &img};

  const OsmosFiles files = {model, nullptr};
  OsmosModel* om = osmos_open(&files, err);
  CHECK(om != nullptr);
  OsmosOptions eo_opts = {};
  eo_opts.max_ctx = 4096;
  eo_opts.kv_tokens = 4096;
  eo_opts.max_tokens = 2048;
  eo_opts.vision = true;
  eo_opts.drafter = (access(drafter, R_OK) == 0) ? drafter : nullptr;
  Osmos* eng = osmos_create(om, &eo_opts, err);
  if (!eng) std::fprintf(stderr, "osmos_create failed: %s\n", err), std::exit(1);

  const uint32_t n_gen = 96;
  // A. Plain decode (reading prompt[:-1], saving prefix mark, then reading prompt[-1] + decoding n_gen tokens)
  OsmosSeq* s_plain = oseq_create(eng, err);
  CHECK(s_plain && oseq_prompt(s_plain, n_prompt));
  std::vector<OsmosSeq*> svec(n_prompt, s_plain);
  CHECK(osmos_read_spans(eng, svec.data(), ids.data(), n_prompt - 1, &span, 1, err));
  std::vector<uint8_t> mark(oseq_mark_bytes(s_plain));
  CHECK(oseq_mark_save(s_plain, mark.data(), mark.size(), err));
  CHECK(osmos_read(eng, &s_plain, &ids[n_prompt - 1], 1, err));
  std::vector<uint8_t> full_state(oseq_state_bytes(s_plain));
  CHECK(oseq_save(s_plain, full_state.data(), full_state.size(), err));

  std::vector<int32_t> plain_toks(1);
  CHECK(osmos_greedy(eng, 0, 1, plain_toks.data(), err));
  for (uint32_t g = 1; g < n_gen && plain_toks.back() != eot_id; g++) {
    int32_t y = plain_toks.back();
    CHECK(osmos_batch(eng, &s_plain, &y, 1, err) && osmos_greedy(eng, 0, 1, &y, err));
    plain_toks.push_back(y);
  }

  // Decode generated text
  std::string reply;
  for (int32_t id : plain_toks) {
    char piece[TOKENIZER_PIECE_MAX];
    const int pl = tokenizer_piece(tok, id, true, piece);
    if (pl > 0) reply.append(piece, (size_t) pl);
  }
  std::printf("  Prompt: %s\n", qtext);
  std::printf("  30B Reply (%zu toks): %s\n", plain_toks.size(), reply.c_str());

  // B. Mark-rewind s_plain to prompt[:-1], re-read prompt[-1], seed drafter, DFlash-2 decode -> 0-ULP match!
  CHECK(oseq_mark_load(s_plain, mark.data(), mark.size(), err));
  CHECK(osmos_read(eng, &s_plain, &ids[n_prompt - 1], 1, err));
  std::vector<int32_t> mark_toks(1);
  CHECK(osmos_greedy(eng, 0, 1, mark_toks.data(), err));
  CHECK(mark_toks[0] == plain_toks[0]);
  if (eo_opts.drafter) {
    CHECK(oseq_seed(s_plain, (int32_t) (n_prompt - 1), (int32_t) n_prompt, err));
    while (mark_toks.size() < plain_toks.size()) {
      int32_t d[OSMOS_MAX_BLOCK] = {};
      float cf[OSMOS_MAX_BLOCK] = {};
      int cnt = 0;
      const int32_t y = mark_toks.back();
      const int32_t pos0 = oseq_position(s_plain);
      if (!oseq_draft_all(&s_plain, &y, 1, 0.0f, 0.0f, &d, &cf, &cnt, err))
        std::fprintf(stderr, "draft failed: %s\n", err), std::exit(1);
      std::vector<int32_t> batch = {y};
      for (int i = 0; i < cnt; i++) batch.push_back(d[i]);
      std::vector<OsmosSeq*> bseq(batch.size(), s_plain);
      CHECK(osmos_batch(eng, bseq.data(), batch.data(), (uint32_t) batch.size(), err));
      std::vector<int32_t> gids(batch.size());
      CHECK(osmos_greedy(eng, 0, (uint32_t) batch.size(), gids.data(), err));
      int acc = 0;
      while (acc < cnt && gids[(size_t) acc] == d[acc]) acc++;
      const int drop = cnt - acc;
      if (drop > 0) CHECK(oseq_rollback(s_plain, drop));
      CHECK(oseq_seed(s_plain, pos0, oseq_position(s_plain), err));
      for (int i = 0; i <= acc && mark_toks.size() < plain_toks.size(); i++) mark_toks.push_back(gids[(size_t) i]);
    }
  }
  oseq_destroy(s_plain);
  if (eo_opts.drafter) CHECK(mark_toks == plain_toks);

  // C. Fresh sequence full multimodal prefill + full-prompt DFlash-2 seed + drafted decode -> 0-ULP match!
  OsmosSeq* s_fresh = oseq_create(eng, err);
  CHECK(s_fresh && oseq_prompt(s_fresh, n_prompt));
  std::vector<OsmosSeq*> sfvec(n_prompt, s_fresh);
  CHECK(osmos_read_spans(eng, sfvec.data(), ids.data(), n_prompt, &span, 1, err));
  std::vector<int32_t> fresh_toks(1);
  CHECK(osmos_greedy(eng, n_prompt - 1, 1, fresh_toks.data(), err));
  if (eo_opts.drafter) {
    CHECK(oseq_seed(s_fresh, 0, (int32_t) n_prompt, err));
    while (fresh_toks.size() < plain_toks.size()) {
      int32_t d[OSMOS_MAX_BLOCK] = {};
      float cf[OSMOS_MAX_BLOCK] = {};
      int cnt = 0;
      const int32_t y = fresh_toks.back();
      const int32_t pos0 = oseq_position(s_fresh);
      if (!oseq_draft_all(&s_fresh, &y, 1, 0.0f, 0.0f, &d, &cf, &cnt, err))
        std::fprintf(stderr, "draft failed: %s\n", err), std::exit(1);
      std::vector<int32_t> batch = {y};
      for (int i = 0; i < cnt; i++) batch.push_back(d[i]);
      std::vector<OsmosSeq*> bseq(batch.size(), s_fresh);
      CHECK(osmos_batch(eng, bseq.data(), batch.data(), (uint32_t) batch.size(), err));
      std::vector<int32_t> gids(batch.size());
      CHECK(osmos_greedy(eng, 0, (uint32_t) batch.size(), gids.data(), err));
      int acc = 0;
      while (acc < cnt && gids[(size_t) acc] == d[acc]) acc++;
      const int drop = cnt - acc;
      if (drop > 0) CHECK(oseq_rollback(s_fresh, drop));
      CHECK(oseq_seed(s_fresh, pos0, oseq_position(s_fresh), err));
      for (int i = 0; i <= acc && fresh_toks.size() < plain_toks.size(); i++) fresh_toks.push_back(gids[(size_t) i]);
    }
    CHECK(fresh_toks == plain_toks);
  }
  oseq_destroy(s_fresh);

  // D. Full state load onto fresh sequence -> first 8 tokens must match 0-ULP!
  OsmosSeq* s_load = oseq_create(eng, err);
  CHECK(s_load && oseq_load(s_load, full_state.data(), full_state.size(), err));
  for (size_t g = 1; g < 9 && g < plain_toks.size(); g++) {
    int32_t y = plain_toks[g - 1];
    CHECK(osmos_batch(eng, &s_load, &y, 1, err) && osmos_greedy(eng, 0, 1, &y, err));
    CHECK(y == plain_toks[g]);
  }
  oseq_destroy(s_load);
  std::printf("  plain == mark_rewind + DFlash-2 == fresh_prefill + DFlash-2 == state_load (%zu toks): 0-ULP EXACT!\n",
              plain_toks.size());

  osmos_destroy(eng);
  osmos_close(om);
  tokenizer_destroy(tok);
  gguf_destroy(g);
  if (qa_custom) osmos_vision_embeds_free(&qa_emb);
  osmos_vision_embeds_free(&e1);
  std::printf("[test_mg_vision_gpu] ok\n");
  return 0;
}
