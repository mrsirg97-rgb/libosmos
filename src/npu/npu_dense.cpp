// Universal shape-agnostic, format-agnostic AMD XDNA 2 dense GEMM runtime (include/osmos/npu/npu_dense.h).
// Built only with NPU=1; links XRT (libxrt_coreutil) and standalone C++ TXN emitter (npu_atb_txn.cpp).
// SCOPE.md: all GPU allocations tracked via borrowed OsmosLedger; fail closed loudly with zero leaks.
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <unordered_map>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

#include "npu_atb_txn.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/npu_atb_pack.h"
#include "osmos/gpu/quant.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "osmos/npu/npu_dense.h"
#include "osmos/run/gpu.h"
}

namespace {

constexpr uint64_t kVirtABytes = 256ull * 1024 * 1024 * 4;  // 1 GiB virtual TXN bound
constexpr uint64_t kVirtWBytes = 256ull * 1024 * 1024 * 4;  // 1 GiB virtual TXN bound
constexpr uint64_t kVirtCBytes = 512ull * 1024 * 1024 * 4;  // 2 GiB virtual TXN bound

struct Dma {
  void* d = nullptr;
  uint64_t bytes = 0;
  uint64_t off = 0;
  int fd = -1;
  xrt::bo bo;
};

struct TxnKey {
  int32_t m_waves, k_steps, n_waves, n_stride;
  bool operator==(const TxnKey& o) const {
    return m_waves == o.m_waves && k_steps == o.k_steps && n_waves == o.n_waves && n_stride == o.n_stride;
  }
};

struct TxnKeyHash {
  size_t operator()(const TxnKey& k) const {
    uint64_t h = (uint64_t)(uint32_t)k.m_waves * 0x9e3779b97f4a7c15ull;
    h ^= (uint64_t)(uint32_t)k.k_steps * 0xbf58476d1ce4e5b9ull;
    h ^= (uint64_t)(uint32_t)k.n_waves * 0x94d049bb133111ebull;
    h ^= (uint64_t)(uint32_t)k.n_stride * 0x517cc1b727220a95ull;
    return (size_t)(h ^ (h >> 32));
  }
};

struct TxnEntry {
  xrt::bo bo;
  uint32_t ninstr = 0;
};

double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool reg_nonempty(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

void touch_imported(xrt::bo& bo, uint64_t off, uint64_t bytes) {
  if (!bytes) return;
  const auto* p = bo.map<const volatile unsigned char*>();
  if (!p) return;
  const long raw = sysconf(_SC_PAGESIZE);
  const size_t pg = raw > 0 ? (size_t)raw : 4096u;
  const size_t start = (size_t)(off & ~((uint64_t)pg - 1u));
  const size_t end = (size_t)(off + bytes);
  for (size_t a = start; a < end; a += pg) (void)p[a];
}

uint32_t type_block_values(uint32_t type) {
  if (type == NPU_ATB_FQ4_WIDE) return 256u;
  if ((type & 0xFF00u) == NPU_ATB_FQ4_PACKED_BASE) return 512u;
  if (type == QUANT_Q5_KR) return QTYPE_Q5_K_VALUES;
  if (type == QUANT_BF16R || type == MM_BF16_SPLIT) return QTYPE_BF16_VALUES;
  const QTypeInfo* qi = qtype_info(type);
  return qi ? (uint32_t)qi->values : 0u;
}

bool say(char* err, char last_err[OSMOS_ERR], const char* what, const char* why) {
  char msg[OSMOS_ERR] = "";
  (void)osmos_fail(msg, "npu_dense: %s%s%s", what, why ? ": " : "", why ? why : "");
  if (last_err) std::snprintf(last_err, OSMOS_ERR, "%s", msg);
  if (err) std::snprintf(err, OSMOS_ERR, "%s", msg);
  return false;
}

}  // namespace

struct NpuDense {
  OsmosLedger* ledger = nullptr;
  xrt::device dev;
  xrt::hw_context ctx;
  xrt::kernel kern;
  float share = 0.0f;
  uint32_t max_tokens = 0, max_k = 0, max_n_npu = 0;
  uint64_t max_w_elems = 0;
  uint64_t own_bytes = 0;
  Dma a_buf;
  Dma w_buf[2];
  Dma tail_buf[2];
  std::vector<Dma> devs;
  std::unordered_map<TxnKey, TxnEntry, TxnKeyHash> txn_cache;
  hipEvent_t ev_done[2] = {nullptr, nullptr};
  bool wedged = false;
  NpuDenseStats stats{};
  char last_err[OSMOS_ERR] = "";
};

static bool alloc_dma(NpuDense* d, Dma& m, uint64_t bytes, char* err) {
  if (!bytes) return true;
  if (ledger_malloc(d->ledger, &m.d, bytes) != hipSuccess)
    return say(err, d->last_err, "GPU memory (ledger/HIP)", ledger_why(d->ledger)[0] ? ledger_why(d->ledger) : nullptr);
  if (hsa_amd_portable_export_dmabuf(m.d, bytes, &m.fd, &m.off) != HSA_STATUS_SUCCESS) {
    if (m.fd >= 0) (void)hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
    (void)ledger_free(d->ledger, m.d), m.d = nullptr;
    return say(err, d->last_err, "dma-buf export", nullptr);
  }
  try {
    m.bo = xrt::bo(d->dev, (xrt::bo::export_handle)m.fd);
    if (m.off > m.bo.size() || bytes > m.bo.size() - m.off) {
      m.bo = xrt::bo();
      (void)hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
      (void)ledger_free(d->ledger, m.d), m.d = nullptr;
      return say(err, d->last_err, "dma-buf export (offset past BO size)", nullptr);
    }
    touch_imported(m.bo, m.off, bytes);
    m.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t)bytes, (size_t)m.off);
    m.bytes = bytes;
    d->own_bytes += bytes;
    return true;
  } catch (const std::exception& e) {
    m.bo = xrt::bo();
    if (m.fd >= 0) (void)hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
    (void)ledger_free(d->ledger, m.d), m.d = nullptr;
    return say(err, d->last_err, "dma-buf import", e.what());
  }
}

static void free_dma(NpuDense* d, Dma& m) {
  m.bo = xrt::bo();
  if (m.fd >= 0) (void)hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
  if (m.d) (void)ledger_free(d->ledger, m.d), m.d = nullptr;
  m.bytes = 0, m.off = 0;
}

static bool dev_view(NpuDense* d, const void* ptr, uint64_t bytes, xrt::bo& out) {
  const uint8_t* p = (const uint8_t*)ptr;
  for (Dma& o : d->devs) {
    const uint8_t* b = (const uint8_t*)o.d;
    if (p >= b && (uint64_t)(p - b) <= o.bytes && bytes <= o.bytes - (uint64_t)(p - b)) {
      out = xrt::bo(o.bo, (size_t)bytes, (size_t)(o.off + (uint64_t)(p - b)));
      return true;
    }
  }
  return false;
}

static bool dev_registered(const NpuDense* d, const void* ptr, uint64_t bytes) {
  const uint8_t* p = (const uint8_t*)ptr;
  for (const Dma& o : d->devs) {
    const uint8_t* b = (const uint8_t*)o.d;
    if (p >= b && (uint64_t)(p - b) <= o.bytes && bytes <= o.bytes - (uint64_t)(p - b)) return true;
  }
  return false;
}

static TxnEntry* get_txn(NpuDense* d, uint32_t m_waves, uint32_t k_steps, uint32_t n_waves, uint32_t n_stride,
                         char* err) {
  const TxnKey key{(int32_t)m_waves, (int32_t)k_steps, (int32_t)n_waves, (int32_t)n_stride};
  auto it = d->txn_cache.find(key);
  if (it != d->txn_cache.end()) return &it->second;
  std::vector<uint32_t> txn;
  const char* refusal = nullptr;
  if (!npu_atb_txn_generate(key.m_waves, key.k_steps, key.n_waves, key.n_stride, txn, &refusal)) {
    say(err, d->last_err, "TXN generation refused", refusal);
    return nullptr;
  }
  try {
    TxnEntry ent;
    ent.ninstr = (uint32_t)txn.size();
    ent.bo = xrt::bo(d->dev, txn.size() * sizeof(uint32_t), xrt::bo::flags::cacheable, d->kern.group_id(1));
    std::memcpy(ent.bo.map<void*>(), txn.data(), txn.size() * sizeof(uint32_t));
    ent.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto [ins, _] = d->txn_cache.emplace(key, std::move(ent));
    return &ins->second;
  } catch (const std::exception& e) {
    say(err, d->last_err, "TXN BO alloc", e.what());
    return nullptr;
  }
}

static bool drain_runs(std::vector<xrt::run>& runs, size_t from) {
  const double deadline = now_us() + 2e6;  // 2 s bounded error drain
  for (size_t i = from; i < runs.size(); i++) {
    try {
      const ert_cmd_state st = runs[i].state();
      if (st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_SUBMITTED && st != ERT_CMD_STATE_RUNNING) continue;
      const double left_ms = (deadline - now_us()) * 1e-3;
      if (left_ms < 1.0) return false;
      const ert_cmd_state end = runs[i].wait((unsigned int)left_ms);
      if (end == ERT_CMD_STATE_TIMEOUT || end == ERT_CMD_STATE_QUEUED || end == ERT_CMD_STATE_SUBMITTED ||
          end == ERT_CMD_STATE_RUNNING)
        return false;
    } catch (...) {
      return false;
    }
  }
  return true;
}

extern "C" bool npu_dense_built(void) { return true; }

extern "C" NpuDense* npu_dense_create(struct OsmosLedger* ledger, const char* dir, uint32_t max_tokens, uint32_t max_k,
                                      uint64_t max_w_elems, uint32_t max_n_npu, float share, char err[OSMOS_ERR]) {
  osmos_clear(err);
  if (!dir || !dir[0]) return osmos_fail(err, "npu_dense: no kernel directory"), nullptr;
  if (!npu_dense_share_ok(share))
    return osmos_fail(err, "npu_dense: invalid npu_share %g (must be in (0, 1])", (double)share), nullptr;
  if (!max_tokens || !max_k || (max_k % NPU_DENSE_K_STEP) != 0u)
    return osmos_fail(err, "npu_dense: invalid max_tokens (%u) or max_k (%u, must be multiple of %u)", max_tokens,
                      max_k, NPU_DENSE_K_STEP),
           nullptr;
  if (!max_n_npu || (max_n_npu % NPU_DENSE_N_WAVE) != 0u || !max_w_elems)
    return osmos_fail(err, "npu_dense: invalid max_n_npu (%u, must be multiple of %u) or max_w_elems", max_n_npu,
                      NPU_DENSE_N_WAVE),
           nullptr;

  std::string xcl = std::string(dir) + "/atb-bfp16/final.xclbin";
  if (!reg_nonempty(xcl)) xcl = std::string(dir) + "/final.xclbin";
  if (!reg_nonempty(xcl))
    return osmos_fail(err, "npu_dense: missing atb-bfp16/final.xclbin in %s (the 0.41.0 dense kernel; osmos-install <pack> --npu fetches it)", dir), nullptr;

  const uint64_t m_pad = ((uint64_t)max_tokens + NPU_DENSE_M_WAVE - 1u) / NPU_DENSE_M_WAVE * NPU_DENSE_M_WAVE;
  const uint64_t a_bytes = m_pad * (uint64_t)max_k * 9u / 8u;
  const uint64_t w_bytes = max_w_elems * 9u / 8u;
  const uint64_t t_bytes = (uint64_t)NPU_DENSE_M_WAVE * max_n_npu * sizeof(float);
  if (a_bytes > kVirtABytes || w_bytes > kVirtWBytes || t_bytes > kVirtCBytes)
    return osmos_fail(err, "npu_dense: scratch size exceeds ATB virtual bounds (A=%llu W=%llu T=%llu)",
                      (unsigned long long)a_bytes, (unsigned long long)w_bytes, (unsigned long long)t_bytes),
           nullptr;

  NpuDense* d = nullptr;
  try {
    d = new NpuDense();
    d->ledger = ledger;
    d->share = share;
    d->max_tokens = max_tokens;
    d->max_k = max_k;
    d->max_w_elems = max_w_elems;
    d->max_n_npu = max_n_npu;
    d->dev = xrt::device(0);
    xrt::xclbin xb(xcl);
    d->dev.register_xclbin(xb);
    d->ctx = xrt::hw_context(d->dev, xb.get_uuid());
    d->kern = xrt::kernel(d->ctx, "MLIR_AIE");

    if (hipEventCreateWithFlags(&d->ev_done[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&d->ev_done[1], hipEventDisableTiming) != hipSuccess) {
      say(err, d->last_err, "HIP event create", nullptr);
      npu_dense_destroy(d);
      return nullptr;
    }

    if (!alloc_dma(d, d->a_buf, a_bytes, err) || !alloc_dma(d, d->w_buf[0], w_bytes, err) ||
        !alloc_dma(d, d->w_buf[1], w_bytes, err) || !alloc_dma(d, d->tail_buf[0], t_bytes, err) ||
        !alloc_dma(d, d->tail_buf[1], t_bytes, err)) {
      npu_dense_destroy(d);
      return nullptr;
    }
    return d;
  } catch (const std::exception& e) {
    say(err, d ? d->last_err : nullptr, "open", e.what());
    npu_dense_destroy(d);
    return nullptr;
  }
}

extern "C" void npu_dense_destroy(NpuDense* d) {
  if (!d) return;
  if (d->wedged) return;  // Never free buffers while a wedged NPU command may still DMA into them.
  if (d->ev_done[1]) (void)hipEventDestroy(d->ev_done[1]);
  if (d->ev_done[0]) (void)hipEventDestroy(d->ev_done[0]);
  d->txn_cache.clear();
  free_dma(d, d->tail_buf[1]);
  free_dma(d, d->tail_buf[0]);
  free_dma(d, d->w_buf[1]);
  free_dma(d, d->w_buf[0]);
  free_dma(d, d->a_buf);
  for (Dma& o : d->devs) {
    o.bo = xrt::bo();
    if (o.fd >= 0) (void)hsa_amd_portable_close_dmabuf(o.fd);
  }
  delete d;
}

extern "C" float npu_dense_share(const NpuDense* d) { return d ? d->share : 0.0f; }
extern "C" uint64_t npu_dense_bytes(const NpuDense* d) { return d ? d->own_bytes : 0u; }
extern "C" NpuDenseStats npu_dense_stats(const NpuDense* d) { return d ? d->stats : NpuDenseStats{}; }
extern "C" const char* npu_dense_err(const NpuDense* d) { return d ? d->last_err : ""; }

extern "C" bool npu_dense_register(NpuDense* d, void* dev, uint64_t bytes, char err[OSMOS_ERR]) {
  osmos_clear(err);
  if (!d || !dev || !bytes) return say(err, d ? d->last_err : nullptr, "register", "invalid arg");
  if (d->wedged) return say(err, d->last_err, "register", "NPU context wedged");
  Dma o;
  if (hsa_amd_portable_export_dmabuf(dev, bytes, &o.fd, &o.off) != HSA_STATUS_SUCCESS) {
    if (o.fd >= 0) (void)hsa_amd_portable_close_dmabuf(o.fd);
    return say(err, d->last_err, "register dma-buf export", nullptr);
  }
  try {
    o.d = dev, o.bytes = bytes;
    o.bo = xrt::bo(d->dev, (xrt::bo::export_handle)o.fd);
    if (o.off > o.bo.size() || bytes > o.bo.size() - o.off) {
      o.bo = xrt::bo();
      (void)hsa_amd_portable_close_dmabuf(o.fd);
      return say(err, d->last_err, "register dma-buf (offset past BO size)", nullptr);
    }
    touch_imported(o.bo, o.off, bytes);
    o.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t)bytes, (size_t)o.off);
    d->devs.push_back(std::move(o));
    return true;
  } catch (const std::exception& e) {
    o.bo = xrt::bo();
    if (o.fd >= 0) (void)hsa_amd_portable_close_dmabuf(o.fd);
    return say(err, d->last_err, "register dma-buf import", e.what());
  }
}

extern "C" bool npu_dense_takes(const NpuDense* d, uint32_t type, uint32_t rows, uint32_t cols, uint32_t ys) {
  if (!d || d->wedged || !cols || cols > d->max_k || (cols % NPU_DENSE_K_STEP) != 0u) return false;
  if (ys < rows || ys > NPU_DENSE_MAX_STRIDE) return false;
  if (!npu_atb_type_ok(type)) return false;
  const uint32_t bv = type_block_values(type);
  if (!bv || (cols % bv) != 0u) return false;
  if (type == QUANT_BF16R) {
    const uint32_t cpr = cols >> 3;
    if (!cpr || (cpr & (cpr - 1u)) != 0u) return false;
  }
  const uint32_t nc = npu_dense_cols(rows, d->share);
  if (!nc || nc > d->max_n_npu) return false;
  if ((uint64_t)nc * cols > d->max_w_elems) return false;
  return true;
}

namespace {

struct MatPlan {
  uint32_t type = 0, rows = 0, nc = 0, ys = 0, full_waves = 0, rem = 0;
  bool direct_all = false;
  const void* w = nullptr;
  float* y = nullptr;
  TxnEntry* txn_full = nullptr;
  TxnEntry* txn_tail = nullptr;
  xrt::bo bo_c_full;
  xrt::bo bo_c_tail;
};

bool prepare_plan(NpuDense* d, uint32_t type, const void* w, uint32_t rows, uint32_t cols, uint32_t n, float* y,
                  uint32_t ys, uint32_t y_cap_rows, int slot, MatPlan& p, char* err) {
  if (!w || !y) return say(err, d->last_err, "dispatch", "NULL weight or output pointer");
  if (!npu_dense_takes(d, type, rows, cols, ys))
    return say(err, d->last_err, "dispatch", "shape/type/stride unsupported by NpuDense");
  const uint32_t cap = y_cap_rows ? y_cap_rows : n;
  if (cap < n) return say(err, d->last_err, "dispatch", "y_cap_rows < n");
  const uint64_t valid_bytes = (uint64_t)n * ys * sizeof(float);
  if (!dev_registered(d, y, valid_bytes))
    return say(err, d->last_err, "dispatch", "output buffer not registered via npu_dense_register");

  p.type = type, p.rows = rows, p.nc = npu_dense_cols(rows, d->share), p.ys = ys, p.w = w, p.y = y;
  const uint32_t m_pad = ((n + NPU_DENSE_M_WAVE - 1u) / NPU_DENSE_M_WAVE) * NPU_DENSE_M_WAVE;
  const uint32_t total_waves = m_pad / NPU_DENSE_M_WAVE;
  const uint32_t k_steps = cols / NPU_DENSE_K_STEP;
  const uint32_t n_waves = p.nc / NPU_DENSE_N_WAVE;
  const uint64_t pad_bytes = (uint64_t)m_pad * ys * sizeof(float);

  // Use zero-copy direct drain across all waves when y has headroom >= m_pad rows AND is wholly within registered BO.
  p.direct_all = (cap >= m_pad) && (pad_bytes <= kVirtCBytes) && dev_registered(d, y, pad_bytes);
  if (p.direct_all) {
    p.full_waves = total_waves;
    p.rem = 0;
  } else {
    p.full_waves = n / NPU_DENSE_M_WAVE;
    p.rem = n % NPU_DENSE_M_WAVE;
  }

  if (p.full_waves > 0) {
    const uint64_t full_bytes = (uint64_t)p.full_waves * NPU_DENSE_M_WAVE * ys * sizeof(float);
    if (full_bytes > kVirtCBytes)
      return say(err, d->last_err, "dispatch", "output slice exceeds 2 GiB ATB virtual bound");
    if (!dev_view(d, y, full_bytes, p.bo_c_full))
      return say(err, d->last_err, "dispatch", "output full-wave view outside registered buffer");
    p.txn_full = get_txn(d, p.full_waves, k_steps, n_waves, ys, err);
    if (!p.txn_full) return false;
  }
  if (p.rem > 0) {
    const uint64_t tail_bytes = (uint64_t)NPU_DENSE_M_WAVE * p.nc * sizeof(float);
    p.bo_c_tail = xrt::bo(d->tail_buf[slot].bo, (size_t)tail_bytes, (size_t)d->tail_buf[slot].off);
    p.txn_tail = get_txn(d, 1u, k_steps, n_waves, p.nc, err);
    if (!p.txn_tail) return false;
  }
  return true;
}

bool run_plans(NpuDense* d, MatPlan* plans, int count, uint32_t cols, const float* x, uint32_t xs, const void* x16,
               uint32_t n, void* stream, NpuDenseGpuFn gpu_fn, void* gpu_ctx, char* err) {
  d->last_err[0] = '\0';
  osmos_clear(err);
  if (d->wedged) return say(err, d->last_err, "dispatch", "NPU context wedged after prior timeout");
  if (!n || n > d->max_tokens) return say(err, d->last_err, "dispatch", "n == 0 or n > max_tokens");
  if (!x16 && (!x || xs < cols)) return say(err, d->last_err, "dispatch", "missing input activation x/x16");

  // 1. Pack A + W[0..count-1] on caller's stream directly before gpu_fn:
  //    - Zero cross-stream event latency (automatically ordered after prior kernels writing x/x16 or reading y)
  //    - Zero CU starvation against gpu_fn's large GEMM waves (packing finishes in ~0.15-0.35 ms at full 40-CU
  //      bandwidth, immediately firing ev_done[i] so XDNA 2 launches in 100% overlap with gpu_fn!)
  const bool a_ok = x16 ? npu_atb_pack_a_x16(x16, n, cols, (uint8_t*)d->a_buf.d, stream)
                        : npu_atb_pack_a_f32(x, xs, n, cols, (uint8_t*)d->a_buf.d, stream);
  if (!a_ok) return say(err, d->last_err, "A pack kernel launch", nullptr);
  for (int i = 0; i < count; i++) {
    if (!npu_atb_pack_w(plans[i].type, plans[i].w, plans[i].nc, cols, (uint8_t*)d->w_buf[i].d, stream) ||
        hipEventRecord(d->ev_done[i], (hipStream_t)stream) != hipSuccess)
      return say(err, d->last_err, "W pack kernel launch", nullptr);
  }

  // 2. Immediately queue caller's GPU tail [N_npu, rows) on caller stream (runs right behind ev_done while XDNA 2 runs!)
  if (gpu_fn && !gpu_fn(gpu_ctx)) return say(err, d->last_err, "GPU sibling callback failed", nullptr);

  // 4. Submit NPU runs as soon as each weight buffer finishes packing (pipelining W[1] pack behind NPU[0]!)
  const uint64_t wave_a_bytes = (uint64_t)NPU_DENSE_M_WAVE * cols * 9u / 8u;
  std::vector<xrt::run> runs;
  std::vector<xrt::bo> keep_bos;
  runs.reserve((size_t)count * 2u);
  keep_bos.reserve((size_t)count * 4u);

  const double t0 = now_us();
  uint64_t total_flops = 0;
  try {
    for (int i = 0; i < count; i++) {
      if (!gpu_event_wait(d->ev_done[i], false)) {
        if (!drain_runs(runs, 0)) d->wedged = true;
        return say(err, d->last_err, "HIP wait for pack completion", nullptr);
      }
      const MatPlan& p = plans[i];
      const uint64_t w_bytes = (uint64_t)p.nc * cols * 9u / 8u;
      xrt::bo bo_w(d->w_buf[i].bo, (size_t)w_bytes, (size_t)d->w_buf[i].off);
      keep_bos.push_back(bo_w);
      if (p.full_waves > 0) {
        const uint64_t a_full = (uint64_t)p.full_waves * wave_a_bytes;
        xrt::bo bo_a(d->a_buf.bo, (size_t)a_full, (size_t)d->a_buf.off);
        keep_bos.push_back(bo_a);
        runs.push_back(d->kern(3u, p.txn_full->bo, p.txn_full->ninstr, bo_a, bo_w, p.bo_c_full));
      }
      if (p.rem > 0) {
        const uint64_t a_off = (uint64_t)p.full_waves * wave_a_bytes;
        xrt::bo bo_a_tail(d->a_buf.bo, (size_t)wave_a_bytes, (size_t)(d->a_buf.off + a_off));
        keep_bos.push_back(bo_a_tail);
        runs.push_back(d->kern(3u, p.txn_tail->bo, p.txn_tail->ninstr, bo_a_tail, bo_w, p.bo_c_tail));
      }
      total_flops += 2ull * (uint64_t)n * (uint64_t)cols * (uint64_t)p.nc;
    }

    for (size_t r = 0; r < runs.size(); r++) {
      if (runs[r].wait() != ERT_CMD_STATE_COMPLETED) {
        if (!drain_runs(runs, r + 1)) d->wedged = true;
        return say(err, d->last_err, "NPU execution failed", nullptr);
      }
    }
  } catch (const std::exception& e) {
    if (!drain_runs(runs, 0)) d->wedged = true;
    return say(err, d->last_err, "NPU launch/wait", e.what());
  }

  d->stats.calls++;
  d->stats.dispatches += runs.size();
  d->stats.flops += total_flops;
  d->stats.wait_us += now_us() - t0;

  // 5. Copy any safe tail waves from tail_buf[i] -> y[full_waves*512 .. n-1] on caller's stream
  for (int i = 0; i < count; i++) {
    const MatPlan& p = plans[i];
    if (p.rem > 0) {
      float* dst = p.y + (uint64_t)p.full_waves * NPU_DENSE_M_WAVE * p.ys;
      if (!npu_atb_copy_tail((const float*)d->tail_buf[i].d, dst, p.rem, p.nc, p.ys, stream))
        return say(err, d->last_err, "tail copy kernel launch", nullptr);
    }
  }
  return true;
}

}  // namespace

extern "C" bool npu_dense_mat(NpuDense* d, uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x,
                              uint32_t xs, const void* x16, uint32_t n, float* y, uint32_t ys, uint32_t y_cap_rows,
                              void* stream, NpuDenseGpuFn gpu_fn, void* gpu_ctx, char err[OSMOS_ERR]) {
  if (!d) return say(err, nullptr, "mat", "NULL handle");
  MatPlan plan;
  if (!prepare_plan(d, type, w, rows, cols, n, y, ys, y_cap_rows, 0, plan, err)) return false;
  return run_plans(d, &plan, 1, cols, x, xs, x16, n, stream, gpu_fn, gpu_ctx, err);
}

extern "C" bool npu_dense_pair(NpuDense* d, uint32_t type0, const void* w0, uint32_t r0, float* y0, uint32_t ys0,
                               uint32_t cap0, uint32_t type1, const void* w1, uint32_t r1, float* y1, uint32_t ys1,
                               uint32_t cap1, uint32_t cols, const float* x, uint32_t xs, const void* x16, uint32_t n,
                               void* stream, NpuDenseGpuFn gpu_fn, void* gpu_ctx, char err[OSMOS_ERR]) {
  if (!d) return say(err, nullptr, "pair", "NULL handle");
  MatPlan plans[2];
  if (!prepare_plan(d, type0, w0, r0, cols, n, y0, ys0, cap0, 0, plans[0], err) ||
      !prepare_plan(d, type1, w1, r1, cols, n, y1, ys1, cap1, 1, plans[1], err))
    return false;
  return run_plans(d, plans, 2, cols, x, xs, x16, n, stream, gpu_fn, gpu_ctx, err);
}
