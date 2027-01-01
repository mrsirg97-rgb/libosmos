// the NPU through XRT (include/osmos/npu/npu.h): built with NPU=1
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

extern "C" {
#include "osmos/gpu/npu_pack.h"
#include "osmos/npu/npu.h"
#include "osmos/npu/npu_firmware.h"
#include "osmos/mem/ledger_hip.h"
}

namespace {

struct Region {
  const uint8_t* base;
  uint64_t bytes;
  xrt::bo bo;
};

struct Dma {  // hipMalloc'd, the NPU's through its dma-buf (off != 0 when ROCm suballocates small <2 MiB buffers)
  void* d = nullptr;
  uint64_t bytes = 0;
  uint64_t off = 0;
  int fd = -1;
  xrt::bo bo;
};

double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void say(char* err, const char* what, const char* why) {
  (void) osmos_fail(err, "npu: %s%s%s", what, why ? ": " : "", why ? why : "");
}

void say_launch(char* err, const char* why) {
  const char* hint = npu_launch_hint(why);
  (void) osmos_fail(err, "npu: a launch%s%s%s", why ? ": " : "", why ? why : "", hint);
}

// Populate lazy VM_PFNMAP PTEs of an imported dma-buf before NPU DMA (Linux df4d5352063a + e32e83a6c5ec drop
// handle_mm_fault() from mmap(); coherent NPU parts make bo.sync() a no-op on XRT shims before amd/xdna-driver#1915).
void touch_imported(xrt::bo& bo, uint64_t off, uint64_t bytes) {
  if (!bytes) return;
  const auto* p = bo.map<const volatile unsigned char*>();
  if (!p) return;
  const long raw = sysconf(_SC_PAGESIZE);
  const size_t pg = raw > 0 ? (size_t) raw : 4096u;
  const size_t start = (size_t) (off & ~((uint64_t) pg - 1u));
  const size_t end = (size_t) (off + bytes);
  for (size_t a = start; a < end; a += pg) (void) p[a];
}

}  // namespace

struct Kern {  // a format and kind's kernel: its own hardware context
  NpuKind kind;
  uint32_t qtype;
  xrt::hw_context ctx;
  xrt::kernel k;
  xrt::bo instr;
  uint32_t ninstr;
};

struct Prepared {
  xrt::bo x, y, c, d;
};

struct Npu {
  OsmosLedger* ledger = nullptr;  // borrowed: A's GPU memory counted in it
  xrt::device dev;
  std::vector<Kern> kern;
  uint32_t max_parts = 0;
  uint64_t a_bytes[NPU_KINDS] = {}, c_bytes[NPU_KINDS] = {};  // a part's A, and its rows' bytes, by kind
  Dma a;
  std::vector<xrt::bo> a_sub[NPU_KINDS];  // pre-allocated sub-BOs into n->a.bo (zero per-call churn)
  std::vector<Region> regions;            // the weights' host pages
  std::vector<Dma> devs;                  // GPU memory imported (dma-bufs): Qwen's weights, every engine's outputs
  std::vector<Prepared> prep;             // kept alive across async submit .. wait
  std::vector<xrt::run> runs;
  bool inflight = false;
  bool wedged = false;  // a run outlived the error drain: its buffers kept (never freed) and no submit after
  uint32_t inflight_parts = 0;
  double inflight_t0 = 0.0;
  NpuStats st{};
};

static bool dma(Npu* n, Dma& m, uint64_t bytes, char* err) {
  if (ledger_malloc(n->ledger, &m.d, bytes) != hipSuccess) return say(err, "GPU memory (the ledger's, or HIP's)", nullptr), false;
  if (hsa_amd_portable_export_dmabuf(m.d, bytes, &m.fd, &m.off) != HSA_STATUS_SUCCESS) {
    if (m.fd >= 0) (void) hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
    return say(err, "a dma-buf export", nullptr), false;
  }
  m.bo = xrt::bo(n->dev, (xrt::bo::export_handle) m.fd);
  if (m.off > m.bo.size() || bytes > m.bo.size() - m.off) {
    m.bo = xrt::bo();
    (void) hsa_amd_portable_close_dmabuf(m.fd), m.fd = -1;
    return say(err, "a dma-buf export (offset past BO size)", nullptr), false;
  }
  // pre-fault lazy VM_PFNMAP PTEs, then flush any dirty CPU cachelines before non-coherent NPU DMA
  touch_imported(m.bo, m.off, bytes);
  if (bytes) m.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t) bytes, (size_t) m.off);
  m.bytes = bytes;
  return true;
}

extern "C" bool npu_built(void) { return true; }

static const struct {
  const char* sub;
  NpuKind kind;
  uint32_t qtype;
} kFormats[] = {  // GGUF's IQ2_XXS 16, IQ2_XS 17, IQ1_S 19, IQ2_S 22 (UD-IQ1_M's experts, every one)
    {"iq2xxs", NPU_GATE_UP, 16},      {"iq1s", NPU_GATE_UP, 19},      {"iq2xs", NPU_GATE_UP, 17},
    {"iq2xxs-down", NPU_DOWN, 16},    {"iq1s-down", NPU_DOWN, 19},    {"iq2xs-down", NPU_DOWN, 17},
    {"iq2s-down", NPU_DOWN, 22},
    // Qwen's (its own shapes: a pack's npu/ names one model's set): IQ3_XXS 18, IQ2_S 22 gate + up, IQ4_NL 20 down
    {"iq3xxs", NPU_GATE_UP, 18},      {"iq2s", NPU_GATE_UP, 22},      {"iq4nl-down", NPU_DOWN, 20},
    // LFM3 / dense Q8_0 (GGUF Q8_0 = 8): 256-token slices, 8-col SPLIT_MATS gate + up strided drain
    {"q8-dense-gu", NPU_DENSE_GU, 8}};

extern "C" Npu* npu_open(OsmosLedger* l, const char* dir, uint32_t D, uint32_t FF, uint32_t max_parts,
                         char err[OSMOS_ERR]) {
  if (!dir || !max_parts) return say(err, "open", "no kernel dir or max_parts"), nullptr;
  if (!npu_firmware_ready(err)) return nullptr;
  Npu* n = nullptr;
  try {
    n = new Npu();
    n->ledger = l;
    n->dev = xrt::device(0);
    for (const auto& fm : kFormats) {
      const std::string d = std::string(dir) + "/" + fm.sub;
      std::ifstream f(d + "/insts.bin", std::ios::binary);
      if (!f) continue;
      const std::vector<char> ins((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      xrt::xclbin xb(d + "/final.xclbin");
      n->dev.register_xclbin(xb);
      Kern kn{fm.kind, fm.qtype, xrt::hw_context(n->dev, xb.get_uuid()), {}, {}, (uint32_t) (ins.size() / 4)};
      kn.k = xrt::kernel(kn.ctx, "MLIR_AIE");
      kn.instr = xrt::bo(n->dev, ins.size(), xrt::bo::flags::cacheable, kn.k.group_id(1));
      std::memcpy(kn.instr.map<char*>(), ins.data(), ins.size());
      kn.instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      n->kern.push_back(std::move(kn));
    }
    if (n->kern.empty()) throw std::runtime_error(std::string("no kernel in ") + dir + " (iq2xxs/, iq1s/, ...-down/)");
    n->max_parts = max_parts;
    n->a_bytes[NPU_GATE_UP] = npu_a_bytes(D), n->c_bytes[NPU_GATE_UP] = (uint64_t) NPU_TOKENS * FF * 4;
    n->a_bytes[NPU_DOWN] = npu_a_bytes(FF), n->c_bytes[NPU_DOWN] = (uint64_t) NPU_TOKENS * D * 4;
    n->a_bytes[NPU_DENSE_GU] = (uint64_t) NPU_DENSE_TOKENS * D * 9 / 8;
    n->c_bytes[NPU_DENSE_GU] = (uint64_t) NPU_DENSE_TOKENS * FF * 4;
    uint64_t a_max = 0;
    for (const Kern& kn : n->kern) a_max = std::max(a_max, n->a_bytes[kn.kind]);
    if (!dma(n, n->a, max_parts * a_max, err)) return npu_close(n), nullptr;
    for (int k = 0; k < NPU_KINDS; k++) {
      if (n->a_bytes[k] > a_max) continue;
      n->a_sub[k].reserve(max_parts);
      for (uint32_t p = 0; p < max_parts; p++)
        n->a_sub[k].emplace_back(n->a.bo, n->a_bytes[k], (size_t) (n->a.off + (uint64_t) p * n->a_bytes[k]));
    }
    n->prep.reserve(max_parts);
    n->runs.reserve(max_parts);
    return n;
  } catch (const std::exception& e) {
    say(err, "open", e.what());
    npu_close(n);
    return nullptr;
  }
}

static Kern* kern(Npu* n, NpuKind kind, uint32_t qtype) {
  for (Kern& k : n->kern)
    if (k.kind == kind && k.qtype == qtype) return &k;
  return nullptr;
}

extern "C" bool npu_has(const Npu* n, NpuKind kind, uint32_t qtype) { return n && kern((Npu*) n, kind, qtype); }

extern "C" void npu_close(Npu* n) {
  if (!n) return;
  // a wedged context's runs may still DMA into the arena, the imported GPU buffers and the weights' pages: leak it
  // all (the dma-bufs held open keep the pages from reuse) rather than free memory the NPU could still write
  if (n->inflight) {
    char ignore[OSMOS_ERR] = "";
    (void) npu_wait(n, ignore);
  }
  if (n->wedged) return;
  n->runs.clear(), n->prep.clear();
  for (int k = 0; k < NPU_KINDS; k++) n->a_sub[k].clear();
  n->regions.clear(), n->kern.clear();
  n->a.bo = xrt::bo();
  if (n->a.fd >= 0) (void) hsa_amd_portable_close_dmabuf(n->a.fd);
  if (n->a.d) (void) ledger_free(n->ledger, n->a.d);
  for (Dma& o : n->devs) {  // the GPU's buffers: imported, not the NPU's to free
    o.bo = xrt::bo();
    if (o.fd >= 0) (void) hsa_amd_portable_close_dmabuf(o.fd);
  }
  delete n;
}

extern "C" bool npu_device(Npu* n, void* dev, uint64_t bytes, char err[OSMOS_ERR]) {
  if (!n || !dev) return say(err, "GPU memory's import", "no handle or pointer"), false;
  Dma o;
  if (hsa_amd_portable_export_dmabuf(dev, bytes, &o.fd, &o.off) != HSA_STATUS_SUCCESS) {
    if (o.fd >= 0) (void) hsa_amd_portable_close_dmabuf(o.fd);
    return say(err, "GPU memory's dma-buf export", nullptr), false;
  }
  try {
    o.d = dev, o.bytes = bytes, o.bo = xrt::bo(n->dev, (xrt::bo::export_handle) o.fd);
    if (o.off > o.bo.size() || bytes > o.bo.size() - o.off) {
      o.bo = xrt::bo();
      (void) hsa_amd_portable_close_dmabuf(o.fd);
      return say(err, "GPU memory's dma-buf export (offset past BO size)", nullptr), false;
    }
    // pre-fault lazy VM_PFNMAP PTEs, then flush any dirty CPU cachelines before non-coherent NPU DMA
    touch_imported(o.bo, o.off, bytes);
    if (bytes) o.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (size_t) bytes, (size_t) o.off);
    n->devs.push_back(std::move(o));
  } catch (const std::exception& e) {
    o.bo = xrt::bo();
    if (o.fd >= 0) (void) hsa_amd_portable_close_dmabuf(o.fd);
    return say(err, "GPU memory's import", e.what()), false;
  }
  return true;
}

extern "C" bool npu_region(Npu* n, void* base, uint64_t bytes, char err[OSMOS_ERR]) {
  if (!n || (!base && bytes)) return say(err, "a region", "no handle or base"), false;
  try {
    xrt::bo bo(n->dev, base, bytes, xrt::bo::flags::host_only, n->kern[0].k.group_id(3));
    if (bytes) bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    n->regions.push_back({(const uint8_t*) base, bytes, std::move(bo)});
    return true;
  } catch (const std::exception& e) {
    return say(err, "a region", e.what()), false;
  }
}

extern "C" void* npu_a(const Npu* n) { return n ? n->a.d : nullptr; }
extern "C" NpuStats npu_stats(const Npu* n) { return n ? n->st : NpuStats{}; }

// x's view in the GPU memory imported that holds all of its bytes
static bool dev_view(Npu* n, const void* x, uint64_t bytes, xrt::bo& out) {
  const uint8_t* p = (const uint8_t*) x;
  for (Dma& o : n->devs) {
    const uint8_t* b = (const uint8_t*) o.d;
    if (p >= b && (uint64_t) (p - b) <= o.bytes && bytes <= o.bytes - (uint64_t) (p - b))
      return out = xrt::bo(o.bo, bytes, (size_t) (o.off + (uint64_t) (p - b))), true;
  }
  return false;
}

// w's view: in the host region that holds all of its bytes, else in GPU memory imported
static bool view(Npu* n, const void* w, uint64_t bytes, xrt::bo& out) {
  const uint8_t* p = (const uint8_t*) w;
  for (Region& r : n->regions)
    if (p >= r.base && (uint64_t) (p - r.base) <= r.bytes && bytes <= r.bytes - (uint64_t) (p - r.base))
      return out = xrt::bo(r.bo, bytes, (size_t) (p - r.base)), true;
  return dev_view(n, w, bytes, out);
}

// bounded drain after an error: skip runs already in a terminal state and cap the total wait so a wedged NPU context
// cannot hang npu_submit / npu_wait forever. false: a run may still be in flight (its state unknown or not terminal)
static bool drain_runs(Npu* n, size_t from) {
  const double deadline = now_us() + 1e6;  // 1 s total budget (healthy NPU parts finish in < 1 ms each)
  for (size_t i = from; i < n->runs.size(); i++) {
    try {
      const ert_cmd_state st = n->runs[i].state();
      if (st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_SUBMITTED && st != ERT_CMD_STATE_RUNNING)
        continue;  // (terminal, or NEW: never submitted, so nothing of it can still write)
      const double left_ms = (deadline - now_us()) * 1e-3;
      if (left_ms < 1.0) return false;
      const ert_cmd_state end = n->runs[i].wait((unsigned int) left_ms);
      if (end == ERT_CMD_STATE_TIMEOUT || end == ERT_CMD_STATE_QUEUED || end == ERT_CMD_STATE_SUBMITTED ||
          end == ERT_CMD_STATE_RUNNING)
        return false;
    } catch (...) {
      return false;
    }
  }
  return true;
}

// after an error: drained, the runs and their buffers released; not, the context wedged (all of it kept for good)
static void end_runs(Npu* n, size_t from) {
  if (drain_runs(n, from))
    n->runs.clear(), n->prep.clear();
  else
    n->wedged = true;
  n->inflight = false;
}

extern "C" bool npu_submit(Npu* n, NpuKind kind, uint32_t qtype, uint32_t parts, const void* const* w0,
                           const void* const* w1, uint64_t w_bytes, void* const* c0, void* const* c1,
                           char err[OSMOS_ERR]) {
  if (!n) return say(err, "no handle", nullptr), false;
  if (n->wedged) return say(err, "a run outlived its error drain (the NPU context wedged)", nullptr), false;
  if (n->inflight) return say(err, "already in flight (call npu_wait first)", nullptr), false;
  if (parts > n->max_parts) return say(err, "more parts than its buffers", nullptr), false;
  const bool dual = kind == NPU_GATE_UP || kind == NPU_DENSE_GU;
  if (parts && (!w0 || !c0 || (dual && (!w1 || !c1))))
    return say(err, "missing weight or output pointers", nullptr), false;
  Kern* kn = kern(n, kind, qtype);
  if (!kn) return say(err, "no kernel for the kind and format", nullptr), false;
  const double t0 = now_us();
  const uint64_t cb = n->c_bytes[kind];
  try {
    n->prep.clear();
    for (uint32_t p = 0; p < parts; p++) {
      Prepared pr;
      if (!view(n, w0[p], w_bytes, pr.x) || (dual && !view(n, w1[p], w_bytes, pr.y)))
        return n->prep.clear(), say(err, "an expert outside its regions", nullptr), false;
      if (!dual) pr.y = pr.x;  // the down kernel's second weight argument is unread
      if (!dev_view(n, c0[p], cb, pr.c) || (dual && !dev_view(n, c1[p], cb, pr.d)))
        return n->prep.clear(), say(err, "a part's rows outside the outputs", nullptr), false;
      if (!dual) pr.d = pr.c;  // the down kernel's second output is unwritten
      n->prep.push_back(std::move(pr));
    }
    n->runs.clear();
    for (uint32_t p = 0; p < parts; p++)
      n->runs.push_back(kn->k(3u, kn->instr, kn->ninstr, n->prep[p].x, n->prep[p].y, n->a_sub[kind][p], n->prep[p].c,
                              n->prep[p].d));
    n->inflight = true;
    n->inflight_parts = parts;
    n->inflight_t0 = t0;
  } catch (const std::exception& e) {
    end_runs(n, 0);
    return say_launch(err, e.what()), false;
  }
  return true;
}

extern "C" bool npu_wait(Npu* n, char err[OSMOS_ERR]) {
  if (!n || !n->inflight) return true;
  bool ok = true;
  size_t i = 0;
  try {
    for (; i < n->runs.size(); i++) {
      if (n->runs[i].wait() != ERT_CMD_STATE_COMPLETED) {
        ok = false;
        break;
      }
    }
  } catch (const std::exception& e) {
    end_runs(n, i);  // (the run that threw included: its state() says whether it is still going)
    return say(err, "wait", e.what()), false;
  }
  if (!ok) {
    end_runs(n, i);
    return say(err, "a launch did not complete", nullptr), false;
  }
  const uint32_t parts = n->inflight_parts;
  const double dt = now_us() - n->inflight_t0;
  n->runs.clear(), n->prep.clear(), n->inflight = false;
  n->st.calls++, n->st.parts += parts, n->st.wait_us += dt;
  return true;
}

extern "C" bool npu_run(Npu* n, NpuKind kind, uint32_t qtype, uint32_t parts, const void* const* w0,
                        const void* const* w1, uint64_t w_bytes, void* const* c0, void* const* c1,
                        char err[OSMOS_ERR]) {
  return npu_submit(n, kind, qtype, parts, w0, w1, w_bytes, c0, c1, err) && npu_wait(n, err);
}
