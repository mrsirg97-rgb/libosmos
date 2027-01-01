"""the machine checked before anything is fetched: a gfx1151 (its PCI ids in sysfs), the GPU memory the kernel lets the GPU map
(ttm's pages_limit - reported; raising it is a system setting, the user's), the tools the build and the download run,
free disk for what is missing. each check
a line; a failure says why and what would fix it."""
import fcntl
import glob
import os
import re
import shutil
import subprocess
import tempfile

GFX = "gfx1151"
PAGE = 4096
# the GPU memory the packs were measured on (ttm's limit raised to ~113 GiB). a pack's own start (packs.json's
# gpu_gib, measured: its engine's smallest build - every expert streamed - before any conversation) is what it needs; between the two the engine sizes
# its expert budget to what is free (osmos-serve --budget auto) - fewer experts resident, slower. a pack never
# measured needs this
GPU_GIB_MEASURED = 113
PAGES_LIMIT = "/sys/module/ttm/parameters/pages_limit"


AMD = 0x1002
STRIX_HALO = {0x1586}  # the Radeon 8060S / 8050S's PCI device: a gfx1151


def gpu(sys_root="/sys"):
    """the GPU by its PCI ids in sysfs - no ROCm needed to ask (issue #25: rocminfo's probe hung where none was)"""
    base = os.path.join(sys_root, "bus", "pci", "devices")
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return False, f"{base} unreadable: sysfs is how the GPU is found (is this Linux?)"
    amd = []
    for name in names:
        try:
            with open(os.path.join(base, name, "vendor")) as f:
                vendor = int(f.read(), 16)
            with open(os.path.join(base, name, "device")) as f:
                device = int(f.read(), 16)
        except (OSError, ValueError):
            continue
        if vendor == AMD:
            if device in STRIX_HALO:
                return True, f"{GFX} found (PCI {vendor:04x}:{device:04x} at {name})"
            amd.append(f"{vendor:04x}:{device:04x}")
    if not amd:
        return False, f"no AMD GPU in {base}: osmos runs on Strix Halo ({GFX}, Ryzen AI MAX+)"
    return False, f"no {GFX} (Ryzen AI MAX+'s Radeon, PCI 1002:1586): AMD devices {', '.join(amd)} - osmos runs on Strix Halo"


def gpu_memory(need=None, path=PAGES_LIMIT):
    """the GPU's mappable memory (ttm's pages_limit) against `need` GiB (the packs' gpu_gib; None: GPU_GIB_MEASURED)"""
    need = GPU_GIB_MEASURED if need is None else need
    try:
        with open(path) as f:
            gib = int(f.read()) * PAGE / (1 << 30)
    except (OSError, ValueError):
        return False, "ttm's pages_limit unreadable: is the amdgpu driver loaded?"
    if gib < need:
        pages = need * (1 << 30) // PAGE
        return False, (f"the GPU may map {gib:.0f} GiB; the packs need ~{need} to start: add `options ttm "
                       f"pages_limit={pages}` to /etc/modprobe.d/ttm.conf and reboot (a system setting: yours)")
    if gib < GPU_GIB_MEASURED:
        return True, (f"the GPU may map {gib:.0f} GiB: the packs start in ~{need}, but were measured at "
                      f"~{GPU_GIB_MEASURED} - fewer experts resident, slower; a conversation's cache on top")
    return True, f"the GPU may map {gib:.0f} GiB"


_FICLONE = 0x40049409  # linux/fs.h: CoW reflink clone (Btrfs / XFS / bcachefs; 0 extra blocks)


def _existing_parent(path):
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def can_reflink(src_path, dst_dir):
    """True when dst_dir can CoW-reflink a file from src_path (0 extra disk on btrfs/xfs; False on ext4/tmpfs/cross-fs)."""
    try:
        src_p = _existing_parent(src_path)
        dst_p = _existing_parent(dst_dir)
        if not os.path.isdir(dst_p):
            dst_p = os.path.dirname(dst_p)
        if os.stat(src_p).st_dev != os.stat(dst_p).st_dev:
            return False
        with tempfile.NamedTemporaryFile(dir=dst_p, prefix=".osmos-reflink-s-") as sf, \
                tempfile.NamedTemporaryFile(dir=dst_p, prefix=".osmos-reflink-d-") as df:
            sf.write(b"\0" * 4096)
            sf.flush()
            fcntl.ioctl(df.fileno(), _FICLONE, sf.fileno())
            return True
    except OSError:
        return False


def disk(path, need_bytes, copy_bytes=0):
    os.makedirs(path, exist_ok=True)
    free = shutil.disk_usage(path).free
    total = need_bytes + copy_bytes
    extra = f" + {copy_bytes / 1e9:.0f} GB Engram copy" if copy_bytes else ""
    if free < total:
        return False, f"{path}: {free / 1e9:.0f} GB free, {total / 1e9:.0f} GB needed ({need_bytes / 1e9:.0f} GB to fetch{extra})" if copy_bytes else f"{path}: {free / 1e9:.0f} GB free, {need_bytes / 1e9:.0f} GB needed for the files to fetch"
    return True, f"{path}: {free / 1e9:.0f} GB free, {need_bytes / 1e9:.0f} GB to fetch{extra}"


# the build's tools (the submodule's git, make, gcc, ROCm's hipcc) and the download's (huggingface_hub's CLI); a tool
# found on PATH - but hipcc, found where the Makefile runs it: $ROCM/bin/hipcc, ROCM (the environment's, as make reads
# it) /opt/rocm by default (0.7.1: one on PATH passed, then make ran /opt/rocm's and failed)
ROCM = os.environ.get("ROCM") or "/opt/rocm"
TOOLS = {"git": None, "make": None, "gcc": None, "hipcc": "bin/hipcc"}
HF = {"hf": None}
FIX = {"git": "your distribution's git", "make": "your distribution's make", "gcc": "your distribution's gcc",
       "hipcc": "AMD's ROCm, HIP 7.15 or newer (https://rocm.docs.amd.com), at /opt/rocm, or ROCM=<its root> in the environment", "hf": "pip install -U huggingface_hub"}


# hipcc's oldest clang that builds the kernels right, kernels/port.h's OSMOS_CLANG_MIN: clang 20 (Fedora 44's ROCm)
# moves a cross-lane read into a branch that turns the other lanes off (#193)
CLANG_MIN = 22


HIP_MIN = (7, 15)  # the oldest measured: 7.2 flags f16 overflows that are not there (README)


def compiler_versions(text):
    """((HIP major, minor), clang major) in `hipcc --version`'s text, each None if not there"""
    hip = re.search(r"HIP version: (\d+)\.(\d+)", text)
    clang = re.search(r"clang version (\d+)\.", text)
    return (int(hip.group(1)), int(hip.group(2))) if hip else None, int(clang.group(1)) if clang else None


def hipcc_versions(path):
    try:
        return compiler_versions(subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout)
    except (OSError, subprocess.SubprocessError):
        return None, None


def clang_ok(hipcc, clang):
    if clang is None:
        return False, f"{hipcc} --version names no clang version: osmos needs clang {CLANG_MIN} or newer"
    if clang < CLANG_MIN:
        return False, (f"{hipcc} is clang {clang}: osmos needs clang {CLANG_MIN} or newer (an older one builds kernels with "
                       f"wrong results) - install {FIX['hipcc']}")
    return True, f"{hipcc}: clang {clang}"


def tools(download, build=True, which=None, exists=None, rocm_dir=None, versions=None, check_compiler=True):
    which = shutil.which if which is None else which
    exists = os.path.exists if exists is None else exists
    versions = hipcc_versions if versions is None else versions
    need = dict(TOOLS if build else {}, **(HF if download else {}))
    rocm = rocm_dir or ROCM
    missing = [n for n, at in need.items() if not (exists(os.path.join(rocm, at)) if at else which(n))]
    if missing:
        return False, "missing: " + "; ".join(f"{n} ({FIX[n]})" for n in missing)
    if build and check_compiler:
        hipcc = os.path.join(rocm, TOOLS["hipcc"])
        ok, why = clang_ok(hipcc, versions(hipcc)[1])
        if not ok:
            return False, why
    return True, "the tools: " + (", ".join(need) or "none needed")


# npu_firmware.h's NPU_PMFW_MIN: AMD's fix for GPU and NPU work at once (ROCm/TheRock#8709)
PMFW_MIN = 0x0a640800


def _hex(*path):
    """the hex number a sysfs file holds, or None"""
    try:
        with open(os.path.join(*path)) as f:
            return int(f.read(), 16)
    except (OSError, ValueError):
        return None


def npu_firmware(sys_root="/sys", env=None):
    """(ok, why): Strix Halo's power firmware against PMFW_MIN, as the engine asks it before it opens the NPU"""
    env = os.environ if env is None else env
    for dev in glob.glob(os.path.join(sys_root, "bus", "pci", "devices", "*")):
        if _hex(dev, "vendor") != AMD or _hex(dev, "device") not in STRIX_HALO:
            continue
        v = _hex(dev, "fw_version", "smc_fw_version")
        name = "unreadable" if v is None else ".".join(str(v >> s & 255) for s in (24, 16, 8, 0))
        if v is not None and v >= PMFW_MIN:
            return True, (f"power firmware {name}: AMD's fix for hangs with the GPU and NPU both busy, less risk but not "
                          "none (README, NPU)")
        if env.get("OSMOS_NPU_OLD_FIRMWARE") == "1":
            return True, f"power firmware {name}: OSMOS_NPU_OLD_FIRMWARE=1 takes its risk of hangs"
        return False, (f"power firmware {name}: before 10.100.8.0 the GPU and NPU both busy can hang or reset the machine "
                       "(https://github.com/ROCm/TheRock/issues/8709) - update the BIOS, or run without --npu "
                       "(OSMOS_NPU_OLD_FIRMWARE=1 takes the risk)")
    return True, ""  # not a Strix Halo


def npu(devices=None, libs=None, header="/usr/include/xrt/xrt_kernel.h", build=True):
    """(ok, why): an AMD NPU osmos can use (0.7.0's --npu) - its device (the amdxdna driver's /dev/accel/accel*),
    XRT's runtime library and, to build, its headers (libxrt-dev)"""
    devices = glob.glob("/dev/accel/accel*") if devices is None else devices
    libs = (glob.glob("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so*") + glob.glob("/opt/xilinx/xrt/lib*/libxrt_coreutil.so*")
            if libs is None else libs)
    if not devices:
        return False, "no NPU (/dev/accel/accel*: the amdxdna driver's) - the GPU alone runs the packs"
    if not libs:
        return False, "no XRT runtime (libxrt_coreutil): install xrt / libxrt2"
    if build and not os.path.exists(header):
        return False, f"no XRT headers ({header}): install libxrt-dev"
    return True, f"an NPU ({devices[0]}) and XRT"

