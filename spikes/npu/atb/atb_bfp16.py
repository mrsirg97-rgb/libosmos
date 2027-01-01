# Universal Dynamic-Shape 2D-ATB bfp16ebs8 -> bf16-acc zero-copy bf16 drain XDNA 2 kernel (v3).
# Single compiled xclbin (atb-bfp16/final.xclbin) + standalone C++ TXN emitter (zero Python/MLIR runtime deps).
# Usage:
#   python3 atb_bfp16.py --build-dir <out> [--emit-inc <path>] [--verify]
import argparse
import os
import shutil
import numpy as np
import aie.iron as iron
from aie.iron import (
    Buffer, DispatchTime, ExternalFunction, In, ObjectFifo, Out,
    Program, Runtime, TaskGroup, Worker, WorkerRuntimeBarrier, require,
)
from aie.iron.device import Tile
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.config import cxx_header_path
from aie.utils.benchmark import run_iters
from aie.utils import bfp as B

HERE = os.path.dirname(os.path.abspath(__file__))
KD = os.path.expanduser("~/Projects/mlir-aie/aie_kernels")

COLS, ROWS = 8, 4
M_CORE, N_CORE, K_STEP, RHO = 128, 128, 64, 4
M_A = M_CORE // RHO                             # 32
M_WAVE = ROWS * M_CORE                          # 512
N_WAVE = COLS * N_CORE                          # 1024
A_TILE_WORDS = (M_A * K_STEP * 9 // 8) // 4     # 576 words = 2304 B
B_TILE_WORDS = (N_CORE * K_STEP * 9 // 8) // 4  # 2304 words = 9216 B
C_TILE_WORDS = (M_CORE * N_CORE * 2) // 4       # 8192 words = 32768 B bf16 per core
C_COL_WORDS = ROWS * C_TILE_WORDS               # 32768 words = 131072 B bf16 per col per wave

# Virtual bounds baked into the generated TXN emitter's bounds checks:
# A: 1 GiB (256M i32), W: 1 GiB (256M i32), C: 1 GiB bf16 (256M i32 = 512M bf16 elems)
VIRT_A_WORDS = 256 * 1024 * 1024
VIRT_W_WORDS = 256 * 1024 * 1024
VIRT_C_WORDS = 256 * 1024 * 1024


def pack_a_atb(A_f32):
    M, K = A_f32.shape
    assert M % M_WAVE == 0 and K % K_STEP == 0
    enc = B.encode(A_f32, rounding="conv_even").reshape(M, K // 8, 9)
    # ROWS on outside -> each core owns 128 contiguous output rows
    e = enc.reshape(M // M_WAVE, ROWS, RHO, 2, 2, 8, K // K_STEP, K_STEP // 8, 9)
    return np.ascontiguousarray(e.transpose(0, 1, 6, 2, 3, 7, 4, 5, 8)).reshape(-1)


def pack_b_atb(W_f32):
    N, K = W_f32.shape
    assert N % N_WAVE == 0 and K % K_STEP == 0
    enc = B.encode(W_f32, rounding="conv_even").reshape(N, K // 8, 9)
    e = enc.reshape(N // N_WAVE, COLS, N_CORE // 16, 2, 8, K // K_STEP, K_STEP // 8, 9)
    return np.ascontiguousarray(e.transpose(0, 1, 5, 2, 6, 3, 4, 7)).reshape(-1)


def unpack_c_atb(c_i32, m_waves, n_waves):
    # Contiguous g = nw * m_waves + mw block-linear bf16 layout:
    # (n_waves, m_waves, COLS=8, ROWS=4, RHO=4, br=2, blk=8, hm=2, hn=2, r=8, t=8)
    u16 = c_i32[: m_waves * n_waves * COLS * C_COL_WORDS].view(np.uint16).reshape(
        n_waves, m_waves, COLS, ROWS, RHO, 2, N_CORE // 16, 2, 2, 8, 8
    )
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.transpose(1, 3, 4, 5, 7, 9, 0, 2, 6, 8, 10).reshape(m_waves * M_WAVE, n_waves * N_WAVE)


@iron.jit(aiecc_flags=["--dynamic-objFifos"])
def atb_bfp16_v3(
    A: In,
    W: In,
    C: Out,
    *,
    M_WAVES: DispatchTime[np.int32],
    K_STEPS: DispatchTime[np.int32],
    N_WAVES: DispatchTime[np.int32],
):
    i32 = np.dtype[np.int32]
    at_l1 = np.ndarray[(A_TILE_WORDS,), i32]
    at_l2 = np.ndarray[(RHO * A_TILE_WORDS,), i32]
    bt_l1 = np.ndarray[(B_TILE_WORDS,), i32]
    ct_l1 = np.ndarray[(C_TILE_WORDS,), i32]
    ct_l2 = np.ndarray[(C_COL_WORDS,), i32]
    rtp_ty = np.ndarray[(2,), i32]

    src = os.path.join(HERE, "atb_bfp16.cc")
    flags = [
        f"-I{KD}",
        f"-I{HERE}",
        "-mllvm",
        "-aie-postpipeliner-maxii=120",
        "-mllvm",
        "-aie-postpipeliner-maxtry-ii=50",
    ]
    k_first = ExternalFunction(
        "atb_mac_first",
        object_file_name="atb_bfp16_v3.o",
        source_file=src,
        arg_types=[at_l1, bt_l1, ct_l1, np.int32],
        include_dirs=[cxx_header_path(), KD, HERE],
        compile_flags=flags,
    )
    k_acc = k_first.object_file.bind("atb_mac_acc", [at_l1, bt_l1, ct_l1, np.int32])
    k_rnd = k_first.object_file.bind("atb_init_rnd", [])

    a_l3l2, a_l2l1 = [], []
    for row in range(ROWS):
        fa = ObjectFifo(at_l2, name=f"A3_{row}", depth=2)
        a_l3l2.append(fa)
        a_l2l1.append(fa.cons().forward(tile=Tile(row, 1), obj_type=at_l1, name=f"A2_{row}", depth=2))

    b_l3l2, b_l2l1 = [], []
    c_l2l3 = []
    c_l1l2 = [[] for _ in range(ROWS)]
    for col in range(COLS):
        bw = ObjectFifo(bt_l1, name=f"B3_{col}", depth=2)
        b_l3l2.append(bw)
        b_l2l1.append(bw.cons().forward(tile=Tile(col, 1), obj_type=bt_l1, name=f"B2_{col}", depth=2))

        cw = ObjectFifo(ct_l2, name=f"C3_{col}", depth=2)
        c_l2l3.append(cw)
        cj = cw.prod().join(
            [r * C_TILE_WORDS for r in range(ROWS)],
            tile=Tile(col, 1),
            obj_types=[ct_l1] * ROWS,
            names=[f"C2_{col}_{r}" for r in range(ROWS)],
            depths=[1] * ROWS,
        )
        for r in range(ROWS):
            c_l1l2[r].append(cj[r])

    rtps = [[Buffer(rtp_ty, name=f"rtp_{r}_{c}", use_write_rtp=True) for c in range(COLS)] for r in range(ROWS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(COLS)] for _ in range(ROWS)]

    def core_fn(in_a, in_b, out_c, f_rnd, f_first, f_acc, rtp, barrier):
        f_rnd()
        barrier.wait_for_value(1)
        k_rem = rtp[0]
        total_tiles = rtp[1]
        barrier.release_with_value(1)
        for _ in range_(total_tiles):
            co = out_c.acquire(1)
            wb = in_b.acquire(1)
            for st in range(RHO):
                xa = in_a.acquire(1)
                f_first(xa, wb, co, st)
                in_a.release(1)
            in_b.release(1)
            for _ in range_(k_rem):
                wb = in_b.acquire(1)
                for st in range(RHO):
                    xa = in_a.acquire(1)
                    f_acc(xa, wb, co, st)
                    in_a.release(1)
                in_b.release(1)
            out_c.release(1)

    workers = Worker.grid(
        ROWS,
        COLS,
        lambda row, col: Worker(
            core_fn,
            [
                a_l2l1[row].cons(),
                b_l2l1[col].cons(),
                c_l1l2[row][col].prod(),
                k_rnd,
                k_first,
                k_acc,
                rtps[row][col],
                barriers[row][col],
            ],
            stack_size=0x600,
        ),
    )

    def tap(total, off, sizes, strides):
        return TensorAccessPattern((total,), off, sizes, strides)

    def seq(a, w, c, m_waves, k_steps, n_waves, A_hs, B_hs, C_hs):
        require(m_waves > 0, "m_waves > 0")
        require(k_steps > 0, "k_steps > 0")
        require(n_waves > 0, "n_waves > 0")

        total_tiles = m_waves * n_waves
        for row in range(ROWS):
            for col in range(COLS):
                rtps[row][col][0] = k_steps - 1
                rtps[row][col][1] = total_tiles
                barriers[row][col].set(1)

        a_wave_words = k_steps * (RHO * A_TILE_WORDS)
        b_col_words = k_steps * B_TILE_WORDS
        a_total = m_waves * ROWS * a_wave_words
        b_total = n_waves * COLS * b_col_words
        c_total = total_tiles * COLS * C_COL_WORDS

        # nw outer, mw inner: keeps each 1024-col W wave hot in Strix Halo's 32 MB MALL across M-waves,
        # while draining C contiguously in g-order (zero row-stride DRAM page misses).
        for g, tg in TaskGroup.pipelined(total_tiles, depth=4):
            nw = g // m_waves
            mw = g % m_waves
            for row in range(ROWS):
                a_off = (mw * ROWS + row) * a_wave_words
                A_hs[row].fill(
                    a,
                    tap=tap(a_total, a_off, [k_steps, RHO, A_TILE_WORDS], [RHO * A_TILE_WORDS, A_TILE_WORDS, 1]),
                    group=tg,
                    wait=True,
                )
            for col in range(COLS):
                b_off = (nw * COLS + col) * b_col_words
                B_hs[col].fill(
                    w,
                    tap=tap(b_total, b_off, [k_steps, 4, 576], [2304, 576, 1]),
                    group=tg,
                    wait=True,
                )
            for col in range(COLS):
                c_off = (g * COLS + col) * C_COL_WORDS
                C_hs[col].drain(
                    c,
                    tap=tap(c_total, c_off, [64, 512], [512, 1]),
                    group=tg,
                    wait=True,
                )

    rt = Runtime(
        seq,
        [
            A,
            W,
            C,
            M_WAVES,
            K_STEPS,
            N_WAVES,
            [a_l3l2[r].prod(tile=Tile(r, 0)) for r in range(ROWS)],
            [b_l3l2[c].prod(tile=Tile(c, 0)) for c in range(COLS)],
            [c_l2l3[c].cons(tile=Tile(c, 0)) for c in range(COLS)],
        ],
    )
    return Program(iron.get_current_device(), rt, workers=[w for r in workers for w in r]).resolve_program()


def compile_universal(out_dir, emit_inc=None):
    os.makedirs(out_dir, exist_ok=True)
    spec = atb_bfp16_v3.specialize(
        A=np.ndarray[(VIRT_A_WORDS,), np.dtype[np.int32]],
        W=np.ndarray[(VIRT_W_WORDS,), np.dtype[np.int32]],
        C=np.ndarray[(VIRT_C_WORDS,), np.dtype[np.int32]],
    )
    spec.compile()
    src_dir = os.path.dirname(spec.get_dispatch_lib_path())
    xcl = os.path.join(src_dir, "final.xclbin")
    dcpp = os.path.join(src_dir, "dispatch_gen.cpp")
    shutil.copy2(xcl, os.path.join(out_dir, "final.xclbin"))
    shutil.copy2(dcpp, os.path.join(out_dir, "dispatch_gen.cpp"))
    if emit_inc:
        with open(dcpp, "r") as fin:
            lines = fin.readlines()
        out_lines = []
        for ln in lines:
            if ln.startswith('extern "C" AIE_DISPATCH_EXPORT'):
                break
            out_lines.append(ln)
        with open(emit_inc, "w") as fout:
            fout.writelines(out_lines)
    print(f"atb-bfp16: compiled {os.path.join(out_dir, 'final.xclbin')} ({os.path.getsize(xcl)} bytes)")


def verify_silicon():
    cases = [
        ("512x64->1024 (K_STEPS=1 edge)", 512, 64, 1024),
        ("512x2048->2048", 512, 2048, 2048),
        ("2048x2048->3072", 2048, 2048, 3072),
    ]
    max_a = max(M * K * 9 // 8 // 4 for _, M, K, _ in cases)
    max_w = max(N * K * 9 // 8 // 4 for _, _, K, N in cases)
    max_c = max(M * N // 2 for _, M, _, N in cases) + 4096
    at_dev = iron.zeros(max_a, dtype=np.int32, device="npu")
    wt_dev = iron.zeros(max_w, dtype=np.int32, device="npu")
    ct_dev = iron.zeros(max_c, dtype=np.int32, device="npu")
    rng = np.random.default_rng(7)
    for label, M, K, N in cases:
        A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.25
        a_pk = pack_a_atb(A).view(np.int32)
        w_pk = pack_b_atb(W).view(np.int32)
        a_host = np.zeros(max_a, dtype=np.int32)
        w_host = np.zeros(max_w, dtype=np.int32)
        a_host[: a_pk.size] = a_pk
        w_host[: w_pk.size] = w_pk
        ct_dev[:] = np.full(max_c, 0x12345678, dtype=np.int32)
        at_dev[:] = a_host
        wt_dev[:] = w_host
        bench = run_iters(
            atb_bfp16_v3,
            at_dev,
            wt_dev,
            ct_dev,
            M_WAVES=M // M_WAVE,
            K_STEPS=K // K_STEP,
            N_WAVES=N // N_WAVE,
            warmup=3,
            iters=10,
        )
        raw = ct_dev.numpy()
        c_used = M * N // 2
        assert np.all(raw[c_used : c_used + 4096] == 0x12345678), f"{label}: trailing sentinel clobbered!"
        got = unpack_c_atb(raw, M // M_WAVE, N // N_WAVE)
        ref = A[:128].astype(np.float64) @ W.astype(np.float64).T
        sub = got[:128, :N].astype(np.float64)
        corr = float(np.corrcoef(sub.ravel(), ref.ravel())[0, 1])
        assert corr > 0.9995, f"{label}: low corr {corr}"
        tf = 2.0 * M * K * N / bench.npu.avg_us / 1e6
        print(f"atb-bfp16 verify [{label}]: corr={corr:.6f} avg={bench.npu.avg_us:.0f} us ({tf:.2f} TF)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="", help="Compile universal xclbin + dispatch_gen.cpp into this dir")
    ap.add_argument("--emit-inc", default="", help="Write stripped dispatch inc file for src/npu/atb_bfp16_dispatch.inc")
    ap.add_argument("--verify", action="store_true", help="Run live silicon correlation & sentinel check")
    args = ap.parse_args()
    if args.build_dir:
        compile_universal(args.build_dir, args.emit_inc or None)
    if args.verify or not args.build_dir:
        verify_silicon()


if __name__ == "__main__":
    main()
