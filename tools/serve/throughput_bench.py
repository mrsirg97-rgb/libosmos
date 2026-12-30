#!/usr/bin/env python3
"""tools/serve/throughput_bench.py - multi-stream throughput and SSD slot reuse scaling on osmos-serve --parallel N.

    python3 tools/serve/throughput_bench.py (--config <pack dir|osmos.json> | --model <first shard>) \\
        [--dspark <drafter|inline>] [--picks <file>] [--text code|prose | --prompts <token dir>] \\
        [--streams 1,2,4,8] [--modes drafted,plain] [--json out.json] [--against base.json]
"""
import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_text  # noqa: E402
from agent_bench import Text  # noqa: E402
from drive import (  # noqa: E402
    Multi,
    default_slot_parent,
    gpu_mib,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    pack_serve_args,
    with_drafter,
    pct,
)

TURNS = (("A", "A1"), ("A", "A2"), ("B", "B1"), ("A", "A3"))
WAIT_BEFORE = {"B1": 0, "A3": 1}
SERVED = {"A1": "fresh", "A2": "in place", "B1": "fresh", "A3": "from the SSD"}


def workload(seed, i, lo, hi):
    rng = random.Random(f"{seed}.{i}")
    return [rng.randint(lo, hi) for _ in TURNS]


def union(spans):
    total, end = 0.0, None
    for s, e in sorted(spans):
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def merged(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def clean_decode(ts):
    """Exact token count over intervals where >=1 stream decodes and 0 streams read a prompt."""
    reads, win = merged([t["read"] for t in ts]), []
    for s, e in merged([t["decode"] for t in ts]):
        cur = s
        for rs, re_ in reads:
            if re_ <= cur or rs >= e:
                continue
            if rs > cur:
                win.append((cur, rs))
            cur = max(cur, re_)
        if cur < e:
            win.append((cur, e))
    dur = sum(e - s for s, e in win)
    if dur <= 0.0:
        return 0.0
    tok = 0
    for t in ts:
        # exclude prefill-produced first token times[0]; count decode tokens actually emitted inside win
        for tm in t["times"][1:]:
            if any(s <= tm <= e for s, e in win):
                tok += 1
    return tok / dur


def run(exe, args, n, plans, text, spec, answer):
    turns, errors = [], []
    turns_mu = threading.Lock()
    with Multi(exe, args) as eng:
        notes = [x for x in eng.notes if "budget" in x or "sizing" in x]
        rid_mu = threading.Lock()
        rid_next = [0]
        t0 = [0.0]

        def mark_t0():
            t0[0] = time.monotonic()

        start = threading.Barrier(n + 1, action=mark_t0)
        waits = [threading.Barrier(n), threading.Barrier(n)]

        # Pre-compute turn-0 prompts and send deterministically 0..n-1 before threads wait
        hist = [{"A": [], "B": []} for _ in range(n)]
        a1_prompts = [text.take(f"{i}.A1", plans[i][0]) for i in range(n)]

        def stream(i):
            start.wait()
            try:
                for idx, ((conv, label), new) in enumerate(zip(TURNS, plans[i])):
                    if idx == 0:
                        rid = i + 1
                        prompt = a1_prompts[i]
                        ts = t0[0]
                    else:
                        if label in WAIT_BEFORE:
                            waits[WAIT_BEFORE[label]].wait()
                        prompt = hist[i][conv] + text.take(f"{i}.{label}", new)
                        with rid_mu:
                            rid = rid_next[0] = rid_next[0] + 1
                        ts = eng.send(rid, prompt, answer, spec=spec)
                    r = eng.wait(rid)
                    if "err" in r or not r["tokens"]:
                        raise RuntimeError(f"stream {i} {label}: {r.get('err', 'no tokens')}")
                    times = list(r["times"])
                    rec = {
                        "stream": i, "turn": label, "new": new, "prompt": len(prompt),
                        "reused": r.get("reused", 0), "via": r["pp"][0][7] if r["pp"] and len(r["pp"][0]) > 7 else "?",
                        "first": times[0] - ts, "read": (ts, times[0]), "decode": (times[0], times[-1]),
                        "times": times, "tokens": len(r["tokens"]), "hash": f"{hash_tokens(r['tokens']):016x}",
                        "drafted": r.get("drafted", 0), "accepted": r.get("accepted", 0),
                    }
                    with turns_mu:
                        turns.append(rec)
                    hist[i][conv] = prompt + r["tokens"]
            except threading.BrokenBarrierError:
                pass
            except Exception as e:  # noqa: BLE001
                with turns_mu:
                    errors.append(str(e))
                for w in waits:
                    w.abort()

        rid_next[0] = n
        threads = [threading.Thread(target=stream, args=(i,)) for i in range(n)]
        for th in threads:
            th.start()
        mem0 = gpu_mib()
        t0[0] = eng.send_many([(i + 1, a1_prompts[i], answer, spec) for i in range(n)])
        start.wait()
        for th in threads:
            th.join()
        wall = max(0.0, time.monotonic() - t0[0])
        mem1 = gpu_mib()
    return {
        "streams": n, "wall": wall,
        "turns": sorted(turns, key=lambda t: (t["stream"], t["turn"])),
        "errors": errors, "mem": (mem0, mem1), "notes": notes,
    }


def summarize(res):
    ts = res["turns"]
    answers = sum(t["tokens"] for t in ts)
    dec = union([t["decode"] for t in ts])
    rd = union([t["read"] for t in ts])
    own = [(t["tokens"] - 1) / (t["decode"][1] - t["decode"][0])
           for t in ts if t["tokens"] > 1 and t["decode"][1] > t["decode"][0]]
    firsts = {}
    for t in ts:
        firsts.setdefault(SERVED[t["turn"]], []).append(t["first"])
    drafted, accepted = sum(t["drafted"] for t in ts), sum(t["accepted"] for t in ts)
    return {
        "answers": answers,
        "overall": answers / res["wall"] if res["wall"] > 0 else 0.0,
        "decode": answers / dec if dec else 0.0,
        "clean": clean_decode(ts),
        "own": statistics.median(own) if own else 0.0,
        "read": sum(t["new"] for t in ts) / rd if rd else 0.0,
        "firsts": {k: pct(v, 50) for k, v in firsts.items()},
        "via": {k: sum(1 for t in ts if t["via"] == k) for k in sorted({t["via"] for t in ts})},
        "accept": accepted / drafted if drafted else None,
    }


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Multi-stream throughput & SSD slot-reuse scaling benchmark.")
    ap.add_argument("--config", help="pack dir or osmos.json")
    ap.add_argument("--model", help="first GGUF shard (required without --config)")
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--picks")
    ap.add_argument("--dspark", "--drafter", dest="dspark", help="drafter path or 'inline'")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--max-tokens", default="4096")
    ap.add_argument("--ctx", type=int, default=32768, help="each lane's context")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--modes", help="drafted,plain (default: drafted,plain with drafter else plain)")
    ap.add_argument("--answer", type=int, default=384, help="an answer's most tokens")
    ap.add_argument("--new", default="2000,4000", help="a turn's new tokens: lo,hi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--text", default="code", choices=bench_text.KINDS, help="the shipped text the turns are cut from")
    ap.add_argument("--prompts",
                    help="a directory with calib16k.txt and p8192.txt, token ids of this model, in place of --text")
    ap.add_argument("--slot-parent", default=None, help="parent dir for temp slot folder (default: ~/bench if present, else tempdir)")
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra flag for osmos-serve")
    ap.add_argument("--json", help="every turn's record written here")
    ap.add_argument("--against", help="an earlier --json: verify every stream hash matches")
    a = ap.parse_args()

    cfg = {}
    if a.config:
        cfg, _ = load_pack_config(a.config)
    if a.model:
        cfg["model"] = a.model
    if a.engram:
        cfg["engram"] = a.engram
    if a.stream_ngram:
        cfg["stream_ngram"] = True
    if a.dspark:
        cfg = with_drafter(cfg, a.dspark)
    if a.picks:
        cfg["picks"] = a.picks
    if not cfg.get("model"):
        ap.error("--model or --config is required")
    has_drafter = bool(cfg.get("drafter"))

    counts = [int(x) for x in a.streams.split(",")]
    modes = a.modes.split(",") if a.modes else (["drafted", "plain"] if has_drafter else ["plain"])
    bad = [m for m in modes if m not in ("plain", "drafted")]
    if bad or not modes:
        print(f"--modes: plain and/or drafted, not {a.modes!r}", file=sys.stderr)
        return 2
    if "drafted" in modes and not has_drafter:
        print("--modes drafted needs --dspark / --drafter (or a pack config with drafter)", file=sys.stderr)
        return 2
    slot_parent = default_slot_parent(a.slot_parent)
    if not os.path.isdir(slot_parent):
        print(f"--slot-parent {slot_parent!r} is not an existing directory", file=sys.stderr)
        return 2

    lo, hi = (int(x) for x in a.new.split(","))
    read = (bench_text.load_dir(a.prompts, ["calib16k.txt", "p8192.txt"]) if a.prompts
            else bench_text.load(a.text, cfg["model"], a.exe))
    measured = bench_text.provenance(cfg, a.exe, [read]) if a.json else None
    text = Text(read.ids)
    plans = [workload(a.seed, i, lo, hi) for i in range(max(counts))]
    print(f"streams {a.streams}, modes {','.join(modes)}: each stream {len(TURNS)} turns of {lo}-{hi} new tokens "
          f"(seed {a.seed}), answers up to {a.answer}; budget {a.budget}, {a.ctx}-token lanes", flush=True)
    runs, ok = [], True
    for mode in modes:
        for n in counts:
            with tempfile.TemporaryDirectory(prefix="osmos-tput-slots-", dir=slot_parent) as slots:
                args = (pack_serve_args(cfg, include_drafter=(mode == "drafted"))
                        + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                           "--parallel", str(n), "--slot-dir", slots, "--slot-ram-gb", "0"] + a.osmos_flag)
                res = run(a.exe, args, n, plans, text, 1 if mode == "drafted" else 0, a.answer)
            res["mode"] = mode
            s = res["summary"] = summarize(res)
            runs.append(res)
            print(f"\n{mode}, {n} stream{'s' if n > 1 else ''}: wall {res['wall']:.1f} s; {len(res['turns'])} of "
                  f"{n * len(TURNS)} turns; VRAM + GTT {res['mem'][0]} -> {res['mem'][1]} MiB", flush=True)
            for x in res["notes"]:
                print(f"  {x}")
            for e in res["errors"]:
                print(f"  ERR {e}")
            ok &= not res["errors"] and len(res["turns"]) == n * len(TURNS)
            print(f"  answers {s['answers']} tokens: {s['overall']:.1f} tok/s overall, decode {s['decode']:.1f} tok/s "
                  f"(no prompt read beside it {s['clean']:.1f}; a stream's own {s['own']:.1f}); prompts read {s['read']:.0f} tok/s"
                  + (f"; drafts accepted {100 * s['accept']:.0f}%" if s["accept"] is not None else ""))
            print("  first token p50: " + ", ".join(f"{k} {v:.2f} s" for k, v in s["firsts"].items())
                  + "; served: " + ", ".join(f"{k} {v}" for k, v in s["via"].items()), flush=True)

    seen, diff = {}, []
    for res in runs:
        for t in res["turns"]:
            key = f"{t['stream']}.{t['turn']}"
            if seen.setdefault(key, (t["hash"], res["mode"], res["streams"]))[0] != t["hash"]:
                h, m, c = seen[key]
                diff.append(f"stream {key}: {t['hash']} at {res['mode']} x{res['streams']}, {h} at {m} x{c}")
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            old = json.load(f).get("hashes", {})
        for key in sorted(set(seen) | set(old)):
            if key not in old:
                diff.append(f"stream {key}: missing in {a.against}")
            elif key not in seen:
                diff.append(f"stream {key}: missing in current run")
            elif seen[key][0] != old[key]:
                diff.append(f"stream {key}: {seen[key][0]}, {old[key]} in {a.against}")
    if not seen:
        diff.append("no turn answered: nothing was checked")
    for d in diff:
        print(f"  DIFFERENT {d}")
    print(f"\nanswers: {len(seen)} stream turns, "
          + ("every one the same at every count and mode" if not diff else f"{len(diff)} different (above)")
          + (f" and as {a.against}'s" if a.against and not diff else ""))
    print("\nscaling (decode tok/s across streams, no prompt read beside it; x the one stream's):")
    for mode in modes:
        base = next((r["summary"]["clean"] for r in runs if r["mode"] == mode and r["streams"] == counts[0]), 0)
        print(f"  {mode:8s} " + "  ".join(
            f"{r['streams']}: {r['summary']['clean']:6.1f} ({r['summary']['clean'] / base if base else 0:.2f}x)"
            for r in runs if r["mode"] == mode))
    if a.json and seen:
        strip = lambda t: {k: v for k, v in t.items() if k != "times"}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"measured": measured,
                       "hashes": {k: v[0] for k, v in seen.items()},
                       "runs": [{**{k: v for k, v in r.items() if k not in ("notes", "turns")},
                                 "turns": [strip(t) for t in r["turns"]]} for r in runs]}, f, indent=1)
    ok &= not diff
    print("\nevery turn answered, every answer the same" if ok else "\na turn failed or an answer differed (above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
