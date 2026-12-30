#!/usr/bin/env python3
"""tools/serve/decode_bench.py - deterministic multi-lane decode scaling and bit-exactness check on osmos-serve.

    python3 tools/serve/decode_bench.py (--config <pack dir|osmos.json> | --model <first shard>) \\
        [--dspark <drafter|inline>] [--picks <file>] [--text code,prose | --prompts <token dir>] \\
        [--streams 1,2,4,8] [--modes plain,drafted] [--prompt-len 2048] [--decode 128] \\
        [--json out.json] [--against base.json]

Every stream receives its own slice of the text (offset i * --stride, length --prompt-len) sent in deterministic order
0..n-1 via a single atomic flush, and generates up to --decode greedy tokens concurrently. The text is the shipped code
and prose in the model's own tokens: draft acceptance differs between them, so drafted speed is reported for each; plain
speed does not, so plain reads code at every stream count and prose once, to check the drafted answers against.
--prompts reads calib16k.txt (token ids of this model) from a directory instead. Reports both steady
S-stream decode [t0, min(last_t)] and full post-prefill clean decode [t0, max(last_t)], scaling vs the first stream
count, and verifies every stream hashes identically across all stream counts, modes, and --against.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_text  # noqa: E402
from drive import (  # noqa: E402
    Multi,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    pack_serve_args,
    with_drafter,
)


def run_one(eng, rid0, prompts, decode, spec):
    n = len(prompts)
    results, errors = {}, []
    ts = eng.send_many([(rid0 + i, prompts[i], decode, spec) for i in range(n)])
    for i in range(n):
        try:
            r = eng.wait(rid0 + i)
            if "err" in r or not r["tokens"]:
                raise RuntimeError(f"stream {i}: {r.get('err', 'no tokens')}")
            times = list(r["times"])
            results[i] = {
                "stream": i,
                "tokens": len(r["tokens"]),
                "hash": f"{hash_tokens(r['tokens']):016x}",
                "first": times[0] - ts,
                "times": times,
                "accepted": r.get("accepted", 0),
                "drafted": r.get("drafted", 0),
            }
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))

    if errors or len(results) != n:
        return {"streams": n, "errors": errors, "turns": [], "steady": 0.0, "clean": 0.0, "dur": 0.0,
                "steady_dur": 0.0, "accept": None}

    t0 = max(r["times"][0] for r in results.values())
    t_min = min(r["times"][-1] for r in results.values())
    t_max = max(r["times"][-1] for r in results.values())
    dur = t_max - t0
    steady_dur = max(0.0, t_min - t0)
    clean_toks = sum(sum(1 for t in r["times"] if t > t0) for r in results.values())
    steady_toks = sum(sum(1 for t in r["times"] if t0 < t <= t_min) for r in results.values()) if steady_dur > 0 else 0
    tot_toks = sum(r["tokens"] for r in results.values())
    acc = sum(r["accepted"] for r in results.values())
    dr = sum(r["drafted"] for r in results.values())
    turns = [{k: v for k, v in results[i].items() if k != "times"} for i in range(n)]
    return {
        "streams": n,
        "errors": [],
        "turns": turns,
        "tokens": tot_toks,
        "clean_tokens": clean_toks,
        "steady_tokens": steady_toks,
        "dur": dur,
        "steady_dur": steady_dur,
        "clean": clean_toks / dur if dur > 0 else 0.0,
        "steady": steady_toks / steady_dur if steady_dur > 0 else 0.0,
        "accepted": acc,
        "drafted": dr,
        "accept": acc / dr if dr else None,
    }


def show(res, decode):
    acc = f"  acc={res['accepted']}/{res['drafted']} ({100 * res['accept']:.1f}%)" if res["accept"] is not None else ""
    print(f"  {res['mode']:7s} {res['text']:6s} S={res['streams']}: steady {res['steady']:6.1f} tok/s  "
          f"clean {res['clean']:6.1f} tok/s  ({res.get('steady_tokens', 0)}/{res.get('clean_tokens', 0)}/"
          f"{res.get('tokens', 0)} tok in {res['steady_dur']:.2f}s/{res['dur']:.2f}s){acc}", flush=True)
    for e in res["errors"]:
        print(f"    ERR {e}", flush=True)
    short = [f"{t['stream']} ({t['tokens']})" for t in res["turns"] if t["tokens"] < decode]
    if short:
        print(f"    NOTE stopped before {decode} tokens: stream {', '.join(short)}; steady ends at the first stop",
              flush=True)


def kinds_read(kinds, mode, n, counts, modes):
    """The texts one engine reads: plain reads every one only at the largest count, or when nothing is drafted."""
    if mode == "drafted" or "drafted" not in modes or n == max(counts):
        return kinds
    return kinds[:1]


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Deterministic multi-lane decode scaling and bit-exactness benchmark.")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--config", help="pack dir or osmos.json (populates model/drafter/engram/picks/flags)")
    ap.add_argument("--model", help="first GGUF shard (required without --config)")
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--dspark", "--drafter", dest="dspark", help="drafter path or 'inline' (enables drafted mode)")
    ap.add_argument("--picks")
    ap.add_argument("--text", default=",".join(bench_text.KINDS), help="the shipped text: code and/or prose")
    ap.add_argument("--prompts", help="a directory with calib16k.txt, token ids of this model, in place of --text")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--modes", help="plain,drafted (default: plain, and drafted when a drafter is configured)")
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--stride", type=int,
                    help="tokens between streams' slices (default: --prompt-len; 512 with --prompts)")
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--max-tokens", default="4096")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--osmos-flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json", help="write results and hashes here")
    ap.add_argument("--against", help="earlier --json: verify every stream hash matches")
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
    modes = a.modes.split(",") if a.modes else ["plain"] + (["drafted"] if has_drafter else [])
    bad = [m for m in modes if m not in ("plain", "drafted")]
    if bad or not modes:
        print(f"--modes: plain and/or drafted, not {a.modes!r}", file=sys.stderr)
        return 2
    if "drafted" in modes and not has_drafter:
        print("--modes drafted needs --dspark / --drafter (or a pack config with drafter)", file=sys.stderr)
        return 2
    kinds = a.text.split(",")
    if not set(kinds) <= set(bench_text.KINDS) or len(set(kinds)) != len(kinds):
        ap.error(f"--text: code and/or prose, not {a.text!r}")
    texts = ([bench_text.load_dir(a.prompts, ["calib16k.txt"])] if a.prompts
             else [bench_text.load(k, cfg["model"], a.exe) for k in kinds])
    kinds = [t.kind for t in texts]
    stride = a.stride if a.stride is not None else (512 if a.prompts else a.prompt_len)
    prompts = {t.kind: bench_text.slices(t.ids, max(counts), a.prompt_len, stride) for t in texts}

    env = dict(os.environ)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    print(f"streams {a.streams}, modes {','.join(modes)}: prompt_len {a.prompt_len}, decode {a.decode}, "
          f"budget {a.budget}, ctx {a.ctx}", flush=True)
    runs, ok = [], True
    for mode in modes:
        for n in counts:
            args = (pack_serve_args(cfg, include_drafter=(mode == "drafted"))
                    + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                       "--parallel", str(n), "--no-slots"]
                    + a.osmos_flag)
            with Multi(a.exe, args, env) as eng:
                got = [(k, run_one(eng, 1 + j * n, prompts[k][:n], a.decode, 1 if mode == "drafted" else 0))
                       for j, k in enumerate(kinds_read(kinds, mode, n, counts, modes))]
            for kind, res in got:
                res["mode"], res["text"] = mode, kind
                runs.append(res)
                ok &= not res["errors"] and len(res["turns"]) == n
                show(res, a.decode)

    seen, diff = {}, []
    for res in runs:
        for t in res["turns"]:
            key = str(t["stream"]) if res["text"] == "custom" else f"{res['text']}.{t['stream']}"
            if seen.setdefault(key, (t["hash"], res["mode"], res["streams"]))[0] != t["hash"]:
                h, m, c = seen[key]
                diff.append(f"stream {key}: {t['hash']} at {res['mode']} S={res['streams']}, {h} at {m} S={c}")
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            old = json.load(f).get("hashes", {})
        for key in sorted(set(seen) | set(old)):
            if key not in old:
                diff.append(f"stream {key}: missing in {a.against}")
            elif key not in seen:
                diff.append(f"stream {key}: missing in current run")
            elif old[key] != seen[key][0]:
                diff.append(f"stream {key}: {seen[key][0]}, {old[key]} in {a.against}")
    if not seen:
        diff.append("no stream answered: nothing was checked")
    for d in diff:
        print(f"  DIFFERENT {d}", flush=True)

    for metric, label in (("steady", "steady S-stream decode tok/s [t0, min(last_t)]"),
                          ("clean", "clean post-prefill decode tok/s [t0, max(last_t)]")):
        print(f"\nscaling ({label}; x first stream count):")
        for mode, kind in ((m, k) for m in modes for k in kinds):
            row = [r for r in runs if r["mode"] == mode and r["text"] == kind]
            if len(row) != len(counts):
                continue
            base = row[0][metric]
            print(f"  {mode:8s} {kind:6s} " + "  ".join(
                f"{r['streams']}: {r[metric]:6.1f} ({r[metric] / base if base else 0.0:.2f}x)" for r in row))

    if a.json and seen:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"measured": dict(bench_text.provenance(cfg, a.exe, texts), prompt_len=a.prompt_len,
                                        stride=stride,
                                        decode=a.decode, ctx=a.ctx, budget=a.budget, flags=a.osmos_flag),
                       "hashes": {k: v[0] for k, v in seen.items()}, "runs": runs}, f, indent=1)
    ok &= not diff
    print("\nevery stream answered, every answer bit-exact" if ok else "\nFAILED: error or hash diff above", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
