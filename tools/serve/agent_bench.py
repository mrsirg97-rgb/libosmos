#!/usr/bin/env python3
"""tools/serve/agent_bench.py - concurrent multi-agent benchmark on osmos-serve --parallel N.

    python3 tools/serve/agent_bench.py (--config <pack dir|osmos.json> | --model <first shard>) \\
        [--picks <file>] [--dspark <drafter|inline>] [--agents 4] [--turns 8] [--seed 1] \\
        [--text code|prose | --prompts <token dir>] [--fast] [--plain] [--json OUT.json] [--against BASE.json]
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
from drive import (  # noqa: E402
    Multi,
    default_slot_parent,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    pack_serve_args,
    with_drafter,
    pct,
)


def workload(seed, agents, turns, fast=False):
    rng = random.Random(seed)
    plan = []
    for _ in range(agents):
        ts = []
        for k in range(turns):
            if fast:
                new = rng.randint(512, 1024) if k == 0 else rng.randint(64, 256)
                ts.append({"new": new, "max_new": rng.randint(32, 64), "tool_s": 0.0})
            else:
                if k == 0:
                    new = rng.randint(4000, 12000)
                elif rng.random() < 0.1:
                    new = rng.randint(5000, 20000)
                else:
                    new = int(150 * (2000 / 150) ** rng.random())
                ts.append({"new": new, "max_new": rng.randint(64, 400), "tool_s": rng.uniform(0.5, 5.0)})
        plan.append(ts)
    return plan


class Text:
    def __init__(self, ids):
        self.ids = ids

    def take(self, key, n):
        at = random.Random(key).randrange(len(self.ids))
        return [self.ids[(at + i) % len(self.ids)] for i in range(n)]


def run(label, exe, args, env, plan, text, spec=1):
    turns, errors = [], []
    turns_mu = threading.Lock()
    done_at = [None] * len(plan)
    n_agents = len(plan)
    with Multi(exe, args, env) as eng:
        for n in eng.notes:
            print(f"  {n}", flush=True)
        rid_mu = threading.Lock()
        rid_next = [n_agents]
        t0, epoch0 = [0.0], [0.0]

        def mark_start():
            t0[0], epoch0[0] = time.monotonic(), time.time()

        warm = threading.Barrier(n_agents + 1, action=mark_start)
        turn0_prompts = [text.take(f"{i}.0", plan[i][0]["new"]) for i in range(n_agents)]

        def agent(i):
            history = []
            warm.wait()
            for k, t in enumerate(plan[i]):
                if k == 0:
                    rid = i + 1
                    prompt = turn0_prompts[i]
                    ts = t0[0]
                else:
                    prompt = history + text.take(f"{i}.{k}", t["new"])
                    with rid_mu:
                        rid = rid_next[0] = rid_next[0] + 1
                    ts = eng.send(rid, prompt, t["max_new"], spec=spec)
                try:
                    r = eng.wait(rid)
                except Exception as e:  # noqa: BLE001
                    with turns_mu:
                        errors.append(f"agent {i} turn {k}: {e}")
                    return
                if "err" in r or not r["tokens"]:
                    with turns_mu:
                        errors.append(f"agent {i} turn {k}: {r.get('err', 'no tokens')}")
                    return
                times = r["times"]
                rec = {
                    "agent": i, "turn": k, "new": t["new"], "reused": r.get("reused", 0),
                    "first": times[0] - ts, "done": times[-1] - ts, "tokens": len(r["tokens"]),
                    "hash": f"{hash_tokens(r['tokens']):016x}",
                }
                with turns_mu:
                    turns.append(rec)
                history = prompt + r["tokens"]
                if k + 1 < len(plan[i]) and t["tool_s"] > 0:
                    time.sleep(t["tool_s"])
            done_at[i] = time.monotonic() - t0[0]

        threads = [threading.Thread(target=agent, args=(i,)) for i in range(n_agents)]
        for th in threads:
            th.start()
        eng.send_many([(i + 1, turn0_prompts[i], plan[i][0]["max_new"], spec) for i in range(n_agents)])
        warm.wait()
        for th in threads:
            th.join()
        wall = time.monotonic() - t0[0]
        print(f"  window {epoch0[0]:.3f} {epoch0[0] + wall:.3f} (seconds since the epoch)", flush=True)
    return {"label": label, "turns": turns, "errors": errors, "wall": wall, "agents": done_at}


def report(res, total):
    print(f"\n{res['label']}", flush=True)
    for e in res["errors"]:
        print(f"  ERR {e}", flush=True)
    ts = res["turns"]
    done_s = ", ".join(f"{x:.0f}" if x is not None else "ERR" for x in res["agents"])
    print(f"  turns answered {len(ts)} of {total}; wall {res['wall']:.1f} s; agents done {done_s} s", flush=True)
    if not ts:
        return False
    f, d = [t["first"] for t in ts], [t["done"] for t in ts]
    print(f"  first token  mean {statistics.mean(f):6.2f}  p50 {pct(f, 50):6.2f}  p95 {pct(f, 95):6.2f}  max {max(f):6.2f} s")
    print(f"  turn done    mean {statistics.mean(d):6.2f}  p50 {pct(d, 50):6.2f}  p95 {pct(d, 95):6.2f}  max {max(d):6.2f} s")
    short = [t["done"] for t in ts if t["new"] <= 2000]
    if short:
        print(f"  turns of <= 2,000 new tokens: done mean {statistics.mean(short):.2f}, p95 {pct(short, 95):.2f} s "
              f"({len(short)} turns)")
    later = [t for t in ts if t["turn"] > 0]
    print(f"  later turns that continued their conversation in place: {sum(1 for t in later if t['reused'] > 0)} of "
          f"{len(later)}; answer tokens {sum(t['tokens'] for t in ts)}", flush=True)
    return not res["errors"] and len(ts) == total


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Concurrent multi-agent benchmark on osmos-serve --parallel N.")
    ap.add_argument("--config", help="pack dir or osmos.json")
    ap.add_argument("--model", help="first GGUF shard (required without --config)")
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--picks")
    ap.add_argument("--dspark", "--drafter", dest="dspark", help="drafter path or 'inline'")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--budget", help="budget in GiB or auto (default 96; auto with --fast)")
    ap.add_argument("--max-tokens", default="2048")
    ap.add_argument("--maya-exe")
    ap.add_argument("--maya-pack")
    ap.add_argument("--ctx", type=int, help="lane context (default 131072; 8192 with --fast)")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--lanes", type=int, help="osmos-serve's --parallel (default: one per agent)")
    ap.add_argument("--slots", choices=("on", "off"), default="off")
    ap.add_argument("--slot-parent", default=None, help="parent dir for temp slot folder when --slots on")
    ap.add_argument("--turns", type=int, help="turns per agent (default 8; 3 with --fast)")
    ap.add_argument("--fast", action="store_true", help="fast regression preset (3 turns, short prompts, 0 tool sleep)")
    ap.add_argument("--plain", action="store_true", help="also run without drafter and verify bit-exactness")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--text", default="code", choices=bench_text.KINDS, help="the shipped text the turns are cut from")
    ap.add_argument("--prompts",
                    help="a directory with calib16k.txt and p8192.txt, token ids of this model, in place of --text")
    ap.add_argument("--only", choices=("both", "osmos", "maya"), default=None)
    ap.add_argument("--osmos-flag", action="append", default=[])
    ap.add_argument("--json", help="write turns and answer hashes here")
    ap.add_argument("--against", help="earlier --json: verify every agent turn hash matches")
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

    only = a.only or ("both" if a.maya_exe else "osmos")
    if only in ("both", "osmos") and not cfg.get("model"):
        ap.error("--model or --config is required when running osmos")
    if only in ("both", "maya") and (not a.maya_exe or not a.maya_pack):
        if a.only == "maya" or a.maya_exe or a.maya_pack:
            ap.error("--maya-exe and --maya-pack must both be provided for maya")
    if not a.prompts and not cfg.get("model"):
        ap.error("--only maya needs --prompts (the shipped text is tokenized by the pack's model)")
    if only == "maya" and (a.against or a.plain):
        ap.error("--against and --plain check osmos hashes: not with --only maya")
    has_drafter = bool(cfg.get("drafter"))
    if a.plain and not has_drafter:
        ap.error("--plain requires a drafter (--dspark/--drafter or pack config with drafter)")

    if a.budget is None:
        a.budget = "auto" if a.fast else "96"
    if a.ctx is None:
        a.ctx = 8192 if a.fast else 131072
    turns_n = a.turns if a.turns is not None else (3 if a.fast else 8)
    read = (bench_text.load_dir(a.prompts, ["calib16k.txt", "p8192.txt"]) if a.prompts
            else bench_text.load(a.text, cfg["model"], a.exe))
    measured = bench_text.provenance(cfg, a.exe, [read]) if a.json and only in ("both", "osmos") else None
    text = Text(read.ids)
    plan = workload(a.seed, a.agents, turns_n, fast=a.fast)
    news = [t["new"] for p in plan for t in p]
    total = sum(len(p) for p in plan)
    print(f"{a.agents} agents x {turns_n} turns{' (fast)' if a.fast else ''} (seed {a.seed}): new tokens a turn "
          f"{min(news)}-{max(news)} (median {int(statistics.median(news))}), {sum(news)} in all; answers up to "
          f"{sum(t['max_new'] for p in plan for t in p)}", flush=True)
    ok = True
    osmos_res = plain_res = None
    if only in ("both", "osmos"):
        slot_parent = default_slot_parent(a.slot_parent) if a.slots == "on" else None
        if slot_parent and not os.path.isdir(slot_parent):
            ap.error(f"--slot-parent {slot_parent!r} is not an existing directory")

        def run_osmos(use_drafter, tag=""):
            base = (pack_serve_args(cfg, include_drafter=use_drafter)
                    + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                       "--parallel", str(a.lanes or a.agents)] + a.osmos_flag)
            env = dict(os.environ)
            lbl = (f"osmos-serve{tag} (budget {a.budget} GiB, {a.max_tokens}-token steps, "
                   f"{a.lanes or a.agents} lanes, slots {a.slots})")
            if a.slots == "on":
                with tempfile.TemporaryDirectory(prefix="osmos-bench-slots-", dir=slot_parent) as slots:
                    return run(lbl, a.exe, base + ["--slot-dir", slots], env, plan, text, 1 if use_drafter else 0)
            return run(lbl, a.exe, base + ["--no-slots"], env, plan, text, 1 if use_drafter else 0)

        osmos_res = run_osmos(has_drafter, " [drafted]" if has_drafter and a.plain else "")
        ok &= report(osmos_res, total)
        if a.plain and has_drafter:
            plain_res = run_osmos(False, " [plain]")
            ok &= report(plain_res, total)

    if only in ("both", "maya") and a.maya_exe:
        args = ["--pack", a.maya_pack, "--max-context", str(a.ctx), "--tp", "1", "--threads", "on", "--reserve-mib",
                "1024", "--vision", "off", "--dspark", "on", "--parallel", str(a.agents)]
        rocm_lib = os.environ.get("ROCM", "/opt/rocm") + "/lib"
        env = dict(os.environ, LD_LIBRARY_PATH=rocm_lib + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
                   MAYA_DS4_SLOT_KEEP="0")
        ok &= report(run("maya-ds4 (its config's settings)", a.maya_exe, args, env, plan, text), total)

    if osmos_res:
        hashes = {f"{t['agent']}.{t['turn']}": t["hash"] for t in osmos_res["turns"]}
        if plain_res:
            phashes = {f"{t['agent']}.{t['turn']}": t["hash"] for t in plain_res["turns"]}
            keys = sorted(set(hashes) | set(phashes))
            diff = [f"agent {k}: drafted={hashes.get(k)}, plain={phashes.get(k)}"
                    for k in keys if hashes.get(k) != phashes.get(k)]
            for d in diff:
                print(f"  DIFFERENT {d}", flush=True)
            ok &= not diff
            if not diff:
                print(f"  plain: all {len(hashes)} turns match drafted bit-for-bit", flush=True)
        if a.against:
            with open(a.against, encoding="utf-8") as f:
                old = json.load(f).get("hashes", {})
            keys = sorted(set(hashes) | set(old))
            diff = [f"agent {k}: {hashes.get(k)}, {old.get(k)} in {a.against}"
                    for k in keys if hashes.get(k) != old[k]]
            for d in diff:
                print(f"  DIFFERENT {d}", flush=True)
            ok &= not diff
            if not diff:
                print(f"  hashes: all {len(hashes)} turns match {a.against}", flush=True)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump({"measured": measured, "hashes": hashes, "res": osmos_res}, f, indent=1)
    print("\nevery turn answered" + (" and verified" if (a.plain and has_drafter) or a.against else "")
          if ok else "\na turn failed or differed (above)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
