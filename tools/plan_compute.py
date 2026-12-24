#!/usr/bin/env python3
"""Estimate GPU-hours / sessions for a manifest from measured throughput (tokens/s per optimizer).

ASSUMPTIONS TO CHECK (free-tier limits change; verify on the platform before relying on them):
  * Kaggle: ~9 h max per interactive/commit session, ~30 GPU-h/week quota (T4 x2 or P100).
  * Colab free: ~4 h is a *typical* cap but NOT guaranteed (can be 1-12 h, idle/availability based).
  * Both platforms may reclaim a GPU earlier; the safety factor + restart-safe resume handle this.
These are defaults only; override with --session-hours / --weekly-quota-hours.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_throughput, read_manifest  # noqa: E402

PLATFORM_DEFAULTS = {"kaggle": 9.0, "colab": 4.0}


def run_hours(spec: dict, tps: dict[str, float], eval_overhead: float, startup_s: float) -> float:
    t = tps.get(spec["optimizer"])
    if not t or t <= 0:
        raise KeyError(spec["optimizer"])
    return (float(spec["token_budget"]) / t * eval_overhead + startup_s) / 3600.0


def plan(specs, tps, nshards, session_h, safety, eval_overhead, startup_s, setup_min, margin_min):
    missing = sorted({s["optimizer"] for s in specs if s["optimizer"] not in tps})
    if missing:
        raise SystemExit(f"no throughput for optimizers {missing}; run the benchmark cell and pass --throughput")
    hrs = [run_hours(s, tps, eval_overhead, startup_s) for s in specs]
    per_opt = defaultdict(float)
    for s, h in zip(specs, hrs):
        per_opt[s["optimizer"]] += h
    usable = session_h - (setup_min + margin_min) / 60.0
    if usable <= 0:
        raise SystemExit("session limit smaller than setup+margin")
    shard_h = [0.0] * nshards
    shard_n = [0] * nshards
    for i, h in enumerate(hrs):
        shard_h[i % nshards] += h
        shard_n[i % nshards] += 1
    shard_safe = [h * safety for h in shard_h]
    sessions = [max(1, math.ceil(h / usable)) if n else 0 for h, n in zip(shard_safe, shard_n)]
    longest = max((hrs[i] for i in range(len(hrs))), default=0) * safety
    return {
        "n_runs": len(specs),
        "gpu_hours_raw": sum(hrs),
        "gpu_hours_with_safety": sum(hrs) * safety,
        "per_optimizer_hours_raw": dict(per_opt),
        "nshards": nshards,
        "per_shard_hours_raw": shard_h,
        "per_shard_hours_with_safety": shard_safe,
        "per_shard_runs": shard_n,
        "shard_imbalance_max_over_mean": (max(shard_h) / (sum(shard_h) / nshards)) if sum(shard_h) else 1.0,
        "usable_hours_per_session": usable,
        "sessions_per_shard": sessions,
        "total_sessions": sum(sessions),
        "longest_single_run_hours_with_safety": longest,
        "single_run_fits_session": longest <= usable,
    }


def smallest_n_single_session(specs, tps, session_h, safety, eval_overhead, startup_s, setup_min, margin_min, nmax=64):
    usable = session_h - (setup_min + margin_min) / 60.0
    for n in range(1, min(nmax, max(1, len(specs))) + 1):
        p = plan(specs, tps, n, session_h, safety, eval_overhead, startup_s, setup_min, margin_min)
        if max(p["per_shard_hours_with_safety"]) <= usable:
            return n
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--throughput", required=True, help="json {optimizer: tokens_per_s} (notebook benchmark output)")
    ap.add_argument("--platform", choices=list(PLATFORM_DEFAULTS), default="kaggle")
    ap.add_argument("--session-hours", type=float, help="override session limit (default 9 kaggle / 4 colab)")
    ap.add_argument("--shards", type=int, default=None, help="N shards (default: smallest N where each fits one session)")
    ap.add_argument("--safety", type=float, default=1.3, help="multiplier on raw estimate (default 1.3)")
    ap.add_argument("--eval-overhead", type=float, default=1.10, help="eval/ckpt/logging overhead factor (default 1.10)")
    ap.add_argument("--startup-s", type=float, default=60.0, help="per-run startup/compile seconds (default 60)")
    ap.add_argument("--setup-min", type=float, default=10.0, help="per-session setup (installs, sync) minutes")
    ap.add_argument("--margin-min", type=float, default=10.0, help="clean-stop margin before limit, minutes")
    ap.add_argument("--weekly-quota-hours", type=float, default=30.0, help="Kaggle weekly GPU quota assumption")
    ap.add_argument("--json", help="also write the plan as json")
    a = ap.parse_args(argv)

    specs = read_manifest(a.manifest)
    tps = load_throughput(a.throughput)
    sess_h = a.session_hours or PLATFORM_DEFAULTS[a.platform]
    kw = dict(session_h=sess_h, safety=a.safety, eval_overhead=a.eval_overhead, startup_s=a.startup_s,
              setup_min=a.setup_min, margin_min=a.margin_min)
    nmin = smallest_n_single_session(specs, tps, **kw)
    n = a.shards or nmin or 1
    p = plan(specs, tps, n, **kw)
    p["smallest_shards_for_single_session_each"] = nmin
    p["assumptions"] = {"platform": a.platform, "session_hours": sess_h, "safety": a.safety,
                        "eval_overhead": a.eval_overhead, "startup_s": a.startup_s,
                        "setup_min": a.setup_min, "margin_min": a.margin_min}

    print(f"runs: {p['n_runs']}   platform: {a.platform}   session limit: {sess_h} h "
          f"(usable {p['usable_hours_per_session']:.2f} h after setup+margin)")
    print(f"GPU-hours: raw {p['gpu_hours_raw']:.2f}  | with safety x{a.safety}: {p['gpu_hours_with_safety']:.2f}")
    for o, h in sorted(p["per_optimizer_hours_raw"].items()):
        print(f"   {o:<14}{h:8.2f} h raw")
    print(f"shards N={n}: hours/shard (safety incl.): " + ", ".join(f"{h:.2f}" for h in p["per_shard_hours_with_safety"]))
    print(f"imbalance max/mean = {p['shard_imbalance_max_over_mean']:.2f}  "
          f"(use make_manifest.py --balance {n} --throughput ... to reduce)")
    print(f"sessions needed: {p['total_sessions']} total  ({p['sessions_per_shard']} per shard)")
    if nmin:
        print(f"smallest N for one-session-per-shard: {nmin}")
    else:
        print("no N <= 64 fits every shard into a single session -> sessions will resume across restarts")
    if not p["single_run_fits_session"]:
        print(f"WARNING: the longest single run ({p['longest_single_run_hours_with_safety']:.2f} h) exceeds a session; "
              "it must checkpoint and span sessions (resume works only if optstudy checkpoints often).")
    if a.platform == "kaggle":
        wk = p["gpu_hours_with_safety"] / a.weekly_quota_hours
        print(f"Kaggle weekly quota (assumed {a.weekly_quota_hours} GPU-h/week): ~{wk:.1f} weeks if one account")
    print("ASSUMPTIONS TO CHECK: session limits/quotas above are defaults, not guarantees; verify on the platform.")
    if a.json:
        Path(a.json).write_text(json.dumps(p, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
