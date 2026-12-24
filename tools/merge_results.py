#!/usr/bin/env python3
"""Merge result folders / zips from many sessions into one folder and write a coverage report.

Per manifest run the status is one of
  done      valid <run_id>.json (status ok/complete) + parseable curve, spec matches the manifest
  diverged  json present, status "diverged": a terminal scientific outcome (NOT re-queued, counts as covered)
  failed    <run_id>.error.json (runner exception) or json with a failed/error status -> re-queued
  partial   curve and/or checkpoint seen but no (valid) final json   -> rerun with --resume
  mismatch  result's recorded spec disagrees with the manifest spec (wrong manifest / edited design)
  corrupt   json/curve unparseable (e.g. truncated by a killed sync)
  missing   nothing found
plus: duplicates (same run in several sources; identical or conflicting), unexpected (run not in manifest).

Outputs in --out: <run_id>.json / .curve.jsonl for the chosen version of each run,
coverage.json, coverage.md, remaining.jsonl (manifest lines of runs not done), partial/ (partial curves).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import canonical_json, load_manifest_with_ids, write_index, write_manifest  # noqa: E402

OK_STATUS = {"complete", "completed", "done", "ok", "finished", "success"}
FAIL_STATUS = {"failed", "fail", "error", "nan", "crashed", "oom"}
DIVERGED_STATUS = {"diverged"}
TERMINAL = ("done", "diverged")
IGNORE_DIFF_KEYS = {"wall_s", "wall_time", "wall_time_s", "elapsed", "elapsed_s", "time", "timestamp", "host",
                    "hostname", "gpu", "device", "tokens_per_s", "tokens_per_second", "throughput", "session",
                    "started_at", "finished_at", "resumed", "n_resumes", "resume_count", "train_seconds",
                    "session_seconds", "resumed_times", "peak_mem", "peak_mem_kind", "torch", "python",
                    "gpu_name", "gpu_count", "cuda_version", "cpu", "code_hash"}
SKIP_DIR_PARTS = {"ckpt", "ckpts", "checkpoint", "checkpoints", "partial", "__pycache__"}
SKIP_NAMES = {"coverage.json", "heartbeat.json", "benchmark.json", "throughput.json", "selection.json"}


def safe_extract_zip(zpath: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            if m.is_dir():
                continue
            name = m.filename
            if not name.endswith((".json", ".jsonl")) and "ckpt" not in name.lower() and "checkpoint" not in name.lower():
                continue
            target = (dest / name).resolve()
            if dest not in target.parents:
                raise ValueError(f"unsafe path in zip {zpath}: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def scan(root: Path, source_label: str, ids=frozenset()):
    """Yield (kind, run_id, path) for run files under root. kind: json|curve|ckpt."""
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = {x.lower() for x in rel.parts[:-1]}
        n = p.name
        if n.endswith(".tmp") or ".tmp" in n or n.startswith("."):
            continue
        in_ckpt = bool(parts & {"ckpt", "ckpts", "checkpoint", "checkpoints"}) or n.endswith(".ckpt")
        if in_ckpt:
            toks = [t for part in rel.parts for t in re.split(r"[.]", part)]
            rid = next((t for t in toks if t in ids), re.split(r"[.]", n)[0])
            yield ("ckpt", rid, p)
            continue
        if parts & SKIP_DIR_PARTS or n in SKIP_NAMES or n.endswith(".selection.json"):
            continue
        if n.endswith(".curve.jsonl"):
            yield ("curve", n[: -len(".curve.jsonl")], p)
        elif n.endswith(".error.json"):
            yield ("error", n[: -len(".error.json")], p)
        elif n.endswith(".json"):
            yield ("json", n[: -len(".json")], p)


def check_curve(p: Path):
    """returns (ok, n_rows, last_row)"""
    if p is None or not p.exists():
        return False, 0, None
    n, last, ok = 0, None, True
    with open(p, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            last = json.loads(line)
            n += 1
        except json.JSONDecodeError:
            ok = False  # truncated/corrupt row
    return ok and n > 0, n, last


def _subset_eq(want, got) -> bool:
    """dict `want` must be contained in `got` (the runner records the NORMALISED spec: defaults filled,
    model presets resolved), ignoring a 'preset' key; scalars/lists compare exactly (floats with tolerance)."""
    if isinstance(want, dict) and isinstance(got, dict):
        return all(k == "preset" or (k in got and _subset_eq(v, got[k])) for k, v in want.items())
    if isinstance(want, (int, float)) and isinstance(got, (int, float)) and not isinstance(want, bool):
        return math.isclose(want, got, rel_tol=1e-9, abs_tol=1e-15)
    return canonical_json(want) == canonical_json(got)


def spec_mismatches(res: dict, spec: dict) -> list[str]:
    recorded = res.get("spec") if isinstance(res.get("spec"), dict) else res
    bad = []
    for k, v in spec.items():
        if k in ("run_id", "stage") or k not in recorded:
            continue
        if not _subset_eq(v, recorded[k]):
            bad.append(f"{k}: result={recorded[k]!r} manifest={v!r}")
    return bad


def strip_volatile(o, ignore):
    if isinstance(o, dict):
        return {k: strip_volatile(v, ignore) for k, v in o.items() if k not in ignore}
    if isinstance(o, list):
        return [strip_volatile(x, ignore) for x in o]
    return o


def merge(sources: list[Path], manifest: Path, out: Path, ignore_keys=IGNORE_DIFF_KEYS, rtol=1e-6):
    specs = load_manifest_with_ids(manifest)
    by_id = {s["run_id"]: s for s in specs}
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="merge_"))
    cands: dict[str, list[dict]] = {}
    ckpt_seen: dict[str, list[str]] = {}
    curve_only: dict[str, list[Path]] = {}
    errors: dict[str, list[tuple[str, Path]]] = {}
    unexpected: dict[str, list[str]] = {}
    try:
        roots = []
        for i, s in enumerate(sources):
            if s.is_dir():
                roots.append((str(s), s))
            elif s.suffix == ".zip":
                d = tmp / f"z{i}"
                d.mkdir()
                safe_extract_zip(s, d)
                roots.append((str(s), d))
            else:
                raise SystemExit(f"source {s} is neither a directory nor a .zip")
        files: dict[tuple, dict] = {}
        for label, root in roots:
            for kind, rid, p in scan(root, label, frozenset(by_id)):
                files.setdefault((label, rid), {})[kind] = p
        for (label, rid), f in files.items():
            if "json" in f:
                try:
                    res = json.loads(f["json"].read_text())
                    if not isinstance(res, dict):
                        raise ValueError
                except (json.JSONDecodeError, ValueError):
                    cands.setdefault(rid, []).append({"source": label, "state": "corrupt", "reason": "json unparseable",
                                                      "json": f["json"], "curve": f.get("curve")})
                    continue
                rid_in = res.get("run_id", rid)
                if rid not in by_id and rid_in not in by_id:
                    if "run_id" in res or "curve" in f:
                        unexpected.setdefault(rid, []).append(label)
                    continue
                rid = rid if rid in by_id else rid_in
                status = str(res.get("status", "complete")).lower()
                cok, nrows, last = check_curve(f.get("curve"))
                c = {"source": label, "json": f["json"], "curve": f.get("curve"), "res": res,
                     "curve_rows": nrows, "mtime": f["json"].stat().st_mtime}
                mm = spec_mismatches(res, by_id[rid])
                steps_short = (isinstance(res.get("steps_done"), (int, float)) and isinstance(res.get("steps_planned"), (int, float))
                               and res["steps_done"] < res["steps_planned"])
                has_spec = isinstance(res.get("spec"), dict)
                c["spec_checked"] = has_spec or any(k in res for k in by_id[rid] if k not in ("run_id", "stage"))
                if mm:
                    c.update(state="mismatch", reason="; ".join(mm))
                elif status in FAIL_STATUS:
                    c.update(state="failed", reason=f"status={status}")
                elif status in DIVERGED_STATUS:
                    c.update(state="diverged", reason=f"diverged (step {res.get('diverged_step')}): {res.get('diverge_reason')}")
                elif steps_short and status in OK_STATUS:
                    c.update(state="partial", reason=f"steps_done {res['steps_done']} < steps_planned {res['steps_planned']}")
                elif status not in OK_STATUS:
                    c.update(state="partial", reason=f"status={status}")
                elif "curve" in f and not cok:
                    c.update(state="corrupt", reason="curve has unparseable/truncated rows or is empty")
                elif "curve" not in f:
                    c.update(state="corrupt", reason="final json present but curve file missing")
                else:
                    c.update(state="done", reason="")
                    # integrity (audit M4): a "done" summary must agree with its curve, which must reach the planned last step
                    bad = _curve_summary_issue(res, last)
                    if bad:
                        c.update(state="corrupt", reason=bad)
                if pin := by_id[rid].get("data_fingerprint"):
                    if res.get("data_fingerprint") not in (None, pin) and c["state"] in ("done", "diverged"):
                        c.update(state="mismatch", reason=f"result data_fingerprint {res.get('data_fingerprint')} != manifest pin {pin}")
                cands.setdefault(rid, []).append(c)
            elif "curve" in f or "error" in f:
                if rid in by_id:
                    if "curve" in f:
                        curve_only.setdefault(rid, []).append(f["curve"])
                    if "error" in f:
                        errors.setdefault(rid, []).append((label, f["error"]))
                else:
                    unexpected.setdefault(rid, []).append(label)
            if "ckpt" in f and rid in by_id:
                ckpt_seen.setdefault(rid, []).append(label)

        report_runs, dups = {}, []
        pri = {"done": 0, "diverged": 0, "failed": 1, "partial": 2, "corrupt": 3, "mismatch": 4}
        (out / "partial").mkdir(exist_ok=True)
        for s in specs:
            rid = s["run_id"]
            cs = cands.get(rid, [])
            entry = {"status": "missing", "sources": [], "notes": []}
            if cs:
                cs.sort(key=lambda c: (pri[c["state"]], -c.get("curve_rows", 0), -c.get("mtime", 0)))
                best = cs[0]
                entry["status"] = best["state"]
                entry["sources"] = [c["source"] for c in cs]
                if best["reason"]:
                    entry["notes"].append(best["reason"])
                if not best.get("spec_checked", True) and best["state"] == "done":
                    entry["notes"].append("result json has no spec/hparam fields: spec match unverifiable")
                good = [c for c in cs if c["state"] == best["state"]]
                if len(good) > 1 and best["state"] in ("done", "failed", "diverged"):
                    a = canonical_json(strip_volatile(good[0]["res"], ignore_keys))
                    same = all(canonical_json(strip_volatile(g["res"], ignore_keys)) == a for g in good[1:])
                    if not same:
                        same = _numerically_close([g["res"] for g in good], ignore_keys, rtol)
                    dups.append({"run_id": rid, "sources": [g["source"] for g in good],
                                 "identical": bool(same)})
                    if not same:
                        entry["notes"].append("duplicate results DIFFER (non-determinism or different code/seed); "
                                              "kept most complete / newest")
                if best["state"] in ("done", "failed", "partial", "corrupt", "mismatch") and "json" in best:
                    if best["state"] in ("done", "failed", "diverged"):
                        shutil.copy2(best["json"], out / f"{rid}.json")
                        if best.get("curve") is not None and Path(best["curve"]).exists():
                            shutil.copy2(best["curve"], out / f"{rid}.curve.jsonl")
            elif rid in errors:
                entry["status"] = "failed"
                entry["sources"] = [l for l, _ in errors[rid]]
                try:
                    msg = str(json.loads(errors[rid][0][1].read_text()).get("error", ""))
                except (json.JSONDecodeError, OSError):
                    msg = "unreadable error file"
                entry["notes"].append("runner error: " + msg.strip().splitlines()[-1][:200] if msg.strip() else "runner error")
            elif rid in curve_only or rid in ckpt_seen:
                entry["status"] = "partial"
                entry["notes"].append("curve/checkpoint without final json: interrupted run")
            if entry["status"] in ("missing",) and (rid in curve_only or rid in ckpt_seen):
                entry["status"] = "partial"
            if entry["status"] == "partial" and rid in curve_only:
                best_c = max(curve_only[rid], key=lambda p: p.stat().st_size)
                shutil.copy2(best_c, out / "partial" / f"{rid}.curve.jsonl")
            if rid in ckpt_seen:
                entry["notes"].append(f"checkpoint found in {sorted(set(ckpt_seen[rid]))}")
            report_runs[rid] = entry
        if not any((out / "partial").iterdir()):
            (out / "partial").rmdir()

        counts: dict[str, int] = {}
        for e in report_runs.values():
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        rem = [by_id[r] for r, e in report_runs.items() if e["status"] not in TERMINAL]
        order = [s["run_id"] for s in specs]
        rem.sort(key=lambda s: order.index(s["run_id"]))
        write_manifest(out / "remaining.jsonl", rem, keep_meta=False)
        write_index(out / "remaining.jsonl", rem, "inherited-from-" + str(manifest))
        by_opt: dict[str, dict[str, int]] = {}
        for s in specs:
            d = by_opt.setdefault(s["optimizer"], {})
            st = report_runs[s["run_id"]]["status"]
            d[st] = d.get(st, 0) + 1
        # provenance consistency over the results that were actually kept (audit B1/M4)
        fps, codes, integrity = {}, {}, []
        for s in specs:
            e = report_runs[s["run_id"]]
            if e["status"] in TERMINAL:
                best = sorted(cands[s["run_id"]], key=lambda c: (pri[c["state"]], -c.get("curve_rows", 0), -c.get("mtime", 0)))[0]
                fp = best["res"].get("data_fingerprint")
                fps[str(fp)] = fps.get(str(fp), 0) + 1
                if best["res"].get("code_hash") is not None:
                    codes[best["res"]["code_hash"]] = codes.get(best["res"]["code_hash"], 0) + 1
        if len(fps) > 1:
            integrity.append(f"mixed data fingerprints among merged results: {fps} (runs from different corpora must not be pooled)")
        if len(codes) > 1:
            integrity.append(f"mixed code hashes among merged results: {codes}")
        for d in dups:
            if not d["identical"]:
                integrity.append(f"{d['run_id']}: conflicting duplicate results from {d['sources']}")
        for rid, cs_ in cands.items():           # every copy, also the ones that lost to a good copy: a bad copy is a tampering/sync symptom
            for c in cs_:
                if c["state"] == "corrupt" and ("truncated" in c["reason"] or "!= last curve row" in c["reason"]):
                    integrity.append(f"{rid} [{c['source']}]: {c['reason']}")
        report = {"n_manifest_runs": len(specs), "counts": counts, "by_optimizer": by_opt,
                  "duplicates": dups, "unexpected_runs": unexpected, "runs": report_runs, "fingerprints": fps,
                  "integrity_issues": integrity,
                  "sources": [str(s) for s in sources], "complete": sum(counts.get(k, 0) for k in TERMINAL) == len(specs)}
        (out / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        (out / "coverage.md").write_text(render_md(report))
        return report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _curve_summary_issue(res: dict, last) -> str:
    """Why an OK summary disagrees with its curve (truncated curve / summary-curve mismatch), or ''."""
    if str(res.get("status", "ok")).lower() not in OK_STATUS or last is None:
        return ""
    sp = res.get("steps_planned")
    if isinstance(sp, (int, float)) and last.get("step") != sp:
        return f"curve truncated: last row is step {last.get('step')}, summary says steps_planned {sp}"
    fv, lv = res.get("final_val_loss"), last.get("val_loss")
    if isinstance(fv, (int, float)) and isinstance(lv, (int, float)) and not math.isclose(fv, lv, rel_tol=1e-9, abs_tol=1e-12):
        return f"summary final_val_loss {fv} != last curve row val_loss {lv}"
    return ""


def _numerically_close(rs, ignore, rtol):
    a = strip_volatile(rs[0], ignore)
    for b in rs[1:]:
        if not _close(a, strip_volatile(b, ignore), rtol):
            return False
    return True


def _close(a, b, rtol):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], rtol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12)
    return a == b


def render_md(r: dict) -> str:
    L = ["# Coverage report", "", f"Manifest runs: **{r['n_manifest_runs']}**  -  complete: **{r['complete']}**", ""]
    L += ["| status | runs |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(r["counts"].items())]
    L += ["", "## By optimizer", "", "| optimizer | " + " | ".join(["done", "diverged", "failed", "partial", "missing", "corrupt", "mismatch"]) + " |",
          "|---|" + "---|" * 7]
    for o, d in sorted(r["by_optimizer"].items()):
        L.append(f"| {o} | " + " | ".join(str(d.get(k, 0)) for k in ["done", "diverged", "failed", "partial", "missing", "corrupt", "mismatch"]) + " |")
    probs = {k: v for k, v in r["runs"].items() if v["status"] != "done" or v["notes"]}
    if probs:
        L += ["", "## Problems / notes", ""]
        for k, v in sorted(probs.items()):
            L.append(f"- `{k}` **{v['status']}** {'; '.join(v['notes'])}")
    if r["duplicates"]:
        L += ["", "## Duplicates", ""]
        for d in r["duplicates"]:
            L.append(f"- `{d['run_id']}` in {len(d['sources'])} sources - {'identical' if d['identical'] else 'CONFLICTING'}")
    if r["unexpected_runs"]:
        L += ["", "## Unexpected (not in manifest)", ""] + [f"- `{k}`" for k in sorted(r["unexpected_runs"])]
    if r.get("fingerprints"):
        L += ["", "## Data fingerprints", ""] + [f"- `{k}`: {v} run(s)" for k, v in sorted(r["fingerprints"].items())]
    if r.get("integrity_issues"):
        L += ["", "## INTEGRITY ISSUES (fail under --strict)", ""] + [f"- {i}" for i in r["integrity_issues"]]
    L += ["", "Rerun the rest with `remaining.jsonl` (same run_ids, `--resume` continues partial runs).", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="results directories and/or .zip files")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true", help="exit 2 unless every manifest run is done AND there are no integrity issues "
                    "(conflicting duplicates, truncated curves, summary/curve mismatch, mixed data fingerprints / code hashes)")
    a = ap.parse_args(argv)
    r = merge([Path(s) for s in a.sources], Path(a.manifest), Path(a.out))
    print(f"manifest runs: {r['n_manifest_runs']}  " + "  ".join(f"{k}={v}" for k, v in sorted(r["counts"].items())))
    print(f"duplicates: {len(r['duplicates'])} ({sum(1 for d in r['duplicates'] if not d['identical'])} conflicting)  "
          f"unexpected: {len(r['unexpected_runs'])}")
    print(f"report: {Path(a.out) / 'coverage.md'}")
    for i in r.get("integrity_issues", []):
        print(f"INTEGRITY: {i}")
    if a.strict and (not r["complete"] or r.get("integrity_issues")):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
