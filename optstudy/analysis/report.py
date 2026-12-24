"""Markdown report + figures from a results directory.   python -m optstudy.analysis.report results/ outdir/ [--tune-seeds 0 1] [--report-seeds 2 3 4]

Everything is computed WITHIN a protocol cell (schedule, budget, batch, precision, ...; see cells.py), never pooled across
cells.  In each cell the hyperparameters are selected on the tuning seeds and reported on fresh seeds and on the test split
(audit M6).  Cross-cell statistics (rank flips) come with a simulated null (M3)."""
from __future__ import annotations
import sys, os, json, itertools
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .load import load_runs
from .stats import paired_summary, seed_noise, seeds_needed_from_pilot
from .curves import equal_data_auc, equal_time_auc, equal_time_endpoint_checked, equal_time_token_budgets, optimizer_step_share
from .rankflip import build_loss_tensor, rank_flip_rate, rank_flip_null, noise_floor_flip_rate, _pairs
from .regret import default_regret_summary, tuning_budget_regret
from .cells import group_by_cell, varying_cell_keys, cell_label, CELL_KEYS
from .protocol import select_for_cell

PAL = ["#2a6fbb", "#d9822b", "#3a9d5d", "#b04a8f", "#7a7a7a"]  # colour-blind-safe-ish categorical


def _varying(recs):
    """per optimizer: the secondary hp keys (wd, aux_lr, betas, opt_extra entries) that differ between its runs."""
    flat = lambda r: {"wd": r["wd"], "aux_lr": r["aux_lr"], "betas": tuple(r["betas"]),
                      **{f"x.{k}": json.dumps(v) for k, v in (r["opt_extra"] or {}).items()}}
    out = {}
    for o in {r["optimizer"] for r in recs}:
        fl = [flat(r) for r in recs if r["optimizer"] == o]
        keys = sorted({k for f in fl for k in f})
        out[o] = [k for k in keys if len({repr(f.get(k)) for f in fl}) > 1]
    return out


def _make_cfg(var):
    def _cfg(r):
        """config key = (optimizer, lr, other-varying-hps string).  Runs that differ only by seed share a key."""
        f = {"wd": r["wd"], "aux_lr": r["aux_lr"], "betas": tuple(r["betas"]),
             **{f"x.{k}": json.dumps(v) for k, v in (r["opt_extra"] or {}).items()}}
        return (r["optimizer"], r["lr"], ", ".join(f"{k}={f.get(k)}" for k in var[r["optimizer"]]))
    return _cfg


def _lab(c):
    return f"{c[0]} lr={c[1]:g}" + (f" [{c[2]}]" if c[2] else "")


def _fmt_ci(s):
    return f"t [{s['t_lo']:+.4f}, {s['t_hi']:+.4f}] | bootstrap-t [{s['boot_lo']:+.4f}, {s['boot_hi']:+.4f}]"


def _cell_section(w, crecs, suffix, out_dir, n_boot, tune_seeds, report_seeds, header):
    """Write one cell's report into `w`; returns {optimizer: selection info}."""
    var = _varying(crecs); _cfg = _make_cfg(var)
    cfgs = sorted({_cfg(r) for r in crecs}); opts = sorted({r["optimizer"] for r in crecs})
    by = {c: sorted([r for r in crecs if _cfg(r) == c], key=lambda r: r["seed"]) for c in cfgs}
    mean = lambda c: np.mean([r["loss"] for r in by[c]])
    sel = select_for_cell(crecs, tune_seeds, report_seeds)
    r0 = crecs[0]
    w(f"{header}\n")
    w(f"{len(crecs)} runs, optimizers {opts}. Model {r0['model_tag']} ({r0['param_counts']['total']:,} params; hidden-2D {r0['param_counts']['hidden_2d']:,}), "
      f"{r0['token_budget']:,} tokens/run" + (f" = {r0["epochs"]:.3g} epochs of the train split" if r0.get("epochs") else "") + ".\n")
    w("### All configurations (val loss; mean +- SD over ALL seeds run for the config; nats/byte)\n\n| optimizer | hp | n | final val | SD | diverged | train s/run |\n|---|---|---|---|---|---|---|")
    for c in cfgs:
        v = np.array([r["loss"] for r in by[c]])
        w(f"| {c[0]} | lr={c[1]:g}{(' [' + c[2] + ']') if c[2] else ''} | {len(v)} | {v.mean():.4f} | {v.std(ddof=1) if len(v) > 1 else float('nan'):.4f} | {sum(r['diverged'] for r in by[c])} | {np.mean([r['train_seconds'] for r in by[c]]):.1f} |")

    w("\n### Selection on tuning seeds, report on fresh seeds and the test split\n")
    w("Each optimizer's config is selected by mean val loss over its tuning seeds; the headline numbers are that config's TEST loss on seeds that were not used for selection.\n")
    w("| optimizer | selected hp | #candidates | tuning seeds | tuning val (optimistic) | report seeds | report val | report test (mean +- SD) | diverged |\n|---|---|---|---|---|---|---|---|---|")
    for o in opts:
        s = sel[o]
        if s["best_hp_id"] is None:
            w(f"| {o} | none | | | | | | | |"); continue
        rr = s["report_runs"]; te = np.array([r["report_loss"] for r in rr]); va = np.array([r["loss"] for r in rr])
        sd = te.std(ddof=1) if len(te) > 1 else float("nan")
        flag = " (IN-SAMPLE)" if s["in_sample"] else ""
        w(f"| {o} | {s['label']} | {s['n_candidates']} | {s['tune_seeds']} | {s['tune_loss']:.4f} | {s['report_seeds']}{flag} | {va.mean():.4f} | {te.mean():.4f} +- {sd:.4f} | {sum(r['diverged'] for r in rr)} |")
    for o in opts:
        for m in sel[o]["warnings"]:
            w(f"\n**WARNING [{o}]** {m}")
    w("")

    w("### Paired differences (selected configs on report seeds, TEST loss, paired by seed; A - B, negative = A better)\n")
    for a, b in itertools.combinations(opts, 2):
        if sel[a]["best_hp_id"] is None or sel[b]["best_hp_id"] is None:
            continue
        ra = {r["seed"]: r for r in sel[a]["report_runs"]}; rb = {r["seed"]: r for r in sel[b]["report_runs"]}
        sh = sorted(set(ra) & set(rb))
        if len(sh) < 2:
            w(f"- {a} - {b}: fewer than 2 shared report seeds ({len(sh)}); no interval."); continue
        d = np.array([ra[s]["report_loss"] - rb[s]["report_loss"] for s in sh])
        nd = sum(ra[s]["diverged"] or rb[s]["diverged"] for s in sh)
        ci = paired_summary(d, n_diverged=nd, n_boot=n_boot, rng=0)
        w(f"- {a} - {b}: {ci['mean']:+.4f}  95% CI {_fmt_ci(ci)}  (n={ci['n']} seeds)")
        for m in ci["warnings"]:
            w(f"  - **WARNING** {m}")
        if len(d) >= 2 and np.std(d, ddof=1) > 0:
            pw = seeds_needed_from_pilot(d, delta=0.01, sd_conf=0.8)
            w(f"  - pilot SD of paired diff {pw['sd_diff']:.4f} (80% upper bound) -> seeds needed to detect a 0.01-nat gap at 80% power: {pw['n_seeds']}")
    rep_groups = {o: [r["report_loss"] for r in sel[o]["report_runs"]] for o in opts if sel[o]["best_hp_id"] is not None}
    sn = seed_noise(rep_groups)
    w(f"\n### Seed noise\n\nPooled within-config SD of report test loss {sn['pooled_sd']:.4f} nats (95% CI [{sn['lo']:.4f}, {sn['hi']:.4f}], df={sn['df']}).\n")

    w("### Equal-data and equal-time (selected configs, report seeds; mean over seeds)\n")
    okruns = {o: [r for r in sel[o]["report_runs"] if r["curve"] is not None and not r["diverged"]] for o in opts if sel[o]["best_hp_id"] is not None}
    oks = [o for o in okruns if okruns[o]]
    cur = {o: [r["curve"] for r in okruns[o]] for o in oks}
    if any(len(okruns[o]) < len(sel[o]["report_runs"]) for o in okruns):
        w("Diverged runs are excluded from the curve metrics below (they are counted in the loss tables above).\n")
    if oks:
        T = min(c["time"][-1] for o in oks for c in cur[o])
        ffrac = crecs[0]["final_lr_frac"]
        w("| config | equal-data AUC | equal-time AUC | equal-time endpoint | opt-step share |\n|---|---|---|---|---|")
        unann_warn = []
        for o in oks:
            ed = np.mean(equal_data_auc(cur[o])); et = np.mean(equal_time_auc(cur[o], T))
            chk = equal_time_endpoint_checked(cur[o], T, final_lr_frac=ffrac)
            ee = np.mean(chk["values"]); star = " (UN-ANNEALED)" if any(chk["unannealed"]) else ""
            unann_warn += chk["warnings"]
            shr = np.mean([optimizer_step_share(c) for c in cur[o]])
            w(f"| {o} {sel[o]['label']} | {ed:.4f} | {et:.4f} | {ee:.4f}{star} | {100 * shr:.1f}% |")
        w(f"\nEqual-time window T = {T:.1f} s (shortest total train time); AUC is the time-average of val loss over [0,T].\n")
        if unann_warn:
            sps_ = {o: float(np.mean([r["train_seconds"] / max(1, r["steps_done"] or 1) for r in okruns[o]])) for o in oks}
            tps = r0["batch_size"] * r0["model"]["seq_len"]
            bud = equal_time_token_budgets(sps_, T, tps)
            w("**WARNING (M7)** " + unann_warn[0] + "\n")
            w("Token-budget reruns for a schedule-fair equal-time comparison (from measured seconds/step; add as `budgets: [...]` per optimizer in the design and rerun): "
              + ", ".join(f"{o}: {b:,}" for o, b in bud.items()) + ".\n")
        hw = {(r.get("gpu_name"), r.get("host")) for r in crecs}
        if len(hw) > 1:
            w(f"**WARNING** wall-clock comes from {len(hw)} different (GPU, host) combinations {sorted(map(str, hw))}: raw seconds are not comparable across them; normalise with `normalize_time` against a same-session reference or compare within one session.\n")
        if any(r.get("gpu_name") is None and str(r.get("summary_device", "")).startswith("cuda") for r in crecs):
            w("**WARNING** some CUDA runs carry no GPU model name (old results): timing provenance is unknown.\n")
    else:
        w("(no selected config has curves)\n")

    w("### Default regret and tuning-budget regret (in-sample on the tuning seeds: optimistic)\n")
    w("Default = library-default lr/wd (`LIBRARY_DEFAULTS`); candidates = all configs run for that optimizer. With very few seeds/candidates these are illustrative only.\n")
    w("| optimizer | default regret (nats) | rel. | progress-normalised | 95% CI (abs) |\n|---|---|---|---|---|")
    tun = {}
    for o in opts:
        g = sel[o].get("grid") or {}
        if not g:
            continue
        hps = list(g); M = np.array([[g[h][s]["loss"] for s in sel[o]["tune_seeds"]] for h in hps])
        defs = [i for i, h in enumerate(hps) if next(iter(g[h].values()))["is_default"]]
        init = float(np.mean([r["init_loss"] for h in hps for r in g[h].values()]))
        tun[o] = tuning_budget_regret(M, n_perm=500, rng=0)
        if not defs:
            w(f"| {o} | n/a (no default in grid) | | | |"); continue
        a = default_regret_summary(M, defs[0], init, "abs", n_boot=n_boot, rng=0)
        rr = default_regret_summary(M, defs[0], init, "rel", n_boot=200, rng=0)["regret"]; pp = default_regret_summary(M, defs[0], init, "progress", n_boot=200, rng=0)["regret"]
        w(f"| {o} | {a['regret']:.4f} | {rr:.3%} | {pp:.3%} | [{a['lo']:.4f}, {a['hi']:.4f}] |")
    cnts = sorted({len(sel[o]["grid"]) for o in opts if sel[o].get("grid")})
    if len(cnts) > 1:
        w(f"\n**WARNING (B2)** optimizers have unequal numbers of tuning candidates {cnts}: tuning-budget curves and default regret are not comparable across optimizers.")
    if tun:
        w("\nTuning-budget regret (expected regret vs oracle after k random trials): " + "; ".join(f"{o}: " + ", ".join(f"k={k}: {m:.4f}" for k, m in zip(tun[o]['k'], tun[o]['mean'])) for o in tun) + "\n")

    # rank flip across the 'hp_rule' protocol factor (default hp vs tuned hp), on the tuning seeds (both exist there)
    w("### Rank-flip rate over the factor `hp_rule` (default vs tuned), tuning seeds\n")
    rr_recs = []
    for o in opts:
        g = sel[o].get("grid") or {}
        if not g:
            continue
        for h, d in g.items():
            tag = "tuned" if h == sel[o]["best_hp_id"] else ("default" if next(iter(d.values()))["is_default"] else None)
            if tag:
                for s, r in d.items():
                    rr_recs.append(dict(optimizer=o, hp_rule=tag, seed=s, loss=r["loss"]))
    w_ok = len({r["hp_rule"] for r in rr_recs}) == 2 and len(opts) >= 2
    if w_ok:
        try:
            _, cells_, seeds_, T3 = build_loss_tensor(rr_recs, ["hp_rule"])
            rf = rank_flip_rate(T3, cells_, ["hp_rule"], n_boot=n_boot, rng=0)["hp_rule"]
            nl = rank_flip_null(T3, cells_, ["hp_rule"], n_sims=300, rng=0)["hp_rule"]
            nf = noise_floor_flip_rate(T3, 200, rng=0)
            w(f"rate = {rf['rate']:.3f} (95% bootstrap CI [{rf['lo']:.3f}, {rf['hi']:.3f}]), {rf['n_pairs']} cell pair(s); simulated null (same K, seeds, gaps) "
              f"mean {nl['null_mean']:.3f} [{nl['null_lo']:.3f}, {nl['null_hi']:.3f}], p_upper={nl['p_upper']:.3f}; seed-noise floor = {nf:.3f}. "
              "**Descriptive statistic** (see the cross-cell section's caveats); with one factor and few optimizers this mainly demonstrates the machinery.\n")
        except ValueError as e:
            w(f"not computable: {e}\n")
    else:
        w("not computable (needs default configs for >=2 optimizers).\n")

    # figures
    best = {o: min([c for c in cfgs if c[0] == o], key=mean) for o in opts}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, c in enumerate(cfgs):
        col = PAL[opts.index(c[0]) % len(PAL)]; ls = "-" if c == best[c[0]] else "--"
        curves = [r["curve"] for r in by[c] if r["curve"] is not None]
        if not curves:
            continue
        n0 = len(curves[0]["val"]); curves = [cv for cv in curves if len(cv["val"]) == n0]
        tok = curves[0]["tokens"][1:]
        Y = np.array([cv["val"][1:] for cv in curves])
        tm = np.mean([cv["time"][1:] for cv in curves], 0)
        for a_, x in zip(ax, (tok, tm)):
            a_.plot(x, Y.mean(0), ls, color=col, label=_lab(c), lw=1.8 if ls == "-" else 1.2)
            a_.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.12)
    ax[0].set_xlabel("tokens (equal data)"); ax[1].set_xlabel("training wall-clock seconds, eval excluded (equal time)")
    for a_ in ax: a_.set_ylabel("val loss (nats/byte)"); a_.grid(alpha=.3)
    ax[0].legend(fontsize=7); fig.suptitle("Validation loss: mean and seed range"); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig1_curves{suffix}.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for o in tun:
        t_ = tun[o]; col = PAL[opts.index(o) % len(PAL)]
        ax.plot(t_["k"], t_["mean"], "o-", color=col, label=o); ax.fill_between(t_["k"], t_["lo"], t_["hi"], color=col, alpha=.15)
    ax.set_xlabel("number of tuning trials k"); ax.set_ylabel("expected regret vs grid oracle (nats)"); ax.grid(alpha=.3)
    if tun: ax.legend()
    ax.set_title("Tuning-budget regret"); fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig2_tuning_budget{suffix}.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for o in opts:
        col = PAL[opts.index(o) % len(PAL)]
        rests = sorted({c[2] for c in cfgs if c[0] == o})
        for ri, rest in enumerate(rests):
            cs = [c for c in cfgs if c[0] == o and c[2] == rest]
            for c in cs:
                v = [r["loss"] for r in by[c]]; ax.scatter([np.log10(c[1])] * len(v), v, color=col, alpha=.6, s=18)
            ax.plot([np.log10(c[1]) for c in cs], [mean(c) for c in cs], ["-", "--", ":", "-."][ri % 4], color=col,
                    label=o + (f" [{rest}]" if rest else ""))
    ax.set_xlabel("log10 lr"); ax.set_ylabel("final val loss"); ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set_title("LR sensitivity (dots = seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig3_lr_sensitivity{suffix}.png"), dpi=130); plt.close(fig)
    w(f"![curves](fig1_curves{suffix}.png)\n![tuning](fig2_tuning_budget{suffix}.png)\n![lr](fig3_lr_sensitivity{suffix}.png)\n")
    return sel


def _cross_cell(w, cell_sel, groups, varying, n_boot):
    """Rank flips of the per-cell selected configs across protocol cells, with simulated null."""
    w("## Rank-flip across protocol cells\n")
    if len(groups) < 2 or not varying:
        w("Only one protocol cell: no cross-cell statistic.\n"); return
    opts = sorted({o for s in cell_sel.values() for o in s})
    cells = list(groups)
    recs = []
    for c in cells:
        for o in opts:
            s = cell_sel[c].get(o)
            if not s or s["best_hp_id"] is None:
                continue
            for r in s["report_runs"]:
                recs.append(dict(optimizer=o, seed=r["seed"], loss=r["report_loss"], **{k: r["cell"][CELL_KEYS.index(k)] for k in varying}))
    if not recs:
        w("No selected configs.\n"); return
    # keep only cells where every optimizer has the same seed set, and use seeds common to all (audit M3 iv: no silent averaging of unequal seed sets)
    seedsets = defaultdict(dict)
    for r in recs:
        seedsets[tuple(r[k] for k in varying)].setdefault(r["optimizer"], set()).add(r["seed"])
    good = {c: v for c, v in seedsets.items() if set(v) == set(opts)}
    common = set.intersection(*[s for v in good.values() for s in v.values()]) if good else set()
    if len(good) < 2 or len(common) < 2:
        w(f"Not computable: need >= 2 cells with every optimizer present and >= 2 shared report seeds (have {len(good)} cells, {len(common)} shared seeds).\n"); return
    dropped = len(seedsets) - len(good)
    recs = [r for r in recs if tuple(r[k] for k in varying) in good and r["seed"] in common]
    _, cells_, seeds_, L = build_loss_tensor(recs, varying)
    if not _pairs(cells_):
        w("No two cells differ in exactly one factor: the statistic is undefined for this design.\n"); return
    rf = rank_flip_rate(L, cells_, varying, n_boot=n_boot, rng=0)
    nl = rank_flip_null(L, cells_, varying, n_sims=1000, rng=0)
    nf = noise_floor_flip_rate(L, 200, rng=0)
    K, S = len(cells_), len(seeds_)
    w(f"K={K} cells, S={S} shared report seeds, {len(opts)} optimizers (each cell's config selected on its own tuning seeds; losses = test split on report seeds)"
      + (f"; {dropped} cell(s) dropped for unequal optimizer/seed coverage" if dropped else "") + ".\n")
    w("| factor | observed rate | 95% bootstrap CI | simulated null mean [2.5%, 97.5%] | excess over null | p (null >= observed) | cell pairs |\n|---|---|---|---|---|---|---|")
    for k in list(varying) + ["overall"]:
        a, b = rf[k], nl[k]
        w(f"| {k} | {a['rate']:.3f} | [{a['lo']:.3f}, {a['hi']:.3f}] | {b['null_mean']:.3f} [{b['null_lo']:.3f}, {b['null_hi']:.3f}] | {b['excess']:+.3f} | {b['p_upper']:.3f} | {a['n_pairs']} |")
    w(f"\nSeed-noise floor (half-seed split) = {nf:.3f}.\n")
    w("**How to read this.** The rank-flip rate is a DESCRIPTIVE statistic. Its value under 'no protocol effect' is 0.5 only if the optimizers are exactly equal; "
      "with real gaps it depends on K, S and the gaps (audit M3), and it is biased upward when the true flip rate is near 0. The null column is a permutation null "
      "computed with the same K cells, seeds and observed optimizer gaps (each optimizer keeps its observed mean; seed noise is resampled from the observed residuals, with no optimizer x cell interaction). "
      "Compare the observed rate with that null, not with 0.5, and do not compare raw rates across studies. With S < 10 seeds the bootstrap CI is unreliable (it under-covers).\n")


def make_report(results_dir, out_dir, n_boot=1000, tune_seeds=None, report_seeds=None):
    recs = load_runs(results_dir); os.makedirs(out_dir, exist_ok=True)
    assert recs, "no results"
    groups = group_by_cell(recs); varying = varying_cell_keys(recs)
    L = []; w = L.append
    w("# optstudy report\n")
    fps = sorted({str(r.get("data_fingerprint")) for r in recs})
    w(f"{len(recs)} runs in {len(groups)} protocol cell(s); varying protocol factors: {varying or 'none'}. "
      "Statistics are computed within a cell and never pooled across cells.\n")
    if len(fps) > 1:
        w(f"**WARNING (B1)** runs come from {len(fps)} different data fingerprints {fps}: the dataset is not the same across runs.\n")
    w("**Smoke-scale numbers validate the pipeline, not the science** unless the design linter, the budget check and the fresh-seed requirements below are all satisfied.\n")
    cell_sel = {}
    for ci, (cell, crecs) in enumerate(groups.items()):
        suffix = "" if len(groups) == 1 else f"_cell{ci}"
        hdr = "## Results" if len(groups) == 1 else f"## Cell {ci}: {cell_label(cell, varying)}"
        cell_sel[cell] = _cell_section(w, crecs, suffix, out_dir, n_boot, tune_seeds, report_seeds, hdr)
    _cross_cell(w, cell_sel, groups, varying, n_boot)
    text = "\n".join(L)
    open(os.path.join(out_dir, "report.md"), "w").write(text)
    return text


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("results"); ap.add_argument("out")
    ap.add_argument("--tune-seeds", type=int, nargs="*"); ap.add_argument("--report-seeds", type=int, nargs="*")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    make_report(a.results, a.out, a.n_boot, a.tune_seeds, a.report_seeds)
