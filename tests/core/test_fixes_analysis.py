"""Audit fixes in the analysis: M1 (protocol cells), M2 (paired t + warnings), M3 (rank-flip null), M6 (tune/report seeds, test
loss), M7 (un-annealed equal-time endpoint), B2 (grid-edge warning)."""
import json, os
import numpy as np, pytest
import optstudy.run as R
from optstudy.analysis import (paired_t_ci, paired_summary, paired_bootstrap_ci, rank_flip_null, rank_flip_rate, build_loss_tensor,
                               equal_time_endpoint_checked, equal_time_token_budgets, load_runs)
from optstudy.analysis.cells import check_unique, group_by_cell, varying_cell_keys, CELL_KEYS
from optstudy.analysis.protocol import select_for_cell, edge_warnings
from optstudy.analysis.report import make_report


def write_run(d, optimizer="adamw", lr=1e-3, seed=0, val=3.0, test=None, schedule="cosine", budget=128 * 4 * 40, aux_lr=None, wd=0.0,
              status="ok", eval_every=10, seconds=2.0, precision="fp32", batch_size=4, fp="fp0", gpu=None, final_lr_frac=0.0):
    spec = R.normalize_spec(dict(optimizer=optimizer, lr=lr, seed=seed, wd=wd, aux_lr=aux_lr, schedule=schedule, token_budget=budget,
                                 eval_every=eval_every, eval_seqs=512, batch_size=batch_size, precision=precision, data_fingerprint=fp,
                                 final_lr_frac=final_lr_frac, epochs_allowed=None))
    rid = R.run_id_of(spec); steps = budget // (batch_size * 128)
    ok = status == "ok"
    test = (val + 0.01) if test is None else test
    summ = dict(run_id=rid, spec=spec, status=status, diverged_step=None if ok else 5, diverge_reason=None if ok else "nonfinite",
                init_val_loss=5.5, final_val_loss=val if ok else None, final_test_loss=test if ok else None, steps_done=steps if ok else 5,
                steps_planned=steps, tokens=steps * batch_size * 128, train_seconds=seconds, session_seconds=seconds,
                param_counts=dict(total=1000, hidden_2d=500), data_fingerprint=fp, device="cpu", gpu_name=gpu, host="h",
                epochs=0.5, skipped_steps=0, resumed_times=0)
    json.dump(summ, open(os.path.join(d, rid + ".json"), "w"))
    rows = []
    n = steps if ok else 5
    for st in list(range(0, n, eval_every)) + [n]:
        f = R.lr_factor(st, steps, schedule, spec["warmup_frac"], final_lr_frac, spec["decay_frac"]) if st else 0.0
        v = 5.5 + (val - 5.5) * st / steps if ok or st < n else None
        rows.append(dict(step=st, tokens=st * batch_size * 128, wall_clock_train_seconds=seconds * st / steps, train_loss=v, val_loss=v,
                         optimizer_step_seconds=0.001, forward_backward_seconds=0.002, lr_factor=f))
    if ok:
        rows[-1]["val_loss"] = val
    open(os.path.join(d, rid + ".curve.jsonl"), "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
    return rid


# ------------------------------------------------------------------------------------------------ M1
def multi_cell_dir(tmp_path, seeds=(0, 1, 2)):
    d = str(tmp_path / "r"); os.makedirs(d)
    for sched in ("cosine", "wsd"):
        for budget in (128 * 4 * 40, 128 * 4 * 60):
            for opt, lr in (("adamw", 1e-3), ("sgdm", 1e-2)):
                for s in seeds:
                    write_run(d, opt, lr, s, val=3.0 + 0.1 * s + (0.2 if opt == "sgdm" else 0) + (0.1 if sched == "wsd" else 0) - budget / 1e6,
                              schedule=sched, budget=budget)
    return d


def test_cells_are_explicit_and_never_pooled(tmp_path):
    d = multi_cell_dir(tmp_path)
    recs = load_runs(d)
    groups = group_by_cell(recs)
    assert len(groups) == 4 and all(len(g) == 6 for g in groups.values())
    assert set(varying_cell_keys(recs)) == {"schedule", "token_budget"}
    for cell in groups:                            # each cell has exactly one run per (optimizer, hp, seed)
        assert cell[CELL_KEYS.index("schedule")] in ("cosine", "wsd")
    text = make_report(d, str(tmp_path / "rep"))   # used to crash on ragged curves / pool duplicated seeds
    assert text.count("## Cell ") == 4 and "schedule=wsd" in text and "token_budget=" in text
    assert "Rank-flip across protocol cells" in text


def test_duplicate_run_in_a_cell_is_an_error(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    write_run(d, seed=0); write_run(d, seed=0, eval_every=20)     # same cell/optimizer/hp/seed, different run id
    with pytest.raises(ValueError, match="duplicate run"):
        load_runs(d)


def test_cells_differ_by_precision_and_batch(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    write_run(d, seed=0); write_run(d, seed=0, precision="fp16"); write_run(d, seed=0, batch_size=8, budget=128 * 8 * 20)
    assert len(group_by_cell(load_runs(d))) == 3


# ------------------------------------------------------------------------------------------------ M2
def test_t_interval_coverage_and_bootstrap_degeneracy_fixed():
    rng = np.random.default_rng(0); hit, widths = 0, []
    for i in range(400):
        d = rng.normal(0, 1, 5)
        ci = paired_t_ci(d); hit += ci["lo"] <= 0 <= ci["hi"]
    assert 0.92 <= hit / 400 <= 0.98
    for i in range(200):
        d = rng.normal(0, 1, 3); b = paired_bootstrap_ci(d, n_boot=300, rng=i)
        widths.append((b["hi"] - b["lo"]) / d.std(ddof=1))
    assert max(widths) < 1e3          # audit: 35% of n=3 intervals had width > 1e6 SD


def test_paired_summary_reports_both_intervals_and_warns():
    s = paired_summary([0.1, 0.12, 0.09])
    assert {"t_lo", "t_hi", "boot_lo", "boot_hi"} <= set(s) and any("n=3 < 5" in w for w in s["warnings"])
    s = paired_summary([0.1, 0.12, 0.09, 0.11, 0.1, 0.13], n_diverged=1)
    assert not any("< 5" in w for w in s["warnings"]) and any("diverged" in w for w in s["warnings"])
    assert paired_summary(np.linspace(0, 1, 8))["warnings"] == []


def test_report_shows_t_and_bootstrap_and_warnings(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    for s in range(3):
        write_run(d, "adamw", 1e-3, s, val=3.0 + 0.05 * s); write_run(d, "sgdm", 1e-2, s, val=3.2 + 0.04 * s)
    write_run(d, "sgdm", 1e-2, 3, val=0, status="diverged"); write_run(d, "adamw", 1e-3, 3, val=3.1)
    t = make_report(d, str(tmp_path / "rep"))
    assert "bootstrap-t [" in t and "t [" in t and "WARNING" in t and "diverged run(s) enter with imputed" in t


# ------------------------------------------------------------------------------------------------ M3
def planted(rng, O=3, K=4, S=5, gaps=(0.0, 0.5, 1.0), sd=1.0, flip=None):
    L = np.zeros((O, K, S))
    for o in range(O):
        L[o] = gaps[o] + rng.normal(0, sd, (K, S)) * 1.0
    for c in (flip or ()):                    # reverse the optimizer order in these cells (a true protocol effect)
        L[:, c, :] = L[::-1, c, :].copy()
    return L


def cells_for(K):                              # K cells of one binary factor-> pairs differing in exactly one factor
    return [(i,) for i in range(K)]


def test_null_is_not_one_half_when_optimizers_really_differ():
    rng = np.random.default_rng(0); nm = []
    for _ in range(10):
        L = planted(rng)
        nm.append(rank_flip_null(L, cells_for(4), ["f"], n_sims=100, rng=1)["f"]["null_mean"])
    assert np.mean(nm) < 0.35          # audit: with true gaps and no protocol effect the rate is far below 0.5
    L0 = planted(rng, gaps=(0, 0, 0))
    assert 0.35 < rank_flip_null(L0, cells_for(4), ["f"], n_sims=200, rng=1)["f"]["null_mean"] < 0.65


def test_null_calibration_and_power():
    rng = np.random.default_rng(1); rej = 0; N = 60
    for _ in range(N):                       # no protocol effect -> p_upper should rarely be small
        L = planted(rng, S=5)
        rej += rank_flip_null(L, cells_for(4), ["f"], n_sims=100, rng=2)["f"]["p_upper"] <= 0.05
    assert rej / N <= 0.15
    pw = 0
    for _ in range(20):                      # optimizer order reversed in one cell -> detected
        L = planted(rng, gaps=(0.0, 1.5, 3.0), S=8, sd=0.5, flip=(3,))
        r = rank_flip_null(L, cells_for(4), ["f"], n_sims=200, rng=3)["f"]
        pw += r["p_upper"] <= 0.05 and r["excess"] > 0.1
    assert pw >= 15


def test_null_uses_same_K_S_and_observed_gaps_and_returns_both_keys():
    rng = np.random.default_rng(2); L = planted(rng, S=4)
    r = rank_flip_null(L, cells_for(4), ["f"], n_sims=50, rng=0)
    assert set(r) == {"f", "overall"} and r["f"]["observed"] == pytest.approx(rank_flip_rate(L, cells_for(4), ["f"], n_boot=10, rng=0)["f"]["rate"])
    with pytest.raises(ValueError):
        rank_flip_null(L[:, :1], [(0,)], ["f"])


def test_report_labels_rank_flip_descriptive_with_null(tmp_path):
    d = multi_cell_dir(tmp_path, seeds=(0, 1, 2, 3))
    t = make_report(d, str(tmp_path / "rep"), n_boot=50)
    sec = t[t.index("## Rank-flip across protocol cells"):]
    assert "DESCRIPTIVE" in sec and "simulated null" in sec and "p (null >= observed)" in sec and "K=4 cells" in sec


# ------------------------------------------------------------------------------------------------ M6
def grid_dir(tmp_path, report_seeds=(10, 11, 12)):
    d = str(tmp_path / "r"); os.makedirs(d)
    for lr, v in ((1e-3, 3.30), (3e-3, 3.00), (1e-2, 3.50)):      # tuning seed 0 and 1: lr=3e-3 best on val
        for s in (0, 1):
            write_run(d, "adamw", lr, s, val=v, test=v + 0.4)
    for s in report_seeds:                                          # fresh seeds only for the selected lr; test != val
        write_run(d, "adamw", 3e-3, s, val=3.05, test=3.45)
    return d


def test_selection_uses_tuning_seeds_and_reports_test_on_fresh_seeds(tmp_path):
    recs = load_runs(grid_dir(tmp_path))
    sel = select_for_cell(recs)["adamw"]
    assert sel["tune_seeds"] == [0, 1] and sel["report_seeds"] == [10, 11, 12] and not sel["in_sample"]
    assert sel["tune_loss"] == pytest.approx(3.0)
    assert [r["report_loss"] for r in sel["report_runs"]] == [pytest.approx(3.45)] * 3     # TEST loss, not val


def test_report_headline_is_test_loss_on_fresh_seeds(tmp_path):
    d = grid_dir(tmp_path)
    t = make_report(d, str(tmp_path / "rep"))
    assert "[10, 11, 12]" in t and "3.4500" in t and "IN-SAMPLE" not in t
    # explicit seed roles override inference
    t2 = make_report(d, str(tmp_path / "rep2"), tune_seeds=[0, 1], report_seeds=[11, 12])
    assert "[11, 12]" in t2


def test_no_fresh_seeds_is_flagged_in_sample(tmp_path):
    d = grid_dir(tmp_path, report_seeds=())
    sel = select_for_cell(load_runs(d))["adamw"]
    assert sel["in_sample"] and any("SAME seeds" in w for w in sel["warnings"])
    assert "IN-SAMPLE" in make_report(d, str(tmp_path / "rep"))


def test_selection_never_looks_at_report_seeds(tmp_path):
    d = grid_dir(tmp_path)
    # make lr=1e-2 spectacular on a report-only seed: it must not change the selection
    write_run(d, "adamw", 1e-2, 99, val=0.1)
    sel = select_for_cell(load_runs(d), tune_seeds=[0, 1], report_seeds=[10, 11, 12, 99])["adamw"]
    assert sel["best_hp_id"] is not None and "0.003" in sel["label"] or "lr=0.003" in sel["label"]


# ------------------------------------------------------------------------------------------------ M7
def curve(T_end, lrf_end, n=11):
    t = np.linspace(0, T_end, n); f = np.linspace(1.0, lrf_end, n)
    return dict(tokens=np.linspace(0, 1000, n), time=t, val=np.linspace(5, 3, n), step=np.arange(n), opt_s=[None] * n, fb_s=[None] * n, lr_factor=f)


def test_equal_time_endpoint_warns_when_unannealed():
    fast, slow = curve(10.0, 0.0), curve(20.0, 0.0)
    r = equal_time_endpoint_checked([fast, slow], final_lr_frac=0.0)
    assert r["T"] == pytest.approx(10.0) and r["unannealed"] == [False, True] and r["warnings"] and "token budget" in r["warnings"][0]
    assert r["lr_factor_at_T"][1] == pytest.approx(0.5)
    assert equal_time_endpoint_checked([curve(10, 0.0), curve(10.05, 0.0)])["warnings"] == []   # within tail tolerance
    assert equal_time_token_budgets({"a": 0.5, "b": 1.0}, 10.0, 512) == {"a": 20 * 512, "b": 10 * 512}


def test_report_offers_token_budget_reruns(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    for s in range(2):
        write_run(d, "adamw", 1e-3, s, val=3.0, seconds=2.0); write_run(d, "sgdm", 1e-2, s, val=3.1, seconds=4.0)
    t = make_report(d, str(tmp_path / "rep"))
    assert "UN-ANNEALED" in t and "WARNING (M7)" in t and "Token-budget reruns" in t and "adamw:" in t


def test_report_warns_about_mixed_gpus(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    for s in range(2):
        write_run(d, "adamw", 1e-3, s, gpu="Tesla T4"); write_run(d, "sgdm", 1e-2, s, gpu="Tesla P100")
    t = make_report(d, str(tmp_path / "rep"))
    assert "Tesla P100" in t and "not comparable across them" in t


def test_different_data_fingerprints_are_different_cells_and_warned(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    for s in range(2):
        write_run(d, "adamw", 1e-3, s, fp="fpA"); write_run(d, "adamw", 1e-3, s, fp="fpB")
    recs = load_runs(d)
    assert len(group_by_cell(recs)) == 2 and varying_cell_keys(recs) == ["data_fingerprint"]
    assert "different data fingerprints" in make_report(d, str(tmp_path / "rep"))


# ------------------------------------------------------------------------------------------------ B2 (post-hoc edge)
def test_edge_warnings_flag_a_best_value_on_the_grid_edge():
    cands = [{"lr": v, "aux_lr": a} for v in (1e-3, 3e-3, 1e-2) for a in (1e-3, 1e-2)]
    w = edge_warnings("adamw", {"lr": 1e-2, "aux_lr": 1e-3}, cands)
    assert len(w) == 1 and "lr=0.01" in w[0] and "highest" in w[0]       # aux_lr has only 2 values: not checkable, not flagged
    assert edge_warnings("adamw", {"lr": 3e-3, "aux_lr": 1e-3}, cands) == []


def test_report_warns_when_selected_lr_is_on_the_grid_edge(tmp_path):
    d = str(tmp_path / "r"); os.makedirs(d)
    for lr, v in ((1e-3, 3.4), (3e-3, 3.2), (1e-2, 3.0)):
        for s in (0, 1):
            write_run(d, "adamw", lr, s, val=v)
    assert "highest of 3 values tried" in make_report(d, str(tmp_path / "rep"))
