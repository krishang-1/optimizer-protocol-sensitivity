"""Deliverable 4: parametric T4-hour planner.  NOTHING here is measured T4 throughput: tokens/s are INPUTS.

Formulas (per model size m with P_m params, token multiplier mu in MULTS, optimizer o):
  D(m,mu)   = tokens_per_param * mu * P_m                        (training tokens of one full run)
  T(m,mu,o) = D / (tps_m / overhead_o)  seconds                  (overhead_o = step-time multiplier vs AdamW, an ASSUMPTION)
  tuning_h  = sum_o sum_m  trials * tune_frac * T(m, mu_tune, o)         (tuned once per size at mu_tune = 1x; reused at 4x)
  final_h   = sum_o sum_m sum_mu  seeds * T(m,mu,o)
  cells_h   = sum_o sum_m  extra_cells * T(m, mu_tune, o)                (extra protocol cells = extra full 1x runs/optimizer/size, 1 seed)
  total     = (tuning_h + final_h + cells_h) * (1 + rerun_frac)      (rerun_frac: crashes/diverged/Colab-preemption waste, ASSUMPTION)
Not modelled: eval time, data loading, T4 memory limits, session restarts, mixed-precision speedups, 2-GPU Kaggle parallelism (divide wall-clock by 2, T4-hours unchanged).
"""
import argparse, json

SIZES = {"10M": 10e6, "30M": 30e6}
OVERHEAD_DEFAULT = {"adamw": 1.00, "schedulefree": 1.05, "soap": 1.35, "muon": 1.25}   # ASSUMED step-time multipliers
OVERHEAD_REFIMPL = {"adamw": 1.00, "schedulefree": 1.05, "soap": 1.60, "muon": 2.50}   # pessimistic: Muon opt-step 56-70% of step (lit. prior) -> ~2.3-3.3x
MIN = dict(sizes=["10M"], mults=[1], trials=8, tune_frac=0.25, seeds=3, extra_cells=2, rerun_frac=0.15)
FULL = dict(sizes=["10M", "30M"], mults=[1, 4], trials=24, tune_frac=0.25, seeds=5, extra_cells=6, rerun_frac=0.25)
# intermediate menu (all assumptions; edit freely)
MID = {
 "A_min_10M_1x":        MIN,
 "B_10M_1x+4x":         dict(sizes=["10M"], mults=[1, 4], trials=16, tune_frac=0.25, seeds=3, extra_cells=4, rerun_frac=0.20),
 "C_10M+30M_1x":        dict(sizes=["10M", "30M"], mults=[1], trials=16, tune_frac=0.25, seeds=3, extra_cells=4, rerun_frac=0.20),
 "D_10M+30M_1x_5seed":  dict(sizes=["10M", "30M"], mults=[1], trials=24, tune_frac=0.25, seeds=5, extra_cells=6, rerun_frac=0.25),
 "E_10M_1x+4x_5seed":   dict(sizes=["10M"], mults=[1, 4], trials=24, tune_frac=0.25, seeds=5, extra_cells=6, rerun_frac=0.25),
 "F_full":              FULL,
}

def hours(tps, design, overhead=None, tpp=20, n_opt=4, tune_mult=1):
    overhead = overhead or OVERHEAD_DEFAULT
    ovs = list(overhead.values())[:n_opt] if n_opt <= len(overhead) else list(overhead.values()) + [1.0] * (n_opt - len(overhead))
    parts = dict(tuning=0.0, final=0.0, cells=0.0)
    for s in design["sizes"]:
        P = SIZES[s]; rate = tps[s]
        for ov in ovs:
            T = lambda mu: tpp * mu * P / (rate / ov) / 3600
            parts["tuning"] += design["trials"] * design["tune_frac"] * T(tune_mult)
            parts["cells"] += design["extra_cells"] * T(tune_mult)
            for mu in design["mults"]: parts["final"] += design["seeds"] * T(mu)
    tot = sum(parts.values()) * (1 + design["rerun_frac"])
    return {**{k: round(v, 1) for k, v in parts.items()}, "total_T4h": round(tot, 1)}

def table(overhead=None):
    rows = []
    for tps in (20e3, 50e3, 100e3):
        # input convention: 30M model assumed 1/3 of 10M tokens/s (throughput ~ 1/params; ASSUMPTION), shown for each 10M rate
        t = {"10M": tps, "30M": tps / 3}
        for nm, d in (("minimal", MIN), ("full", FULL)):
            h = hours(t, d, overhead); rows.append((int(tps), nm, h))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tps10", type=float); ap.add_argument("--tps30", type=float)
    ap.add_argument("--trials", type=int); ap.add_argument("--seeds", type=int); ap.add_argument("--cells", type=int)
    ap.add_argument("--refimpl", action="store_true", help="use pessimistic Muon/SOAP overheads")
    a = ap.parse_args(); oh = OVERHEAD_REFIMPL if a.refimpl else OVERHEAD_DEFAULT
    if a.tps10:
        t = {"10M": a.tps10, "30M": a.tps30 or a.tps10 / 3}
        for nm, d in (("minimal", MIN), ("full", FULL)):
            d = dict(d); 
            if a.trials: d["trials"] = a.trials
            if a.seeds: d["seeds"] = a.seeds
            if a.cells is not None: d["extra_cells"] = a.cells
            print(nm, hours(t, d, oh))
    else:
        out = {}
        for label, oh_ in (("default_overheads", OVERHEAD_DEFAULT), ("refimpl_overheads", OVERHEAD_REFIMPL)):
            print(f"\n== {label} {oh_} ==  (30M tok/s assumed = 10M tok/s / 3)")
            print("tps10M  design   tuning  final  cells  TOTAL_T4h  fits<=100/200/400")
            for tps, nm, h in table(oh_):
                fits = "/".join("Y" if h["total_T4h"] <= B else "n" for B in (100, 200, 400))
                print(f"{tps:>6}  {nm:<8} {h['tuning']:>6} {h['final']:>6} {h['cells']:>6} {h['total_T4h']:>9}  {fits}")
                out[f"{label}|{tps}|{nm}"] = h
            print("  menu:")
            for nm, d in MID.items():
                for tps in (20e3, 50e3, 100e3):
                    h = hours({"10M": tps, "30M": tps / 3}, d, oh_); out[f"{label}|{int(tps)}|{nm}"] = h
                print(f"   {nm:<22}", "  ".join(f"{int(t/1e3)}k:{hours({'10M': t, '30M': t/3}, d, oh_)['total_T4h']:>7}" for t in (20e3, 50e3, 100e3)))
        json.dump(out, open("results/planner_table.json", "w"), indent=1)
