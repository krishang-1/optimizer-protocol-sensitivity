"""Load results/<run_id>.json + .curve.jsonl into flat records."""
from __future__ import annotations
import glob, json, os, re
import numpy as np
from ..optimizers import LIBRARY_DEFAULTS
from .cells import cell_of, check_unique


def _curve(path):
    rows = [json.loads(l) for l in open(path)]
    g = lambda k: [r.get(k) for r in rows]
    nan = lambda xs: np.array([np.nan if v is None else v for v in xs], float)
    return dict(step=np.array(g("step"), float), tokens=np.array(g("tokens"), float), time=np.array(g("wall_clock_train_seconds"), float),
                val=nan(g("val_loss")), train=nan(g("train_loss")), opt_s=g("optimizer_step_seconds"), fb_s=g("forward_backward_seconds"),
                lr_factor=nan(g("lr_factor")))


def hp_id(spec):
    keys = ("lr", "wd", "aux_lr", "betas", "opt_extra")
    return json.dumps({k: spec[k] for k in keys}, sort_keys=True)


def _norm(v):
    return json.loads(json.dumps(v))   # tuple -> list, so (0.9, 0.95) == [0.9, 0.95]


def is_library_default(sp):
    """True iff the run's hyper-parameters are the library defaults of its optimizer (`LIBRARY_DEFAULTS`):
    lr, wd, betas and (when the default pins one) aux_lr must match, and every `opt_extra` key the spec sets must equal
    the library default of that key (a key absent from the defaults counts as non-default).  Spec-level aux_lr=None
    matches a default aux_lr of None or equal to lr."""
    d = LIBRARY_DEFAULTS.get(sp["optimizer"], {})
    if not d or d.get("lr") != sp["lr"] or d.get("wd", 0.0) != sp["wd"]:
        return False
    if "betas" in d and _norm(d["betas"]) != _norm(sp["betas"]):
        return False
    da, sa = d.get("aux_lr"), sp.get("aux_lr")
    if da is not None and da != sa:
        return False
    if da is None and sa not in (None, sp["lr"]):
        return False
    return all(k in d and _norm(d[k]) == _norm(v) for k, v in (sp.get("opt_extra") or {}).items() if k != "scaler_init")


def load_runs(out_dir):
    """One dict per finished run: spec fields flattened, `loss` = final val loss (diverged runs get the INITIAL val
    loss, i.e. 'no progress', flagged by diverged=True), `curve`, `hp_id`, `is_default` (see `is_library_default`: lr, wd, betas, aux_lr and
    any opt_extra equal the library defaults)."""
    recs = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        if not re.fullmatch(r"[0-9a-f]{16}\.json", os.path.basename(p)):   # skips *.error.json, merge's coverage.json, ...
            continue
        s = json.load(open(p)); sp = s["spec"]
        d = LIBRARY_DEFAULTS.get(sp["optimizer"], {})
        div = s["status"] != "ok"
        r = dict(sp, run_id=s["run_id"], status=s["status"], diverged=div, init_loss=s["init_val_loss"],
                 loss=s["init_val_loss"] if div else s["final_val_loss"], test_loss=s["final_test_loss"],
                 train_seconds=s["train_seconds"], hp_id=hp_id(sp), param_counts=s["param_counts"],
                 is_default=is_library_default(sp), steps_done=s.get("steps_done"), steps_planned=s.get("steps_planned"),
                 data_fingerprint=s.get("data_fingerprint"), gpu_name=s.get("gpu_name"), host=s.get("host"),
                 summary_device=s.get("device"), epochs=s.get("epochs"))
        # test loss of a diverged run is not computed: impute the initial val loss (same convention as `loss`), flagged by `diverged`
        r["report_loss"] = r["init_loss"] if div or s["final_test_loss"] is None else s["final_test_loss"]
        r["model_tag"] = f'd{sp["model"]["d_model"]}L{sp["model"]["n_layers"]}'
        r["cell"] = cell_of(r)
        c = p.replace(".json", ".curve.jsonl")
        r["curve"] = _curve(c) if os.path.exists(c) else None
        recs.append(r)
    check_unique(recs)
    return recs
