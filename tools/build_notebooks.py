#!/usr/bin/env python3
"""Generate notebooks/colab_runner.ipynb and notebooks/kaggle_runner.ipynb with nbformat.

The notebooks embed tools/runner_lib.py (via %%writefile) so each notebook is a single self-contained file;
all non-GPU logic lives in runner_lib and is unit/e2e tested locally against a stub `optstudy.run`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent

SETTINGS = '''\
# ============================== SETTINGS - edit ONLY this cell ==============================
import json, os, time
from pathlib import Path
SESSION_T0 = time.time()                 # start of this notebook run (used for the session deadline)

STUDY_NAME   = "optstudy-demo"           # names the folder on Drive / output
SHARD, NSHARDS = 0, 1                    # this session runs shard SHARD of NSHARDS (0-based); NSHARDS must equal what
                                         # you used in plan_compute.py. Runs are assigned to shards by index mod N.

# --- where the code comes from -------------------------------------------------------------
CODE_SOURCE  = "zip"                     # "zip" (upload optstudy.zip) | "git" (clone REPO_URL) | "installed"
CODE_ZIP     = "optstudy.zip"            # file name or path; also searched in the usual upload/Drive/Kaggle-input places
REPO_URL     = "https://github.com/YOUR_USER/optstudy.git"   # <- change me (used when CODE_SOURCE == "git")
REPO_REF     = "main"                    # branch / tag / commit
REPO_PRIVATE = False                     # True: read a GITHUB_TOKEN secret (Colab Secrets / Kaggle Add-ons -> Secrets)

# --- manifest & storage ----------------------------------------------------------------------
CORPUS       = "corpus.npz"              # corpus snapshot (tools/build_corpus.py): EVERY session of the study must use the SAME file;
                                         # it is passed as --corpus to every shard and checked against the manifest's data_fingerprint
ALLOW_UNPINNED_DATA = False              # development only: allow a manifest without data_fingerprint (never for a real study)
MANIFEST     = "manifest.jsonl"          # file name or path (upload next to the notebook, or put it in PERSIST_DIR / Kaggle dataset)
PERSIST_DIR  = None                      # None = automatic: Colab -> Drive MyDrive/optstudy/<STUDY_NAME>/shardI_of_N ;
                                         # Kaggle -> /kaggle/working (output). Set a path to override.
RESUME_FROM  = []                        # extra folders/globs whose files are copied into the results dir at start
                                         # (Kaggle: the previous session's output attached as a Dataset)

# --- session limits (ASSUMPTIONS - check the platform's current limits) -----------------------
SESSION_HOURS       = __SESSION_HOURS__  # hard limit you believe applies (Kaggle ~9, free Colab ~4 and not guaranteed)
STOP_MARGIN_MIN     = 15                 # stop the runner this many minutes before the limit (clean SIGTERM + final sync)
ALREADY_ELAPSED_MIN = 0                  # minutes of the session already used before this notebook started

# --- robustness -----------------------------------------------------------------------------
SYNC_EVERY_MIN      = 5                  # copy results/checkpoints to persistent storage this often
STALL_MIN           = 25                 # kill + restart the runner if no result/curve/checkpoint file changed this long
MAX_NO_PROGRESS_RESTARTS = 3             # give up after this many consecutive restarts that finish no new run
EXTRA_ARGS          = ""                 # extra CLI args for optstudy.run, e.g. "--threads 2"

# --- environment ----------------------------------------------------------------------------
REQUIRE_GPU  = True
INSTALL_PINS = True
PIP_PINS     = ["numpy>=1.26", "scipy>=1.11", "matplotlib>=3.8"]   # torch is NOT touched (preinstalled). Once you have a
                                                                   # working run, replace by exact == pins from `pip freeze`.

# --- throughput self-benchmark (feeds tools/plan_compute.py) -----------------------------------
RUN_BENCHMARK    = False
BENCH_ONLY       = False                 # True: benchmark, write throughput.json, then stop (no real runs)
BENCH_STEPS      = 100
BENCH_OPTIMIZERS = None                  # None = every optimizer in the manifest, or e.g. ["adamw", "muon"]

# --- end of session ----------------------------------------------------------------------------
ZIP_WITH_CKPT = False                    # include checkpoints in the final zip (big; needed only to resume elsewhere)
__PLATFORM_END__
PLATFORM = "auto"

# (test hook used by tests/test_notebooks.py - leave as is)
if os.environ.get("OPTSTUDY_NB_OVERRIDES"):
    globals().update(json.loads(os.environ["OPTSTUDY_NB_OVERRIDES"]))
'''

ENV_CELL = '''\
import importlib.util, subprocess, sys, importlib
sys.path.insert(0, os.getcwd())
import runner_lib as rl

if PLATFORM == "auto":
    try:
        PLATFORM = "colab" if importlib.util.find_spec("google.colab") else None
    except (ModuleNotFoundError, ValueError):
        PLATFORM = None
    PLATFORM = PLATFORM or ("kaggle" if os.path.isdir("/kaggle/working") else "local")
print("platform:", PLATFORM)

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30)
    gpu_txt = smi.stdout.strip() if smi.returncode == 0 else ""
except (FileNotFoundError, subprocess.TimeoutExpired):
    gpu_txt = ""
print("GPU:", gpu_txt or "NONE FOUND")
if not gpu_txt and REQUIRE_GPU:
    raise SystemExit("No GPU. Colab: Runtime > Change runtime type > T4 GPU.  Kaggle: Settings > Accelerator > GPU T4 x2/P100. "
                     "(set REQUIRE_GPU=False to override)")
if PLATFORM == "kaggle" and CODE_SOURCE == "git":
    print("NOTE: git clone needs 'Internet' turned ON in the Kaggle notebook settings (needs a phone-verified account).")
print(json.dumps(rl.env_info(), indent=1))
'''

PINS_CELL = '''\
if INSTALL_PINS and PIP_PINS:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP_PINS], capture_output=True, text=True)
    print("pip install rc =", r.returncode)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        print("WARNING: pip install failed; continuing with preinstalled packages (check versions printed below).")
importlib.invalidate_caches()
ENV_INFO = rl.env_info()
print(json.dumps(ENV_INFO, indent=1))
'''

CODE_CELL = '''\
def _secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        if PLATFORM == "colab":
            from google.colab import userdata
            return userdata.get(name)
        if PLATFORM == "kaggle":
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(name)
    except Exception:
        return None

WORK = Path(os.environ.get("OPTSTUDY_WORK", "/content/optstudy_work" if PLATFORM == "colab" else
                           ("/kaggle/working/work" if PLATFORM == "kaggle" else "./optstudy_work"))).resolve()
WORK.mkdir(parents=True, exist_ok=True)
CODE_DIR = WORK / "code"
_zip_names = [CODE_ZIP, f"/content/{CODE_ZIP}", f"/content/drive/MyDrive/optstudy/{CODE_ZIP}",
              f"/kaggle/input/*/{CODE_ZIP}", f"/kaggle/input/*/*/{CODE_ZIP}", f"./{CODE_ZIP}"]
token = _secret("GITHUB_TOKEN") if (CODE_SOURCE == "git" and REPO_PRIVATE) else None
code_root = rl.get_code(CODE_SOURCE, CODE_DIR if CODE_SOURCE != "installed" else WORK, REPO_URL, REPO_REF, _zip_names, token)
sys.path.insert(0, str(code_root))
os.environ["PYTHONPATH"] = str(code_root) + os.pathsep + os.environ.get("PYTHONPATH", "")
import optstudy
print("optstudy imported from", optstudy.__file__, "version", getattr(optstudy, "__version__", "?"))
'''

STORAGE_CELL = '''\
import glob, shutil
from pathlib import Path
if PLATFORM == "colab":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        print("google.colab not importable (not on Colab?): using PERSIST_DIR as given")
    if PERSIST_DIR is None:
        PERSIST_DIR = f"/content/drive/MyDrive/optstudy/{STUDY_NAME}/shard{SHARD}_of_{NSHARDS}"
    OUT = WORK / f"results_shard{SHARD}_of_{NSHARDS}"          # fast local disk; synced to Drive periodically
elif PLATFORM == "kaggle":
    OUT = Path(PERSIST_DIR or f"/kaggle/working/results_shard{SHARD}_of_{NSHARDS}")   # /kaggle/working IS the output
    PERSIST_DIR = None
    if not RESUME_FROM:
        RESUME_FROM = [f"/kaggle/input/*/results_shard{SHARD}_of_{NSHARDS}", f"/kaggle/input/*/*/results_shard{SHARD}_of_{NSHARDS}"]
else:
    OUT = WORK / f"results_shard{SHARD}_of_{NSHARDS}"
OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
PERSIST = Path(PERSIST_DIR) if PERSIST_DIR else None
if PERSIST: PERSIST.mkdir(parents=True, exist_ok=True)

# 1) bring back what earlier sessions produced (results AND checkpoints)
n_restored = rl.sync_dir(PERSIST, OUT) if PERSIST else 0
for pat in RESUME_FROM:
    for d in glob.glob(str(pat)):
        n_restored += rl.sync_dir(d, OUT)
print(f"restored {n_restored} file(s); results dir {OUT} already holds {rl.count_done(OUT)} finished run(s)")

# 2) manifest
cands = [MANIFEST, f"/content/{MANIFEST}", f"/kaggle/input/*/{MANIFEST}", f"/kaggle/input/*/*/{MANIFEST}", f"./{MANIFEST}"]
if PERSIST: cands.insert(1, str(PERSIST.parent / MANIFEST)); cands.insert(1, str(PERSIST / MANIFEST))
src_manifest = rl.find_first(cands)
if src_manifest is None:
    raise FileNotFoundError(f"manifest not found in {cands}")
MANIFEST_LOCAL = WORK / "manifest.jsonl"
shutil.copy2(src_manifest, MANIFEST_LOCAL)
for side in (Path(str(src_manifest) + ".index.json"),):
    if side.exists(): shutil.copy2(side, str(MANIFEST_LOCAL) + ".index.json")
msha = rl.file_sha(MANIFEST_LOCAL)
sha_file = OUT / "manifest.sha"
if sha_file.exists() and sha_file.read_text().strip() != msha:
    print(f"WARNING: manifest changed since the previous session ({sha_file.read_text().strip()} -> {msha}). Finished runs are "
          "kept (run ids are content hashes), but shard membership may have shifted: check coverage with merge_results.py.")
rl.atomic_write(sha_file, msha)
print("manifest:", src_manifest, "sha", msha)

# 2b) corpus snapshot: required, fingerprint verified against the manifest (audit B1)
ccands = [CORPUS, f"/content/{CORPUS}", f"/kaggle/input/*/{CORPUS}", f"/kaggle/input/*/*/{CORPUS}", f"./{CORPUS}"]
if PERSIST: ccands.insert(1, str(PERSIST.parent / CORPUS)); ccands.insert(1, str(PERSIST / CORPUS))
src_corpus = rl.find_first(ccands)
if src_corpus is None:
    raise FileNotFoundError(f"corpus snapshot not found in {ccands}: build it with tools/build_corpus.py and upload it with the manifest. "
                            "Running without it would use this VM's own data (different between sessions).")
CORPUS_LOCAL = WORK / "corpus.npz"
shutil.copy2(src_corpus, CORPUS_LOCAL)
CORPUS_FP = rl.check_manifest_corpus(MANIFEST_LOCAL, CORPUS_LOCAL, ALLOW_UNPINNED_DATA)
print("corpus:", src_corpus, "fingerprint", CORPUS_FP)
rl.atomic_write(OUT / "corpus.fingerprint", CORPUS_FP)
prev = Path(str(OUT / "corpus.fingerprint.first"))
if prev.exists() and prev.read_text().strip() != CORPUS_FP:
    raise RuntimeError(f"results dir {OUT} was produced with corpus {prev.read_text().strip()}, now {CORPUS_FP}")
rl.atomic_write(prev, CORPUS_FP)

# 3) session deadline
DEADLINE = SESSION_T0 - ALREADY_ELAPSED_MIN * 60 + SESSION_HOURS * 3600 - STOP_MARGIN_MIN * 60
print(f"will stop the runner cleanly at {time.strftime('%H:%M:%S', time.localtime(DEADLINE))} "
      f"({(DEADLINE - time.time()) / 3600:.2f} h from now)")
'''

BENCH_CELL = '''\
if RUN_BENCHMARK or BENCH_ONLY:
    bench = rl.benchmark(MANIFEST_LOCAL, BENCH_OPTIMIZERS, BENCH_STEPS, WORK / "bench", extra=EXTRA_ARGS, corpus=CORPUS_LOCAL)
    bench["env"] = ENV_INFO
    rl.atomic_write(OUT / "throughput.json", json.dumps(bench, indent=1))
    print(json.dumps(bench["tokens_per_s"], indent=1))
    print("Copy throughput.json (in the results zip / Drive folder) next to your manifest and run:\\n"
          "  python tools/plan_compute.py --manifest manifest.jsonl --throughput throughput.json --platform <colab|kaggle>")
else:
    print("benchmark skipped (RUN_BENCHMARK=False)")
'''

LOOP_CELL = '''\
SUMMARY = None
if BENCH_ONLY:
    print("BENCH_ONLY=True -> not running the study")
else:
    EXPECTED = rl.expected_runs(MANIFEST_LOCAL, SHARD, NSHARDS)
    print(f"shard {SHARD}/{NSHARDS}: {EXPECTED} runs assigned, {rl.count_done(OUT)} already finished")
    cmd = rl.build_cmd(MANIFEST_LOCAL, SHARD, NSHARDS, OUT, EXTRA_ARGS, corpus=CORPUS_LOCAL)
    SUMMARY = rl.run_supervised(
        cmd, OUT, persist=PERSIST, deadline_ts=DEADLINE, sync_every_s=SYNC_EVERY_MIN * 60, stall_s=STALL_MIN * 60,
        max_no_progress=MAX_NO_PROGRESS_RESTARTS, expected=EXPECTED,
        heartbeat_extra={"study": STUDY_NAME, "shard": SHARD, "nshards": NSHARDS, "platform": PLATFORM},
        env={"PYTHONPATH": os.environ["PYTHONPATH"]})
    print(json.dumps(SUMMARY, indent=1))
'''

FINAL_CELL = '''\
rl.atomic_write(OUT / "env_info.json", json.dumps(ENV_INFO, indent=1))
ZIP_PATH = (Path(PERSIST) if PERSIST else OUT.parent) / f"results_{STUDY_NAME}_shard{SHARD}_of_{NSHARDS}.zip"
nfiles = rl.zip_results(OUT, ZIP_PATH, ZIP_WITH_CKPT)
if PERSIST: rl.sync_dir(OUT, PERSIST)
print(f"zipped {nfiles} files -> {ZIP_PATH}  ({ZIP_PATH.stat().st_size / 1e6:.2f} MB)")
r = SUMMARY["reason"] if SUMMARY else "bench_only"
left = (SUMMARY["expected"] or 0) - SUMMARY["done"] - SUMMARY.get("errors", 0) if SUMMARY else 0
if r == "complete":
    print("ALL RUNS OF THIS SHARD ARE DONE.")
elif r == "time_limit":
    print(f"Stopped cleanly before the session limit; ~{max(left, 0)} run(s) remain. Re-run this notebook (same SHARD) "
          "in a new session: it restores results + checkpoints and continues.")
elif r in ("gave_up", "complete_with_errors"):
    print("Some runs keep failing: see *.error.json in the results zip; merge_results.py lists them as 'failed'.")
__PLATFORM_FINAL__
'''

COLAB_FINAL = '''\
print("\\nBRING RESULTS BACK: (a) the zip is already in Google Drive:", ZIP_PATH,
      "\\n   (b) or download it now and upload it to the chat / push to a private GitHub repo.")
try:
    from google.colab import files
    files.download(str(ZIP_PATH))
except Exception as e:
    print("(browser download skipped:", type(e).__name__, ")")
# To release the GPU as soon as the shard is done (saves quota), uncomment:
# from google.colab import runtime; runtime.unassign()
'''

KAGGLE_FINAL = '''\
print("\\nBRING RESULTS BACK (Kaggle): /kaggle/working is only kept as the notebook OUTPUT when the version FINISHES. "
      "Use 'Save Version' > 'Save & Run All (Commit)' (keeps running after you close the tab), then download the zip from "
      "the version's Output tab. To continue unfinished runs in a new session, add that output as an input Dataset "
      "(it is picked up automatically via RESUME_FROM).")
'''

COLAB_INTRO = """# optstudy - Colab runner (shard worker)
**One shard per Colab session.** Steps: (1) Runtime > Change runtime type > GPU. (2) Upload `optstudy.zip` and `manifest.jsonl` to the
Files sidebar (or to Drive `MyDrive/optstudy/`). (3) Edit the SETTINGS cell (SHARD, NSHARDS, ...). (4) Run all cells.
If the session dies, just open the notebook again and *Run all*: results and checkpoints are restored from Drive and the runner
continues (`--resume`). Free-tier session limits are assumptions - check them. Not for use as a keep-alive for idle sessions."""

KAGGLE_INTRO = """# optstudy - Kaggle runner (shard worker)
**One shard per Kaggle session.** Steps: (1) Settings > Accelerator > GPU; Internet ON only if you use `CODE_SOURCE="git"`.
(2) Add `optstudy.zip` + `manifest.jsonl` as a private Dataset (or use git). (3) Edit the SETTINGS cell. (4) *Save Version >
Save & Run All (Commit)* so it keeps running with the tab closed; outputs appear under the version's **Output** tab.
To continue after a stop, attach the previous version's output as an input Dataset (auto-restored via `RESUME_FROM`)."""


def build(platform: str) -> nbformat.NotebookNode:
    lib = (HERE / "runner_lib.py").read_text()
    if platform == "colab":
        settings = SETTINGS.replace("__SESSION_HOURS__", "4.0").replace("__PLATFORM_END__\n", "")
        final = FINAL_CELL.replace("__PLATFORM_FINAL__\n", COLAB_FINAL)
        intro = COLAB_INTRO
    else:
        settings = SETTINGS.replace("__SESSION_HOURS__", "9.0").replace("__PLATFORM_END__\n", "")
        final = FINAL_CELL.replace("__PLATFORM_FINAL__\n", KAGGLE_FINAL)
        intro = KAGGLE_INTRO
    cells = [
        new_markdown_cell(intro),
        new_code_cell(settings),
        new_code_cell("%%writefile runner_lib.py\n" + lib),
        new_code_cell(ENV_CELL),
        new_code_cell(PINS_CELL),
        new_code_cell(CODE_CELL),
        new_code_cell(STORAGE_CELL),
        new_markdown_cell("### Throughput self-benchmark (optional)\n~100 steps per optimizer using the manifest's own specs; "
                          "prints tokens/s and writes `throughput.json` for `tools/plan_compute.py`."),
        new_code_cell(BENCH_CELL),
        new_markdown_cell("### Main loop (restart-safe)\nRuns `python -m optstudy.run ... --shard i/N --resume`, restarts it after "
                          "crashes/hangs, syncs results, writes `heartbeat.json`, stops cleanly before the session limit."),
        new_code_cell(LOOP_CELL),
        new_code_cell(final),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    if platform == "colab":
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nbformat.validate(nb)
    return nb


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE.parent / "notebooks"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for plat in ("colab", "kaggle"):
        nbformat.write(build(plat), out / f"{plat}_runner.ipynb")
        print("wrote", out / f"{plat}_runner.ipynb")
    return 0


if __name__ == "__main__":
    sys.exit(main())
