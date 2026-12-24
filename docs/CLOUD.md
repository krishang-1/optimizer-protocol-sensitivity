# optstudy cloud execution layer (Colab / Kaggle)

Runs the `optstudy` sweep as **independent, resumable shards** on free GPU sessions, and merges what comes back.
Everything here is tested locally against a stub runner and (tiny, CPU) against the real `optstudy`; **it has never been run
on real Colab or Kaggle** - expect small platform surprises on the first session (see "Not handled / unverified").

```
tools/make_manifest.py   design (yaml/json) -> manifest.jsonl (+ manifest.jsonl.index.json sidecar with run_ids/stages)
tools/plan_compute.py    throughput + manifest -> GPU-hours, hours per shard, sessions needed
tools/shard_and_zip.py   shards | bundle (optstudy.zip) | kit (everything to upload) | zip-results
tools/merge_results.py   many result folders/zips -> one folder + coverage.md/json + remaining.jsonl
tools/build_notebooks.py regenerates notebooks/colab_runner.ipynb + kaggle_runner.ipynb (embeds tools/runner_lib.py)
tools/runner_lib.py      the notebook logic (sync, supervisor, heartbeat, benchmark, zip) - unit tested
```
Dependencies for the tools: Python >= 3.10, `pyyaml` (YAML designs only). To rebuild notebooks / run tests: `nbformat nbconvert nbclient pytest`.

## Data: one corpus snapshot for every session (audit B1/B3)

Every shard of a study must see the same bytes. Build the snapshot once (`python tools/build_corpus.py --out corpus.npz --hf ... | --url ... | --text-dir ...`, run
on Colab/Kaggle; content-hash split, content dedupe, decontaminated val/test, meta file with the fingerprint), then

```bash
python tools/make_manifest.py design.yaml --corpus corpus.npz --out manifest.jsonl   # pins data_fingerprint into every spec (hence run id), checks budgets
```
Upload `corpus.npz` next to the manifest. The notebooks REQUIRE it (`CORPUS`), verify its fingerprint against the manifest, and pass `--corpus` to every shard and to the
benchmark. `make_manifest` refuses to run without `--corpus` (override for development only: `--allow-unpinned-data`) and runs the design linter
(`tools/lint_design.py`: equal tuning dimensions and candidate counts for every optimizer, eval windows >= 512, report seeds disjoint from tuning seeds, budget <= epochs_allowed x train tokens).
`merge_results.py --strict` additionally fails on conflicting duplicates, truncated curves, summary/curve mismatch and mixed data fingerprints or code hashes.
The runner refuses to resume a checkpoint made under a different spec, corpus, torch version or code, and refuses to start when the output folder holds checkpoints of runs
that are not in the manifest (a design edited after an interruption).

## 0. Local prep (this workspace or your laptop)

```bash
# 1. design -> manifest. Use an environment where `import optstudy.run` works (needs torch) so run_ids are the REAL ones.
python tools/make_manifest.py examples/design_example.yaml --allow-unpinned-data --dry-run   # counts per stage/optimizer (use --corpus for real)
python tools/make_manifest.py examples/design_example.yaml --corpus corpus.npz --out manifest.jsonl  # stage 1 only (stage 2 needs results)
# 2. package the code (the dir that CONTAINS the optstudy/ package) and everything to upload
python tools/build_notebooks.py
python tools/shard_and_zip.py kit --src /path/to/optstudy_parent --manifest manifest.jsonl --nshards 4 --out-dir upload_kit/
```
**Run ids.** Manifest lines are pure specs - the real runner rejects unknown keys (`run_id`, `stage`). Ids come from
`optstudy.run.run_id_of`; if optstudy is not importable the tool prints a loud note and uses a fallback hash whose ids will
NOT match result files written by the real runner. Always generate the manifest where optstudy imports, and keep
`manifest.jsonl.index.json` next to the manifest (the kit copies it); merge/shard tools use it instead of recomputing ids.

**Staged designs.** Stage 2 reads stage-1 results: after merging stage 1,
`python tools/make_manifest.py design.yaml --corpus corpus.npz --stage final --results merged/ --out manifest_final.jsonl`
(refuses if tuning runs are missing/failed unless `--allow-missing`; warns when the best value sits on the edge of the swept
grid; a diverged tuning run scores worst). `--stage all --results merged/` emits both stages.

**Balanced shards.** Shard = `index mod N`. After the benchmark, `--balance N --throughput throughput.json` reorders the
manifest so each residue class has equal count and near-equal cost. If N is later changed, rerun `plan_compute`/`--balance`.

## 1. Measure throughput and plan

First Colab/Kaggle session: set `RUN_BENCHMARK=True, BENCH_ONLY=True` in the notebook settings; it runs ~100 steps per optimizer
(using the manifest's own spec, so model size/batch match) and writes `throughput.json` (also in the zip / Drive folder). Then:

```bash
python tools/plan_compute.py --manifest manifest.jsonl --throughput throughput.json --platform colab --shards 8
python tools/plan_compute.py --manifest manifest.jsonl --throughput throughput.json --platform kaggle
```
Prints raw and safety-factored GPU-hours (default x1.3 safety, x1.10 eval overhead, 60 s per-run startup), hours per shard,
sessions per shard, the smallest N for which each shard fits one session, and a warning if one run is longer than a session.
**ASSUMPTIONS TO CHECK** (defaults, not guarantees): Kaggle ~9 h/session and ~30 GPU-h/week; free Colab ~4 h/session (not guaranteed,
may be shorter, GPU availability varies). Override with `--session-hours`, `--weekly-quota-hours`.

## 2. Colab, first time

1. Upload to Drive `MyDrive/optstudy/`: `optstudy.zip`, `manifest.jsonl` (+ `manifest.jsonl.index.json`), and open `colab_runner.ipynb`
   (File > Upload notebook, or open from Drive). Or use `CODE_SOURCE="git"` with your repo URL (private repo: add a Colab Secret
   `GITHUB_TOKEN` with notebook access and set `REPO_PRIVATE=True`).
2. Runtime > Change runtime type > T4 GPU.
3. Edit only the first cell: `SHARD`, `NSHARDS`, `STUDY_NAME`, `CODE_SOURCE`, `SESSION_HOURS` (default 4.0).
4. Run all. Approve the Drive mount. The notebook: checks the GPU, prints versions, installs the loose pins, gets the code,
   restores prior results + checkpoints from `MyDrive/optstudy/<study>/shard<i>_of_<N>/`, then runs
   `python -m optstudy.run --manifest ... --shard i/N --out ... --resume` under a supervisor.
5. If the session is lost: reopen the notebook, Runtime > Run all. Finished runs are skipped, interrupted ones continue from
   their checkpoint. Drive holds `heartbeat.json` (timestamp, runs done, restarts) so you can see from another device whether a
   session is alive (a stale timestamp = dead session).
6. At the end a zip lands in the same Drive folder and the browser download is attempted.

## 3. Kaggle, first time

1. New notebook > Settings > Accelerator GPU (T4 x2 or P100). Add `optstudy.zip` + `manifest.jsonl` as a private Dataset
   (or `CODE_SOURCE="git"` with Internet ON; Internet needs a phone-verified account; private repo: Kaggle Secret `GITHUB_TOKEN`).
2. Import `kaggle_runner.ipynb`, edit the first cell (`SHARD`, `NSHARDS`, `SESSION_HOURS` default 9.0).
3. **Save Version > Save & Run All (Commit)** - this keeps running with the tab closed; `/kaggle/working` is preserved only as the
   *output of a finished version*. An interactive session that dies loses `/kaggle/working`.
4. Download `results_<study>_shard<i>_of_<N>.zip` from the version's **Output** tab.
5. To continue an unfinished shard: attach the previous version's output as an input Dataset to the next session; files from
   `/kaggle/input/*/results_shard<i>_of_<N>` are restored automatically (checkpoints included), or list paths in `RESUME_FROM`.
   For ZIP outputs, unzip first or set `ZIP_WITH_CKPT=True`, because the default zip leaves out checkpoints (the raw output folder keeps them).

The notebook stops the runner `STOP_MARGIN_MIN` (15) minutes before `SESSION_HOURS`, with SIGTERM then SIGKILL after 60 s, so the final
sync/zip happens inside the limit. The session clock starts when the settings cell runs; set `ALREADY_ELAPSED_MIN` if you
did other work first.

## 4. Parallel sessions

Pick N (from `plan_compute`), then open N sessions with `SHARD = 0..N-1`, same `NSHARDS`, same manifest. Across Colab accounts/tabs
and Kaggle accounts mix freely - shards are disjoint by construction, and results are keyed by content-hash run_id. Do **not**
run two sessions for the same shard concurrently on the same Drive folder (they would race on checkpoints); the same shard in
different sessions is fine one after another. Respect each platform's terms (one account per person, no keep-alive tricks).

## 5. Bringing results back

Pick one:
* **Zip upload to the chat** (works with zero setup): upload each `results_*.zip` (~small; omit checkpoints). Then
  `python tools/merge_results.py zip1 zip2 folderA --manifest manifest.jsonl --out merged/`.
* **Private GitHub repo** (best for many shards): create a private repo `optstudy-results`; each session can end with
  `git add results_*.zip && git commit && git push` using a token secret (not included in the notebooks on purpose: a token in a
  notebook cell is a leak risk) - then the workspace pulls it. Only commit zips (small), never checkpoints.
* **Drive folder** shared/downloaded as a zip.

`merge_results.py` reports per run: `done`, `diverged` (terminal, not re-queued), `failed` (error file), `partial` (curve/ckpt or
fewer steps than planned), `corrupt`, `mismatch` (recorded spec differs from the manifest), `missing`; plus duplicates
(identical vs CONFLICTING), unexpected run ids. It writes `coverage.md/json`, `remaining.jsonl` (+ index sidecar; run it with any
`--shard i/N`, it is just another manifest) and keeps partial curves under `partial/`. `--strict` exits 2 unless everything is covered.
Merging is idempotent: you can re-merge the previous merged folder with new zips.

## 6. Failure modes

Handled (and tested locally against the stub; resume + merge also against the real runner):
* runner crash / OOM-kill (non-zero exit, incl. SIGKILL 137): restarted with backoff, `--resume` continues from checkpoint;
  gives up after `MAX_NO_PROGRESS_RESTARTS` restarts that finish no new run (`gave_up`, or `complete_with_errors` when the only
  leftovers are runs that raise - those leave `<id>.error.json` and show as `failed`).
* hung runner (no file under the results dir changed for `STALL_MIN`): killed (process group) and restarted.
* whole VM lost (supervisor killed -9, disconnect, idle timeout): rerun the notebook; state restored from Drive / Kaggle input.
* session time limit: runner stopped cleanly before the deadline, results synced and zipped, notebook says how many runs remain.
* partially written files: results/checkpoint copies are atomic (temp file + rename) and files modified in the last 2 s are not
  copied mid-run; the final sync copies everything; truncated JSON/curves are classified `corrupt`/`partial` by merge and re-queued.
* edited manifest between sessions: warning (run ids are content hashes, finished runs stay valid; shard membership may shift).
* duplicated work across sessions: merge keeps the most complete/newest copy and flags conflicting duplicates.
* zip-slip paths in uploaded zips are rejected.

Not handled / unverified - be aware:
* **Never executed on real Colab/Kaggle.** Untested there: Drive mount flow, `google.colab.files.download`, Kaggle Secrets API,
  `nvidia-smi` parsing on every GPU type, Internet-off behaviour, pip behaviour with the preinstalled stack.
* Pins are loose (`>=`) on purpose to avoid breaking the preinstalled torch/numpy; torch is not pinned. Replace by exact versions
  after your first good session (the notebook prints the versions and stores `env_info.json` with the results).
* Drive I/O can lag or fail silently (quota, "too many files"); sync warnings are printed but not fatal. Check
  `heartbeat.json` on Drive and the file count.
* Free-tier limits (session length, weekly quota, GPU type) are assumptions that change; interactive sessions can also be
  reclaimed with no warning, losing everything since the last sync (<= `SYNC_EVERY_MIN` plus the work since the last checkpoint).
* The stall watchdog cannot tell a very long eval/compile from a hang: keep `STALL_MIN` > your slowest eval/checkpoint gap.
* Resume correctness (exact curves after restart) is the runner's responsibility; here it is only checked with the stub
  (no duplicate rows) and a short real CPU run (`--interrupt-after`).
* Different GPU types across sessions give different float results: duplicates of one run may legitimately differ slightly
  (merge flags numerically different duplicates as CONFLICTING; tolerance rtol 1e-6) - also tokens/s from one GPU type do not
  transfer to another (rerun the benchmark per platform).
* Multi-GPU (Kaggle T4 x2) is not used: one process per shard on the default device. Run two shards (two notebooks or
  `CUDA_VISIBLE_DEVICES`) if you want both GPUs; not automated.
* Weekly Kaggle quota is only estimated, not tracked.
* Sharing: the notebook never prints tokens, but a private-repo token set as a secret is readable by anyone you share the notebook with.

## 7. Tests

`python -m pytest tests -q` (about 2 min; the real-optstudy test is skipped if `/home/claude/work/optstudy` is absent, override with
`OPTSTUDY_REAL_DIR`). The notebooks are executed end to end in an ipykernel with the platform simulated (`PLATFORM` override via a
test hook at the end of the settings cell), including: hard stop at the session limit, new-VM restore, injected crash,
Kaggle-style output-folder persistence, merge of Drive folder + zip.
