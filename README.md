# optstudy

A small, protocol-aware harness for comparing optimizers (AdamW, Muon, SOAP, Schedule-Free AdamW, plus SGD-M and a torch-AdamW timing control) on
byte-level decoder-only transformers: from-scratch optimizers with a uniform routing contract, a resumable runner, analysis metrics (equal-data /
equal-time AUC, default regret, tuning-budget regret, rank-flip rate with a simulated null), a cloud layer for sharded free-GPU sessions (Colab / Kaggle),
and a design simulator. **It is a research-methodology project first; it has produced no trustworthy optimizer ranking yet.**

## Honest status (read this first)

- **No scientific result is claimed.** The only study that was run (`docs/INTEGRATION_REPORT.md`) was a CPU plumbing demo; an independent adversarial audit
  (`docs/AUDIT.md`: 3 blockers, 7 major, 11 minor findings) showed its ranking was largely a tuning-asymmetry artefact (Muon was tuned over lr x aux_lr,
  AdamW over lr only), on a 9 MB repetitive corpus, with 3 seeds and in-sample selection. Those numbers were not regenerated and must not be quoted.
- **Engineering core confirmed by the audit:** run ids, sharding, resume (bit-identical on CPU), metric implementations, parameter routing, and the Muon/SOAP/Schedule-Free
  optimizers against their reference code (SOAP/SF to ~1e-7, Muon within bf16 noise).
- **Fixed since the audit** (each with tests; details in `docs/METRICS.md` and `docs/CLOUD.md`): corpus snapshot pinning and fingerprint checks (B1), equal tuning dimensions and a design
  linter plus grid-edge warnings (B2), a content-hash-split corpus builder, a 1-epoch budget check and >= 512 eval windows (B3), explicit protocol cells (M1), paired t intervals and
  small-n/diverged warnings (M2), a simulated null for the rank-flip statistic (M3), strict merge integrity checks (M4), loud failure on resume with a changed spec/corpus/torch/code (M5),
  tuning on tuning seeds and reporting test loss on fresh seeds (M6), an un-annealed equal-time warning with token-budget reruns and GPU model recording (M7).
- **Not run on a GPU, Colab or Kaggle.** Everything was developed and tested on CPU (2 shared cores). CUDA determinism, resume on GPU, fp16 on a T4, bf16 Newton-Schulz on sm75, session
  limits, `pip` pins and the notebooks on the real platforms are untested. `docs/CLOUD.md` lists the assumptions to check on the first real session.
- **Not fixed:** see "Known limitations" below.

## Layout

```
optstudy/            package: data, model, run (runner), optimizers/, analysis/
tools/               make_manifest, lint_design, build_corpus, merge_results, shard_and_zip, plan_compute, build_notebooks, runner_lib
notebooks/           generated Colab / Kaggle runner notebooks (rebuild with tools/build_notebooks.py)
examples/            design_example.yaml (every optimizer: lr x aux_lr x wd, 30 candidates each)
design_sim/          simulations that informed the design (assumption-driven; see its RECOMMENDATIONS.md and the audit's m7)
docs/                AUDIT.md, METRICS.md, CLOUD.md, NOTES.md (reference-code notes), INTEGRATION_REPORT.md (superseded)
tests/core, tests/cloud   test suites (run as two separate pytest processes, see below)
```

## Workflow

```bash
pip install -e .                        # torch numpy scipy matplotlib pyyaml
# 1. corpus snapshot (run where the dataset is downloadable, e.g. Colab; ~hundreds of MB of text recommended)
python tools/build_corpus.py --out corpus.npz --hf <dataset> --hf-config <config> --text-field text --max-bytes 300000000
# 2. design -> manifest (pins the corpus fingerprint into every run id, lints the design, checks budgets against train size)
python tools/make_manifest.py examples/design_example.yaml --corpus corpus.npz --out manifest.jsonl
# 3. run shards (locally, or via notebooks/ on Colab/Kaggle), then merge and check integrity
python -m optstudy.run --manifest manifest.jsonl --shard 0/4 --out results/ --corpus corpus.npz --resume
python tools/merge_results.py results_*/ --manifest manifest.jsonl --out merged/ --strict
# 4. stage 2 on fresh seeds (selection happens on the tuning seeds only), then the report
python tools/make_manifest.py examples/design_example.yaml --corpus corpus.npz --stage final --results merged/ --out manifest_final.jsonl
python -m optstudy.analysis.report merged_all/ report/
```

The build script takes the HF dataset as an argument because the right choice depends on what you can download; `--url` and `--text-dir` also work. Nothing in this repository downloads data
by itself and the corpus builder has only been tested on small local fixtures.

## Tests

```bash
scripts/run_tests.sh      # = pytest tests/core ; pytest tests/cloud   (separate processes: tests/cloud uses a stand-in `optstudy` package)
```
CPU only, 1 thread. `tests/core` takes about 5 minutes (it runs real tiny trainings); `tests/cloud` about 1.5 minutes (it executes the notebooks with a stub runner).
Latest counts are recorded in `docs/STATUS.md`.

## Known limitations (unfixed or only partly fixed)

- **No GPU validation of anything** (see above); fp16 loss-scaling behaviour and CUDA nondeterminism (re-running a GPU job will not reproduce it bit-for-bit; `merge --strict` will
  then report conflicting duplicates by design).
- **Scale**: the tests and the CPU demo use a 0.38M-parameter model and 300 steps. Whether any conclusion transfers to 10M-200M-token regimes is unknown; the horizon ladder, second corpus
  and batch/clip controls recommended in the audit's "artefact" table have not been run.
- **Corpus builder** is untested against real Hugging Face / URL downloads (only local fixtures and injected loaders); decontamination is a lower bound (shared regions shorter than 95 bytes can be missed;
  near-duplicates beyond exact 64-byte windows are not detected).
- **Tuning confounds that remain by design**: betas are fixed per design (beta2 is not tuned), clip=1.0 is active on 56-70% of steps at the CPU scale and is an optimizer-dependent perturbation (audit m4),
  SOAP's first step is a no-op as in the reference (m1), Schedule-Free runs its constant-lr recipe while the others anneal.
- **Rank-flip statistic**: even with the simulated null it remains a descriptive summary; its bootstrap CI under-covers below ~10 seeds. The null assumes exchangeable seed noise across cells.
- **Equal-time metrics** from a single un-annealed run remain meaningless; only token-budget reruns are schedule-fair, and those must be run (the report only computes the budgets).
- **design_sim** conclusions rest on assumed surfaces (audit m7); its power table is for the paired t-test.
- `torch.load(weights_only=False)` is used for checkpoints, so merging/resuming untrusted checkpoint zips executes pickle (audit m10). Only use your own results.
- Merge `--strict` treats results without a `data_fingerprint` (older runs) as unfingerprinted rather than failing.

## Licence and citations

MIT (see `LICENSE`). See `CITATIONS.md` for the methods this code re-implements and `docs/NOTES.md` for what was learned from the reference code.
