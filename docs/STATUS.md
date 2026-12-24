# Status

Test counts (CPU only, 1 thread, no GPU, no network; run with `scripts/run_tests.sh`):

| suite | passed | notes |
|---|---|---|
| `tests/core` | 163 | 123 pre-existing + 40 new (`test_fixes_run.py` 11, `test_fixes_analysis.py` 20, `test_build_corpus.py` 9) |
| `tests/cloud` | 66 | 43 pre-existing + 23 new (`test_fixes_tools.py`); includes executing both notebooks against a stub runner and one real tiny CPU run |
| `design_sim/tests.py` | 9 | run as `cd design_sim && python tests.py` |

Not run: anything on a GPU, Colab or Kaggle; downloads of any dataset.

## Audit finding -> where it is fixed -> test

| finding | fix | tests |
|---|---|---|
| B1 corpus snapshot | `optstudy/data.py` (missing corpus is an error), `run.py` (`data_fingerprint` in spec/id, `DataMismatch`), `tools/make_manifest.py --corpus`, notebooks + `runner_lib` (`--corpus` for every shard and the benchmark, fingerprint check), `merge_results.py` (mixed fingerprints) | `test_fixes_run`, `test_fixes_tools` |
| B2 equal tuning | `examples/design_example.yaml`, `tools/lint_design.py`, `make_manifest` (lint gate, edge warnings for grids and candidates), `analysis/protocol.py` + report (post-hoc edge warning) | `test_fixes_tools`, `test_fixes_analysis` |
| B3 data regime | `tools/build_corpus.py`, `data.check_epoch_budget` (runner) + manifest-time budget check, `eval_seqs` default 512 + lint | `test_build_corpus`, `test_fixes_run`, `test_fixes_tools` |
| M1 cells | `analysis/cells.py`, report per cell | `test_fixes_analysis` |
| M2 intervals | `analysis/stats.py` (`paired_t_ci`, `paired_summary`, bootstrap floor), report | `test_fixes_analysis` |
| M3 rank-flip null | `analysis/rankflip.py::rank_flip_null`, report (DESCRIPTIVE label) | `test_fixes_analysis` |
| M4 strict merge | `tools/merge_results.py` (integrity issues, exit 2) | `test_fixes_tools`, `test_shard_merge` |
| M5 resume | `run.py` (`ResumeMismatch`, orphan check exit 3, fatal exit 5) | `test_fixes_run` |
| M6 seed roles / test loss | `analysis/protocol.py`, report (`--tune-seeds`, `--report-seeds`) | `test_fixes_analysis` |
| M7 equal-time | `analysis/curves.py::equal_time_endpoint_checked`, report, per-optimizer `budgets:` in designs, GPU model etc. in summaries | `test_fixes_analysis`, `test_fixes_run`, `test_fixes_tools` |

Open audit items that were not part of this round: M8 (Muon native-vs-fp32 normalisation equivalence on a T4), m1 (SOAP `textbook=True` ablation), m4 (clip control), m5 (README statement on fp32
master weights is in the README; no code change), m8 (re-queue of diverged runs), m10 (`weights_only=False`).
