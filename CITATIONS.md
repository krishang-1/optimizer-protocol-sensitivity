# Citations and sources

Please cite the original methods if you use results from this harness. The bibliographic details below are given from memory of the
public record and were not re-verified online in this repository; check them before putting them in a paper.

- **AdamW**: I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
- **Adam**: D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR 2015.
- **SOAP**: N. Vyas, D. Morwani, R. Zhao, et al. *SOAP: Improving and Stabilizing Shampoo using Adam.* 2024 (arXiv:2409.11321). Reference code: github.com/nikhilvyas/SOAP (commit read: `a1e5535`).
- **Shampoo**: V. Gupta, T. Koren, Y. Singer. *Shampoo: Preconditioned Stochastic Tensor Optimization.* ICML 2018.
- **Muon**: K. Jordan et al. *Muon: An optimizer for hidden layers in neural networks* (blog post and code, 2024). Reference code: github.com/KellerJordan/Muon (commit read: `f98f1ca`).
- **Moonlight / Muon at scale**: J. Liu et al. (Moonshot AI). *Muon is Scalable for LLM Training.* 2025 (arXiv:2502.16982). Reference code: github.com/MoonshotAI/Moonlight (commit read: `c2ad5b2`).
- **Schedule-Free**: A. Defazio et al. *The Road Less Scheduled.* NeurIPS 2024 (arXiv:2405.15682). Reference code: github.com/facebookresearch/schedule_free (commit read: `70785b5`; PyPI `schedulefree` 1.4.1).

The optimizers in `optstudy/optimizers/` are independent from-scratch implementations written against these references (see `docs/NOTES.md`);
no reference source is copied into this repository. The reference repositories carry their own licences; check them before reusing their code.

Experimental-design background used by `design_sim/` (successive halving, paired tests, winner's curse) is standard and paraphrased; the
simulation inputs are assumptions, not literature values (see `design_sim/RECOMMENDATIONS.md`).
