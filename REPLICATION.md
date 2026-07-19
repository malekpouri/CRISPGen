# RL Training-Run Replication (Reviewer #2, Q3.1)

To quantify **run-to-run** stability of the headline RL operating point, the
reinforcement-learning stage was run three times with independent random seeds.
Each replicate retrains the on-target critic and the RL fine-tuning from the fixed
pre-trained base generator (`generator_base.pt`) and the frozen off-target
discriminator (`final_biomimetic_discriminator.pt`).

## How to reproduce

Download the checkpoints (see `checkpoints/download_weights.txt`), place
`generator_base.pt`, `final_biomimetic_discriminator.pt`, and `X_dnabert.npz` at the
repository root, then run the training script once per seed by setting the `SEED`
constant near the top of `train_reinforcement_loop_v2.py`:

```bash
# edit SEED = 42 (then 123, then 2024) in train_reinforcement_loop_v2.py
python train_reinforcement_loop_v2.py
```

Each run writes `rl_v2_metrics.json` with `pre_rl` and `post_rl` blocks.

## Results (post-RL operating point, 8 held-out validation batches)

| Seed | pre-RL f_phi | post-RL f_phi | post-RL f_theta | post-RL reward |
|-----:|-------------:|--------------:|----------------:|---------------:|
| 42   | 0.6967       | 0.9996        | 0.0012          | 0.9971         |
| 123  | 0.6720       | 0.9997        | 0.0015          | 0.9968         |
| 2024 | 0.4484       | 0.9950        | 0.0056          | 0.9838         |
| **mean ± SD** | — | **0.9981 ± 0.0027** | **0.0028 ± 0.0025** | **0.9926 ± 0.0076** |

Although the three runs started from markedly different pre-RL baselines
(0.4484–0.6967), all converged to a near-identical operating point, demonstrating
that the headline result is reproducible across seeds rather than an artefact of a
single run.

**Caveats.** (i) This replication varies the RL stage while holding the once-trained
base diffusion generator and off-target discriminator fixed; a fully end-to-end
replication (re-training those two components) is left to future work. (ii) The
cross-seed stability of `f_phi` concerns the *internal* critic and does not
contradict the reward-saturation analysis (manuscript Sec. 3.4.6): it shows only that
the saturated operating point is reached reproducibly, while on-target viability
rests on the independent external CRISPRon evaluation.
