# Implementation notes

Code: `src/model.py` (model), `src/train.py` (training + periodic evaluation),
`src/data.py`, `src/evaluate.py` (see `notes/setup.md`). Tests: `uv run pytest -q` (≈ 40 s).

## Faithful to the paper

| Element | Paper | Ours |
|---|---|---|
| Tokens | $(\hat R_t, s_t, a_t)$ interleaved, last $K$ steps → $3K$ tokens (§3) | same |
| Embeddings | linear per modality + learned **timestep** embedding added to the 3 tokens of a step, then LayerNorm (§3) | same |
| Backbone | GPT, causal masking (§3) | own minimal GPT-2-style block: pre-LayerNorm, causal self-attention, ReLU MLP, final LayerNorm |
| Prediction | $a_t$ from the hidden state of the $s_t$ token, MSE (§3, Alg. 1) | same, `tanh` output (actions in $[-1,1]$), loss masked on padding |
| Evaluation | condition on a target return, subtract each reward (Alg. 1) | same (`evaluate.py`) |
| Hyper-parameters (Table 9) | 3 layers, 1 head, dim 128, ReLU, batch 64, $K=20$, dropout 0.1, lr $10^{-4}$, wd $10^{-4}$, grad clip 0.25, target 3600 for Hopper | same defaults in `train.py` |

## Deviations (to mention in the report)

- **Backbone**: the official code uses HuggingFace GPT-2 (positional embeddings removed); we
  write the blocks ourselves (~40 lines) for readability. Same structure.
- **Warm-up**: Table 9 reads "linear warmup for first $10^5$ training steps" in our text
  extraction, which equals the whole training; the official code uses $10^4$. Our default is
  $10^4$; for short runs it must be scaled down (`--warmup`).
- **Training length**: paper $10^5$ steps (Appendix A.2.1); ≈ 2.5 h on an M1, so our runs are
  shorter (to be decided from a learning curve).
- **Data / environment**: Minari datasets on `Hopper-v5` instead of D4RL on `Hopper-v3`;
  returns not comparable with the paper's normalised scores.
- **RTG scale** 1000 and state normalisation by dataset mean/std: as in the official code, not
  stated in the paper.

## Sanity checks (tests/test_model.py)

- causality: changing $a_t$, or anything after step $t$, leaves the prediction of $a_t$ unchanged;
  changing $\hat R_t$ changes it;
- padding: random values in the left padding do not change predictions on real steps;
- fitting: 300 steps on 5 trajectories divide the loss by ~3.5 (0.21 → 0.06).

## Check run (3/12, M1, MPS)

`uv run python src/train.py --steps 3000 --warmup 500 --eval-every 1500 --eval-episodes 5 --targets 1800 3600`

| step | loss | target 1800 | target 3600 |
|---|---|---|---|
| 1500 | 0.125 | 1145 ± 302 | 1057 ± 313 |
| 3000 | 0.076 | 1207 ± 399 | 1286 ± 713 |

≈ 1.6 min per 1000 steps including evaluation. The policy learns to hop (a random policy
falls within ~80 steps) but is far from the dataset mean (2818) and does not yet react to the
target return: **3000 steps are not enough**. Next: one longer run (e.g. 20k steps, ~30 min)
to get the learning curve and fix the step budget.
