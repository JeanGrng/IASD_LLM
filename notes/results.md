# Results of the experiment (8/12)

Question: on Hopper, **does the Decision Transformer obey the requested return, and can anything
beat the data?** Everything below is produced by `src/run_experiment.py`, `src/eval_sweep.py`
and `src/plot_results.py`; the numbers are in `results/summary.json` (not committed, regenerate
with `plot_results.py`).

## Protocol

- Environment: Hopper-v5 (Gymnasium / MuJoCo), deterministic dynamics.
- Data (Minari): `medium` (one policy, 1327 episodes, mean return 2818, best 3909) and `mix` =
  `simple + medium + expert` (4365 episodes, mean 2557, best 4376).
- Methods: Decision Transformer (paper's hyper-parameters, 50k gradient steps, warm-up 5k),
  behaviour cloning (MLP 256-256, 50k steps), TD3+BC (hyper-parameters of its paper, 1M steps).
- 3 seeds per method and dataset. A checkpoint is evaluated on 10 episodes, with the same 10
  environment seeds for every model.
- Every number is the mean over seeds of (mean over the **last 3 checkpoints** × 10 episodes);
  ± is the standard deviation **across seeds**.
- DT is evaluated with the paper's target (3600) for the comparison, and with targets from 500 to
  6000 for the conditioning plot.

## Plot 1: does DT obey the requested return? (`report/figures/conditioning.pdf`)

| target | medium: return | medium: reward/step | mix: return | mix: reward/step | mix: full episodes |
|---|---|---|---|---|---|
| 500 | 2995 ± 382 | 3.62 | 1522 ± 685 | 3.29 | 24 % |
| 1000 | 3071 ± 331 | 3.62 | 2423 ± 158 | 3.21 | 64 % |
| 1500 | 3027 ± 321 | 3.62 | 2684 ± 315 | 3.20 | 77 % |
| 2000 | 2996 ± 345 | 3.63 | 2919 ± 212 | 3.36 | 76 % |
| 2500 | 2962 ± 368 | 3.64 | 2583 ± 376 | 3.56 | 59 % |
| 3000 | 2966 ± 398 | 3.64 | 2457 ± 569 | 3.74 | 47 % |
| 3600 | 2919 ± 445 | 3.65 | 2293 ± 315 | 3.75 | 43 % |
| 4000 | 2924 ± 435 | 3.64 | 2091 ± 283 | 3.81 | 32 % |
| 5000 | 2887 ± 456 | 3.65 | 1958 ± 268 | 3.90 | 24 % |
| 6000 | 2971 ± 405 | 3.65 | 1964 ± 76 | 3.89 | 28 % |

"Reward/step" is the return divided by the episode length, i.e. roughly the forward speed.
"Full episodes" is the fraction of episodes that reach 1000 steps without falling. For
reference, the reward per step of the data is 3.23 (`simple`), 3.74 (`medium`), 4.19 (`expert`).

Reading:

1. **On `medium`, the target is ignored**: same return and same speed from 500 to 6000. The
   data come from one policy, so the return-to-go carries almost no information about which
   action to take. The paper's Figure 4 (§5.2) uses medium-replay data, which have varied returns.
2. **On `mix`, DT obeys in speed but not in return.** Asking for more makes the agent run
   faster, monotonically, from the pace of the `simple` data (3.2) to slightly above the pace of
   the `medium` data (3.9). But the faster it runs, the earlier it falls (77 % of full episodes
   at target 1500, 24 % at 5000), so the return rises up to target 2000 and then *decreases*.
   The return is a long-horizon quantity: DT has learned what a high-return behaviour looks like
   locally, not how to sustain it for 1000 steps.
3. **Asking for more than the best episode of the data does not extrapolate**: targets 5000 and
   6000 give ≈ 2000 on `mix`, well below the best episode (4376) and below behaviour cloning.
4. At target 500 on `mix`, the agent falls early (24 % of full episodes): the only way to get a
   low return in the data is a short episode.

## Plot 2: can anything beat the data? (`report/figures/comparison.pdf`)

| data | data mean | data best | BC | DT (target 3600) | TD3+BC |
|---|---|---|---|---|---|
| medium | 2818 | 3909 | 3557 ± 15 | 2919 ± 445 | 3582 ± 19 |
| mix | 2557 | 4376 | 3177 ± 39 | 2293 ± 315 | 3353 ± 212 |

Reading:

1. **Nobody beats the best episode of the data**, and nobody reaches the mean of the `expert`
   data (3858) when trained on `mix`.
2. **Behaviour cloning beats the mean of its data** on both datasets. The data policies are
   stochastic and often fall (48 % of `medium` episodes); the clone plays their mean action,
   without the noise, and does not fall (all episodes last 1000 steps on `medium`).
3. **TD3+BC does not separate from behaviour cloning**: equal on `medium`, +176 on `mix` with a
   standard deviation of 212 across seeds. The Bellman backups give no clear gain here.
4. **DT is the worst and the least stable method**, on both datasets. On `mix` its best target
   (2000) gives 2919 ± 212, still below BC.

## The instability of DT (`report/figures/curves.pdf`)

The return of a DT checkpoint is bimodal: either the 10 episodes last 1000 steps (≈ 3550 on
`medium`), or they all fall around step 350-450. It flips from one checkpoint to the next, with
no trend between 5k and 50k steps (e.g. `dt_medium_s0`: 3450, 1394, 3602, 2730, 1437, 3301 for
the last six checkpoints). BC and TD3+BC are stable on `medium`.

What we checked:

- The 10 evaluation episodes of a checkpoint are almost identical: the dynamics are
  deterministic and the initial state noise is tiny, so "10 episodes" is close to one sample.
  The variance is between checkpoints and seeds, hence the averaging over 3 checkpoints × 3 seeds.
- When a checkpoint falls, it falls at the same step whatever the target (500 to 6000): the fall
  is not caused by the return conditioning.
- The falls happen where the data fall: in `medium`, 581 of the 641 falls are between steps 300
  and 600.
- DT fits the data *better* than BC: action mean squared error on the data 0.046 (DT) vs 0.055
  (BC) on `medium`, 0.053 vs 0.064 on `mix`. So the model trains correctly; the problem appears
  in closed loop.

Our first hypothesis was that DT fails because it conditions on its own past actions (noisy in
the data, noise-free at test time). The check with context length 1 below refutes it. The paper
trains for 1e5 steps on D4RL data; we train on Minari data, so our numbers are not comparable
with its Table 2.

## Check: 100k steps, as in the paper (one seed)

Is the instability due to our shorter training? One run on `medium`, seed 0, 1e5 gradient steps,
warm-up 1e4 (official code), evaluated every 5k steps with target 3600
(`uv run python src/train.py --name long_dt_medium_s0 --steps 100000 --warmup 10000 --eval-every 5000`).

| steps (k) | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| return | 1690 | 2248 | 2624 | 2350 | 3606 | 1587 | 3553 | 3091 | 1401 | 2767 |
| full episodes / 10 | 0 | 4 | 5 | 4 | 10 | 0 | 10 | 7 | 0 | 5 |

| steps (k) | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| return | 1620 | 3533 | 3293 | 2022 | 3625 | 2776 | 3126 | 3600 | 3510 | 2889 |
| full episodes / 10 | 0 | 10 | 8 | 1 | 8 | 5 | 7 | 10 | 10 | 5 |

Reading: **training longer does not remove the instability.** The mean over the checkpoints
goes from 2492 (5k-50k) to 2999 (55k-100k), and the last three checkpoints give 3333 (2489 for
the 50k run of the same seed), so there is some improvement, but checkpoints still flip
between "all episodes last 1000 steps" and "half of them fall" up to the end, and the run stays
below BC (3557 ± 15). One seed only: the improvement is an indication, not a result.

## Check: context length K = 1 (three seeds)

Is the history the cause? Same protocol as the main DT runs on `medium` (50k steps, warm-up 5k,
target 3600), but with K = 1: the model sees only the current return-to-go, state and timestep
(`uv run python src/train.py --name dtK1_medium_s0 --K 1 --steps 50000 --warmup 5000 --eval-every 5000`).

Return of the last six checkpoints (number of full episodes out of 10 in brackets):

| seed | K | 25k | 30k | 35k | 40k | 45k | 50k |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 2747 (5) | 3512 (10) | 2303 (3) | 2634 (1) | 1113 (0) | 3325 (9) |
| 1 | 1 | 1887 (0) | 2002 (2) | 3469 (10) | 2670 (1) | 1974 (3) | 2335 (3) |
| 2 | 1 | 2615 (3) | 2125 (4) | 1783 (0) | 2662 (2) | 2116 (2) | 3468 (9) |
| 0 | 20 | 3450 (9) | 1394 (0) | 3602 (10) | 2730 (5) | 1437 (0) | 3301 (8) |
| 1 | 20 | 3553 (10) | 1537 (0) | 3570 (10) | 3558 (10) | 3531 (10) | 3507 (10) |
| 2 | 20 | 3544 (10) | 3550 (10) | 1661 (0) | 3597 (10) | 2740 (5) | 1867 (0) |

With the protocol of the main experiment (last 3 checkpoints, 3 seeds): **K = 1 gives
2477 ± 192, K = 20 gives 2919 ± 445** (BC: 3557 ± 15).

Reading: **the history is not the cause.** Without any history the model is just as unstable,
and slightly worse, which goes in the direction of the paper's §5.3 (context helps). So the
instability is neither a matter of training length nor of context. What still differs from BC:
the return-to-go and timestep inputs, the architecture, and the optimisation (batch 64, dropout,
weight decay, gradient clipping). We did not separate these: **the cause is not identified.**

## Videos (local only, not committed: `videos/`)

Made with `src/make_videos.py`, all agents start from the same initial state.

- `medium_methods.mp4`: BC, DT at two consecutive checkpoints (one falls, one does not), TD3+BC.
- `mix_dt_targets.mp4`: the same DT with targets 500, 1500, 3600, 6000.
- `mix_methods.mp4`: BC, DT (target 3600), TD3+BC trained on `mix`.
