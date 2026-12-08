# Journal

Shared state of the project. Read before working, update after each step (see `CLAUDE.md`).

## Team

| Name | GitHub | Working on |
|---|---|---|
| Jean | JeanGrng | setup |
| | | |
| | | |

## Status (8/12)

- [x] Group registered, paper n° 33 chosen
- [x] Repository set up
- [x] Python environment (`uv sync`) and Hopper datasets tested — `notes/setup.md`
- [ ] Everyone has read the paper
- [ ] Reading notes / critique (`notes/reading.md`)
- [x] Experiment chosen (see Decisions; proposed by Jean, to confirm with the team)
- [x] Shared data loading + evaluation loop (`src/data.py`, `src/evaluate.py`, tests pass)
- [x] Minimal Decision Transformer implemented and sanity-checked (`src/model.py`, `src/train.py`, `notes/implementation.md`)
- [x] Baselines (BC, TD3+BC), experiment driver, evaluation and plot scripts (`src/baselines.py`, `src/run_experiment.py`, `src/eval_sweep.py`, `src/plot_results.py`, `src/make_videos.py`)
- [x] Experiment run, plots in `report/figures/`, analysis in `notes/results.md`
- [ ] Report written (≤ 6 pages, AI usage section)
- [ ] Slides (10 min) + rehearsal
- [ ] Submitted before 14/12 23:59

## Decisions

_Record each one as: date — decision — why._

- 8/12 — **Experiment (proposed by Jean, to confirm with the team)**: on Hopper, *does DT obey the
  requested return, and can anything beat the data?*
  - Data: `medium` (one policy, narrow returns) vs mix `simple + medium + expert` (wide returns).
  - Plot 1: return obtained vs return requested for DT, on both datasets, including targets above
    the best return in the data (our version of the paper's Fig. 4, §5.2).
  - Plot 2: on each dataset, data (mean / best), behaviour cloning, DT, and **TD3+BC** (offline
    Q-learning for continuous actions; Q-learning is the off-policy method of our RL course, and
    TD3+BC is a baseline missing from the paper, which uses CQL).
  - Why: DT is return-conditioned imitation; Q-learning has an explicit mechanism (Bellman
    backups) to improve on the data. 3 seeds per point.
- 8/12 — Budgets: DT 50k steps (≈ 30 min on an M1 GPU), BC 50k steps, TD3+BC **1M steps** (its
  standard budget; at 100k it was unstable on the mix and below BC). Reported number = mean over
  3 seeds of (mean over the last 3 checkpoints × 10 episodes), ± = std across seeds: a single DT
  checkpoint is too noisy to be reported alone.
- 8/12 — Plot 1 has a second panel, reward per step vs requested return: on the mix, DT obeys
  the target in speed but not in return (`notes/results.md`).
- 8/12 — Videos are kept local (`videos/`, ignored by git, 3.5 MB each).
- 8/12 — Stochastic environments (all the paper's environments are deterministic) stay a
  written critique, not an experiment: no time to generate our own noisy data.
- 8/12 — To do when models are trained: short videos of each agent playing (for us; maybe for
  the talk).

## Open questions

- DT is unstable from one checkpoint to the next (falls around step 400 or lasts 1000 steps) and is below BC. Ruled out: training length (100k steps), history (K = 1), a failure to fit the data. Cause not identified: do we report it as is?
- What exactly must be submitted on 14/12, and how (email, Moodle)? To confirm with the instructors.

## AI usage

_For the mandatory report section: date — who — tool — what it was used for._

- 19/11 — Jean — AI assistant — summary of the project instructions, repository setup.
- 3/12 — Jean — AI assistant — team workflow files (`CLAUDE.md`, `JOURNAL.md`, `PROMPTS.md`).
- 3/12 — Jean — AI assistant — environment setup, dataset check and speed benchmark (`notes/setup.md`).
- 3/12 — Jean — AI assistant — shared data / evaluation code and tests (`src/data.py`, `src/evaluate.py`, `tests/`).
- 3/12 — Jean — AI assistant — model, training script, tests and check run (`src/model.py`, `src/train.py`, `notes/implementation.md`).
- 3/12 — Jean — AI assistant — 20k-step learning curve and plot script (`src/plot_curve.py`).
- 8/12 — Jean — AI assistant — 100k-step and K = 1 check runs and their reading (`notes/results.md`).
- 8/12 — Jean — AI assistant — discussion of the experiment to run; code of the baselines, experiment driver, evaluation, plots and videos; launching the runs; first reading of the results (`notes/results.md`).

## Log

_Newest first. Date — who — what was done — result — next step._

- 8/12 — Jean — check runs: DT with context length K = 1 on medium (3 seeds, 50k steps): 2477 ± 192 vs 2919 ± 445 for K = 20, just as unstable. The history is not the cause of the instability; the cause is not identified (`notes/results.md`). Next: report and slides, written by the team.

- 8/12 — Jean — check run: DT on medium for 100k steps as in the paper (seed 0). The instability does not disappear: checkpoints still flip between 10/10 full episodes and falls until the end (last three: 3600, 3510, 2889; BC is at 3557). Details in `notes/results.md`. Next: the team decides whether to test context length K = 1; report and slides are written by the team.

- 8/12 — Jean — all runs done (3 seeds × 2 datasets × DT / BC / TD3+BC), figures in `report/figures/`, analysis in `notes/results.md`. On medium: BC 3557 ± 15, DT 2919 ± 445, TD3+BC 3582 ± 19 (data mean 2818, best 3909). On the mix: BC 3177 ± 39, DT 2293 ± 315, TD3+BC 3353 ± 212 (data mean 2557, best 4376). DT ignores the target on medium; on the mix a higher target makes it run faster but fall earlier, so the return peaks at target 2000 and nothing extrapolates beyond the data. Next: the team reads `notes/results.md`, then report and slides.

- 8/12 — Jean — experiment defined (see Decisions). BC and TD3+BC baselines coded and tested (10 tests pass).

- 3/12 — Jean — 20k-step run on Hopper-medium: return ≈ 2700-2850 at the end (dataset mean 2818), very noisy between checkpoints (1263 at 16k); targets 1800 and 3600 give the same return (medium data has little return diversity; paper's Fig. 4 uses medium-replay). Next: read the paper, then choose the experiment.

- 3/12 — Jean — DT model + training script, 8 tests pass (causality, padding, fitting). Check run 3k steps on Hopper-medium: return ≈ 1200-1300 (dataset mean 2818), no reaction to target yet. Next: 20k-step run for the learning curve, then choose the experiment.

- 3/12 — Jean — `src/data.py` (Minari loading, RTG, K-windows, left padding) and `src/evaluate.py` (return-conditioned rollouts, CPU), 4 smoke tests pass. Interface in `notes/setup.md`. Next: `model.py` + `train.py` (prompt 3), then a learning curve on Hopper-medium.

- 3/12 — Jean — env set up with uv; Minari Hopper simple/medium/expert load fine (no medium-replay / medium-expert in Minari). Tiny DT: 90 ms/train step on M1 GPU, 2 ms/env step on CPU → paper's 1e5 steps ≈ 2.5 h/run locally. Next: learning curve on Hopper-medium to find a sufficient step budget.

- 3/12 — Jean — shared workflow files added; paper PDF and text in `papers/`. Next: everyone reads the paper.
- 19/11 — Jean — repository created with report skeleton.
