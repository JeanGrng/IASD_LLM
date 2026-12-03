# Journal

Shared state of the project. Read before working, update after each step (see `CLAUDE.md`).

## Team

| Name | GitHub | Working on |
|---|---|---|
| Jean | JeanGrng | setup |
| | | |
| | | |

## Status (3/12)

- [x] Group registered, paper n° 33 chosen
- [x] Repository set up
- [x] Python environment (`uv sync`) and Hopper datasets tested — `notes/setup.md`
- [ ] Everyone has read the paper
- [ ] Reading notes / critique (`notes/reading.md`)
- [ ] Experiment chosen (question, environment, dimension(s) varied, expected plot)
- [x] Shared data loading + evaluation loop (`src/data.py`, `src/evaluate.py`, tests pass)
- [x] Minimal Decision Transformer implemented and sanity-checked (`src/model.py`, `src/train.py`, `notes/implementation.md`)
- [ ] Experiment run, plots in `report/figures/`
- [ ] Report written (≤ 6 pages, AI usage section)
- [ ] Slides (10 min) + rehearsal
- [ ] Submitted before 14/12 23:59

## Decisions

_None yet. Record each one as: date — decision — why._

## Open questions

- Which environment and dataset for the experiment? Hopper (Minari) works locally; see `notes/setup.md`.
- How many training steps are enough on Hopper-medium? After 3k steps: ~1200-1300 return, not yet sensitive to the target (see `notes/implementation.md`). Paper uses 1e5 (≈ 2.5 h on an M1); local budget is ~10-20k. Colab for longer runs?
- What exactly must be submitted on 14/12, and how (email, Moodle)? To confirm with the instructors.

## AI usage

_For the mandatory report section: date — who — tool — what it was used for._

- 19/11 — Jean — AI assistant — summary of the project instructions, repository setup.
- 3/12 — Jean — AI assistant — team workflow files (`CLAUDE.md`, `JOURNAL.md`, `PROMPTS.md`).
- 3/12 — Jean — AI assistant — environment setup, dataset check and speed benchmark (`notes/setup.md`).
- 3/12 — Jean — AI assistant — shared data / evaluation code and tests (`src/data.py`, `src/evaluate.py`, `tests/`).
- 3/12 — Jean — AI assistant — model, training script, tests and check run (`src/model.py`, `src/train.py`, `notes/implementation.md`).

## Log

_Newest first. Date — who — what was done — result — next step._

- 3/12 — Jean — DT model + training script, 8 tests pass (causality, padding, fitting). Check run 3k steps on Hopper-medium: return ≈ 1200-1300 (dataset mean 2818), no reaction to target yet. Next: 20k-step run for the learning curve, then choose the experiment.

- 3/12 — Jean — `src/data.py` (Minari loading, RTG, K-windows, left padding) and `src/evaluate.py` (return-conditioned rollouts, CPU), 4 smoke tests pass. Interface in `notes/setup.md`. Next: `model.py` + `train.py` (prompt 3), then a learning curve on Hopper-medium.

- 3/12 — Jean — env set up with uv; Minari Hopper simple/medium/expert load fine (no medium-replay / medium-expert in Minari). Tiny DT: 90 ms/train step on M1 GPU, 2 ms/env step on CPU → paper's 1e5 steps ≈ 2.5 h/run locally. Next: learning curve on Hopper-medium to find a sufficient step budget.

- 3/12 — Jean — shared workflow files added; paper PDF and text in `papers/`. Next: everyone reads the paper.
- 19/11 — Jean — repository created with report skeleton.
