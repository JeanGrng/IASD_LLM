# Ready-to-use prompts

Each prompt is meant to be pasted into a fresh assistant session opened **at the root of this
repository**. The assistant then reads `CLAUDE.md` automatically, and every prompt tells it to
read `JOURNAL.md`, so no other context is needed. Run them roughly in order; check
`JOURNAL.md` first to see which are already done. Add new prompts at the end when useful.

---

## 1. Reading notes and critique

> Read `JOURNAL.md`, then the paper (`papers/dt.txt`, PDF in `papers/`). Write
> `notes/reading.md` in English, for teammates who have read the paper once: (a) the problem
> and why it matters; (b) the method precisely: tokens (return-to-go, state, action), timestep
> embedding, causal GPT, loss, how evaluation conditions on a target return; (c) the main
> experiments and claims, with section/table references; (d) a critical analysis following the
> guiding questions in `CLAUDE.md`: missing baselines or experiments, what convinces us and what
> does not, what generalises. Cite sections of the paper for every claim. Then update
> `JOURNAL.md` and commit.

## 2. Choosing the experiment

> Read `JOURNAL.md` and `notes/reading.md`. Propose 3 small experiments for our project, each
> answering one clear question raised by the paper (e.g. how performance depends on the
> conditioning return-to-go, on context length K, on dataset quality, or a comparison with
> behaviour cloning). For each: the question, environment and dataset (must train in minutes on
> a laptop or Colab, give the install command), the one or two dimensions varied, the plot we
> would show, the expected result and what would surprise us, cost in compute. Write it to
> `notes/experiment_options.md`, recommend one, and ask me to decide. Record the decision in
> `JOURNAL.md` and commit only once I have decided.

## 3. Minimal implementation

> Read `JOURNAL.md` (the chosen experiment is under "Decisions") and `notes/setup.md`.
> Data loading and evaluation already exist (`src/data.py`, `src/evaluate.py`): reuse their
> batch format. Implement a minimal, readable Decision Transformer in `src/model.py` and a
> training script `src/train.py` (PyTorch): embeddings for return / state / action plus
> timestep embedding, causal transformer, action prediction loss (masked on padding), and a
> `policy` function usable by `evaluate.py`. Compare design choices with the paper (cite sections) and
> list any deviation in `notes/implementation.md`. Add a quick sanity check (overfit a tiny
> dataset, check shapes and causal masking). Keep runs small. Update `JOURNAL.md`, commit.

## 4. Running the experiment and plots

> Read `JOURNAL.md` and `notes/implementation.md`. Write the script that runs the chosen
> experiment over its dimension(s) with several seeds, saves raw results to `results/` and the
> final plot(s) to `report/figures/` (readable axes, error bars over seeds). Run a tiny version
> first to check it works, then tell me the command and expected duration for the full run
> before launching it. Summarise the results honestly in `JOURNAL.md`, commit.

## 5. Report

> Read `JOURNAL.md`, `notes/`, and the figures in `report/figures/`. Draft `report/main.tex`
> (≤ 6 pages, English): introduction, the method, our implementation, the experiment (question,
> setup, plot, reading of the result), critical analysis of the paper, conclusion, and the
> mandatory "Use of AI assistants" section built from the "AI usage" log in `JOURNAL.md`. One
> clear story, no padding. Compile it and tell me the page count. Update `JOURNAL.md`, commit.

## 6. Slides

> Read `JOURNAL.md` and `report/main.tex`. Prepare a 10-minute talk in `slides/` (about 8-10
> slides, English): motivation, the method in one figure, our experiment and its plot, critique,
> take-aways. Write speaker notes with timing per slide. Update `JOURNAL.md`, commit.
