# Decision Transformer: IASD LLM project

This file is read automatically by every teammate's assistant session. Read it fully, then
read `JOURNAL.md` before doing anything.

## The project

M2 IASD 2026-2027 (Dauphine – PSL), LLM course (Alexandre Allauzen, Paul Caillon). It counts for 40 % of
the course grade. The team (3-4 students) chose **paper n° 33: *Decision Transformer:
Reinforcement Learning via Sequence Modeling*** (Chen et al., NeurIPS 2021, arXiv 2106.01345).
- Paper: `papers/decision-transformer.pdf`, plain text in `papers/dt.txt` (grep it, cite sections).
- Official code: https://github.com/kzl/decision-transformer (reference, do not copy wholesale).

### Deliverables (official instructions)

- **Implement at least one algorithm of the paper** (here: the Decision Transformer) and run
  **a small experiment** that varies one or two dimensions and produces **one or two plots**.
  Large-scale experiments are explicitly *not* expected.
- **10-minute talk**: the paper, our analysis, our implementation, our findings. `slides/`
- **Report, 6 pages max** (shorter is fine), `report/main.tex`, with a **mandatory section
  disclosing the use of AI assistants**.
- Graded on: clarity of explanation, the reasoning behind experimental choices, insights from
  the paper, critical analysis, solid implementation. **Not** on raw performance.
- Guiding questions for the critique: did we like it, what did we learn and why it matters,
  does it generalise beyond the task, is the experimental setup satisfying (missing
  experiments or baselines?), is it well motivated, are we convinced, is it well written.

### Deadlines

- **14/12/2026, 23:59**: all deliverables (report, slides, code).
- **16/12/2026, 14:15**: talk in the amphitheatre.

## How we work (several people, several assistant sessions)

1. **Start of session**: `git pull --rebase`, then read `JOURNAL.md` (status, decisions, who
   does what, open questions). Do not redo or contradict a recorded decision without saying so
   to the human you work with.
2. **During**: stay within the task you were given. Small, focused changes.
3. **After each meaningful step** (a file written, an experiment run, a decision taken):
   - add a dated entry to the log in `JOURNAL.md` (who, what, result, what is next);
   - update the "Status" and "Decisions" sections if they changed;
   - log AI assistant usage in the "AI usage" section (needed for the mandatory report section);
   - commit and push (`git pull --rebase && git push`). If you made a new prompt worth
     reusing, add it to `PROMPTS.md`.
4. **Conflicts**: never force-push, never rewrite pushed history. On a conflict in
   `JOURNAL.md`, keep both entries.

### Commit rules

- **No mention of the assistant in commits**: no `Co-Authored-By` line, no "Generated with"
  footer, nothing naming the tool. Plain, short messages in English (`Add DT training loop`).
- Never commit datasets, checkpoints or large outputs (see `.gitignore`). Commit the final
  plots used in the report (`report/figures/`).

### Conventions

- Conversation with the human: in their language. **Code, comments, report, slides: English.**
- Code in `src/`, Python + PyTorch. Every script runnable from the repo root, seeds fixed,
  hyper-parameters in one place, results written to `results/` (ignored) and final plots to
  `report/figures/`.
- Keep runs small: the experiment must train in minutes on a laptop CPU/GPU or on Colab. Before
  anything heavy, ask the human where it should run.
- Report and slides tell **one clear research story**: one question, one experiment that
  answers it, an honest reading of the result. Not a pile of methods.
