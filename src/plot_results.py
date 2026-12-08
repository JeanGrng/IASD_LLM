"""Figures of the experiment, from results/eval.jsonl (written by eval_sweep.py).

    uv run python src/plot_results.py

Writes in report/figures/:
- conditioning.pdf  return obtained by DT vs return requested, on both datasets, and the
                    speed (reward per step) of the same episodes;
- comparison.pdf    data / BC / DT / TD3+BC on both datasets;
- curves.pdf        return vs training step for every method (learning curves);
and results/summary.json with the numbers.

Every point = mean over seeds of (mean over the last 3 checkpoints x 10 episodes);
error bars / bands = standard deviation across seeds.
"""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_trajectories
from eval_sweep import N_LAST, OUT, PAPER_TARGET, ROOT
from run_experiment import BUDGET, DATASETS

FIG = os.path.join(ROOT, "report", "figures")
DATA_LABEL = {"medium": "medium (one policy)", "mix": "simple + medium + expert"}
ALGO_LABEL = {"bc": "Behaviour cloning", "dt": f"Decision Transformer (target {PAPER_TARGET:.0f})", "td3bc": "TD3+BC"}
COLOR = {"bc": "#7f7f7f", "dt": "#1f77b4", "td3bc": "#d62728", "medium": "#1f77b4", "mix": "#ff7f0e"}


def last_steps(algo):
    steps, every = BUDGET[algo]
    return {steps - i * every for i in range(N_LAST)}


def seed_means(recs, algo, data, target):
    """One number per seed: mean return over the last checkpoints and their episodes."""
    per_seed = defaultdict(list)
    for r in recs:
        if (r["algo"], r["data"], r["target"]) == (algo, data, target) and r["step"] in last_steps(algo):
            per_seed[r["seed"]] += r["returns"]
    return np.array([np.mean(v) for _, v in sorted(per_seed.items())])


def seed_stats(recs, data, target):
    """Per seed, for DT on the last checkpoints: (mean return, reward per step, fraction of full episodes)."""
    per_seed = defaultdict(lambda: ([], []))
    for r in recs:
        if (r["algo"], r["data"], r["target"]) == ("dt", data, target) and r["step"] in last_steps("dt"):
            per_seed[r["seed"]][0].extend(r["returns"]); per_seed[r["seed"]][1].extend(r["lengths"])
    out = [(np.mean(R), np.sum(R) / np.sum(L), np.mean(np.array(L) >= 1000)) for _, (R, L) in sorted(per_seed.items())]
    return np.array(out).reshape(-1, 3)


def main():
    recs = [json.loads(line) for line in open(OUT)]
    os.makedirs(FIG, exist_ok=True)
    stats = {}
    for d, ids in DATASETS.items():
        rets = np.array([t.ret for t in load_trajectories(ids)])
        stats[d] = dict(mean=float(rets.mean()), max=float(rets.max()), min=float(rets.min()), episodes=len(rets))
    summary = dict(datasets=stats, comparison={}, conditioning={})

    # 1. return obtained vs return requested, and speed of the agent
    targets = sorted({r["target"] for r in recs if r["algo"] == "dt"})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.7))
    ax.plot([0, max(targets)], [0, max(targets)], color="k", ls=":", lw=1, label="obtained = requested")
    for d in DATASETS:
        pts = [(t, seed_stats(recs, d, t)) for t in targets]
        pts = [(t, m) for t, m in pts if len(m)]
        if not pts:
            continue
        x = np.array([t for t, _ in pts])
        mean, std = np.array([m.mean(0) for _, m in pts]), np.array([m.std(0) for _, m in pts])
        for a, k in ((ax, 0), (ax2, 1)):
            a.plot(x, mean[:, k], marker="o", ms=4, color=COLOR[d], label=f"DT trained on {DATA_LABEL[d]}")
            a.fill_between(x, mean[:, k] - std[:, k], mean[:, k] + std[:, k], color=COLOR[d], alpha=0.2)
        ax.axvline(stats[d]["max"], color=COLOR[d], ls="--", lw=1)
        ax.text(stats[d]["max"], 150 if d == "medium" else 450, " best in data", color=COLOR[d], fontsize=7, rotation=90, va="bottom", ha="right")
        summary["conditioning"][d] = {f"{t:.0f}": dict(mean=float(m[:, 0].mean()), std=float(m[:, 0].std()), reward_per_step=float(m[:, 1].mean()),
                                                       reward_per_step_std=float(m[:, 1].std()), full_episodes=float(m[:, 2].mean()), seeds=len(m)) for t, m in pts}
    for name in ("simple", "medium", "expert"):   # speed of the three policies that produced the data
        tr = load_trajectories(f"mujoco/hopper/{name}-v0")
        rate = sum(t.ret for t in tr) / sum(len(t) for t in tr)
        summary["datasets"][name + "_reward_per_step"] = float(rate)
        ax2.axhline(rate, color="grey", ls="--", lw=1)
        ax2.text(max(targets) + 150, rate, f" {name} data", fontsize=7, va="bottom", ha="right", color="grey")
    ax.set(xlabel="requested return (target)", ylabel="obtained return", xlim=(0, max(targets) + 200), ylim=(0, 4800), title="Return of the episode")
    ax2.set(xlabel="requested return (target)", ylabel="reward per step", xlim=(0, max(targets) + 200), title="Speed of the agent")
    ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.3); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "conditioning.pdf")); fig.savefig(os.path.join(FIG, "conditioning.png"), dpi=160)

    # 2. comparison of the methods
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    algos, width = ["bc", "dt", "td3bc"], 0.2
    for j, d in enumerate(DATASETS):
        ax.bar(j - 1.5 * width, stats[d]["mean"], width, color="#d9d9d9", edgecolor="k", lw=0.5, label="data (mean episode)" if j == 0 else None)
        ax.plot([j - 2.2 * width, j + 2.2 * width], [stats[d]["max"]] * 2, color="k", ls="--", lw=1, label="data (best episode)" if j == 0 else None)
        summary["comparison"][d] = {}
        for i, a in enumerate(algos):
            m = seed_means(recs, a, d, PAPER_TARGET if a == "dt" else 0.0)
            if not len(m):
                continue
            ax.bar(j + (i - 0.5) * width, m.mean(), width, yerr=m.std(), capsize=3, color=COLOR[a], label=ALGO_LABEL[a] if j == 0 else None)
            ax.scatter([j + (i - 0.5) * width] * len(m), m, color="k", s=8, zorder=3)
            summary["comparison"][d][a] = dict(mean=float(m.mean()), std=float(m.std()), per_seed=m.tolist())
    ax.set_xticks(range(len(DATASETS)), [DATA_LABEL[d] for d in DATASETS])
    ax.set(ylabel="return (Hopper)", ylim=(0, 5600)); ax.legend(fontsize=7, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "comparison.pdf")); fig.savefig(os.path.join(FIG, "comparison.png"), dpi=160)

    # 3. learning curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, d in zip(axes, DATASETS):
        for a in algos:
            tgt = PAPER_TARGET if a == "dt" else 0.0
            by = defaultdict(lambda: defaultdict(list))
            for r in recs:
                if (r["algo"], r["data"], r["target"]) == (a, d, tgt):
                    by[r["step"]][r["seed"]] += r["returns"]
            if not by:
                continue
            steps = sorted(by)
            per = [np.array([np.mean(v) for v in by[s].values()]) for s in steps]
            frac = np.array(steps) / BUDGET[a][0]
            mean, std = np.array([p.mean() for p in per]), np.array([p.std() for p in per])
            ax.plot(frac, mean, marker="o", ms=3, color=COLOR[a], label=f"{ALGO_LABEL[a]} ({BUDGET[a][0] // 1000}k steps)")
            ax.fill_between(frac, mean - std, mean + std, color=COLOR[a], alpha=0.15)
        ax.axhline(stats[d]["mean"], color="grey", ls="--", lw=1); ax.axhline(stats[d]["max"], color="k", ls="--", lw=1)
        ax.set(title=DATA_LABEL[d], xlabel="fraction of the training budget"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("return (10 episodes, mean over seeds)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "curves.pdf")); fig.savefig(os.path.join(FIG, "curves.png"), dpi=160)

    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["comparison"], indent=1))


if __name__ == "__main__":
    main()
