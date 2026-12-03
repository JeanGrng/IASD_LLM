"""Learning curve of one or several runs: evaluation return vs training step, one line per target.

    uv run python src/plot_curve.py results/curve_hopper_medium_s0 [more run dirs] --out notes/figures/curve.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from data import load_trajectories


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    fig, (ax_r, ax_l) = plt.subplots(1, 2, figsize=(10, 3.8))
    for run in args.runs:
        recs = [json.loads(line) for line in open(os.path.join(run, "log.jsonl"))]
        cfg = json.load(open(os.path.join(run, "config.json")))
        steps = np.array([r["step"] for r in recs])
        for k, tgt in enumerate(cfg["targets"]):
            mean = np.array([r["evals"][k]["mean"] for r in recs])
            std = np.array([r["evals"][k]["std"] for r in recs])
            line, = ax_r.plot(steps, mean, marker="o", label=f"{cfg['name']}, target {tgt:.0f}")
            ax_r.fill_between(steps, mean - std, mean + std, color=line.get_color(), alpha=0.15)
            ax_r.axhline(tgt, color=line.get_color(), ls=":", lw=1)
        ax_l.plot(steps, [r["loss"] for r in recs], marker="o", label=cfg["name"])

    rets = np.array([t.ret for t in load_trajectories(cfg["datasets"])])
    ax_r.axhline(rets.mean(), color="grey", ls="--", lw=1, label=f"dataset mean ({rets.mean():.0f})")
    ax_r.set(xlabel="training step", ylabel="evaluation return (mean ± std)", title="Return")
    ax_l.set(xlabel="training step", ylabel="action MSE", title="Training loss", yscale="log")
    ax_r.legend(fontsize=7)
    ax_l.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
