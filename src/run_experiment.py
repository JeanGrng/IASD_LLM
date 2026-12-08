"""Run every training of the experiment, one after the other. Safe to interrupt and relaunch:
a run whose final checkpoint exists is skipped.

    uv run python src/run_experiment.py --group baselines   # BC and TD3+BC, CPU (TD3+BC: 1M steps, ~45 min per run)
    uv run python src/run_experiment.py --group dt          # Decision Transformer, GPU, ~35 min per run

Experiment (see JOURNAL.md, Decisions): Hopper, two datasets x three methods x three seeds.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = "mujoco/hopper/"
DATASETS = {"medium": [H + "medium-v0"],
            "mix": [H + "simple-v0", H + "medium-v0", H + "expert-v0"]}
SEEDS = [0, 1, 2]
# steps, and the steps at which a checkpoint is saved (the last three are averaged in the results)
BUDGET = {"dt": (50_000, 5_000), "td3bc": (1_000_000, 100_000), "bc": (50_000, 5_000)}


def run_name(algo, data, seed):
    return f"{algo}_{data}_s{seed}"


def command(algo, data, seed):
    steps, every = BUDGET[algo]
    save_at = [str(s) for s in range(every, steps, every)]
    common = ["--datasets", *DATASETS[data], "--name", run_name(algo, data, seed), "--seed", str(seed),
              "--steps", str(steps), "--eval-every", "0", "--save-at", *save_at]
    if algo == "dt":
        return [sys.executable, os.path.join(ROOT, "src", "train.py"), "--warmup", str(steps // 10), *common]
    return [sys.executable, os.path.join(ROOT, "src", "baselines.py"), "--algo", algo, *common]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["baselines", "dt"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="to run seeds in separate processes")
    args = p.parse_args()
    algos = ["dt"] if args.group == "dt" else ["bc", "td3bc"]
    # seed 0 of everything first, so that partial results arrive early
    for seed in args.seeds:
        for data in DATASETS:
            for algo in algos:
                final = os.path.join(ROOT, "checkpoints", f"{run_name(algo, data, seed)}_step{BUDGET[algo][0]}.pt")
                if os.path.exists(final):
                    print("skip", run_name(algo, data, seed), flush=True)
                    continue
                subprocess.run(command(algo, data, seed), check=True)


if __name__ == "__main__":
    main()
