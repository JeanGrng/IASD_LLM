"""Evaluate every checkpoint of the experiment and store the returns in results/eval.jsonl.

    uv run python src/eval_sweep.py            # everything that is not evaluated yet
    uv run python src/eval_sweep.py --workers 6

Protocol (identical for all methods): 10 episodes per checkpoint, same environment seeds
(10000..10009) for every model.
- every checkpoint of every run is evaluated once (DT with the paper's target, 3600): learning curves;
- the last three checkpoints of each DT run are evaluated for a range of target returns.
Safe to interrupt and relaunch: (checkpoint, target) pairs already in the file are skipped.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re

import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "eval.jsonl")
ENV_ID = "Hopper-v5"
PAPER_TARGET = 3600.0                      # Table 9 of the paper
TARGETS = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 4500.0, 5000.0, 6000.0]
N_LAST = 3
EPISODES = 10
EVAL_SEED = 10_000


def load_policy(path):
    """Rebuild (policy, eval spec) from a checkpoint written by train.py or baselines.py."""
    from baselines import Actor, make_policy as mlp_policy
    from data import EvalSpec
    from model import DecisionTransformer, make_policy as dt_policy
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a, sd, ad = ck["args"], len(ck["state_mean"]), ck["act_dim"]
    if ck["algo"] == "dt":
        net = DecisionTransformer(sd, ad, K=a["K"], h=a["embed"], n_layer=a["layers"], n_head=a["heads"], dropout=a["dropout"])
        net.load_state_dict(ck["model"]); net.eval()
        return dt_policy(net), EvalSpec(ck["state_mean"], ck["state_std"], ad, K=a["K"], rtg_scale=a["rtg_scale"])
    net = Actor(sd, ad)
    net.load_state_dict(ck["model"]); net.eval()
    return mlp_policy(net), EvalSpec(ck["state_mean"], ck["state_std"], ad, K=1)


def work(job):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from evaluate import evaluate
    torch.set_num_threads(1)
    policy, spec = load_policy(job["path"])
    e = evaluate(policy, ENV_ID, spec, job["target"], n_episodes=EPISODES, seed=EVAL_SEED)
    return {k: job[k] for k in ("run", "algo", "data", "seed", "step", "target")} | dict(returns=e["returns"], lengths=e["lengths"])


def list_jobs():
    ckpts = {}
    for path in glob.glob(os.path.join(ROOT, "checkpoints", "*_step*.pt")):
        m = re.fullmatch(r"((dt|bc|td3bc)_(\w+)_s(\d+))_step(\d+)\.pt", os.path.basename(path))
        if m:
            ckpts.setdefault(m.group(1), []).append(dict(path=path, run=m.group(1), algo=m.group(2), data=m.group(3),
                                                         seed=int(m.group(4)), step=int(m.group(5))))
    jobs = []
    from run_experiment import BUDGET
    for run, cks in ckpts.items():
        cks.sort(key=lambda c: c["step"])
        if cks[-1]["step"] != BUDGET[cks[-1]["algo"]][0]:
            continue  # run still training: wait for its final checkpoint
        for i, c in enumerate(cks):
            targets = {PAPER_TARGET if c["algo"] == "dt" else 0.0}
            if c["algo"] == "dt" and i >= len(cks) - N_LAST:
                targets |= set(TARGETS)
            jobs += [c | dict(target=t) for t in sorted(targets)]
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    done = set()
    if os.path.exists(OUT):
        done = {(r["run"], r["step"], r["target"]) for r in map(json.loads, open(OUT))}
    jobs = [j for j in list_jobs() if (j["run"], j["step"], j["target"]) not in done]
    print(f"{len(jobs)} evaluations to run ({len(done)} already done)", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, open(OUT, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(work, jobs), 1):
            f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
