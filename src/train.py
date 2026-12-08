"""Train a Decision Transformer on offline Minari data, evaluating periodically.

Example (from the repo root):
    uv run python src/train.py --datasets mujoco/hopper/medium-v0 --steps 20000 --name hopper_medium_s0

Defaults = paper's gym setup (Appendix A.2.1, Table 9). Writes:
    results/<name>/config.json, results/<name>/log.jsonl (one line per evaluation),
    checkpoints/<name>.pt
Training runs on --device (mps / cuda / cpu); evaluation always on CPU (much faster per env step).
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from data import TrajectoryDataset, env_id_of, load_trajectories
from evaluate import evaluate
from model import DecisionTransformer, make_policy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["mujoco/hopper/medium-v0"])
    p.add_argument("--name", default=None, help="run name (default: derived from args)")
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.25)
    p.add_argument("--warmup", type=int, default=10_000)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--rtg-scale", type=float, default=1000.0)
    p.add_argument("--targets", type=float, nargs="+", default=[3600.0],
                   help="target returns used at evaluation (paper: 3600 for Hopper)")
    p.add_argument("--eval-every", type=int, default=5000, help="0 = no evaluation during training")
    p.add_argument("--save-at", type=int, nargs="*", default=[], help="extra steps at which to save a checkpoint")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=default_device())
    return p.parse_args(argv)


def masked_mse(pred, target, mask):
    """Mean squared error over real (non-padded) steps only."""
    se = ((pred - target) ** 2).mean(-1)
    return (se * mask).sum() / mask.sum()


def main(argv=None):
    args = parse_args(argv)
    name = args.name or f"{args.datasets[0].split('/')[1]}_{'+'.join(d.split('/')[2] for d in args.datasets)}_K{args.K}_s{args.seed}"
    out_dir = os.path.join(ROOT, "results", name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"name": name}, f, indent=2)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ds = TrajectoryDataset(load_trajectories(args.datasets), K=args.K, rtg_scale=args.rtg_scale, seed=args.seed)
    env_id = env_id_of(args.datasets[0])
    print(f"{name}: {len(ds.trajs)} trajectories, returns {ds.returns.mean():.0f} ± {ds.returns.std():.0f}, env {env_id}, device {args.device}")

    model = DecisionTransformer(ds.state_dim, ds.act_dim, K=args.K, h=args.embed, n_layer=args.layers,
                                n_head=args.heads, dropout=args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

    log_path = os.path.join(out_dir, "log.jsonl")
    open(log_path, "w").close()
    t0, losses = time.time(), []
    for step in range(1, args.steps + 1):
        model.train()
        b = ds.sample(args.batch, device=args.device)
        pred = model(b["states"], b["actions"], b["rtg"], b["timesteps"], b["mask"])
        loss = masked_mse(pred, b["actions"], b["mask"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        losses.append(loss.item())

        if step in args.save_at or step == args.steps:
            torch.save(dict(algo="dt", model=model.state_dict(), args=vars(args), step=step,
                            state_mean=ds.state_mean, state_std=ds.state_std, act_dim=ds.act_dim),
                       os.path.join(ROOT, "checkpoints", f"{name}_step{step}.pt"))

        if (args.eval_every and step % args.eval_every == 0) or step == args.steps:
            rec = dict(step=step, loss=float(np.mean(losses[-(args.eval_every or 2000):])),
                       minutes=(time.time() - t0) / 60, evals=[])
            if args.eval_every:
                policy = make_policy(copy.deepcopy(model).to("cpu"))
                rec["evals"] = [evaluate(policy, env_id, ds.spec(), tgt, n_episodes=args.eval_episodes, seed=10_000)
                                for tgt in args.targets]
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            summary = ", ".join(f"target {e['target']:.0f} -> {e['mean']:.0f} ± {e['std']:.0f}" for e in rec["evals"])
            print(f"step {step:6d}  loss {rec['loss']:.4f}  {rec['minutes']:.1f} min  {summary}", flush=True)


if __name__ == "__main__":
    main()
