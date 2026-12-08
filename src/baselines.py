"""Baselines trained on the same offline data as the Decision Transformer.

- BC: behaviour cloning, an MLP regressing the action from the current state
  (paper §4 and Appendix A.2.2: an MLP worked better than a transformer for BC).
- TD3+BC (Fujimoto & Gu, 2021): offline Q-learning for continuous actions.
  Q-learning (TD target r + gamma * max_a' Q(s', a')) cannot take the max over
  continuous actions, so an actor network pi(s) proposes the action (TD3).
  Offline, the actor would exploit Q-values of actions never seen in the data,
  so its loss adds a behaviour-cloning term that keeps it close to the data:
      actor loss = -lambda * Q(s, pi(s)) + (pi(s) - a)^2,   lambda = alpha / mean|Q|.
  Not a baseline of the paper (which uses CQL); hyper-parameters are those of the
  TD3+BC paper.

Example (from the repo root):
    uv run python src/baselines.py --algo td3bc --datasets mujoco/hopper/medium-v0 --steps 200000 --name td3bc_medium_s0
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import TrajectoryDataset, env_id_of, load_trajectories
from evaluate import evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mlp(inp: int, out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Actor(nn.Module):
    """Deterministic policy pi(s), actions in [-1, 1]."""
    def __init__(self, state_dim: int, act_dim: int):
        super().__init__()
        self.net = mlp(state_dim, act_dim)

    def forward(self, s):
        return torch.tanh(self.net(s))


class TwinCritic(nn.Module):
    """Two independent Q(s, a) networks; TD3 uses their minimum in the target."""
    def __init__(self, state_dim: int, act_dim: int):
        super().__init__()
        self.q1, self.q2 = mlp(state_dim + act_dim, 1), mlp(state_dim + act_dim, 1)

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa), self.q2(sa)


def make_policy(actor: Actor):
    """Policy for evaluate.py: uses only the current (last) state of the window."""
    @torch.no_grad()
    def policy(states, actions, rtg, timesteps, mask) -> np.ndarray:
        return actor(states[:, -1])[0].cpu().numpy()
    return policy


class BC:
    def __init__(self, state_dim, act_dim, device, lr=1e-4, **_):
        self.actor = Actor(state_dim, act_dim).to(device)
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def update(self, b) -> float:
        loss = F.mse_loss(self.actor(b["states"]), b["actions"])
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return loss.item()


class TD3BC:
    def __init__(self, state_dim, act_dim, device, lr=3e-4, gamma=0.99, tau=0.005, policy_noise=0.2,
                 noise_clip=0.5, policy_delay=2, alpha=2.5, **_):
        self.actor = Actor(state_dim, act_dim).to(device)
        self.critic = TwinCritic(state_dim, act_dim).to(device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.tau, self.alpha = gamma, tau, alpha
        self.policy_noise, self.noise_clip, self.policy_delay = policy_noise, noise_clip, policy_delay
        self.it = 0

    def update(self, b) -> float:
        self.it += 1
        s, a, r, s2, done = b["states"], b["actions"], b["rewards"], b["next_states"], b["dones"]
        with torch.no_grad():
            # TD target: r + gamma * min(Q1', Q2')(s', pi'(s') + clipped noise); no bootstrap after a fall
            noise = (torch.randn_like(a) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_t(s2) + noise).clamp(-1, 1)
            target = r + self.gamma * (1 - done) * torch.min(*self.critic_t(s2, a2))
        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        if self.it % self.policy_delay == 0:
            pi = self.actor(s)
            q = self.critic.q1(torch.cat([s, pi], dim=1))
            lam = self.alpha / q.abs().mean().detach()
            actor_loss = -lam * q.mean() + F.mse_loss(pi, a)   # improve Q, but stay close to the data
            self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
            for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.data.mul_(1 - self.tau).add_(self.tau * p.data)
        return critic_loss.item()


ALGOS = {"bc": BC, "td3bc": TD3BC}
DEFAULT_LR = {"bc": 1e-4, "td3bc": 3e-4}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--datasets", nargs="+", default=["mujoco/hopper/medium-v0"])
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=0, help="0 = no evaluation during training")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--save-at", type=int, nargs="*", default=[], help="extra steps at which to save a checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")  # small MLPs: CPU is faster than MPS
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.lr = args.lr or DEFAULT_LR[args.algo]
    out_dir = os.path.join(ROOT, "results", args.name)
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ds = TrajectoryDataset(load_trajectories(args.datasets), K=1, seed=args.seed)
    data = ds.transitions(args.device)
    n = len(data["states"])
    env_id = env_id_of(args.datasets[0])
    print(f"{args.name}: {args.algo}, {n} transitions, env {env_id}, device {args.device}", flush=True)
    agent = ALGOS[args.algo](ds.state_dim, ds.act_dim, args.device, lr=args.lr)

    def save(step):
        torch.save(dict(algo=args.algo, model=agent.actor.state_dict(), args=vars(args), step=step,
                        state_mean=ds.state_mean, state_std=ds.state_std, act_dim=ds.act_dim),
                   os.path.join(ckpt_dir, f"{args.name}_step{step}.pt"))

    log_path = os.path.join(out_dir, "log.jsonl")
    open(log_path, "w").close()
    t0, losses = time.time(), []
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), generator=gen, device=args.device)
        losses.append(agent.update({k: v[idx] for k, v in data.items()}))
        if step in args.save_at or step == args.steps:
            save(step)
        if (args.eval_every and step % args.eval_every == 0) or step == args.steps:
            rec = dict(step=step, loss=float(np.mean(losses[-5000:])), minutes=(time.time() - t0) / 60)
            msg = f"step {step:7d}  loss {rec['loss']:.4f}  {rec['minutes']:.1f} min"
            if args.eval_every:
                e = evaluate(make_policy(copy.deepcopy(agent.actor).to("cpu")), env_id, ds.spec(K=1), 0.0,
                             n_episodes=args.eval_episodes, seed=10_000)
                rec["evals"] = [e]
                msg += f"  return {e['mean']:.0f} ± {e['std']:.0f}"
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(msg, flush=True)


if __name__ == "__main__":
    main()
