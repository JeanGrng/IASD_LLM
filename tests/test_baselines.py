"""Smoke tests of BC and TD3+BC. Run: uv run pytest -q"""
import numpy as np
import torch

from baselines import BC, TD3BC, make_policy
from data import TrajectoryDataset, load_trajectories
from evaluate import evaluate


def test_bc_and_td3bc_learn_and_run():
    torch.manual_seed(0)
    ds = TrajectoryDataset(load_trajectories("mujoco/hopper/medium-v0")[:20], K=1, seed=0)
    data = ds.transitions()
    n = len(data["states"])
    for cls in (BC, TD3BC):
        agent = cls(ds.state_dim, ds.act_dim, "cpu", lr=1e-3)
        losses = []
        for _ in range(400):
            idx = torch.randint(0, n, (256,))
            losses.append(agent.update({k: v[idx] for k, v in data.items()}))
        assert np.isfinite(losses).all()
        # the actor must get close to the data actions (BC term in both algorithms)
        err = ((agent.actor(data["states"][:2000]) - data["actions"][:2000]) ** 2).mean().item()
        assert err < 0.2, (cls.__name__, err)
        out = evaluate(make_policy(agent.actor), "Hopper-v5", ds.spec(K=1), 0.0, n_episodes=1)
        assert np.isfinite(out["mean"])
