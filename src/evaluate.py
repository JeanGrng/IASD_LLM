"""Online evaluation of a return-conditioned policy (paper §3, evaluation loop).

At each step the policy receives the last K (return-to-go, state, action,
timestep) in exactly the format of `TrajectoryDataset.sample` (batch of 1,
left-padded, normalised states, scaled returns-to-go). The action slot of the
current step is a zero placeholder: with causal masking the action
prediction, read at the state token, cannot see it.

After each environment step the target return is decremented by the reward
obtained (Algorithm 1: R <- R - r).

Run on CPU: one environment step costs ~2 ms on CPU vs ~120 ms on MPS.
"""
from typing import Callable

import gymnasium as gym
import numpy as np
import torch

from data import EvalSpec

# policy(states, actions, rtg, timesteps, mask) -> action of shape (act_dim,)
Policy = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], np.ndarray]


@torch.no_grad()
def rollout(policy: Policy, env: gym.Env, ds: EvalSpec, target_return: float,
            seed: int, device="cpu", frames: list = None) -> tuple[float, int]:
    """Play one episode conditioned on `target_return` (raw, unscaled). Returns (return, length).

    If `frames` is a list, (rendered image, return so far) is appended after each step
    (the environment must have been created with render_mode="rgb_array").
    """
    K, sd, ad = ds.K, ds.state_dim, ds.act_dim
    S = np.zeros((ds.max_ep_len, sd), np.float32)
    A = np.zeros((ds.max_ep_len, ad), np.float32)
    R = np.zeros(ds.max_ep_len, np.float32)
    obs, _ = env.reset(seed=seed)
    rtg, ep_ret = target_return, 0.0
    for t in range(ds.max_ep_len):
        S[t], R[t] = ds.normalise_state(obs), rtg / ds.rtg_scale
        lo = max(0, t + 1 - K)
        n = t + 1 - lo
        s_w = np.zeros((1, K, sd), np.float32); s_w[0, K - n:] = S[lo:t + 1]
        a_w = np.zeros((1, K, ad), np.float32); a_w[0, K - n:] = A[lo:t + 1]  # A[t] is still 0
        r_w = np.zeros((1, K, 1), np.float32); r_w[0, K - n:, 0] = R[lo:t + 1]
        t_w = np.zeros((1, K), np.int64); t_w[0, K - n:] = np.arange(lo, t + 1)
        m_w = np.zeros((1, K), np.float32); m_w[0, K - n:] = 1.0
        to = lambda x: torch.from_numpy(x).to(device)
        action = np.asarray(policy(to(s_w), to(a_w), to(r_w), to(t_w), to(m_w)), np.float32)
        A[t] = action
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_ret += float(reward)
        rtg -= float(reward)
        if frames is not None:
            frames.append((env.render(), ep_ret))
        if terminated or truncated:
            return ep_ret, t + 1
    return ep_ret, ds.max_ep_len


def evaluate(policy: Policy, env_id: str, ds: EvalSpec, target_return: float,
             n_episodes: int = 10, seed: int = 0, device="cpu") -> dict:
    """Mean / std of the return over `n_episodes` episodes (seeds seed, seed+1, ...)."""
    env = gym.make(env_id)
    rets, lens = zip(*(rollout(policy, env, ds, target_return, seed + i, device)
                       for i in range(n_episodes)))
    env.close()
    rets = np.array(rets)
    return dict(target=target_return, mean=float(rets.mean()), std=float(rets.std()),
                returns=rets.tolist(), lengths=list(lens))
