"""Offline trajectories for the Decision Transformer.

Loads Minari datasets, computes returns-to-go, normalises states and samples
length-K windows (paper §3, "Training": minibatches of sequence length K).

Conventions (shared with evaluate.py, keep them in sync):
- states are normalised with the dataset mean / std;
- returns-to-go are undiscounted and divided by `rtg_scale`;
- windows shorter than K (start of an episode) are LEFT-padded with zeros and
  `mask` is 0 on the padding, 1 on real steps.
"""
import os
from dataclasses import dataclass

import minari
import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "minari")
os.environ.setdefault("MINARI_DATASETS_PATH", DATA_DIR)

MAX_EP_LEN = 1000  # MuJoCo episodes are truncated at 1000 steps


def returns_to_go(rewards: np.ndarray) -> np.ndarray:
    """R_t = sum_{t' >= t} r_t' (undiscounted, paper eq. (1))."""
    return np.cumsum(rewards[::-1])[::-1].copy()


@dataclass
class Trajectory:
    states: np.ndarray   # (T, state_dim), raw (not normalised)
    actions: np.ndarray  # (T, act_dim)
    rewards: np.ndarray  # (T,)
    rtg: np.ndarray      # (T,), raw returns-to-go
    next_states: np.ndarray = None  # (T, state_dim), raw; used by TD learning only
    terminals: np.ndarray = None    # (T,), 1 where the episode really ended (fall), 0 on time-limit truncation

    @property
    def ret(self) -> float:
        return float(self.rewards.sum())

    def __len__(self) -> int:
        return len(self.rewards)


def load_trajectories(dataset_ids, download: bool = True) -> list[Trajectory]:
    """Load one or several Minari datasets, e.g. "mujoco/hopper/medium-v0".

    Passing ["mujoco/hopper/medium-v0", "mujoco/hopper/expert-v0"] rebuilds the
    paper's medium-expert dataset (concatenation of both, as in D4RL).
    """
    if isinstance(dataset_ids, str):
        dataset_ids = [dataset_ids]
    trajs = []
    for ds_id in dataset_ids:
        ds = minari.load_dataset(ds_id, download=download)
        for ep in ds.iterate_episodes():
            r = np.asarray(ep.rewards, dtype=np.float32)
            # Minari stores T+1 observations (the last one follows the last action)
            obs = np.asarray(ep.observations, dtype=np.float32)
            a = np.asarray(ep.actions, dtype=np.float32)
            term = np.asarray(ep.terminations, dtype=np.float32)
            trajs.append(Trajectory(obs[: len(r)], a, r, returns_to_go(r), obs[1: len(r) + 1], term))
    return trajs


def env_id_of(dataset_id: str) -> str:
    """Gymnasium environment the dataset was collected in (e.g. "Hopper-v5")."""
    return minari.load_dataset(dataset_id).spec.env_spec.id


@dataclass
class EvalSpec:
    """What evaluate.py needs to know to feed a policy: normalisation, scale, window length.

    A TrajectoryDataset has the same attributes; this light version is rebuilt from a checkpoint.
    """
    state_mean: np.ndarray
    state_std: np.ndarray
    act_dim: int
    K: int = 1
    rtg_scale: float = 1000.0
    max_ep_len: int = MAX_EP_LEN

    @property
    def state_dim(self) -> int:
        return len(self.state_mean)

    def normalise_state(self, s: np.ndarray) -> np.ndarray:
        return (s - self.state_mean) / self.state_std


class TrajectoryDataset:
    """Samples random length-K windows from a list of trajectories.

    As in the official implementation, a trajectory is drawn with probability
    proportional to its length (so every timestep is equally likely), then a
    start index uniformly inside it.
    """

    def __init__(self, trajs: list[Trajectory], K: int = 20, rtg_scale: float = 1000.0,
                 max_ep_len: int = MAX_EP_LEN, seed: int = 0):
        self.trajs, self.K, self.rtg_scale, self.max_ep_len = trajs, K, rtg_scale, max_ep_len
        all_states = np.concatenate([t.states for t in trajs])
        self.state_mean = all_states.mean(0)
        self.state_std = all_states.std(0) + 1e-6
        self.state_dim = all_states.shape[1]
        self.act_dim = trajs[0].actions.shape[1]
        lengths = np.array([len(t) for t in trajs], dtype=np.float64)
        self.p = lengths / lengths.sum()
        self.rng = np.random.default_rng(seed)

    @property
    def returns(self) -> np.ndarray:
        return np.array([t.ret for t in self.trajs])

    def normalise_state(self, s: np.ndarray) -> np.ndarray:
        return (s - self.state_mean) / self.state_std

    def spec(self, K: int = None) -> EvalSpec:
        return EvalSpec(self.state_mean, self.state_std, self.act_dim, K or self.K, self.rtg_scale, self.max_ep_len)

    def transitions(self, device="cpu") -> dict[str, torch.Tensor]:
        """All (s, a, r, s', done) transitions as flat tensors, states normalised (for BC and TD3+BC)."""
        cat = lambda f: np.concatenate([f(t) for t in self.trajs])
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
        return dict(states=to(self.normalise_state(cat(lambda t: t.states))),
                    actions=to(cat(lambda t: t.actions)),
                    rewards=to(cat(lambda t: t.rewards))[:, None],
                    next_states=to(self.normalise_state(cat(lambda t: t.next_states))),
                    dones=to(cat(lambda t: t.terminals))[:, None])

    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor]:
        """Return a batch of windows.

        Shapes: states (B, K, state_dim), actions (B, K, act_dim), rtg (B, K, 1),
        timesteps (B, K) long, mask (B, K) float.
        """
        K = self.K
        S = np.zeros((batch_size, K, self.state_dim), np.float32)
        A = np.zeros((batch_size, K, self.act_dim), np.float32)
        R = np.zeros((batch_size, K, 1), np.float32)
        T = np.zeros((batch_size, K), np.int64)
        M = np.zeros((batch_size, K), np.float32)
        idx = self.rng.choice(len(self.trajs), size=batch_size, p=self.p)
        for b, i in enumerate(idx):
            tr = self.trajs[i]
            start = self.rng.integers(0, len(tr))
            end = min(start + K, len(tr))
            n = end - start
            S[b, K - n:] = self.normalise_state(tr.states[start:end])
            A[b, K - n:] = tr.actions[start:end]
            R[b, K - n:, 0] = tr.rtg[start:end] / self.rtg_scale
            T[b, K - n:] = np.minimum(np.arange(start, end), self.max_ep_len - 1)
            M[b, K - n:] = 1.0
        to = lambda x: torch.from_numpy(x).to(device)
        return dict(states=to(S), actions=to(A), rtg=to(R), timesteps=to(T), mask=to(M))
