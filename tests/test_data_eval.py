"""Smoke tests for the shared data / evaluation code. Run: uv run pytest -q"""
import numpy as np
import pytest

from data import TrajectoryDataset, env_id_of, load_trajectories, returns_to_go
from evaluate import evaluate

DS_ID = "mujoco/hopper/medium-v0"


def test_returns_to_go():
    assert np.allclose(returns_to_go(np.array([1.0, 2.0, 3.0])), [6.0, 5.0, 3.0])


@pytest.fixture(scope="module")
def ds():
    trajs = load_trajectories(DS_ID)
    return TrajectoryDataset(trajs[:200], K=20, seed=0)


def test_trajectories(ds):
    for tr in ds.trajs[:20]:
        assert len(tr.states) == len(tr.actions) == len(tr.rewards)
        assert np.isclose(tr.rtg[0], tr.ret, rtol=1e-4)
        assert np.isclose(tr.rtg[-1], tr.rewards[-1])


def test_sample_format(ds):
    b = ds.sample(256)
    assert b["states"].shape == (256, 20, ds.state_dim)
    assert b["actions"].shape == (256, 20, ds.act_dim)
    assert b["rtg"].shape == (256, 20, 1) and b["timesteps"].shape == (256, 20)
    m = b["mask"].numpy()
    # padding is on the left only: once real steps start, they continue to the end
    assert np.all(np.diff(m, axis=1) >= 0) and np.all(m[:, -1] == 1)
    pad = m == 0
    assert np.all(b["states"].numpy()[pad] == 0) and np.all(b["rtg"].numpy()[pad] == 0)
    # timesteps increase by 1 on real steps
    t = b["timesteps"].numpy()
    assert np.all(np.diff(t, axis=1)[(m[:, 1:] == 1) & (m[:, :-1] == 1)] == 1)


def test_eval_window_format(ds):
    """The evaluator must feed windows in the same format as training, and decrement the RTG."""
    seen = []

    def spy_policy(s, a, r, t, m):
        seen.append((r.numpy().copy(), t.numpy().copy(), m.numpy().copy(), a.numpy().copy()))
        return np.zeros(ds.act_dim, np.float32)

    target = 3600.0
    out = evaluate(spy_policy, env_id_of(DS_ID), ds, target, n_episodes=1)
    n = out["lengths"][0]
    assert len(seen) == n
    for step, (r, t, m, a) in enumerate(seen):
        assert m.sum() == min(step + 1, ds.K)
        assert t[0, -1] == step
        assert np.all(a[0, -1] == 0)  # current action slot is a placeholder
    # RTG decreases by the rewards obtained: last RTG fed = target - return so far
    assert seen[0][0][0, -1, 0] == pytest.approx(target / ds.rtg_scale)
    assert np.isfinite(out["mean"])


def test_transitions(ds):
    """Flat (s, a, r, s', done) used by BC and TD3+BC: s' of step t is s of step t+1 inside an episode."""
    tr = ds.trajs[0]
    assert np.allclose(tr.next_states[:-1], tr.states[1:])
    assert set(np.unique(tr.terminals)) <= {0.0, 1.0} and tr.terminals[:-1].sum() == 0
    d = ds.transitions()
    n = sum(len(t) for t in ds.trajs)
    assert d["states"].shape == (n, ds.state_dim) and d["rewards"].shape == (n, 1) and d["dones"].shape == (n, 1)
