"""Checks of the Decision Transformer: shapes, causality, padding, ability to fit. Run: uv run pytest -q"""
import torch

from data import TrajectoryDataset, load_trajectories
from model import DecisionTransformer
from train import masked_mse

SD, AD, K = 11, 3, 20


def batch(B=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(states=torch.randn(B, K, SD, generator=g), actions=torch.rand(B, K, AD, generator=g) * 2 - 1,
                rtg=torch.randn(B, K, 1, generator=g), timesteps=torch.arange(K).repeat(B, 1),
                mask=torch.ones(B, K))


def model():
    torch.manual_seed(0)
    return DecisionTransformer(SD, AD, K=K).eval()  # eval: no dropout


def fwd(m, b):
    return m(b["states"], b["actions"], b["rtg"], b["timesteps"], b["mask"])


def test_shapes():
    assert fwd(model(), batch()).shape == (4, K, AD)


def test_causality():
    """Prediction of a_t depends on (R_<=t, s_<=t, a_<t) only: changing a_t or anything after t leaves it unchanged."""
    m, b = model(), batch()
    ref = fwd(m, b)
    t = 7
    b2 = {k: v.clone() for k, v in b.items()}
    b2["actions"][:, t:] = torch.rand_like(b2["actions"][:, t:])   # a_t and later actions
    b2["states"][:, t + 1:] += 1.0                                 # later states
    b2["rtg"][:, t + 1:] += 1.0                                    # later returns-to-go
    out = fwd(m, b2)
    assert torch.allclose(out[:, :t + 1], ref[:, :t + 1], atol=1e-6)
    assert not torch.allclose(out[:, t + 1:], ref[:, t + 1:])
    # and it does depend on the current return-to-go and state
    b3 = {k: v.clone() for k, v in b.items()}
    b3["rtg"][:, t] += 1.0
    assert not torch.allclose(fwd(m, b3)[:, t], ref[:, t])


def test_padding_is_ignored():
    """Contents of left padding must not change the predictions on real steps."""
    m, b = model(), batch()
    b["mask"][:, :5] = 0
    ref = fwd(m, b)
    b2 = {k: v.clone() for k, v in b.items()}
    for k in ("states", "actions", "rtg"):
        b2[k][:, :5] = torch.randn_like(b2[k][:, :5]) * 10
    out = fwd(m, b2)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[:, 5:], ref[:, 5:], atol=1e-5)


def test_fits_small_dataset():
    """A few hundred steps on 5 Hopper trajectories must reduce the action loss a lot."""
    torch.manual_seed(0)
    ds = TrajectoryDataset(load_trajectories("mujoco/hopper/medium-v0")[:5], K=K, seed=0)
    m = DecisionTransformer(ds.state_dim, ds.act_dim, K=K, dropout=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    losses = []
    for _ in range(300):
        b = ds.sample(16)
        loss = masked_mse(fwd(m, b), b["actions"], b["mask"])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:20]) / 20, sum(losses[-20:]) / 20
    print(f"loss {first:.3f} -> {last:.3f}")
    assert last < 0.3 * first
