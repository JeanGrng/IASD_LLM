# Setup and feasibility (3/12)

## Environment

```bash
uv sync                                   # creates .venv from pyproject.toml / uv.lock
export MINARI_DATASETS_PATH=$PWD/data/minari   # datasets live in data/ (git-ignored)
uv run minari download mujoco/hopper/medium-v0
```

Python 3.11, PyTorch 2.15, Gymnasium 1.4 (MuJoCo, `Hopper-v5`), Minari 0.6.
Minari replaces D4RL (deprecated); its datasets use the v5 environments, so **our returns
are not directly comparable to the paper's D4RL numbers** (Table 2 uses D4RL v2 envs and
D4RL normalised scores). Compare our own runs with each other, not with the paper's table.

## Datasets available (Minari, `mujoco/<env>/<quality>-v0`)

- `hopper`, `halfcheetah`, `walker2d`, `ant`, `humanoid`: `simple`, `medium`, `expert`.
- No `medium-replay` and no `medium-expert`. Medium-expert (paper §5.1 dataset list) can be
  rebuilt by concatenating `medium` and `expert`, which is exactly how D4RL built it.

Hopper (each ~1M steps, ~135 MB on disk):

| dataset | episodes | mean return | p10 – p90 |
|---|---|---|---|
| simple | 1952 | 1656 | 621 – 3189 |
| medium | 1327 | 2818 | 1707 – 3654 |
| expert | 1086 | 3858 | 2835 – 4213 |

The spread of returns inside each dataset matters for DT: conditioning on a return-to-go only
makes sense for returns that appear in the data.

## Speed on an Apple M1 (16 GB)

Model with the paper's gym hyper-parameters (Appendix A.3, Table 9: 3 layers, embedding 128, 1 head,
K = 20, batch 64; ≈ 0.73 M parameters):

| | CPU | MPS (M1 GPU) |
|---|---|---|
| one training step | 270 ms | 90 ms |
| one environment step at evaluation | 2 ms | 120 ms |

Consequences:
- The paper trains for $10^5$ gradient steps: **≈ 2.5 h per run on the M1 GPU**. A sweep
  (several values × several seeds) at that length does not fit locally.
- Train on MPS (or Colab GPU), **evaluate on CPU**: a 1000-step episode takes ≈ 2 s, so
  10 evaluation episodes ≈ 20 s.
- Realistic local budget: ~10–20k steps per run (15–30 min). To check early whether that is
  enough on Hopper-medium (learning curve), before choosing the experiment.
- Colab (T4) is the option for longer runs; not benchmarked yet.

## Shared code (`src/`)

- `data.py`: `load_trajectories(ids)` (one or several Minari datasets; medium + expert =
  medium-expert), `TrajectoryDataset(trajs, K, rtg_scale=1000).sample(B)` → dict of
  `states (B,K,state_dim)`, `actions (B,K,act_dim)`, `rtg (B,K,1)`, `timesteps (B,K)`,
  `mask (B,K)`. States normalised, RTG undiscounted / 1000, windows left-padded.
- `evaluate.py`: `evaluate(policy, env_id, ds, target_return, n_episodes)` plays episodes
  conditioned on a target return. `policy(states, actions, rtg, timesteps, mask)` receives
  one window (batch of 1) in the same format as training and returns the action.
- `tests/`: `uv run pytest -q` checks the formats and the evaluation loop (≈ 10 s).

The model itself (`model.py`) and the training loop are still to write.
