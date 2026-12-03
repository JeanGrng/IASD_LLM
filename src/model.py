"""Decision Transformer (Chen et al., 2021), minimal and self-contained.

Follows §3 "Architecture" and Algorithm 1 of the paper, with the gym
hyper-parameters of Appendix A.2.1, Table 9 as defaults:
- one linear embedding per modality (return-to-go, state, action),
- a learned embedding of the *timestep*, added to the three tokens of that step
  (one timestep = three tokens, so this is not a per-token positional encoding),
- layer normalisation of the embedded tokens,
- a GPT: pre-LayerNorm blocks, causal self-attention, ReLU MLP, no other
  positional encoding,
- the action a_t is predicted from the hidden state of the *state* token s_t,
  i.e. from (R_1, s_1, a_1, ..., R_t, s_t): it never sees a_t itself.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, h: int, n_head: int, dropout: float):
        super().__init__()
        assert h % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(h, 3 * h)
        self.proj = nn.Linear(h, h)
        self.attn_drop, self.resid_drop = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """x: (B, N, h). allowed: (B, N, N) bool, True where query i may attend to key j."""
        B, N, h = x.shape
        q, k, v = self.qkv(x).split(h, dim=2)
        q, k, v = (z.view(B, N, self.n_head, h // self.n_head).transpose(1, 2) for z in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))           # (B, heads, N, N)
        # large negative rather than -inf: a padded query whose keys are all padding
        # gets a uniform (harmless) distribution instead of NaN; its output is never used
        att = att.masked_fill(~allowed[:, None], -1e9)
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).reshape(B, N, h)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, h: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.attn = CausalSelfAttention(h, n_head, dropout)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.ReLU(), nn.Linear(4 * h, h), nn.Dropout(dropout))

    def forward(self, x, allowed):
        x = x + self.attn(self.ln1(x), allowed)
        return x + self.mlp(self.ln2(x))


class DecisionTransformer(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, K: int = 20, h: int = 128, n_layer: int = 3,
                 n_head: int = 1, dropout: float = 0.1, max_ep_len: int = 1000):
        super().__init__()
        self.state_dim, self.act_dim, self.K = state_dim, act_dim, K
        self.embed_R = nn.Linear(1, h)
        self.embed_s = nn.Linear(state_dim, h)
        self.embed_a = nn.Linear(act_dim, h)
        self.embed_t = nn.Embedding(max_ep_len, h)
        self.embed_ln = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(h, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(h)
        self.pred_a = nn.Sequential(nn.Linear(h, act_dim), nn.Tanh())  # MuJoCo actions in [-1, 1]
        self.apply(self._init)

    @staticmethod
    def _init(m):  # GPT-2 initialisation
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, states, actions, rtg, timesteps, mask):
        """Shapes as produced by TrajectoryDataset.sample:
        states (B,K,state_dim), actions (B,K,act_dim), rtg (B,K,1), timesteps (B,K), mask (B,K).
        Returns predicted actions (B,K,act_dim); position t is the prediction of a_t.
        """
        B, K, _ = states.shape
        pos = self.embed_t(timesteps)                                   # per timestep, not per token
        tokens = torch.stack([self.embed_R(rtg) + pos,
                              self.embed_s(states) + pos,
                              self.embed_a(actions) + pos], dim=2)      # (B, K, 3, h)
        x = tokens.reshape(B, 3 * K, -1)                                # R_1, s_1, a_1, R_2, ...
        x = self.drop(self.embed_ln(x))

        N = 3 * K
        causal = torch.tril(torch.ones(N, N, dtype=torch.bool, device=x.device))
        key_valid = mask.bool().repeat_interleave(3, dim=1)            # (B, 3K)
        allowed = causal[None] & key_valid[:, None, :]                  # (B, 3K, 3K)

        for blk in self.blocks:
            x = blk(x, allowed)
        x = self.ln_f(x).reshape(B, K, 3, -1)
        return self.pred_a(x[:, :, 1])                                  # read at the state tokens


def make_policy(model: DecisionTransformer):
    """Wrap the model as the `policy` expected by evaluate.py: returns the action for the last step."""
    @torch.no_grad()
    def policy(states, actions, rtg, timesteps, mask) -> np.ndarray:
        model.eval()
        return model(states, actions, rtg, timesteps, mask)[0, -1].cpu().numpy()
    return policy
