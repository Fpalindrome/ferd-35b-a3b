"""V4 Luhmannian observation core: the per-layer observer pack.

Niklas Luhmann's operation for an observer is a *distinction*: it marks one
side and unmarks the rest. :class:`LuhmannObserverPack` implements that as two
poles per expert (``a_pos`` marked / ``a_neg`` unmarked) whose projections are
read through the expert's normalized structural signature ``u_e``. Every tensor
here is float32 — the observer math is deliberately higher precision than the
bf16 expert weights it scores.

Only the two-sided distinction (``clarity``) lives here for now; the silence
gate, Stage A screening, Stage B1 election, observation update and session
reset arrive with their own tasks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import FerdConfig


class LuhmannObserverPack(nn.Module):
    """Dual-pole distinction observer for one MoE layer.

    Args:
        cfg: shared :class:`FerdConfig`; ``num_experts``, ``hidden_size``,
            ``rank_identity``, ``observer_dim`` and ``beta_neg`` are read.
    """

    def __init__(self, cfg: FerdConfig) -> None:
        super().__init__()
        self.cfg = cfg

        E = cfg.num_experts
        H = cfg.hidden_size
        ri = cfg.rank_identity
        od = cfg.observer_dim

        # Two sides of the distinction: what an expert marks, what it unmarks.
        self.a_pos = nn.Parameter(torch.randn(E, H) * 0.02)
        self.a_neg = nn.Parameter(torch.randn(E, H) * 0.02)
        # Structural signature of each expert in identity space; it is embedded
        # by W_id into observer space to give the unit signature u_e.
        self.struct_e = nn.Parameter(torch.randn(E, ri) * 0.02)

        self.W_q = nn.Linear(H, od, bias=False)
        self.W_id = nn.Linear(ri, od, bias=False)

        # Fixed L2-unit identity embedding: never trained, feeds alliance
        # affinity rather than the clarity form itself.
        m = torch.randn(E, ri)
        self.register_buffer("m", F.normalize(m, dim=-1), persistent=True)

        # Alliance memory: symmetric, nonzero on fresh init, and its pristine
        # copy so a session reset restores it bitwise.
        gen = torch.Generator().manual_seed(0)
        r = torch.randn(E, E, generator=gen)
        base = 1e-2 * (r + r.T) / 2
        self.register_buffer("rel_mem", base.clone(), persistent=True)
        self.register_buffer("rel_mem_base", base.clone(), persistent=True)

        # Per-expert running win rate, fed by Stage A/B updates.
        self.register_buffer("ema_win", torch.zeros(E), persistent=True)

    def clarity(self, x: torch.Tensor) -> torch.Tensor:
        """Two-sided distinction score ``d [B, T, E]`` for float32 ``x [B, T, H]``.

        ``d_e = <s_pos W_q, u_e> - beta_neg * <s_neg W_q, u_e>`` with the token
        observation ``s = x W_qᵀ`` read along each expert's marked (``P``) and
        unmarked (``N``) form, projected on the expert's signature
        ``u_e = normalize(struct_e W_idᵀ)``. ``W_id`` puts the signature in the
        same observer space as the observation, so ``rank_identity`` and
        ``observer_dim`` stay independent.
        """
        w_q = self.W_q.weight
        q = x @ w_q.T
        P = self.a_pos @ w_q.T
        N = self.a_neg @ w_q.T
        U = F.normalize(self.W_id(self.struct_e), dim=-1)
        s_pos = torch.einsum("btr,er,er->bte", q, P, U)
        s_neg = torch.einsum("btr,er,er->bte", q, N, U)
        return s_pos - self.cfg.beta_neg * s_neg
