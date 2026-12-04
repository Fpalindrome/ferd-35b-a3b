"""V4 Luhmannian observation core: the per-layer observer pack.

Niklas Luhmann's operation for an observer is a *distinction*: it marks one
side and unmarks the rest. :class:`LuhmannObserverPack` implements that as two
poles per expert (``a_pos`` marked / ``a_neg`` unmarked) whose projections are
read through the expert's normalized structural signature ``u_e``. Every tensor
here is float32 — the observer math is deliberately higher precision than the
bf16 expert weights it scores.

Here the distinction is read two ways: ``clarity`` scores it per expert, and the
selective-resonance gate (``resonance_skip``) turns a token whose clarity never
resonates into operational silence — no routed expert dispatch for it.
:class:`LuhmannRouter` owns one pack per MoE layer and applies that gate. Stage
A screening, Stage B1 election, observation update and session reset arrive with
their own tasks.
"""

from __future__ import annotations

from typing import NamedTuple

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

    def resonance_skip(self, d: torch.Tensor) -> torch.Tensor:
        """Operational-silence gate ``skipped [B, T]`` (bool) for clarity ``d [B, T, E]``.

        A token is silent when no expert resonates with it — its best distinction
        clarity ``max_e d_e`` stays under ``cfg.resonance_threshold`` — so it gets
        no routed expert dispatch. ``resonance_threshold <= 0`` (the default)
        skips nothing, which keeps the router a lossless baseline.
        """
        if self.cfg.resonance_threshold <= 0:
            return torch.zeros(d.shape[:-1], dtype=torch.bool, device=d.device)
        return d.amax(dim=-1) < self.cfg.resonance_threshold


class LayerRoute(NamedTuple):
    """Routed-expert decision of one layer for a ``[B, T]`` token grid.

    ``expert_idx [B, T, k]`` (long) and ``weights [B, T, k]`` (float32) are the
    selected experts and their mixing weights; ``skipped [B, T]`` marks the
    tokens in operational silence. Empty tensors (``k == 0``, weights sum 0)
    occur only when the *whole* grid is silent: a partially silent grid stays
    dense ``[B, T, top_k]`` and its silent rows carry all-zero ``weights`` while
    ``expert_idx`` still holds ordinary dispatchable ids — never ``-1``
    sentinels. Consumers must therefore mask on ``skipped`` (or on the zero
    weights); the ids of a silent row must never be credited or dispatched.
    ``irritation [B, T]`` is the committee entropy handed to the next layer
    (zeros until Stage B1 computes it).
    """

    expert_idx: torch.Tensor
    weights: torch.Tensor
    skipped: torch.Tensor
    irritation: torch.Tensor


class LuhmannRouter(nn.Module):
    """Per-layer observer packs plus the selective-resonance gate.

    Args:
        cfg: shared :class:`FerdConfig`; ``num_hidden_layers`` and ``top_k`` are
            read.

    The Stage A screen and Stage B1 election that fill ``forward_layer`` land in
    Task 6; until then non-silent tokens take the provisional top-``top_k`` of
    softmax clarity, kept inside :meth:`_provisional_select` so that one method
    is the whole replacement surface.
    """

    def __init__(self, cfg: FerdConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.packs = nn.ModuleList(
            LuhmannObserverPack(cfg) for _ in range(cfg.num_hidden_layers)
        )
        self._silence_skips = 0
        self._routed_tokens = 0

    def forward_layer(
        self,
        layer: int,
        x: torch.Tensor,
        *,
        history_mask: torch.Tensor | None = None,
        stock_probs: torch.Tensor | None = None,
        irritation_in: torch.Tensor | float | None = None,
    ) -> LayerRoute:
        """Route float32 ``x [B, T, H]`` through ``layer``'s observer pack.

        ``history_mask``, ``stock_probs`` and ``irritation_in`` are accepted now
        and consumed once Stage A/B1 exist (Task 6); the gate short-circuit here
        only needs the clarity of ``x``.
        """
        pack = self.packs[layer]
        d = pack.clarity(x)
        skipped = pack.resonance_skip(d)
        skips = int(skipped.sum())                       # the only device->host sync
        routed_n = skipped.numel() - skips
        self._silence_skips += skips
        self._routed_tokens += routed_n

        prefix = d.shape[:-1]
        irritation = torch.zeros(prefix, dtype=torch.float32, device=d.device)
        if routed_n == 0:
            # Whole grid in silence: no expert selection is computed at all.
            empty_idx = torch.zeros(prefix + (0,), dtype=torch.long, device=d.device)
            empty_w = torch.zeros(prefix + (0,), dtype=torch.float32, device=d.device)
            return LayerRoute(empty_idx, empty_w, skipped, irritation)

        expert_idx, weights = self._provisional_select(d)
        # A partially silent grid keeps dense [B, T, top_k] tensors; zeroing the
        # silent rows' weights leaves those tokens with no routed expert mass, so
        # downstream dispatch must mask on skipped or on the weights.
        weights = weights * (~skipped).unsqueeze(-1)
        return LayerRoute(expert_idx, weights, skipped, irritation)

    def _provisional_select(self, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Provisional routing: top-``top_k`` of softmax clarity, renormalized.

        Task 6 swaps this for the Stage A screen and Stage B1 election (peer
        election, stance repulsion, stock-router parity, target probability
        mass). Nothing outside :meth:`forward_layer` calls it.
        """
        probs = torch.softmax(d, dim=-1)
        weights, expert_idx = torch.topk(probs, self.cfg.top_k, dim=-1)
        return expert_idx, weights / weights.sum(dim=-1, keepdim=True)

    def stats(self) -> dict[str, float]:
        """Router counters: ``silence_skips``, ``routed_tokens``, ``silence_skip_rate``."""
        skips = self._silence_skips
        routed = self._routed_tokens
        return {
            "silence_skips": skips,
            "routed_tokens": routed,
            "silence_skip_rate": skips / max(1, skips + routed),
        }
