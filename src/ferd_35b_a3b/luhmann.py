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
:class:`LuhmannRouter` owns one pack per MoE layer and applies that gate. Stage A
competence screening (``stage_a_scores`` / ``screen``) narrows those experts to a
local candidate shortlist, and Stage B1 election (``elect``) seats the committee:
peer endorsement picks a representative, stance repulsion breaks duplicate
perspectives, and the selected weights carry the stock router's top-``top_k``
probability mass. Every routed selection then closes the loop two ways:
:meth:`LuhmannObserverPack.update_ema_win` folds it into the win-rate prior and
:meth:`LuhmannObserverPack.observe_update` into the alliance memory
``rel_mem``, and :meth:`LuhmannRouter.reset_session` drops that session layer
back to the calibrated ``rel_mem_base`` at a session boundary.
Stage B2 (:class:`CompetenceSenate`) is training-only: it gathers each layer's
elected representative into a cross-layer senate whose band-specialization loss
is the only gradient path coupling layers, so inference pays zero cross-layer
cost.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .config import FerdConfig


def decayed_cumsum(
    mask: torch.Tensor,
    gamma: float,
    chunk: int = 1024,
    dim: int = -2,
    *,
    strict_causal: bool = False,
    normalize: bool = False,
) -> torch.Tensor:
    """Causal geometric prefix sum ``F[t] = mask[t] + gamma * F[t - 1]`` along ``dim``.

    Args:
        mask: per-position event mass; non-float masks are read as float32.
        gamma: per-step decay in ``[0, 1)``.
        chunk: scan window; positions past one window carry into the next.
        dim: axis to scan (negative dims allowed); the default ``-2`` is the
            token axis of a ``[B, T, E]`` history mask.
        strict_causal: when True, shifts ``mask`` right by 1 (zero at ``t=0``)
            so position ``t`` sees strictly past events ``< t``.
        normalize: when True, scales contributions by ``(1 - gamma)`` so the
            prefix sum remains bounded in ``[0, 1]`` for unit masks.

    Returns:
        Float tensor of ``mask``'s shape holding the decayed running total.
    """
    assert chunk >= 1, f"chunk must be >= 1, got {chunk}"
    if not mask.is_floating_point():
        mask = mask.to(torch.float32)
    if dim < 0:
        dim += mask.dim()
    total = mask.shape[dim]
    if strict_causal and total > 0:
        pad_shape = list(mask.shape)
        pad_shape[dim] = 1
        zero = torch.zeros(pad_shape, dtype=mask.dtype, device=mask.device)
        mask = torch.cat([zero, mask.narrow(dim, 0, total - 1)], dim=dim)
    if normalize:
        mask = mask * (1.0 - gamma)
    out = torch.zeros_like(mask)
    carry = None                                    # F of the position before the window
    for start in range(0, total, chunk):
        width = min(chunk, total - start)
        block = mask.narrow(dim, start, width).clone()
        if carry is not None:
            block.narrow(dim, 0, 1).add_(carry * gamma)
        step = 1
        while step < width:                         # Hillis-Steele scan, exact weights
            src = block.narrow(dim, 0, width - step) * (gamma ** step)
            block.narrow(dim, step, width - step).add_(src)
            step *= 2
        out.narrow(dim, start, width).copy_(block)
        carry = block.narrow(dim, width - 1, 1)
    return out


def _norm_entropy(weights: torch.Tensor) -> torch.Tensor:
    """Normalized Shannon entropy ``-Σ p log p / log k`` of ``p = weights / Σweights``.

    Returns ``[B, T]`` in ``[0, 1]``: 1 for a flat committee, 0 for a single
    winner. A width-1 selection has no uncertainty left to measure, so it
    returns zeros; the renormalization inside makes the result independent of
    the mass ``weights`` were scaled to.
    """
    k = weights.shape[-1]
    if k < 2:
        return torch.zeros(weights.shape[:-1], dtype=weights.dtype, device=weights.device)
    tiny = torch.finfo(weights.dtype).tiny
    p = weights / weights.sum(dim=-1, keepdim=True).clamp_min(tiny)
    p = p.clamp_min(tiny)
    return -(p * p.log()).sum(dim=-1) / math.log(k)


def _standardize_d(d: torch.Tensor) -> torch.Tensor:
    """Per-token z-score of clarity ``d [B, T, E]`` along the expert axis.

    Raw clarity rides at whatever scale the fitted poles land on (mean ~2e-5
    on the real calibration), which leaves the silence gate and the
    softmax-driven affinity term meaningless. Centering and scaling each
    token row puts ``max_e d_e`` on a comparable footing: ``tau`` becomes a
    percentile of a standardized maximum, and ``softmax(d)`` gets real
    spread. A row with no spread has nothing to distinguish and maps to
    zeros (the ``+ 1e-6`` guard, negligible once rows are unit-variance).
    """
    mean = d.mean(dim=-1, keepdim=True)
    std = d.std(dim=-1, keepdim=True)
    return (d - mean) / (std + 1e-6)


class FastMemoryState(NamedTuple):
    """Sequence-scoped causal autopoietic state for one layer (train == eval).

    ``R_fast [B, E, E]`` is the bounded fast relational covariance /
    expectation-error memory, ``mu [B, E]`` the bounded causal EMA occupancy,
    and ``fatigue [B, E]`` the strictly causal decayed token fatigue. All three
    reset cleanly at sequence boundaries and evolve identically during parallel
    training/prefill (``T > 1``) and autoregressive decode (``T = 1``).
    """

    R_fast: torch.Tensor
    mu: torch.Tensor
    fatigue: torch.Tensor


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
        # Structural signature of each expert in identity space.
        self.struct_e = nn.Parameter(torch.ones(E, ri) + 0.05 * torch.randn(E, ri))

        if not cfg.compact_observers:
            self.W_q: nn.Linear | None = nn.Linear(H, od, bias=False)
            self.W_id: nn.Linear | None = nn.Linear(ri, od, bias=False)

            def _iso(out: int, inn: int) -> torch.Tensor:
                w = torch.zeros(out, inn)
                k = min(out, inn)
                w[range(k), range(k)] = 1.0
                return w

            with torch.no_grad():
                self.W_q.weight.copy_(_iso(od, H))
                self.W_id.weight.copy_(_iso(od, ri))

            # Fixed L2-unit identity embedding (V4 layout).
            m = torch.randn(E, ri)
            self.register_buffer("m", F.normalize(m, dim=-1), persistent=True)
        else:
            # V5 compact layout: eliminates the 1,280 MiB 2048x2048 identity
            # projections and 80 MiB unused ``m`` buffer across 40 layers.
            self.W_q = None
            self.W_id = None

        # Compact second-order double-contingency deliberation head (Pillar 4).
        if cfg.eigen_deliberation_steps > 0:
            ds = cfg.deliberation_dim
            self.delib_W_st: nn.Linear | None = nn.Linear(5, ds, bias=False)
            self.delib_W_id: nn.Linear | None = nn.Linear(ri, ds, bias=False)
            self.delib_W_q: nn.Linear | None = nn.Linear(ds, ds, bias=False)
            self.delib_W_k: nn.Linear | None = nn.Linear(ds + ri, ds, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.delib_W_st.weight, std=0.1)
                nn.init.normal_(self.delib_W_id.weight, std=0.1 / math.sqrt(max(ri, 1)))
                nn.init.normal_(self.delib_W_q.weight, std=0.1 / math.sqrt(max(ds, 1)))
                nn.init.normal_(self.delib_W_k.weight, std=0.1 / math.sqrt(max(ds + ri, 1)))
        else:
            self.delib_W_st = None
            self.delib_W_id = None
            self.delib_W_q = None
            self.delib_W_k = None

        # Alliance memory: symmetric, nonzero on fresh init, and its pristine
        # copy so a session reset restores it bitwise.
        gen = torch.Generator().manual_seed(0)
        r = torch.randn(E, E, generator=gen)
        base = 1e-2 * (r + r.T) / 2
        self.register_buffer("rel_mem", base.clone(), persistent=True)
        self.register_buffer("rel_mem_base", base.clone(), persistent=True)

        # Per-expert running win rate, fed by Stage A/B updates.
        self.register_buffer("ema_win", torch.zeros(E), persistent=True)

        # Stage B2 feed: this layer's elected observer-space rep (``[r]``),
        # captured by ``LuhmannRouter.forward_layer`` on training forwards and
        # cleared on eval forwards so no stale autograd graph leaks.
        self._last_rep: torch.Tensor | None = None

    def clarity_components(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(d, s_pos, s_neg)`` each ``[B, T, E]`` for float32 ``x [B, T, H]``.

        In V4 mode computes the trilinear observer projection; in V5 compact
        mode reads ``x @ a_pos.T`` / ``x @ a_neg.T`` directly (avoiding two
        ``2048x2048`` identity matmuls). With ``cfg.nonlinear_distinction``
        applies the asymmetric Spencer-Brown form
        ``softplus(alpha * z(s_pos)) - beta_neg * softplus(alpha * z(s_neg))``
        so marked inclusion and unmarked exclusion cannot collapse into a
        single linear hyperplane.
        """
        if self.cfg.compact_observers or self.W_q is None or self.W_id is None:
            s_pos = x @ self.a_pos.T
            s_neg = x @ self.a_neg.T
        else:
            w_q = self.W_q.weight
            q = x @ w_q.T
            P = self.a_pos @ w_q.T
            N = self.a_neg @ w_q.T
            U = F.normalize(self.W_id(self.struct_e), dim=-1)
            s_pos = torch.einsum("btr,er,er->bte", q, P, U)
            s_neg = torch.einsum("btr,er,er->bte", q, N, U)
        if self.cfg.nonlinear_distinction:
            alpha = self.cfg.distinction_sharpness
            m_n = _standardize_d(s_pos)
            u_n = _standardize_d(s_neg)
            d = F.softplus(alpha * m_n) - self.cfg.beta_neg * F.softplus(alpha * u_n)
            return d, m_n, u_n
        return s_pos - self.cfg.beta_neg * s_neg, s_pos, s_neg

    def clarity(self, x: torch.Tensor) -> torch.Tensor:
        """Two-sided distinction score ``d [B, T, E]`` for float32 ``x [B, T, H]``."""
        d, _, _ = self.clarity_components(x)
        return d

    def resonance_skip(
        self,
        d: torch.Tensor,
        irritation_in: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Operational-silence gate ``skipped [B, T]`` (bool) for clarity ``d [B, T, E]``.

        When ``cfg.per_token_irritation`` is enabled and ``irritation_in`` is
        supplied, higher lower-layer irritation lowers the silence threshold
        ``tau(L+1) = tau_0 * (1 - kappa_tau_irr * I_L)`` so irritated tokens
        resist operational silencing while calm tokens silence more freely.
        """
        if self.cfg.resonance_threshold <= 0:
            return torch.zeros(d.shape[:-1], dtype=torch.bool, device=d.device)
        tau: float | torch.Tensor = self.cfg.resonance_threshold
        if self.cfg.per_token_irritation and irritation_in is not None:
            irr = (
                irritation_in.to(device=d.device, dtype=d.dtype)
                if torch.is_tensor(irritation_in)
                else float(irritation_in)
            )
            if torch.is_tensor(irr):
                tau = (self.cfg.resonance_threshold * (1.0 - self.cfg.kappa_tau_irr * irr)).clamp_min(0.0)
            else:
                tau = max(0.0, self.cfg.resonance_threshold * (1.0 - self.cfg.kappa_tau_irr * irr))
        return d.amax(dim=-1) < tau

    def causal_fast_memory(
        self,
        dn: torch.Tensor,
        fast_state: FastMemoryState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, FastMemoryState]:
        """Sequence-scoped causal autopoietic memory ``(a_fast, mu_seq, fat_seq, next_state)``.

        Operates identically in ``.train()`` and ``.eval()`` and yields bit-wise
        (within fp32 associative rounding) identical results between parallel
        prefill (``T > 1``) and step-by-step autoregressive decode (``T = 1``).
        """
        B, T, E = dn.shape
        device, dtype = dn.device, dn.dtype
        g = self.cfg.fast_memory_decay
        gt = self.cfg.gamma_tok
        if fast_state is None:
            R_cur = torch.zeros(B, E, E, device=device, dtype=dtype)
            mu0 = torch.zeros(B, E, device=device, dtype=dtype)
            fat0 = torch.zeros(B, E, device=device, dtype=dtype)
        else:
            R_cur = fast_state.R_fast.to(device=device, dtype=dtype)
            mu0 = fast_state.mu.to(device=device, dtype=dtype)
            fat0 = fast_state.fatigue.to(device=device, dtype=dtype)

        pi = torch.softmax(dn, dim=-1)                       # [B, T, E]
        v = pi.detach()                                      # causal trace

        # Strictly causal shifted occupancy mu_seq[t] = g*mu[t-1] + (1-g)*v[t-1]
        v_shift = torch.cat(
            [torch.zeros(B, 1, E, device=device, dtype=dtype), v[:, :-1]],
            dim=1,
        )
        powers = g ** torch.arange(T, device=device, dtype=dtype)
        mu_from_v = decayed_cumsum(
            v_shift * (1.0 - g), g, chunk=self.cfg.fatigue_chunk, dim=-2
        )
        mu_seq = mu0.unsqueeze(1) * powers.view(1, T, 1) + mu_from_v
        mu_end = mu_seq[:, -1] * g + (1.0 - g) * v[:, -1]

        # Strictly causal token fatigue fat_seq[t] = gt*fat[t-1] + (1-gt)*v[t-1]
        fat_powers = gt ** torch.arange(T, device=device, dtype=dtype)
        fat_from_v = decayed_cumsum(
            v_shift * (1.0 - gt), gt, chunk=self.cfg.fatigue_chunk, dim=-2
        )
        fat_seq = fat0.unsqueeze(1) * fat_powers.view(1, T, 1) + fat_from_v
        fat_end = fat_seq[:, -1] * gt + (1.0 - gt) * v[:, -1]

        mode = self.cfg.fast_memory_mode
        if mode == "covariance":
            # Block-causal dual computation: never materializes [B, T, E, E],
            # exact match with step-by-step T=1 recurrence.
            block = min(max(1, self.cfg.fatigue_chunk), 512)
            a_chunks: list[torch.Tensor] = []
            for start in range(0, T, block):
                end = min(start + block, T)
                w = end - start
                pi_b = pi[:, start:end]
                v_b = v[:, start:end]
                mu_b = mu_seq[:, start:end]
                p_b = (g ** torch.arange(w, device=device, dtype=dtype)).view(1, w, 1)
                a_carry = torch.bmm(pi_b, R_cur) * p_b
                if w > 1:
                    idx = torch.arange(w, device=device)
                    diff = idx.unsqueeze(1) - idx.unsqueeze(0) - 1
                    W_b = torch.where(
                        diff >= 0,
                        (1.0 - g) * (g ** diff.clamp_min(0).to(dtype)),
                        torch.zeros((), device=device, dtype=dtype),
                    )
                    sim_v = torch.bmm(pi_b, v_b.transpose(1, 2)) * W_b.unsqueeze(0)
                    sim_mu = torch.bmm(pi_b, mu_b.transpose(1, 2)) * W_b.unsqueeze(0)
                    a_intra = torch.bmm(sim_v, v_b) - torch.bmm(sim_mu, mu_b)
                    a_chunks.append(a_carry + a_intra)
                else:
                    a_chunks.append(a_carry)
                g_tail = ((1.0 - g) * (g ** torch.arange(w - 1, -1, -1, device=device, dtype=dtype))).view(1, w, 1)
                R_cur = (
                    (g ** w) * R_cur
                    + torch.bmm((v_b * g_tail).transpose(1, 2), v_b)
                    - torch.bmm((mu_b * g_tail).transpose(1, 2), mu_b)
                )
            a_fast = torch.cat(a_chunks, dim=1)
        elif mode == "predictive":
            # Luhmannian Erwartungsenttaeuschung (expectation-disappointment):
            # only unexpected transitions reshape R_fast.
            R_base = self.rel_mem_base.to(device=device, dtype=dtype).unsqueeze(0)
            a_list: list[torch.Tensor] = []
            mu_c = mu0
            for t in range(T):
                a_t = torch.bmm(pi[:, t : t + 1], R_cur).squeeze(1)
                a_list.append(a_t)
                q_hat = torch.softmax(
                    torch.bmm(mu_c.unsqueeze(1), R_base + R_cur).squeeze(1), dim=-1
                )
                delta = v[:, t] - q_hat
                dm = delta.unsqueeze(-1) * mu_c.unsqueeze(-2)
                R_cur = g * R_cur + self.cfg.eta_fast * 0.5 * (dm + dm.transpose(-1, -2))
                mu_c = g * mu_c + (1.0 - g) * v[:, t]
            a_fast = torch.stack(a_list, dim=1)
        else:
            a_fast = torch.zeros_like(dn)

        return a_fast, mu_seq, fat_seq, FastMemoryState(R_cur.detach(), mu_end.detach(), fat_end.detach())

    def stage_a_scores(
        self,
        d: torch.Tensor,
        history_mask: torch.Tensor | None = None,
        *,
        fast_affinity: torch.Tensor | None = None,
        fast_mu: torch.Tensor | None = None,
        fast_fatigue: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage A competence score ``s [B, T, E]`` for clarity ``d [B, T, E]``."""
        dn = _standardize_d(d)
        occ = fast_mu if fast_mu is not None else self.ema_win
        s = dn - self.cfg.lam_pop * torch.log1p(occ)
        if self.cfg.eta_affinity != 0.0:
            s = s + self.cfg.eta_affinity * (torch.softmax(dn, dim=-1) @ self.rel_mem)
        if fast_affinity is not None and self.cfg.eta_fast != 0.0:
            s = s + self.cfg.eta_fast * fast_affinity
        if fast_fatigue is not None and self.cfg.causal_fatigue:
            s = s - self.cfg.alpha_f * fast_fatigue
        elif history_mask is not None:
            s = s - self.cfg.alpha_f * decayed_cumsum(
                history_mask,
                self.cfg.gamma_tok,
                self.cfg.fatigue_chunk,
                strict_causal=self.cfg.causal_fatigue,
                normalize=self.cfg.causal_fatigue,
            )
        return s

    def screen(
        self,
        d: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shortlist the ``K = min(cfg.local_candidates, E)`` best experts."""
        s = self.stage_a_scores(d, history_mask=history_mask)
        k = min(self.cfg.local_candidates, s.shape[-1])
        return torch.topk(s, k, dim=-1).indices

    def elect(
        self,
        scores: torch.Tensor,
        cand: torch.Tensor,
        lam_r: float | torch.Tensor,
        target_mass: float | torch.Tensor = 1.0,
        *,
        x: torch.Tensor | None = None,
        stance_feats: torch.Tensor | None = None,
    ) -> ElectResult:
        """Stage B1 election over the shortlist ``cand [B, T, K]``.

        Supports both V4 greedy stance-repulsion (using precomputed ``E x E``
        Gram to avoid the ``160 MiB`` ``[B, T, C, H]`` copy and clamping
        ``1 - lam_r * maxcos >= 0``) and V5 enhancements:
        * Decoupled ``selection_temperature`` vs ``vote_temperature``.
        * Pillar 4 token-conditioned double-contingency eigen-deliberation.
        * Pillar 2 Gram-Schmidt blind-spot residual OMP + optional early halt.
        """
        C = cand.shape[-1]
        k = min(self.cfg.top_k, C)

        # Decouple selection temperature from weight-mixing temperature.
        sel_T = (
            self.cfg.vote_temperature
            if self.cfg.selection_temperature is None
            else self.cfg.selection_temperature
        )
        sel_probs = torch.softmax(scores / sel_T, dim=-1).expand(cand.shape)
        weight_probs = torch.softmax(scores / self.cfg.vote_temperature, dim=-1).expand(cand.shape)

        # Precompute E x E normalized stance Gram ONCE (256 KiB), then gather
        # candidate sub-Gram G_c [B, T, C, C] (3.1 MiB) — eliminates 160 MiB
        # [B, T, C, H] activation spike in both V4 and V5!
        stance_all = F.normalize(self.a_pos, dim=-1)         # [E, H]
        G_all = stance_all @ stance_all.T                    # [E, E]
        G_c = G_all[cand.unsqueeze(-1), cand.unsqueeze(-2)]  # [B, T, C, C]

        # Pillar 4: Token-conditioned double-contingency eigen-deliberation
        eigen_delta: torch.Tensor | None = None
        A_delib: torch.Tensor | None = None
        phi_delib: torch.Tensor | None = None
        if (
            self.cfg.eigen_deliberation_steps > 0
            and stance_feats is not None
            and self.delib_W_st is not None
            and self.delib_W_id is not None
            and self.delib_W_q is not None
            and self.delib_W_k is not None
        ):
            e_c = self.struct_e[cand]                        # [B, T, C, ri]
            phi_delib = self.delib_W_st(stance_feats) + self.delib_W_id(e_c)
            Q_d = self.delib_W_q(phi_delib)
            K_d = self.delib_W_k(torch.cat([phi_delib, e_c], dim=-1))
            attn_logits = (
                torch.matmul(Q_d, K_d.transpose(-1, -2))
                / math.sqrt(self.cfg.deliberation_dim)
                - self.cfg.eigen_red_beta * G_c
            )
            A_delib = torch.softmax(attn_logits, dim=-1)     # [B, T, C, C]
            p0 = sel_probs
            p = p0
            alpha = self.cfg.eigen_alpha
            tiny = torch.finfo(p.dtype).tiny
            log_p0 = p0.clamp_min(tiny).log()
            halted = torch.zeros(cand.shape[:-1], dtype=torch.bool, device=cand.device)
            eigen_delta = torch.zeros(cand.shape[:-1], dtype=p.dtype, device=cand.device)
            for _ in range(self.cfg.eigen_deliberation_steps):
                # Geometric (log-space) contractive eigen-update:
                # p_{m+1} ∝ p_0^(1-α) · (p_m A)^α. Unlike additive mixing,
                # 0.2% probability spillover from rank-1 onto rank-35 cannot
                # swamp rank-7/8 experts that still hold strong clarity.
                peer_msg = torch.matmul(p.unsqueeze(-2), A_delib).squeeze(-2)
                p_next = torch.softmax(
                    (1.0 - alpha) * log_p0 + alpha * peer_msg.clamp_min(tiny).log(),
                    dim=-1,
                )
                delta = 0.5 * (p_next - p).abs().sum(dim=-1)
                active = ~halted
                p = torch.where(active.unsqueeze(-1), p_next, p)
                eigen_delta = torch.where(active, delta, eigen_delta)
                if self.cfg.eigen_halt_tol > 0.0:
                    halted = halted | (delta < self.cfg.eigen_halt_tol)
            sel_probs = p
            if self.cfg.eigen_weight_dispatch:
                # Rescale eigen-consensus log-probs to match cand_scores'
                # per-token std before applying vote_temperature: preserves
                # live gradients into delib_W_* without over-flattening
                # committee weights (which inflated h_mean 0.91 -> 0.97).
                log_p = p.clamp_min(tiny).log()
                lp_std = log_p.std(dim=-1, keepdim=True).clamp_min(1e-6)
                s_std = scores.detach().std(dim=-1, keepdim=True).clamp_min(1e-6)
                log_p_scaled = (log_p - log_p.mean(dim=-1, keepdim=True)) * (s_std / lp_std)
                weight_probs = torch.softmax(
                    log_p_scaled / self.cfg.vote_temperature,
                    dim=-1,
                )

        # Peer election inside the shortlist.
        if not self.cfg.compact_observers and self.W_q is not None:
            P_all = self.a_pos @ self.W_q.weight.T           # [E, r]
            Pc = P_all[cand]                                 # [B, T, K, r]
            L0_local = Pc @ Pc.transpose(-1, -2) / math.sqrt(self.cfg.observer_dim)
            rep_slot = L0_local.mean(dim=-2).argmax(-1)      # [B, T]
            r = Pc.shape[-1]
            rep_state = Pc.gather(
                -2, rep_slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, r)
            ).squeeze(-2)
        else:
            endorse = A_delib.mean(dim=-2) if A_delib is not None else G_c.mean(dim=-2)
            rep_slot = endorse.argmax(-1)
            rep_src = phi_delib if phi_delib is not None else self.struct_e[cand]
            r = rep_src.shape[-1]
            rep_state = rep_src.gather(
                -2, rep_slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, r)
            ).squeeze(-2)
        rep_idx = cand.gather(-1, rep_slot.unsqueeze(-1)).reshape(-1)  # [B*T]

        # Election: Pillar 2b Gram-Schmidt Blind-Spot OMP vs V4 greedy maxcos.
        picked = torch.zeros(cand.shape, dtype=torch.bool, device=cand.device)
        sel: list[torch.Tensor] = []
        blind_spot_residual: torch.Tensor | None = None
        halt_masks: list[torch.Tensor] | None = (
            [] if (self.cfg.blind_spot_omp and self.cfg.blind_spot_halt_tol > 0.0) else None
        )

        if self.cfg.blind_spot_omp and x is not None:
            x_hat = F.normalize(x.to(stance_all.dtype), dim=-1)
            c0 = (x_hat @ stance_all.T).gather(-1, cand)     # [B, T, C]
            res_c = c0
            rho = torch.ones(cand.shape[:-1], dtype=c0.dtype, device=cand.device)
            u_cols: list[torch.Tensor] = []
            lam_b = (
                lam_r.to(device=cand.device, dtype=sel_probs.dtype).clamp(0.0, 1.0).unsqueeze(-1)
                if torch.is_tensor(lam_r)
                else min(max(float(lam_r), 0.0), 1.0)
            )
            for i in range(k):
                if i == 0:
                    adj = sel_probs
                else:
                    blind_p = torch.softmax(res_c / sel_T, dim=-1)
                    adj = (1.0 - lam_b) * sel_probs + lam_b * blind_p
                    adj = adj.masked_fill(picked, float("-inf"))
                slot = adj.argmax(-1)                        # [B, T]
                sel.append(slot)
                picked = picked | F.one_hot(slot, C).bool()
                if halt_masks is not None:
                    if i >= self.cfg.min_active_experts:
                        halt_masks.append(rho < self.cfg.blind_spot_halt_tol)
                    else:
                        halt_masks.append(torch.zeros_like(rho, dtype=torch.bool))
                # Gram-Schmidt orthogonalization strictly in [B, T, C]
                g = G_c.gather(
                    -1, slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, C, 1)
                ).squeeze(-1)
                num = g
                norm_sq = torch.ones_like(rho)
                for u_m in u_cols:
                    r_m = u_m.gather(-1, slot.unsqueeze(-1)).squeeze(-1)
                    num = num - u_m * r_m.unsqueeze(-1)
                    norm_sq = norm_sq - r_m * r_m
                inv_norm = norm_sq.clamp_min(1e-6).rsqrt()
                u_j = num * inv_norm.unsqueeze(-1)
                alpha_j = res_c.gather(-1, slot.unsqueeze(-1)).squeeze(-1) * inv_norm
                res_c = res_c - alpha_j.unsqueeze(-1) * u_j
                rho = (rho - alpha_j * alpha_j).clamp(0.0, 1.0)
                u_cols.append(u_j)
            blind_spot_residual = rho
        else:
            maxcos = torch.zeros_like(sel_probs)
            lam_eff = (
                lam_r.to(device=cand.device, dtype=sel_probs.dtype).unsqueeze(-1)
                if torch.is_tensor(lam_r)
                else float(lam_r)
            )
            for i in range(k):
                adj = (
                    sel_probs
                    if i == 0
                    else sel_probs * (1.0 - lam_eff * maxcos).clamp_min(0.0)
                )
                if i:
                    adj = adj.masked_fill(picked, float("-inf"))
                slot = adj.argmax(-1)
                sel.append(slot)
                picked = picked | F.one_hot(slot, C).bool()
                if i + 1 < k:
                    cos_row = G_c.gather(
                        -1, slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, C, 1)
                    ).squeeze(-1)
                    maxcos = torch.maximum(maxcos, cos_row)

        sel_slots = torch.stack(sel, dim=-1)
        expert_idx = cand.gather(-1, sel_slots)
        probs_sel = weight_probs.gather(-1, sel_slots)
        if halt_masks is not None:
            keep = (~torch.stack(halt_masks, dim=-1)).to(probs_sel.dtype)
            probs_sel = probs_sel * keep
        mass = target_mass.unsqueeze(-1) if torch.is_tensor(target_mass) else target_mass
        tiny = torch.finfo(probs_sel.dtype).tiny
        weights = probs_sel / probs_sel.sum(dim=-1, keepdim=True).clamp_min(tiny) * mass
        return ElectResult(
            expert_idx,
            weights,
            rep_idx,
            rep_state,
            _norm_entropy(weights),
            blind_spot_residual,
            eigen_delta,
        )

    def update_ema_win(
        self,
        expert_idx: torch.Tensor,
        *,
        stationary: bool | None = None,
    ) -> None:
        """Fold one batch of selections ``expert_idx [.., k]`` into ``ema_win``.

        When ``stationary`` is True (or ``cfg.normalize_memory_updates``),
        applies the true bounded EMA ``ema_win * decay + (1 - decay) * share``
        so ``sum(ema_win) <= 1`` regardless of step count.
        """
        n = expert_idx.numel()
        if n == 0:
            return
        counts = torch.bincount(expert_idx.reshape(-1), minlength=self.cfg.num_experts)
        share = counts.to(self.ema_win.dtype) / n
        use_stat = self.cfg.normalize_memory_updates if stationary is None else stationary
        if use_stat:
            self.ema_win = self.ema_win.mul(self.cfg.ema_win_decay).add(
                share, alpha=1.0 - self.cfg.ema_win_decay
            )
        else:
            self.ema_win = self.ema_win.mul(self.cfg.ema_win_decay).add(share)

    @torch.no_grad()
    def observe_update(
        self,
        votes: torch.Tensor,
        *,
        normalize: bool | None = None,
    ) -> None:
        """Fold co-observation ``votes [.., E]`` into the alliance memory.

        When ``normalize`` is True (or ``cfg.normalize_memory_updates``), divides
        ``Vᵀ V`` by the number of token rows ``N`` so the update is invariant to
        chunk/sequence length (matching prefill ``T=512`` with decode ``T=1``)
        and strictly bounded.
        """
        flat = votes.reshape(-1, self.cfg.num_experts).to(self.rel_mem.dtype)
        n_rows = flat.shape[0]
        if n_rows == 0:
            return
        m = flat.T @ flat
        use_norm = self.cfg.normalize_memory_updates if normalize is None else normalize
        if use_norm:
            m = m / n_rows
        m = (m + m.T) / 2
        self.rel_mem = self.rel_mem.mul(self.cfg.gamma_rel).add(
            m, alpha=self.cfg.eta_rel
        )

    @torch.no_grad()
    def reset_session(self, *, reset_ema: bool = False) -> None:
        """Restore ``rel_mem`` from ``rel_mem_base`` bitwise (and optionally zero ``ema_win``)."""
        self.rel_mem.copy_(self.rel_mem_base)
        if reset_ema:
            self.ema_win.zero_()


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
    ``irritation [B, T]`` is ``I_L``: the normalized entropy of each row's
    renormalized ``weights``, the committee uncertainty handed to the next
    layer's repulsion. A silent row's value is the **pre-zeroing** committee
    entropy — the election computed it before the resonance gate zeroed that
    row's weights — so it is not zero there and describes a committee that was
    never dispatched. Consumers must mask it on ``skipped``, exactly as they
    mask ``expert_idx``.
    """

    expert_idx: torch.Tensor
    weights: torch.Tensor
    skipped: torch.Tensor
    irritation: torch.Tensor
    fast_state: FastMemoryState | None = None
    blind_spot_residual: torch.Tensor | None = None
    eigen_delta: torch.Tensor | None = None


class ElectResult(NamedTuple):
    """Stage B1 election outcome for a ``[B, T]`` token grid."""

    expert_idx: torch.Tensor
    weights: torch.Tensor
    rep_idx: torch.Tensor
    rep_state: torch.Tensor
    entropy: torch.Tensor
    blind_spot_residual: torch.Tensor | None = None
    eigen_delta: torch.Tensor | None = None


class CompetenceSenate(nn.Module):
    """Stage B2: the training-only 40-member cross-layer Competence Senate.

    Gathers the ``num_hidden_layers`` peer-elected layer representatives —
    one ``observer_dim``-wide rep state per layer, from :meth:`elect` — into a
    senate attention ``L0 = softmax(Q Kvᵀ / sqrt(r))`` with ``Q = S·W_q`` and
    ``Kv = [S ‖ band_emb]·W_k`` (spec ``K = [S_40 ‖ E_40]·W_k``). The
    specialization loss penalizes duplicate capability overlap only between
    *different* depth bands (:meth:`FerdConfig.depth_band`: 0-9 syntactic,
    10-27 semantic, 28-39 reasoning): attention-weighted
    ``relu(cos − cfg.senate_margin)`` over cross-band pairs. ``L0`` weights the
    penalty entrywise so the attention draw carries gradients into ``W_q`` /
    ``W_k`` and, through the reps, into every pack's ``a_pos`` — that gradient
    is what bakes cross-layer band specialization into the dual poles. The
    cross-band mask is symmetric and the penalty is symmetric in ``i, j``, so
    the mean over ordered pairs already weights each unordered pair by
    ``L0[i, j] + L0[j, i]``. Within-band overlap is deliberately **not**
    penalized: layers sharing a band should share capability.

    ``forward`` returns ``None`` unless ``self.training``: at inference the
    senate never runs, giving zero cross-layer cost and blocking.
    """

    band_emb_dim = 8

    def __init__(self, cfg: FerdConfig) -> None:
        super().__init__()
        self.cfg = cfg
        r = cfg.observer_dim
        self.W_q = nn.Linear(r, r, bias=False)
        self.W_k = nn.Linear(r + self.band_emb_dim, r, bias=False)
        # E_40: fixed per-layer band identity, never trained; a buffer so it
        # checkpoints and moves with the module.
        self.register_buffer(
            "band_emb",
            torch.randn(cfg.num_hidden_layers, self.band_emb_dim) * 0.1,
            persistent=True,
        )
        bands = [cfg.depth_band(i) for i in range(cfg.num_hidden_layers)]
        cross = torch.tensor(
            [
                [i != j and bands[i] != bands[j]
                 for j in range(cfg.num_hidden_layers)]
                for i in range(cfg.num_hidden_layers)
            ],
            dtype=torch.bool,
        )
        self.register_buffer("cross_mask", cross, persistent=False)

    def forward(self, reps: torch.Tensor) -> torch.Tensor | None:
        """Band-specialization loss for the stacked reps ``reps [L, r]``.

        ``L`` must equal ``cfg.num_hidden_layers`` and ``r`` ``cfg.observer_dim``
        (the stack of per-layer ``_last_rep`` captures). ``None`` in eval mode,
        and ``None`` when the config has a single depth band (e.g. a 4-layer
        debug config: all ``num_hidden_layers <= 10`` layers are ``syntactic``),
        where the cross-band mask is empty and the mean would be NaN. Otherwise
        the mean over cross-band pairs of ``relu(cos − cfg.senate_margin)``
        scaled by the senate attention ``L0``.
        """
        if not self.training:
            return None
        if not bool(self.cross_mask.any()):
            return None                             # single-band config: no pairs
        r = reps.shape[-1]
        Q = reps @ self.W_q.weight.T
        Kv = torch.cat([reps, self.band_emb], dim=-1) @ self.W_k.weight.T
        L0 = torch.softmax(Q @ Kv.T / math.sqrt(r), dim=-1)
        unit = F.normalize(reps, dim=-1)
        cos = unit @ unit.T
        pen = F.relu(cos - self.cfg.senate_margin) * L0
        return pen[self.cross_mask].mean()


class LuhmannRouter(nn.Module):
    """Per-layer observer packs plus the selective-resonance gate.

    Args:
        cfg: shared :class:`FerdConfig`; ``num_hidden_layers`` and ``top_k`` are
            read.

    ``forward_layer`` runs the full non-stock pipeline: clarity → resonance
    gate → Stage A screen → Stage B1 election, with :meth:`lambda_repulsion`
    setting the election's repulsion strength from the previous layer's
    irritation. Each routed token's committee is then written back to that
    layer's memories — ``ema_win`` (win-rate prior) and ``rel_mem`` (alliance
    memory) — which is what makes the next forward pass a different observer.
    Set ``session_memory = False`` to score without those writes (the regime
    co-adaptation trains in). With ``cfg.stock_router`` the observer stack is bypassed entirely and the
    layer replays the native top-``top_k`` routing bit-exactly — no gate, no
    screen, no election, no memory updates. :meth:`reset_session` restores every
    pack's session memory and zeroes the silence counters.

    During training, ``forward_layer`` additionally captures each layer's
    elected rep into ``pack._last_rep`` so :meth:`senate_loss` can run the
    Stage B2 :class:`CompetenceSenate` across the layers; eval forwards capture
    nothing (the attribute is cleared) and ``senate_loss()`` returns ``None``,
    so inference carries zero cross-layer cost.
    """

    def __init__(self, cfg: FerdConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.packs = nn.ModuleList(
            LuhmannObserverPack(cfg) for _ in range(cfg.num_hidden_layers)
        )
        self.senate = CompetenceSenate(cfg)
        self._silence_skips = 0
        self._routed_tokens = 0
        # Session-memory writes (``observe_update``/``update_ema_win``) fire
        # in train *and* eval forwards — the eval write-back is the chat
        # memory contract. Co-adaptation training scores with them frozen
        # (``LuhmannRouter.session_memory = False``) so a micro-batch never
        # mutates the hierarchy it is fitting; see train_coadapt._make_router.
        self.session_memory = True

    def lambda_repulsion(
        self,
        layer: int,
        irritation_in: torch.Tensor | float | None,
    ) -> float | torch.Tensor:
        """Stance-repulsion / blind-spot strength for ``layer``'s election.

        Accepts either a scalar float or a per-token ``[B, T]`` irritation
        tensor (zero GPU→CPU sync, 100% causal per token).
        """
        base = self.cfg.lambda_blind if self.cfg.blind_spot_omp else self.cfg.lambda_repulse
        if layer == 0 or irritation_in is None or not self.cfg.irritation_coupling:
            return base
        if torch.is_tensor(irritation_in) and irritation_in.ndim > 0:
            return base * (1.0 + self.cfg.beta_irr * irritation_in.detach())
        val = float(irritation_in.detach()) if torch.is_tensor(irritation_in) else float(irritation_in)
        return base * (1.0 + self.cfg.beta_irr * val)

    def forward_layer(
        self,
        layer: int,
        x: torch.Tensor,
        *,
        history_mask: torch.Tensor | None = None,
        stock_probs: torch.Tensor | None = None,
        irritation_in: torch.Tensor | float | None = None,
        fast_state: FastMemoryState | None = None,
    ) -> LayerRoute:
        """Route float32 ``x [B, T, H]`` through ``layer``'s observer pack."""
        pack = self.packs[layer]
        k = self.cfg.top_k

        if self.cfg.stock_router:
            if stock_probs is None:
                raise ValueError(
                    "stock_router requires stock_probs (post-softmax probabilities)"
                )
            top = torch.topk(stock_probs, k, dim=-1)
            weights = top.values / top.values.sum(dim=-1, keepdim=True)
            skipped = torch.zeros(
                stock_probs.shape[:-1], dtype=torch.bool, device=stock_probs.device
            )
            pack._last_rep = None       # stock mode elects nothing: no senate feed
            self._routed_tokens += int(skipped.numel())
            return LayerRoute(top.indices, weights, skipped, _norm_entropy(weights))

        d, s_pos, s_neg = pack.clarity_components(x)
        dn = _standardize_d(d)
        skipped = pack.resonance_skip(dn, irritation_in=irritation_in)
        skips = int(skipped.sum())                       # the only device->host sync
        routed_n = skipped.numel() - skips
        self._silence_skips += skips
        self._routed_tokens += routed_n

        if routed_n == 0:
            prefix = d.shape[:-1]
            empty_idx = torch.zeros(prefix + (0,), dtype=torch.long, device=d.device)
            empty_w = torch.zeros(prefix + (0,), dtype=torch.float32, device=d.device)
            irritation = torch.zeros(prefix, dtype=torch.float32, device=d.device)
            pack._last_rep = None
            return LayerRoute(empty_idx, empty_w, skipped, irritation, fast_state)

        # Pillar 1: Sequence-scoped causal fast memory (identical train == eval)
        fast_aff = fast_mu = fast_fat = next_fast = None
        if self.cfg.fast_memory_mode != "off":
            fast_aff, fast_mu, fast_fat, next_fast = pack.causal_fast_memory(
                dn, fast_state=fast_state
            )

        # Stage A screen
        s = pack.stage_a_scores(
            d,
            history_mask=history_mask,
            fast_affinity=fast_aff,
            fast_mu=fast_mu,
            fast_fatigue=fast_fat,
        )
        n_cand = min(self.cfg.local_candidates, s.shape[-1])
        cand = torch.topk(s, n_cand, dim=-1).indices
        cand_scores = s.gather(-1, cand)
        if stock_probs is not None:
            target_mass = torch.topk(stock_probs, k, dim=-1).values.sum(dim=-1)
        else:
            target_mass = 1.0
        lam_r = self.lambda_repulsion(layer, irritation_in)

        # Build compact 5-D per-candidate token-conditioned stances for Pillar 4
        stance_feats: torch.Tensor | None = None
        if self.cfg.eigen_deliberation_steps > 0:
            dn_c = dn.gather(-1, cand)
            mp_c = _standardize_d(s_pos).gather(-1, cand)
            mn_c = _standardize_d(s_neg).gather(-1, cand)
            if fast_mu is not None:
                occ_c = fast_mu.gather(-1, cand)
            else:
                occ_c = pack.ema_win[cand]
            if fast_aff is not None:
                aff_c = fast_aff.gather(-1, cand)
            else:
                aff_c = torch.zeros_like(dn_c)
            stance_feats = torch.stack([dn_c, mp_c, mn_c, occ_c, aff_c], dim=-1)

        res = pack.elect(
            cand_scores,
            cand,
            lam_r,
            target_mass,
            x=x,
            stance_feats=stance_feats,
        )

        if self.training:
            pack._last_rep = res.rep_state.mean(dim=(0, 1))
        else:
            pack._last_rep = None

        weights = res.weights * (~skipped).unsqueeze(-1)
        # Pillar 3: Per-token causal excess-ambiguity irritation on device
        if self.cfg.per_token_irritation:
            sel_T = (
                1.0
                if self.cfg.selection_temperature is None
                else self.cfg.selection_temperature
            )
            h_stage_a = _norm_entropy(torch.softmax(cand_scores / sel_T, dim=-1))
            irr = h_stage_a
            if res.blind_spot_residual is not None:
                irr = 0.5 * irr + 0.5 * res.blind_spot_residual
            if res.eigen_delta is not None:
                irr = (0.75 * irr + 0.25 * res.eigen_delta).clamp(0.0, 1.0)
            irritation_out = irr.clamp(0.0, 1.0)
        else:
            irritation_out = res.entropy

        # Session-memory writes (disabled when fast_memory_mode handles sequence
        # closure functionally or when session_memory is explicitly False).
        sel = res.expert_idx[~skipped]                       # [n_routed, k]
        if self.session_memory and self.cfg.fast_memory_mode == "off":
            votes = F.one_hot(sel, self.cfg.num_experts).sum(dim=1).float()
            pack.observe_update(votes)
            pack.update_ema_win(sel)
        return LayerRoute(
            res.expert_idx,
            weights,
            skipped,
            irritation_out,
            next_fast,
            res.blind_spot_residual,
            res.eigen_delta,
        )

    def senate_loss(self) -> torch.Tensor | None:
        """Stage B2 cross-layer specialization loss for the last forward pass.

        ``cfg.senate_loss_coef * self.senate(stack of per-layer ``_last_rep``)``:
        stacking the ``[observer_dim]`` reps into ``[num_hidden_layers, r]``
        keeps the autograd graph alive down to every pack's ``a_pos`` — the
        reps are gathered poles — which is how the band-specialization penalty
        bakes cross-layer differentiation into the dual poles. Returns ``None``
        when the router is not training or when any layer's most recent forward
        produced no rep (eval forward, stock mode, or a fully silent grid): the
        senate needs all ``num_hidden_layers`` members, so the loss is
        all-or-nothing by construction.
        """
        if not self.training:
            return None
        reps = [pack._last_rep for pack in self.packs]
        if any(rep is None for rep in reps):
            return None
        loss = self.senate(torch.stack(reps))
        if loss is None:
            return None
        return self.cfg.senate_loss_coef * loss

    def reset_session(self, *, reset_ema: bool = False) -> None:
        """Drop every pack's session memory and zero the router counters.

        ``rel_mem`` returns to ``rel_mem_base`` bitwise in every layer and the
        silence counters restart. Pass ``reset_ema=True`` to also zero
        ``ema_win`` for bit-exact train/eval regime resets.
        """
        for pack in self.packs:
            pack.reset_session(reset_ema=reset_ema)
        self._silence_skips = 0
        self._routed_tokens = 0

    def stats(self) -> dict[str, float]:
        """Router counters: ``silence_skips``, ``routed_tokens``, ``silence_skip_rate``."""
        skips = self._silence_skips
        routed = self._routed_tokens
        return {
            "silence_skips": skips,
            "routed_tokens": routed,
            "silence_skip_rate": skips / max(1, skips + routed),
        }
