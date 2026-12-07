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
) -> torch.Tensor:
    """Causal geometric prefix sum ``F[t] = mask[t] + gamma * F[t - 1]`` along ``dim``.

    Args:
        mask: per-position event mass; non-float masks are read as float32.
        gamma: per-step decay in ``[0, 1)``.
        chunk: scan window; positions past one window carry into the next.
        dim: axis to scan (negative dims allowed); the default ``-2`` is the
            token axis of a ``[B, T, E]`` history mask.

    Returns:
        Float tensor of ``mask``'s shape holding the decayed running total.

    The closed form of this recurrence is a ``[T, T]`` lower-triangular geometric
    matrix, which the chunked scan never materializes: only one ``chunk``-wide
    window is ever live, so memory stays ``O(mask)`` for any sequence length.
    Inside a window the recurrence resolves by a ``log2(chunk)``-step parallel
    scan — each step adds the value ``step`` positions back scaled by
    ``gamma ** step`` — which is exact for the geometric kernel and avoids the
    ``gamma ** -t`` rescaling that overflows once ``gamma < 1`` and the window is
    long. Scanning is causal: position ``t`` only ever sees ``mask[.., t, ..]``
    and its past.
    """
    assert chunk >= 1, f"chunk must be >= 1, got {chunk}"
    if not mask.is_floating_point():
        mask = mask.to(torch.float32)
    if dim < 0:
        dim += mask.dim()
    total = mask.shape[dim]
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
        # by W_id into observer space to give the unit signature u_e. Start all
        # experts at one shared signature plus small noise: after normalize the
        # u_e stay one common direction, so fresh clarity is a scaled readout
        # of the poles — differentiation is learned, not accidental.
        self.struct_e = nn.Parameter(torch.ones(E, ri) + 0.05 * torch.randn(E, ri))

        self.W_q = nn.Linear(H, od, bias=False)
        self.W_id = nn.Linear(ri, od, bias=False)
        # Isometric observation maps: W_qᵀW_q (resp. W_idᵀ...) is an orthogonal
        # projection, never a scrambling random matrix. With the shared
        # signature this makes clarity = <x, a_pos − β·a_neg>/√od exactly when
        # od == H; when od < H it is the same field confined to a rank-od
        # subspace, and nothing more can be asked of it.
        def _iso(out: int, inn: int) -> torch.Tensor:
            w = torch.zeros(out, inn)
            k = min(out, inn)
            w[range(k), range(k)] = 1.0
            return w
        with torch.no_grad():
            self.W_q.weight.copy_(_iso(od, H))
            self.W_id.weight.copy_(_iso(od, ri))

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

        # Stage B2 feed: this layer's elected observer-space rep (``[r]``),
        # captured by ``LuhmannRouter.forward_layer`` on training forwards and
        # cleared on eval forwards so no stale autograd graph leaks.
        self._last_rep: torch.Tensor | None = None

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

    def stage_a_scores(
        self,
        d: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage A competence score ``s [B, T, E]`` for clarity ``d [B, T, E]``.

        ``s = dn - lam_pop * log1p(ema_win) + eta_affinity * softmax(dn) @
        rel_mem - alpha_f * decayed_cumsum(history_mask, gamma_tok,
        fatigue_chunk)``, where ``dn = _standardize_d(d)`` is the clarity z-scored
        per token. Standardizing first is what makes the gate, the affinity
        softmax and the prior penalties commensurable: raw clarity can ride at
        any scale the poles land on, and none of these terms should inherit that
        scale. Clarity alone answers "does this distinction fit this token";
        competence also has to ask what that distinction has already cost the
        system:

        * ``- lam_pop * log1p(ema_win)`` — the popularity prior. An expert with a
          high streaming win rate is discounted, logarithmically so the penalty
          stays bounded while the win counter grows.
        * ``+ eta_affinity * softmax(d) @ rel_mem`` — autopoietic alliance
          affinity: this token's own probable-expert distribution reads
          ``rel_mem``, so past co-observation reshapes which distinctions are
          worth marking now. Only ``rel_mem`` carries the alliance signal; ``m``
          is an identity-space signature, not comparable with ``d``, and is never
          dotted against it.
        * ``- alpha_f * decayed_cumsum(history_mask, ...)`` — causal token
          fatigue. ``history_mask [B, T, E]`` holds ``1.0`` where an expert won
          that token slot; the geometric scan along the token axis charges an
          expert for re-entering its own recent wins, and position ``t`` sees
          only ``<= t``, so scores stay correct as a stream is appended.

        The affinity term is skipped when ``eta_affinity == 0`` (no zero-weighted
        matmul in the autograd graph) and the fatigue term only exists when
        ``history_mask`` is supplied.
        """
        d = _standardize_d(d)
        s = d - self.cfg.lam_pop * torch.log1p(self.ema_win)
        if self.cfg.eta_affinity != 0.0:
            s = s + self.cfg.eta_affinity * (torch.softmax(d, dim=-1) @ self.rel_mem)
        if history_mask is not None:
            s = s - self.cfg.alpha_f * decayed_cumsum(
                history_mask, self.cfg.gamma_tok, self.cfg.fatigue_chunk
            )
        return s

    def screen(
        self,
        d: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shortlist the ``K = min(cfg.local_candidates, E)`` best experts.

        Returns ``LongTensor [B, T, K]`` of expert ids ranked by
        :meth:`stage_a_scores` — the local candidate set Stage B1 elects from.
        ``torch.topk`` picks each row's ``K`` highest-scoring experts, so ids are
        distinct within a row: no expert is a candidate twice for one token.
        """
        s = self.stage_a_scores(d, history_mask=history_mask)
        k = min(self.cfg.local_candidates, s.shape[-1])
        return torch.topk(s, k, dim=-1).indices

    def elect(
        self,
        scores: torch.Tensor,
        cand: torch.Tensor,
        lam_r: float,
        target_mass: float | torch.Tensor = 1.0,
    ) -> ElectResult:
        """Stage B1 election over the shortlist ``cand [B, T, K]``.

        ``scores [B, T, K]`` are the Stage A scores of each candidate slot.
        The election seats ``min(cfg.top_k, K)`` winners:

        * **Peer election.** ``P_all = a_pos @ W_q.weight.T`` puts every
          expert's marked pole in observer space once, and ``Pc = P_all[cand]``
          gathers the candidate rows; the normalized Gram
          ``L0_local = Pc Pcᵀ / sqrt(observer_dim)`` is averaged over
          candidate slots into an endorsement score, and the best-endorsed
          candidate is the row's representative (``rep_idx``, ``rep_state``).
        * **Stance repulsion.** ``torch.softmax(scores)``, ``probs``, are the
          committee probabilities. Greedy picks rank
          ``adj = probs * (1 - lam_r * maxcos)``, where ``maxcos`` is the
          largest cosine between the candidate's normalized ``a_pos`` stance
          and the stances already picked. The first pick is unpenalized and a
          picked slot is never picked again, so a duplicate stance loses its
          seat to the next distinct perspective.
        * **Weights.** The selected committee probs renormalize to
          ``target_mass`` — a float, or a ``[B, T]`` per-token tensor holding
          the stock router's top-``top_k`` mass — so routed energy stays at
          the stock level.
        * **Entropy.** ``entropy [B, T]`` is the normalized Shannon entropy
          of the renormalized selected weights (``/ log k``): this layer's
          irritation ``I_L`` for the next layer's repulsion.
        """
        # Committee probs live on the candidate grid; scores may carry fewer
        # leading dims, so broadcast them onto cand's shape. cfg.vote_temperature
        # (calibrated to stock top-k sharpness) divides the scores first: at
        # stage-A scales the raw softmax lands near uniform 1/K, seating eight
        # near-tied experts at equal weight.
        probs = torch.softmax(scores / self.cfg.vote_temperature,
                              dim=-1).expand(cand.shape)

        # Peer election inside the shortlist. Every expert's marked pole goes to
        # observer space once (E × r), then only the r-wide rows are gathered at
        # the candidate slots: gathering [B, T, K, r] beats gathering the H-wide
        # a_pos rows and matmul-ing them, and scores the identical poles.
        P_all = self.a_pos @ self.W_q.weight.T               # [E, r]
        Pc = P_all[cand]                                     # [B, T, K, r]
        L0_local = Pc @ Pc.transpose(-1, -2) / math.sqrt(self.cfg.observer_dim)
        rep_slot = L0_local.mean(dim=-2).argmax(-1)          # [B, T]
        rep_idx = cand.gather(-1, rep_slot.unsqueeze(-1)).reshape(-1)  # [B*T]
        r = Pc.shape[-1]
        rep_state = Pc.gather(
            -2, rep_slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, r)
        ).squeeze(-2)

        # Greedy top-k with multiplicative stance repulsion. Stances live in
        # hidden space; only their cosines matter, so the dimension is free, and
        # the normalized table is built once per call and gathered per slot.
        stance_all = F.normalize(self.a_pos, dim=-1)         # [E, H]
        stance_c = stance_all[cand]                          # [B, T, K, H]
        h = stance_c.shape[-1]
        k = min(self.cfg.top_k, cand.shape[-1])
        picked = torch.zeros(cand.shape, dtype=torch.bool, device=cand.device)
        maxcos = torch.zeros_like(probs)
        sel: list[torch.Tensor] = []
        for i in range(k):
            adj = probs if i == 0 else probs * (1.0 - lam_r * maxcos)
            if i:
                adj = adj.masked_fill(picked, float("-inf"))   # never re-pick
            slot = adj.argmax(-1)
            sel.append(slot)
            picked = picked | F.one_hot(slot, cand.shape[-1]).bool()
            if i + 1 < k:                                   # stance overlap for later rounds
                st = stance_c.gather(
                    -2, slot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, h)
                )
                maxcos = torch.maximum(maxcos, (stance_c @ st.transpose(-1, -2)).squeeze(-1))
        sel_slots = torch.stack(sel, dim=-1)

        expert_idx = cand.gather(-1, sel_slots)
        probs_sel = probs.gather(-1, sel_slots)
        # A per-token target mass lives on the [B, T] grid; lift it onto k.
        mass = target_mass.unsqueeze(-1) if torch.is_tensor(target_mass) else target_mass
        weights = probs_sel / probs_sel.sum(dim=-1, keepdim=True) * mass
        return ElectResult(expert_idx, weights, rep_idx, rep_state, _norm_entropy(weights))

    def update_ema_win(self, expert_idx: torch.Tensor) -> None:
        """Fold one batch of selections ``expert_idx [.., k]`` into ``ema_win``.

        ``ema_win <- ema_win * cfg.ema_win_decay + bincount(counts per token)``:
        every assignment slot contributes ``1 / expert_idx.numel()``, so
        ``ema_win[e]`` is the decayed share of assignment slots expert ``e`` won
        — batch-, length- and ``k``-invariant, and summing to 1 over experts for a
        fresh buffer. ``ema_win_decay < 1`` lets a long chat forget early wins;
        ``1.0`` makes the buffer a plain running mean of slot shares. The shape
        is ``[.., k]`` with arbitrary leading dims — the router hands it only
        the routed rows, ``[n_routed, k]`` — since the count flattens them all.
        """
        n = expert_idx.numel()
        if n == 0:
            return                                  # fully silent grid selects nothing
        counts = torch.bincount(expert_idx.reshape(-1), minlength=self.cfg.num_experts)
        # out-of-place: stage A read ema_win under grad; keep its saved
        # version intact (see observe_update).
        self.ema_win = self.ema_win.mul(self.cfg.ema_win_decay).add(
            counts.to(self.ema_win.dtype) / n)

    @torch.no_grad()
    def observe_update(self, votes: torch.Tensor) -> None:
        """Fold co-observation ``votes [.., E]`` into the alliance memory.

        ``rel_mem <- cfg.gamma_rel * rel_mem + cfg.eta_rel * sym(Vᵀ V)`` with
        ``V`` the votes flattened to ``[rows, E]``, so the ``E × E`` update is
        the sum of every row's outer product: experts observed on the same token
        strengthen their link, and ``gamma_rel < 1`` keeps that link bounded
        over a long chat instead of growing without limit. ``sym(M) = (M + Mᵀ) / 2``
        is the symmetrization, so ``rel_mem`` stays exactly symmetric — alliance
        is a relation, not a direction — and :meth:`stage_a_scores`' affinity
        term reads the same value in both slots.

        ``votes`` may be hard (one-hot rows of a selection) or soft (probability
        rows); both reduce to the same co-occurrence sum. This is a streaming
        memory write, never part of the autograd graph, hence ``no_grad``.
        """
        flat = votes.reshape(-1, self.cfg.num_experts).to(self.rel_mem.dtype)
        m = flat.T @ flat
        m = (m + m.T) / 2
        # out-of-place: stage A's affinity matmul saved the previous
        # rel_mem for backward; an in-place write bumps its version and
        # breaks training backward / checkpoint recompute.
        self.rel_mem = self.rel_mem.mul(self.cfg.gamma_rel).add(
            m, alpha=self.cfg.eta_rel)

    @torch.no_grad()
    def reset_session(self) -> None:
        """Restore ``rel_mem`` from ``rel_mem_base`` bitwise.

        The session layer of the two-timescale memory is dropped; the base layer
        (the alliance prior the pack was built with, persisted in
        ``observers.safetensors``) stays untouched — calibration fits the poles
        and never writes it — so an eval arm starts from that prior instead of
        from whatever the previous chat co-observed.
        """
        self.rel_mem.copy_(self.rel_mem_base)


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


class ElectResult(NamedTuple):
    """Stage B1 election outcome for a ``[B, T]`` token grid.

    ``expert_idx [B, T, k]`` (long) and ``weights [B, T, k]`` (float32,
    renormalized to ``target_mass``) are the elected committee; ``rep_idx
    [B*T]`` (long) is each token grid cell's best-endorsed candidate id and
    ``rep_state [B, T, observer_dim]`` its observer-space pole; ``entropy
    [B, T]`` is the normalized committee entropy ``I_L`` handed forward as
    irritation.
    """

    expert_idx: torch.Tensor
    weights: torch.Tensor
    rep_idx: torch.Tensor
    rep_state: torch.Tensor
    entropy: torch.Tensor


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
    ) -> float:
        """Stance-repulsion strength for ``layer``'s election.

        Plain ``cfg.lambda_repulse`` at layer 0 (no predecessor to be irritated
        by), with ``irritation_in`` absent, or with coupling off; otherwise the
        spec's coupling ``λ_r(L+1) = λ_r * (1 + β_irr * I_L)`` read from the
        previous layer's committee entropy.
        """
        if layer == 0 or irritation_in is None or not self.cfg.irritation_coupling:
            return self.cfg.lambda_repulse
        return self.cfg.lambda_repulse * (1.0 + self.cfg.beta_irr * float(irritation_in))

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

        ``stock_probs`` are the native router's **softmax probabilities**, not
        logits (``[B, T, num_experts]``). When present, the election
        renormalizes the selected weights to that tensor's top-``top_k`` mass
        per token instead of 1, keeping routed expert energy at the stock
        level; when absent the weights sum to 1. ``history_mask`` feeds the
        Stage A fatigue scan, ``irritation_in`` the previous layer's entropy
        into :meth:`lambda_repulsion`.

        With ``cfg.stock_router`` set, clarity, the gate, the screen and the
        election are bypassed entirely: the layer replays
        ``stock_probs.topk(top_k)`` renormalized to sum 1, nothing is silent,
        and no observer memory moves. That mode has no observer path to fall
        back on, so omitting ``stock_probs`` raises :class:`ValueError`.
        """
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

        d = pack.clarity(x)
        skipped = pack.resonance_skip(_standardize_d(d))
        skips = int(skipped.sum())                       # the only device->host sync
        routed_n = skipped.numel() - skips
        self._silence_skips += skips
        self._routed_tokens += routed_n

        if routed_n == 0:
            # Whole grid in silence: no expert selection is computed at all,
            # and with no selection event no observer memory is touched.
            prefix = d.shape[:-1]
            empty_idx = torch.zeros(prefix + (0,), dtype=torch.long, device=d.device)
            empty_w = torch.zeros(prefix + (0,), dtype=torch.float32, device=d.device)
            irritation = torch.zeros(prefix, dtype=torch.float32, device=d.device)
            pack._last_rep = None       # no election ran: no senate feed
            return LayerRoute(empty_idx, empty_w, skipped, irritation)

        # Stage A screen and Stage B1 election; stage_a_scores is computed
        # once and re-gathered at the candidate slots rather than recomputed.
        s = pack.stage_a_scores(d, history_mask=history_mask)
        n_cand = min(self.cfg.local_candidates, s.shape[-1])
        cand = torch.topk(s, n_cand, dim=-1).indices
        cand_scores = s.gather(-1, cand)
        if stock_probs is not None:
            target_mass = torch.topk(stock_probs, k, dim=-1).values.sum(dim=-1)
        else:
            target_mass = 1.0
        lam_r = self.lambda_repulsion(layer, irritation_in)
        res = pack.elect(cand_scores, cand, lam_r, target_mass)

        # Stage B2 feed: pool this layer's elected rep over the token grid.
        # elect runs on every candidate row regardless of the resonance gate
        # zeroing silent rows' weights, so rep_state exists even for a
        # partially silent grid — captured as-is. Training forwards only: an
        # eval forward clears the attribute so senate_loss() never sees a
        # stale autograd graph.
        if self.training:
            pack._last_rep = res.rep_state.mean(dim=(0, 1))
        else:
            pack._last_rep = None

        # A partially silent grid keeps dense [B, T, top_k] tensors; zeroing the
        # silent rows' weights leaves those tokens with no routed expert mass, so
        # downstream dispatch must mask on skipped or on the weights.
        weights = res.weights * (~skipped).unsqueeze(-1)
        # Only rows that actually dispatch a routed expert are selection
        # events: silent rows feed neither the win-rate memory nor the alliance
        # memory. Each routed committee becomes one vote row over all E experts,
        # so observe_update's outer products strengthen co-dispatched pairs.
        sel = res.expert_idx[~skipped]                       # [n_routed, k]
        if self.session_memory:
            votes = F.one_hot(sel, self.cfg.num_experts).sum(dim=1).float()
            pack.observe_update(votes)
            pack.update_ema_win(sel)
        return LayerRoute(res.expert_idx, weights, skipped, res.entropy)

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

    def reset_session(self) -> None:
        """Drop every pack's session memory and zero the router counters.

        ``rel_mem`` returns to ``rel_mem_base`` bitwise in every layer and the
        silence counters restart: an eval arm or a benchmark pass starts from the
        alliance prior rather than from the previous chat's co-observations.
        ``rel_mem_base`` (that prior — set at pack construction, persisted by
        :func:`ferd_35b_a3b.ridge.save_observers`, never written by calibration),
        ``ema_win`` and the parameters are deliberately untouched — the win-rate
        prior is the slower timescale and survives a session boundary, so a
        replay needs a freshly constructed router, not a reset one.
        """
        for pack in self.packs:
            pack.reset_session()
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
