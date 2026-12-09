"""Closed-form calibration of the dual-pole observer pack.

The dual poles ``a_pos`` / ``a_neg`` start as random projections; calibration
gives each layer's observer a competence-grounded start. A calibration corpus
is pushed through the model and, per MoE layer, we cache pairs
``(X, Y_pos, Y_neg)``: token hidden states ``X`` against the *marked* side of
the distinction ``Y`` (the stock router's competence distribution when known,
otherwise the pack's own ``softmax(clarity)``) and its *unmarked* complement
``1 − Y`` — Luhmann's form as a supervised target. Both poles then fall out of
one ridge solve each — against the **centered probabilities** of the marked
side, i.e. at decision scale: the squared loss then sits on the experts the
stock router actually marks, whereas centered log-probs let the hundreds-of-
experts tail dominate and the fitted ranking reproduced only ~half the stock
top-8 despite a 0.15 residual (:func:`_logit_targets` keeps the reasoning).
``a_pos`` is fit to the centered probabilities, ``a_neg`` to the same tensor
with the stock top-``k`` slots zeroed, so a fresh observer already draws the
distinction the stock router was drawing before any RL rolls in. Per-row
scale and offset are irrelevant downstream — the gate standardizes every
clarity row and the vote temperature is calibrated — so nothing needs the
logit scale the first version demanded.

Everything here is float32: the ridge normal equations are ill-conditioned
enough that bf16 would lose the solution.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor
from safetensors.torch import load_file, save_file

from .luhmann import LuhmannRouter, _norm_entropy, _standardize_d

__all__ = [
    "ridge_solve",
    "init_struct_from_svd",
    "collect_pairs",
    "calibrate",
    "save_observers",
    "load_observers",
]

#: Per-pack tensors a saved V4 observer file carries.
_PACK_TENSORS = ("a_pos", "a_neg", "struct_e", "W_q.weight", "W_id.weight", "m",
                 "rel_mem_base")

#: All candidate per-pack tensors across V4 full and V5 compact/deliberation packs.
_ALL_PACK_TENSORS = (
    "a_pos", "a_neg", "struct_e", "W_q.weight", "W_id.weight", "m",
    "rel_mem_base",
    "delib_W_st.weight", "delib_W_id.weight",
    "delib_W_q.weight", "delib_W_k.weight",
)


def _pack_tensor(pack, name: str) -> Tensor:
    """``pack`` attribute for a tensor name (dotted = submodule)."""
    if "." in name:
        module, attr = name.split(".", 1)
        return getattr(getattr(pack, module), attr)
    return getattr(pack, name)


def _pack_tensors_for(pack) -> tuple[str, ...]:
    """Return the persisted tensor names actually owned by ``pack``."""
    out = []
    for name in _ALL_PACK_TENSORS:
        if "." in name:
            mod, attr = name.split(".", 1)
            sub = getattr(pack, mod, None)
            if sub is not None and getattr(sub, attr, None) is not None:
                out.append(name)
        elif getattr(pack, name, None) is not None:
            out.append(name)
    return tuple(out)


@torch.no_grad()
def init_struct_from_svd(pack, source: Tensor | None = None) -> Tensor:
    """Initialize ``pack.struct_e [E, rank_identity]`` via truncated SVD.

    Extracts the top-``rank_identity`` left singular vectors weighted by
    singular values from ``source`` (default ``pack.a_pos``) and L2-normalizes
    each expert's identity vector — grounding structural identities in the
    fitted distinction geometry rather than near-constant random noise.
    """
    mat = (pack.a_pos if source is None else source).detach().to(torch.float32)
    E = mat.shape[0]
    ri = pack.struct_e.shape[1]
    U, S, _ = torch.linalg.svd(mat, full_matrices=False)
    k = min(ri, U.shape[1])
    emb = torch.zeros(E, ri, dtype=torch.float32, device=pack.struct_e.device)
    emb[:, :k] = (U[:, :k] * S[:k].unsqueeze(0)).to(emb.device)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    pack.struct_e.data.copy_(emb)
    return emb


def ridge_solve(X: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    """Ridge fit ``A [H, E]`` minimizing ``‖X A − Y‖² + lam·tr(XᵀX)/H·‖A‖²``.

    ``X [N, H]``, ``Y [N, E]``; float32 regardless of input dtype. The penalty
    is scale-relative: ``lam`` is multiplied by the mean squared feature
    magnitude ``tr(G)/H``, so one ``lam`` transfers across layers whose hidden
    states differ in scale. Solving the normal equations
    ``(XᵀX + λ·tr(XᵀX)/H·I) A = XᵀY`` directly is a single ``[H, H]`` solve per
    pole — for ``H = 2048`` that is milliseconds, which is the whole point of
    the closed form over gradient descent.
    """
    X = X.to(torch.float32)
    Y = Y.to(torch.float32)
    H = X.shape[1]
    G = X.T @ X
    G += (lam * torch.diagonal(G).sum() / X.shape[1]) * torch.eye(
        H, dtype=torch.float32, device=X.device
    )
    return torch.linalg.solve(G, X.T @ Y)


def collect_pairs(
    router: LuhmannRouter,
    batch_iter: Iterable[torch.Tensor],
    out_dir: str,
    competence_alpha: float,
    calib_tokens: int,
    stock_probs_iter: Iterable[torch.Tensor] | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Cache ``(X, Y_pos, Y_neg)`` pairs for every layer from calibration batches.

    ``batch_iter`` yields float hidden states ``x [B, T, H]``; each batch runs
    ``pack.clarity(x)`` per layer and flattens to ``x_flat [N, H]``. In a real
    model each MoE layer sees its own hidden stream, so ``batch_iter`` may also
    be a ``dict[int, Iterable[Tensor]]`` mapping layer id to that layer's
    stream (all streams the same batch count, zipped batch by batch);
    ``stock_probs_iter`` matches — one shared stream, or one per layer. The
    marked target is the blend ``Y = competence_alpha · stock_probs +
    (1 − alpha) · softmax(clarity)`` when stock probabilities are supplied
    (the native router's post-softmax probs ``[B, T, E]``); without them the
    empirical competence is just ``softmax(clarity)``. The unmarked side is
    the complement ``Y_neg = 1 − Y``, Luhmann's form literally: every expert
    not marked for this token is unmarked, with its own pole to fit.

    Stops after ``calib_tokens`` tokens (a trailing batch is trimmed, not
    dropped, so the count is exact). Persists one
    ``out_dir/layer_{L}.safetensors`` per layer with keys ``X``, ``Y_pos``,
    ``Y_neg``, and returns the same tensors in memory keyed by layer id.
    """
    assert calib_tokens > 0, f"calib_tokens must be > 0, got {calib_tokens}"
    assert 0.0 <= competence_alpha <= 1.0, f"competence_alpha must be in [0, 1], got {competence_alpha}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    buffers: dict[int, list[torch.Tensor]] = {L: [] for L in range(router.cfg.num_hidden_layers)}
    per_layer = isinstance(batch_iter, dict)
    if per_layer:
        layer_ids = sorted(batch_iter)
        x_iters = [iter(batch_iter[L]) for L in layer_ids]
        batch_steps = zip(*x_iters)
        if stock_probs_iter is not None:
            assert isinstance(stock_probs_iter, dict), (
                "per-layer x streams require per-layer stock_probs_iter"
            )
            p_iters = [iter(stock_probs_iter[L]) for L in layer_ids]
            p_steps = zip(*p_iters)
        else:
            p_steps = None
    else:
        layer_ids = list(range(len(router.packs)))
        batch_steps = ((x,) for x in batch_iter)
        if stock_probs_iter is not None:
            p_steps = ((p,) for p in stock_probs_iter)
        else:
            p_steps = None

    remaining = int(calib_tokens)
    steps = zip(batch_steps, p_steps) if p_steps is not None else ((s, None) for s in batch_steps)
    with torch.no_grad():
        for xs, probs_step in steps:
            if remaining <= 0:
                break
            if not per_layer:                       # one shared batch for every layer
                xs = xs * len(layer_ids)
                if probs_step is not None:
                    probs_step = probs_step * len(layer_ids)
            n = min(int(xs[0].shape[0]) * int(xs[0].shape[1]), remaining)
            probs_list = probs_step if probs_step is not None else (None,) * len(xs)
            for L, x, p in zip(layer_ids, xs, probs_list):
                x = x.to(torch.float32)
                x_flat = x.reshape(-1, x.shape[-1])[:n]
                d = router.packs[L].clarity(x_flat.unsqueeze(0))[0]   # [n, E]
                sd = torch.softmax(d, dim=-1)
                if p is not None:
                    p_flat = p.to(torch.float32).reshape(-1, router.cfg.num_experts)[:n]
                    Y = competence_alpha * p_flat + (1.0 - competence_alpha) * sd
                else:
                    Y = sd
                buffers[L].append((x_flat, Y, 1.0 - Y))
            remaining -= n

    pairs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for L, chunks in buffers.items():
        if not chunks:
            continue
        X = torch.cat([c[0] for c in chunks])
        Yp = torch.cat([c[1] for c in chunks])
        Yn = torch.cat([c[2] for c in chunks])
        save_file({"X": X, "Y_pos": Yp, "Y_neg": Yn}, out / f"layer_{L}.safetensors")
        pairs[L] = (X, Yp, Yn)
    router._competence_alpha = float(competence_alpha)
    return pairs


#: The clarity/senate polish pass is a short refinement of the closed-form fit,
#: not a training run; requests outside ``0.._MAX_SENATE_REFINE_STEPS`` are
#: clamped. The cap is generous because each step costs a ``_REFINE_TOKENS``-wide
#: forward per layer, and aligning the clarity field takes a few hundred.
_MAX_SENATE_REFINE_STEPS = 200

#: Tokens per layer per refinement step: the polish needs every layer's rep, not
#: a full calibration batch, so it costs a fraction of the fit.
_REFINE_TOKENS = 64


def _topk_overlap(d: Tensor, probs: Tensor, k: int) -> float:
    """Mean fraction of the stock top-``k`` that ``d``'s top-``k`` reproduces,
    row by row — the decision-level fidelity the ladder measures."""
    k = min(k, d.shape[-1], probs.shape[-1])
    a = d.topk(k, dim=-1).indices
    b = probs.topk(k, dim=-1).indices
    return float((a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float().mean() / k)


def _decision_targets(
    Yp: Tensor, top_k: int, *, positive_unmarked: bool = False
) -> tuple[Tensor, Tensor]:
    """Decision targets from cached stock probabilities ``Yp [N, E]``.

    When ``positive_unmarked=False`` (V4 default), ``a_neg`` fits the centered
    probability with top-``k`` slots zeroed. When ``positive_unmarked=True``
    (V5 nonlinear Spencer-Brown form), ``a_neg`` fits the *positive* centered
    unmarked complement ``(1 - Yp)`` with top-``k`` slots zeroed, so unmarked
    experts drive positive ``softplus(u)`` exclusion instead of shrinking the
    marked/unmarked gap.
    """
    Yt_pos = Yp - Yp.mean(dim=-1, keepdim=True)
    sel = torch.zeros_like(Yp, dtype=torch.bool)
    sel.scatter_(-1, Yp.topk(min(top_k, Yp.shape[-1]), dim=-1).indices, True)
    if positive_unmarked:
        unm = (1.0 - Yp).masked_fill(sel, 0.0)
        Yt_neg = unm - unm.mean(dim=-1, keepdim=True)
        return Yt_pos, Yt_neg
    return Yt_pos, Yt_pos.masked_fill(sel, 0.0)


# Backward-compatible alias for older callers/tests.
_logit_targets = _decision_targets


def _calibrate_tunings(
    router: LuhmannRouter,
    pairs: dict[int, tuple[Tensor, Tensor, Tensor]],
    percentile: int = 15,
) -> dict:
    """Gate and vote scalars read off the fitted router, not the config.

    * ``tau_silence`` — the ``percentile``-th percentile of ``max_e dn_e``
      pooled over every calibration token and layer (``dn`` the standardized
      clarity): roughly that share of tokens falls silent in the
      ``silent_gate`` arm.
    * ``stock_topk_entropy`` — mean normalized entropy of the stock router's
      renormalized top-``k`` distribution: the committee sharpness to match.
    * ``vote_temperature`` — the divisor on candidate scores whose renormalized
      top-``k`` entropy equals ``stock_topk_entropy``. Entropy is monotone in
      the temperature, so a log-space bisection lands on it; the proxy softmax
      seats exactly the experts the greedy election seats at ``lam_r = 0``.
    """
    cfg = router.cfg
    k = min(cfg.top_k, cfg.num_experts)
    n_cand = min(cfg.local_candidates, cfg.num_experts)
    with torch.no_grad():
        dn_maxes: list[Tensor] = []
        h_stock: list[Tensor] = []
        cand_scores: list[Tensor] = []
        for L in sorted(pairs):
            X = pairs[L][0].to(torch.float32)
            Yp = pairs[L][1].to(torch.float32)
            pack = router.packs[L]
            dn = _standardize_d(pack.clarity(X.unsqueeze(0)))[0]       # [N, E]
            dn_maxes.append(dn.amax(dim=-1))
            top = Yp.topk(k, dim=-1).values
            h_stock.append(_norm_entropy(top / top.sum(dim=-1, keepdim=True)))
            s = pack.stage_a_scores(dn.unsqueeze(0))[0]                # [N, E]
            cand = s.topk(n_cand, dim=-1).indices
            cand_scores.append(s.gather(-1, cand))
        h_target = torch.cat(h_stock).mean()
        cs = torch.cat(cand_scores)                                    # [M, K]
        tau_silence = float(torch.quantile(torch.cat(dn_maxes), percentile / 100.0))

        def mean_entropy(T: float) -> float:
            p = torch.softmax(cs / T, dim=-1)
            tv = p.topk(k, dim=-1).values
            return float(_norm_entropy(tv / tv.sum(dim=-1, keepdim=True)).mean())

        lo, hi = 0.02, 64.0
        if mean_entropy(lo) >= h_target:
            T = lo
        elif mean_entropy(hi) <= h_target:
            T = hi
        else:
            for _ in range(24):                        # bisection, log scale
                mid = (lo * hi) ** 0.5
                if mean_entropy(mid) < h_target:
                    lo = mid
                else:
                    hi = mid
            T = (lo * hi) ** 0.5
    return {
        "tau_silence": tau_silence,
        "vote_temperature": float(T),
        "stock_topk_entropy": float(h_target),
        "tau_percentile": int(percentile),
        "n_tokens": int(sum(int(p[0].shape[0]) for p in pairs.values())),
    }


def _senate_refine(
    router: LuhmannRouter,
    pairs: dict[int, tuple[Tensor, Tensor, Tensor]],
    steps: int,
) -> dict:
    """Polish the fitted clarity field and the senate reps by SGD.

    The closed-form poles reproduce the stock router along one linear
    readout, but the clarity ``d`` the router votes on composes those poles
    with the ``W_q``/``W_id``/``struct_e`` init, so the field can land
    mis-scaled and mis-shaped. Each step re-runs a grad-enabled
    ``forward_layer`` over ``_REFINE_TOKENS`` of that layer's own cached
    calibration stream — a window that cycles through the stream step by
    step, so every token is polished about once per pass and none 200 times
    while the rest go unseen (the round-2 refine memorized its leading
    window and dragged every other token's fit with it). The senate reads
    the reps those forwards just captured — a bare loop finds no rep at
    step 1, and re-using one graph backprops through a freed graph at
    step 2. The step scores the cross-entropy of
    ``softmax(d)`` against the stock routing distribution, and takes one
    joint Adam step over the poles *and* the projections. Cross-entropy is
    the decision-level loss: its gradient is ``softmax(d) − p_stock``, so it
    pushes probability mass onto exactly the experts the stock router marks,
    where a cosine on the centered logit field happily trades the marked
    head for the unmarked tail (real pairs: cos +0.88 but top-8 overlap
    0.26). The clarity term runs regardless of band depth; the senate term
    only adds when the cross-band penalty is active (single-band configs have
    none). Refinement requires Luhmann routing: under a ``stock_router``
    config ``forward_layer`` raises ``ValueError`` before anything is
    consulted. The forward advances the session memories (``rel_mem``,
    ``ema_win``) on the calibration stream; ``rel_mem_base`` is never
    written. The router's prior train/eval mode is restored.
    """
    record = {"steps_run": 0, "loss_start": None, "loss_end": None}
    streams = {L: pairs[L][0].to(torch.float32) for L in sorted(pairs)}
    targets = {L: pairs[L][1].to(torch.float32) for L in sorted(pairs)}

    def _window(t: Tensor, start: int) -> Tensor:
        """``_REFINE_TOKENS`` rows of ``t`` starting at ``start``, wrapping."""
        w = t[start:start + _REFINE_TOKENS]
        if w.shape[0] < _REFINE_TOKENS:
            w = torch.cat([w, t[:_REFINE_TOKENS - w.shape[0]]])
        return w

    prior_training = router.training
    router.train()
    try:
        opt = torch.optim.Adam(router.parameters(), lr=1e-2)
        for step in range(steps):
            total = None
            for L, X in streams.items():
                # Cycle the window through the stream: polishing the same 64
                # tokens 200 times memorizes them and drags the closed-form
                # fit for every other token (the round-2 refine destroyed
                # bare-pole overlap exactly that way).
                st = (step * _REFINE_TOKENS) % X.shape[0]
                x = _window(X, st).unsqueeze(0)
                router.forward_layer(L, x)             # senate rep feed
                d = router.packs[L].clarity(x)[0]      # grad-carrying clarity
                t = _window(targets[L], st)
                t = t / t.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                loss = -(t * torch.log_softmax(d, dim=-1)).sum(dim=-1).mean()
                total = loss if total is None else total + loss
            senate = router.senate_loss()              # None when bands inactive
            if senate is not None:
                total = total + senate
            value = total.detach().item()
            if record["loss_start"] is None:
                record["loss_start"] = value
            record["loss_end"] = value
            record["steps_run"] += 1
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
    finally:
        router.train(prior_training)
    return record


def calibrate(
    router: LuhmannRouter,
    pairs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    lam: float,
    out_dir: str,
    senate_refine_steps: int = 0,
    competence_alpha: float | None = None,
    *,
    val_fraction: float = 0.0,
) -> dict:
    """Fit both poles of every layer in closed form and report the residuals.

    When ``val_fraction > 0`` (e.g. ``0.1``), fits ridge on the leading
    ``1 - val_fraction`` prefix and reports held-out ``val_decision_overlap``
    on the trailing validation slice in addition to in-sample
    ``decision_overlap``. In V5 compact/autopoietic mode, initializes
    ``struct_e`` via truncated SVD of the fitted marked poles.
    """
    requested = int(senate_refine_steps)
    steps = max(0, min(requested, _MAX_SENATE_REFINE_STEPS))
    t0 = time.perf_counter()
    report: dict = {
        "layers": {},
        "total_tokens": 0,
        "wall_seconds": 0.0,
        "senate_refine": {"steps_requested": requested, "steps_run": 0,
                          "loss_start": None, "loss_end": None},
        "competence_alpha": (
            competence_alpha if competence_alpha is not None
            else getattr(router, "_competence_alpha", None)
        ),
    }
    tiny = torch.finfo(torch.float32).tiny
    pos_unmarked = bool(router.cfg.nonlinear_distinction)
    val_slices: dict[int, tuple[Tensor, Tensor]] = {}
    for L, (X, Yp, _) in sorted(pairs.items()):
        X = X.to(torch.float32)
        Yp = Yp.to(torch.float32)
        n_tot = int(X.shape[0])
        n_val = int(n_tot * val_fraction) if val_fraction > 0.0 else 0
        if 0 < n_val < n_tot:
            X_fit, Yp_fit = X[:-n_val], Yp[:-n_val]
            val_slices[L] = (X[-n_val:], Yp[-n_val:])
        else:
            X_fit, Yp_fit = X, Yp
        Yt_pos, Yt_neg = _decision_targets(
            Yp_fit, router.cfg.top_k, positive_unmarked=pos_unmarked
        )
        A_pos = ridge_solve(X_fit, Yt_pos, lam)
        A_neg = ridge_solve(X_fit, Yt_neg, lam)
        pack = router.packs[L]
        pack.a_pos.data = A_pos.T.contiguous()
        pack.a_neg.data = A_neg.T.contiguous()
        if router.cfg.compact_observers or router.cfg.eigen_deliberation_steps > 0:
            init_struct_from_svd(pack)
        report["layers"][L] = {
            "n_tokens": n_tot,
            "lam": float(lam),
            "residual_pos": float((X_fit @ A_pos - Yt_pos).norm() / Yt_pos.norm().clamp_min(tiny)),
            "residual_neg": float((X_fit @ A_neg - Yt_neg).norm() / Yt_neg.norm().clamp_min(tiny)),
        }
        report["total_tokens"] += n_tot

    if steps:
        report["senate_refine"].update(_senate_refine(router, pairs, steps))

    with torch.no_grad():                       # decision-level fidelity
        overlaps = {}
        val_overlaps = {}
        for L, (X, Yp, _) in sorted(pairs.items()):
            d = router.packs[L].clarity(X.to(torch.float32).unsqueeze(0))[0]
            overlaps[L] = _topk_overlap(d, Yp.to(torch.float32), router.cfg.top_k)
            report["layers"][L]["decision_overlap"] = overlaps[L]
            if L in val_slices:
                Xv, Yv = val_slices[L]
                dv = router.packs[L].clarity(Xv.unsqueeze(0))[0]
                val_overlaps[L] = _topk_overlap(dv, Yv, router.cfg.top_k)
                report["layers"][L]["val_decision_overlap"] = val_overlaps[L]
        report["decision_overlap"] = (
            sum(overlaps.values()) / len(overlaps) if overlaps else 0.0)
        if val_overlaps:
            report["val_decision_overlap"] = sum(val_overlaps.values()) / len(val_overlaps)

    tuning_pairs = (
        {L: (Xv, Yv, 1.0 - Yv) for L, (Xv, Yv) in val_slices.items()}
        if val_slices else pairs
    )
    report["tunings"] = _calibrate_tunings(router, tuning_pairs)
    report["tunings"]["calibrated_on_val"] = bool(val_slices)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_tunings.json").write_text(json.dumps(report["tunings"], indent=2))

    report["wall_seconds"] = time.perf_counter() - t0
    router._calibration_report = report
    return report


def save_observers(router: LuhmannRouter, out_dir: str) -> None:
    """Persist every calibrated observer pack under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    stacked = []
    for L, pack in enumerate(router.packs):
        pfx = f"L{L}."
        for name in _pack_tensors_for(pack):
            tensors[pfx + name] = _pack_tensor(pack, name).detach().to(torch.float32).cpu().contiguous()
        stacked.append(pack.struct_e.detach().to(torch.float32).cpu().contiguous())
    save_file(tensors, out / "observers.safetensors")
    torch.save(torch.stack(stacked), out / "struct_e.pt")
    report = getattr(router, "_calibration_report", None)
    if report is not None:
        (out / "calibration_report.json").write_text(json.dumps(report, indent=2))


def load_observers(path: str | Path, router: LuhmannRouter) -> int:
    """Restore every observer pack from a :func:`save_observers` file, in place."""
    file = Path(path)
    if file.is_dir():
        file = file / "observers.safetensors"
    tensors = load_file(file)

    n_router = router.cfg.num_hidden_layers
    layer_ids = [int(key.split(".", 1)[0][1:]) for key in tensors
                 if key.split(".", 1)[0][1:].isdigit()]
    if layer_ids and max(layer_ids) + 1 > n_router:
        raise ValueError(
            f"{file} carries {max(layer_ids) + 1} layers for a {n_router}-layer router: "
            "the observers were calibrated for a deeper model"
        )

    pack_keys = [_pack_tensors_for(pack) for pack in router.packs]
    expected = [f"L{L}.{name}" for L, names in enumerate(pack_keys) for name in names]
    missing = [key for key in expected if key not in tensors]
    if missing:
        raise KeyError(
            f"{file} is not a complete observer file for {n_router} "
            f"layers; missing keys: {', '.join(missing[:4])}"
            + (f" (+{len(missing) - 4} more)" if len(missing) > 4 else "")
        )

    for L, (pack, names) in enumerate(zip(router.packs, pack_keys)):
        for name in names:
            target = _pack_tensor(pack, name)
            value = tensors[f"L{L}.{name}"]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"{file}: L{L}.{name} is {tuple(value.shape)}, "
                    f"expected {tuple(target.shape)}"
                )

    with torch.no_grad():
        for L, (pack, names) in enumerate(zip(router.packs, pack_keys)):
            for name in names:
                _pack_tensor(pack, name).copy_(tensors[f"L{L}.{name}"])
            pack.rel_mem.copy_(pack.rel_mem_base)      # fresh session == calibrated base
    return router.cfg.num_hidden_layers
