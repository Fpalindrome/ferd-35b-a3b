"""Closed-form calibration of the dual-pole observer pack.

The dual poles ``a_pos`` / ``a_neg`` start as random projections; calibration
gives each layer's observer a competence-grounded start. A calibration corpus
is pushed through the model and, per MoE layer, we cache pairs
``(X, Y_pos, Y_neg)``: token hidden states ``X`` against the *marked* side of
the distinction ``Y`` (the stock router's competence distribution when known,
otherwise the pack's own ``softmax(clarity)``) and its *unmarked* complement
``1 − Y`` — Luhmann's form as a supervised target. Both poles then fall out of
one ridge solve each: ``a_pos`` is fit to reproduce the marked side from the
hidden state, ``a_neg`` the unmarked side, so a fresh observer already draws
the distinction the stock router was drawing before any RL rolls in.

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

from .luhmann import LuhmannRouter

__all__ = ["ridge_solve", "collect_pairs", "calibrate", "save_observers", "load_observers"]

#: Per-pack tensors a saved observer file must carry, in the order the pack
#: holds them: the fitted poles, the signature and the two projections that
#: put it in observer space, the fixed identity embedding, and the base alliance
#: prior a session reset restores (calibration never writes that buffer).
_PACK_TENSORS = ("a_pos", "a_neg", "struct_e", "W_q.weight", "W_id.weight", "m",
                 "rel_mem_base")


def _pack_tensor(pack, name: str) -> Tensor:
    """``pack`` attribute for a :data:`_PACK_TENSORS` name (dotted = submodule)."""
    if "." in name:
        module, attr = name.split(".", 1)
        return getattr(getattr(pack, module), attr)
    return getattr(pack, name)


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


#: The senate polish pass is a short refinement of the closed-form fit, not a
#: training run; requests outside ``0.._MAX_SENATE_REFINE_STEPS`` are clamped.
_MAX_SENATE_REFINE_STEPS = 3

#: Tokens per layer per refinement step: the senate needs every layer's rep, not
#: a full calibration batch, so the polish costs a fraction of the fit.
_REFINE_TOKENS = 64


def _senate_refine(
    router: LuhmannRouter,
    pairs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int,
) -> dict:
    """Polish the freshly fitted poles against the Stage B2 senate loss.

    :meth:`LuhmannRouter.senate_loss` reads the reps captured by each layer's
    *most recent* forward, and calibration never runs ``forward_layer`` — so a
    bare loop would find no rep at step 1 (silent no-op), and a loop that re-used
    one graph would backprop through a freed graph at step 2. Each step
    therefore re-runs a grad-enabled ``forward_layer`` over ``_REFINE_TOKENS`` of
    that layer's own cached calibration stream, then takes one SGD step. When the
    senate declines (single-band config) the loss is ``None`` and the pass is a
    reported no-op. Refinement requires Luhmann routing: under a ``stock_router``
    config ``forward_layer`` raises ``ValueError`` before the senate is even
    consulted, and calibration has no stock mode to decline into. The forward
    advances the session memories (``rel_mem``, ``ema_win``) on the calibration
    stream; ``rel_mem_base`` — the base alliance prior — is never written. The
    router's prior train/eval mode is restored.
    """
    record = {"steps_run": 0, "loss_start": None, "loss_end": None}
    streams = {L: pairs[L][0].to(torch.float32) for L in sorted(pairs)}
    prior_training = router.training
    router.train()
    try:
        opt = torch.optim.SGD(router.parameters(), lr=1e-3)
        for _ in range(steps):
            for L, X in streams.items():
                router.forward_layer(L, X[:_REFINE_TOKENS].unsqueeze(0))
            loss = router.senate_loss()
            if loss is None:
                break                               # senate declined: no-op
            value = loss.detach().item()
            if record["loss_start"] is None:
                record["loss_start"] = value
            record["loss_end"] = value
            record["steps_run"] += 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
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
) -> dict:
    """Fit both poles of every layer in closed form and report the residuals.

    Per layer ``A = ridge_solve(X, Y_pos, lam)`` then ``pack.a_pos.data = Aᵀ``
    (likewise ``a_neg`` against ``Y_neg``); the poles are the solution of a
    least-squares problem, so this replaces the init outright rather than
    nudging it. Optionally polishes the result with up to ``senate_refine_steps``
    SGD steps on ``router.senate_loss()`` to fold cross-layer band specialization
    into the fresh poles — the count is clamped into ``0..3`` rather than
    rejected, and the pass is a no-op when the senate declines (single-band
    config); :func:`_senate_refine` refreshes each layer's rep before every step,
    which is what makes a second step possible at all. The router's prior mode is
    restored. Residuals are relative: ``‖X A − Y‖ / ‖Y‖``.

    Returns (and stashes on ``router._calibration_report``, which
    :func:`save_observers` later persists) the report
    ``{"layers": {L: {"n_tokens", "lam", "residual_pos", "residual_neg"}},
    "total_tokens", "wall_seconds", "competence_alpha",
    "senate_refine": {"steps_requested", "steps_run", "loss_start", "loss_end"}}``.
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
    for L, (X, Yp, Yn) in sorted(pairs.items()):
        X = X.to(torch.float32)
        Yp = Yp.to(torch.float32)
        Yn = Yn.to(torch.float32)
        A_pos = ridge_solve(X, Yp, lam)
        A_neg = ridge_solve(X, Yn, lam)
        pack = router.packs[L]
        pack.a_pos.data = A_pos.T.contiguous()
        pack.a_neg.data = A_neg.T.contiguous()
        report["layers"][L] = {
            "n_tokens": int(X.shape[0]),
            "lam": float(lam),
            "residual_pos": float((X @ A_pos - Yp).norm() / Yp.norm().clamp_min(tiny)),
            "residual_neg": float((X @ A_neg - Yn).norm() / Yn.norm().clamp_min(tiny)),
        }
        report["total_tokens"] += int(X.shape[0])

    if steps:
        report["senate_refine"].update(_senate_refine(router, pairs, steps))

    report["wall_seconds"] = time.perf_counter() - t0
    router._calibration_report = report
    return report


def save_observers(router: LuhmannRouter, out_dir: str) -> None:
    """Persist every calibrated observer pack under ``out_dir``.

    ``observers.safetensors`` holds each layer under a ``L{layer}.`` prefix:
    ``a_pos``, ``a_neg``, ``struct_e``, ``W_q.weight``, ``W_id.weight``, ``m``
    and ``rel_mem_base`` — ``W_id`` is trainable since the clarity fix (it
    embeds ``struct_e`` into observer space) and ``rel_mem_base`` is the base
    alliance prior the pack was built with: calibration fits the poles and never
    writes that buffer, and it is what ``reset_session`` restores, so it has to
    survive the round trip for a replay to start from the same prior. Live
    session memory ``rel_mem`` deliberately does not. ``struct_e.pt`` stacks the per-layer signatures into one
    ``[num_hidden_layers, num_experts, rank_identity]`` tensor for consumers
    that want all experts' identity structure in a single load. If the router
    was calibrated, its stashed report is also written to
    ``calibration_report.json``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    stacked = []
    for L, pack in enumerate(router.packs):
        pfx = f"L{L}."
        tensors[pfx + "a_pos"] = pack.a_pos.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "a_neg"] = pack.a_neg.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "struct_e"] = pack.struct_e.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "W_q.weight"] = pack.W_q.weight.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "W_id.weight"] = pack.W_id.weight.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "m"] = pack.m.detach().to(torch.float32).cpu().contiguous()
        tensors[pfx + "rel_mem_base"] = pack.rel_mem_base.detach().to(torch.float32).cpu().contiguous()
        stacked.append(pack.struct_e.detach().to(torch.float32).cpu().contiguous())
    save_file(tensors, out / "observers.safetensors")
    torch.save(torch.stack(stacked), out / "struct_e.pt")
    report = getattr(router, "_calibration_report", None)
    if report is not None:
        (out / "calibration_report.json").write_text(json.dumps(report, indent=2))


def load_observers(path: str | Path, router: LuhmannRouter) -> int:
    """Restore every observer pack from a :func:`save_observers` file, in place.

    ``path`` is the ``observers.safetensors`` file itself, or the directory that
    holds it. Every key of :data:`_PACK_TENSORS` must be present for every layer
    of ``router.cfg``: a missing key means the file was written for a different
    model or by an older writer, and a half-calibrated pack would route real
    tokens through an uncalibrated observer, so the loader refuses with
    :class:`KeyError` naming the keys. Shapes are checked the same way
    (:class:`ValueError`) before anything is copied.

    ``rel_mem_base`` lands in both buffers: live session memory is deliberately
    not saved, and a freshly loaded router has no session yet — which is exactly
    what :meth:`LuhmannRouter.reset_session` restores. ``ema_win`` and the rest
    of the slow timescale are left as they are. Returns the number of layers
    loaded.
    """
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

    expected = [f"L{L}.{name}" for L in range(n_router) for name in _PACK_TENSORS]
    missing = [key for key in expected if key not in tensors]
    if missing:
        raise KeyError(
            f"{file} is not a complete observer file for {n_router} "
            f"layers; missing keys: {', '.join(missing[:4])}"
            + (f" (+{len(missing) - 4} more)" if len(missing) > 4 else "")
        )

    for L, pack in enumerate(router.packs):            # validate all, then write
        for name in _PACK_TENSORS:
            target = _pack_tensor(pack, name)
            value = tensors[f"L{L}.{name}"]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"{file}: L{L}.{name} is {tuple(value.shape)}, "
                    f"expected {tuple(target.shape)}"
                )

    with torch.no_grad():
        for L, pack in enumerate(router.packs):
            for name in _PACK_TENSORS:
                _pack_tensor(pack, name).copy_(tensors[f"L{L}.{name}"])
            pack.rel_mem.copy_(pack.rel_mem_base)      # fresh session == calibrated base
    return router.cfg.num_hidden_layers
