"""Rank-``r`` LoRA deltas on the packed MoE experts (D2 co-adaptation).

Qwen4-MoE keeps every layer's 256 experts as *packed* 3D parameters
(``mlp.experts.gate_up_proj [E, 2I, H]`` and ``down_proj [E, H, I]``), not as
per-expert ``nn.Linear`` modules, so the deltas live here as one parameter
per projection per layer — ``A_gu [L, E, r, H]``, ``B_gu [L, E, 2I, r]``,
``A_d [L, E, r, I]``, ``B_d [L, E, H, r]`` — and :meth:`ExpertLoRA.attach`
replaces each experts module's forward with the stock dispatch loop plus the
two low-rank terms per expert::

    gu' = gate_up(x) + scale * (x A_gu[e]ᵀ) B_gu[e]ᵀ
    ch' = silu(gate') * up'
    out' = down(ch') + scale * (ch' A_d[e]ᵀ) B_d[e]ᵀ

with ``scale = alpha / rank``. ``B`` starts at zero, so an attached LoRA is
the identity until training moves it, and the frozen trunk parameters never
receive gradients. ``top_k_weights`` may carry autograd (the Luhmann vote) —
the patch preserves the graph so observer fine-tuning and expert co-adaptation
train together.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

#: observer tensors mirrored into a co-adapted checkpoint, same keys as
#: :func:`ferd_35b_a3b.ridge.save_observers`
OBS_KEYS = ("a_pos", "a_neg", "struct_e", "W_q.weight", "W_id.weight", "m",
            "rel_mem_base")


class ExpertLoRA(nn.Module):
    """Per-expert rank-``r`` deltas for every MoE layer of the checkpoint."""

    def __init__(self, cfg, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        L = cfg.num_hidden_layers
        E = cfg.num_experts
        H = cfg.hidden_size
        I = cfg.moe_intermediate_size
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = alpha / rank
        self.A_gu = nn.Parameter(torch.empty(L, E, rank, H))
        self.B_gu = nn.Parameter(torch.zeros(L, E, 2 * I, rank))
        self.A_d = nn.Parameter(torch.empty(L, E, rank, I))
        self.B_d = nn.Parameter(torch.zeros(L, E, H, rank))
        for A in (self.A_gu, self.A_d):
            nn.init.kaiming_uniform_(A.view(-1, A.shape[-1]), a=math.sqrt(5))

    def attach(self, layers) -> list:
        """Swap each ``layer.mlp.experts`` forward for the +delta version.

        Under ``device_map`` offload the module's ``forward`` is accelerate's
        hook wrapper, whose ``_old_forward`` is what materializes the offloaded
        weights — so the patch goes in at ``_old_forward`` and keeps the hook
        chain intact. Returns ``[(experts_module, attr, original), ...]`` for
        callers that want to restore. Raises if any layer lacks the packed
        expert parameters — a dense-MLP layer cannot host expert LoRA.
        """
        handles = []
        for li, layer in enumerate(layers):
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None or not isinstance(
                    getattr(experts, "gate_up_proj", None), nn.Parameter) \
                    or not isinstance(getattr(experts, "down_proj", None),
                                      nn.Parameter):
                raise ValueError(
                    f"decoder layer {li} exposes no packed .mlp.experts "
                    "gate_up_proj/down_proj; cannot attach expert LoRA")
            attr = "_old_forward" if hasattr(experts, "_old_forward") \
                else "forward"
            handles.append((experts, attr, getattr(experts, attr)))
            setattr(experts, attr, _patched_forward(self, experts, li))
        return handles

    @staticmethod
    def detach(handles: list) -> None:
        """Restore every patched ``mlp.experts`` forward saved by :meth:`attach`."""
        for experts, attr, original in handles:
            setattr(experts, attr, original)


def _patched_forward(lora: ExpertLoRA, experts: nn.Module, li: int):
    def forward(hidden_states, top_k_index, top_k_weights):
        # The arm hooks replace the gate output with the committee's
        # ``[B, T, k]`` route; the sparse block calls experts on reshaped
        # ``[B*T, H]`` rows, so accept either rank (the stock kernel experts
        # implementation flattened it the same way).
        if top_k_index.dim() == 3:
            top_k_index = top_k_index.reshape(-1, top_k_index.shape[-1])
        if top_k_weights.dim() == 3:
            top_k_weights = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            # Zero-weight slots (operational silence or blind-spot early halt)
            # map to the sentinel class ``num_experts``, skipping GEMM + LoRA.
            eff_idx = torch.where(top_k_weights > 0, top_k_index,
                                  experts.num_experts)
            mask = F.one_hot(eff_idx,
                             num_classes=experts.num_experts + 1)
            mask = mask.permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        scale = lora.scale
        for ei in hit:
            ei = int(ei[0])
            if ei == experts.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[ei])
            current_state = hidden_states[token_idx]
            a = lora.A_gu[li, ei].to(current_state)
            b = lora.B_gu[li, ei].to(current_state)
            gate_up = F.linear(current_state, experts.gate_up_proj[ei])
            gate_up = gate_up + scale * ((current_state @ a.T) @ b.T)
            gate, up = gate_up.chunk(2, dim=-1)
            ch = experts.act_fn(gate) * up
            ad = lora.A_d[li, ei].to(ch)
            bd = lora.B_d[li, ei].to(ch)
            current_hidden_states = F.linear(ch, experts.down_proj[ei])
            current_hidden_states = current_hidden_states \
                + scale * ((ch @ ad.T) @ bd.T)
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos,
                                                      None])
            final.index_add_(0, token_idx,
                             current_hidden_states.to(final.dtype))
        return final

    return forward


def _pack_obs_keys(pack) -> tuple[str, ...]:
    """Observer tensor names owned by ``pack`` (V4 full or V5 compact)."""
    keys = []
    for name in ("a_pos", "a_neg", "struct_e", "W_q.weight", "W_id.weight",
                 "m", "rel_mem_base",
                 "delib_W_st.weight", "delib_W_id.weight",
                 "delib_W_q.weight", "delib_W_k.weight"):
        cur = pack
        ok = True
        for part in name.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok:
            keys.append(name)
    return tuple(keys)


class SharedExpertLoRA(nn.Module):
    """Lightweight rank-``r`` LoRA on every layer's ``mlp.shared_expert``.

    In Luhmannian terms, ``shared_expert`` is the layer's unmarked structural
    background. At Qwen4 dims (``L=40, H=2048, I_s=512, rank=4``) this adds
    only ``1.23 M`` parameters (``4.69 MiB`` fp32) while letting the shared
    background co-adapt alongside the routed committee.
    """

    def __init__(self, cfg, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        L = cfg.num_hidden_layers
        H = cfg.hidden_size
        Is = cfg.shared_expert_intermediate_size
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = alpha / rank
        self.A_g = nn.Parameter(torch.empty(L, rank, H))
        self.B_g = nn.Parameter(torch.zeros(L, Is, rank))
        self.A_u = nn.Parameter(torch.empty(L, rank, H))
        self.B_u = nn.Parameter(torch.zeros(L, Is, rank))
        self.A_d = nn.Parameter(torch.empty(L, rank, Is))
        self.B_d = nn.Parameter(torch.zeros(L, H, rank))
        for A in (self.A_g, self.A_u, self.A_d):
            nn.init.kaiming_uniform_(A.view(-1, A.shape[-1]), a=math.sqrt(5))

    def attach(self, layers) -> list:
        """Patch each ``layer.mlp.shared_expert`` forward (or ``_old_forward``)."""
        handles = []
        for li, layer in enumerate(layers):
            se = getattr(getattr(layer, "mlp", None), "shared_expert", None)
            if se is None or not all(
                hasattr(se, attr) for attr in ("gate_proj", "up_proj", "down_proj")
            ):
                raise ValueError(
                    f"decoder layer {li} exposes no .mlp.shared_expert "
                    "gate_proj/up_proj/down_proj; cannot attach SharedExpertLoRA"
                )
            attr = "_old_forward" if hasattr(se, "_old_forward") else "forward"
            handles.append((se, attr, getattr(se, attr)))
            setattr(se, attr, _patched_shared_forward(self, se, li))
        return handles

    @staticmethod
    def detach(handles: list) -> None:
        """Restore every patched ``mlp.shared_expert`` forward saved by :meth:`attach`."""
        for se, attr, original in handles:
            setattr(se, attr, original)


def _patched_shared_forward(slora: SharedExpertLoRA, se: nn.Module, li: int):
    def forward(x: torch.Tensor) -> torch.Tensor:
        scale = slora.scale
        ag = slora.A_g[li].to(x)
        bg = slora.B_g[li].to(x)
        au = slora.A_u[li].to(x)
        bu = slora.B_u[li].to(x)
        ad = slora.A_d[li].to(x)
        bd = slora.B_d[li].to(x)
        g = se.gate_proj(x) + scale * ((x @ ag.T) @ bg.T)
        u = se.up_proj(x) + scale * ((x @ au.T) @ bu.T)
        ch = se.act_fn(g) * u
        return se.down_proj(ch) + scale * ((ch @ ad.T) @ bd.T)

    return forward


def save_coadapt(
    path,
    lora: ExpertLoRA,
    router,
    step: int,
    *,
    shared_lora: SharedExpertLoRA | None = None,
    extra_meta: dict[str, str] | None = None,
) -> None:
    """Write LoRA (+ optional SharedExpertLoRA) + observer tensors to one safetensors file."""
    tensors: dict[str, torch.Tensor] = {}
    for k, v in lora.state_dict().items():
        tensors[f"lora.{k}"] = v.detach().to(torch.float32).cpu().contiguous()
    if shared_lora is not None:
        for k, v in shared_lora.state_dict().items():
            tensors[f"shared.{k}"] = v.detach().to(torch.float32).cpu().contiguous()
    for L, pack in enumerate(router.packs):
        for k in _pack_obs_keys(pack):
            target = pack
            for part in k.split("."):
                target = getattr(target, part)
            tensors[f"obs.L{L}.{k}"] = target.detach().to(
                torch.float32).cpu().contiguous()
    meta = {"step": str(int(step)), "rank": str(lora.rank),
            "alpha": str(lora.alpha)}
    if shared_lora is not None:
        meta["shared_rank"] = str(shared_lora.rank)
        meta["shared_alpha"] = str(shared_lora.alpha)
    if extra_meta:
        for mk, mv in extra_meta.items():
            meta[str(mk)] = str(mv)
    save_file(tensors, str(path), metadata=meta)


def load_coadapt(
    path,
    lora: ExpertLoRA,
    router,
    layers,
    *,
    attach: bool = True,
    shared_lora: SharedExpertLoRA | None = None,
) -> int:
    """Load a :func:`save_coadapt` file into ``lora``/``router`` (and optional ``shared_lora``).

    Copies ``rel_mem_base`` into live ``rel_mem`` (matching ``load_observers``)
    so a freshly loaded router never routes on uninitialized session memory.
    Pass ``attach=False`` when ``lora`` is already attached to ``layers``.
    Returns the training step the checkpoint came from.
    """
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    tensors = load_file(str(path))
    lora.load_state_dict({k[len("lora."):]: v
                          for k, v in tensors.items()
                          if k.startswith("lora.")})
    if shared_lora is not None:
        shared_sd = {k[len("shared."):]: v
                     for k, v in tensors.items()
                     if k.startswith("shared.")}
        if not shared_sd:
            raise ValueError(f"{path} holds no shared.* tensors for SharedExpertLoRA")
        shared_lora.load_state_dict(shared_sd)
    with torch.no_grad():
        for L, pack in enumerate(router.packs):
            for k in _pack_obs_keys(pack):
                key = f"obs.L{L}.{k}"
                if key not in tensors:
                    raise ValueError(f"{path} has no {key}; not a co-adapted "
                                     "observer checkpoint")
                target = pack
                for part in k.split(".")[:-1]:
                    target = getattr(target, part)
                getattr(target, k.split(".")[-1]).data.copy_(tensors[key])
            pack.rel_mem.copy_(pack.rel_mem_base)
    if attach:
        lora.attach(layers)
        if shared_lora is not None:
            shared_lora.attach(layers)
    return int(meta.get("step", 0))


def cosine_scale(step: int, total: int, min_frac: float = 0.1) -> float:
    """Multiplier on a base LR: 1.0 at step 0, ``min_frac`` at ``total``."""
    frac = min(max(step, 0), total) / total
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * frac))


def chunked_ce(logits: torch.Tensor, labels: torch.Tensor,
               chunks: int = 4) -> tuple[torch.Tensor, int]:
    """Next-token cross-entropy of a ``[B, T, V]`` logit grid in row chunks.

    Same value as one full-reshape CE, but the vocab-sized fp32 slab is
    materialized ``chunks`` times smaller at a time — the only way a 248k
    vocab fits beside an offloaded 35B on a 24 GB card.
    """
    shift = logits[:, :-1, :]
    lab = labels[:, 1:]
    n = lab.numel()
    if n == 0:
        return torch.zeros((), device=shift.device), 0
    flat_lab = lab.reshape(-1)
    V = shift.shape[-1]
    rows = shift.reshape(-1, V)
    loss = torch.zeros((), device=shift.device)
    bounds = [(i * n) // chunks for i in range(chunks + 1)]
    for i in range(chunks):
        lo, hi = bounds[i], bounds[i + 1]
        if hi <= lo:
            continue
        ce = F.cross_entropy(rows[lo:hi], flat_lab[lo:hi])
        loss = loss + ce * ((hi - lo) / n)
    return loss, n


def chunked_ce_kl(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_val: torch.Tensor,
    *,
    kl_beta: float = 0.5,
    kl_temp: float = 1.0,
    chunks: int = 8,
) -> tuple[torch.Tensor, float, float, int]:
    """Chunked ``(1 - beta) * CE + beta * sparse_topK_KL(p_teacher || p_student)``.

    Computes exact full-vocab ``log_softmax`` over row chunks (matching
    :func:`chunked_ce`'s memory footprint) and evaluates the KL divergence on
    the cached Top-``K`` teacher support ``teacher_idx [B, T-1, K]`` /
    ``teacher_val [B, T-1, K]``. Zero extra peak VRAM over plain CE.
    """
    shift = logits[:, :-1, :]
    lab = labels[:, 1:]
    n = lab.numel()
    if n == 0:
        z = torch.zeros((), device=shift.device)
        return z, 0.0, 0.0, 0
    V = shift.shape[-1]
    K = teacher_idx.shape[-1]
    rows = shift.reshape(-1, V)
    flat_lab = lab.reshape(-1)
    flat_ti = teacher_idx.reshape(-1, K).to(device=shift.device, dtype=torch.long)
    flat_tv = teacher_val.reshape(-1, K).to(device=shift.device, dtype=torch.float32)

    total_loss = torch.zeros((), device=shift.device)
    ce_acc = 0.0
    kl_acc = 0.0
    bounds = [(i * n) // chunks for i in range(chunks + 1)]
    inv_t = 1.0 / float(kl_temp)
    t2 = float(kl_temp) ** 2
    for i in range(chunks):
        lo, hi = bounds[i], bounds[i + 1]
        if hi <= lo:
            continue
        w = (hi - lo) / n
        r = rows[lo:hi].float()
        ce = F.cross_entropy(r, flat_lab[lo:hi])
        log_ps = F.log_softmax(r * inv_t, dim=-1)
        s_topk_logp = log_ps.gather(-1, flat_ti[lo:hi])
        tv_scaled = flat_tv[lo:hi] * inv_t
        pt = F.softmax(tv_scaled, dim=-1)
        log_pt = F.log_softmax(tv_scaled, dim=-1)
        kl = (pt * (log_pt - s_topk_logp)).sum(dim=-1).mean() * t2
        chunk_loss = (1.0 - kl_beta) * ce + kl_beta * kl
        total_loss = total_loss + chunk_loss * w
        ce_acc += float(ce.detach()) * w
        kl_acc += float(kl.detach()) * w
    return total_loss, ce_acc, kl_acc, n


def pole_orthogonality_loss(router) -> torch.Tensor:
    """Mean squared off-diagonal cosine of ``a_pos`` poles across all layers.

    Pure Luhmannian observer non-redundancy regularizer (zero router-balancing
    loss): prevents rank-1 collapse of the marked poles ``a_pos`` under long
    KL-distillation runs so ``stance_cos`` stays strictly below the 0.30 gate.
    """
    terms: list[torch.Tensor] = []
    for pack in router.packs:
        if not pack.a_pos.requires_grad:
            continue
        u = F.normalize(pack.a_pos.float(), dim=-1)
        g = u @ u.T
        n = g.shape[0]
        if n <= 1:
            continue
        off_sq = (g.pow(2).sum() - g.diagonal().pow(2).sum()) / (n * (n - 1))
        terms.append(off_sq)
    if not terms:
        dev = next(router.parameters()).device
        return torch.zeros((), device=dev)
    return torch.stack(terms).mean()
