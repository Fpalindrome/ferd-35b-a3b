"""Three-tier consumer memory hierarchy for the 35B MoE.

Only ~3B of the 35B parameters are active per token, so the whole model does not
have to live in VRAM at once. This module splits expert weights across three
tiers sized for a single consumer card (16 GB RX 9070 / 24 GB RTX 3090):

* **Permanent bf16 layer competence anchors** — one anchor expert per MoE layer,
  pinned in the hot cache, never evicted, and read with *zero* quantization
  error because it never passes through the int4 codec. At stock dims an anchor
  is :func:`expert_elems` x 2 bytes = ``3 * 2048 * 512 * 2`` ≈ **6.0 MiB**, so 40
  anchors cost ≈ **240 MiB** of VRAM and zero PCIe traffic.
* **VRAM LRU hot-expert cache** (:class:`VramLruCache`) — bf16 experts, capacity
  from :func:`auto_vram_budget` (``torch.cuda.mem_get_info`` free bytes minus
  ``--vram-reserve-mib``), anchors charged against that capacity as they are
  pinned, plus a two-slot prefetch buffer staged with non-blocking copies.
* **Pinned DDR5 host tier** (:class:`PinnedExpertTier`) — every cold expert in
  int4 (:func:`pack_int4`), i.e. ``3 * 2048 * 512 / 2`` = 1.5 MiB each, so all
  40 layers x 256 experts = **15.0 GiB** fit the **16 GiB** default
  ``host_pin_budget_gb`` with ~1 GiB spare, and the 24 GiB Windows safe-pin hard
  cap is never the binding limit. :class:`ExpertBank` enforces that budget
  across the whole bank, not per tier: the summed estimate of every tier it
  creates must stay inside it.

Every budget field is **binary**: a ``*_gb`` config field is GiB (``2**30``
bytes) and a ``*_mib`` field is MiB (``2**20``). Decimal GB would shrink the
16 GiB default to 16e9 bytes, which the 15.0 GiB (= 16.11e9 byte) stock cold
tier does not fit, so every guard here counts ``2**30``.

:class:`ExpertBank` composes the tiers: an anchor is served straight from bf16,
a hot expert from the cache, and a cold expert is int4-dequantized from pinned
host memory. Nothing here touches ``torch.cuda`` on the CPU path: VRAM
probing is injected as ``mem_info`` and the production default is wired only
when the caller asked for a non-CPU device.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import torch

from .config import FerdConfig

_MIB = 2**20
_GIB = 2**30

#: Floor on the per-row quantization step, so an all-zero row stays exactly zero.
_MIN_INT4_STEP = 1e-12

#: Bytes per element of the hot tier's resident dtype (bf16).
_HOT_BYTES = 2

#: Prefetch slots held by :class:`ExpertBank` (double buffering).
_PREFETCH_SLOTS = 2

_Key = tuple[int, int]


def pack_int4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[R, D]`` weight matrix to symmetric int4.

    Args:
        w: weight matrix, one quantization row per output channel.

    Returns:
        ``(packed uint8 [R, ceil(D/2)], scale float32 [R])``. Each row uses
        ``scale = absmax / 7`` (floored at :data:`_MIN_INT4_STEP`), so quantized
        values are ``round(w / scale)`` clipped to ``[-7, 7]`` and the worst-case
        round-trip error is half a step, ``scale / 2``. Element ``2*i`` of a row
        occupies the low nibble of byte ``i``, element ``2*i + 1`` the high
        nibble; an odd ``D`` is padded with one trailing zero nibble.
    """
    if w.ndim != 2:
        raise ValueError(f"expected a [R, D] weight matrix, got shape {tuple(w.shape)}")
    wf = w.float()
    scale = (wf.abs().amax(dim=-1) / 7).clamp(min=_MIN_INT4_STEP)
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int8)
    nibbles = (q & 0x0F).to(torch.uint8)
    if nibbles.shape[1] % 2:
        nibbles = torch.cat([nibbles, torch.zeros_like(nibbles[:, :1])], dim=1)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return packed, scale


def unpack_int4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize :func:`pack_int4` output back to ``[R, 2 * ceil(D/2)]``.

    Args:
        packed: uint8 nibble pairs from :func:`pack_int4`.
        scale: per-row step from :func:`pack_int4`.
        dtype: dequantization dtype.

    Returns:
        ``q.float() * scale.unsqueeze(-1)`` cast to ``dtype``. A row that
        :func:`pack_int4` padded to an even nibble count dequantizes with one
        trailing zero; the exact source width lives with the caller's shape.
    """
    q = torch.stack([_signed_nibble(packed & 0x0F), _signed_nibble(packed >> 4)], dim=-1)
    q = q.reshape(packed.shape[0], -1)
    return (q * scale.float().unsqueeze(-1)).to(dtype)


def _signed_nibble(nibbles: torch.Tensor) -> torch.Tensor:
    """Two's-complement nibbles in ``[0, 15]`` as signed values in ``[-8, 7]``."""
    return (nibbles.to(torch.int16) + 8) % 16 - 8


def auto_vram_budget(
    reserve_mib: int,
    mem_info: Callable[[], tuple[int, int]],
) -> int:
    """Hot-cache budget in bytes: free VRAM minus the ``reserve_mib`` floor.

    Args:
        reserve_mib: MiB left untouched for activations, KV cache and the
            resident ``core_q8`` / observer weights.
        mem_info: ``(free, total)`` byte probe. Production passes
            ``torch.cuda.mem_get_info`` (see :class:`ExpertBank`); tests inject a
            lambda so the suite never initialises CUDA.

    Returns:
        ``max(0, free_bytes - reserve_mib * 2**20)`` — a card already full of
        activations gets an empty hot tier rather than a negative one.
    """
    free, _total = mem_info()
    return max(0, int(free) - int(reserve_mib) * _MIB)


def expert_elems(cfg: FerdConfig) -> int:
    """Elements in one routed expert: gate, up and down ``[hidden, intermediate]``.

    At stock dims that is ``3 * 2048 * 512`` = 3.1 M elements — 6.0 MiB bf16,
    1.5 MiB int4 — and the ``dim`` a :class:`PinnedExpertTier` is sized for.
    """
    return 3 * cfg.hidden_size * cfg.moe_intermediate_size


def _hot_bytes(weight: torch.Tensor) -> int:
    """Resident bytes of a hot-tier weight, counted in bf16.

    The tier stores bf16, so a float32 staging copy is charged the size it will
    occupy once cast, which is what the VRAM budget actually has to hold.
    """
    return weight.numel() * _HOT_BYTES


class VramLruCache:
    """LRU cache of bf16 expert weights, holding ``capacity_bytes`` in VRAM.

    Keys are ``(layer, expert)``. :meth:`pin` marks an entry as an anchor: it is
    skipped by eviction and it consumes capacity, so the room left for hot
    experts is ``capacity_bytes - pinned_bytes`` — that is how the 40 permanent
    anchors shrink the LRU tier.
    """

    def __init__(self, capacity_bytes: int):
        self.capacity_bytes = int(capacity_bytes)
        self._weights: OrderedDict[_Key, torch.Tensor] = OrderedDict()
        self._pinned: set[_Key] = set()
        self._resident_bytes = 0
        self._pinned_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def pin(self, key: _Key, weight: torch.Tensor) -> None:
        """Insert an anchor and drop cold entries to make room for it.

        Raises:
            ValueError: this anchor together with the anchors already held would
                over-commit the VRAM budget. The guard runs before anything is
                inserted, so a refused anchor leaves the cache untouched.
        """
        nbytes = _hot_bytes(weight)
        held = self._pinned_bytes
        if key in self._pinned:  # re-pinning must not count the old copy twice
            held -= _hot_bytes(self._weights[key])
        if held + nbytes > self.capacity_bytes:
            raise ValueError(
                f"anchor exceeds VRAM budget: {held + nbytes} > {self.capacity_bytes} bytes"
            )
        if key in self._weights:
            self._drop(key)
        self._insert(key, weight, pinned=True)
        self._evict_to_fit(0)

    def put(self, key: _Key, weight: torch.Tensor) -> None:
        """Insert a hot weight, evicting the least recently used non-anchor.

        Raises:
            ValueError: the weight alone does not fit the VRAM budget, or pinned
                anchors leave no evictable room for it.
        """
        nbytes = _hot_bytes(weight)
        if nbytes > self.capacity_bytes:
            raise ValueError(
                f"expert exceeds VRAM capacity: {nbytes} > {self.capacity_bytes} bytes"
            )
        pinned = key in self._pinned
        if key in self._weights:
            self._drop(key)  # a replacement already owns its bytes; do not evict twice
        self._evict_to_fit(nbytes)
        self._insert(key, weight, pinned=pinned)

    def get(self, key: _Key) -> torch.Tensor | None:
        """Return the resident weight for ``key`` and mark it most recently used."""
        weight = self._weights.get(key)
        if weight is None:
            self._misses += 1
            return None
        self._hits += 1
        self._weights.move_to_end(key)
        return weight

    def stats(self) -> dict:
        """Cache counters: ``hits, misses, hit_rate, evictions, resident_bytes, pinned_bytes``.

        ``resident_bytes`` includes pinned anchors; the CLI reads ``hit_rate`` for
        its live PCIe-thrash readout.
        """
        probes = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / probes if probes else 0.0,
            "evictions": self._evictions,
            "resident_bytes": self._resident_bytes,
            "pinned_bytes": self._pinned_bytes,
        }

    def _insert(self, key: _Key, weight: torch.Tensor, pinned: bool) -> None:
        """Insert an absent ``key`` at the most-recently-used end of the LRU order."""
        self._weights[key] = weight
        self._resident_bytes += _hot_bytes(weight)
        if pinned:
            self._pinned.add(key)
            self._pinned_bytes += _hot_bytes(weight)

    def _evict_to_fit(self, needed: int) -> None:
        """Evict least recently used non-anchors until ``needed`` more bytes fit.

        Raises:
            ValueError: only anchors remain and the cache is still over capacity.
                Settling for an over-committed tier would move the failure to the
                next VRAM allocation, where it looks like a torch OOM.
        """
        while self._resident_bytes + needed > self.capacity_bytes:
            for key in self._weights:
                if key not in self._pinned:
                    self._drop(key)
                    self._evictions += 1
                    break
            else:
                raise ValueError(
                    "cache over capacity: pinned anchors leave no room"
                    f" ({self._resident_bytes} + {needed} > {self.capacity_bytes} bytes)"
                )

    def _drop(self, key: _Key) -> None:
        weight = self._weights.pop(key)
        self._resident_bytes -= _hot_bytes(weight)
        if key in self._pinned:
            self._pinned.discard(key)
            self._pinned_bytes -= _hot_bytes(weight)


class PinnedExpertTier:
    """int4 store for one layer's cold experts, in page-locked host memory.

    The Windows host-pin budget is checked **before** anything is allocated: a
    tier sized past :attr:`budget_bytes` (the smaller of ``host_pin_budget_gb``
    and the ``host_pin_hard_cap_gb`` safe cap, both GiB) raises instead of
    handing the process to the page-fault thrash that unpinned reads cause.
    :class:`ExpertBank` applies the same budget to the **sum** of its tiers, so
    this per-tier guard is the floor, not the whole accounting.
    """

    def __init__(
        self,
        cfg: FerdConfig,
        n_experts: int,
        dim: int,
        device: str = "cpu",
    ):
        self._n_experts = int(n_experts)
        self._dim = int(dim)
        gib = min(cfg.host_pin_budget_gb, cfg.host_pin_hard_cap_gb)
        self.budget_bytes = int(gib * _GIB)
        estimate = self._n_experts * self._dim // 2
        if estimate > self.budget_bytes:
            raise ValueError(
                f"host-pin budget exceeded: {estimate} > {self.budget_bytes} bytes"
                f" ({gib} GiB) for {self._n_experts} experts x {self._dim} elements"
            )
        # Page-locking only pays off across a PCIe link, and needs CUDA to do it.
        self._pin = device != "cpu"
        self._slots: dict[int, tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]] = {}

    def store(self, expert: int, weight: torch.Tensor) -> None:
        """Pack one expert's weight to int4 and park it in the host tier."""
        packed, scale = pack_int4(weight)
        packed, scale = packed.cpu(), scale.cpu()
        if self._pin:
            packed, scale = packed.pin_memory(), scale.pin_memory()
        self._slots[int(expert)] = (packed, scale, tuple(weight.shape))

    def load(self, expert: int) -> torch.Tensor:
        """Dequantize a stored expert as bf16, in its original shape.

        The stored shape trims the codec's pad nibble: an odd row width
        dequantizes one column wider than it was stored, and that column must not
        reach the expert as a zero weight.

        Raises:
            KeyError: that slot holds no expert. Zero-filled weights would route
                a real token through a silently dead expert.
        """
        slot = self._slots.get(int(expert))
        if slot is None:
            raise KeyError(f"expert {expert} is not in the host-pin tier")
        packed, scale, shape = slot
        flat = unpack_int4(packed, scale, dtype=torch.bfloat16)
        return flat[..., : shape[-1]].reshape(shape)

    @property
    def nbytes(self) -> int:
        """Packed int4 payload held by this tier (bytes)."""
        return sum(p.nbytes + s.nbytes for p, s, _ in self._slots.values())


class ExpertBank:
    """The three tiers, read as one: bf16 anchors -> VRAM LRU -> pinned int4 host.

    Args:
        cfg: architecture + budget constants.
        mem_info: ``(free, total)`` VRAM probe; required on the CPU path, and
            defaults to ``torch.cuda.mem_get_info`` for a device (the only
            ``torch.cuda`` touch in this module).
        device: where :meth:`load` returns weights. ``"cpu"`` keeps the whole
            hierarchy host-resident.

    The hot tier gets ``auto_vram_budget(cfg.vram_reserve_mib, mem_info)`` bytes,
    from which :meth:`anchor` immediately takes its share: 40 anchors x 6.0 MiB
    ≈ 240 MiB at stock dims. Host tiers are built per layer on first cold read,
    each one budget-guarded for ``num_experts`` x :func:`expert_elems` int4
    (0.375 GiB per layer), and the bank keeps the running **sum**: a tier whose
    estimate would push the committed total past
    ``min(host_pin_budget_gb, host_pin_hard_cap_gb)`` GiB is refused, so lazy
    tier creation can never commit more page-locked RAM than the host budget
    allows (all 40 stock layers commit 15.0 GiB of the 16 GiB default).
    """

    def __init__(
        self,
        cfg: FerdConfig,
        mem_info: Callable[[], tuple[int, int]] | None = None,
        device: str = "cpu",
    ):
        if mem_info is None:
            if device == "cpu":
                raise ValueError(
                    "ExpertBank: mem_info must be injected on the CPU path;"
                    " torch.cuda.mem_get_info is only valid for a device"
                )
            mem_info = torch.cuda.mem_get_info
        self.cfg = cfg
        self.device = device
        self.capacity_bytes = auto_vram_budget(cfg.vram_reserve_mib, mem_info)
        self.pin_budget_gib = min(cfg.host_pin_budget_gb, cfg.host_pin_hard_cap_gb)
        self.pin_budget_bytes = int(self.pin_budget_gib * _GIB)
        self.pin_committed_bytes = 0
        self._cache = VramLruCache(self.capacity_bytes)
        self._tiers: dict[int, PinnedExpertTier] = {}
        self._anchors: dict[_Key, torch.Tensor] = {}
        self._prefetch: list[tuple[_Key, torch.Tensor, "torch.cuda.Event | None"]] = []
        #: High-priority side stream for prefetch copies, CUDA only: host→device
        #: traffic then overlaps the layer ahead instead of stalling the expert
        #: call. ``None`` on the host path, where there is no transfer to hide.
        self._prefetch_stream = (torch.cuda.Stream(device=torch.device(device),
                                                   priority=-1)
                                 if device != "cpu" else None)

    def anchor(self, layer: int, expert: int, weight: torch.Tensor) -> torch.Tensor:
        """Make one expert per layer permanently resident in bf16.

        The anchor bypasses the int4 codec entirely, so it carries zero
        quantization error, and :meth:`VramLruCache.pin` keeps LRU eviction off
        it: the layer's competence anchor is always readable at zero PCIe cost.

        The cache pins first: if the VRAM budget refuses the anchor, nothing is
        recorded and no half-anchored tensor is left behind.

        Raises:
            ValueError: the cache cannot hold this anchor — see
                :meth:`VramLruCache.pin`.
        """
        key = (int(layer), int(expert))
        anchor = self._to_device(weight)
        self._cache.pin(key, anchor)
        self._anchors[key] = anchor
        return anchor

    def load(self, layer: int, expert: int, weight_fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Return one expert as bf16 on :attr:`device`, cheapest tier first.

        Args:
            weight_fn: reads the expert weight from safetensors/disk on a full
                host-tier miss; skipped for any resident or prefetched expert.
        """
        key = (layer, expert)
        resident = self._cache.get(key)
        if resident is not None:
            return resident
        staged = self._pop_prefetch(key)
        if staged is not None:
            tier = self._tier(layer)
            if int(expert) not in tier._slots:
                tier.store(expert, staged)
            self._cache.put(key, staged)
            return staged
        tier = self._tier(layer)
        try:
            weight = tier.load(expert)
        except KeyError:
            source = weight_fn()
            tier.store(expert, source)
            weight = tier.load(expert)
        weight = self._to_device(weight)
        self._cache.put(key, weight)
        return weight

    def prefetch(self, layer: int, expert: int, weight_fn: Callable[[], torch.Tensor]) -> None:
        """Stage an upcoming expert in the two-slot prefetch buffer (newest first).

        ``weight_fn`` runs here — dequantize or read — and the copy into the slot
        is issued with ``non_blocking=True``. On a CUDA device that copy is
        enqueued on a high-priority side stream and stamped with an event, so the
        PCIe transfer overlaps the compute of the layer ahead instead of
        serializing into the expert call; :meth:`load` waits on the event before
        consuming the slot, so a staged tensor is never read half-copied. On the
        host path there is no PCIe hop to hide — the same call completes where it
        is called — but the API is deliberately identical, which is why
        :meth:`_to_device` passes ``non_blocking=True`` unconditionally.
        """
        key = (layer, expert)
        self._prefetch = [slot for slot in self._prefetch if slot[0] != key]
        weight = weight_fn()
        event: torch.cuda.Event | None = None
        if self._prefetch_stream is not None:
            with torch.cuda.stream(self._prefetch_stream):
                staged = self._to_device(weight)
                event = torch.cuda.Event()
                event.record(self._prefetch_stream)
        else:
            staged = self._to_device(weight)
        self._prefetch.append((key, staged, event))
        if len(self._prefetch) > _PREFETCH_SLOTS:
            self._prefetch.pop(0)

    def stats(self) -> dict:
        """Hierarchy counters: hot-cache stats plus host-tier and anchor bytes."""
        return {
            "cache": self._cache.stats(),
            "vram_capacity_bytes": self.capacity_bytes,
            "anchors": len(self._anchors),
            "anchor_bytes": sum(t.numel() * t.element_size() for t in self._anchors.values()),
            "host_tier_bytes": sum(tier.nbytes for tier in self._tiers.values()),
            # Bank-wide pin budget (what every tier shares), not the sum of the
            # per-tier budgets: that grows with every layer and reads like a leak.
            "host_tier_budget_bytes": self.pin_budget_bytes,
            "prefetch_slots": len(self._prefetch),
        }

    def _tier(self, layer: int) -> PinnedExpertTier:
        """Return the layer's host tier, creating it under the bank-wide budget.

        Raises:
            ValueError: the int4 estimate of this tier plus the tiers already
                created would exceed the effective host-pin budget. Each
                :class:`PinnedExpertTier` only guards itself, so 40 individually
                affordable layers could still commit several times the budget.
        """
        tier = self._tiers.get(layer)
        if tier is None:
            estimate = self.cfg.num_experts * expert_elems(self.cfg) // 2
            committed = self.pin_committed_bytes + estimate
            if committed > self.pin_budget_bytes:
                raise ValueError(
                    f"host-pin budget exceeded: aggregate {committed} >"
                    f" {self.pin_budget_bytes} bytes ({self.pin_budget_gib} GiB)"
                    f" for {len(self._tiers) + 1} layer tiers"
                )
            tier = PinnedExpertTier(
                self.cfg,
                n_experts=self.cfg.num_experts,
                dim=expert_elems(self.cfg),
                device=self.device,
            )
            self._tiers[layer] = tier
            self.pin_committed_bytes = committed
        return tier

    def _pop_prefetch(self, key: _Key) -> torch.Tensor | None:
        for i in range(len(self._prefetch) - 1, -1, -1):
            if self._prefetch[i][0] == key:
                _key, staged, event = self._prefetch.pop(i)
                if staged.is_cuda:
                    consumer = torch.cuda.current_stream()
                    if event is not None:
                        # The copy was enqueued on the prefetch stream; order the
                        # consuming stream behind it before anyone reads the slot.
                        consumer.wait_event(event)
                    # Cross-stream lifetime: the block was allocated on the
                    # prefetch stream's pool. record_stream keeps the caching
                    # allocator from handing that block back to the prefetch
                    # stream while this stream's read is still queued.
                    staged.record_stream(consumer)
                return staged
        return None

    def _to_device(self, weight: torch.Tensor) -> torch.Tensor:
        """bf16 + device copy, issued with ``non_blocking=True``.

        Every copy here is consumed on the stream that issued it (or ordered
        behind the prefetch stream by :meth:`_pop_prefetch`), so the flag is
        always safe; on the host path it is simply inert, which keeps the
        prefetch code device-agnostic.
        """
        if weight.dtype != torch.bfloat16:
            weight = weight.to(torch.bfloat16, non_blocking=True)
        if self.device != "cpu":
            weight = weight.to(self.device, non_blocking=True)
        return weight
