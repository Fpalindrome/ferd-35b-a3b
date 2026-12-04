"""Host-DRAM residence for the n-gram / PLE embedding table.

``Qwen/Qwen4-35B-A3B`` looks ``ngram_vocab_size_base`` rows of ``ple_embed_dim``
up per token. In bf16 that table is orders of magnitude larger than any consumer
GPU, so it never enters VRAM: :class:`PleHostTable` keeps it in page-locked host
DRAM and serves it by row index, so a lookup is one host read per token and the
only traffic across PCIe is the gathered ``[B, T, dim]`` activation block. That
inversion — table on the host, activations on the device — is what buys back the
~20 GB of VRAM an embedding-on-GPU layout would spend.

The row index is not a token id. :func:`ngram_ids` folds the trailing
``ngram_size`` token window into a single polynomial hash modulo the table
height, so the table is dense and shared by identical local contexts instead of
being the (impossible) product of ``ngram_size`` vocabularies.
"""

from __future__ import annotations

import torch

#: Budget fields here are binary, as everywhere in this package: ``budget_gb``
#: means GiB (``2**30`` bytes), never 10**9.
_GIB = 2**30

#: Multiplier of the rolling polynomial hash: prime, so a short window spreads
#: over the table instead of piling onto a composite's residue classes.
_NGRAM_PRIME = 1_000_003


def ngram_ids(
    token_ids: torch.Tensor,
    ngram_size: int = 3,
    vocab: int = 10_000_000,
) -> torch.Tensor:
    """Hash each position's trailing ``ngram_size`` window into ``[0, vocab)``.

    The hash is the rolling polynomial ``h_t = (h_{t-1} * P + id_t) % vocab``
    with ``P = 1_000_003``, which after warmup position ``t >= ngram_size - 1``
    also drops the term pushed out of the window, ``id_{t-ngram_size} * P **
    ngram_size``, so ``h_t`` is a function of the trailing window alone.
    Positions ``t < ngram_size - 1`` have nothing to drop yet: the shorter
    window is hashed the same way, at its own length.

    Determinism and the ``0 <= ids < vocab`` range both hold for any int64 input:
    the ids are reduced modulo ``vocab`` first and the residue is taken at every
    accumulation step, so no intermediate product leaves int64 for
    ``vocab <= 1e7`` and ``P ~= 1e6``.

    Args:
        token_ids: ``[B, T]`` token ids.
        ngram_size: width of the trailing window.
        vocab: table height the hash indexes into.

    Returns:
        ``[B, T]`` int64 row indices.
    """
    if token_ids.dim() != 2:
        raise ValueError(f"expected a [B, T] id tensor, got shape {tuple(token_ids.shape)}")
    window = int(ngram_size)
    rows, cols = token_ids.shape
    reduced = token_ids.to(torch.int64).remainder(vocab)
    # Full-window positions are ``window`` shifted id vectors weighted by
    # ``P ** (window - 1 - k)``, so no loop runs per token.
    padded = torch.cat((reduced.new_zeros(rows, window - 1), reduced), dim=1)
    out = torch.zeros(rows, cols, dtype=torch.int64)
    for k in range(window):
        # ``h_t = sum_k id_{t-k} * P ** k``: the newest id sits at power 0, the
        # id leaving the window at power ``window``, which is what drops out.
        coeff = pow(_NGRAM_PRIME, k, vocab)
        shifted = padded[:, window - 1 - k : window - 1 - k + cols]
        out = (out + shifted.mul(coeff)).remainder(vocab)
    # Warmup columns: no leaving term, so the shorter window keeps its own
    # degree instead of the zero-padded one the shift form above assumes.
    warm = torch.zeros(rows, dtype=torch.int64)
    for t in range(min(window - 1, cols)):
        warm = (warm.mul(_NGRAM_PRIME) + reduced[:, t]).remainder(vocab)
        out[:, t] = warm
    return out


class PleHostTable:
    """The PLE / n-gram table, resident in host DRAM and read by row index.

    The host-pin budget is checked **before** anything is allocated: a table
    sized past :attr:`budget_bytes` (``budget_gb`` GiB, capped by the Windows
    safe-pin limit) raises instead of asking the OS to page-lock memory it
    cannot supply, which fails during the first gather rather than at setup.
    ``pin_memory=True`` needs a CUDA-enabled build; pass ``False`` for the
    GPU-free path, where the table behaves as an ordinary host tensor.
    """

    def __init__(
        self,
        rows: int,
        dim: int,
        dtype: torch.dtype = torch.bfloat16,
        pin_memory: bool = True,
        budget_gb: float = 24.0,
    ):
        self.rows = int(rows)
        self.dim = int(dim)
        self.dtype = dtype
        self.budget_bytes = int(budget_gb * _GIB)
        itemsize = torch.empty((), dtype=dtype).element_size()
        estimate = self.rows * self.dim * itemsize
        if estimate > self.budget_bytes:
            raise ValueError(
                f"host-pin budget exceeded: {estimate} > {self.budget_bytes} bytes"
                f" ({budget_gb} GiB) for {self.rows} rows x {self.dim} {dtype}"
            )
        self.embeddings = torch.zeros(
            self.rows, self.dim, dtype=dtype, pin_memory=pin_memory or None
        )

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """Look ``ids [B, T]`` up as ``[B, T, dim]``, entirely on the host.

        Row addressing is O(1), so the lookup cost is one host read per token;
        what the step actually pays for is the ``[B, T, dim]`` block of
        activations that then crosses PCIe, which scales with the batch and not
        at all with the table.
        """
        return self.embeddings[ids]

    def gather_to(
        self,
        ids: torch.Tensor,
        device: torch.device | str,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        """Gather on the host and deliver the activations on ``device``.

        From page-locked memory ``non_blocking=True`` lets the copy overlap the
        layer ahead of it; the table itself never moves.
        """
        return self.embeddings[ids].to(device, non_blocking=non_blocking)

    @property
    def nbytes(self) -> int:
        """Table payload resident on the host (bytes)."""
        return self.embeddings.numel() * self.embeddings.element_size()
