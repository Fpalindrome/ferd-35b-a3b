#!/usr/bin/env python3
"""Streaming interactive chat CLI with live FERD telemetry.

``--dry-run --prompt TEXT`` is the CPU smoke: 24 tokens derived from
``sha256(text)`` streamed through :class:`StreamingStats`, then the one-line
status. No CUDA, no transformers, deterministic across runs.

The real path requires a visible CUDA device and the ``[hf]`` extra. It wires
:class:`FerdConfig` (``--stock`` / ``--resonance-threshold`` applied), a
:class:`LuhmannRouter` attached as observer hooks on every decoder layer's
MoE gate — clarity/silence counters and alliance memory advance on every
streamed forward — an :class:`ExpertBank` hot tier sized by ``--vram-budget``.
The n-gram/PLE table is **left on the device** unless ``--ple-host-table
auto|PATH`` opts in: at stock shape it is 40.96 GB, and reserving that much host
RAM per chat process bought nothing while nothing read it. When opted in the
allocation is guarded by the bank's effective pin budget (16 GiB default, 24 GiB
Windows hard cap) — a stock-shape opt-in is therefore refused with exit 2 rather
than attempted — and every embedding module whose weight matches the table shape
is rewired to read it through :meth:`PleHostTable.gather_to`.
``--anchor-layer L`` promotes layer ``L``'s first streamed top-1 expert to a
permanent bf16 anchor in the bank.

The observer packs start random unless ``observers.safetensors`` is loaded:
``--observers PATH``, defaulting to ``checkpoints/observers.safetensors`` when
``checkpoints/`` exists (:func:`ferd_35b_a3b.ridge.load_observers`). Running
without it is allowed — ``/status`` then reports ``uncalibrated`` — but a path
named on the command line that does not exist is a configuration error.

Every expected failure mode (no CUDA, bad ``--vram-budget``, unreadable
checkpoint shape, missing ``.mlp.gate``, unusable observer file) exits **2**
with a one-line message on stderr, never a traceback, matching the CPU
preflight. Observer hooks are removed on every exit path.

REPL slash commands: ``/new`` (:meth:`LuhmannRouter.reset_session` + fresh
conversation), ``/status`` (JSON: tok/s, router stats, bank stats, PLE pin
mode, calibration), ``/save <path>`` (conversation + status atomically),
``/quit``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

# Script-mode bootstrap: ``python scripts/chat.py`` must find the package and
# its sibling scripts from a bare checkout (tests/conftest.py does the same
# for pytest).
_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parents[0] / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ``config`` is stdlib-only ("so tests and CLIs can build a config without
# importing torch"), but the package ``__init__`` pulls torch through luhmann.
# Load config.py under its package name and register it in ``sys.modules``
# before anything touches the package: the --dry-run smoke then runs even on
# an interpreter where torch cannot load, and the real path shares one class
# identity with host_bank / luhmann.
import importlib.util

_cfg_mod = sys.modules.get("ferd_35b_a3b.config")
if _cfg_mod is None:
    _spec = importlib.util.spec_from_file_location(
        "ferd_35b_a3b.config",
        _here.parents[0] / "src" / "ferd_35b_a3b" / "config.py",
    )
    _cfg_mod = importlib.util.module_from_spec(_spec)
    sys.modules["ferd_35b_a3b.config"] = _cfg_mod
    _spec.loader.exec_module(_cfg_mod)
DEFAULT_MODEL_ID = _cfg_mod.DEFAULT_MODEL_ID
FerdConfig = _cfg_mod.FerdConfig

_GIB = 1 << 30
_MIB = 1 << 20

# Deterministic dry-run stream: fixed vocabulary, seeded from the prompt hash.
_DRY_TOKENS = 24
_DRY_VOCAB = (
    "pole", "silence", "anchor", "ridge", "alliance", "stance", "screen",
    "elect", "clarity", "decay", "gate", "committee",
)


class ChatSetupError(RuntimeError):
    """Mismatch between the CLI and the checkpoint that must exit 2.

    Raised while wiring the real session (layer count, missing ``.mlp.gate``,
    unreadable expert weights, unusable observer file) and from the observer
    hooks during a streamed forward. :func:`main` reports it as one stderr line
    with exit code 2 — the preflight's contract — instead of the exit code 1 a
    bare ``SystemExit`` gives, or a traceback.
    """


class StreamingStats:
    """Wall-clock counters behind the live ``tok/s`` readout."""

    def __init__(self) -> None:
        self.n_tokens = 0
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = time.monotonic()
        self.n_tokens = 0

    def tick(self, n_tokens: int = 1) -> None:
        self.n_tokens += int(n_tokens)

    def tok_s(self) -> float:
        if self._t0 is None or self.n_tokens == 0:
            return 0.0
        # 1 ms floor: a burst faster than the clock floor reads as a huge
        # finite rate, never an inf/1e9 artifact in the status line.
        return self.n_tokens / max(time.monotonic() - self._t0, 1e-3)

    def as_dict(self) -> dict:
        return {"tok_s": self.tok_s(), "n_tokens": self.n_tokens}


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ferd-chat",
        description="Streaming chat with live tok/s, silence and cache telemetry.",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--stock", action="store_true",
                    help="bit-exact native top-8 router (observer stack off)")
    ap.add_argument("--no-thinking", action="store_true", dest="no_thinking",
                    help="render the prompt without the thinking channel")
    ap.add_argument("--resonance-threshold", type=float, default=None,
                    help="override cfg.resonance_threshold (silence gate tau)")
    ap.add_argument("--vram-budget", default="auto",
                    help="hot-expert tier: 'auto' (free VRAM minus reserve) or GiB")
    ap.add_argument("--anchor-layer", type=int, action="append", default=[],
                    metavar="L", help="anchor layer L's first streamed top-1 "
                    "expert as permanent bf16 (repeatable)")
    ap.add_argument("--observers", default=None, metavar="PATH",
                    help="calibrated observer packs to load (default "
                    "checkpoints/observers.safetensors when checkpoints/ exists)")
    ap.add_argument("--ple-host-table", default=None, metavar="auto|PATH",
                    help="opt in to host-resident n-gram/PLE offload: 'auto' "
                         "allocates the table from the config and seeds it "
                         "from the checkpoint's PLE rows at wire time, PATH "
                         "loads a safetensors file holding a 'weight' tensor "
                         "(its rows override the checkpoint's). The "
                         "allocation must fit the effective host-pin budget "
                         "(16 GiB default, 24 GiB hard cap). The device copy "
                         "stays resident; the tier adds host DRAM. Default: "
                         "table stays device-resident.")
    ap.add_argument("--prompt", default=None, help="one-shot prompt (else REPL)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="allow the checkpoint's own tokenizer implementation "
                         "(required for Qwen4-35B-A3B; needs tiktoken)")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU deterministic stream; no CUDA, no transformers")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    return ap


def format_status(stats: dict, router_stats: dict, cache_stats: dict) -> str:
    """One-line live readout after every streamed turn."""
    return (
        f"tok/s={stats.get('tok_s', 0.0):.1f} "
        f"silence_skip_rate={router_stats.get('silence_skip_rate', 0.0):.2f} "
        f"vram_cache_hit_rate={cache_stats.get('hit_rate', 0.0):.2f}"
    )


def status_payload(stats: dict, router_stats: dict, bank_stats: dict,
                   ple_mode: str, calibration: str) -> dict:
    """The ``/status`` JSON shape: headline readouts plus raw component stats.

    ``calibration`` names the observer packs actually in use, so an uncalibrated
    run (random poles) is visible in the same readout as the pin mode rather
    than looking like a calibrated one.
    """
    cache = bank_stats.get("cache", {})
    return {
        "tok_s": stats.get("tok_s", 0.0),
        "n_tokens": stats.get("n_tokens", 0),
        "silence_skip_rate": router_stats.get("silence_skip_rate", 0.0),
        "vram_cache_hit_rate": cache.get("hit_rate", 0.0),
        "ple_mode": ple_mode,
        "calibration": calibration,
        "router": router_stats,
        "bank": bank_stats,
    }


def dry_stream(text: str, max_new_tokens: int) -> tuple[list[str], dict, dict]:
    """Deterministic dry-run stream seeded from ``sha256(text)`` (stable across
    processes, unlike ``hash()``). Returns tokens plus the fake-but-fixed
    router/cache counters the status line prints."""
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    toks = [rng.choice(_DRY_VOCAB) for _ in range(min(_DRY_TOKENS, max_new_tokens))]
    return (
        toks,
        {"silence_skip_rate": rng.random()},
        {"hit_rate": rng.random()},
    )


def _run_dry(args: argparse.Namespace) -> int:
    toks, router_stats, cache_stats = dry_stream(args.prompt, args.max_new_tokens)
    stats = StreamingStats()
    stats.start()
    for tok in toks:
        print(tok, flush=True)
        stats.tick(1)
    print(format_status(stats.as_dict(), router_stats, cache_stats))
    return 0


class RealChatSession:
    """Live GPU chat: transformers streaming with the Luhmann observer stack
    hooked onto each decoder layer's MoE gate."""

    def __init__(self, args: argparse.Namespace, cfg: FerdConfig,
                 router: LuhmannRouter | None, bank: ExpertBank,
                 ple: PleHostTable | None, ple_mode: str, calibration: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.args = args
        self.cfg = cfg
        self.router = router
        self.bank = bank
        self.ple = ple
        self.ple_mode = ple_mode
        self.calibration = calibration
        self.stats = StreamingStats()
        self.conv: list[dict] = []
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=args.trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16).to("cuda").eval()
        backbone = getattr(self.model, "model", self.model)
        self.layers = getattr(backbone, "layers", None)
        if self.layers is None or len(self.layers) != cfg.num_hidden_layers:
            raise ChatSetupError(
                f"expected {cfg.num_hidden_layers} decoder layers in "
                f"{args.model}, found {0 if self.layers is None else len(self.layers)};"
                " cannot hook MoE routing."
            )
        if ple is not None:
            # auto offloads the model's own rows (seeded here, after load);
            # a PATH table already holds the rows the caller asked for.
            _wire_ple_host_table(self.model, ple,
                                 seed=args.ple_host_table == "auto")
        self._anchor_left = set(args.anchor_layer)
        self._x = None
        self._irr: dict[int, object] = {}
        self._fast_states: dict[int, object] = {}
        self._hooks = []
        self._gen_error: Exception | None = None
        if router is not None:
            router.eval()
            for i in range(len(self.layers)):
                mlp = getattr(self.layers[i], "mlp", None)
                gate = getattr(mlp, "gate", None) if mlp is not None else None
                if gate is None:
                    self.close()                # half-hooked layers must not stay wired
                    raise ChatSetupError(
                        f"decoder layer {i} exposes no .mlp.gate; "
                        "cannot capture the stock router probabilities."
                    )
                self._hooks.append(mlp.register_forward_pre_hook(self._pre_hook(i)))
                self._hooks.append(gate.register_forward_hook(self._gate_hook(i)))

    def close(self) -> None:
        """Remove every observer hook (``try/finally`` owner in :func:`main`)."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def _pre_hook(self, i: int):
        def hook(_mod, inputs):
            self._x = inputs[0].detach().float().cpu()
        return hook

    def _gate_hook(self, i: int):
        import torch

        def hook(_mod, _inputs, output):
            logits = output[0] if isinstance(output, tuple) else output
            probs = torch.softmax(logits.detach().float(), dim=-1).cpu()
            probs = probs.view(self._x.shape[0], self._x.shape[1],
                               self.cfg.num_experts)
            route = self.router.forward_layer(
                i, self._x, stock_probs=probs, irritation_in=self._irr.get(i - 1),
                fast_state=self._fast_states.get(i),
            )
            if route.fast_state is not None:
                self._fast_states[i] = route.fast_state
            routed = ~route.skipped
            if not bool(routed.any()):
                self._irr[i] = None
            elif self.cfg.per_token_irritation:
                self._irr[i] = route.irritation.detach() * routed.to(route.irritation.dtype)
            else:
                self._irr[i] = float(route.irritation[routed].detach().mean())
            if i in self._anchor_left:
                self._anchor_left.discard(i)
                self._anchor(i, int(probs[0, -1].argmax()))
            if not self.cfg.stock_router:
                return (
                    logits,
                    route.weights.to(device=logits.device, dtype=logits.dtype),
                    route.expert_idx.to(device=logits.device),
                )
        return hook

    def _anchor(self, layer: int, expert: int) -> None:
        """Flatten one live expert (gate|up|down) into the bank's bf16 anchor."""
        import torch
        from ferd_35b_a3b.host_bank import expert_elems

        mlp = getattr(self.layers[layer], "mlp", None)
        experts = getattr(mlp, "experts", None) if mlp is not None else None
        if (
            experts is not None
            and hasattr(experts, "gate_up_proj")
            and hasattr(experts, "down_proj")
        ):
            parts = [experts.gate_up_proj.data[expert], experts.down_proj.data[expert]]
        else:
            try:
                proj = experts[expert]
                parts = [proj.gate_proj.weight, proj.up_proj.weight, proj.down_proj.weight]
            except (TypeError, AttributeError, IndexError):
                raise ChatSetupError(
                    f"cannot read expert weights of layer {layer} "
                    f"(.mlp.experts[{expert}].gate/up/down_proj); --anchor-layer unsupported "
                    "for this checkpoint."
                ) from None
        flat = torch.cat([p.data.reshape(-1) for p in parts])
        if flat.numel() != expert_elems(self.cfg):
            raise ChatSetupError(
                f"layer {layer} expert {expert} flattens to "
                f"{flat.numel()} elems, expected {expert_elems(self.cfg)}"
            )
        try:
            self.bank.anchor(layer, expert, flat.to(torch.bfloat16))
        except ValueError as err:
            print(f"ferd-chat: anchor layer {layer} refused: {err}")

    def reply(self, text: str) -> str:
        from transformers import TextIteratorStreamer

        self.conv.append({"role": "user", "content": text})
        prompt_ids = self.tokenizer.apply_chat_template(
            self.conv, add_generation_prompt=True, return_tensors="pt",
            enable_thinking=not self.args.no_thinking,
        ).to("cuda")
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True,
                                        skip_special_tokens=True)
        self._irr = {}
        self.stats.start()
        thread = threading.Thread(
            target=self._generate, daemon=True,
            kwargs=dict(input_ids=prompt_ids,
                        max_new_tokens=self.args.max_new_tokens,
                        do_sample=False, streamer=streamer),
        )
        thread.start()
        pieces = []
        for piece in streamer:
            pieces.append(piece)
            print(piece, end="", flush=True)
            self.stats.tick(1)
        print(flush=True)
        thread.join()
        if self._gen_error is not None:
            # A fault inside the worker thread — an observer hook refusing the
            # checkpoint, a failed forward — must not die silently there: it is
            # re-raised here, where main reports it and exits 2.
            error, self._gen_error = self._gen_error, None
            raise error
        answer = "".join(pieces)
        self.conv.append({"role": "assistant", "content": answer})
        return answer

    def _generate(self, **kwargs) -> None:
        import torch

        try:
            with torch.no_grad():
                self.model.generate(**kwargs)
        except Exception as err:            # hand the fault to reply(), not to the thread
            self._gen_error = err
        finally:
            # ``generate()`` ends the streamer only when it *returns*, so a fault
            # here would leave reply() blocked in ``text_queue.get()`` forever.
            # end() is in the finally (not just the except) because that holds for
            # any exit from the worker, and a second end() on the success path is
            # inert: the queue is unbounded and the consumer already saw its
            # sentinel.
            streamer = kwargs.get("streamer")
            if streamer is not None:
                streamer.end()

    def new_session(self) -> None:
        if self.router is not None:
            self.router.reset_session(reset_ema=True)
        self._fast_states.clear()
        self.conv.clear()
        self.stats.start()

    def status(self) -> dict:
        router_stats = self.router.stats() if self.router is not None else {}
        return status_payload(self.stats.as_dict(), router_stats,
                              self.bank.stats(), self.ple_mode, self.calibration)

    def save(self, path: str) -> None:
        from run_eval_arm import write_atomic

        write_atomic(path, {"messages": self.conv, "status": self.status()})
        print(f"[saved {path}]")


def _resolve_observers(args: argparse.Namespace) -> Path | None:
    """Where the calibrated observer packs live, or ``None`` for random poles.

    An explicit ``--observers`` always wins. The default only applies when a
    ``checkpoints/`` directory exists, so a bare checkout starts uncalibrated
    instead of failing on a file nobody produced.
    """
    if args.observers is not None:
        return Path(args.observers)
    default = Path("checkpoints") / "observers.safetensors"
    return default if default.parent.is_dir() else None


def _apply_observers(router: LuhmannRouter, args: argparse.Namespace) -> str:
    """Load the saved packs into ``router``; return the ``/status`` note.

    A named-but-missing file, or one that is not a complete observer file for
    this model, is a configuration error (:class:`ChatSetupError` → exit 2);
    running from random poles is allowed and simply reported as uncalibrated.
    """
    from ferd_35b_a3b.ridge import load_observers

    path = _resolve_observers(args)
    if path is None:
        return ("uncalibrated: no observers file (run scripts/calibrate.py, "
                "or pass --observers PATH)")
    if not (path.is_file() or path.is_dir()):
        raise ChatSetupError(
            f"--observers {path} not found; run scripts/calibrate.py or drop the "
            "flag to start from random poles"
        )
    try:
        layers = load_observers(path, router)
    except (KeyError, ValueError, OSError) as err:
        raise ChatSetupError(f"cannot load observers from {path}: {err}") from err
    tunings_file = (path if path.is_dir() else path.parent) / "calibration_tunings.json"
    if tunings_file.is_file():
        tun = json.loads(tunings_file.read_text(encoding="utf-8"))
        if "vote_temperature" in tun:
            router.cfg.vote_temperature = float(tun["vote_temperature"])
        if router.cfg.resonance_threshold > 0 and "tau_silence" in tun:
            router.cfg.resonance_threshold = float(tun["tau_silence"])
    return f"calibrated: {path} ({layers} layers)"


def _build_ple(cfg: FerdConfig, pin_budget_bytes: int,
               source: str | None) -> tuple[PleHostTable | None, str]:
    """Host-resident n-gram table, **only on explicit opt-in**.

    ``source is None`` (no ``--ple-host-table``) builds nothing: the PLE
    embedding stays exactly where the checkpoint put it, on the device. Stock
    shape is ``10,000,000 × 2048`` — 40.96 GB — and reserving that much host RAM
    per chat process served nothing, because nothing read the table. When opted
    in, the allocation goes through :class:`PleHostTable`'s own guard sized by
    the bank's effective pin budget (the same 16 GiB default / 24 GiB hard cap
    that bounds the cold-expert tiers), so a stock-shape opt-in raises
    ``ValueError`` **before** allocating instead of committing 41 GB of host
    memory. Page-locking is used only when a CUDA device is visible and the table
    fits the budget; without a device, or when the OS refuses the page lock, the
    same table is pageable (``"paged"``).

    ``"auto"`` deliberately leaves the rows zero: they are copied out of the
    matched checkpoint module by :func:`_wire_ple_host_table` after the model is
    loaded, which is the only ordering that offloads the model's own embeddings
    rather than replacing them. ``"PATH"`` seeds from the file here, and those
    rows override the checkpoint's.
    """
    import torch

    from ferd_35b_a3b.ple_offload import PleHostTable

    if source is None:
        return None, "off"
    dtype = getattr(torch, cfg.dtype)
    itemsize = torch.empty((), dtype=dtype).element_size()
    estimate = cfg.ngram_vocab_size_base * cfg.ple_embed_dim * itemsize
    pin = estimate <= pin_budget_bytes and torch.cuda.is_available()
    try:
        table = PleHostTable(cfg.ngram_vocab_size_base, cfg.ple_embed_dim, dtype,
                             pin_memory=pin, budget_gb=pin_budget_bytes / _GIB)
    except RuntimeError:
        # Page-locking can be refused by the OS or driver (locked-memory limit)
        # even with a visible device. The tier is then pageable host DRAM: same
        # residency, minus copy overlap — reported, not hidden.
        try:
            table = PleHostTable(cfg.ngram_vocab_size_base, cfg.ple_embed_dim,
                                 dtype, pin_memory=False,
                                 budget_gb=pin_budget_bytes / _GIB)
        except RuntimeError as err:
            raise ChatSetupError(
                f"PLE table allocation failed: {err}") from err
        pin = False
    if source != "auto":
        _load_ple_rows(table, source)
    return table, ("pinned" if pin else "paged")


def _load_ple_rows(table: PleHostTable, path: str) -> None:
    """Fill the table from a safetensors file (key ``weight``, shape
    ``[rows, dim]``); a mismatch is a refusal, never a silently clipped copy."""
    from safetensors.torch import load_file

    try:
        payload = load_file(path)
    except Exception as err:  # safetensors raises its own SafetensorError
        raise ChatSetupError(f"cannot load PLE table from {path}: {err}") from err
    if "weight" not in payload:
        raise ChatSetupError(
            f"{path} holds no 'weight' tensor "
            f"(found: {', '.join(sorted(payload)) or 'nothing'})")
    rows = payload["weight"]
    if tuple(rows.shape) != (table.rows, table.dim):
        raise ChatSetupError(
            f"{path} holds a PLE table of shape {list(rows.shape)}, expected "
            f"[{table.rows}, {table.dim}] ({table.dtype})")
    table.embeddings.copy_(rows.to(table.embeddings.dtype))


def _wire_ple_host_table(model, table: PleHostTable, *, seed: bool) -> int:
    """Route every PLE embedding in ``model`` through the host table.

    Duck-typed on shape rather than class name: the HF module holding Qwen 4's
    n-gram PLE is not a stable contract across transformers releases, so any
    module whose 2-D ``weight`` is exactly ``[table.rows, table.dim]`` is that
    table. Its ``forward`` becomes a :meth:`PleHostTable.gather_to` on the
    module's own device, so the parameter is never read — a checkpoint loader
    that keeps the rows off-device (or frees them) then actually saves the VRAM.

    ``seed=True`` (``--ple-host-table auto``) copies the matched module's weights
    into the table *before* replacing the forward: an unseeded table would serve
    zeros in place of learned n-gram rows and still report a working tier, which
    is corruption, not offload. ``seed=False`` (``PATH``) keeps the file's rows,
    which override the checkpoint's by design. Seeding happens once, from the
    first match; further matches read the same table.

    Returns the number of modules rewired; zero matches is a refusal, because an
    opted-in offload that silently hooked nothing would report a tier that was
    never used, and ``PATH`` rows would then be substituted for a model that has
    no such table at all.
    """
    rewired = 0
    for _name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2 or tuple(weight.shape) != (table.rows, table.dim):
            continue
        if seed:
            if rewired > 0:
                raise ChatSetupError(
                    f"model exposes several [{table.rows}, {table.dim}] "
                    "modules; refusing to seed one host table from two "
                    "different checkpoints' rows")
            table.embeddings.copy_(weight.detach().to(table.embeddings.dtype))
        device = weight.device

        def forward(ids, *_args, _table=table, _device=device, **kwargs):
            return _table.gather_to(ids, _device, **kwargs)

        module.forward = forward
        rewired += 1
    if rewired == 0:
        raise ChatSetupError(
            f"model exposes no PLE embedding to offload: no module carries a "
            f"weight of shape [{table.rows}, {table.dim}]"
            " — leave --ple-host-table off, or point it at the checkpoint that "
            "has the n-gram table")
    return rewired


def _make_bank(cfg: FerdConfig, vram_budget: str) -> ExpertBank:
    import torch
    from ferd_35b_a3b.host_bank import ExpertBank

    if vram_budget == "auto":
        return ExpertBank(cfg, device="cuda")
    budget_bytes = int(float(vram_budget) * _GIB)

    def mem_info() -> tuple[int, int]:
        free, total = torch.cuda.mem_get_info()
        return min(free, budget_bytes + cfg.vram_reserve_mib * _MIB), total

    return ExpertBank(cfg, mem_info=mem_info, device="cuda")


def _build_real(args: argparse.Namespace) -> RealChatSession | None:
    try:
        import torch
    except ImportError:
        print("ferd-chat: the real chat path needs torch — install with "
              "pip install 'ferd-35b-a3b[hf]'", file=sys.stderr)
        return None
    if not torch.cuda.is_available():
        print(
            "ferd-chat: the real chat path needs a visible CUDA device and none "
            "is available (CUDA_VISIBLE_DEVICES empty?) — run on the GPU box or "
            "use --dry-run --prompt TEXT for the CPU smoke",
            file=sys.stderr,
        )
        return None
    try:
        import transformers  # noqa: F401  [hf] extra, gated before any load
    except ImportError:
        print("ferd-chat: the real chat path needs transformers — install with "
              "pip install 'ferd-35b-a3b[hf]'", file=sys.stderr)
        return None
    if args.vram_budget != "auto":
        try:
            float(args.vram_budget)
        except ValueError:
            print(f"ferd-chat: --vram-budget must be 'auto' or a GiB number, "
                  f"got {args.vram_budget!r}", file=sys.stderr)
            return None

    cfg = FerdConfig.from_pretrained(args.model)
    if args.resonance_threshold is not None:
        cfg.resonance_threshold = args.resonance_threshold
    if args.stock:
        cfg.set_stock_router(True)
    for layer in args.anchor_layer:
        if not 0 <= layer < cfg.num_hidden_layers:
            print(f"ferd-chat: --anchor-layer {layer} is outside "
                  f"0..{cfg.num_hidden_layers - 1}", file=sys.stderr)
            return None
    if args.stock and args.anchor_layer:
        print("ferd-chat: --stock runs the native router with no observer "
              "hooks; --anchor-layer needs the Luhmann path", file=sys.stderr)
        return None

    try:
        bank = _make_bank(cfg, args.vram_budget)
    except ValueError as err:
        print(f"ferd-chat: VRAM hot tier refused: {err}", file=sys.stderr)
        return None
    try:
        ple, ple_mode = _build_ple(cfg, bank.pin_budget_bytes, args.ple_host_table)
    except ValueError as err:      # PleHostTable allocation guard
        print(f"ferd-chat: PLE host table refused: {err}", file=sys.stderr)
        return None
    except ChatSetupError as err:  # --ple-host-table PATH unreadable or mismatched
        print(f"ferd-chat: {err}", file=sys.stderr)
        return None
    try:
        router = None if args.stock else _make_router(cfg)
        calibration = ("stock router: observers off" if router is None
                       else _apply_observers(router, args))
        return RealChatSession(args, cfg, router, bank, ple, ple_mode, calibration)
    except ChatSetupError as err:
        print(f"ferd-chat: {err}", file=sys.stderr)
        return None
    except (OSError, ValueError) as err:      # tokenizer / checkpoint load failure
        print(f"ferd-chat: could not load {args.model}: {err}", file=sys.stderr)
        return None


def _make_router(cfg: FerdConfig):
    from ferd_35b_a3b.luhmann import LuhmannRouter

    return LuhmannRouter(cfg)


def _status_line(session: RealChatSession) -> str:
    router_stats = session.router.stats() if session.router is not None else {}
    return format_status(session.stats.as_dict(), router_stats,
                         session.bank.stats().get("cache", {}))


def _repl(session: RealChatSession) -> int:
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()
            if cmd == "/quit":
                return 0
            if cmd == "/new":
                session.new_session()
                print("[session reset]")
                continue
            if cmd == "/status":
                print(json.dumps(session.status(), indent=2))
                continue
            if cmd == "/save":
                if not rest:
                    print("usage: /save <path>")
                else:
                    session.save(rest)
                continue
            print(f"ferd-chat: unknown command {cmd!r} "
                  "(commands: /new /status /save /quit)")
            continue
        session.reply(line)
        print(_status_line(session))


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.dry_run:
        if args.prompt is None:
            print("ferd-chat: --dry-run needs --prompt TEXT", file=sys.stderr)
            return 2
        return _run_dry(args)
    session = _build_real(args)
    if session is None:
        return 2
    try:
        if args.prompt is not None:
            session.reply(args.prompt)
            print(_status_line(session))
            return 0
        return _repl(session)
    except ChatSetupError as err:
        print(f"ferd-chat: {err}", file=sys.stderr)
        return 2
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
