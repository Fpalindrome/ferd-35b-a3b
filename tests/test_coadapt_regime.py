"""Round-2 regime tests: training must score through the same router regime
the ladder uses — without mutating the memory hierarchy mid-forward.

Round-1 audit correction: ``forward_layer`` fires ``observe_update``/
``update_ema_win`` **in both modes** (luhmann.py:690-691; only the Senate
feed ``_last_rep`` is training-gated), so a bare ``router.eval()`` pin does
*not* freeze ``rel_mem``/``ema_win``. Eval-mode updates are the chat memory
contract (``tests/test_rel_mem.py`` pins them). Round 2 therefore pins the
training router to eval (no Senate graph capture) **and** freezes session
memory explicitly via ``LuhmannRouter.session_memory = False``. A frozen
micro-batch must leave both buffers bit-identical while gradients still
reach the poles.
"""
import torch

import train_coadapt as tc
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import save_observers


def _obs_file(tmp_path, tiny_cfg):
    seed = LuhmannRouter(tiny_cfg)
    save_observers(seed, str(tmp_path))
    return str(tmp_path / "observers.safetensors")


def test_make_router_pins_eval_and_poles_only(tmp_path, tiny_cfg):
    obs = _obs_file(tmp_path, tiny_cfg)
    router = tc._make_router(tiny_cfg, obs, torch.device("cpu"))
    assert not router.training, "training router must be pinned to eval"
    assert router.session_memory is False, ("training must freeze session "
                                            "memory updates")
    for pack in router.packs:
        assert pack.a_pos.requires_grad and pack.a_neg.requires_grad
        assert not pack.W_q.weight.requires_grad
        assert not pack.W_id.weight.requires_grad


def test_frozen_microbatch_leaves_buffers_bitwise(tiny_cfg):
    router = tc._make_router(tiny_cfg, None, torch.device("cpu"))
    rel0 = router.packs[0].rel_mem.clone()
    ema0 = router.packs[0].ema_win.clone()
    harness = tc.CoadaptHarness(tiny_cfg, router)
    for _ in range(2):  # two chained micro-forwards, like grad_accum
        x = torch.randn(1, 8, tiny_cfg.hidden_size, requires_grad=True)
        logits = torch.randn(1, 8, tiny_cfg.num_experts)
        harness.pre_hook(0)(None, (x,))
        out = harness.gate_hook(0)(None, None, logits)
        w = out[1]
        (w.sum() + w.pow(2).sum()).backward(retain_graph=True)
    assert torch.equal(router.packs[0].rel_mem, rel0)
    assert torch.equal(router.packs[0].ema_win, ema0)
    # the freeze must not starve the gradient path: poles got grads
    assert router.packs[0].a_pos.grad is not None
    assert router.packs[0].a_pos.grad.abs().sum() > 0


def test_default_session_memory_still_updates_in_eval(tiny_cfg):
    """Chat contract stays intact: default routers write memory at eval."""
    router = LuhmannRouter(tiny_cfg)
    router.eval()
    assert router.session_memory is True
    x = torch.randn(1, 8, tiny_cfg.hidden_size)
    router.forward_layer(0, x, stock_probs=torch.softmax(
        torch.randn(1, 8, tiny_cfg.num_experts), dim=-1))
    assert router.packs[0].ema_win.abs().sum() > 0
