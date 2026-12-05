"""Throwaway: where does committee routing diverge from stock top-8? (cached pairs only)"""
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path("src").resolve()))
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter, _standardize_d
from ferd_35b_a3b.ridge import load_observers, _logit_targets

cfg = FerdConfig()
router = LuhmannRouter(cfg)
n = load_observers("checkpoints/observers.safetensors", router)
print("loaded keys:", n, "E =", cfg.num_experts, "top_k =", cfg.top_k,
      "cand =", cfg.local_candidates)
dev = "cuda" if torch.cuda.is_available() else "cpu"
router.to(dev).eval()

def overlap(a, b):
    """mean |topk(a) ∩ topk(b)| / k  (a,b: [T,E])"""
    k = min(a.shape[-1], 8)
    ta = a.topk(k, dim=-1).indices
    tb = b.topk(k, dim=-1).indices
    return (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).sum(-1).float().mean() / k

def corr(a, b):
    a = a - a.mean(-1, keepdim=True); b = b - b.mean(-1, keepdim=True)
    num = (a * b).sum(-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + 1e-9
    return (num / den).mean().item()

for L in [0, 6, 13, 20, 27, 33, 39]:
    pack = router.packs[L]
    sd = load_file(f"pairs_v2/layer_{L}.safetensors")
    X = sd["X"].float().to(dev); Yp = sd["Y_pos"].float().to(dev)
    Yt, _ = _logit_targets(Yp, cfg.top_k)
    with torch.no_grad():
        lp = X @ pack.a_pos.T                       # direct pole readout
        x = X.unsqueeze(0)
        d = pack.clarity(x)                         # [1,T,E]
        d2 = d[0]
        sA = pack.stage_a_scores(d)
        cand = pack.screen(d)                       # [1,T,K]
        # elected committee via full forward (fresh state per chunk)
        r2 = LuhmannRouter(cfg); load_observers("checkpoints/observers.safetensors", r2); r2.to(dev).eval()
        sel_idx, sel_w = [], []
        for a in range(0, X.shape[0], 512):
            rt = r2.forward_layer(L, x[:, a:a+512])
            sel_idx.append(rt.expert_idx[0]); sel_w.append(rt.weights[0])
        sel_idx = torch.cat(sel_idx); sel_w = torch.cat(sel_w)
        # mass landed on stock top-8 set
        stock_top = Yp.topk(cfg.top_k, dim=-1).indices       # [T,k]
        onehot = torch.zeros_like(Yp, dtype=torch.bool)
        onehot.scatter_(1, sel_idx, True)
        hit = (Yp > 0) & onehot                              # selected ∩ any prob
        mass = torch.where(onehot[:, :1].expand_as(sel_idx), False, False)
        on_stock = (sel_idx.unsqueeze(-1) == stock_top.unsqueeze(1)).any(-1)
        stock_mass = torch.where(on_stock, sel_w, torch.zeros_like(sel_w)).sum(-1)
        cov = (cand[0].unsqueeze(-1) == stock_top.unsqueeze(1)).any(-1).sum(-1).float().mean() / cfg.top_k
        print(f"L{L:>2}: pole corr {corr(lp, Yt):+.3f} ov {overlap(lp, Yt):.3f} | "
              f"clarity corr {corr(d2, Yt):+.3f} ov {overlap(d2, Yt):.3f} | "
              f"stageA ov {overlap(sA[0], Yt):.3f} | cand-cov(stock8 in top-K) {cov:.3f} | "
              f"elect: mass_on_stock8 {stock_mass.mean():.3f} /1.0, "
              f"w_l1 {sel_w.sum(-1).mean():.3f}")
