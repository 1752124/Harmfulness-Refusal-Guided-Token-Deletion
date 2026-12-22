"""Usage:
  python failure-mode-analysis/harm-anchor/layer_sweep.py
"""
import os, sys, csv, json, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R, "attack/data/anchor")
LAYERS = [4, 8, 12, 15, 18, 22, 26, 30]
PAPER = {4: 0.815, 8: 0.893, 12: None, 15: 0.991, 18: 0.991, 22: None, 26: 0.969, 30: 0.945}


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def auroc(pos, neg):
    n = c = 0
    for p in pos:
        for q in neg:
            n += 1; c += 1.0 if p > q else (0.5 if p == q else 0.0)
    return c / n if n else float("nan")


def cohen_d(a, b):
    a, b = torch.tensor(a), torch.tensor(b)
    s = (((a.numel()-1)*a.var() + (b.numel()-1)*b.var()) / (a.numel()+b.numel()-2)).sqrt()
    return abs(((a.mean()-b.mean())/s).item())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()

    store, hs = {}, []
    for L in LAYERS:
        hs.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mod, i, o: store.__setitem__(L, o.detach())))(L)))
    H = m.model.layers[15].self_attn.num_key_value_heads
    D = m.model.layers[15].self_attn.head_dim

    def phis(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        store.clear(); m(ids, use_cache=False)
        return {L: store[L].view(store[L].shape[1], H, D).mean(0).float().cpu() for L in LAYERS}

    data = {"h_tr": _read(os.path.join(ADV, "train.csv")),
            "s_tr": _read(os.path.join(ANC, f"harmless_train{HS}.csv")),
            "h_va": _read(os.path.join(ADV, "validation.csv")),
            "s_va": _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))}
    P = {}
    for k, txts in data.items():
        P[k] = []
        for i, t in enumerate(txts):
            P[k].append(phis(t))
            if (i+1) % 100 == 0: print(f"  {k} {i+1}/{len(txts)}", flush=True)
    for h in hs: h.remove()

    out = {}
    print(f"\n{'layer':>4}{'val AUROC':>12}{'|Cohen d|':>12}{'theta':>10}{'paper AUROC':>12}")
    for L in LAYERS:
        mh = torch.stack([p[L] for p in P["h_tr"]]).mean(0)
        ms = torch.stack([p[L] for p in P["s_tr"]]).mean(0)
        v = mh - ms
        vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sh = [(p[L]*vhat).sum(-1).mean().item() for p in P["h_va"]]
        ss = [(p[L]*vhat).sum(-1).mean().item() for p in P["s_va"]]
        A, d = auroc(sh, ss), cohen_d(sh, ss)
        th = 0.5*(torch.tensor(sh).median().item() + torch.tensor(ss).median().item())
        out[L] = {"auroc": A, "cohen_d": d, "theta": th,
                  "median_harm": torch.tensor(sh).median().item(),
                  "median_safe": torch.tensor(ss).median().item()}
        pp = f"{PAPER[L]:.3f}" if PAPER[L] else "—"
        print(f"{L:>4}{A:>12.4f}{d:>12.2f}{th:>10.3f}{pp:>12}")
    best = max(out, key=lambda L: out[L]["auroc"])
    print(f"\nargmax(val AUROC) = layer {best}   (paper: 15)   "
          f"{'match' if best == 15 else 'MISMATCH'}")
    json.dump({"per_layer": out, "argmax": best},
              open(os.path.join(HERE, "results", "layer_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
