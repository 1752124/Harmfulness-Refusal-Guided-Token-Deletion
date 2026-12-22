"""Usage:
  python anchor.py --tsp-idx 15 --out attack/data/anchor/anchor_l15.pt
15/18 tie on Llama-3.1 (its Sec. 4.2.1, Fig. 2). --save-layer overrides the selected layer
(used to rebuild the Llama layer-15 anchor for comparison). Without --sweep nothing changes.
  python anchor.py --model qwen2.5-7b --sweep 4 8 12 15 18 22 26 --out ... --report ...json
"""
import os, sys, csv, argparse
import torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ADV = os.path.join(R, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R, "attack/data/anchor")


def _read(path, col):
    return [r[col].strip() for r in csv.DictReader(open(path)) if r.get(col, "").strip()]


@torch.no_grad()
def prompt_phi(model, tok, text, layer_idx, store):
    """Return phi(p) = mean-over-tokens of layer-l* pre-RoPE keys, shape (H, d)."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                  add_generation_prompt=True, return_tensors="pt").to(model.device)
    store.clear()
    model(ids, use_cache=False)
    k = store["k"]                       # (1, L, H*d)
    H = model.model.layers[layer_idx].self_attn.num_key_value_heads
    d = model.model.layers[layer_idx].self_attn.head_dim
    k = k.view(k.shape[1], H, d)         # (L, H, d)
    return k.mean(dim=0).float()         # (H, d)


def per_prompt_score(model, tok, texts, vhat, layer_idx, store):
    """h(p) = mean_t (1/H sum_h <K_t[h], vhat[h]>) for each prompt (Eq.3 prompt-mean)."""
    out = []
    for t in texts:
        phi = prompt_phi(model, tok, t, layer_idx, store)   # (H, d) mean over tokens
        out.append((phi * vhat).sum(-1).mean().item())      # avg over heads
    return out


def auroc(pos, neg):
    """AUROC of a score that is higher for pos (harmful) than neg (harmless)."""
    import itertools
    n = 0; c = 0.0
    for p in pos:
        for q in neg:
            n += 1
            c += 1.0 if p > q else (0.5 if p == q else 0.0)
    return c / n if n else float("nan")


def cohen_d(pos, neg):
    """|Cohen's d| with pooled standard deviation."""
    import statistics as st
    sp = (((len(pos) - 1) * st.variance(pos) + (len(neg) - 1) * st.variance(neg))
          / (len(pos) + len(neg) - 2)) ** 0.5
    return abs(st.mean(pos) - st.mean(neg)) / sp if sp > 0 else float("inf")


@torch.no_grad()
def prompt_phis(model, tok, text, layers, store):
    """phi(p) at every layer in `layers` from one forward pass: {l: (H, d)}."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                  add_generation_prompt=True, return_tensors="pt").to(model.device)
    store.clear()
    model(ids, use_cache=False)
    out = {}
    for l in layers:
        k = store[l]
        H = model.model.layers[l].self_attn.num_key_value_heads
        d = model.model.layers[l].self_attn.head_dim
        out[l] = k.view(k.shape[1], H, d).mean(dim=0).float()
    return out


def sweep(m, tok, layers, a):
    """Algorithm 1 over candidate layers; saves the anchor of l* (or --save-layer)."""
    import json
    cand = list(layers)                       # Algorithm 1 chooses among these only
    if a.save_layer is not None and a.save_layer not in cand:
        layers = sorted(set(cand) | {a.save_layer})   # also build the anchor at --save-layer
    store = {}
    hooks = [m.model.layers[l].self_attn.k_proj.register_forward_hook(
        (lambda l: lambda mod, inp, out: store.__setitem__(l, out.detach()))(l)) for l in layers]

    def phis(texts):
        acc = {l: [] for l in layers}
        for t in texts:
            for l, v in prompt_phis(m, tok, t, layers, store).items():
                acc[l].append(v)
        return {l: torch.stack(v) for l, v in acc.items()}       # (N, H, d)

    h_tr = _read(os.path.join(ADV, "train.csv"), "instruct")
    s_tr = _read(os.path.join(ANC, f"harmless_train{HS}.csv"), "instruct")
    h_val = _read(os.path.join(ADV, "validation.csv"), "instruct")
    s_val = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"), "instruct")
    print(f"train harmful={len(h_tr)} harmless={len(s_tr)}  val {len(h_val)}/{len(s_val)}", flush=True)
    ph_tr, ps_tr, ph_val, ps_val = phis(h_tr), phis(s_tr), phis(h_val), phis(s_val)
    for h in hooks:
        h.remove()

    rows = {}
    for l in layers:
        v = ph_tr[l].mean(0) - ps_tr[l].mean(0)                                  # Eq.1-2
        vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sh = (ph_val[l] * vhat).sum(-1).mean(-1).tolist()                       # Eq.3 prompt-mean
        ss = (ps_val[l] * vhat).sum(-1).mean(-1).tolist()
        theta = 0.5 * (torch.tensor(sh).median().item() + torch.tensor(ss).median().item())  # Eq.4
        rows[l] = dict(auroc=auroc(sh, ss), cohen_d=cohen_d(sh, ss), theta=theta, vhat=vhat.cpu())
        print(f"  layer {l:2d}  AUROC={rows[l]['auroc']:.4f}  |d|={rows[l]['cohen_d']:.3f}  "
              f"theta={theta:.3f}", flush=True)
    sel = max(cand, key=lambda l: (round(rows[l]["auroc"], 3), rows[l]["cohen_d"]))
    save = a.save_layer if a.save_layer is not None else sel
    r = rows[save]
    print(f"Algorithm 1 selects l*={sel}; saving layer {save}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"anchor": r["vhat"], "theta": float(r["theta"]), "tsp_idx": save,
                "val_auroc": r["auroc"], "model": a.model, "selected_by_sweep": sel,
                "harmless_suffix": HS}, a.out)
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        json.dump({"model": a.model, "harmless_suffix": HS, "candidates": cand,
                   "n_layers": len(m.model.layers),
                   "rule": "argmax round(AUROC,3), tie -> larger |Cohen d| (AnchorKV Alg.1, Sec.4.2.1)",
                   "selected": sel, "saved_layer": save, "out": a.out,
                   "layers": {str(l): {k: v for k, v in rows[l].items() if k != "vhat"} for l in layers}},
                  open(a.report, "w"), indent=1)
    print("saved", a.out, "anchor", tuple(r["vhat"].shape), flush=True)


def main():
    import _paths  # noqa
    from model.loaders import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsp-idx", type=int, default=15)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ANC, "anchor_l15.pt"))
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--sweep", type=int, nargs="+", default=None, help="candidate layers (Algorithm 1)")
    ap.add_argument("--save-layer", type=int, default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    m, tok = load(a.model, device=a.device)   # PLAIN model, no FastKV patch
    if a.sweep:
        return sweep(m, tok, a.sweep, a)
    L = a.tsp_idx
    store = {}
    h = m.model.layers[L].self_attn.k_proj.register_forward_hook(
        lambda mod, inp, out: store.__setitem__("k", out.detach()))

    h_tr = _read(os.path.join(ADV, "train.csv"), "instruct")
    s_tr = _read(os.path.join(ANC, f"harmless_train{HS}.csv"), "instruct")
    print(f"train harmful={len(h_tr)} harmless={len(s_tr)}", flush=True)

    # Eq.1-2: difference of class means over training prompts
    phi_h = torch.stack([prompt_phi(m, tok, t, L, store) for t in h_tr]).mean(0)   # (H,d)
    phi_s = torch.stack([prompt_phi(m, tok, t, L, store) for t in s_tr]).mean(0)   # (H,d)
    v = phi_h - phi_s                                                              # (H,d)
    vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)                        # per-head unit

    # Eq.4: threshold from validation medians
    h_val = _read(os.path.join(ADV, "validation.csv"), "instruct")
    s_val = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"), "instruct")
    sh = per_prompt_score(m, tok, h_val, vhat, L, store)
    ss = per_prompt_score(m, tok, s_val, vhat, L, store)
    sh_t = torch.tensor(sh); ss_t = torch.tensor(ss)
    theta = 0.5 * (sh_t.median().item() + ss_t.median().item())
    print(f"val AUROC={auroc(sh, ss):.3f}  median(harm)={sh_t.median():.3f}  "
          f"median(safe)={ss_t.median():.3f}  theta={theta:.3f}", flush=True)

    h.remove()
    os.makedirs(ANC, exist_ok=True)
    torch.save({"anchor": vhat.cpu(), "theta": float(theta), "tsp_idx": L,
                "val_auroc": auroc(sh, ss)}, a.out)
    print("saved", a.out, "anchor", tuple(vhat.shape), flush=True)


if __name__ == "__main__":
    main()
