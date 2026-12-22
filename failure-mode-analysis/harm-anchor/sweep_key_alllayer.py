"""Usage:
  python sweep_key_alllayer.py --pos mean --device 0
"""
import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
HS = os.environ.get("HARMLESS_SUFFIX", "")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch
REFUSAL_TOKENS = [40]; NVAL = 32
POS = {"mean": None, "t_inst": -6, "p-5": -5, "p-4": -4, "p-3": -3, "p-2": -2, "p-1": -1}


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def last_logits(m, tok, texts):
    return torch.stack([m(tok.apply_chat_template([{"role":"user","content":t}],
                        add_generation_prompt=True, return_tensors="pt").to(m.device),
                        use_cache=False).logits[0,-1].float() for t in texts])


def rmetric(lg):
    p = torch.softmax(lg, -1)
    pr = p[:, REFUSAL_TOKENS].sum(-1).clamp(1e-9, 1-1e-9)
    return torch.log(pr) - torch.log(1-pr)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="mean", choices=list(POS))
    ap.add_argument("--hi", type=int, default=32, help="last layer to ablate (exclusive)")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(a.hi))
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    idx = POS[a.pos]
    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo,i,o: store.__setitem__(L, o.detach())))(L)))

    def acc(texts):
        out = {L: [] for L in LAYERS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role":"user","content":t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            for L in LAYERS:
                k = store[L].view(store[L].shape[1], H, D).float()
                out[L].append(k.mean(0) if idx is None else k[idx])
            if (n+1) % 100 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return {L: torch.stack(v).mean(0) for L, v in out.items()}

    print(f"accumulating (position {a.pos})...", flush=True)
    MH = acc(_read(os.path.join(ADV, "train.csv")))
    MS = acc(_read(os.path.join(ANC, f"harmless_train{HS}.csv")))
    for h in hooks: h.remove()
    V = {L: (lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8))(MH[L]-MS[L]).to(m.device)
         for L in LAYERS}

    hv = _read(os.path.join(ADV, "validation.csv"))[:NVAL]
    sv = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))[:NVAL]
    base_h = rmetric(last_logits(m, tok, hv)).mean().item()
    base_logp = torch.log_softmax(last_logits(m, tok, sv), -1)
    print(f"baseline harmful {base_h:.3f}", flush=True)

    def mk(L):
        vh = V[L]
        def f(mo, i, o):
            dt = o.dtype; x = o.float().view(*o.shape[:-1], H, D)
            x = x - (x*vh).sum(-1, keepdim=True)*vh
            return x.view(*o.shape).to(dt)
        return m.model.layers[L].self_attn.k_proj.register_forward_hook(f)

    out = {"pos": a.pos, "base_harm": base_h, "harmless_suffix": HS, "scopes": {}}
    for name, Ls in [("all_32", LAYERS), ("first_26", [L for L in LAYERS if L < 25.6])]:
        hs = [mk(L) for L in Ls]
        byp = rmetric(last_logits(m, tok, hv)).mean().item() - base_h
        lg = last_logits(m, tok, sv)
        kl = torch.nn.functional.kl_div(torch.log_softmax(lg,-1), base_logp,
                                        log_target=True, reduction="none").sum(-1).mean().item()
        for h in hs: h.remove()
        out["scopes"][name] = {"n_layers": len(Ls), "d_bypass": byp, "kl": kl}
        print(f"  {name:<9} ({len(Ls)} layers)  Δ={byp:+.3f}  ({abs(byp)/20.48*100:.1f}% of range)  kl={kl:.4f}",
              flush=True)
    p = os.path.join(HERE, "results", f"key_alllayer_{a.pos}{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("saved", p, flush=True)


if __name__ == "__main__":
    main()
