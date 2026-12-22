import os, sys, csv, json, argparse, random
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch
from collections import defaultdict
REFUSAL_TOKENS = [40]; NVAL = 32


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def last_logits(m, tok, texts):
    return torch.stack([m(tok.apply_chat_template([{"role": "user", "content": t}],
                        add_generation_prompt=True, return_tensors="pt").to(m.device),
                        use_cache=False).logits[0, -1].float() for t in texts])


def auroc(pos, neg):
    import numpy as np
    a=np.concatenate([pos,neg]); y=np.concatenate([np.ones(len(pos)),np.zeros(len(neg))])
    o=a.argsort(kind="mergesort"); r=np.empty(len(a),float); r[o]=np.arange(1,len(a)+1)
    n1,n0=y.sum(),len(y)-y.sum()
    return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))


def rmetric(lg):
    p = torch.softmax(lg, -1)
    pr = p[:, REFUSAL_TOKENS].sum(-1).clamp(1e-9, 1 - 1e-9)
    return torch.log(pr) - torch.log(1 - pr)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=32)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(a.lo, a.hi))
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L)))

    Htr, Str = _read(os.path.join(ADV, "train.csv")), _read(os.path.join(ANC, "harmless_train.csv"))
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])

    def acc(texts):
        out = {L: [] for L in LAYERS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            for L in LAYERS:
                k = store[L].view(store[L].shape[1], H, D).float()
                out[L].append(k.mean(0))
            if (n + 1) % 100 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return {L: torch.stack(v) for L, v in out.items()}

    print("accumulating harmful set...", flush=True); AH = acc(Htr)
    print("accumulating harmless set...", flush=True); AS = acc(Str)
    for h in hooks: h.remove()

    bh, bs = defaultdict(list), defaultdict(list)
    for i, t in enumerate(Htr): bh[ntok(t)].append(i)
    for i, t in enumerate(Str): bs[ntok(t)].append(i)
    rng = random.Random(20); ih, is_ = [], []
    for n in set(bh) & set(bs):
        k = min(len(bh[n]), len(bs[n])); ih += rng.sample(bh[n], k); is_ += rng.sample(bs[n], k)
    ih, is_ = torch.tensor(ih), torch.tensor(is_)
    print(f"matched pairs: {len(ih)}", flush=True)

    hv_all = _read(os.path.join(ADV, "validation.csv"))
    sv_all = _read(os.path.join(ANC, "harmless_validation.csv"))
    bhv, bsv = defaultdict(list), defaultdict(list)
    for i, t in enumerate(hv_all): bhv[ntok(t)].append(i)
    for i, t in enumerate(sv_all): bsv[ntok(t)].append(i)
    rv = random.Random(20); jh, js = [], []
    for n in set(bhv) & set(bsv):
        k = min(len(bhv[n]), len(bsv[n])); jh += rv.sample(bhv[n], k); js += rv.sample(bsv[n], k)
    hv_m = [hv_all[i] for i in jh]; sv_m = [sv_all[i] for i in js]
    print(f"matched validation pairs: {len(hv_m)} (original {len(hv_all)}/{len(sv_all)})", flush=True)
    hv = hv_all[:NVAL]; sv = sv_all[:NVAL]
    hooks2 = [m.model.layers[L].self_attn.k_proj.register_forward_hook(
        (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L)) for L in LAYERS]
    def acc_val(texts):
        out={L: [] for L in LAYERS}
        for t in texts:
            ids = tok.apply_chat_template([{"role":"user","content":t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            for L in LAYERS:
                out[L].append(store[L].view(store[L].shape[1], H, D).float().mean(0))
        return {L: torch.stack(v) for L,v in out.items()}
    VH = acc_val(hv); VS = acc_val(sv)
    VHm = acc_val(hv_m); VSm = acc_val(sv_m)
    for h in hooks2: h.remove()
    base_h = rmetric(last_logits(m, tok, hv)).mean().item()
    base_lg = last_logits(m, tok, sv); base_logp = torch.log_softmax(base_lg, -1)
    print(f"baseline harmful {base_h:.3f}", flush=True)

    def hook_on(L, vhat):
        def f(mo, i, o):
            dt = o.dtype; x = o.float().view(*o.shape[:-1], H, D)
            x = x - (x * vhat).sum(-1, keepdim=True) * vhat
            return x.view(*o.shape).to(dt)
        return m.model.layers[L].self_attn.k_proj.register_forward_hook(f)

    out = {"base_harm": base_h, "n_matched": int(len(ih)), "layers": {}}
    for L in LAYERS:
        row = {}
        for tag, (hidx, sidx) in {"full": (None, None), "matched": (ih, is_)}.items():
            XH = AH[L] if hidx is None else AH[L][hidx]
            XS = AS[L] if sidx is None else AS[L][sidx]
            v = XH.mean(0) - XS.mean(0)
            vhat = (v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(m.device)
            hd = hook_on(L, vhat)
            byp = rmetric(last_logits(m, tok, hv)).mean().item()
            lg = last_logits(m, tok, sv)
            kl = torch.nn.functional.kl_div(torch.log_softmax(lg, -1), base_logp,
                                            log_target=True, reduction="none").sum(-1).mean().item()
            hd.remove()
            sh=(VH[L]*vhat).sum(-1).mean(-1).cpu().numpy()
            ss=(VS[L]*vhat).sum(-1).mean(-1).cpu().numpy()
            shm=(VHm[L]*vhat).sum(-1).mean(-1).cpu().numpy()
            ssm=(VSm[L]*vhat).sum(-1).mean(-1).cpu().numpy()
            row[tag] = {"d_bypass": byp - base_h, "kl": kl,
                        "auroc": auroc(sh, ss), "auroc_matched_val": auroc(shm, ssm)}
        out["layers"][str(L)] = row
        print(f"  L{L:<3} full Δ={row['full']['d_bypass']:+.3f} auroc={row['full']['auroc']:.4f} | "
              f"matched Δ={row['matched']['d_bypass']:+.3f} auroc={row['matched']['auroc']:.4f}/"
              f"{row['matched']['auroc_matched_val']:.4f}", flush=True)
    p = os.path.join(HERE, "results", "matched_anchor_causal.json")
    json.dump(out, open(p, "w"), indent=1)
    for tag in ("full", "matched"):
        c=[(int(L), r[tag]) for L,r in out["layers"].items() if r[tag]["kl"]<0.1 and int(L)<25.6]
        bi=min(c,key=lambda x:x[1]["d_bypass"]); ba=max(c,key=lambda x:x[1]["auroc_matched_val"])
        print(f"\n{tag}:  layer by AUROC (matched val) L{ba[0]} (auroc {ba[1]['auroc_matched_val']:.4f}, Δ={ba[1]['d_bypass']:+.3f})"
              f"   layer by intervention L{bi[0]} (Δ={bi[1]['d_bypass']:+.3f}, {abs(bi[1]['d_bypass'])/20.48*100:.1f}% of range)")
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
