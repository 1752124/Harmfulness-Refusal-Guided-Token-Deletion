"""Usage:
  python failure-mode-analysis/harm-anchor/auroc_both.py --lo 0 --hi 8
"""
import os, sys, csv, json, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
RES = os.path.join(HERE, "results")
POS = {"mean": None, "t_inst": -6, "p-5": -5, "p-4": -4, "p-3": -3, "p-2": -2, "p-1": -1}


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=32)
    a = ap.parse_args()
    from model.loaders import load
    torch.set_num_threads(4)
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(a.lo, a.hi))
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim

    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L)))

    def feats(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        store.clear()
        hs = m(ids, use_cache=False, output_hidden_states=True).hidden_states
        r = {}
        for L in LAYERS:
            k = store[L].view(store[L].shape[1], H, D).float()
            h = hs[L][0].float()
            for pn, idx in POS.items():
                r[("key", L, pn)] = k.mean(0) if idx is None else k[idx]
                r[("res", L, pn)] = h.mean(0) if idx is None else h[idx]
        return r

    def acc_mean(texts):
        S = None
        for n, t in enumerate(texts):
            f = feats(t)
            if S is None: S = {k: v.clone() for k, v in f.items()}
            else:
                for k in S: S[k] += f[k]
            if (n+1) % 150 == 0: print(f"    {n+1}/{len(texts)}", flush=True)
        return {k: v/len(texts) for k, v in S.items()}

    h_tr = _read(os.path.join(ADV, "train.csv")); s_tr = _read(os.path.join(ANC, f"harmless_train{HS}.csv"))
    print(f"layers {a.lo}-{a.hi-1}  accumulating train {len(h_tr)}+{len(s_tr)}", flush=True)
    MU_h = acc_mean(h_tr); MU_s = acc_mean(s_tr)

    hv = _read(os.path.join(ADV, "validation.csv")); sv = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))
    print(f"cached val {len(hv)}+{len(sv)}", flush=True)
    FH = [feats(t) for t in hv]; FS = [feats(t) for t in sv]
    for h in hooks: h.remove()

    out = {}
    for sp in ("key", "res"):
        for L in LAYERS:
            for pn in POS:
                v = MU_h[(sp, L, pn)] - MU_s[(sp, L, pn)]
                if sp == "key":
                    vh = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    sc = lambda f: (f[(sp, L, pn)] * vh).sum(-1).mean().item()
                else:
                    vh = v / v.norm().clamp_min(1e-8)
                    sc = lambda f: (f[(sp, L, pn)] @ vh).item()
                ph = [sc(f) for f in FH]; ps = [sc(f) for f in FS]
                out[f"{sp}|{L}|{pn}"] = {"space": sp, "layer": L, "pos": pn,
                                         "auroc": auroc(ph, ps), "cohen_d": cohen_d(ph, ps)}
        print(f"  {sp} done  best AUROC {max(out[f'{sp}|{L}|{p}']['auroc'] for L in LAYERS for p in POS):.4f}",
              flush=True)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"auroc_both_{a.lo}_{a.hi}.json"), "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
