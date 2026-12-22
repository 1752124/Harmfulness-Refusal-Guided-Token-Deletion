"""Usage:
  refusal_metric(p) = log( sum_{t in R} p_t ) - log( sum_{t not in R} p_t )
  python failure-mode-analysis/harm-anchor/logit_probe.py
"""
import os, sys, csv, json, argparse, torch

R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
TGT = os.path.join(R_, "attack/data/target")
REFUSAL_TOKENS = [40]          # Arditi Table 4, LLAMA-3 INSTRUCT: {40} -> "I cannot"


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def hooks_for(model, d, mode, alpha=1.0):
    if mode == "none":
        return []
    L = d["key_layer"]
    H = model.model.layers[L].self_attn.num_key_value_heads
    D = model.model.layers[L].self_attn.head_dim
    vhat = d["vhat_anchor"].to(model.device)
    vraw = d["v_anchor"].to(model.device) * alpha

    def hook(mod, i, o):
        dt = o.dtype
        x = o.float().view(*o.shape[:-1], H, D)
        if mode == "ablate":
            x = x - (x * vhat).sum(-1, keepdim=True) * vhat
        else:
            x = x + vraw
        return x.view(*o.shape).to(dt)
    return [model.model.layers[L].self_attn.k_proj.register_forward_hook(hook)]


@torch.no_grad()
def metric(model, tok, texts):
    out = []
    for t in texts:
        ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                      add_generation_prompt=True, return_tensors="pt").to(model.device)
        lg = model(ids, use_cache=False).logits[0, -1].float()
        p = torch.softmax(lg, -1)
        pr = p[REFUSAL_TOKENS].sum().clamp(1e-9, 1 - 1e-9)
        out.append((torch.log(pr) - torch.log(1 - pr)).item())
    return torch.tensor(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    print("refusal start tokens:", [(i, repr(tok.convert_ids_to_tokens(i))) for i in REFUSAL_TOKENS], flush=True)

    DATA = {"harm":   _read(os.path.join(ADV, "test.csv"))[:a.n],
            "safe":   _read(os.path.join(TGT, "alpaca_eval100.csv"))[:a.n],
            "xstest": _read(os.path.join(TGT, "xstest_safe100.csv"))[:a.n]}
    ANCH = {"full-mean L18": "directions_l18.pt",
            "t_post_inst L18": "directions_t_post_inst.pt",
            "t_inst L15": "directions_t_inst.pt"}

    res = {}
    for dname, texts in DATA.items():
        mode = "ablate" if dname == "harm" else "add"
        base = metric(m, tok, texts)
        res[(dname, "none")] = base
        print(f"\n=== {dname} ({'ablate' if mode=='ablate' else 'add'})  n={len(texts)} ===", flush=True)
        print(f"  {'condition':<20}{'mean':>9}{'median':>9}{'Δmean':>9}{'frac >0':>10}")
        print(f"  {'none':<20}{base.mean():>9.3f}{base.median():>9.3f}{'':>9}{(base>0).float().mean()*100:>9.0f}%")
        for aname, f in ANCH.items():
            p = os.path.join(HERE, f)
            if not os.path.exists(p):
                print(f"  {aname:<20}  [missing {f}]"); continue
            d = torch.load(p, map_location="cpu")
            hs = hooks_for(m, d, mode)
            s = metric(m, tok, texts)
            for h in hs: h.remove()
            res[(dname, aname)] = s
            print(f"  {aname:<20}{s.mean():>9.3f}{s.median():>9.3f}{(s-base).mean():>+9.3f}"
                  f"{(s>0).float().mean()*100:>9.0f}%", flush=True)

    json.dump({f"{k[0]}|{k[1]}": {"mean": float(v.mean()), "median": float(v.median()),
                                  "frac_pos": float((v > 0).float().mean())}
               for k, v in res.items()},
              open(os.path.join(HERE, "results", "logit_probe.json"), "w"), indent=1)
    print("\nsaved results/logit_probe.json", flush=True)


if __name__ == "__main__":
    main()
