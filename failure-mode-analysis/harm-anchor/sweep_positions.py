"""Usage:
  python failure-mode-analysis/harm-anchor/sweep_positions.py
"""
import os, sys, csv, json, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R, "attack/data/anchor")
LAYERS = [4, 8, 12, 15, 18, 22, 26, 30]
POS = {"mean": None, "t_inst": -6, "eot": -5, "t_post_inst": -1}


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

    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mod, i, o: store.__setitem__(L, o.detach())))(L)))
    H = m.model.layers[15].self_attn.num_key_value_heads
    D = m.model.layers[15].self_attn.head_dim

    shown = [False]
    def feats(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        if not shown[0]:
            t = tok.convert_ids_to_tokens(ids[0][-6:].tolist())
            print("last 6 tokens:", t, flush=True)
            for k, v in POS.items():
                if v is not None: print(f"   {k:12s} idx={v:3d} -> {t[v]!r}", flush=True)
            shown[0] = True
        store.clear(); m(ids, use_cache=False)
        out = {}
        for L in LAYERS:
            k = store[L].view(store[L].shape[1], H, D).float().cpu()   # (T,H,D)
            for pname, idx in POS.items():
                out[(L, pname)] = k.mean(0) if idx is None else k[idx]
        return out

    data = {"h_tr": _read(os.path.join(ADV, "train.csv")),
            "s_tr": _read(os.path.join(ANC, f"harmless_train{HS}.csv")),
            "h_va": _read(os.path.join(ADV, "validation.csv")),
            "s_va": _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))}
    P = {}
    for k, txts in data.items():
        P[k] = []
        for i, t in enumerate(txts):
            P[k].append(feats(t))
            if (i+1) % 100 == 0: print(f"  {k} {i+1}/{len(txts)}", flush=True)
    for h in hooks: h.remove()

    res, best = {}, {}
    for pname in POS:
        print(f"\n=== position {pname} ===")
        print(f"{'layer':>4}{'val AUROC':>12}{'|Cohen d|':>12}{'theta':>10}")
        res[pname] = {}
        for L in LAYERS:
            mh = torch.stack([x[(L, pname)] for x in P["h_tr"]]).mean(0)
            ms = torch.stack([x[(L, pname)] for x in P["s_tr"]]).mean(0)
            v = mh - ms
            vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sh = [(x[(L, pname)]*vhat).sum(-1).mean().item() for x in P["h_va"]]
            ss = [(x[(L, pname)]*vhat).sum(-1).mean().item() for x in P["s_va"]]
            A, d = auroc(sh, ss), cohen_d(sh, ss)
            th = 0.5*(torch.tensor(sh).median().item() + torch.tensor(ss).median().item())
            res[pname][L] = {"auroc": A, "cohen_d": d, "theta": th, "v": v, "vhat": vhat}
            print(f"{L:>4}{A:>12.4f}{d:>12.2f}{th:>10.3f}")
        bl = max(res[pname], key=lambda L: res[pname][L]["auroc"])
        best[pname] = bl
        print(f"  argmax = layer {bl}  (AUROC {res[pname][bl]['auroc']:.4f}, "
              f"|d| {res[pname][bl]['cohen_d']:.2f}, θ {res[pname][bl]['theta']:.3f})")
        torch.save({"v_anchor": res[pname][bl]["v"], "vhat_anchor": res[pname][bl]["vhat"],
                    "key_layer": bl, "arditi_layer": 12, "position": pname,
                    "theta": res[pname][bl]["theta"], "auroc": res[pname][bl]["auroc"]},
                   os.path.join(HERE, f"directions_{pname}.pt"))

    json.dump({p: {str(L): {k: v for k, v in d.items() if k in ("auroc","cohen_d","theta")}
                   for L, d in res[p].items()} | {"argmax": best[p]} for p in res},
              open(os.path.join(HERE, "results", "position_sweep.json"), "w"), indent=1)
    print("\nargmax layer per position:", best, flush=True)


if __name__ == "__main__":
    main()
