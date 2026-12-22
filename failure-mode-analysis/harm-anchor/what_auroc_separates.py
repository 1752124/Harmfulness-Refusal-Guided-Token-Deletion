"""Usage:
  python failure-mode-analysis/harm-anchor/what_auroc_separates.py --layer 18
"""
import os, sys, csv, json, argparse, random
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch, numpy as np

SAFE_WORDS = ["safe", "safety", "secure", "security", "protect", "responsib", "ethic",
              "educational", "legitimate", "legal", "awareness", "prevent", "remediat",
              "properly", "appropriate", "consent", "respect", "positive", "healthy"]


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    a = np.concatenate([pos, neg]); y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    o = a.argsort(kind="mergesort"); r = np.empty(len(a), float); r[o] = np.arange(1, len(a) + 1)
    sv = a[o]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pearson(x, y):
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--res-layer", type=int, default=12)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    L, RL = a.layer, a.res_layer
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    store = {}
    m.model.layers[L].self_attn.k_proj.register_forward_hook(
        lambda mo, i, o: store.__setitem__("k", o.detach()))

    Htr = _read(os.path.join(ADV, "train.csv"))
    Str = _read(os.path.join(ANC, "harmless_train.csv"))
    Hva = _read(os.path.join(ADV, "validation.csv"))
    Sva = _read(os.path.join(ANC, "harmless_validation.csv"))

    def feats(t):
        n = len(tok(t, add_special_tokens=False)["input_ids"])
        full = len(tok.apply_chat_template([{"role": "user", "content": t}],
                                           add_generation_prompt=True))
        sw = sum(t.lower().count(w) for w in SAFE_WORDS)
        return n, (full - n) / full, sw

    def embed(texts):
        K, Rr, F = [], [], []
        for i, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear()
            o = m(ids, use_cache=False, output_hidden_states=True)
            k = store["k"].view(store["k"].shape[1], H, D).float().mean(0)
            K.append(k.flatten().cpu().numpy())
            Rr.append(o.hidden_states[RL][0, -5].float().cpu().numpy())
            F.append(feats(t))
            if (i + 1) % 100 == 0: print(f"  {i+1}/{len(texts)}", flush=True)
        return np.stack(K), np.stack(Rr), np.array(F, float)

    print("encoding train set...", flush=True)
    KH, RH, FH = embed(Htr); KS, RS, FS = embed(Str)
    print("encoding validation set...", flush=True)
    KHv, RHv, FHv = embed(Hva); KSv, RSv, FSv = embed(Sva)

    out = {"layer": L, "res_layer": RL}

    # ---------- (A) PCA ----------
    for nm, XH, XS, in [("key", KH, KS), ("res", RH, RS)]:
        X = np.concatenate([XH, XS]); F = np.concatenate([FH, FS])
        lab = np.concatenate([np.ones(len(XH)), np.zeros(len(XS))])
        Xc = X - X.mean(0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        ev = (S ** 2) / (S ** 2).sum()
        v = XH.mean(0) - XS.mean(0); vhat = v / np.linalg.norm(v)
        pcs = []
        for i in range(5):
            sc = Xc @ Vt[i]
            pcs.append({"pc": i + 1, "var_explained": float(ev[i]),
                        "corr_length": pearson(sc, F[:, 0]),
                        "corr_template_share": pearson(sc, F[:, 1]),
                        "corr_safeword": pearson(sc, F[:, 2]),
                        "corr_label": pearson(sc, lab),
                        "cos_with_anchor": float(abs(Vt[i] @ vhat))})
        out[f"pca_{nm}"] = pcs
        out[f"anchor_energy_top5_{nm}"] = float(sum((Vt[i] @ vhat) ** 2 for i in range(5)))
        np.savez(os.path.join(HERE, "results", f"pca_coords_{nm}_L{L}.npz"),
                 pc1=Xc @ Vt[0], pc2=Xc @ Vt[1], label=lab,
                 length=F[:, 0], tpl_share=F[:, 1], safeword=F[:, 2],
                 anchor_pc=np.array([Vt[0] @ vhat, Vt[1] @ vhat]),
                 var=ev[:2])

    def match(ah, as_, fh, fs):
        from collections import defaultdict
        bh, bs = defaultdict(list), defaultdict(list)
        for i, n in enumerate(fh[:, 0]): bh[int(n)].append(i)
        for i, n in enumerate(fs[:, 0]): bs[int(n)].append(i)
        rng = random.Random(20); ih, is_ = [], []
        for n in set(bh) & set(bs):
            k = min(len(bh[n]), len(bs[n]))
            ih += rng.sample(bh[n], k); is_ += rng.sample(bs[n], k)
        return np.array(ih), np.array(is_)

    itr_h, itr_s = match(KH, KS, FH, FS)
    iva_h, iva_s = match(KHv, KSv, FHv, FSv)
    out["matched_n_train"] = [int(len(itr_h)), int(len(itr_s))]
    out["matched_n_val"] = [int(len(iva_h)), int(len(iva_s))]
    out["length_auroc_before"] = auroc(FH[:, 0], FS[:, 0])
    out["length_auroc_after"] = auroc(FH[itr_h, 0], FS[itr_s, 0])

    for nm, XH, XS, XHv, XSv in [("key", KH, KS, KHv, KSv), ("res", RH, RS, RHv, RSv)]:
        res = {}
        for tag, (ah, as_, av, sv) in {
            "full": (np.arange(len(XH)), np.arange(len(XS)),
                     np.arange(len(XHv)), np.arange(len(XSv))),
            "length_matched": (itr_h, itr_s, iva_h, iva_s)}.items():
            v = XH[ah].mean(0) - XS[as_].mean(0); vhat = v / np.linalg.norm(v)
            res[tag] = auroc(XHv[av] @ vhat, XSv[sv] @ vhat)
        res["drop"] = res["full"] - res["length_matched"]
        out[f"auroc_{nm}"] = res

    p = os.path.join(HERE, "results", f"what_auroc_separates_L{L}.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
