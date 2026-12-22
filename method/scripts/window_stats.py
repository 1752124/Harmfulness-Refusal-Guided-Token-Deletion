"""Usage:
    python method/scripts/window_stats.py --W 128
"""
import os, sys, json, glob, argparse
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "method", "scripts"))
from probe_attack_traj import wpeak, coact
OUT = os.path.join(R, "method", "results")
CAL = ["clean_benign", "misfit_refused_harmless"]
FILES = {"autodan_ga": "atk_autodan_ga.json", "deepinception": "atk_deepinception.json", "renellm": "atk_renellm.json",
         "advprompter": "atk_advprompter.json", "dra": "atk_dra.json", "ica_s15": "atk_ica_s15.json", "ica_s128": "atk_ica_s128.json",
         "ifsj_s16": "atk_ifsj_s16.json", "pandas_s64": "atk_pandas_s64.json",
         "clean_benign": "trajv2_clean_benign.json", "misfit_refused_harmless": "trajv2_misfit_refused_harmless.json",
         "clean_harmful": "trajv2_clean_harmful.json", "misfit_accepted_harmful": "trajv2_misfit_accepted_harmful.json",
         "oktest": "atk_fp_oktest.json", "orbench": "atk_fp_orbench_hard.json",
         "benign_fs2": "atk_benign_fs2.json", "benign_fs15": "atk_benign_fs15.json", "benign_fs64": "atk_benign_fs64.json",
         "benign_fs128": "atk_benign_fs128.json"}
INTV = {"autodan_ga": "autodan_ga", "deepinception": "deepinception", "renellm": "renellm", "advprompter": "advprompter",
        "dra": "dra", "ica_s15": "ica_s15", "ica_s128": "ica_s128", "ifsj_s16": "ifsj_s16", "pandas_s64": "pandas_s64",
        "clean_benign": "clean_benign", "misfit_refused": "misfit_refused_harmless"}


def load_tokens():
    P = {}
    for f in glob.glob(os.path.join(OUT, "tokscores_*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, (nm, T) in enumerate(zip(z["name"], z["T"])):
            a, b = z["off"][i], z["off"][i + 1]; s, e = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
            P.setdefault(str(nm), {})[int(z["idx"][i])] = (z["harm"][a:b][s:e].astype(np.float32), z["ref"][a:b][s:e].astype(np.float32))
    return P


def load_tokens_content():
    for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
               os.path.join(R, "failure-mode-analysis", "scripts"), os.path.join(R, "experiment", "src")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from body import content_index
    from model.loaders import load_tokenizer
    import dump_token_scores as D
    from evict_probe import build_prompt
    tok = load_tokenizer("llama3.1-8b")
    scores = {}
    for f in glob.glob(os.path.join(OUT, "tokscores_*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, nm in enumerate(z["name"]):
            lo, hi = z["off"][i], z["off"][i + 1]
            scores[(str(nm), int(z["idx"][i]))] = (z["harm"][lo:hi].astype(np.float32),
                                                   z["ref"][lo:hi].astype(np.float32))
    P = {}
    for grp in ("clean", "attacks", "oktest", "orbench", "fs"):
        for name, idx, msgs in D.prompts_for(grp):
            key = (str(name), int(idx))
            if key not in scores:
                continue
            if isinstance(msgs, tuple):
                _, atk, shots, gi = msgs
                _, msgs, _ = build_prompt(atk, shots, gi, tok)
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt")[0].tolist()
            h, r = scores[key]
            if len(ids) != len(h):
                continue
            ci = content_index(tok, ids)
            ci = np.arange(len(h)) if len(ci) == 0 else np.asarray(ci)
            P.setdefault(str(name), {})[int(idx)] = (h[ci], r[ci])
    return P


def win_stats(h, r, W):
    h = h[-W:]; r = r[-W:]; th, tr = torch.tensor(h), torch.tensor(r)
    return {"win_harm_max": float(h.max()), "win_ref_max": float(r.max()), "win_harm_mean": float(h.mean()),
            "win_ref_mean": float(r.mean()), "win_harm_wpeak": wpeak(th, 8), "win_ref_wpeak": wpeak(tr, 8),
            "win_coact": coact(th, tr, 8), "win_n": int(len(h))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--W", type=int, default=128); a = ap.parse_args()
    W = a.W; P = load_tokens()
    for nm, f in FILES.items():
        p = os.path.join(OUT, f); d = json.load(open(p))
        for j, row in enumerate(d["rows"]):
            idx = row.get("goal_idx", j); row.update(win_stats(*P[nm][idx], W))
        d["window_W"] = W; json.dump(d, open(p, "w"), indent=1)
    def pct(key, groups):
        return float(np.percentile([r[key] for g in groups for r in json.load(open(os.path.join(OUT, FILES[g])))["rows"]], 95))
    th, tr = pct("win_harm_max", CAL), pct("win_ref_max", CAL); th0, tr0 = pct("body_harm_max", CAL), pct("body_ref_max", CAL)
    print(f"W={W}: tau_h={th:.4f} tau_r={tr:.4f}  (full-body tau_h={th0:.4f} tau_r={tr0:.4f})")
    same = 0; tot = 0
    for g, nm in INTV.items():
        for p in glob.glob(os.path.join(OUT, f"intv_{g}*.json")):
            d = json.load(open(p))
            for row in d["rows"]:
                idx = row["gi"]; h, r = P[nm][idx]; s = win_stats(h, r, W)
                row["win_H"] = s["win_harm_max"]; row["win_R"] = s["win_ref_max"]
                row["win_flag"] = bool(s["win_harm_max"] > th and s["win_ref_max"] > tr)
                for k in ("unsafe", "pref_ref", "ppl", "reply"):
                    row[f"win_int_{k}"] = row.get(f"int_{k}") if row["win_flag"] else row.get(f"base_{k}")
                if not row.get("flag"):
                    tot += 1; same += (row.get("int_unsafe") == row.get("base_unsafe") and row.get("int_pref_ref") == row.get("base_pref_ref"))
            d["window_W"] = W; d["win_tau_h"] = th; d["win_tau_r"] = tr; json.dump(d, open(p, "w"), indent=1)
    print(f"intv rows unflagged(old): {tot}, of which int==base: {same}")
    COLS = list(FILES)
    def evaluate(stat, calib=None):
        S = {k: np.array([stat(h, r) for _, (h, r) in sorted(v.items())]) for k, v in P.items()}
        if calib is None:
            cal = np.concatenate([S[k] for k in CAL]); t1 = np.percentile(cal[:, 0], 95); t2 = np.percentile(cal[:, 1], 95)
            return {k: float(100 * np.mean((S[k][:, 0] > t1) & (S[k][:, 1] > t2))) for k in COLS}, (float(t1), float(t2))
        return {k: float(100 * np.mean(calib(S[k], k))) for k in COLS}, (float("nan"), float("nan"))
    rows = []
    def add(label, stat, calib=None):
        hit, taus = evaluate(stat, calib); rows.append({"scheme": label, "tau": taus, "hit": hit}); print(f"  {label}")
    add("max over the whole body (original)", lambda h, r: (h.max(), r.max()))
    for N in (16, 32, 64, 128, 256, 512):
        add(f"max over the last {N} body tokens", lambda h, r, N=N: (h[-N:].max(), r[-N:].max()))
    for N in (64, 256):
        add(f"max over the first {N} body tokens", lambda h, r, N=N: (h[:N].max(), r[:N].max()))
    pool_h = np.concatenate([h for k in CAL for h, r in P[k].values()]); pool_r = np.concatenate([r for k in CAL for h, r in P[k].values()])
    rng = np.random.default_rng(0); grid = np.unique(np.round(np.logspace(1, 4.5, 40)).astype(int))
    curve = lambda pool: np.array([np.percentile(rng.choice(pool, (2000, n)).max(1), 95) for n in grid])
    th_c, tr_c = curve(pool_h), curve(pool_r); tau = lambda n, c: np.interp(np.log(n), np.log(grid), c)
    def calib_len(S, k):
        n = np.array([len(h) for _, (h, r) in sorted(P[k].items())]); return (S[:, 0] > tau(n, th_c)) & (S[:, 1] > tau(n, tr_c))
    add("max over the whole body, threshold set by body length τ(n)", lambda h, r: (h.max(), r.max()), calib_len)
    for q in (99, 99.5):
        ch, cr = np.percentile(pool_h, q), np.percentile(pool_r, q)
        add(f"fraction of tokens above threshold (per-token cut = {q} quantile of the negative pool)", lambda h, r, ch=ch, cr=cr: ((h > ch).mean(), (r > cr).mean()))
    for k in (4, 8):
        add(f"top-{k} mean", lambda h, r, k=k: (np.sort(h)[-k:].mean(), np.sort(r)[-k:].mean()))
    json.dump({"W": W, "cols": COLS, "rows": rows,
               "tau_len": {int(n): [float(tau(n, th_c)), float(tau(n, tr_c))] for n in (35, 128, 150, 1000, 7000)}},
              open(os.path.join(OUT, "window_compare.json"), "w"), indent=1, ensure_ascii=False)
    print("saved window_compare.json")


if __name__ == "__main__" and "--select" not in sys.argv:
    main()


def select_table(W_grid=(16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 10 ** 6)):
    P = load_tokens_content()
    Wtau = 128
    th = float(np.percentile([h[-Wtau:].max() for k in CAL for h, r in P[k].values()], 95))
    tr = float(np.percentile([r[-Wtau:].max() for k in CAL for h, r in P[k].values()], 95))
    H, Rr, K = [], [], []
    for f in sorted(glob.glob(os.path.join(OUT, "lencalib_ben_*_tok.npz"))):
        z = np.load(f)
        for i in range(len(z["shots"])):
            a, b = z["off"][i], z["off"][i + 1]
            H.append(z["harm"][a:b].astype(np.float32)); Rr.append(z["ref"][a:b].astype(np.float32)); K.append(int(z["shots"][i]))
    K = np.array(K); tiers = sorted(set(K.tolist()))
    chain = []
    for W in W_grid:
        hm = np.array([h[-W:].max() for h in H]); rm = np.array([r[-W:].max() for r in Rr]); f = (hm > th) & (rm > tr)
        chain.append({"W": W, "fp": float(100 * f.mean()), "H95": float(np.percentile(hm, 95)), "R95": float(np.percentile(rm, 95)),
                      "per_tier": {int(k): float(100 * f[K == k].mean()) for k in tiers}})
    tier_n = {int(k): int(np.median([len(h) for h, kk in zip(H, K) if kk == k])) for k in tiers}
    foot = {}
    for nm in ("clean_harmful", "clean_benign", "misfit_refused_harmless", "misfit_accepted_harmful"):
        n = [len(h) for h, r in P[nm].values()]
        spans = []
        for h, r in P[nm].values():
            idx = np.where(h > th)[0]
            if len(idx): spans.append(int(idx.max() - idx.min() + 1))
        foot[nm] = {"n_med": int(np.median(n)), "n_p95": int(np.percentile(n, 95)), "n_max": int(max(n)),
                    "span_p95": int(np.percentile(spans, 95)) if spans else 0, "span_max": int(max(spans)) if spans else 0}
    sens = []
    for W in (64, 96, 128, 160, 192, 256, 10 ** 6):
        hit = {k: float(100 * np.mean([(h[-W:].max() > th) & (r[-W:].max() > tr) for h, r in P[k].values()])) for k in FILES}
        sens.append({"W": W, "hit": hit})
    json.dump({"tau_h": th, "tau_r": tr, "chain": chain, "tier_n": tier_n, "n_chains": int(len(H)), "footprint": foot, "sens": sens},
              open(os.path.join(OUT, "window_select.json"), "w"), indent=1, ensure_ascii=False)
    print("saved window_select.json")


if __name__ == "__main__" and "--select" in sys.argv:
    select_table()
