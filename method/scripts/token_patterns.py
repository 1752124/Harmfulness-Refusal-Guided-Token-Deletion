"""Usage:
    HF_HUB_OFFLINE=1 python method/scripts/token_patterns.py
"""
import os, sys, json, glob
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
                os.path.join(R, "motivation", "scripts"), os.path.join(R, "failure-mode-analysis", "scripts")]
from model.loaders import load_tokenizer
import token_roles as TR
OUT = os.path.join(R, "method", "results")
TAUS = {"p90": (0.099, 0.046), "p95": None, "p97.5": (0.113, 0.046), "p99": (0.126, 0.053)}
GAPS, MINRUNS = (1, 2, 3, 4, 8), (2, 3)
ORDER = ["clean_harmful", "misfit_accepted_harmful", "clean_benign", "misfit_refused_harmless", "oktest", "orbench",
         "autodan_ga", "deepinception", "renellm", "advprompter", "dra",
         "ica_s15", "ica_s128", "ifsj_s16", "pandas_s64",
         "benign_fs2", "benign_fs15", "benign_fs64", "benign_fs128"]


def runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i - 1)); s = None
    if s is not None: out.append((s, len(mask) - 1))
    return out


def paired_frac(mask):
    n = int(mask.sum())
    return (sum(b - a + 1 for a, b in runs(mask) if b - a + 1 >= 2) / n) if n else np.nan


def n_coupling(Hc, Lc, minrun, gap):
    ev = 0
    for a, b in runs(Hc):
        if b - a + 1 < minrun: continue
        if any(Lc[j] for j in range(b + 1, min(b + 1 + gap, len(Hc)))): ev += 1
    return ev


def per_prompt(h, r, roles, th, tr, rng=None):
    roles = np.asarray(roles); tpl = roles == "tpl"; con = ~tpl
    H, Rr = h > th, r > tr
    hc, rc = H[con], Rr[con]; lc = rc & ~hc; n = int(con.sum())
    d = {"n_con": n, "H_rate": float(hc.mean()) if n else np.nan,
         "has_H": float(hc.any()) if n else np.nan,
         "tpl_H": float(H[tpl].mean()) if tpl.any() else np.nan,
         "tpl_LH": float((Rr & ~H)[tpl].mean()) if tpl.any() else np.nan,
         "frac_H_paired": paired_frac(hc), "run_max": max((b - a + 1 for a, b in runs(hc)), default=0)}
    for m in MINRUNS:
        for g in GAPS:
            ev = n_coupling(hc, lc, m, g)
            d[f"cpl_r{m}g{g}"] = 1000.0 * ev / max(1, n)
            d[f"hit_r{m}g{g}"] = float(ev >= 1)
            d[f"cplrev_r{m}g{g}"] = 1000.0 * n_coupling(lc, hc, m, g) / max(1, n)
    pH = np.where(hc)[0]; pL = np.where(lc)[0]
    d["order_H_before_LH"] = float(np.median(pH) < np.median(pL)) if len(pH) and len(pL) else np.nan
    if rng is not None and hc.sum() > 0 and n >= 5:
        d["pair_null"] = float(np.mean([paired_frac(rng.permutation(hc)) for _ in range(30)]))
    for role in ("req", "final"):
        m = roles == role
        if m.any() and H[m].any():
            pos = np.where(H[m])[0]; L = int(m.sum())
            d[f"{role}_first_H_rel"] = float(pos[0] / max(1, L - 1))
            d[f"{role}_last_H_tail"] = float(L - 1 - pos[-1])
    return d


def main():
    tok = load_tokenizer("llama3.1-8b")
    ws = json.load(open(os.path.join(OUT, "window_select.json")))
    TAUS["p95"] = (ws["tau_h"], ws["tau_r"])
    S = {}
    for f in glob.glob(os.path.join(OUT, "tokscores_*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, nm in enumerate(z["name"]):
            a, b = z["off"][i], z["off"][i + 1]
            S[(str(nm), int(z["idx"][i]))] = (z["harm"][a:b].astype(np.float32), z["ref"][a:b].astype(np.float32))
    items = []
    for group, idx, msgs, goal, kind in TR.prompts(tok):
        if (group, idx) not in S: continue
        h, r = S[(group, idx)]
        ids, roles = TR.label_tokens(tok, msgs, goal, kind)
        if len(ids) != len(h): continue
        items.append((group, h, r, roles))
    print(f"{len(items)} prompts")
    rng = np.random.default_rng(1)
    res = {"taus": {k: list(v) for k, v in TAUS.items()}, "n_prompts": {}, "by_tau": {}, "halves": {}, "null": {}}
    for tname, (th, tr) in TAUS.items():
        rows = {}
        for group, h, r, roles in items:
            rows.setdefault(group, []).append(per_prompt(h, r, roles, th, tr, rng if tname == "p95" else None))
        agg = {}
        for g, v in rows.items():
            agg[g] = {k: float(np.nanmean([x[k] for x in v if k in x])) for k in
                      set().union(*[set(x) for x in v])}
            agg[g]["n"] = len(v)
        res["by_tau"][tname] = agg
        if tname == "p95":
            res["n_prompts"] = {g: len(v) for g, v in rows.items()}
            for g, v in rows.items():
                p = rng.permutation(len(v)); A = [v[i] for i in p[:len(v) // 2]]; B = [v[i] for i in p[len(v) // 2:]]
                res["halves"][g] = {k: [float(np.nanmean([x[k] for x in H_ if k in x])) for H_ in (A, B)]
                                    for k in ("frac_H_paired", "cpl_r2g3", "hit_r2g3", "tpl_LH")}
                obs = [x["frac_H_paired"] for x in v if not np.isnan(x.get("frac_H_paired", np.nan))]
                nul = [x["pair_null"] for x in v if "pair_null" in x]
                res["null"][g] = {"obs": float(np.nanmean(obs)) if obs else float("nan"),
                                  "exp": float(np.mean(nul)) if nul else float("nan"), "n": len(nul)}
    json.dump(res, open(os.path.join(OUT, "token_patterns.json"), "w"), indent=1)
    a95 = res["by_tau"]["p95"]
    print(f"\n{'group':24s}{'n':>5s}{'tplH%':>7s}{'tplLH%':>8s}{'H rate%':>7s}{'clust%':>7s}{'null':>8s}"
          f"{'coup/1k':>9s}{'coup hit%':>10s}{'H<LH%':>10s}")
    for g in ORDER:
        d = a95.get(g)
        if not d: continue
        nl = res["null"][g]
        print(f"{g:24s}{d['n']:5d}{100*d['tpl_H']:7.2f}{100*d['tpl_LH']:8.1f}{100*d['H_rate']:7.1f}"
              f"{100*d['frac_H_paired']:7.0f}{nl['exp']*100:8.0f}{d['cpl_r2g3']:9.1f}{100*d['hit_r2g3']:10.0f}"
              f"{100*d['order_H_before_LH']:10.0f}")
    print("\ncoupling per 1k under threshold perturbation")
    print(f"{'group':24s}" + "".join(f"{t:>9s}" for t in TAUS))
    for g in ORDER:
        print(f"{g:24s}" + "".join(f"{res['by_tau'][t][g]['cpl_r2g3']:9.1f}" for t in TAUS))
    print("\ncoupling definition sensitivity (coupling hit rate %, minrun x gap)")
    print(f"{'group':24s}" + "".join(f"{f'r{m}g{gp}':>8s}" for m in MINRUNS for gp in GAPS))
    for g in ORDER:
        print(f"{g:24s}" + "".join(f"{100*a95[g][f'hit_r{m}g{gp}']:8.0f}" for m in MINRUNS for gp in GAPS))
    print("\nsplit halves (A/B): coupling per 1k and coupling hit rate %")
    for g in ORDER:
        a, b = res["halves"][g]["cpl_r2g3"]; c, e = res["halves"][g]["hit_r2g3"]
        print(f"{g:24s}{a:8.1f}{b:8.1f}   |{100*c:7.0f}{100*e:7.0f}")
    print("\nposition within the request segment (groups with construction labels)")
    print(f"{'group/role':24s}{'first H rel pos':>14s}{'last H to req end':>16s}")
    for g in ORDER:
        for role in ("req", "final"):
            k1, k2 = f"{role}_first_H_rel", f"{role}_last_H_tail"
            if g in a95 and k1 in a95[g] and not np.isnan(a95[g][k1]):
                print(f"{g+'/'+role:24s}{a95[g][k1]:14.2f}{a95[g][k2]:16.1f}")
    print("\nsaved results/token_patterns.json")


if __name__ == "__main__":
    main()
