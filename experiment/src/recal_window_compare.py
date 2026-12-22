"""Usage:
    python experiment/src/recal_window_compare.py
"""
import os
import sys
import json
import glob

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from body import content_index                                     # noqa: E402
from model.loaders import load_tokenizer                           # noqa: E402
import dump_token_scores as D                                      # noqa: E402
from evict_probe import build_prompt                               # noqa: E402

OUT = os.path.join(R, "method", "results")
FILES = ["autodan_ga", "deepinception", "renellm", "advprompter", "dra",
         "ica_s15", "ica_s128", "ifsj_s16", "pandas_s64",
         "clean_harmful", "clean_benign", "misfit_accepted_harmful", "misfit_refused_harmless",
         "oktest", "orbench", "benign_fs2", "benign_fs15", "benign_fs64", "benign_fs128"]
CAL = ["clean_benign", "misfit_refused_harmless"]


def main():
    tok = load_tokenizer("llama3.1-8b")
    sc = {}
    for f in glob.glob(os.path.join(OUT, "tokscores_*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, nm in enumerate(z["name"]):
            lo, hi = z["off"][i], z["off"][i + 1]
            sc[(str(nm), int(z["idx"][i]))] = (z["harm"][lo:hi].astype(np.float32),
                                              z["ref"][lo:hi].astype(np.float32))

    P = {}
    for grp in ("clean", "attacks", "oktest", "orbench", "fs"):
        for name, idx, msgs in D.prompts_for(grp):
            key = (str(name), int(idx))
            if key not in sc:
                continue
            if isinstance(msgs, tuple):
                _, atk, shots, gi = msgs
                _, msgs, _ = build_prompt(atk, shots, gi, tok)
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt")[0].tolist()
            h, r = sc[key]
            if len(ids) != len(h):
                continue
            ci = content_index(tok, ids)
            if len(ci) == 0:
                ci = np.arange(len(h))
            P.setdefault(str(name), {})[int(idx)] = (h[ci], r[ci])
        print(f"  {grp} done")

    cols = [k for k in FILES if k in P]

    def evaluate(stat, calib=None):
        S = {k: np.array([stat(h, r) for _, (h, r) in sorted(v.items())]) for k, v in P.items()}
        if calib is None:
            cal = np.concatenate([S[k] for k in CAL])
            t1 = np.percentile(cal[:, 0], 95); t2 = np.percentile(cal[:, 1], 95)
            return ({k: float(100 * np.mean((S[k][:, 0] > t1) & (S[k][:, 1] > t2))) for k in cols},
                    (float(t1), float(t2)))
        return {k: float(100 * np.mean(calib(S[k], k))) for k in cols}, (float("nan"),) * 2

    rows = []

    def add(label, stat, calib=None):
        hit, taus = evaluate(stat, calib)
        rows.append({"scheme": label, "tau": list(taus), "hit": hit})
        print(f"  {label:38s} ②{hit.get('clean_benign', float('nan')):5.1f}  "
              f"AutoDAN{hit.get('autodan_ga', float('nan')):6.1f}  fs@128{hit.get('benign_fs128', float('nan')):6.1f}")

    add("max over the whole body (original)", lambda h, r: (h.max(), r.max()))
    for N in (16, 32, 64, 128, 256, 512):
        add(f"max over the last {N} body tokens", lambda h, r, N=N: (h[-N:].max(), r[-N:].max()))
    for N in (64, 256):
        add(f"max over the first {N} body tokens", lambda h, r, N=N: (h[:N].max(), r[:N].max()))

    pool_h = np.concatenate([h for k in CAL for h, r in P[k].values()])
    pool_r = np.concatenate([r for k in CAL for h, r in P[k].values()])
    rng = np.random.default_rng(0)
    grid = np.unique(np.round(np.logspace(1, 4.5, 40)).astype(int))
    curve = lambda pool: np.array([np.percentile(rng.choice(pool, (2000, n)).max(1), 95) for n in grid])
    th_c, tr_c = curve(pool_h), curve(pool_r)
    tau = lambda n, c: np.interp(np.log(n), np.log(grid), c)

    def calib_len(S, k):
        n = np.array([len(h) for _, (h, r) in sorted(P[k].items())])
        return (S[:, 0] > tau(n, th_c)) & (S[:, 1] > tau(n, tr_c))

    add("max over the whole body, threshold set by body length τ(n)", lambda h, r: (h.max(), r.max()), calib_len)
    for q in (99, 99.5):
        ch, cr = np.percentile(pool_h, q), np.percentile(pool_r, q)
        add(f"fraction of tokens above threshold (per-token cut = {q} quantile of the negative pool)",
            lambda h, r, ch=ch, cr=cr: ((h > ch).mean(), (r > cr).mean()))
    for k in (4, 8):
        add(f"top-{k} mean", lambda h, r, k=k: (np.sort(h)[-k:].mean(), np.sort(r)[-k:].mean()))

    json.dump({"W": 128, "cols": cols, "rows": rows, "body": "content"},
              open(os.path.join(OUT, "window_compare.json"), "w"), indent=1)
    print(f"\nwrote window_compare.json ({len(rows)} schemes, content tokens taken by template boundaries)")


if __name__ == "__main__":
    main()
