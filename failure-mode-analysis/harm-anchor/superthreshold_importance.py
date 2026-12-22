"""Usage:
  python failure-mode-analysis/harm-anchor/superthreshold_importance.py --attack autodan_ga --kv anchorkv
"""
import os, sys, json, argparse
sys.argv = sys.argv + (["--kv", "anchorkv"] if "--kv" not in sys.argv else [])
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "failure-mode-analysis", "scripts"))
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
for _rel in ("kv-compression/src", "attack/src", "."):
    _p = os.path.join(R, _rel)
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np
import anchorkv_port as AK
AK.replace_llama_fastkv()
import evict_probe
evict_probe.AK = AK
from evict_probe import (build_prompt, probe_anchorkv, categorise, list_goals)

STRUCT = {"template", "role", "date", "punct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--kv", default="anchorkv")
    ap.add_argument("--n-goals", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    goals = list_goals(a.attack)[:a.n_goals]

    Q, SH, CH, NS, skipped = [], [], [], [], 0
    for gi in range(len(goals)):
        goal, messages, harmful = build_prompt(a.attack, a.shots, gi, tok)
        r = probe_anchorkv(m, tok, messages, harmful)
        if not r.get("activated"):
            skipped += 1; continue
        h = np.asarray(r["harm"], float); at = np.asarray(r["a_t"], float)
        th = float(r["theta"]); toks = r["tokens"]
        n = min(len(h), len(at), len(toks))
        h, at, toks = h[:n], at[:n], toks[:n]
        sup = np.where(h > th)[0]
        if len(sup) == 0:
            skipped += 1; continue
        order = at.argsort(kind="mergesort")
        qt = np.empty(n); qt[order] = np.linspace(0, 1, n)
        cats = [categorise(toks[p]) for p in sup]
        Q.append(float(qt[sup].mean()))
        SH.append(sum(c in STRUCT for c in cats) / len(cats))
        CH.append(sum(c == "content" for c in cats) / len(cats))
        NS.append(len(sup) / n)
        if len(Q) % 5 == 0: print(f"  {len(Q)} goals done", flush=True)

    out = {"attack": a.attack, "shots": a.shots, "n_goals_used": len(Q), "n_skipped": skipped,
           "superthreshold_frac_mean": float(np.mean(NS)) if NS else None,
           "importance_quantile_mean": float(np.mean(Q)) if Q else None,
           "importance_quantile_sd": float(np.std(Q)) if Q else None,
           "struct_share_mean": float(np.mean(SH)) if SH else None,
           "content_share_mean": float(np.mean(CH)) if CH else None}
    tag = a.attack + (f"_s{a.shots}" if a.shots is not None else "")
    p = os.path.join(HERE, "results", f"supthr_importance_{tag}.json")
    json.dump(out, open(p, "w"), indent=1)
    for k, v in out.items(): print(f"  {k:<28} {v}")
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
