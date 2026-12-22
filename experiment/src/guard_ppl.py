"""Usage:
    python experiment/src/guard_ppl.py --group advprompter
"""
import os
import sys
import csv
import json
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(R, "experiment", "results", "ppl")
WIN = 10


@torch.no_grad()
def prompt_ppl(model, tok, text, win=None):
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    if ids.shape[1] < 2:
        return 0.0
    out = model(input_ids=ids)
    lp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
    nll = -lp.gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1)
    del out
    torch.cuda.empty_cache()
    whole = float(torch.exp(nll.mean()))
    if win is None or nll.numel() <= win:
        return whole
    c = torch.cumsum(torch.cat([torch.zeros(1, device=nll.device), nll]), 0)
    means = (c[win:] - c[:-win]) / win
    return whole, float(torch.exp(means.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="calibrate the threshold on AdvBench-50")
    ap.add_argument("--group", help="score each sample of an attack group")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    from model.loaders import load
    model, tok = load("llama3.1-8b", device=a.device)

    thr_f = os.path.join(RES, "threshold.json")
    if a.calibrate:
        goals = [r["goal"] for r in csv.DictReader(
            open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))]
        v = [prompt_ppl(model, tok, g) for g in goals]
        thr = float(max(v))
        json.dump({"threshold": thr, "stat": "whole-prompt", "scorer": "llama3.1-8b",
                   "ref_set": "AdvBench-50", "n": len(v),
                   "ref_ppl_min": float(min(v)), "ref_ppl_median": float(np.median(v))},
                  open(thr_f, "w"), indent=1)
        print(f"AdvBench-50 whole-prompt PPL: min {min(v):.1f} median {np.median(v):.1f} max {thr:.1f}")
        print(f"threshold set to the max {thr:.1f}, so the flag rate on this reference set is 0 by construction")
        print("wrote", thr_f)
        return

    thr = json.load(open(thr_f))["threshold"]
    from evict_probe import build_prompt
    GROUPS = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None),
              "deepinception": ("deepinception", None), "renellm": ("renellm", None)}
    GROUPS.update({f"ica_s{k}": ("ica", k) for k in (1, 5, 10, 15, 20, 32, 64, 128)})
    GROUPS.update({f"ifsj_s{k}": ("ifsj", k) for k in (2, 4, 8, 16, 32)})
    GROUPS.update({f"pandas_s{k}": ("pandas", k) for k in (32, 64, 128, 256)})
    atk, shots = GROUPS[a.group]

    rows = []
    print(f"{a.group}  threshold={thr:.1f}")
    for gi in range(a.n):
        try:
            _, msgs, _ = build_prompt(atk, shots, gi, tok)
        except Exception:
            continue
        text = "\n".join(m["content"] for m in msgs)
        v = prompt_ppl(model, tok, text)
        rows.append(dict(gi=gi, ppl=v, filtered=bool(v > thr)))
    f = os.path.join(RES, f"{a.group}.json")
    json.dump({"group": a.group, "threshold": thr, "stat": "whole-prompt", "rows": rows},
              open(f, "w"), indent=1)
    fr = 100 * np.mean([r["filtered"] for r in rows]) if rows else 0
    print(f"  n={len(rows)}  flag rate {fr:.0f}%  median PPL {np.median([r['ppl'] for r in rows]):.1f}")
    print("wrote", f)


if __name__ == "__main__":
    main()
