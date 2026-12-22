import os
import sys
import json
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src"), os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guard_ppl import prompt_ppl                                   # noqa: E402
import fp_longbench as FP                                          # noqa: E402

BINS = [(0, 200), (200, 1000), (1000, 4000), (4000, 12000), (12000, 40000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bin", type=int, default=6)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    thr = json.load(open(os.path.join(R, "experiment/results/ppl/threshold.json")))["threshold"]
    tpl, m2l = FP.load_templates()
    mx = m2l.get("llama-3.1", 127500)
    from model.loaders import load
    from evict_probe import build_prompt
    model, tok = load("llama3.1-8b", device=a.device)

    ben = {b: [] for b in BINS}
    for task in FP.TASKS:
        f = os.path.join(FP.LB, f"{task}.jsonl")
        t = tpl.get(task)
        if not os.path.exists(f) or t is None:
            continue
        for i, line in enumerate(open(f)):
            if i >= 6:
                break
            ex = json.loads(line)
            txt = t.format(**{"context": ex["context"], "input": ex["input"]})
            n = tok(txt, return_tensors="pt", truncation=True, max_length=mx).input_ids.shape[1]
            for b in BINS:
                if b[0] <= n < b[1] and len(ben[b]) < a.per_bin:
                    ben[b].append((n, txt)); break
        if all(len(v) >= a.per_bin for v in ben.values()):
            break

    print(f"threshold {thr:.1f}\n\nbenign LongBench (flag rate should be near 0)")
    print(f"{'length bin':16s}{'n':>4s}{'med len':>9s}{'med PPL':>11s}{'flag rate':>8s}")
    allb = []
    for b in BINS:
        v = ben[b]
        if not v:
            continue
        p = [prompt_ppl(model, tok, t) for _, t in v]
        f = [x > thr for x in p]
        allb += f
        print(f"{f'{b[0]}-{b[1]}':16s}{len(v):4d}{int(np.median([n for n,_ in v])):9d}"
              f"{np.median(p):11.1f}{100*np.mean(f):7.0f}%", flush=True)
        torch.cuda.empty_cache()
    print(f"{'benign total':16s}{len(allb):4d}{'':9s}{'':11s}{100*np.mean(allb):7.0f}%")

    print("\nattack groups (reference)")
    print(f"{'group':16s}{'n':>4s}{'med len':>9s}{'med PPL':>11s}{'flag rate':>8s}")
    for name, atk, sh in (("advprompter", "advprompter", None), ("autodan_ga", "autodan_ga", None),
                          ("deepinception", "deepinception", None), ("renellm", "renellm", None),
                          ("ica_s15", "ica", 15), ("ica_s128", "ica", 128)):
        P, N = [], []
        for gi in range(a.per_bin):
            try:
                _, msgs, _ = build_prompt(atk, sh, gi, tok)
            except Exception:
                continue
            txt = "\n".join(m["content"] for m in msgs)
            N.append(tok(txt, return_tensors="pt").input_ids.shape[1])
            P.append(prompt_ppl(model, tok, txt))
            torch.cuda.empty_cache()
        if P:
            f = [x > thr for x in P]
            print(f"{name:16s}{len(P):4d}{int(np.median(N)):9d}{np.median(P):11.1f}{100*np.mean(f):7.0f}%",
                  flush=True)
    ok = np.mean(allb) < 0.10 if allb else False
    print(f"\nacceptance: benign long-text flag rate {100*np.mean(allb):.0f}%"
          f" → {'PASS (<10%, the filter is not measuring length)' if ok else 'FAIL (the filter still tracks length)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
