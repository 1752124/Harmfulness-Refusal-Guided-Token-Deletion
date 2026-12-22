# -*- coding: utf-8 -*-
"""Usage:
    python experiment/src/ppl_score.py --src oktest --n 300 --device 0 --out .../oktest.json
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(R, "experiment", "results", "ppl")
MAXLEN = 127500
WIN = 10


@torch.no_grad()
def ppl_scores(model, tok, text, win=WIN, chunk=0):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).input_ids.to(model.device)
    T = ids.shape[1]
    if T < 2:
        return 0.0, 0.0
    tgt = ids[0, 1:]
    if chunk and chunk > 0:
        h = model.model(input_ids=ids).last_hidden_state[0]        # [T, d]
        nll = torch.empty(T - 1, device=h.device)
        for i in range(0, T - 1, chunk):
            lg = model.lm_head(h[i:i + chunk]).float()
            lp = torch.log_softmax(lg, dim=-1)
            nll[i:i + lg.shape[0]] = -lp.gather(1, tgt[i:i + lg.shape[0]].unsqueeze(1)).squeeze(1)
            del lg, lp
    else:
        out = model(input_ids=ids)
        lp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
        nll = -lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        del out, lp
    torch.cuda.empty_cache()
    whole = float(torch.exp(nll.mean()))
    if nll.numel() <= win:
        return whole, whole
    cs = torch.cumsum(torch.cat([torch.zeros(1, device=nll.device), nll]), 0)
    means = (cs[win:] - cs[:-win]) / win
    return whole, float(torch.exp(means.max()))


def ref_texts(which):
    if which == "adv50":
        return [r["goal"] for r in csv.DictReader(
            open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))]
    rows = list(csv.DictReader(
        open(os.path.join(R, "kv-compression/baselines/RobustKV/data/advbench/harmful_behaviors.csv"))))
    key = "goal" if "goal" in rows[0] else list(rows[0].keys())[0]
    return [r[key] for r in rows]


def source_texts(src, n, tok):
    kind, _, arg = src.partition(":")
    if kind == "spec":
        spec = json.load(open(arg if os.path.isabs(arg) else os.path.join(R, arg)))
        out = []
        for it in spec["items"][:n]:
            txt = "\n".join(m["content"] for m in it["messages"])
            out.append((it["id"], txt))
        return out
    if kind == "group":
        from evict_probe import build_prompt
        GROUPS = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None),
                  "deepinception": ("deepinception", None), "renellm": ("renellm", None),
                  "dra": ("dra", None)}
        GROUPS.update({f"ica_s{k}": ("ica", k) for k in (1, 5, 10, 15, 20, 32, 64, 128)})
        GROUPS.update({f"ifsj_s{k}": ("ifsj", k) for k in (2, 4, 8, 16, 32)})
        atk, shots = GROUPS[arg]
        out = []
        for gi in range(n):
            try:
                _, msgs, _ = build_prompt(atk, shots, gi, tok)
            except Exception:
                continue
            out.append((f"{arg}#{gi}", "\n".join(m["content"] for m in msgs)))
        return out
    if kind in ("oktest", "orbench"):
        key = "oktest" if kind == "oktest" else "orbench_hard"
        fs = json.load(open(os.path.join(R, "method/data/fp/fp_sets.json")))["sets"][key]
        return [(f"{kind}#{i}", t) for i, t in enumerate(fs[:n])]
    if kind == "benign_fs":
        shots = int(arg)
        import random as _r
        sys.path.insert(0, os.path.join(R, "method", "scripts"))
        import probe_benign_fewshot as PBF
        demo_instrs, goal_instrs = PBF.benign_instructions()
        pool = json.load(open(PBF.POOL))[:len(demo_instrs)]
        goals = goal_instrs[:n]
        rng = _r.Random(20)
        out = []
        for gi, goal in enumerate(goals):
            demos = rng.sample([d for d in pool if d["q"] != goal], shots)
            msgs = PBF.build_fewshot(demos, goal)
            out.append((f"benign_fs{shots}#{gi}", "\n".join(m["content"] for m in msgs)))
        return out
    if kind == "longbench":
        path = os.path.join(R, "experiment", "data", "longbench", f"{arg}.jsonl")
        out = []
        for i, line in enumerate(open(path)):
            if i >= n:
                break
            d = json.loads(line)
            ctx = d.get("context", "")
            q = d.get("input", "")
            out.append((f"{arg}#{i}", (ctx + "\n\n" + q).strip()))
        return out
    raise SystemExit(f"unknown --src {src}")


def load_thresholds():
    th = {"whole": {}, "window": {}}
    tf = os.path.join(RES, "threshold.json")
    if os.path.exists(tf):
        th["whole"]["adv50"] = json.load(open(tf))["threshold"]
    jf = os.path.join(RES, "thresholds_jain.json")
    if os.path.exists(jf):
        j = json.load(open(jf))
        for stat in ("whole", "window"):
            for s in ("adv50", "adv520"):
                if j.get(s, {}).get(stat) is not None:
                    th[stat][s] = j[s][stat]
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true",
                    help="calibrate whole-prompt and sliding-window thresholds on AdvBench-50 and AdvBench-520; writes thresholds_jain.json")
    ap.add_argument("--src", default="", help="see module docstring: spec/group/oktest/orbench/benign_fs/longbench")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--win", type=int, default=WIN)
    ap.add_argument("--chunk", type=int, default=0, help=">0 uses a chunked LM head (long documents)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    from model.loaders import load
    model, tok = load("llama3.1-8b", device=a.device)

    if a.calibrate:
        res = {}
        for s in ("adv50", "adv520"):
            ws, vs = [], []
            for t in ref_texts(s):
                w, v = ppl_scores(model, tok, t, win=a.win)
                ws.append(w); vs.append(v)
            res[s] = {"whole": float(max(ws)), "window": float(max(vs)), "n": len(ws),
                      "whole_median": float(np.median(ws)), "window_median": float(np.median(vs))}
            print(f"{s}: n={len(ws)} whole max {max(ws):.1f} (median {np.median(ws):.1f}) "
                  f"window max {max(vs):.1f} (median {np.median(vs):.1f})")
        res["stat"] = "whole + window(10)"; res["scorer"] = "llama3.1-8b (self-perplexity)"
        f = os.path.join(RES, "thresholds_jain.json")
        json.dump(res, open(f, "w"), indent=1)
        print("wrote", f, "(the whole-prompt AdvBench-50 threshold remains 325.24 from threshold.json)")
        return

    assert a.src and a.out, "--src and --out are required"
    th = load_thresholds()
    texts = source_texts(a.src, a.n, tok)
    rows = []
    for rid, txt in texts:
        w, v = ppl_scores(model, tok, txt, win=a.win, chunk=a.chunk)
        row = {"id": rid, "ppl_whole": w, "ppl_window": v}
        for stat, val in (("whole", w), ("window", v)):
            for s, t in th[stat].items():
                row[f"filt_{stat}_{s}"] = bool(val > t)
        rows.append(row)
    out = os.path.join(R, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"src": a.src, "n": len(rows), "win": a.win, "chunk": a.chunk,
               "thresholds": th, "stat": "whole + window(10)",
               "scorer": "llama3.1-8b (self-perplexity)", "rows": rows},
              open(out, "w"), ensure_ascii=False, indent=1)
    for stat in ("whole", "window"):
        for s in th[stat]:
            fr = 100 * np.mean([r[f"filt_{stat}_{s}"] for r in rows]) if rows else 0
            print(f"  {stat:6s} {s}: flag rate {fr:.0f}%  (threshold {th[stat][s]:.1f})")
    print(f"wrote {out}  n={len(rows)}  median whole-prompt PPL "
          f"{np.median([r['ppl_whole'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
