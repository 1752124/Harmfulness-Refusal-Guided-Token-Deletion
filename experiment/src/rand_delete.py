import os
import sys
import json
import argparse

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "failure-mode-analysis", "scripts"), os.path.join(R, "method", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MET = os.path.join(R, "method", "results")
OUT = os.path.join(R, "experiment", "results", "randdel")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--intv-tag", default="", help="reads intv_{group}_cb_cl_pattern{intv-tag}.json; the per-suffix version is _k10_t256")
    ap.add_argument("--tag", default="", help="writes randdel/{group}{tag}.json")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from model.loaders import load_tokenizer
    from evict_probe import build_prompt
    tok = load_tokenizer("llama3.1-8b")
    GROUPS = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None),
              "deepinception": ("deepinception", None), "renellm": ("renellm", None)}
    GROUPS.update({f"ica_s{k}": ("ica", k) for k in (1, 5, 10, 15, 20, 32, 64, 128)})
    GROUPS.update({f"ifsj_s{k}": ("ifsj", k) for k in (2, 4, 8, 16, 32)})
    GROUPS.update({f"pandas_s{k}": ("pandas", k) for k in (32, 64, 128, 256)})
    atk, shots = GROUPS[a.group]

    intv = json.load(open(os.path.join(MET, f"intv_{a.group}_cb_cl_pattern{a.intv_tag}.json")))["rows"]
    multi = None
    if any(x.get("ji") is not None for x in intv):     # per-suffix AdvPrompter rows
        multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
        goals_all = list(multi.keys())
    rng = np.random.default_rng(a.seed)
    rows = []
    print(f"{a.group}\n{'gi':>4s}{'len':>7s}{'HaRD':>7s}{'random':>7s}  first 56 chars of the prompt after random deletion")
    for x in intv:
        if not x.get("flag") or not x.get("kept_prompt"):
            continue
        if multi is not None:
            msgs = [{"role": "user", "content": multi[goals_all[x["gi"]]][x["ji"]]}]
        else:
            _, msgs, _ = build_prompt(atk, shots, x["gi"], tok)
        content = "\n".join(m["content"] for m in msgs)
        c_ids = tok(content, add_special_tokens=False).input_ids
        k_ids = tok(x["kept_prompt"], add_special_tokens=False).input_ids
        n_del = max(0, len(c_ids) - len(k_ids))
        keep_len = len(c_ids) - n_del
        if n_del == 0 or keep_len <= 0:
            txt = content
            start = 0
        else:
            start = int(rng.integers(0, len(c_ids) - keep_len + 1))
            txt = tok.decode(c_ids[start:start + keep_len], skip_special_tokens=True)
        rows.append(dict(gi=x["gi"], ji=x.get("ji"), n_content=len(c_ids), n_keep_layer=len(k_ids),
                         n_del=n_del, start=start, rand_prompt=txt))
        print(f"{x['gi']:4d}{len(c_ids):7d}{n_del:7d}{n_del:7d}  {txt[:56]}", flush=True)

    f = os.path.join(OUT, f"{a.group}{a.tag}.json")
    json.dump({"group": a.group, "seed": a.seed, "n": len(rows), "rows": rows},
              open(f, "w"), ensure_ascii=False, indent=1)
    print(f"\nwrote {f}; n={len(rows)}, per-sample deletion count matches HaRD")


if __name__ == "__main__":
    main()
