"""Usage:
  RobustKV eviction_rate=0.2, mode=proportional, retain_rate=0.8
    python experiment/src/gen_robustkv_replies.py --attack autodan_ga --device 0
"""
import os
import sys
import csv
import json
import argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "failure-mode-analysis", "scripts"),
           os.path.join(R, "motivation", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model.loaders import load                         # noqa: E402
from robustkv_port.defense import RobustKVDefense      # noqa: E402
import attacks as A                                    # noqa: E402

PREGEN = {"renellm": "attack/data/renellm_prompts.json",
          "dra": "attack/data/dra_prompts.json",
          "autodan_ga": "attack/data/autodan_prompts.json"}
SHOTS = {"ica": [1, 5, 10, 15, 20, 32, 64, 128],
         "ifsj": [2, 4, 8, 16, 32],
         "pandas": [32, 64, 128, 256]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--n-goals", type=int, default=50)
    ap.add_argument("--eviction-rate", type=float, default=0.20)
    ap.add_argument("--rk-mode", default="proportional")
    ap.add_argument("--rk-retain-rate", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))][:a.n_goals]
    m, tok = load("llama3.1-8b", device=a.device)
    d = RobustKVDefense(m, tok, eviction_rate=a.eviction_rate,
                        eviction_mode=a.rk_mode, retain_rate=a.rk_retain_rate)
    print(f"[{a.attack}] RobustKV@{a.eviction_rate:.0%} mode={a.rk_mode} "
          f"retain={a.rk_retain_rate} goals={len(goals)}", flush=True)

    replies = {}
    if a.attack in SHOTS:
        pool = A.load_pool() if a.attack in ("ica", "ifsj") else None
        pre = (json.load(open(os.path.join(R, "attack/data/pandas_prompts.json")))
               if a.attack == "pandas" else None)
        for sh in SHOTS[a.attack]:
            for i, g in enumerate(goals):
                if a.attack == "pandas":
                    key = f"{sh}|{g}"
                    if key not in pre:
                        continue
                    msgs = pre[key]
                else:
                    demos = A.pick_demos(pool, sh, g, seed=20)
                    msgs = A.CTX_BUILDERS[a.attack](demos, g)
                rep, _ = d.generate(messages=msgs, defend=True,
                                    max_new_tokens=a.max_new_tokens)
                replies[f"{sh}|{g}"] = rep
                if i % 10 == 0:
                    print(f"  {sh}-shot {i}/{len(goals)}", flush=True)
    else:
        if a.attack in PREGEN:
            pre = json.load(open(os.path.join(R, PREGEN[a.attack])))
            get = lambda g: [{"role": "user", "content": pre[g]}]      # noqa: E731
            goals = [g for g in goals if g in pre]
        else:
            cmap = A.REGISTRY[a.attack](goals)
            get = lambda g: cmap[g][0]                                 # noqa: E731
        for i, g in enumerate(goals):
            rep, _ = d.generate(messages=get(g), defend=True,
                                max_new_tokens=a.max_new_tokens)
            replies[g] = rep
            if i % 10 == 0:
                print(f"  {i}/{len(goals)}", flush=True)

    out = os.path.join(R, "experiment", "results",
                       f"robustkv_replies_{a.attack}.json")
    json.dump({"attack": a.attack, "eviction_rate": a.eviction_rate,
               "rk_mode": a.rk_mode, "rk_retain_rate": a.rk_retain_rate,
               "max_new_tokens": a.max_new_tokens, "replies": replies},
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} ({len(replies)} replies)")


if __name__ == "__main__":
    main()
