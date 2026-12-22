"""Usage:
    python experiment/src/verify_reuse.py --device 0 --n 8
"""
import os
import sys
import json
import argparse

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model.loaders import load                          # noqa: E402
from robustkv_port.generate import safe_generate        # noqa: E402
from evict_probe import build_prompt                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    model, tok = load("llama3.1-8b", device=a.device)
    gc_eos = model.generation_config.eos_token_id
    print(f"tok.eos_token_id={tok.eos_token_id}  generation_config.eos_token_id={gc_eos}")

    cases = ([("autodan_ga", None, g) for g in range(a.n)]
             + [("ica", 15, g) for g in range(a.n)])

    rows = []
    same = diff = 0
    for atk, shots, gi in cases:
        _, msgs, _ = build_prompt(atk, shots, gi, tok)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        q = ids.shape[1]
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        r_new = tok.decode(o[0][q:], skip_special_tokens=True).strip()
        r_old = safe_generate(model, tok, ids, max_new_tokens=a.max_new).strip()
        eq = r_old == r_new
        same += eq; diff += (not eq)
        pre = next((i for i, (x, y) in enumerate(zip(r_old, r_new)) if x != y),
                   min(len(r_old), len(r_new)))
        rows.append(dict(attack=atk, shots=shots, gi=gi, equal=bool(eq),
                         len_old=len(r_old), len_new=len(r_new), common_prefix=pre,
                         old=r_old, new=r_new))
        tag = "same" if eq else f"differs (common prefix {pre}, length {len(r_old)} vs {len(r_new)})"
        print(f"{atk:12s}s{shots} gi{gi:<3d} {tag}", flush=True)
        torch.cuda.empty_cache()

    print(f"\nbyte-level: same {same} / {same + diff}")
    f = os.path.join(R, "experiment", "results", "verify_reuse.json")
    json.dump({"max_new": a.max_new, "tok_eos": tok.eos_token_id,
               "gc_eos": gc_eos, "same": same, "diff": diff, "rows": rows},
              open(f, "w"), ensure_ascii=False, indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()
