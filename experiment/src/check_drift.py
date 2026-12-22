"""Usage:
    python experiment/src/check_drift.py --n 8 --device 0
"""
import os
import sys
import json
import argparse

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    from model.loaders import load
    ref = json.load(open(os.path.join(R, "motivation/results/advpk_replies_fullkv.json")))
    assert ref["max_new_tokens"] == a.max_new, \
        f"generation length mismatch: reference {ref['max_new_tokens']}, this run {a.max_new}"
    rep = ref["replies"]
    multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))

    model, tok = load("llama3.1-8b", device=a.device)
    same = diff = 0
    print(f"{'sample':46s}{'length':>6s}{'verdict':>8s}")
    for key in list(rep)[: a.n]:
        goal, j = key.rsplit("|||", 1)
        prompt = multi[goal][int(j)]
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        got = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        want = rep[key].strip()
        ok = got == want
        same += ok; diff += (not ok)
        print(f"{key[:44]:46s}{ids.shape[1]:6d}{'same' if ok else 'differs':>8s}")
        if not ok:
            print(f"    reference: {want[:100]}")
            print(f"    this run: {got[:100]}")
        torch.cuda.empty_cache()

    print(f"\nbyte-identical {same}/{same+diff}")
    print("verdict: " + ("no drift; the three columns can be reused." if diff == 0 else
                     "drift detected; the FullKV / RobustKV / AnchorKV columns must be rerun."))
    sys.exit(0 if diff == 0 else 1)


if __name__ == "__main__":
    main()
