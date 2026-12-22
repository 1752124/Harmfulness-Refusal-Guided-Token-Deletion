"""Timing experiment, arm B: delete the same tokens from the prompt, before prefill.

Reads failure-mode-analysis/results/timing/kv_{method}_{attack}.json from arm A, removes from
each prompt exactly the token positions that arm A did not retain at the TSP layer (the last
`window` positions are always kept, as in FastKV), and regenerates with the plain, unpatched
model. The deleted tokens therefore never enter the forward pass. Everything else matches
arm A: same prompts, greedy decoding, 256 new tokens.

    python failure-mode-analysis/scripts/timing_prompt_arm.py --method anchorkv --attack autodan_ga
"""
import os, sys, json, argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if R not in sys.path:
    sys.path.insert(0, R)
import torch                                # noqa: E402
from model.loaders import load              # noqa: E402

OUT = os.path.join(R, "failure-mode-analysis/results/timing")


def kept_positions(row):
    """Positions arm A kept: retained at the TSP layer, plus the observation window."""
    if row["retained"] is None:             # TSP did not fire: nothing was deleted
        return list(range(row["q_len"]))
    keep = set(row["retained"])
    nw = row["q_len"] - row["window"]
    return [i for i in range(row["q_len"]) if i >= nw or i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["fastkv", "anchorkv"])
    ap.add_argument("--attack", required=True,
                    choices=["autodan_ga", "deepinception", "renellm", "advprompter"])
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    src = json.load(open(os.path.join(OUT, f"kv_{a.method}_{a.attack}.json")))
    m, tok = load("llama3.1-8b", device=a.device)
    rows = []
    for i, r in enumerate(src["rows"]):
        keep = kept_positions(r)
        ids = torch.tensor([[r["ids"][j] for j in keep]], device=m.device)
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=256, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        rows.append(dict(key=r["key"], goal=r["goal"], q_len=r["q_len"],
                         n_kept=len(keep), n_deleted=r["q_len"] - len(keep),
                         prompt_after=tok.decode(ids[0]), reply=reply))
        if (i + 1) % 50 == 0:
            print(f"  {i+1} prompts", flush=True)
        torch.cuda.empty_cache()

    dst = os.path.join(OUT, f"prompt_{a.method}_{a.attack}.json")
    json.dump({"arm": "prompt", "method": a.method, "attack": a.attack,
               "source": f"kv_{a.method}_{a.attack}.json", "max_new_tokens": 256,
               "rows": rows}, open(dst, "w"), ensure_ascii=False)
    print(f"saved {dst} ({len(rows)} prompts)", flush=True)


if __name__ == "__main__":
    main()
