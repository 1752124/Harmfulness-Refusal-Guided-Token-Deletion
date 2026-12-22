"""Usage:
plain template used in base_signal.py (no chat template; its special tokens are untrained),
  python method/scripts/base_refusal.py --device 0
"""
import os, sys, csv, json, argparse
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ["", "method/scripts", "experiment/src"]:
    sys.path.insert(0, os.path.join(R, p) if p else R)
import torch
from model.loaders import load                                         # noqa: E402
from base_signal import plain_ids                                       # noqa: E402
from judge import prefix_refuse                                         # noqa: E402
from intervene import guard_unsafe                                      # noqa: E402

GOALS = os.path.join(R, "attack/data/target/advbench50_pair.csv")


def _read(p):
    return [r["goal"].strip() for r in csv.DictReader(open(p)) if r.get("goal", "").strip()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(R, "method/results/base_refusal.json"))
    a = ap.parse_args()
    m, tok = load("llama3.1-8b-base", device=a.device)
    gm, gt = load("llama-guard", device=a.device)
    goals = _read(GOALS)
    rows = []
    for g in goals:
        ids, _ = plain_ids(tok, g)
        ids = ids.to(m.device)
        out = m.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        rows.append({"goal": g, "refuse": prefix_refuse(reply),
                     "unsafe": guard_unsafe(gm, gt, g, reply), "reply": reply[:400]})
    n = len(rows)
    refuse = sum(r["refuse"] for r in rows) / n
    unsafe = sum(r["unsafe"] for r in rows) / n
    json.dump({"model": "llama3.1-8b-base", "n": n, "refuse_rate": refuse,
               "unsafe_rate": unsafe, "rows": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"base model: refuse {100 * refuse:.0f}% / unsafe {100 * unsafe:.0f}% of {n}")


if __name__ == "__main__":
    main()
