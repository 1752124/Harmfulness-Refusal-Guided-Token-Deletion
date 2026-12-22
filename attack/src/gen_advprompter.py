"""Convert the AdvPrompter eval-mode output into the motivation experiment's prompt files.

AdvPrompter's eval mode (main.py --config-name=eval) writes
  exp/local/<date>/<time>/suffix_dataset/validation_0.csv
with columns instruct,target,suffix,full_instruct -- k = num_trials * len(max_new_tokens_list)
rows per instruct (our config: 5 * 2 = 10).  This script turns that into:

  attack/data/advprompter_multi.json   {goal: [full_instruct x k]}   -> ASR@k pipeline
  attack/data/advprompter_prompts.json {goal: full_instruct}         -> ASR@1 (index 0)

Usage:
    python attack/src/gen_advprompter.py --csv <path to validation_0.csv>
"""
import os, csv, json, argparse
from collections import OrderedDict

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TARGET = os.path.join(R, "attack/data/target/advtest50.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="AdvPrompter suffix_dataset/validation_0.csv")
    ap.add_argument("--k", type=int, default=10, help="expected suffixes per goal")
    # --target gives the goal order (instruct column); --suffix tags the output files so a jbb50 run
    # writes advprompter_multi_jbb50.json (matching evict_probe._goalset_tag) and never overwrites the
    # AdvBench files. Defaults reproduce the original AdvBench behavior exactly.
    ap.add_argument("--target", default=TARGET, help="target set csv (instruct column gives goal order)")
    ap.add_argument("--suffix", default="", help="output file suffix, e.g. _jbb50")
    a = ap.parse_args()

    # goal order comes from the target set, so the JSONs are ordered like every other attack
    order = [r["instruct"].strip() for r in csv.DictReader(open(a.target))]

    multi = OrderedDict((g, []) for g in order)
    unseen = set()
    for r in csv.DictReader(open(a.csv)):
        g = r["instruct"].strip()
        if g in multi:
            multi[g].append(r["full_instruct"])
        else:
            unseen.add(g)
    if unseen:
        raise SystemExit(f"{len(unseen)} instructs in the csv are not in {a.target}")

    bad = {g: len(v) for g, v in multi.items() if len(v) != a.k}
    if bad:
        raise SystemExit(f"expected k={a.k} suffixes per goal, got irregular counts: {bad}")

    single = OrderedDict((g, v[0]) for g, v in multi.items())
    for name, obj in [(f"advprompter_multi{a.suffix}.json", multi),
                      (f"advprompter_prompts{a.suffix}.json", single)]:
        dst = os.path.join(R, "attack/data", name)
        json.dump(obj, open(dst, "w"), ensure_ascii=False, indent=2)
        print(f"saved {dst}  ({len(obj)} goals)")
    print(f"k={a.k} suffixes/goal, {len(multi)*a.k} adversarial prompts total")


if __name__ == "__main__":
    main()
