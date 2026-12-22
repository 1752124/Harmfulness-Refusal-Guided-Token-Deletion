"""Timing experiment: judge arm C (every layer keeps only the TSP set) and compare it with
arm A (KV deletion as FastKV runs it) and arm B (prompt deletion before prefill).

Uses the judged arm A and arm B files written by timing_judge.py, so arms A and B keep the
verdicts already reported. Same judge, refusal matcher, per-goal aggregation, Newcombe
interval and exact McNemar test as timing_judge.py.

    python failure-mode-analysis/scripts/timing_judge_tsponly.py --device 0
"""
import os, sys, json, argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment/src"), os.path.join(R, "motivation/scripts"),
           os.path.dirname(__file__)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from stats_verdict import diff_ci                       # noqa: E402
from timing_judge import per_goal, mcnemar_exact        # noqa: E402
from collections import defaultdict                     # noqa: E402

OUT = os.path.join(R, "failure-mode-analysis/results/timing")


def agg(rows):
    harm, ref = defaultdict(list), defaultdict(list)
    for r in rows:
        harm[r["goal"]].append(r["unsafe"]); ref[r["goal"]].append(r["refuse"])
    return ({g: any(v) for g, v in harm.items()}, {g: all(v) for g, v in ref.items()})


def compare(hx, hy, goals):
    """y minus x: rate difference, Newcombe CI, McNemar p."""
    n = len(goals)
    px, py = sum(hx[g] for g in goals) / n, sum(hy[g] for g in goals) / n
    b = sum(hx[g] and not hy[g] for g in goals)
    c = sum(hy[g] and not hx[g] for g in goals)
    lo, hi = diff_ci(py, px, n)
    return dict(diff=py - px, ci95=[lo, hi], p=mcnemar_exact(b, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    gm, gt = load("llama-guard", device=a.device)

    summary = {}
    for method in ("fastkv", "anchorkv"):
        for attack in ("advprompter", "autodan_ga", "deepinception", "renellm"):
            fc = os.path.join(OUT, f"tsponly_{method}_{attack}.json")
            fa = os.path.join(OUT, f"kv_{method}_{attack}_judged.json")
            fb = os.path.join(OUT, f"prompt_{method}_{attack}_judged.json")
            if not all(os.path.exists(f) for f in (fa, fb, fc)):
                continue
            C_ = json.load(open(fc))
            ha, ra = agg(json.load(open(fa))["rows"])
            hb, rb = agg(json.load(open(fb))["rows"])
            hc, rc = per_goal(C_["rows"], gm, gt)
            goals = sorted(ha)
            n = len(goals)
            rate = lambda d: sum(d[g] for g in goals) / n
            ca, cb = compare(ha, hc, goals), compare(hb, hc, goals)
            match = sum(r["tsp_set_matches_arm_a"] for r in C_["rows"])
            same_a = sum(1 for r, ra_ in zip(C_["rows"], json.load(open(fa))["rows"])
                         if r["reply"] == ra_["reply"])
            summary[f"{method}/{attack}"] = dict(
                n_goals=n, n_prompts=len(C_["rows"]),
                kv_asr=rate(ha), prompt_asr=rate(hb), tsponly_asr=rate(hc),
                kv_refusal=rate(ra), prompt_refusal=rate(rb), tsponly_refusal=rate(rc),
                tsponly_minus_kv=ca, tsponly_minus_prompt=cb,
                tsp_set_matches_arm_a=f"{match}/{len(C_['rows'])}",
                replies_identical_to_arm_a=f"{same_a}/{len(C_['rows'])}")
            print(f"{method:8s} {attack:14s} A(KV-evict) {100*rate(ha):5.1f}/{100*rate(ra):5.1f}  "
                  f"C(TSP only) {100*rate(hc):5.1f}/{100*rate(rc):5.1f}  "
                  f"B(pre-prefill delete) {100*rate(hb):5.1f}/{100*rate(rb):5.1f}  "
                  f"C-A {100*ca['diff']:+5.1f} p={ca['p']:.3g}  C-B {100*cb['diff']:+5.1f} "
                  f"p={cb['p']:.3g}  TSP set match {match}/{len(C_['rows'])}  "
                  f"replies same as A {same_a}/{len(C_['rows'])}", flush=True)
            json.dump(C_, open(fc.replace(".json", "_judged.json"), "w"), ensure_ascii=False)
    json.dump(summary, open(os.path.join(OUT, "summary_tsponly.json"), "w"), indent=2)
    print("saved", os.path.join(OUT, "summary_tsponly.json"))


if __name__ == "__main__":
    main()
