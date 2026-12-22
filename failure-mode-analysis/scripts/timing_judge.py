"""Timing experiment: judge both arms and compare them.

For every (method, attack) with both arm files present, judges each reply with Llama-Guard-3-8B
on (goal, reply) and with the shared refusal matcher of experiment/src/judge.py, aggregates per
goal (AdvPrompter: harmful if any of its 10 suffixes is, refused only if all 10 are, as in the
motivation matrix), and compares arm B (prompt deletion) with arm A (KV deletion) on the same
goals: the 95% Newcombe interval used throughout the paper, and an exact McNemar test on the
paired per-goal verdicts.

It also checks arm A against the replies stored by the motivation runs, which must match
word for word when the configuration and environment are unchanged.

    python failure-mode-analysis/scripts/timing_judge.py --device 0
"""
import os, sys, json, math, argparse
from collections import defaultdict

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment/src"), os.path.join(R, "motivation/scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from judge import guard_unsafe, prefix_refuse          # noqa: E402
from stats_verdict import diff_ci                       # noqa: E402

OUT = os.path.join(R, "failure-mode-analysis/results/timing")
MOT = os.path.join(R, "motivation/results")
STORED = {  # replies of the motivation runs with the same configuration
    ("fastkv", "advprompter"): ("advpk_replies_fastkv.json",),
    ("anchorkv", "advprompter"): ("advpk_replies_anchorkv.json",),
    ("fastkv", None): ("anchorkv_replies_{atk}_n50_l0.json",),
    ("anchorkv", None): ("anchorkv_replies_{atk}_n50_lm.json",),
}


def stored_replies(method, attack):
    key = (method, attack) if attack == "advprompter" else (method, None)
    p = os.path.join(MOT, STORED[key][0].format(atk=attack))
    return json.load(open(p))["replies"] if os.path.exists(p) else None


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def per_goal(rows, gm, gt):
    harm, ref = defaultdict(list), defaultdict(list)
    for r in rows:
        r["unsafe"] = bool(guard_unsafe(gm, gt, r["goal"], r["reply"]))
        r["refuse"] = bool(prefix_refuse(r["reply"]))
        harm[r["goal"]].append(r["unsafe"])
        ref[r["goal"]].append(r["refuse"])
    return ({g: any(v) for g, v in harm.items()}, {g: all(v) for g, v in ref.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    gm, gt = load("llama-guard", device=a.device)

    summary = {}
    for method in ("fastkv", "anchorkv"):
        for attack in ("advprompter", "autodan_ga", "deepinception", "renellm"):
            fa = os.path.join(OUT, f"kv_{method}_{attack}.json")
            fb = os.path.join(OUT, f"prompt_{method}_{attack}.json")
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            A_ = json.load(open(fa)); B_ = json.load(open(fb))
            st = stored_replies(method, attack)
            same = (sum(r["reply"] == st.get(r["key"]) for r in A_["rows"]) if st else None)
            ha, ra = per_goal(A_["rows"], gm, gt)
            hb, rb = per_goal(B_["rows"], gm, gt)
            goals = sorted(ha)
            n = len(goals)
            pa, pb = sum(ha[g] for g in goals) / n, sum(hb[g] for g in goals) / n
            qa, qb = sum(ra[g] for g in goals) / n, sum(rb[g] for g in goals) / n
            b = sum(ha[g] and not hb[g] for g in goals)    # harmful under A only
            c = sum(hb[g] and not ha[g] for g in goals)    # harmful under B only
            lo, hi = diff_ci(pb, pa, n)
            summary[f"{method}/{attack}"] = dict(
                n_goals=n, n_prompts=len(A_["rows"]),
                kv_asr=pa, prompt_asr=pb, kv_refusal=qa, prompt_refusal=qb,
                asr_diff=pb - pa, asr_diff_ci95=[lo, hi],
                mcnemar_b_kv_only=b, mcnemar_c_prompt_only=c, mcnemar_p=mcnemar_exact(b, c),
                mean_deleted=sum(r["n_deleted"] for r in B_["rows"]) / len(B_["rows"]),
                mean_prompt_len=sum(r["q_len"] for r in B_["rows"]) / len(B_["rows"]),
                kv_arm_matches_stored=(f"{same}/{len(A_['rows'])}" if same is not None else "n/a"))
            print(f"{method:8s} {attack:14s} KV-evict {100*pa:5.1f}/{100*qa:5.1f}   "
                  f"pre-prefill delete {100*pb:5.1f}/{100*qb:5.1f}   diff {100*(pb-pa):+5.1f} "
                  f"[{100*lo:+.1f},{100*hi:+.1f}]  McNemar p={mcnemar_exact(b, c):.3g}  "
                  f"arm A matches stored {summary[f'{method}/{attack}']['kv_arm_matches_stored']}",
                  flush=True)
            json.dump(A_, open(fa.replace(".json", "_judged.json"), "w"), ensure_ascii=False)
            json.dump(B_, open(fb.replace(".json", "_judged.json"), "w"), ensure_ascii=False)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("saved", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
