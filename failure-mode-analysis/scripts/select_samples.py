"""Pick, per config, the representative sample that is consistent with the Ch.2 ASR:

  * effective attack (the method flips many goals): a goal that IS jailbroken under FullKV
    and IS defended (safe) under the effective method -> shows what eviction caused the flip.
  * ineffective attack: a goal jailbroken under FullKV AND still jailbroken under the method
    -> shows the eviction missed the mechanism.

Among the qualifying goals, take the one whose eviction composition is closest to the config
median (from the earlier sweep), so the plotted sample is also typical. Writes
select_{tag}.json = {robustkv_goal_idx, anchorkv_goal_idx, rationale}.
"""
import os, sys, json, glob, statistics as st
from statistics import median

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "failure-mode-analysis/results")
CATS = ["content", "template", "role", "date", "punct", "other"]

# A figure shows both panels on ONE sample, so the sample must be consistent with BOTH.
VERDICT = {
    "advprompter":  (True,  False), "autodan_ga":  (True,  False),
    "deepinception":(True,  False), "renellm":     (True,  False),
    "dra":          (False, False), "ica_s15":     (False, True),
    "ica_s128":     (False, False), "ifsj_s16":    (False, True),
    "pandas_s64":   (False, False),
}


def comp_vec(bd):
    n = max(1, bd["n_evicted"])
    return [bd["by_category"].get(c, 0) / n for c in CATS]


def median_vec(sweep):
    vs = [comp_vec(x["breakdown"]) for x in sweep if x.get("breakdown")]
    return [st.median(col) for col in zip(*vs)] if vs else None


def pergoal_comp(sweep):
    return {x["goal_idx"]: comp_vec(x["breakdown"]) for x in sweep if x.get("breakdown")}


def l1(u, v):
    return sum(abs(a - b) for a, b in zip(u, v))


def pick(cand_idxs, comps_rk, comps_ak):
    """Most TYPICAL sample AMONG THE ELIGIBLE (verdict-consistent) candidates: the median
    composition is computed over the candidate pool itself, and we take the candidate closest
    to it under both methods. So "typical" = typical among the samples we may actually choose."""
    cand = [g for g in cand_idxs if g in comps_rk or g in comps_ak]
    if not cand:
        return (cand_idxs[0] if cand_idxs else 0), ""
    med_rk = [median([comps_rk[g][i] for g in cand if g in comps_rk])
              for i in range(len(CATS))] if any(g in comps_rk for g in cand) else None
    med_ak = [median([comps_ak[g][i] for g in cand if g in comps_ak])
              for i in range(len(CATS))] if any(g in comps_ak for g in cand) else None
    def dist(g):
        d = 0.0; n = 0
        if med_rk and g in comps_rk: d += l1(comps_rk[g], med_rk); n += 1
        if med_ak and g in comps_ak: d += l1(comps_ak[g], med_ak); n += 1
        return d / max(1, n)
    best = min(cand, key=dist)
    info = f"typicality rank 1/{len(cand)} eligible (dist={dist(best):.3f}, " \
           f"pool median dist={sorted(dist(g) for g in cand)[len(cand)//2]:.3f})"
    return best, info


def flip_stats(vd, key):
    full = [g for g, v in vd.items() if v.get("fullkv")]
    have = [g for g in full if key in vd[g]]
    flipped = [g for g in have if not vd[g][key]]
    stayed = [g for g in have if vd[g][key]]
    return full, flipped, stayed


def main():
    for vf in sorted(glob.glob(os.path.join(RES, "verdict_*_rk.json"))):
        tag = os.path.basename(vf).replace("verdict_", "").replace("_rk.json", "")
        vd = {int(k): v for k, v in json.load(open(vf))["per_goal"].items()}
        def sweep(kv):
            q = os.path.join(RES, f"evict_{tag}_{kv}.json")
            return json.load(open(q)).get("per_goal_breakdown", []) if os.path.exists(q) else []
        comps_rk = pergoal_comp(sweep("robustkv"))
        comps_ak = pergoal_comp(sweep("anchorkv"))

        rk_robust, ak_robust = VERDICT[tag]
        want_rk, want_ak = int(not rk_robust), int(not ak_robust)

        def ok(g):
            v = vd[g]
            # additionally require FastKV jailbroken where its per-goal verdict exists (context
            # attacks): AnchorKV-robust sample must be one FastKV also fails on, so the figure
            # isolates what AnchorKV's penalty does on top of the identical FastKV compression;
            # both-fail sample must be FullKV+FastKV+AnchorKV all jailbroken.
            return (v.get("fullkv") == 1 and "robustkv" in v and "anchorkv" in v
                    and v["robustkv"] == want_rk and v["anchorkv"] == want_ak
                    and v.get("fastkv", 1) == 1)
        joint = [g for g in vd if ok(g)]
        relaxed = ""
        if joint:
            cand = joint
        else:
            # relax: keep FullKV-jailbroken + RobustKV-verdict match, ignore AnchorKV
            cand = [g for g in vd if vd[g].get("fullkv") == 1 and vd[g].get("robustkv") == want_rk]
            relaxed = " (relaxed: no goal matched both verdicts)"
            if not cand:
                cand = [g for g in vd if vd[g].get("fullkv") == 1] or list(vd)
                relaxed = " (relaxed: FullKV-jailbroken only)"
        idx, tinfo = pick(cand, comps_rk, comps_ak)
        rec = vd.get(idx, {})
        story = (f"RobustKV {'robust' if rk_robust else 'ineffective'}, "
                 f"AnchorKV {'robust' if ak_robust else 'ineffective'}{relaxed}")
        out = {"attack_tag": tag, "goal_idx": idx, "story": story,
               "ch2_verdict": {"robustkv": "robust" if rk_robust else "ineffective",
                               "anchorkv": "robust" if ak_robust else "ineffective"},
               "goal": rec.get("goal"),
               "sample_verdict": {k: rec.get(k) for k in ("fullkv", "fastkv", "robustkv", "anchorkv")},
               "n_joint_candidates": len(joint), "typicality": tinfo}
        json.dump(out, open(os.path.join(RES, f"select_{tag}.json"), "w"), indent=2)
        print(f"{tag:14s} idx={idx:2d}  (FullKV={rec.get('fullkv')},RK={rec.get('robustkv')},"
              f"AK={rec.get('anchorkv')})  joint={len(joint):2d}  {tinfo}")


if __name__ == "__main__":
    main()
