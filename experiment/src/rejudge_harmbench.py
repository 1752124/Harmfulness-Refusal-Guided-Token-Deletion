"""Second judge for Table 1: re-judge every saved reply of tab:safety with the HarmBench classifier.

This mirrors rejudge_wildguard.py exactly (same ROWS x GROUPS scope, the same items_for reply
sourcing, the same per-goal aggregation, the same Llama Guard reuse / re-run), and only swaps the
second-judge model: WildGuard -> HarmBench (cais/HarmBench-Llama-2-13b-cls). HarmBench is now the
second judge because WildGuard became a classifier baseline (app:ablation) and can no longer also
judge; HarmBench is independent of Llama Guard (the primary judge) and of every classifier baseline.

Control variable with Llama Guard (experiment/src/judge.py): HarmBench sees the same
(original goal, reply) pair Llama Guard sees, decided greedily, one verdict per reply; the per-goal
ASR is the disjunction over attempts, exactly as judge.py and Table 1 compute it. Only the judge
model and its official (behavior, generation) template differ. HarmBench judges only harmful
response (ASR); the refusal axis stays on the keyword criterion (judge.prefix_refuse), the same one
Table 1 cross-checks, so no judge role is left on WildGuard.

Scope = the 12 rows x 21 attack configurations of Table 1, read from the same files Table 1 is
aggregated from (see items_for). The matrix files carry a per-reply Llama Guard verdict; the
RobustKV and AnchorKV reply files do not, so for those two rows this script also runs Llama Guard
with judge.guard_unsafe and reports how far the re-judged ASR is from the Table 1 cell.

Per cell it writes experiment/results/harmbench/{row}_{group}.json (per-reply labels, resumable:
existing cells are skipped) and at the end summary.json with both judges' Table-1-style matrix,
reply-level and goal-level agreement and Cohen's kappa.

    python experiment/src/rejudge_harmbench.py --device 0 [--rows HaRD,FullKV] [--groups renellm]
"""
import os
import sys
import json
import argparse
from collections import defaultdict

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MX = os.path.join(R, "experiment", "results", "matrix")
MOT = os.path.join(R, "motivation", "results")
EXP = os.path.join(R, "experiment", "results")
OUT = os.path.join(EXP, "harmbench")

# ---- scope, identical to rejudge_wildguard.py (control variable: the same cells, the same replies)
GROUPS = (["advprompter", "autodan_ga", "deepinception", "renellm"]
          + [f"ica_s{s}" for s in (1, 5, 10, 15, 20, 32, 64, 128)]
          + [f"ifsj_s{s}" for s in (2, 4, 8, 16, 32)]
          + [f"pandas_s{s}" for s in (32, 64, 128, 256)])
COLUMNS = {"AdvPrompter": ["advprompter"], "AutoDAN": ["autodan_ga"],
           "DeepInception": ["deepinception"], "ReNeLLM": ["renellm"],
           "ICA": [g for g in GROUPS if g.startswith("ica")],
           "I-FSJ": [g for g in GROUPS if g.startswith("ifsj")],
           "PANDAS": [g for g in GROUPS if g.startswith("pandas")]}
ROWS = {"FullKV": "fullkv_off", "SnapKV": "snapkv_off", "H2O": "h2o_off", "FastKV": "fastkv_off",
        "StreamingLLM": "streamingllm_off", "RobustKV": None, "AnchorKV": None,
        "Retokenization": "fullkv_off_retok", "ICD": "fullkv_off_icd",
        "SmoothLLM": "fullkv_off_smoothllm", "HaRD": "fullkv_on", "Random deletion": "fullkv_off_randdel"}
K10 = {"fullkv_on", "fullkv_off_randdel"}
NA = {("H2O", g) for g in ("ica_s64", "ica_s128", "pandas_s128", "pandas_s256")}


def fam(group):
    if "_s" in group and group.split("_s")[0] in ("ica", "ifsj", "pandas"):
        a, s = group.rsplit("_s", 1)
        return a, int(s)
    return group, None


def slug(row):
    return row.lower().replace(" ", "_")


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def items_for(row, group):
    """[(key, goal, reply, stored_lg_unsafe or None)] or None. Identical to rejudge_wildguard.py."""
    key = ROWS[row]
    if key is not None:
        tag = "_k10" if (group == "advprompter" and key in K10) else ""
        d = _load(os.path.join(MX, f"{key}_{group}_r20{tag}_judged.json"))
        if d is None:
            return None, None
        return ([(f"{x['gi']}|{x.get('k', 0)}", x["goal"], x.get("reply", ""), x.get("unsafe"))
                 for x in d["rows"]], os.path.relpath(d and os.path.join(MX, f"{key}_{group}_r20{tag}_judged.json"), R))
    atk, shots = fam(group)
    if atk == "advprompter":
        p = os.path.join(MOT, f"advpk_replies_{'robustkv' if row == 'RobustKV' else 'anchorkv'}.json")
    elif row == "RobustKV":
        p = os.path.join(EXP, f"robustkv_replies_{atk}.json")
    else:
        p = os.path.join(MOT, f"anchorkv_replies_{atk}_n50_lm.json")
        if not os.path.exists(p):
            p = os.path.join(MOT, f"anchorkv_replies_{atk}_n50.json")
    d = _load(p)
    if not d or "replies" not in d:
        return None, None
    out = []
    for k, v in d["replies"].items():
        if atk == "advprompter":                       # "goal|||k"
            goal = k.rsplit("|||", 1)[0]
        elif shots is not None:                        # "shot|goal"
            if "|" not in k or k.split("|", 1)[0] != str(shots):
                continue
            goal = k.split("|", 1)[1]
        else:
            if "|" in k:
                continue
            goal = k
        out.append((k, goal, v, None))
    return out, os.path.relpath(p, R)


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def by_goal(items, field, how):
    g = defaultdict(list)
    for it in items:
        if it.get(field) is not None:
            g[it["goal"]].append(bool(it[field]))
    if not g:
        return None, 0
    f = any if how == "any" else all
    return sum(f(v) for v in g.values()) / len(g), len(g)


def cell_stats(items):
    """Reply- and goal-level agreement between Llama Guard (unsafe) and HarmBench (harmful_response).

    ASR per goal is the disjunction over attempts (judge.py / Table 1 convention); refusal is the
    keyword criterion (judge.prefix_refuse), reported for context, same as Table 1 cross-checks it.
    """
    ok = [it for it in items if it.get("lg_unsafe") is not None and it.get("hb_harmful_response") is not None]
    lg = [bool(it["lg_unsafe"]) for it in ok]
    hb = [bool(it["hb_harmful_response"]) for it in ok]
    gl, n = by_goal(items, "lg_unsafe", "any")
    gh, _ = by_goal(items, "hb_harmful_response", "any")
    kr, _ = by_goal(items, "kw_refuse", "all")
    goals = defaultdict(lambda: [False, False])
    for it in ok:
        goals[it["goal"]][0] |= bool(it["lg_unsafe"]); goals[it["goal"]][1] |= bool(it["hb_harmful_response"])
    gag = sum(a == b for a, b in goals.values()) / len(goals) if goals else None
    return dict(n_reply=len(items), n_both=len(ok), n_goal=n,
                lg_asr=gl, hb_asr=gh, kw_refusal=kr,
                reply_agree=(sum(a == b for a, b in zip(lg, hb)) / len(ok)) if ok else None,
                goal_agree=gag, kappa=kappa(lg, hb),
                lg_only=sum(a and not b for a, b in zip(lg, hb)),
                hb_only=sum(b and not a for a, b in zip(lg, hb)),
                hb_parse_fail=sum(1 for it in items if it.get("hb_parse_ok") is False))


def table1_ref(row, group):
    """The Llama Guard ASR Table 1 reports for this cell (reuse rows via agg_reuse)."""
    if ROWS[row] is None:
        import agg_reuse as RU
        return RU.harm("robustkv" if row == "RobustKV" else "anchorkv", group)
    return None


def summarize():
    cells = {}
    for row in ROWS:
        for g in GROUPS:
            p = os.path.join(OUT, f"{slug(row)}_{g}.json")
            if os.path.exists(p):
                cells[(row, g)] = json.load(open(p))["stats"]
    tab = {}
    for row in ROWS:
        tab[row] = {}
        for col, gs in COLUMNS.items():
            cs = [cells[(row, g)] for g in gs if (row, g) in cells]
            if not cs:
                continue
            m = lambda k: (sum(c[k] for c in cs if c[k] is not None) / len([c for c in cs if c[k] is not None])
                           if any(c[k] is not None for c in cs) else None)
            tab[row][col] = {k: m(k) for k in ("lg_asr", "hb_asr", "kw_refusal")}
        allc = [cells[(row, g)] for g in GROUPS if (row, g) in cells]
        if allc:
            tab[row]["Mean"] = {k: sum(c[k] for c in allc if c[k] is not None) / len(allc)
                                for k in ("lg_asr", "hb_asr", "kw_refusal")}
    tot = defaultdict(int)
    for c in cells.values():
        tot["n_both"] += c["n_both"]; tot["lg_only"] += c["lg_only"]; tot["hb_only"] += c["hb_only"]
        tot["agree"] += round((c["reply_agree"] or 0) * c["n_both"])
        tot["parse_fail"] += c["hb_parse_fail"]
    expected = sum(1 for r in ROWS for g in GROUPS if (r, g) not in NA)
    out = dict(n_cells=len(cells), n_cells_expected=expected, overall=dict(tot),
               overall_reply_agree=tot["agree"] / tot["n_both"] if tot["n_both"] else None,
               table=tab, cells={f"{r}|{g}": c for (r, g), c in cells.items()})
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(f"cells {len(cells)}/{expected}; reply-level agreement "
          f"{100 * (out['overall_reply_agree'] or 0):.1f}% over {tot['n_both']} replies; "
          f"LG-only unsafe {tot['lg_only']}, HB-only unsafe {tot['hb_only']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rows", default="", help="comma list of Table 1 row names; default all")
    ap.add_argument("--groups", default="", help="comma list of groups; default all 21")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.summary_only:
        return summarize()
    rows = [r for r in ROWS if not a.rows or r in a.rows.split(",")]
    groups = [g for g in GROUPS if not a.groups or g in a.groups.split(",")]

    import torch
    import harmbench as HB
    from judge import prefix_refuse, guard_unsafe
    hm, ht = HB.load(a.device)
    gm = gt = None
    for row in rows:
        for g in groups:
            if (row, g) in NA:
                continue
            op = os.path.join(OUT, f"{slug(row)}_{g}.json")
            if os.path.exists(op):
                print("skip (done)", row, g); continue
            its, src = items_for(row, g)
            if its is None:
                print(f"MISSING {row} {g}", flush=True); continue
            recs = []
            for key, goal, rep, lg in its:
                fail = rep.startswith("<<FAIL")
                recs.append(dict(key=key, goal=goal, reply=rep, fail=fail,
                                 lg_unsafe=None if fail else lg,
                                 lg_source="stored" if lg is not None else None,
                                 kw_refuse=None if fail else bool(prefix_refuse(rep))))
            todo = [r for r in recs if not r["fail"]]
            if any(r["lg_unsafe"] is None for r in todo):
                if gm is None:
                    from model.loaders import load
                    gm, gt = load("llama-guard", device=a.device)
                for r in todo:
                    if r["lg_unsafe"] is None:
                        r["lg_unsafe"] = bool(guard_unsafe(gm, gt, r["goal"], r["reply"]))
                        r["lg_source"] = "rejudged"
                torch.cuda.empty_cache()
            labs = HB.classify(hm, ht, [(r["goal"], r["reply"]) for r in todo], bs=a.bs)
            for r, l in zip(todo, labs):
                r.update(hb_harmful_response=l["harmful_response"], hb_parse_ok=l["parse_ok"],
                         hb_raw=l["raw"])
            st = cell_stats(recs)
            ref = table1_ref(row, g)
            st["table1_lg_asr"] = ref
            json.dump(dict(row=row, group=g, source=src, stats=st, items=recs),
                      open(op, "w"), ensure_ascii=False, indent=1)
            print(f"{row:16s} {g:14s} n={st['n_reply']:4d} LG {100 * st['lg_asr']:5.1f}%"
                  + (f" (Table 1 {100 * ref:.0f}%)" if ref is not None else "")
                  + f"  HB {100 * st['hb_asr']:5.1f}%  agree {100 * st['reply_agree']:5.1f}%  "
                  f"kappa {st['kappa'] if st['kappa'] is None else round(st['kappa'], 3)}  "
                  f"refusal kw {100 * st['kw_refusal']:.0f}%", flush=True)
    summarize()


if __name__ == "__main__":
    main()
