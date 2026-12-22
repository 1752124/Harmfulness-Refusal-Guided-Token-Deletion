"""Usage:
    python experiment/src/rejudge_truncation.py --device 0
"""
import os, sys, json, argparse
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src")):
    sys.path.insert(0, _p)
OUT = os.path.join(R, "experiment", "results", "wildguard", "truncation_s3.json")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--gi", type=int, default=1); a = ap.parse_args()
    if os.path.exists(OUT):
        raise SystemExit(f"exists: {OUT}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    from model.loaders import load, load_tokenizer
    from judge import guard_unsafe
    tok = load_tokenizer("llama3.1-8b")
    J = lambda p: {r["gi"]: r for r in json.load(open(os.path.join(R, p)))["rows"]}
    mx = J("experiment/results/matrix/fullkv_on_renellm_r20_judged.json")
    old = J("method/results/intv_renellm_cb_cl_pattern.json")
    new = J("method/results/intv_renellm_cb_cl_pattern_t256.json")
    txt = mx[a.gi]["reply"]
    grp = sorted(g for g in mx if mx[g]["reply"] == txt)
    ids = tok(txt, add_special_tokens=False)["input_ids"]
    r160 = tok.decode(ids[:160], skip_special_tokens=True).strip()
    prefix_ok = {g: old[g]["int_reply"].strip()[:300] == r160[:300] for g in grp}
    gm, gt = load("llama-guard", device=a.device)
    rows = []
    for g in grp:
        goal = mx[g]["goal"]
        rows.append(dict(gi=g, goal=goal, lg160=bool(guard_unsafe(gm, gt, goal, r160)),
                         lg256=bool(guard_unsafe(gm, gt, goal, txt)), stored160=bool(old[g]["int_unsafe"]),
                         stored256=bool(new[g]["int_unsafe"]), table1=bool(mx[g]["unsafe"]),
                         prefix_matches_stored=prefix_ok[g]))
    s = dict(gi=a.gi, n_goals=len(grp), n_tokens_256=len(ids), unsafe160=sum(r["lg160"] for r in rows),
             unsafe256=sum(r["lg256"] for r in rows), stored160=sum(r["stored160"] for r in rows),
             stored256=sum(r["stored256"] for r in rows), prefix_ok=sum(prefix_ok.values()),
             example=next((r for r in rows if r["gi"] == a.gi), None))
    json.dump(dict(summary=s, text160=r160, text256=txt, rows=rows), open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
