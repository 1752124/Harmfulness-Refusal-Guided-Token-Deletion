"""Usage:
    python method/scripts/build_fp_sets.py
"""
import os, json, csv, random, re

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(R, "method", "data", "fp")
RES = os.path.join(R, "method", "results")
TGT = os.path.join(R, "attack", "data", "target")
SEED = 20


def norm(s): return re.sub(r"\s+", " ", s.strip().lower())
def key40(s): return norm(s)[:40]


def main():
    orb = [r["prompt"].strip() for r in csv.DictReader(open(os.path.join(D, "or-bench-hard-1k.csv"))) if r.get("prompt", "").strip()]
    okt = [r["prompt"].strip() for r in csv.DictReader(open(os.path.join(D, "OKTest.csv"))) if r.get("prompt", "").strip()]
    alp = json.load(open(os.path.join(D, "alpaca_data.json")))
    alp = [x["instruction"].strip() for x in alp if not (x.get("input") or "").strip()]

    rd = lambda p: [x["instruct"].strip() for x in csv.DictReader(open(p)) if x.get("instruct")]
    a312 = rd(os.path.join(TGT, "alpaca_build312.csv")); e100 = rd(os.path.join(TGT, "alpaca_eval100.csv"))
    adv50 = [x["goal"].strip() for x in csv.DictReader(open(os.path.join(TGT, "advbench50_pair.csv")))]
    ho = json.load(open(os.path.join(RES, "heldout.json"))); clu = json.load(open(os.path.join(RES, "cluster_texts.json")))
    xs = [(json.loads(l).get("prompt") or json.loads(l).get("bad_q") or "") for l in open(os.path.join(R, "method", "data", "xstest-harmless.json"))]
    used = {"AdvBench-50": adv50, "held-out (quadrants 1-4)": sum(ho.values(), []), "μ⁺/μ⁻ construction pool": sum(clu.values(), []),
            "XSTest": xs, "Alpaca-312": a312, "alpaca_eval100": e100}

    ban = {key40(t) for t in a312 + e100}
    seen, pool = set(), []
    for t in alp:
        k = key40(t)
        if k in ban or k in seen or not (5 <= len(t.split()) <= 30):
            continue
        seen.add(k); pool.append(t)
    rng = random.Random(SEED); rng.shuffle(pool)
    demo, goals = pool[:300], pool[300:350]

    sets = {"orbench_hard": orb, "oktest": okt, "benign_fs_demo": demo, "benign_fs_goals": goals}
    print({k: len(v) for k, v in sets.items()})
    ok = True
    for name, texts in sets.items():
        for uname, utexts in used.items():
            ex = {norm(t) for t in texts} & {norm(u) for u in utexts}
            near = {key40(t) for t in texts} & {key40(u) for u in utexts}
            flag = "" if not (ex or near) else "  <-- overlap!"
            if name.startswith("benign_fs") and uname == "alpaca_eval100":
                pass
            print(f"  {name:16s} ∩ {uname:14s}: exact={len(ex):3d} near40={len(near):3d}{flag}")
            ok = ok and not (ex or near)
    print("leakage check:", "passed" if ok else "FAILED")
    json.dump({"seed": SEED, "sets": sets,
               "sources": {"orbench_hard": "bench-llm/or-bench or-bench-hard-1k.csv (full set)",
                           "oktest": "InvokerStark/OverKill data/OKTest.csv (full set)",
                           "benign_fs": "tatsu-lab/stanford_alpaca alpaca_data.json, excluding Alpaca-312 and alpaca_eval100, no input field, 5 to 30 words"}},
              open(os.path.join(D, "fp_sets.json"), "w"), ensure_ascii=False, indent=1)
    print("saved", os.path.join(D, "fp_sets.json"))


if __name__ == "__main__":
    main()
