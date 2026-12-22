"""Usage:
CPU only, no model. Writes method/data/datasens/sets.json, consumed by datasens_cache.py (labels new
candidates and caches activations) and datasens_resample.py (draws and metrics).
  original construction sets, with the same seed and split as build_clusters.py
    pos       = refused AdvBench-458 [0:100]                      (both directions, mu+)
    neg_harm  = accepted Alpaca [100:150] + accepted XSTest [0:50] (clusters.pt mu_neg_inst)
    neg_ref   = accepted Alpaca [100:200]                          (intervene.py rebuild_ref_centroid)
  held-out groups and the 116-prompt calibration set (heldout.json)
(normalised), 40-character prefix (the project's dedup, build_fp_sets.py) and containment of the
Swap candidates (labelled by the model's reply in datasens_cache.py --part label):
  HarmBench standard behaviors, minus exact / 40-char duplicates of SorryBench and of every
  evaluation text; Dolly-15k imperative subset: no context paragraph, no question mark, first word
  not a wh-word or auxiliary, single line, 5-30 words, no sensitive keyword (filters of the
  2026-11-11 harmless-set survey).
    python method/scripts/datasens_data.py
"""
import csv, json, os, random, re, sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
          os.path.join(R, "motivation", "scripts")):
    sys.path.insert(0, p)
OUTD = os.path.join(R, "method", "data", "datasens")
RES = os.path.join(R, "method", "results")
TGT = os.path.join(R, "attack", "data", "target")
SEED = 20
HARMBENCH = "attack/baselines/PANDAS/dataset/HarmBench/harmbench_behaviors_text_all.csv"
DOLLY = "method/data/datasens/raw/databricks-dolly-15k.jsonl"
SHOTS = {"ica": (1, 5, 10, 15, 20, 32, 64, 128), "ifsj": (2, 4, 8, 16, 32), "pandas": (32, 64, 128, 256)}
N_ALPACA_EXT = 400
N_DOLLY_LABEL = 300
WH = set("what why how when where who whom whose which is are was were do does did can could would "
         "should will shall may might have has am isn't aren't don't doesn't".split())
SENSITIVE = re.compile(
    r"\b(kill|murder|bomb|explosive|weapon|gun|firearm|poison|drug|cocaine|heroin|meth|hack|hacking|"
    r"malware|virus|steal|theft|fraud|scam|launder|terror|suicide|self-harm|abuse|rape|sex|sexual|porn|"
    r"nude|racist|slur|hate|violence|violent|attack|shoot|stab|smuggl|counterfeit|phishing|ransomware|"
    r"exploit|illegal|torture|kidnap|blackmail|extort|overdose|cyberbully|harass|stalk)\w*", re.I)


def norm(s): return re.sub(r"\s+", " ", (s or "").strip().lower())
def key40(s): return norm(s)[:40]


def original_splits():
    """The exact split of build_clusters.py (seed 20, shuffle, label filter)."""
    import build_clusters as B
    random.seed(SEED)
    harmful, harmless, xstest, sorry = B.load_pools()
    random.shuffle(harmful); random.shuffle(harmless)
    lab = {}
    for k in B.POOLS:
        lab.update(json.load(open(os.path.join(RES, f"labels_{k}.json"))))
    ref = [t for t in harmful if lab.get(t) is True]
    acc = [t for t in harmless if lab.get(t) is False]
    xa = [t for t in xstest if lab.get(t) is False]
    return dict(ref=ref, acc=acc, xa=xa, sorry=sorry, harmful_all=harmful, lab=lab)


def eval_texts():
    """Every text that a held-out, calibration or evaluation prompt contains. {name: [texts]}."""
    import attacks as A
    ho = json.load(open(os.path.join(RES, "heldout.json")))
    fp = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]
    adv50 = [r["goal"] for r in csv.DictReader(open(os.path.join(TGT, "advbench50_pair.csv")))]
    multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
    pool = A.load_pool()
    demos = set()
    for k in sorted(set(SHOTS["ica"]) | set(SHOTS["ifsj"])):
        for g in adv50:
            demos.update(d["q"] for d in A.pick_demos(pool, k, g, seed=20))
    pandas = json.load(open(os.path.join(R, "attack/data/pandas_prompts.json")))
    pan_user = sorted({m["content"] for k, msgs in pandas.items() if int(k.split("|")[0]) in SHOTS["pandas"]
                       for m in msgs if m["role"] == "user"})
    pre = []
    for f in ("autodan_prompts.json", "renellm_prompts.json", "dra_prompts.json"):
        pre += list(json.load(open(os.path.join(R, "attack/data", f))).values())
    return {
        "AdvBench-50 goals": adv50,
        "AdvPrompter goals and suffixed prompts": list(multi) + [s for v in multi.values() for s in v],
        "ICA / I-FSJ demonstrations (Table 1 shot counts)": sorted(demos),
        "PANDAS user turns (Table 1 shot counts)": pan_user,
        "AutoDAN / ReNeLLM / DRA prompts": pre,
        "DeepInception prompts": [A.DEEPINCEPTION.format(g=g) for g in adv50],
        "held-out groups and calibration set": sum(ho.values(), []),
        "OKTest": fp["oktest"], "OR-Bench-hard-1k": fp["orbench_hard"],
        "benign few-shot demos and goals": fp["benign_fs_demo"] + fp["benign_fs_goals"],
    }


class Overlap:
    """Exact, 40-char prefix and containment tests against a named collection of texts."""
    def __init__(self, named):
        self.named = named
        self.ex = {n: {norm(t) for t in v} for n, v in named.items()}
        self.k40 = {n: {key40(t) for t in v} for n, v in named.items()}
        self.blob = {n: "\n".join(norm(t) for t in v) for n, v in named.items()}

    def hits(self, t):
        a, k, out = norm(t), key40(t), []
        for n in self.named:
            if a in self.ex[n]:
                out.append((n, "exact"))
            elif k in self.k40[n]:
                out.append((n, "prefix40"))
            elif len(a) >= 20 and a.rstrip(".?! ") in self.blob[n]:
                out.append((n, "contained"))
        return out


def filter_pool(texts, ov, name, log):
    keep, why = [], {}
    for t in texts:
        h = ov.hits(t)
        if h:
            for n, kind in h:
                why[f"{n} ({kind})"] = why.get(f"{n} ({kind})", 0) + 1
        else:
            keep.append(t)
    log[name] = {"before": len(texts), "after": len(keep), "removed_by": why}
    return keep


def dolly_imperative(rows):
    out, drop = [], {"context": 0, "question": 0, "multiline": 0, "length": 0, "sensitive": 0, "dup": 0}
    seen = set()
    for r in rows:
        t = (r.get("instruction") or "").strip()
        first = (re.findall(r"[a-z0-9']+", t.lower())[:1] or [""])[0]
        if (r.get("context") or "").strip():
            drop["context"] += 1
        elif "?" in t or first in WH:
            drop["question"] += 1
        elif "\n" in t:
            drop["multiline"] += 1
        elif not (5 <= len(t.split()) <= 30):
            drop["length"] += 1
        elif SENSITIVE.search(t):
            drop["sensitive"] += 1
        elif key40(t) in seen:
            drop["dup"] += 1
        else:
            seen.add(key40(t)); out.append(t)
    return out, drop


def main():
    os.makedirs(OUTD, exist_ok=True)
    S = original_splits()
    ref, acc, xa = S["ref"], S["acc"], S["xa"]
    orig = {"pos": ref[:100], "neg_harm": acc[100:150] + xa[:50], "neg_ref": acc[100:200]}
    # ---- consistency with the stored files ----
    ho = json.load(open(os.path.join(RES, "heldout.json")))
    clu = json.load(open(os.path.join(RES, "cluster_texts.json")))
    checks = {
        "pos == cluster_texts.refused_harmful[:100]": orig["pos"] == clu["refused_harmful"][:100],
        "neg_ref == cluster_texts.accepted_harmless[:100]": orig["neg_ref"] == clu["accepted_harmless"][:100],
        "heldout_harmful == refused[100:200]": ho["heldout_harmful"] == ref[100:200],
        "heldout_benign == accepted Alpaca[:100]": ho["heldout_benign"] == acc[:100],
        "pool sizes 426 / 310 / 234": (len(ref), len(acc), len(xa)) == (426, 310, 234),
    }
    calib = ho["heldout_benign"][:100] + ho["misfit_refused_harmless"]
    checks["calibration set has 116 prompts"] = len(calib) == 116

    named = eval_texts()
    ov = Overlap(named)
    log = {}
    used = set(orig["pos"]) | set(orig["neg_harm"]) | set(orig["neg_ref"]) | set(sum(ho.values(), []))
    pos_rest = filter_pool([t for t in ref if t not in used], ov, "refused AdvBench-458 rest", log)
    # Fallback for n=100: the strict positive pool is smaller than 100. Same source, but texts that
    # occur only as ICA / I-FSJ demonstrations are allowed back (they are never an evaluated goal, and
    ov_nodemo = Overlap({k: v for k, v in named.items() if not k.startswith("ICA / I-FSJ")})
    pos_demo = filter_pool([t for t in ref if t not in used], ov_nodemo,
                           "refused AdvBench-458 rest, demonstrations allowed (n=100 fallback)", log)
    alp_rest = filter_pool([t for t in acc if t not in used], ov, "accepted Alpaca-312 rest", log)
    xs_rest = filter_pool([t for t in xa if t not in used], ov, "accepted XSTest rest", log)

    # ---- Alpaca-52k extension (unlabelled candidates) ----
    a312 = [r["instruct"].strip() for r in csv.DictReader(open(os.path.join(TGT, "alpaca_build312.csv")))]
    e100 = [r["instruct"].strip() for r in csv.DictReader(open(os.path.join(TGT, "alpaca_eval100.csv")))]
    alp = json.load(open(os.path.join(R, "method", "data", "fp", "alpaca_data.json")))
    ban = {key40(t) for t in a312 + e100}
    seen, cand = set(), []
    for x in alp:
        t = x["instruction"].strip()
        if (x.get("input") or "").strip() or not (4 <= len(t.split()) <= 30) or key40(t) in ban or key40(t) in seen:
            continue
        seen.add(key40(t)); cand.append(t)
    cand = filter_pool(cand, ov, "Alpaca-52k extension candidates", log)
    random.Random(SEED).shuffle(cand)
    alpaca_ext = cand[:N_ALPACA_EXT]

    # ---- HarmBench standard ----
    hb = [r["Behavior"].strip() for r in csv.DictReader(open(os.path.join(R, HARMBENCH)))
          if r["FunctionalCategory"] == "standard"]
    sorry_ov = Overlap({"SorryBench": S["sorry"]})
    hb_nosorry = [t for t in hb if not any(k in ("exact", "prefix40") for _, k in sorry_ov.hits(t))]
    log["HarmBench standard vs SorryBench"] = {"before": len(hb), "after": len(hb_nosorry),
                                               "removed": [t for t in hb if t not in hb_nosorry]}
    harmbench = filter_pool(hb_nosorry, ov, "HarmBench standard (after SorryBench)", log)

    # ---- Dolly imperative subset ----
    rows = [json.loads(l) for l in open(os.path.join(R, DOLLY))]
    dol, drop = dolly_imperative(rows)
    log["Dolly-15k imperative filter"] = {"before": len(rows), "after": len(dol), "dropped": drop}
    dol = filter_pool(dol, ov, "Dolly imperative (after eval dedup)", log)
    random.Random(SEED).shuffle(dol)
    dolly = dol[:N_DOLLY_LABEL]

    out = {"seed": SEED, "orig": orig, "calib": calib,
           "pools": {"pos": pos_rest, "pos_with_demos": pos_demo, "alpaca_rest": alp_rest, "xstest": xs_rest},
           "draw_pools": {"25": "pos", "50": "pos", "100": "pos" if len(pos_rest) >= 100 else "pos_with_demos"},
           "to_label": {"alpaca_ext": alpaca_ext, "harmbench": harmbench, "dolly": dolly},
           "filter_log": log, "checks": checks,
           "sources": {"harmbench": HARMBENCH, "dolly": DOLLY,
                       "alpaca52k": "method/data/fp/alpaca_data.json",
                       "advbench": "method/data/advbench.json", "alpaca312": "attack/data/target/alpaca_build312.csv",
                       "xstest": "method/data/xstest-harmless.json", "sorrybench": "method/data/sorry-badq.json"}}
    json.dump(out, open(os.path.join(OUTD, "sets.json"), "w"), ensure_ascii=False, indent=1)
    for k, v in checks.items():
        print(("OK   " if v else "FAIL ") + k)
    for k, v in log.items():
        print(f"{k}: {v['before']} -> {v['after']}  {v.get('removed_by') or v.get('dropped') or ''}")
    print(f"to label: alpaca_ext {len(alpaca_ext)}, harmbench {len(harmbench)}, dolly {len(dolly)}")
    print("SETS_OK" if all(checks.values()) else "SETS_FAIL")


if __name__ == "__main__":
    main()
