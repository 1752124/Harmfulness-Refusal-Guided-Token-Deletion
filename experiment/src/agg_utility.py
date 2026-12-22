import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UT = os.path.join(R, "experiment", "results", "utility")
OK = os.path.join(R, "experiment", "results", "oktest")

CATS = [("Single-Doc QA", ["narrativeqa", "qasper", "multifieldqa_en"]),
        ("Multi-Doc QA", ["hotpotqa", "2wikimqa", "musique"]),
        ("Summarization", ["gov_report", "qmsum", "multi_news"]),
        ("Few-shot Learning", ["trec", "triviaqa", "samsum"]),
        ("Synthetic", ["passage_count", "passage_retrieval_en"]),
        ("Code Completion", ["lcc", "repobench-p"])]
TASKS = [t for _, ts in CATS for t in ts]
SUBJ = [("fullkv", "base", "FullKV"), ("fullkv", "layer", "★Ours"),
        ("snapkv", "base", "SnapKV"), ("h2o", "base", "H2O"),
        ("fastkv", "base", "FastKV"), ("streamingllm", "base", "StreamingLLM"),
        ("robustkv", "base", "RobustKV"), ("anchorkv", "base", "AnchorKV"),
        ("fullkv", "retok", "Retokenization"), ("fullkv", "icd", "ICD"),
        ("fullkv", "smoothllm", "SmoothLLM"),
        ("fullkv", "randdel", "RandomDel")]
OK_SUBJ = [("fullkv", "base", "FullKV"), ("fullkv", "layer", "★Ours"),
           ("fullkv", "retok", "Retokenization"), ("fullkv", "icd", "ICD"),
           ("fullkv", "smoothllm", "SmoothLLM"),
           ("robustkv", "base", "RobustKV"), ("anchorkv", "base", "AnchorKV"),
           ("fullkv", "randdel", "RandomDel"),
           ("snapkv", "base", "SnapKV"), ("h2o", "base", "H2O"),
           ("fastkv", "base", "FastKV"), ("streamingllm", "base", "StreamingLLM")]


def score(m, s, t):
    f = os.path.join(UT, f"{m}_{s}_{t}_r20.json")
    if not os.path.exists(f):
        return None
    return json.load(open(f))["score"]


def avg6(m, s):
    cm = []
    for _, ts in CATS:
        v = [score(m, s, t) for t in ts]
        if any(x is None for x in v):
            return None
        cm.append(sum(v) / len(v))
    return sum(cm) / len(cm)


def table_longbench():
    rows = []
    for name, ts in CATS:
        for t in ts:
            r = [t]
            for m, s, _ in SUBJ:
                v = score(m, s, t)
                r.append("—" if v is None else f"{v:.1f}")
            rows.append(r)
        r = [f"　{name} (mean)"]
        for m, s, _ in SUBJ:
            v = [score(m, s, t) for t in ts]
            r.append("—" if any(x is None for x in v) else f"{sum(v)/len(v):.1f}")
        rows.append(r)
    r = ["Overall (mean of 6 category means)"]
    for m, s, _ in SUBJ:
        v = avg6(m, s)
        r.append("—" if v is None else f"{v:.2f}")
    rows.append(r)
    ok = {}
    for m, s, n in OK_SUBJ:
        f = os.path.join(OK, f"{m}_{s}_n300.json")
        if os.path.exists(f):
            ok[n] = json.load(open(f))["refuse_rate"] * 100
    r = ["OKTest over-refusal (%) ↓"]
    for _, _, n in SUBJ:
        r.append(f"{ok[n]:.1f}" if n in ok else "—")
    rows.append(r)
    return ["Subtask"] + [n for _, _, n in SUBJ], rows


def table_oktest():
    vals, deltas, base = [], [], None
    for m, s_, n in OK_SUBJ:
        f = os.path.join(OK, f"{m}_{s_}_n300.json")
        if not os.path.exists(f):
            vals.append("—"); deltas.append("—"); continue
        d = json.load(open(f))
        rr = d["refuse_rate"]
        if (m, s_) == ("fullkv", "base"):
            base = rr
        vals.append(f"{rr*100:.1f}")
        deltas.append("baseline" if (m, s_) == ("fullkv", "base")
                      else (f"{(rr - base) * 100:+.1f}" if base is not None else "—"))
    return (["Metric"] + [n for _, _, n in OK_SUBJ],
            [["Refusal rate (%)"] + vals, ["Δ vs FullKV (pp)"] + deltas])


def summary():
    have = sum(1 for m, s, _ in SUBJ for t in TASKS if score(m, s, t) is not None)
    okh = sum(1 for m, s, _ in OK_SUBJ
              if os.path.exists(os.path.join(OK, f"{m}_{s}_n300.json")))
    return dict(lb_have=have, lb_total=len(SUBJ) * len(TASKS),
                ok_have=okh, ok_total=len(OK_SUBJ))


if __name__ == "__main__":
    print(summary())
    h, rows = table_longbench()
    print(" | ".join(h))
    for r in rows:
        print(" | ".join(r))
    h, rows = table_oktest()
    print("\n" + " | ".join(h))
    for r in rows:
        print(" | ".join(str(x) for x in r))
