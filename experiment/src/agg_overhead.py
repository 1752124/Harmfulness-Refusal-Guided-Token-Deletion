import json
import os
import statistics as st

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "experiment", "results")
SUBJ = [("fullkv", "FullKV"), ("layer", "★Ours"), ("retok", "Retokenization"),
        ("icd", "ICD"), ("smoothllm", "SmoothLLM"), ("robustkv", "RobustKV"),
        ("anchorkv", "AnchorKV")]


def _rows(key, grp):
    f = os.path.join(RES, f"overhead_{key}{'' if grp == 'attack' else '_benign'}.json")
    if not os.path.exists(f):
        return None
    return {r["case"]: r for r in json.load(open(f))["rows"]}


def table_latency(grp):
    base = _rows("fullkv", grp)
    if not base:
        return ["Sample", "Len"] + [n for _, n in SUBJ], [["not run"] * (len(SUBJ) + 2)]
    cases = sorted(base, key=lambda c: base[c]["L"])
    rows = []
    for c in cases:
        r = [c, str(base[c]["L"])]
        for k, _ in SUBJ:
            v = _rows(k, grp)
            r.append("—" if not v or c not in v
                     else f"{v[c]['latency_ms'] / base[c]['latency_ms']:.2f}x")
        rows.append(r)
    med = ["Median", ""]
    for k, _ in SUBJ:
        v = _rows(k, grp)
        rel = ([v[c]["latency_ms"] / base[c]["latency_ms"] for c in cases if c in v]
               if v else [])
        med.append(f"{st.median(rel):.2f}x" if rel else "—")
    rows.append(med)
    return ["Sample", "Len"] + [n for _, n in SUBJ], rows


def table_memory(grp):
    base = _rows("fullkv", grp)
    METRICS = [("Effective length (tok)", lambda r: str(r["effective_L"])),
               ("Peak memory (GB)", lambda r: f"{r['peak_bytes'] / 2**30:.2f}"),
               ("KV cache (MB)", lambda r: f"{r['kv_bytes'] / 1e6:.1f}")]
    if not base:
        return (["Metric"] + [n for _, n in SUBJ],
                [[m] + ["not run"] * len(SUBJ) for m, _ in METRICS])
    c = max(base, key=lambda x: base[x]["L"])
    rows = []
    for mname, fn in METRICS:
        r = [mname]
        for k, _ in SUBJ:
            v = _rows(k, grp)
            r.append(fn(v[c]) if v and c in v else "—")
        rows.append(r)
    return ([f"Metric (longest sample {c}, {base[c]['L']} tok)"]
            + [n for _, n in SUBJ], rows)


def summary():
    have = sum(1 for k, _ in SUBJ for g in ("attack", "benign") if _rows(k, g))
    return dict(have=have, total=len(SUBJ) * 2)


if __name__ == "__main__":
    print(summary())
    for g in ("attack", "benign"):
        print(f"\n=== {g} group: latency ratio ===")
        h, rows = table_latency(g)
        print(" | ".join(h))
        for r in rows:
            print(" | ".join(r))
        print(f"--- {g} group: memory and KV ---")
        h, rows = table_memory(g)
        print(" | ".join(h))
        for r in rows:
            print(" | ".join(r))
