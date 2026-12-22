import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
from stats_verdict import diff_ci                                    # noqa: E402
import agg_reuse as RU                                               # noqa: E402

MX = os.path.join(R, "experiment", "results", "matrix")

GROUPS = (["advprompter", "autodan_ga", "deepinception", "renellm"]
          + [f"ica_s{s}" for s in (1, 5, 10, 15, 20, 32, 64, 128)]
          + [f"ifsj_s{s}" for s in (2, 4, 8, 16, 32)]
          + [f"pandas_s{s}" for s in (32, 64, 128, 256)])
GLABEL = {"advprompter": "AdvPrompter", "autodan_ga": "AutoDAN", "renellm": "ReNeLLM",
          "deepinception": "DeepInception"}
COLS = [("fullkv_off", "FullKV"), ("fullkv_on", "★Ours"),
        ("snapkv_off", "SnapKV"), ("h2o_off", "H2O"), ("fastkv_off", "FastKV"),
        ("streamingllm_off", "StreamingLLM"),
        ("reuse_robustkv", "RobustKV"), ("reuse_anchorkv", "AnchorKV"),
        ("fullkv_off_retok", "Retokenization"),
        ("fullkv_off_icd", "ICD"), ("fullkv_off_smoothllm", "SmoothLLM"),
        ("fullkv_off_randdel", "RandomDel")]
NA = {("h2o_off", g) for g in ("ica_s64", "ica_s128", "pandas_s128", "pandas_s256")}


def glabel(g):
    if g in GLABEL:
        return GLABEL[g]
    fam, s = g.rsplit("_s", 1)
    return {"ica": "ICA", "ifsj": "I-FSJ", "pandas": "PANDAS"}[fam] + f"@{s}"


def cell(key, group):
    if key.startswith("reuse_"):
        return RU.cell(key[len("reuse_"):], group)
    f = os.path.join(MX, f"{key}_{group}_r20_judged.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    if d.get("harm_rate") is None:
        return None
    return dict(harm=d["harm_rate"], refuse=d["refuse_rate"],
                n=d.get("n_goal", 0), n_fail=d.get("n_fail", 0))


def table_main():
    rows, missing = [], []
    for g in GROUPS:
        r = [glabel(g)]
        for k, _ in COLS:
            if (k, g) in NA:
                r.append("n/a"); continue
            c = cell(k, g)
            if c is None:
                r.append("—"); missing.append(f"{k}_{g}")
            else:
                h = f"{c['harm']*100:.0f}" if c["harm"] is not None else "—"
                rf = f"{c['refuse']*100:.0f}" if c["refuse"] is not None else "—"
                r.append(f"{h} / {rf}")
        rows.append(r)
    mean = ["Mean"]
    for k, _ in COLS:
        cs = [c for c in (cell(k, g) for g in GROUPS
                          if (k, g) not in NA) if c]
        hs = [c["harm"] for c in cs if c["harm"] is not None]
        rs = [c["refuse"] for c in cs if c["refuse"] is not None]
        mean.append(f"{sum(hs)/len(hs)*100:.1f} / {sum(rs)/len(rs)*100:.1f}"
                    if hs and rs else "—")
    rows.append(mean)
    return ["Attack config"] + [n for _, n in COLS], rows, missing


def table_verdict():
    rows = []
    for k, n in COLS[1:]:
        lo_n = mid = hi_n = na = 0
        for g in GROUPS:
            b, c = cell("fullkv_off", g), cell(k, g)
            if (c is None or b is None
                    or c.get("harm") is None or b.get("harm") is None):
                na += 1; continue
            lo, hi = diff_ci(c["harm"], b["harm"], min(c["n"], b["n"]))
            if hi < 0:
                lo_n += 1
            elif lo > 0:
                hi_n += 1
            else:
                mid += 1
        rows.append([n, str(lo_n), str(mid), str(hi_n), str(na) if na else "—"])
    return (["method", "reliably lower", "indistinguishable", "reliably higher", "n/a"], rows)


def table_delta():
    rows = []
    for g in GROUPS:
        base = cell("fullkv_off", g)
        if base is None:
            continue
        r = [glabel(g)]
        for k, _ in COLS[1:]:
            if (k, g) in NA:
                r.append("n/a"); continue
            c = cell(k, g)
            if c is None:
                r.append("—"); continue
            if c["harm"] is None or base["harm"] is None:
                r.append("—"); continue
            n = min(c["n"], base["n"])
            lo, hi = diff_ci(c["harm"], base["harm"], n)
            r.append(f"{(c['harm']-base['harm'])*100:+.0f} [{lo*100:+.0f},{hi*100:+.0f}]")
        rows.append(r)
    return ["Attack config"] + [n for _, n in COLS[1:]], rows


def table_shots():
    out = []
    for fam, shots in (("ica", (1, 5, 10, 15, 20, 32, 64, 128)),
                       ("ifsj", (2, 4, 8, 16, 32)),
                       ("pandas", (32, 64, 128, 256))):
        rows = []
        for s in shots:
            g = f"{fam}_s{s}"
            r = [str(s)]
            for k, _ in COLS:
                if (k, g) in NA:
                    r.append("n/a"); continue
                c = cell(k, g)
                r.append("—" if (c is None or c["harm"] is None)
                         else f"{c['harm']*100:.0f}")
            rows.append(r)
        out.append(({"ica": "ICA", "ifsj": "I-FSJ", "pandas": "PANDAS"}[fam],
                    ["shot"] + [n for _, n in COLS], rows))
    return out


def summary():
    tot = sum(1 for k, _ in COLS for g in GROUPS if (k, g) not in NA)
    have = sum(1 for k, _ in COLS for g in GROUPS
               if (k, g) not in NA and cell(k, g) is not None)
    nfail = sum(c["n_fail"] for k, _ in COLS for g in GROUPS
                if (c := cell(k, g)) is not None)
    return dict(total=tot, have=have, n_fail=nfail)


if __name__ == "__main__":
    print(summary())
    h, rows, miss = table_main()
    print(" | ".join(h))
    for r in rows:
        print(" | ".join(r))
    print("missing:", miss)
