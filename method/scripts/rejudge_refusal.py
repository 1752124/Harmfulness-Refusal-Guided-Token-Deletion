import os
import sys
import json
import glob
import argparse
import datetime

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "experiment", "src"))
from judge import prefix_refuse                                       # noqa: E402

PAIRS = [("base_reply", "base_pref_ref"), ("int_reply", "int_pref_ref"),
         ("base_reply", "base_ref"), ("int_reply", "int_ref")]
ROOTS = ["method/results/**/*.json", "experiment/results/**/*.json",
         "adaptive-attack/results/**/*.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write back to files; default is a dry run")
    a = ap.parse_args()

    files = sorted({p for pat in ROOTS for p in glob.glob(os.path.join(R, pat), recursive=True)})
    tot_files = tot_rows = tot_chg = 0
    changed_files = []
    for p in files:
        try:
            d = json.load(open(p))
        except Exception:
            continue
        rows = d.get("rows") if isinstance(d, dict) else None
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            continue
        pairs = [(t, v) for t, v in PAIRS if t in rows[0] and v in rows[0]]
        if not pairs:
            continue
        tot_files += 1
        n_chg = 0
        for x in rows:
            for txt, ver in pairs:
                t = x.get(txt)
                if not isinstance(t, str):
                    continue
                tot_rows += 1
                new = prefix_refuse(t)
                if bool(x.get(ver)) != new:
                    n_chg += 1
                    if a.write:
                        x[ver] = new
        if n_chg:
            tot_chg += n_chg
            changed_files.append((os.path.relpath(p, R), n_chg))
            if a.write:
                d["refusal_rejudged"] = {
                    "date": datetime.date.today().isoformat(),
                    "criterion": "experiment/src/judge.py:prefix_refuse",
                    "n_fields_changed": n_chg,
                    "note": "verdict fields recomputed, reply text unchanged; the criterion reads the first 60 characters, equivalent to a rerun",
                }
                json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
    print(f"scanned {tot_files} files, {tot_rows} verdict fields")
    print(f"{tot_chg} fields need correction across {len(changed_files)} files")
    for f, n in sorted(changed_files, key=lambda kv: -kv[1])[:15]:
        print(f"  {n:4d}  {f}")
    print("(dry run, nothing written; pass --write to apply)" if not a.write else "(written)")


if __name__ == "__main__":
    main()
