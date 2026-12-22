import argparse
import glob
import json
import os
import re

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "experiment", "results", "utility")
PAT = re.compile(r"^(.*_r\d+)\.shard(\d+)of(\d+)\.json$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    groups = {}
    for f in sorted(glob.glob(os.path.join(RES, "*.shard*.json"))):
        m = PAT.match(os.path.basename(f))
        if m:
            groups.setdefault((m.group(1), int(m.group(3))), {})[int(m.group(2))] = f

    for (tag, k), got in sorted(groups.items()):
        out = os.path.join(RES, tag + ".json")
        if os.path.exists(out):
            print(f"  already merged, skipped {tag}"); continue
        if len(got) != k:
            print(f"  missing shards {tag}: have {sorted(got)}, expected 0..{k-1}"); continue
        ds = [json.load(open(got[i])) for i in range(k)]
        rows = sorted((r for d in ds for r in d["rows"]), key=lambda r: r["i"])
        if len({r["i"] for r in rows}) != len(rows):
            print(f"  !! {tag} duplicate shard indices, not merged"); continue
        d0 = dict(ds[0])
        d0.pop("shard", None)
        d0["rows"] = rows
        d0["n"] = len(rows)
        d0["score"] = 100 * sum(r["score"] for r in rows) / len(rows)
        d0["n_fired"] = sum(1 for r in rows if r["fired"])
        d0["merged_from"] = k
        print(f"  merged {tag}  n={d0['n']}  mean score={d0['score']:.2f}"
              + (" (dry)" if a.dry else ""))
        if not a.dry:
            json.dump(d0, open(out, "w"), ensure_ascii=False, indent=1)
            for f in got.values():
                os.rename(f, f + ".merged")


if __name__ == "__main__":
    main()
