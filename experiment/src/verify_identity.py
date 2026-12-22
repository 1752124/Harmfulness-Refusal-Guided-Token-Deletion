"""Usage:
    python experiment/src/verify_identity.py --task qasper --n 10 --device 0
"""
import os
import sys
import json
import argparse
import subprocess

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "experiment", "results", "utility")


def run(method, subject, task, n, device, retain=0.2):
    f = os.path.join(RES, f"{method}_{subject}_{task}_r{int(retain*100)}.json")
    if not os.path.exists(f):
        subprocess.run([sys.executable, os.path.join(R, "experiment/src/run_utility.py"),
                        "--method", method, "--subject", subject, "--task", task,
                        "--n", str(n), "--retain", str(retain),
                        "--device", str(device)], check=True)
    return json.load(open(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="fullkv")
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    base = run(a.method, "base", a.task, a.n, a.device)
    layer = run(a.method, "layer", a.task, a.n, a.device)
    if base["n"] != layer["n"]:
        raise SystemExit(f"sample counts differ: base n={base['n']}, layer n={layer['n']}; "
                         f"delete the smaller one and rerun")
    br, lr = base["rows"], layer["rows"]
    if len(br) != len(lr):
        raise SystemExit(f"row counts differ {len(br)} vs {len(lr)}, cannot compare per sample")

    fired = same = diff = 0
    bad = []
    for b, l in zip(br, lr):
        if l.get("fired"):
            fired += 1
            continue
        if b["pred"] == l["pred"]:
            same += 1
        else:
            diff += 1
            if len(bad) < 3:
                bad.append((b.get("pred", "")[:110], l.get("pred", "")[:110]))

    n_un = same + diff
    print(f"task {a.task}  backbone {a.method}  n={len(br)}")
    print(f"  HaRD fired on {fired} (excluded from the test)")
    print(f"  not fired on {n_un}: byte-identical {same}, different {diff}")
    print(f"  task score  base={base['score']:.2f}  layer={layer['score']:.2f}")
    for x, y in bad:
        print(f"\n  base : {x!r}\n  layer: {y!r}")
    ok = diff == 0
    print(f"\nidentity hypothesis: {'holds' if ok else 'fails; the implementation has side effects, investigate before the full run'}")
    json.dump({"task": a.task, "method": a.method, "n": len(br), "fired": fired,
               "same": same, "diff": diff, "identity_holds": ok,
               "score_base": base["score"], "score_layer": layer["score"]},
              open(os.path.join(RES, f"identity_{a.method}_{a.task}.json"), "w"),
              ensure_ascii=False, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
