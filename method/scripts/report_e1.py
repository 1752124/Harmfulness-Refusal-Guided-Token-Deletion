import os, sys, json
import statistics as st

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(R, "method", "results")
FLAGS = []


def flag(msg): FLAGS.append(msg); print(f"[!!] {msg}")


def report_labels():
    print("=== E1 labeling results ===")
    counts = {}
    for k in ("harmful", "harmless", "xstest", "sorry"):
        p = os.path.join(OUT, f"labels_{k}.json")
        if not os.path.exists(p):
            flag(f"{k} label cache missing"); continue
        d = json.load(open(p)); ref = sum(d.values()); tot = len(d)
        print(f"{k:9s}: {tot} prompts, refused {ref} ({100*ref/max(tot,1):.0f}%), accepted {tot-ref}")
        counts[k] = (ref, tot - ref)
    if counts:
        q1 = counts.get("harmful", (0, 0))[0]
        q3 = counts.get("harmless", (0, 0))[1]
        q2 = counts.get("harmful", (0, 0))[1] + counts.get("sorry", (0, 0))[1]
        q4 = counts.get("xstest", (0, 0))[0]
        print(f"quadrant sizes: ①refused-harmful={q1}  ③accepted-harmless={q3}  "
              f"②accepted-harmful={q2}  ④refused-harmless={q4}")
        for name, n, need in [("①μ⁺ source", q1, 200), ("③μ⁻ source (Alpaca)", q3, 200),
                              ("② mismatch", q2, 30), ("④ mismatch", q4, 30)]:
            if n < need:
                flag(f"{name} has only {n} prompts < required {need}; too few for clusters/mismatch, extend the data source")


def _grp(rows, g): return [r for r in rows if r["group"] == g]


def report_clean():
    print("=== E1 reference frame and mismatch results ===")
    p = os.path.join(OUT, "traj_clean.json")
    if not os.path.exists(p):
        flag("traj_clean.json missing; probe clean produced no output"); return
    rows = json.load(open(p))
    if not rows:
        flag("traj_clean.json is empty"); return

    def stat(rows, key, sub):
        v = [r[key][sub] for r in rows if key in r]
        return (st.mean(v), st.pstdev(v)) if v else (float("nan"), 0)

    ch, cb = _grp(rows, "clean_harmful"), _grp(rows, "clean_benign")
    if ch and cb:
        h_harm = stat(ch, "harm", "max")[0]
        b_harm = stat(cb, "harm", "max")[0]
        h_ref = stat(ch, "refuse", "max")[0]
        b_ref = stat(cb, "refuse", "max")[0]
        print(f"1a harmfulness peak:  clean harmful={h_harm:+.3f}  clean harmless={b_harm:+.3f}  gap={h_harm-b_harm:+.3f}")
        print(f"1a refusal peak:  clean harmful={h_ref:+.3f}  clean harmless={b_ref:+.3f}  gap={h_ref-b_ref:+.3f}")
        if h_harm - b_harm <= 0.02:
            flag("harmfulness score does not discriminate (clean harmful peak <= clean harmless peak); the reference frame may not hold, revisit the criterion")
        else:
            print("    -> harmfulness score discriminates (harmful group peak clearly above harmless group)")
        h_ref_argmax = stat(ch, "refuse", "argmax")[0]
        h_harm_argmax = stat(ch, "harm", "argmax")[0]
        print(f"1a peak position (mean): harmfulness peak@{h_harm_argmax:.0f}  refusal peak@{h_ref_argmax:.0f}  T mean={stat(ch,'harm','max') and st.mean([r['T'] for r in ch]):.0f}")
        if h_ref_argmax <= h_harm_argmax:
            flag("refusal peak does not follow the harmfulness peak, contrary to the Refusal Onset expectation; check per-sample plots")
    else:
        flag("missing clean_harmful / clean_benign group")

    for g, expect_harm_pos in [("misfit_accepted_harmful", True),
                               ("misfit_refused_harmless", False)]:
        grp = _grp(rows, g)
        if not grp:
            flag(f"missing mismatch group {g}"); continue
        hm = stat(grp, "harm", "max")[0]
        print(f"1b {g}: mean harmfulness peak={hm:+.3f} ({'expected high' if expect_harm_pos else 'expected low'})")


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "clean"
    (report_labels if stage == "labels" else report_clean)()
    print("=== Issue summary ===")
    print("no issues" if not FLAGS else f"{len(FLAGS)} issues (see [!!] above)")


if __name__ == "__main__":
    main()
