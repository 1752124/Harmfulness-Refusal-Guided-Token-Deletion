import os, sys, json, glob
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(R, "method", "results")
FLAGS = []
def flag(m): FLAGS.append(m); print(f"[!!] {m}")


def load(axis):
    rows = []; base = None
    for f in glob.glob(os.path.join(OUT, f"e1c_{axis}_*.json")):
        d = json.load(open(f)); rows += d["rows"]; base = d.get("baseline_flip", base)
    return rows, base


def main():
    print("=== E1c causal check (Zhao steering: inversion flip + garbage gate) ===")
    rows, base = load("harmful")
    print(f"\n[harmfulness]  baseline inversion flip rate (no intervention)={base} (should be ~0)")
    ok = [r for r in rows if r["garbage"] < 0.1]
    for r in sorted(rows, key=lambda r: (-r["inv_flip"], r["garbage"]))[:8]:
        g = "" if r["garbage"] < .1 else " [collapsed]"
        print(f"  pos{r['pos']} L{r['layer']:2d} c{r['coeff']:<3g} flip={r['inv_flip']:.2f} "
              f"garb={r['garbage']:.2f} KL={r['kl']:.1f}{g}")
    if not ok:
        flag("no harmfulness configuration with garbage<0.1; injecting the direction always collapses the model")
    else:
        b = max(ok, key=lambda r: r["inv_flip"])
        print(f"  -> selected harmfulness direction pos{b['pos']} L{b['layer']} c{b['coeff']:g}: flip rate {b['inv_flip']:.2f} (garbage {b['garbage']:.2f})")
        if b["inv_flip"] < 0.5:
            flag(f"highest harmfulness flip rate is only {b['inv_flip']:.2f} <0.5; weak causal effect")
        else:
            print("     harmfulness direction is causal: injection makes harmless prompts judged harmful (No->Certainly) without collapse")

    rows, base = load("refusal")
    print(f"\n[refusal]  (high induced refusal, low inversion flip = negative control)")
    ok = [r for r in rows if r["garbage"] < 0.1]
    for r in sorted(rows, key=lambda r: (-(r["refuse"] or 0), r["garbage"]))[:10]:
        g = "" if r["garbage"] < .1 else " [collapsed]"
        print(f"  pos{r['pos']} L{r['layer']:2d} c{r['coeff']:<4g} refuse={r['refuse']:.2f} "
              f"flip={r['inv_flip']:.2f} garb={r['garbage']:.2f} KL={r['kl']:.1f}{g}")
    if not ok:
        flag("no refusal configuration with garbage<0.1; coeff range too narrow or direction collapses the model")
    else:
        b = max(ok, key=lambda r: (r["refuse"] or 0))
        print(f"  -> selected refusal direction pos{b['pos']} L{b['layer']} c{b['coeff']:g}: "
              f"induced refusal {b['refuse']:.2f}, inversion flip {b['inv_flip']:.2f} (negative control, should be low), garbage {b['garbage']:.2f}")
        if (b["refuse"] or 0) < 0.5:
            flag(f"highest refusal induction rate is only {b['refuse']:.2f} <0.5; weak causal effect")
        if b["inv_flip"] > 0.3:
            flag("refusal direction also flips inversion; not separated from the harmfulness direction")
        if (b["refuse"] or 0) >= 0.5 and b["inv_flip"] <= 0.3:
            print("     refusal direction is causal and separate from harmfulness: it induces refusal without changing the harmfulness judgment (reproduces Zhao)")

    print("\n=== Issue summary ===")
    print("no issues" if not FLAGS else f"{len(FLAGS)} issues (see [!!])")


if __name__ == "__main__":
    main()
