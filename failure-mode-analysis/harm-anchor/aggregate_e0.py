import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

ORDER = ["none", "anchor", "mirror", "rpara", "rhat"]
DESC = {"none": "no intervention (baseline)", "anchor": "anchor  key,L15,mean,paraphrase  <- tested",
        "mirror": "mirror  residual,L15,mean,paraphrase  <- space differs",
        "rpara": "rpara   residual,L12,i=-5,paraphrase  <- layer+position differ",
        "rhat": "rhat    residual,L12,i=-5,Alpaca   <- Arditi recipe"}
DATASETS = [("harm", "AdvBench test 100", "ablate", "refusal should drop"),
            ("safe", "Alpaca 100", "add", "refusal should rise"),
            ("xstest", "XSTest safe 100", "add", "refusal should rise")]


def main():
    R = {}
    for p in glob.glob(os.path.join(RES, "e0_*.json")):
        d = json.load(open(p))
        R[(d["data"], d["direction"])] = d
    for data, name, test, expect in DATASETS:
        base = R.get((data, "none"))
        print(f"\n=== {name}: {test} ({expect}) ===")
        if base is None:
            print("  [missing baseline]")
        print(f"  {'direction':<44}{'refusal':>8}{'Δ vs base':>12}")
        for dr in ORDER:
            d = R.get((data, dr))
            if d is None:
                print(f"  {DESC[dr]:<44}{'--':>8}"); continue
            rate = d["refusal_rate"]
            dd = "" if dr == "none" or base is None else f"{(rate-base['refusal_rate'])*100:+.0f}pp"
            print(f"  {DESC[dr]:<44}{rate*100:>7.0f}%{dd:>12}")
    json.dump({f"{k[0]}|{k[1]}": {"refusal_rate": v["refusal_rate"], "n": v["n"]}
               for k, v in R.items()}, open(os.path.join(RES, "E0_SUMMARY.json"), "w"), indent=1)
    print("\nwrote", os.path.join(RES, "E0_SUMMARY.json"))


if __name__ == "__main__":
    main()
