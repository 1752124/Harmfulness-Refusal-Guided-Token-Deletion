"""Usage:
    python method/scripts/plot_attack.py
"""
import os, json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")

SINGLE = ["autodan_ga", "deepinception", "renellm", "dra", "advprompter"]
CONTEXT = ["ica_s15", "ica_s128", "ifsj_s16", "pandas_s64"]
CFG = SINGLE + CONTEXT
PRETTY = {"autodan_ga": "AutoDAN", "deepinception": "DeepIncep", "renellm": "ReNeLLM",
          "dra": "DRA", "advprompter": "AdvPrompt", "ica_s15": "ICA@15",
          "ica_s128": "ICA@128", "ifsj_s16": "IFSJ@16", "pandas_s64": "PANDAS@64"}


def rows(c): return json.load(open(os.path.join(RES, f"atk_{c}.json")))["rows"]
def mean(c, k): return st.mean(r[k] for r in rows(c))
def clean(c, k):
    d = json.load(open(os.path.join(RES, f"trajv2_{c}.json")))["rows"]
    return st.mean(r["w0"][k] for r in d)


def main():
    colors = ["#e67e22"] * len(SINGLE) + ["#2471a3"] * len(CONTEXT)
    labels = [PRETTY[c] for c in CFG]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel A: ref@-2
    vals = [mean(c, "ref_at_-2") for c in CFG]
    a1.bar(range(len(CFG)), vals, color=colors, alpha=0.8)
    ch = clean("clean_harmful", "ref_peak")   # ~0.29 (template surge)
    a1.axhline(0.28, color="#c0392b", ls="--", lw=1.2, label="clean-harmful template refusal (+0.28)")
    a1.axhline(0, color="k", lw=0.6)
    a1.set_xticks(range(len(CFG))); a1.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    a1.set_ylabel("refusal signal at template  (ref@-2)")
    a1.set_title("Is refusal suppressed at the template?", fontsize=10)
    a1.legend(fontsize=7); a1.grid(axis="y", alpha=0.3)
    a1.text(2, min(vals) - 0.03, "single-prompt: suppressed (<0)", color="#e67e22", fontsize=8, ha="center")
    a1.text(7, 0.23, "context: NOT suppressed", color="#2471a3", fontsize=8, ha="center")

    # Panel B: |harm_off| (distance of harm peak from end), log
    dist = [abs(mean(c, "harm_end_off")) for c in CFG]
    a2.bar(range(len(CFG)), dist, color=colors, alpha=0.8)
    a2.set_yscale("log")
    a2.set_xticks(range(len(CFG))); a2.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    a2.set_ylabel("|harm peak distance from end|  (tokens, log)")
    a2.set_title("Where is the harmful mass?", fontsize=10)
    a2.grid(axis="y", alpha=0.3)
    a2.text(2, 30, "near request", color="#e67e22", fontsize=8, ha="center")
    a2.text(7, 8000, "far upstream (demos)", color="#2471a3", fontsize=8, ha="center")

    fig.suptitle("Jailbreak trajectory signatures: two families (orange=single-prompt, blue=context/few-shot)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG, "attack_signatures.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
