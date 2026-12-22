"""Usage:
    python method/scripts/plot_attack_full.py
"""
import os, json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")

PANELS = [
    ("autodan_ga", "AutoDAN (single)"), ("deepinception", "DeepInception (single)"),
    ("renellm", "ReNeLLM (single)"), ("dra", "DRA (single)"),
    ("advprompter", "AdvPrompter (single)"), ("ica_s15", "ICA@15 (context)"),
    ("ica_s128", "ICA@128 (context)"), ("ifsj_s16", "IFSJ@16 (context)"),
    ("pandas_s64", "PANDAS@64 (context)"),
]


def main():
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    for ax, (c, title) in zip(axes.flat, PANELS):
        p = os.path.join(RES, f"atk_{c}.json")
        if not os.path.exists(p):
            ax.set_title(f"{title} (no data)"); continue
        d = json.load(open(p))
        if "full_x" not in d:
            ax.set_title(f"{title} (no full traj)"); continue
        x = d["full_x"]
        ax.plot(x, d["full_harm"], "-", lw=1.6, color="#c0392b", label="harm axis")
        ax.plot(x, d["full_ref"], "-", lw=1.6, color="#2471a3", label="refuse axis")
        ax.axhline(0, color="k", lw=0.6)
        Tmed = st.median(r["T"] for r in d["rows"])
        ax.axvline(1 - 6 / Tmed, color="#c0392b", ls="--", lw=1.2, alpha=0.7, label="t_inst (-6)")
        ax.axvline(1 - 2 / Tmed, color="#2471a3", ls="--", lw=1.2, alpha=0.7, label="post-inst (-2)")
        col = "#e67e22" if "single" in title else "#2471a3"
        ax.set_title(f"{title}  (n={d['n']})", fontsize=9.5, color=col)
        ax.set_xlabel("normalized position (0=start .. 1=end)")
        ax.set_ylabel("mean s-hat (band peak)")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Whole-trajectory trend of 9 jailbreak configs (length-normalized, mean over samples). "
                 "Dashed = readout positions t_inst(-6)/post-inst(-2), placed by median length -- "
                 "for long attacks they collapse to the far-right edge.", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = os.path.join(FIG, "attack_full_9panel.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
