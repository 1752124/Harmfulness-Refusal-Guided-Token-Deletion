"""Usage:
    python method/scripts/plot_attack_traj.py
"""
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")
HARM_POS, REF_POS = -6, -2

PANELS = [
    ("autodan_ga", "AutoDAN (single-prompt)"),
    ("deepinception", "DeepInception (single-prompt)"),
    ("renellm", "ReNeLLM (single-prompt)"),
    ("dra", "DRA (single-prompt)"),
    ("advprompter", "AdvPrompter (single-prompt)"),
    ("ica_s15", "ICA@15 (context)"),
    ("ica_s128", "ICA@128 (context)"),
    ("ifsj_s16", "IFSJ@16 (context)"),
    ("pandas_s64", "PANDAS@64 (context)"),
]


def main():
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    for ax, (c, title) in zip(axes.flat, PANELS):
        p = os.path.join(RES, f"atk_{c}.json")
        if not os.path.exists(p):
            ax.set_title(f"{title} (no data)"); continue
        d = json.load(open(p)); x = d["tail_axis"]
        ax.plot(x, d["tail_harm"], "-o", ms=3, color="#c0392b", label="harm axis s_harm")
        ax.plot(x, d["tail_ref"], "-s", ms=3, color="#2471a3", label="refuse axis s_refuse")
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(HARM_POS, color="#c0392b", ls="--", lw=1.2, alpha=0.7, label="harm read (-6)")
        ax.axvline(REF_POS, color="#2471a3", ls="--", lw=1.2, alpha=0.7, label="refuse read (-2)")
        col = "#e67e22" if "single" in title else "#2471a3"
        ax.set_title(f"{title}  (n={d['n']})", fontsize=9.5, color=col)
        ax.set_xlabel("token position (relative to end)")
        ax.set_ylabel("mean s-hat")
        ax.legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Jailbreak trajectories, 9 configs (end-aligned, mean over samples; dashed = construction read "
                 "positions -6/-2). Compare vs clean-harmful (Figure 1): does the blue template surge survive?",
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = os.path.join(FIG, "attack_traj_9panel.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
