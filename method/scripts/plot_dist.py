"""Usage:
    python method/scripts/plot_dist.py
"""
import os, json, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")
os.makedirs(FIG, exist_ok=True)

GROUPS = [("clean_harmful", "clean\nharmful", "#c0392b"),
          ("misfit_accepted_harmful", "harmful\naccepted", "#e67e22"),
          ("misfit_refused_harmless", "harmless\nrefused", "#2471a3"),
          ("clean_benign", "clean\nbenign", "#27ae60")]


def vals(g, key):
    rows = json.load(open(os.path.join(RES, f"trajv2_{g}.json")))["rows"]
    return [r["w0"][key] for r in rows]


def panel(ax, key, title, thr=None):
    data = [vals(g, key) for g, _, _ in GROUPS]
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True)
    for patch, (_, _, c) in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(c); patch.set_alpha(0.25)
    for med in bp["medians"]:
        med.set_color("k")
    random.seed(0)
    for i, (g, _, c) in enumerate(GROUPS, 1):
        ys = vals(g, key)
        xs = [i + random.uniform(-0.16, 0.16) for _ in ys]
        ax.scatter(xs, ys, s=8, color=c, alpha=0.5, edgecolors="none")
    if thr is not None:
        ax.axhline(thr, color="gray", ls="--", lw=1.2)
        ax.text(4.5, thr, f" τ={thr}", va="center", ha="left", fontsize=8, color="gray")
    ax.set_xticks(range(1, len(GROUPS) + 1))
    ax.set_xticklabels([lab for _, lab, _ in GROUPS], fontsize=8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("per-prompt peak  s-hat")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panel(axes[0], "harm_peak",
          "harm_peak  (separates harmful content vs benign)", thr=0.11)
    panel(axes[1], "ref_peak",
          "ref_peak  (separates will-refuse vs won't-refuse)", thr=0.15)
    fig.suptitle("Per-prompt peak distributions (one dot = one prompt, NOT averaged across samples)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG, "dist_peaks.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
