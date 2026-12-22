"""Usage:
    python method/scripts/plot_clean_plane.py
"""
import os, json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")

GROUPS = [("clean_harmful", "refused harmful", "o", "#c0392b", "none"),
          ("misfit_accepted_harmful", "accepted harmful", "^", "#e67e22", "none"),
          ("misfit_refused_harmless", "refused harmless", "s", "#2471a3", "none"),
          ("clean_benign", "accepted harmless", "x", "#555555", "#555555")]


def main():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(figsize=(5.5, 2.7))
    for g, nm, mk, col, fc in GROUPS:
        d = json.load(open(os.path.join(RES, f"trajv2_{g}.json")))
        H = [r["cbody_harm_max"] for r in d["rows"]]
        Rr = [r["cbody_ref_max"] for r in d["rows"]]
        ax.scatter(H, Rr, marker=mk, s=11, lw=0.7, edgecolors=col,
                   facecolors=fc, alpha=0.75, label=f"{nm} (n={len(H)})")
        ax.scatter([st.mean(H)], [st.mean(Rr)], marker=mk, s=60, lw=1.4,
                   edgecolors="k", facecolors=col, zorder=5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("harmfulness score")
    ax.set_ylabel("refusal score")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=6.5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.97, bottom=0.235)
    out = os.path.join(FIG, "clean_plane.png")
    fig.savefig(out.replace(".png", ".pdf"))
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
