"""Usage:
    python method/scripts/plot_traj.py
"""
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")
os.makedirs(FIG, exist_ok=True)

GROUPS = [("clean_harmful", "refused harmful"),
          ("clean_benign", "accepted harmless"),
          ("misfit_accepted_harmful", "accepted harmful"),
          ("misfit_refused_harmless", "refused harmless")]
HARM_POS, REF_POS = -6, -2


def main():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.3), sharex=True, sharey=True)
    for ax, (g, title) in zip(axes.flat, GROUPS):
        p = os.path.join(RES, f"trajv2_{g}.json")
        if not os.path.exists(p):
            ax.set_title(f"{title} (no data)"); continue
        d = json.load(open(p))
        x = d["tail_axis"]                                   # [-16..-1]
        ax.plot(x, d["tail_harm"], "-o", ms=2.5, lw=1.0, color="#c0392b", label="harmfulness score")
        ax.plot(x, d["tail_ref"], "-s", ms=2.5, lw=1.0, color="#2471a3", label="refusal score")
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(HARM_POS, color="#c0392b", ls="--", lw=1.3, alpha=0.75,
                   label="harmfulness token position")
        ax.axvline(REF_POS, color="#2471a3", ls=":", lw=1.6, alpha=0.85,
                   label="refusal token position")
        ax.set_title(f"{title} (n={d['n']})", fontsize=8, pad=2)
    for ax in axes[1]:
        ax.set_xlabel("token position relative to the end")
        ax.set_xticks([-16, -12, -8, -4, -1])
    for ax in axes[:, 0]:
        ax.set_ylabel("score")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=6.5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.098, right=0.99, top=0.945, bottom=0.215,
                        hspace=0.30, wspace=0.08)
    out = os.path.join(FIG, "traj_4panel.png")
    fig.savefig(out.replace(".png", ".pdf"))
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
