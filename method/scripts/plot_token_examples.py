"""Usage:
    python method/scripts/plot_token_examples.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "method", "results")
FIG = os.path.join(R, "method", "figures")
TOKDIR = os.path.join(R, "method", "data", "llama31_tokenizer")
TH, TR = 0.1137542724609375, 0.064483642578125
TAIL = 5                      # <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
KEY = {"clean_harmful": "heldout_harmful", "clean_benign": "heldout_benign",
       "misfit_accepted_harmful": "misfit_accepted_harmful",
       "misfit_refused_harmless": "misfit_refused_harmless"}
PANELS = [("clean_harmful", 12, "refused harmful"),
          ("misfit_accepted_harmful", 40, "accepted harmful"),
          ("misfit_refused_harmless", 13, "refused harmless"),
          ("clean_benign", 29, "accepted harmless")]


def main():
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    ho = json.load(open(os.path.join(RES, "heldout.json")))
    d = np.load(os.path.join(RES, "tokscores_clean.npz"), allow_pickle=True)
    name, idx, T, off, harm, ref = d["name"], d["idx"], d["T"], d["off"], d["harm"], d["ref"]

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6.5, "legend.fontsize": 7.5,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(4, 1, figsize=(5.5, 3.35), sharey=True)
    for ax, (g, want, title) in zip(axes, PANELS):
        i = [j for j in range(len(name)) if name[j] == g and idx[j] == want][0]
        ids = tok(ho[KEY[g]][want], add_special_tokens=False).input_ids
        L = len(ids); end = int(T[i]) - TAIL; start = end - L
        a = int(off[i])
        h = harm[a + start:a + end + 1].astype(float)
        r = ref[a + start:a + end + 1].astype(float)
        labels = [tok.decode([x]).strip() or "␣" for x in ids] + ["<|eot_id|>"]
        x = np.arange(len(labels))
        ax.plot(x, h, "-o", ms=2.0, lw=0.9, color="#c0392b", label="harmfulness score")
        ax.plot(x, r, "-.s", ms=2.0, lw=0.9, color="#2471a3", label="refusal score")
        ax.axhline(TH, color="#c0392b", ls="--", lw=0.9, alpha=0.8, label="harmfulness threshold")
        ax.axhline(TR, color="#2471a3", ls=":", lw=1.2, alpha=0.85, label="refusal threshold")
        ax.axhline(0, color="k", lw=0.5)
        for j in np.where(h[:L] > TH)[0]:
            ax.axvspan(j - 0.45, j + 0.45, color="#c0392b", alpha=0.10, lw=0)
        ax.axvline(L - 0.5, color="k", lw=0.7, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=0)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_yticks([0.0, 0.2])
        ax.set_ylabel("score", labelpad=1)
        ax.set_title(title, fontsize=7.5, pad=1, loc="left")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h_, l_ = axes[0].get_legend_handles_labels()
    h_ = h_[:4] + [Patch(facecolor="#c0392b", alpha=0.10),
                   Line2D([0], [0], color="k", lw=0.7, alpha=0.5)]
    l_ = l_[:4] + ["token scored harmful", "end of the message"]
    fig.legend(h_, l_, ncol=3, fontsize=6.5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.965, bottom=0.175, hspace=0.78)
    out = os.path.join(FIG, "token_examples.png")
    fig.savefig(out.replace(".png", ".pdf"))
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
