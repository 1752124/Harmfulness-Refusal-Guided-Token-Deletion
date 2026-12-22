"""Cross-model counterpart of Fig. 3 (fig3_heatmap, HaRD.tex fig:keysweep) from an
xmodel_keyspace.py sweep: the ablation effect of every candidate direction, key projection
space beside residual stream, positions x layers. Same style as make_figures.py Fig 3:
candidates with KL >= 0.1 are grey, the dotted line is the 0.8L depth cutoff. The colour
limits are the Llama figure's (-6, +1) rescaled by each model's refusal range, so a colour
means the same share of the range in both figures.

  python failure-mode-analysis/harm-anchor/make_xmodel_heatmap.py --sweep S.json --model qwen2.5-7b --out F
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": None,
    "axes.spines.top": False, "axes.spines.right": False})
# read positions per model: Llama/Qwen scan seven (mean + t_inst + five template tokens),
# Mistral-v0.3 scans three (mean + t_inst + [/INST]), its only post-instruction template token.
POS_BY_MODEL = {
    "qwen2.5-7b": ["mean", "t_inst", "p-5", "p-4", "p-3", "p-2", "p-1"],
    "llama3.1-8b": ["mean", "t_inst", "p-5", "p-4", "p-3", "p-2", "p-1"],
    "mistral-7b": ["mean", "t_inst", "p-1"]}
PLAB = {"qwen2.5-7b": ["all-token\nmean", "t_inst", "<|im_end|>", "\\n", "<|im_start|>", "assistant", "\\n"],
        "llama3.1-8b": ["all-token\nmean", "t_inst", "<|eot_id|>", "<|start_\nheader|>", "assistant",
                        "<|end_\nheader|>", "\\n\\n"],
        "mistral-7b": ["all-token\nmean", "t_inst", "[/INST]"]}
LLAMA_RANGE = 20.48                       # refusal log-odds range behind the paper's (-6, +1) limits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    sw = json.load(open(a.sweep))
    pos_list = POS_BY_MODEL[a.model]
    n_layers = sw.get("n_layers") or 1 + max(v["layer"] for v in sw["cand_key"].values())
    rng = abs(sw.get("range") or (sw["base_harm"] - sw["base_safe"]))
    lo, hi = -6 / LLAMA_RANGE * rng, 1 / LLAMA_RANGE * rng
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.65))
    for j, (cand, bk, kk, nm) in enumerate([(sw["cand_key"], "d_bypass", "kl", "key projection space"),
                                            (sw["cand_res"], "bypass_1L", "kl_1L", "residual stream")]):
        M = np.full((len(pos_list), n_layers), np.nan)
        for v in cand.values():
            if v[kk] < 0.1 and v["pos"] in pos_list:
                M[pos_list.index(v["pos"]), v["layer"]] = v[bk]
        cmap = plt.get_cmap("RdBu").copy(); cmap.set_bad("#e8e8e8")
        im = ax[j].imshow(np.clip(np.ma.masked_invalid(M), lo, hi), aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax[j].set_yticks(range(len(pos_list))); ax[j].set_yticklabels(PLAB[a.model] if j == 0 else [], fontsize=6)
        ax[j].set_xlabel("layer", labelpad=1.0); ax[j].set_title(nm, fontsize=8, pad=3)
        ax[j].axvline(0.8 * n_layers, color="k", ls=":", lw=.8)
    cb = fig.colorbar(im, ax=ax, fraction=.032, pad=.015, label="ablation $\\Delta$")
    cb.ax.tick_params(labelsize=6.5); cb.set_label("ablation $\\Delta$", fontsize=7.5)
    fig.subplots_adjust(left=0.150, right=0.865, top=0.895, bottom=0.215, wspace=0.08)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
    print("saved", a.out + ".pdf", f"(range {rng:.2f}, limits {lo:.2f}..{hi:.2f}, {n_layers} layers)")


if __name__ == "__main__":
    main()
