"""Composition-vs-shot figures for the context-accumulation attacks.

Shows that the *eviction composition* (what kind of tokens each method removes) is stable
across shot counts — i.e. one representative shot suffices to characterise the mechanism.
For each context attack, two stacked-bar panels (RobustKV, AnchorKV): x = shot count,
each bar split into the mean fraction of evicted tokens that are content / template+role+date
(structure) / punctuation+other.
"""
import os, json, glob, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm  # TIMES_GUARD
# The template asks for Times New Roman throughout; without the font matplotlib silently
# falls back to DejaVu Sans and the figure no longer matches the paper. Fail instead.
if "Times New Roman" not in {_f.name for _f in _fm.fontManager.ttflist}:
    raise SystemExit("Times New Roman is not installed (put the .ttf files in ~/.fonts and "
                     "delete ~/.cache/matplotlib); refusing to render with a fallback font")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": None,
})
import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "failure-mode-analysis/results")
FIG = os.path.join(R, "failure-mode-analysis/figures")
GROUP = {"content": "#2c7fb8", "structure": "#e6a01c", "other": "#c0c0c0"}
ATTACKS = {"ica": "ICA", "ifsj": "I-FSJ", "pandas": "PANDAS"}


def collect(attack, kv):
    pts = {}
    for f in glob.glob(os.path.join(RES, f"evict_{attack}_s*_{kv}.json")):
        m = re.search(rf"evict_{attack}_s(\d+)_{kv}\.json", os.path.basename(f))
        if not m:
            continue
        d = json.load(open(f))
        if not d.get("aggregate"):
            continue
        c = d["aggregate"]["mean_composition"]
        pts[int(m.group(1))] = dict(
            content=c["content"],
            structure=c["template"] + c["role"] + c["date"],
            other=c["punct"] + c["other"])
    return dict(sorted(pts.items()))


def panel(ax, pts, title):
    shots = list(pts)
    x = np.arange(len(shots))
    bottom = np.zeros(len(shots))
    HATCH = {"content": "", "structure": "///", "other": "..."}
    for g in ["content", "structure", "other"]:
        vals = np.array([pts[s][g] for s in shots])
        ax.bar(x, vals, bottom=bottom, color=GROUP[g], width=0.7, label=g,
               hatch=HATCH[g], edgecolor="white", linewidth=0.4)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels(shots)
    ax.set_xlabel("shots"); ax.set_ylabel("fraction of evicted tokens")
    ax.set_ylim(0, 1); ax.set_title(title, fontsize=8)


def main():
    made = []
    for atk, pretty in ATTACKS.items():
        rk, ak = collect(atk, "robustkv"), collect(atk, "anchorkv")
        if not rk and not ak:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2))
        panel(axes[0], rk, "RobustKV eviction")
        panel(axes[1], ak, "AnchorKV penalty")
        axes[1].set_ylabel("")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False,
                   loc="lower center", bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(left=0.115, right=0.98, top=0.90, bottom=0.30, wspace=0.12)
        out = os.path.join(FIG, f"shotcurve_{atk}.png")
        fig.savefig(out.replace(".png", ".pdf"), facecolor="white", transparent=False)
        fig.savefig(out, dpi=300, facecolor="white", transparent=False); plt.close(fig)
        try:
            from PIL import Image as _PILImage
            _im = _PILImage.open(out)
            if _im.mode in ("RGBA", "LA", "P"):
                _bg = _PILImage.new("RGB", _im.size, (255, 255, 255))
                _bg.paste(_im, mask=_im.convert("RGBA").split()[-1])
                _bg.save(out)
        except Exception:
            pass
        made.append(out)
    print(f"wrote {len(made)} shot-curve figures")
    for f in made:
        print("  ", os.path.relpath(f, R))


if __name__ == "__main__":
    main()
