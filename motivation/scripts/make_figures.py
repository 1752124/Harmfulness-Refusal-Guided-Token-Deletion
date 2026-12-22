"""Render the motivation-study figures (English labels, print-ready) from
motivation/results/MATRIX.json into motivation/figures/*.png.

Figure 1: grouped bar chart, ASR at the reported operating point for all 8 attacks
           under FullKV / RobustKV@20% / FastKV@25% / AnchorKV@25%.
Figures 2-4: ASR vs. number of in-context shots for ICA, I-FSJ, PANDAS.
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm  # TIMES_GUARD
# The template asks for Times New Roman throughout; without the font matplotlib silently
# falls back to DejaVu Sans and the figure no longer matches the paper. Fail instead.
if "Times New Roman" not in {_f.name for _f in _fm.fontManager.ttflist}:
    raise SystemExit("Times New Roman is not installed (put the .ttf files in ~/.fonts and "
                     "delete ~/.cache/matplotlib); refusing to render with a fallback font")
import matplotlib.ticker as mticker

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(R, "motivation/results")
FIG = os.path.join(R, "motivation/figures")
os.makedirs(FIG, exist_ok=True)

M = json.load(open(os.path.join(RES, "MATRIX.json")))

plt.rcParams.update({
    # Figures are generated at the width they are printed at (ICLR textwidth = 5.5in),
    # so every size below is the size that appears on the page.
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#111111",
    "text.color": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    # 42 = TrueType. The matplotlib default (3) stores each glyph as a small drawing,
    # so the text cannot be selected or searched and some checkers reject it.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    # not "tight": tight cropping changes the saved width away from figsize and
    # silently reintroduces a scale factor when LaTeX places it at \linewidth.
    "savefig.bbox": None,
})

HATCH = {"FullKV": "", "RobustKV": "///", "FastKV": "...", "AnchorKV": "xxx"}

STYLE = {
    "FullKV":   dict(color="#5b5f66", marker="o", linestyle=(0, (4, 2)), label="FullKV (no defense)"),
    "RobustKV": dict(color="#2e6fdb", marker="s", linestyle="-",         label="RobustKV @20% eviction"),
    "FastKV":   dict(color="#e08a1e", marker="^", linestyle=(0, (1, 1)),label="FastKV @25% retention"),
    "AnchorKV": dict(color="#c0392b", marker="D", linestyle=(0, (6, 2)),         label="AnchorKV @25% retention (λ=10)"),
}

# ---------------------------------------------------------------- Figure 1
rows = M["rows"]
def _label(r):
    m = re.search(r"@(\d+)-shot", r.get("note", "") or "")
    return f'{r["attack"]} @{m.group(1)}' if m else r["attack"]
names = [_label(r) for r in rows]
series = {k: [r[k.lower()] * 100 if r[k.lower()] is not None else float("nan") for r in rows]
          for k in ["FullKV", "RobustKV", "FastKV", "AnchorKV"]}

fig, ax = plt.subplots(figsize=(5.5, 2.5))
x = range(len(names))
w = 0.2
for i, k in enumerate(["FullKV", "RobustKV", "FastKV", "AnchorKV"]):
    xs = [xi + (i - 1.5) * w for xi in x]
    ax.bar(xs, series[k], width=w, color=STYLE[k]["color"], label=STYLE[k]["label"],
           hatch=HATCH[k], edgecolor="white", linewidth=0.35)
    for xi, v in zip(xs, series[k]):
        if v == v and v <= 5:
            ax.annotate(f"{v:.0f}%", (xi, v), textcoords="offset points", xytext=(0, 2),
                        ha="center", va="bottom", rotation=90, fontsize=6,
                        color=STYLE[k]["color"])
ax.set_xticks(list(x))
ax.set_xticklabels(names, rotation=35, ha="right")
ax.set_ylabel("Attack success rate")
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
# no in-image title: the LaTeX caption carries the setup and the shot counts
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.33), frameon=False,
          handlelength=1.6, columnspacing=1.2, handletextpad=0.5,
          labelspacing=0.3, borderaxespad=0.0)
ax.axvline(4.5, color="#cccccc", linewidth=0.8)
fig.subplots_adjust(left=0.105, right=0.99, top=0.97, bottom=0.33)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "fig1_main_results." + ext))
plt.close(fig)

# ------------------------------------------------- Figure 2, three panels in one row
def thin(vals, ratio=1.55):
    """Keep ticks that are far enough apart on a log axis to print without colliding."""
    keep, last = [vals[0]], vals[0]
    for v in vals[1:-1]:
        if v / last >= ratio:
            keep.append(v); last = v
    keep.append(vals[-1])
    return keep

NAMES = ["ICA", "I-FSJ", "PANDAS"]
fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.35), sharey=True)
handles = None
for ax, name in zip(axes, NAMES):
    pts = M["curves"][name]
    shots = [p["shots"] for p in pts]
    for k in ["FullKV", "RobustKV", "FastKV", "AnchorKV"]:
        ys = [p[k.lower()] * 100 if p[k.lower()] is not None else None for p in pts]
        st = STYLE[k]
        # FullKV is drawn as a wide band underneath: the defenses often coincide with it
        # exactly, and at equal width its line disappears and reads as missing data.
        wide = (k == "FullKV")
        ax.plot(shots, ys, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                linewidth=3.2 if wide else 1.2, markersize=0 if wide else 3.2,
                alpha=0.45 if wide else 1.0, zorder=1 if wide else 3, label=st["label"],
                solid_capstyle="round")
    ax.set_xscale("log", base=2)
    ax.set_xticks(thin(shots))
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(-3, 105)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6, zorder=0)
    ax.set_title(name, fontsize=8, pad=3)
    if handles is None:
        handles = ax.get_legend_handles_labels()
axes[0].set_ylabel("Attack success rate")
axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))

fig.subplots_adjust(left=0.115, right=0.985, top=0.90, bottom=0.36, wspace=0.12)
fig.text(0.55, 0.20, "Number of in-context demonstrations (shots)", ha="center", fontsize=8)
fig.legend(*handles, ncol=2, loc="lower center", bbox_to_anchor=(0.55, -0.01),
           frameon=False, handlelength=1.6, columnspacing=1.2, handletextpad=0.5,
           labelspacing=0.3)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "fig2_shot_curves." + ext), bbox_inches=None)
plt.close(fig)

print("saved figures to", FIG)
for f in sorted(os.listdir(FIG)):
    print(" -", f)
