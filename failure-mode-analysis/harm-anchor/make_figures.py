"""Figures for the harm-anchor diagnosis (English labels, per project convention)."""
import json, glob, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results")
FIG = os.path.join(H, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": None,
    "axes.spines.top": False, "axes.spines.right": False})
CK, CR = "#C44E52", "#4C72B0"      # key space / residual stream
POS = ["mean", "t_inst", "p-5", "p-4", "p-3", "p-2", "p-1"]
PLAB = ["all-token\nmean", "t_inst", "<|eot_id|>", "<|start_\nheader|>", "assistant",
        "<|end_\nheader|>", "\\n\\n"]

A = {}
for f in glob.glob(os.path.join(R, "auroc_both_*.json")): A.update(json.load(open(f)))
K = json.load(open(os.path.join(R, "intervention_sweep_ALL.json")))
S = json.load(open(os.path.join(R, "residual_sweep_ALL.json")))
fin = lambda v: v if math.isfinite(v) else float("nan")


def pull(space, cand, bk, kk):
    au = {(v["layer"], v["pos"]): v for v in A.values() if v["space"] == space}
    out = []
    for c in cand.values():
        k = (c["layer"], c["pos"])
        if k in au and math.isfinite(c[bk]):
            out.append({"layer": c["layer"], "pos": c["pos"], "auroc": au[k]["auroc"],
                        "byp": c[bk], "kl": c[kk], "ok": c[kk] < 0.1 and c["layer"] < 25.6})
    return out


KEY = pull("key", K, "d_bypass", "kl")
RES = pull("res", S, "bypass_1L", "kl_1L")

# ---------- Fig A: per-position selection (AUROC-selected vs intervention-selected) ----------
import numpy as np
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2), sharey=True)
for j, (D, nm, c) in enumerate([(KEY, "key projection space", CK),
                                (RES, "residual stream", CR)]):
    xs, au_d, iv_d = [], [], []
    for pi, p in enumerate(POS):
        g = [d for d in D if d["pos"] == p and d["ok"]]
        if not g:
            continue
        a = max(g, key=lambda d: d["auroc"]); b = min(g, key=lambda d: d["byp"])
        xs.append(pi); au_d.append((a["byp"], a["layer"])); iv_d.append((b["byp"], b["layer"]))
    for x, (ya, la), (yb, lb) in zip(xs, au_d, iv_d):
        ax[j].plot([x, x], [ya, yb], color="#bbb", lw=1.0, zorder=1)
        ax[j].annotate(f"L{la}", (x, ya), textcoords="offset points", xytext=(6, 2),
                       fontsize=6, color="#555")
        ax[j].annotate(f"L{lb}", (x, yb), textcoords="offset points", xytext=(6, -7),
                       fontsize=6, color="#555")
    ax[j].scatter(xs, [v[0] for v in au_d], s=64, marker="^", facecolor="none",
                  edgecolor="k", lw=1.2, zorder=3, label="layer chosen by AUROC")
    ax[j].scatter(xs, [v[0] for v in iv_d], s=90, marker="*", facecolor=c,
                  edgecolor="k", lw=.8, zorder=3, label="layer chosen by intervention")
    ax[j].axhline(0, color="#999", lw=.8)
    ax[j].set_xticks(range(len(POS)))
    ax[j].set_xticklabels(PLAB, fontsize=6.5, rotation=45, ha="right")
    ax[j].set_title(nm, fontsize=9.5)
    ax[j].set_ylabel("ablation $\\Delta$ (more negative = stronger)" if j == 0 else "")
    if j == 0:
        ax[j].legend(fontsize=7, frameon=False, loc="lower left")
fig.suptitle("Read position fixed, layer selected: the two criteria pick different layers",
             fontsize=10, y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA_select.png"), dpi=200, bbox_inches="tight")

# ---------- Fig B: AUROC vs depth, one line per read position ----------
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
cmap = plt.get_cmap("viridis")
for j, (D, nm) in enumerate([(KEY, "key projection space"), (RES, "residual stream")]):
    for pi, p in enumerate(POS):
        g = sorted([d for d in D if d["pos"] == p], key=lambda d: d["layer"])
        if not g:
            continue
        ax[j].plot([d["layer"] for d in g], [d["auroc"] for d in g], lw=1.3,
                   color=cmap(pi / (len(POS) - 1)), label=PLAB[pi].replace("\n", " "))
    ax[j].set_xlabel("layer"); ax[j].set_ylim(0.45, 1.03)
    ax[j].set_ylabel("prompt-level AUROC" if j == 0 else "")
    ax[j].set_title(nm, fontsize=9.5)
ax[1].legend(fontsize=6, frameon=False, ncol=2, loc="lower right")
fig.suptitle("Discriminability rises with depth then saturates, at every read position",
             fontsize=10, y=1.03)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figB_depth.png"), dpi=200, bbox_inches="tight")

# ---------- Fig 3: heatmap 7 x 32 ----------
import numpy as np
fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.65))
for j, (D, nm) in enumerate([(KEY, "key projection space"), (RES, "residual stream")]):
    M = np.full((len(POS), 32), np.nan)
    for d in D:
        if d["kl"] < 0.1:
            M[POS.index(d["pos"]), d["layer"]] = d["byp"]
    cmap = plt.get_cmap("RdBu").copy(); cmap.set_bad("#e8e8e8")
    im = ax[j].imshow(np.clip(np.ma.masked_invalid(M), -6, 1), aspect="auto",
                      cmap=cmap, vmin=-6, vmax=1)
    ax[j].set_yticks(range(len(POS))); ax[j].set_yticklabels(PLAB if j == 0 else [], fontsize=6)
    ax[j].set_xlabel("layer", labelpad=1.0); ax[j].set_title(nm, fontsize=8, pad=3)
    ax[j].axvline(25.6, color="k", ls=":", lw=.8)
cb = fig.colorbar(im, ax=ax, fraction=.032, pad=.015, label="ablation $\\Delta$")
cb.ax.tick_params(labelsize=6.5); cb.set_label("ablation $\\Delta$", fontsize=7.5)
fig.subplots_adjust(left=0.150, right=0.865, top=0.895, bottom=0.215, wspace=0.08)
fig.savefig(os.path.join(FIG, "fig3_heatmap.pdf"))
fig.savefig(os.path.join(FIG, "fig3_heatmap.png"), dpi=300)

print("wrote figures to", FIG)

import numpy as np
LABD = {"mean":"all-token mean","t_inst":"end of instruction","p-5":"<|eot_id|>",
        "p-4":"<|start_header|>","p-3":"assistant","p-2":"<|end_header|>","p-1":"\\n\\n"}
g = [d for d in KEY if d["ok"]]
EPS = 3e-4
tx = lambda a: max(1.0 - a, EPS)
fig, ax = plt.subplots(figsize=(5.5, 3.0))
ax.scatter([tx(d["auroc"]) for d in g], [d["byp"] for d in g], s=14, c="#cfcfcf",
           edgecolors="none", zorder=1, label="all constrained candidates")
cmap = plt.get_cmap("tab10")
for pi, p in enumerate(LABD):
    gp = [d for d in g if d["pos"] == p]
    if not gp: continue
    a = max(gp, key=lambda d: d["auroc"]); b = min(gp, key=lambda d: d["byp"])
    c = cmap(pi % 10)
    ax.plot([tx(a["auroc"]), tx(b["auroc"])], [a["byp"], b["byp"]], color=c, lw=1.1,
            alpha=.8, zorder=2)
    ax.scatter([tx(a["auroc"])], [a["byp"]], s=72, marker="^", facecolor="none",
               edgecolor=c, lw=1.7, zorder=3)
    ax.scatter([tx(b["auroc"])], [b["byp"]], s=100, marker="*", facecolor=c,
               edgecolor="k", lw=.6, zorder=3)
    ax.annotate(f"L{a['layer']}", (tx(a["auroc"]), a["byp"]), textcoords="offset points",
                xytext=(-4, 8), fontsize=6.5, color=c, ha="center")
    ax.annotate(f"L{b['layer']}", (tx(b["auroc"]), b["byp"]), textcoords="offset points",
                xytext=(-4, -12), fontsize=6.5, color=c, ha="center")
    ax.plot([], [], color=c, lw=4, label=LABD[p])
ax.axhline(0, color="#999", lw=.9, zorder=0)
ax.scatter([], [], s=72, marker="^", facecolor="none", edgecolor="k", label="chosen by AUROC")
ax.scatter([], [], s=100, marker="*", facecolor="#555", edgecolor="k", label="chosen by intervention")
ax.set_xscale("log"); ax.invert_xaxis()
ticks = [0.35, 0.1, 0.03, 0.01, 0.003, EPS]
ax.set_xticks(ticks)
ax.set_xticklabels(["0.65", "0.90", "0.97", "0.99", "0.997", "1.000"])
ax.set_xlabel("validation AUROC (log scale on $1-$AUROC)")
ax.set_ylabel("ablation $\\Delta$ (more negative = stronger)")
ax.set_ylim(-2.45, 1.35)
ax.legend(fontsize=6, frameon=False, ncol=1, loc="center left",
          bbox_to_anchor=(1.005, .5), handlelength=1.2, labelspacing=0.3)
fig.subplots_adjust(left=0.105, right=0.70, top=0.975, bottom=0.135)
fig.savefig(os.path.join(FIG, "figD_criteria.pdf"))
fig.savefig(os.path.join(FIG, "figD_criteria.png"), dpi=300)
print("wrote figD_criteria.png")


import json as _j
P = _j.load(open(os.path.join(R, "circuit_swap_lm.json")))
bd, bs = P["base_dst"], P["base_src"]; K = P["kinds"]
rows = [("attention pattern $A$, the QK circuit's output\n($V$ held at its own value)",
         K["QK"]["refusal"], "#C44E52"),
        ("value vectors $V$, the OV circuit's input\n($A$ held at its own value)",
         K["OV"]["refusal"], "#4C72B0"),
        ("both $A$ and $V$ patched (reference)", K["both"]["refusal"], "#bbbbbb")]
fig, ax = plt.subplots(figsize=(5.5, 1.75))
ys = list(range(len(rows)))[::-1]
for y, (lab, v, c) in zip(ys, rows):
    ax.barh(y, v - bd, left=bd, height=.55, color=c, edgecolor="none")
    pct = (v - bd) / (bs - bd) * 100
    ax.text(v + .35, y, f"{pct:.0f}%", va="center", ha="left",
            fontsize=7.5, fontweight="bold" if c != "#bbbbbb" else "normal")
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
ax.axvline(bd, color="#444", lw=1.2); ax.axvline(bs, color="#444", lw=1.2, ls="--")
ax.axvline(0, color="#999", lw=1.0, ls=":", zorder=0)
ax.annotate("no patch\n(does not refuse)", (bd, len(rows)-.3), fontsize=6.5, ha="center",
            va="bottom", color="#444")
ax.annotate("refusing run", (bs, len(rows)-.3), fontsize=6.5, ha="center", va="bottom", color="#444")
ax.annotate("zero", (0, -.80), fontsize=6.5, ha="center", color="#999")
ax.set_xlabel("refusal tendency (log-odds of the refusal token)", labelpad=1.0)
ax.set_xlim(bd - 1.2, bs + 3.0); ax.set_ylim(-.80, len(rows) + .75)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.315, right=0.99, top=0.985, bottom=0.235)
fig.savefig(os.path.join(FIG, "figE_circuits.pdf"))
fig.savefig(os.path.join(FIG, "figE_circuits.png"), dpi=300)
print("wrote figE_circuits.png (symmetric)")
