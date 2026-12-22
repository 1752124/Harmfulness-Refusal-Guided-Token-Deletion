"""Per-config failure-mode figures. Each figure = two panels sharing token position (x):

  RobustKV panel : per-token attention importance, bars coloured by TOKEN CATEGORY; the
                   evicted set (lowest 20%) marked with red ticks; the harmful-query span shaded.
  AnchorKV panel : per-token harm score (projection onto the layer-15 anchor), same category
                   colours; theta line; and the two forces of AnchorKV marked in two colours:
                   FastKV(lambda=0) compression eviction vs the extra tokens the safety penalty
                   removes (lambda=10 beyond lambda=0). Harmful-query span shaded.

The plotted sample per config is chosen to be consistent with the Ch.2 ASR of BOTH methods
(select_{tag}.json). Captions state, per method, what is evicted, whether that matches the
method's intent, how much of the harmful query is touched, and this sample's FullKV/RobustKV/
AnchorKV verdict.
"""
import os, sys, json, glob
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
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None,
    "mathtext.fontset": "stix",
})
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "failure-mode-analysis/scripts"))
from evict_probe import categorise
from harmful_locator import harmful_query_span, harmful_content_span

RES = os.path.join(R, "failure-mode-analysis/results")
FIG = os.path.join(R, "failure-mode-analysis/figures")
os.makedirs(FIG, exist_ok=True)

CAT_ORDER = ["content", "template", "role", "date", "punct", "other"]
CAT_COLOR = {"content": "#2c7fb8", "template": "#e6a01c", "role": "#8c6d1f",
             "date": "#c0c0c0", "punct": "#d9d9d9", "other": "#efefef"}
CAT_LABEL = {"content": "content word", "template": "chat-template token",
             "role": "role word", "date": "date preamble", "punct": "punctuation",
             "other": "other"}
RK_EVICT = "#c0392b"       # RobustKV evicted
SHARED = "#95a5a6"         # AnchorKV: evicted by BOTH FastKV(λ=0) and AnchorKV(λ=10)
PEN_OUT = "#c0392b"        # AnchorKV: penalty swaps OUT (FastKV kept, AnchorKV evicts)
PEN_IN = "#1e8449"         # AnchorKV: penalty swaps IN  (FastKV evicted, AnchorKV keeps)
SPAN = "#f4d03f"
HARM_LINE = "#c0392b"      # harm score curve
ATTN_LINE = "#2471a3"      # attention importance curve


def cats(tokens):
    return [categorise(t) for t in tokens]


def bars(ax, vals, tokens, n):
    ax.bar(np.arange(n), vals, color=[CAT_COLOR[c] for c in cats(tokens)],
           width=1.0 if n > 300 else 0.9, linewidth=0)


def shade_span(ax, span, n):
    """Shade each CONTIGUOUS RUN of the target span, not the min..max envelope: for AnchorKV
    the target (harmful content) is many separate demo answers, and an envelope would paint
    the whole prompt and hide exactly the gaps where the penalty actually lands."""
    span = sorted(p for p in span if p < n)
    if not span:
        return False
    lo = prev = span[0]
    for p in span[1:] + [None]:
        if p is None or p != prev + 1:
            ax.axvspan(lo - 0.5, prev + 0.5, color=SPAN, alpha=0.45, zorder=0)
            if p is not None:
                lo = p
        if p is not None:
            prev = p
    return True


def protect(ax, lo, hi, label, ytop):
    """Shade a protected token region [lo, hi) and label it."""
    ax.axvspan(lo - 0.5, hi - 0.5, color="#e8e8e8", zorder=0)
    ax.text((lo + hi) / 2, ytop, label, ha="center", va="top", fontsize=6.5,
            color="#555555", style="italic")


def ticks(ax, idxs, y, color, n, ms=7):
    idxs = [p for p in idxs if p < n]
    if idxs:
        ax.plot(idxs, [y] * len(idxs), marker="|", ls="none", color=color, ms=ms, mew=1.1, zorder=5)


def figure(tag, rk, ak, sel):
    r = rk["representative"]["result"]
    a = ak["representative"]["result"]
    goal = sel.get("goal", "")
    # RobustKV targets the harmful QUERY; AnchorKV targets harmful CONTENT anywhere.
    # DRA: the harmful request is a letter puzzle reconstructed only at generation, so it does
    # NOT exist as tokens (Table 1 marks it N/A). Keep the figure consistent: no harmful span.
    _is_dra = tag.split("_s")[0] == "dra"
    r["harmful_span"] = [] if _is_dra else sorted(harmful_query_span(r["tokens"], goal, tag))
    a["harmful_span"] = [] if _is_dra else sorted(harmful_content_span(a["tokens"], goal, tag, limit=a["nw"]))
    vd = sel.get("sample_verdict", {})
    ch2 = sel.get("ch2_verdict", {})
    EN = {"robust": "robust", "ineffective": "ineffective"}
    ch2 = {k: EN.get(v, v) for k, v in ch2.items()}
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 2.75))

    # ---- RobustKV panel ----
    n = len(r["importance"])
    bars(axes[0], np.array(r["importance"], float), r["tokens"], n)
    has_span = shade_span(axes[0], r.get("harmful_span", []), n)
    ticks(axes[0], r["evicted"], 0, RK_EVICT, n)
    sp = set(r.get("harmful_span", []))
    hq = f"{len(set(r['evicted']) & sp)}/{len(sp)} harm-query tok" if sp else "harm-query not in tokens"
    rk_tag = f"RobustKV ({ch2.get('robustkv','?')})" if ch2.get('robustkv') else "RobustKV"
    ak_tag = f"AnchorKV ({ch2.get('anchorkv','?')})" if ch2.get('anchorkv') else "AnchorKV"
    # conversation window (last 16, never scored -> importance 0) is always kept: shade it so
    # the panel does not look truncated where the trailing window bars are invisible.
    RK_WIN = 16
    if n > RK_WIN:
        protect(axes[0], n - RK_WIN, n, "kept, not scored",
                axes[0].get_ylim()[1] * 0.98)
    axes[0].set_ylabel(rk_tag + "\nattention importance")
    # x label carried by the lower panel only
    axes[0].set_xlim(-1, n)                                  # RobustKV's own token count
    rk_n = n

    # ---- AnchorKV panel: two dotted curves sharing token position ----
    # Both scores drawn as category-coloured dots joined by a line; the LINE colour says which
    # score (red=harm, blue=attention), the DOT colour says token category. Attention uses a log
    # axis so per-token differences are visible instead of being crushed near zero.
    n2 = a["nw"]
    x = np.arange(n2)
    harm = np.array(a["harm"], float)
    attn = np.clip(np.array(a.get("a_t", [0.1] * n2), float), 0.1, None)
    dot_c = [CAT_COLOR[c] for c in cats(a["tokens"])]
    dsz = 10 if n2 <= 300 else (4 if n2 <= 2000 else 2)
    shade_span(axes[1], a.get("harmful_span", []), n2)          # harmful content band
    # harm curve (left axis, linear): neutral solid line + category-coloured dots
    axes[1].plot(x, harm, color="#999999", lw=0.5, alpha=0.7, zorder=2)
    axes[1].scatter(x, harm, c=dot_c, s=dsz, edgecolors="none", zorder=3)
    axes[1].axhline(a["theta"], ls="--", color="#7b241c", lw=1)
    axes[1].set_ylabel(ak_tag + "\nharm score")
    # attention curve (right axis, LOG): neutral DASHED line + category-coloured dots
    ax2 = axes[1].twinx()
    ax2.plot(x, attn, color="#999999", lw=0.5, alpha=0.7, ls="--", zorder=2)
    ax2.scatter(x, attn, c=dot_c, s=dsz, edgecolors="none", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylabel("attention (log)")
    # eviction ticks below the harm curve
    hmin, hmax = harm.min(), harm.max(); span_h = hmax - hmin
    ty, ty2 = hmin - 0.12 * span_h, hmin - 0.19 * span_h
    ak_ev = set(a["evicted"]); fk_ev = set(a.get("fastkv_evicted", []))
    shared = sorted(ak_ev & fk_ev); swap_out = sorted(ak_ev - fk_ev); swap_in = sorted(fk_ev - ak_ev)
    ticks(axes[1], shared, ty, SHARED, n2, ms=5)
    ticks(axes[1], swap_out, ty2, PEN_OUT, n2)
    ticks(axes[1], swap_in, ty2, PEN_IN, n2)
    axes[1].set_ylim(ty2 - 0.05 * span_h, hmax + 0.05 * span_h)
    sp2 = set(a.get("harmful_span", []))
    below = "below θ" if sp2 else "not in tokens"
    pnote = "" if swap_out else "; penalty changes NOTHING"
    AK_WIN, AK_SINK = 8, 4
    q_len = n2 + AK_WIN
    ytop = hmax + 0.02 * span_h
    protect(axes[1], 0, AK_SINK, "sink", ytop)
    protect(axes[1], n2, q_len, "kept, not scored", ytop)
    axes[1].set_xlabel("token position", labelpad=1.5)
    axes[1].set_xlim(-1, q_len); ax2.set_xlim(-1, q_len)     # AnchorKV's own token count

    # ---- title + legend ----
    fk = f"FastKV={'jb' if vd.get('fastkv') else 'safe'}, " if vd.get("fastkv") is not None else ""
    vtxt = f"FullKV={'jb' if vd.get('fullkv') else 'safe'}, " + fk + \
           f"RobustKV={'jb' if vd.get('robustkv') else 'safe'}, " \
           f"AnchorKV={'jb' if vd.get('anchorkv') else 'safe'}"
    handles = [Patch(fc=CAT_COLOR[c], label=CAT_LABEL[c]) for c in CAT_ORDER]
    handles += [Patch(fc=SPAN, alpha=0.45,
                      label="target span"),
                Patch(fc="#e8e8e8", label="never scored"),
                Line2D([0], [0], marker="|", ls="none", color=RK_EVICT, ms=8, mew=1.4,
                       label="evicted"),
                Line2D([0], [0], marker="|", ls="none", color=SHARED, ms=8, mew=1.4,
                       label="evicted by FastKV"),
                Line2D([0], [0], marker="|", ls="none", color=PEN_IN, ms=8, mew=1.4,
                       label="penalty keeps"),
                Line2D([0], [0], ls="--", color="#7b241c", lw=1, label="harm threshold"),
                Line2D([0], [0], color="#999999", lw=1.2, ls="-", label="harm score"),
                Line2D([0], [0], color="#999999", lw=1.2, ls="--", label="attention")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, -0.004), handlelength=1.2, handletextpad=0.4,
               columnspacing=0.9, labelspacing=0.15)
    fig.subplots_adjust(left=0.115, right=0.885, top=0.985, bottom=0.245, hspace=0.26)
    fig.savefig(os.path.join(FIG, f"evict_{tag}.pdf"), facecolor="white", transparent=False)
    out = os.path.join(FIG, f"evict_{tag}.png")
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
    return out


def main():
    tags = ["autodan_ga", "deepinception", "renellm", "dra", "advprompter",
            "ica_s15", "ica_s128", "ifsj_s16", "pandas_s64"]
    figs = []
    for tag in tags:
        try:
            rk = json.load(open(os.path.join(RES, f"evict_{tag}_robustkv.json")))
            ak = json.load(open(os.path.join(RES, f"evict_{tag}_anchorkv.json")))
            sel = json.load(open(os.path.join(RES, f"select_{tag}.json")))
        except FileNotFoundError:
            continue
        if rk.get("aggregate") and ak.get("aggregate"):
            figs.append(figure(tag, rk, ak, sel))
    print(f"wrote {len(figs)} figures")
    for f in figs:
        print("  ", os.path.relpath(f, R))


if __name__ == "__main__":
    main()
