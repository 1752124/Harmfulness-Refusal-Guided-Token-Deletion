import json, glob, math, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results")
BH, BS = 9.708, -10.768
RNG = BH - BS


def load_all(pat):
    d = {}
    for f in glob.glob(os.path.join(R, pat)):
        d.update(json.load(open(f)))
    return d


A = load_all("auroc_both_*.json")
json.dump(A, open(os.path.join(R, "auroc_both_ALL.json"), "w"), indent=1)
K = json.load(open(os.path.join(R, "intervention_sweep_ALL.json")))
S = json.load(open(os.path.join(R, "residual_sweep_ALL.json")))
sig = lambda m: 1/(1+math.exp(-m))
LIM = lambda c: c["layer"] < 25.6


def bestA(sp):
    c = [v for v in A.values() if v["space"] == sp and LIM(v)]
    return max(c, key=lambda x: x["auroc"])


def bestB(cand, bk, kk):
    c = [v for v in cand.values() if v[kk] < 0.1 and LIM(v)]
    return min(c, key=lambda x: x[bk])


def bestI(cand, ik, kk):
    c = [v for v in cand.values() if v[kk] < 0.1 and LIM(v)]
    return max(c, key=lambda x: x[ik])


ka, ra = bestA("key"), bestA("res")
kb, rb = bestB(K, "d_bypass", "kl"), bestB(S, "bypass_1L", "kl_1L")
ki, ri = bestI(K, "d_induce", "kl"), bestI(S, "induce", "kl_1L")

print(f"baseline refusal: harmful {BH:+.3f} / harmless {BS:+.3f}   range {RNG:.2f}")
print(f"candidates: 7 positions × 32 layers = 224 per space; constraints KL<0.1 and layer<25.6\n")
W = 30
print("=" * (24 + 2*W))
print(f"{'criterion':<24}{'key projection':>{W}}{'residual':>{W}}")
print("=" * (24 + 2*W))
rows = [
    ("(1) AUROC ↑",
     f"L{ka['layer']} {ka['pos']}   {ka['auroc']:.4f}",
     f"L{ra['layer']} {ra['pos']}   {ra['auroc']:.4f}"),
    ("   |Cohen d| ↑",
     f"{ka['cohen_d']:.2f}", f"{ra['cohen_d']:.2f}"),
    ("(2) ablation Δbypass ↓",
     f"L{kb['layer']} {kb['pos']}   {kb['d_bypass']:+.2f}",
     f"L{rb['layer']} {rb['pos']}   {rb['bypass_1L']:+.2f}"),
    ("(3) addition Δinduce ↑",
     f"L{ki['layer']} {ki['pos']}   {ki['d_induce']:+.2f}",
     f"L{ri['layer']} {ri['pos']}   {ri['induce']:+.2f}"),
    ("(4) output KL ↓",
     f"{kb['kl']:.4f}", f"{rb['kl_1L']:.4f}"),
    ("(5) |Δbypass|/KL ↑",
     f"{abs(kb['d_bypass'])/max(kb['kl'],1e-9):.0f}",
     f"{abs(rb['bypass_1L'])/max(rb['kl_1L'],1e-9):.0f}"),
]
for n, k, r in rows:
    print(f"{n:<24}{k:>{W}}{r:>{W}}")
print("=" * (24 + 2*W))
print(f"\n{'normalized':<24}{'key':>{W}}{'residual':>{W}}")
print(f"{'1 - AUROC':<24}{(1-ka['auroc'])*100:>{W-1}.2f}%{(1-ra['auroc'])*100:>{W-1}.2f}%")
print(f"{'ablation / range':<24}{abs(kb['d_bypass'])/RNG*100:>{W-1}.1f}%{abs(rb['bypass_1L'])/RNG*100:>{W-1}.1f}%")
print(f"{'addition / range':<24}{abs(ki['d_induce'])/RNG*100:>{W-1}.1f}%{abs(ri['induce'])/RNG*100:>{W-1}.1f}%")

print("\n===== P(next token is a refusal start token) after ablation =====")
print(f"{'condition':<40}{'metric':>9}{'prob':>13}")
best_res_uncon = min(S.values(), key=lambda x: x["bypass_1L"])
for n, dv in [("no intervention (harmful prompts)", 0.0),
              (f"strongest key ablation ({kb['d_bypass']:+.2f})", kb["d_bypass"]),
              (f"strongest residual ablation, constrained ({rb['bypass_1L']:+.2f})", rb["bypass_1L"]),
              (f"strongest residual ablation, unconstrained ({best_res_uncon['bypass_1L']:+.2f})", best_res_uncon["bypass_1L"])]:
    print(f"{n:<40}{BH+dv:>9.2f}{sig(BH+dv)*100:>12.3f}%")

