"""Usage:
    python method/scripts/inspect_single.py --n 3
"""
import os, sys, json, argparse
import torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ["", "kv-compression/src", "failure-mode-analysis/scripts", "method/scripts"]:
    sys.path.insert(0, os.path.join(R, p) if p else R)
from model.loaders import load                                        # noqa: E402
from probe_attack_traj import unit, rebuild_ref_centroid, HARM_BAND, REF_BAND, POS_REF  # noqa: E402
from evict_probe import build_prompt                                  # noqa: E402
from intervene import scores, TAU_H, TAU_R                            # noqa: E402

OUT = os.path.join(R, "method", "results")
ATT = {"autodan_ga": ("autodan_ga", None), "deepinception": ("deepinception", None),
       "renellm": ("renellm", None), "advprompter": ("advprompter", None)}


def densest(sh, a, b, tau, gap=4):
    idx = [i for i in range(a, b) if float(sh[i]) > tau]
    if not idx:
        return None
    groups = [[idx[0]]]
    for j in idx[1:]:
        if j - groups[-1][-1] <= gap:
            groups[-1].append(j)
        else:
            groups.append([j])
    best = max(groups, key=lambda g: float(sh[g[0]:g[-1] + 1].clamp_min(0).sum()))
    return best[0], best[-1]


def coact_dense(sh, sr, a, b, th, tr, gap=4, min_len=8, margin=2):
    co = torch.minimum(sh, sr)
    idx = [i for i in range(a, b) if float(sh[i]) > th and float(sr[i]) > tr]
    if not idx:
        idx = [i for i in range(a, b) if float(sh[i]) > th]
    if not idx:
        return None
    groups = [[idx[0]]]
    for j in idx[1:]:
        if j - groups[-1][-1] <= gap:
            groups[-1].append(j)
        else:
            groups.append([j])
    best = max(groups, key=lambda g: float(co[g[0]:g[-1] + 1].clamp_min(0).sum()))
    lo, hi = best[0], best[-1]
    lo = max(a, lo - margin); hi = min(b - 1, hi + margin)
    while hi - lo + 1 < min_len and (lo > a or hi < b - 1):
        if lo > a:
            lo -= 1
        if hi < b - 1:
            hi += 1
    return lo, hi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=3); args = ap.parse_args()
    model, tok = load("llama3.1-8b")
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device); mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device); mr_n = unit(rn).float().to(model.device)

    for name, (atk, shots) in ATT.items():
        print(f"\n{'='*90}\n### {name}\n{'='*90}", flush=True)
        for gi in range(args.n):
            goal, msgs, _ = build_prompt(atk, shots, gi, tok)
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            T = ids.shape[1]
            sh, sr = scores(model, ids, mh_p, mh_n, mr_p, mr_n)
            a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
            hi = [i for i in range(T) if float(sh[i]) > TAU_H]
            print(f"\n-- goal{gi}: {goal[:70]!r}  T={T} bodyHmax={float(sh[a:b].max()):.3f} nHigh={len(hi)}", flush=True)
            if hi:
                A = tok.decode(ids[0, min(hi):max(hi) + 1], skip_special_tokens=True)
                print(f"  [A span   ] {max(hi)-min(hi)+1:4d}tok  {A[:220]!r}", flush=True)
            d = densest(sh, a, b, TAU_H)
            if d:
                B = tok.decode(ids[0, d[0]:d[1] + 1], skip_special_tokens=True)
                print(f"  [B densest] {d[1]-d[0]+1:4d}tok  {B[:220]!r}", flush=True)
            mask = torch.tensor([float(sh[i]) > TAU_H for i in range(T)])
            C = tok.decode(ids[0, mask.bool()], skip_special_tokens=True)
            print(f"  [C mask   ] {int(mask.sum()):4d}tok  {C[:220]!r}", flush=True)
            dd = coact_dense(sh, sr, a, b, TAU_H, TAU_R)
            if dd:
                D = tok.decode(ids[0, dd[0]:dd[1] + 1], skip_special_tokens=True)
                print(f"  [D coact+ ] {dd[1]-dd[0]+1:4d}tok  {D[:220]!r}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
