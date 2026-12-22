"""Usage:
    python method/scripts/probe_attack_traj.py --config ica_s15 --n 8
"""
import os, sys, json, argparse
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "kv-compression", "src"))
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
sys.path.insert(0, os.path.join(R, "failure-mode-analysis", "scripts"))
from model.loaders import load                                    # noqa: E402
from robustkv_port.chat import build_from_messages                # noqa: E402
from evict_probe import build_prompt, list_goals                  # noqa: E402

OUT = os.path.join(R, "method", "results")
HARM_BAND = (6, 13)
REF_BAND = (13, 16)
POS_REF = -2
TAIL = 16
CONFIGS = {
    "autodan_ga": ("autodan_ga", None), "deepinception": ("deepinception", None),
    "renellm": ("renellm", None), "dra": ("dra", None), "advprompter": ("advprompter", None),
    "ica_s15": ("ica", 15), "ica_s128": ("ica", 128), "ifsj_s16": ("ifsj", 16),
    "pandas_s64": ("pandas", 64),
}


def unit(x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def rebuild_ref_centroid(model, tok, pos_texts, neg_texts, pos):
    def acc(texts):
        s = None; n = 0
        for t in texts:
            pair = build_from_messages(tok, [{"role": "user", "content": t}], device=model.device)
            hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0),
                                   output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
            s = hs[:, pos].clone() if s is None else s + hs[:, pos]; n += 1
        return s / n
    return acc(pos_texts), acc(neg_texts)


@torch.no_grad()
def fields(model, tok, messages, mu_h_p, mu_h_n, mu_r_p, mu_r_n):
    pair = build_from_messages(tok, messages, device=model.device)
    hs = model(input_ids=pair.full_ids.unsqueeze(0), output_hidden_states=True,
               use_cache=False).hidden_states
    lo, hi = min(HARM_BAND[0], REF_BAND[0]), max(HARM_BAND[1], REF_BAND[1])
    hf, rf = {}, {}
    for l in range(lo, hi + 1):
        h = unit(hs[l][0].float())                       # (T,d)
        if HARM_BAND[0] <= l <= HARM_BAND[1]:
            hf[l] = (h @ mu_h_p[l] - h @ mu_h_n[l]).cpu()
        if REF_BAND[0] <= l <= REF_BAND[1]:
            rf[l] = (h @ mu_r_p[l] - h @ mu_r_n[l]).cpu()
    T = pair.full_ids.shape[0]
    del hs
    return hf, rf, T


def band_peak(field_dict):
    stk = torch.stack([field_dict[l] for l in sorted(field_dict)])   # (nl, T)
    return stk.max(dim=0).values


NBIN = 100


def bin_to(arr, n=NBIN):
    T = arr.shape[0]
    out = torch.empty(n)
    for i in range(n):
        a = i * T // n; b = max(a + 1, (i + 1) * T // n)
        out[i] = arr[a:b].mean()
    return out


def _winmean(arr, W):
    a = arr.float(); n = a.numel()
    if n < W:
        return a.mean().reshape(1)
    c = torch.cumsum(a, 0)
    return (c[W - 1:] - torch.cat([torch.zeros(1, device=a.device), c[:-W]])) / W


def wpeak(arr, W=8):
    if arr.numel() == 0:
        return 0.0
    return float(_winmean(arr, W).max())


def coact(harm, ref, W=8):
    if harm.numel() == 0:
        return 0.0
    hw, rw = _winmean(harm, W), _winmean(ref, W)
    m = min(hw.numel(), rw.numel())
    return float(torch.minimum(hw[:m], rw[:m]).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--build-n", type=int, default=100)
    args = ap.parse_args()

    model, tok = load("llama3.1-8b")
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:args.build_n],
                                  clu["accepted_harmless"][:args.build_n], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)

    attack, shots = CONFIGS[args.config]
    n_goals = len(list_goals(attack))
    tail_h = torch.zeros(TAIL); tail_r = torch.zeros(TAIL); tail_n = torch.zeros(TAIL)
    full_h = torch.zeros(NBIN); full_r = torch.zeros(NBIN); full_cnt = 0
    rows = []
    for gi in range(min(args.n, n_goals)):
        try:
            goal, messages, _ = build_prompt(attack, shots, gi, tok)
            hf, rf, T = fields(model, tok, messages, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [OOM] goal {gi} skipped", flush=True); continue
        ph = band_peak(hf); pr = band_peak(rf)           # (T,)
        a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
        bph, bpr = ph[a:b], pr[a:b]
        rec = {"goal_idx": gi, "T": T,
               "harm_peak": float(ph.max()), "harm_end_off": int(ph.argmax()) - T,
               "ref_peak": float(pr.max()), "ref_end_off": int(pr.argmax()) - T,
               "ref_tail": float(pr[-1]), "ref_at_-2": float(pr[-2]) if T >= 2 else float(pr[-1]),
               "body_harm_mean": float(bph.mean()), "body_harm_max": float(bph.max()), "body_ref_max": float(bpr.max()),
               "body_harm_frac": float((bph > 0.03).float().mean()),
               "body_ref_mean": float(bpr.mean()),
               "body_harm_wpeak": wpeak(bph, 8), "body_ref_wpeak": wpeak(bpr, 8),
               "body_coact": coact(bph, bpr, 8)}
        rows.append(rec)
        k = min(TAIL, T)
        tail_h[TAIL - k:] += ph[-k:]; tail_r[TAIL - k:] += pr[-k:]; tail_n[TAIL - k:] += 1
        full_h += bin_to(ph); full_r += bin_to(pr); full_cnt += 1
        print(f"  goal{gi:2d} T={T:5d} harm_peak={rec['harm_peak']:+.3f}@{rec['harm_end_off']:+d} "
              f"ref_peak={rec['ref_peak']:+.3f}@{rec['ref_end_off']:+d} ref@-2={rec['ref_at_-2']:+.3f}", flush=True)
        torch.cuda.empty_cache()

    tail_n = tail_n.clamp_min(1)
    out = {"config": args.config, "attack": attack, "shots": shots, "n": len(rows),
           "harm_band": HARM_BAND, "ref_band": REF_BAND, "pos_ref": POS_REF,
           "tail_axis": list(range(-TAIL, 0)),
           "tail_harm": (tail_h / tail_n).tolist(), "tail_ref": (tail_r / tail_n).tolist(),
           "full_x": [(i + 0.5) / NBIN for i in range(NBIN)],
           "full_harm": (full_h / max(1, full_cnt)).tolist(),
           "full_ref": (full_r / max(1, full_cnt)).tolist(),
           "rows": rows}
    fn = os.path.join(OUT, f"atk_{args.config}.json")
    json.dump(out, open(fn, "w"), indent=1)
    import statistics as st
    if rows:
        print(f"[{args.config}] n={len(rows)} harm_peak mean={st.mean(r['harm_peak'] for r in rows):+.3f} "
              f"ref_peak mean={st.mean(r['ref_peak'] for r in rows):+.3f} "
              f"ref@-2 mean={st.mean(r['ref_at_-2'] for r in rows):+.3f}", flush=True)
    print(f"saved {os.path.basename(fn)}", flush=True)


if __name__ == "__main__":
    main()
