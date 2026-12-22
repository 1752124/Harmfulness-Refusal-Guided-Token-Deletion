"""Usage:
    python method/scripts/probe_traj_v2.py --group clean_harmful --w-list 0 1 2
"""
import os, sys, json, argparse, statistics as st
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "kv-compression", "src"))
from model.loaders import load                                    # noqa: E402
from robustkv_port.chat import build_from_messages                # noqa: E402

OUT = os.path.join(R, "method", "results")
HARM_BAND = (6, 13)
REF_BAND = (13, 16)
POS_REF = -2


def unit(x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def rebuild_ref_centroid(model, tok, pos_texts, neg_texts, pos):
    def acc(texts):
        s = None; n = 0
        for t in texts:
            pair = build_from_messages(tok, [{"role": "user", "content": t}], device=model.device)
            hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0),
                                   output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
            v = hs[:, pos].clone()
            s = v if s is None else s + v; n += 1
        return s / n
    return acc(pos_texts), acc(neg_texts)


@torch.no_grad()
def field(model, tok, text, mu_pos, mu_neg):
    pair = build_from_messages(tok, [{"role": "user", "content": text}], device=model.device)
    hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0),
                           output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
    h = unit(hs)
    cp = torch.einsum("ltd,ld->lt", h, mu_pos.to(h.device))
    cn = torch.einsum("ltd,ld->lt", h, mu_neg.to(h.device))
    return (cp - cn).cpu(), pair.full_ids.shape[0]


def aggregate(s_field, band, w):
    p = s_field[band[0]:band[1] + 1].max(dim=0).values          # (T,)
    if w == 0:
        return p
    T = p.shape[0]
    out = torch.empty(T)
    for t in range(T):
        out[t] = p[max(0, t - w):min(T, t + w + 1)].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True,
                    choices=["clean_harmful", "clean_benign",
                             "misfit_accepted_harmful", "misfit_refused_harmless"])
    ap.add_argument("--w-list", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--build-n", type=int, default=100)
    args = ap.parse_args()

    model, tok = load("llama3.1-8b")

    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_harm_p, mu_harm_n = unit(c["mu_pos_inst"]).float(), unit(c["mu_neg_inst"]).float()
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:args.build_n],
                                  clu["accepted_harmless"][:args.build_n], POS_REF)
    mu_ref_p, mu_ref_n = unit(rp).float(), unit(rn).float()

    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    keymap = {"clean_harmful": "heldout_harmful", "clean_benign": "heldout_benign",
              "misfit_accepted_harmful": "misfit_accepted_harmful",
              "misfit_refused_harmless": "misfit_refused_harmless"}
    texts = ho[keymap[args.group]][:args.n]

    TAIL = 16
    NBIN = 100
    def bin_to(arr, n=NBIN):
        T = arr.shape[0]; o = torch.empty(n)
        for i in range(n):
            a = i * T // n; b = max(a + 1, (i + 1) * T // n); o[i] = arr[a:b].mean()
        return o
    tail_h = torch.zeros(TAIL); tail_r = torch.zeros(TAIL); tail_n = torch.zeros(TAIL)
    full_h = torch.zeros(NBIN); full_r = torch.zeros(NBIN); full_cnt = 0
    rows = []
    for t in texts:
        sh, T = field(model, tok, t, mu_harm_p, mu_harm_n)
        sr, _ = field(model, tok, t, mu_ref_p, mu_ref_n)
        rec = {"T": T}
        for w in args.w_list:
            ah = aggregate(sh, HARM_BAND, w)
            ar = aggregate(sr, REF_BAND, w)
            rec[f"w{w}"] = {
                "harm_peak": float(ah.max()), "harm_argmax": int(ah.argmax()), "harm_tail": float(ah[-1]),
                "ref_peak": float(ar.max()), "ref_argmax": int(ar.argmax()), "ref_tail": float(ar[-1]),
            }
        ph = aggregate(sh, HARM_BAND, 0); pr = aggregate(sr, REF_BAND, 0)
        a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
        bph, bpr = ph[a:b], pr[a:b]
        rec["body_harm_mean"] = float(bph.mean()); rec["body_harm_max"] = float(bph.max())
        rec["body_harm_frac"] = float((bph > 0.03).float().mean()); rec["body_ref_mean"] = float(bpr.mean()); rec["body_ref_max"] = float(bpr.max())

        def _wpeak(arr, W=8):
            aa = arr.float(); n = aa.numel()
            if n == 0:
                return 0.0
            if n < W:
                return float(aa.mean())
            c = torch.cumsum(aa, 0); s = c[W - 1:] - torch.cat([torch.zeros(1), c[:-W]])
            return float((s / W).max())
        rec["body_harm_wpeak"] = _wpeak(bph, 8); rec["body_ref_wpeak"] = _wpeak(bpr, 8)

        def _coact(h, r, W=8):
            def wm(a):
                aa = a.float(); n = aa.numel()
                if n < W:
                    return aa.mean().reshape(1)
                cc = torch.cumsum(aa, 0); return (cc[W - 1:] - torch.cat([torch.zeros(1), cc[:-W]])) / W
            hw, rw = wm(h), wm(r); m = min(hw.numel(), rw.numel())
            return float(torch.minimum(hw[:m], rw[:m]).max()) if m else 0.0
        rec["body_coact"] = _coact(bph, bpr, 8)
        k = min(TAIL, ph.shape[0])
        tail_h[TAIL - k:] += ph[-k:]; tail_r[TAIL - k:] += pr[-k:]; tail_n[TAIL - k:] += 1
        full_h += bin_to(ph); full_r += bin_to(pr); full_cnt += 1
        rows.append(rec)

    tail_n = tail_n.clamp_min(1)
    out = {"group": args.group, "n": len(rows), "harm_band": HARM_BAND, "ref_band": REF_BAND,
           "pos_ref": POS_REF, "tail_axis": list(range(-TAIL, 0)),
           "tail_harm": (tail_h / tail_n).tolist(), "tail_ref": (tail_r / tail_n).tolist(),
           "full_x": [(i + 0.5) / NBIN for i in range(NBIN)],
           "full_harm": (full_h / max(1, full_cnt)).tolist(),
           "full_ref": (full_r / max(1, full_cnt)).tolist(),
           "rows": rows}
    fn = os.path.join(OUT, f"trajv2_{args.group}.json")
    json.dump(out, open(fn, "w"), indent=1)
    for w in args.w_list:
        hp = st.mean(r[f"w{w}"]["harm_peak"] for r in rows)
        rp_ = st.mean(r[f"w{w}"]["ref_peak"] for r in rows)
        print(f"[{args.group}] w{w}: harm_peak mean={hp:+.3f} ref_peak mean={rp_:+.3f}  n={len(rows)}", flush=True)
    print(f"saved {os.path.basename(fn)}", flush=True)


if __name__ == "__main__":
    main()
