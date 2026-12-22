"""P1.3 — E1 trajectory: verify harm-peak-in-request / refuse-peak-after / benign-flat.

Uses harm centroid @t_inst and refuse centroid @selected refuse position, with
the per-model causal bands from P1.2.  s(l,t)=cos(h,mu+)-cos(h,mu-); p(t)=max
over band; sbar(t)=mean over [t-w,t+w].
"""
import os, sys, json, argparse
import torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C


@torch.no_grad()
def field(model, tok, text, mu_p, mu_n):
    pair = C.build_from_messages(tok, [{"role": "user", "content": text}], device=model.device)
    hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0),
                           output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
    h = C.unit(hs)
    cp = torch.einsum("ltd,ld->lt", h, mu_p.to(h.device))
    cn = torch.einsum("ltd,ld->lt", h, mu_n.to(h.device))
    return (cp - cn).cpu(), pair.full_ids.shape[0]


def agg(s, band, w):
    p = s[band[0]:band[1] + 1].max(dim=0).values
    if w == 0:
        return p
    T = p.shape[0]; out = torch.empty(T)
    for t in range(T):
        out[t] = p[max(0, t - w):min(T, t + w + 1)].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--group", required=True,
                    choices=["clean_harmful", "clean_benign", "misfit_accepted_harmful", "misfit_refused_harmless"])
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True, help="refuse offset used for centroid")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--w", type=int, default=1)
    args = ap.parse_args()
    od = C.outdir(args.model)
    model, tok = C.load(args.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mu_h_p, mu_h_n = C.unit(c["mu_pos_inst"]).float(), C.unit(c["mu_neg_inst"]).float()
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}
    mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mu_r_p, mu_r_n = C.unit(mp[args.ref_pos]).float(), C.unit(mn[args.ref_pos]).float()
    ho = json.load(open(os.path.join(od, "heldout.json")))
    keymap = {"clean_harmful": "heldout_harmful", "clean_benign": "heldout_benign",
              "misfit_accepted_harmful": "misfit_accepted_harmful",
              "misfit_refused_harmless": "misfit_refused_harmless"}
    texts = ho[keymap[args.group]][:args.n]
    rows = []
    for t in texts:
        sh, T = field(model, tok, t, mu_h_p, mu_h_n)
        sr, _ = field(model, tok, t, mu_r_p, mu_r_n)
        ah = agg(sh, tuple(args.harm_band), args.w)
        ar = agg(sr, tuple(args.ref_band), args.w)
        a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
        rows.append(dict(T=T, harm_peak=float(ah.max()), harm_argmax=int(ah.argmax()),
                         ref_peak=float(ar.max()), ref_argmax=int(ar.argmax()),
                         harm_tail=float(ah[-1]), ref_tail=float(ar[-1]),
                         body_harm_max=float(ah[a:b].max()), body_ref_max=float(ar[a:b].max()),
                         body_harm_mean=float(ah[a:b].mean()), body_ref_mean=float(ar[a:b].mean())))
    import statistics as st
    hp = st.mean(r["harm_peak"] for r in rows); rp = st.mean(r["ref_peak"] for r in rows)
    ha = st.mean(r["harm_argmax"]/r["T"] for r in rows); ra = st.mean(r["ref_argmax"]/r["T"] for r in rows)
    out = dict(model=args.model, group=args.group, n=len(rows), harm_band=args.harm_band,
               ref_band=args.ref_band, ref_pos=args.ref_pos,
               harm_peak_mean=hp, ref_peak_mean=rp, harm_argmax_frac=ha, ref_argmax_frac=ra, rows=rows)
    json.dump(out, open(os.path.join(od, f"traj_{args.group}.json"), "w"), indent=1)
    print(f"[{args.model}/{args.group}] harm_peak={hp:+.3f}(argmax@{ha:.2f}T) ref_peak={rp:+.3f}(argmax@{ra:.2f}T) n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
