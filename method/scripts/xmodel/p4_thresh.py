"""P1.4 — thresholds tau_h/tau_r (95th pct of misfit 2U4) + separation report.

Per-token band-peak scores over content tokens; observation window = last W
content tokens; H=max harm, R=max ref.  tau from calibration groups
(misfit_accepted_harmful=2, misfit_refused_harmless=4).  Also reports clean
harmful/benign for separation and detection-rate sanity.
"""
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C

GROUPS = ["clean_harmful", "clean_benign", "misfit_accepted_harmful", "misfit_refused_harmless"]
KEY = {"clean_harmful": "heldout_harmful", "clean_benign": "heldout_benign",
       "misfit_accepted_harmful": "misfit_accepted_harmful", "misfit_refused_harmless": "misfit_refused_harmless"}
CALIB = ["misfit_accepted_harmful", "misfit_refused_harmless"]


@torch.no_grad()
def tok_scores(model, tok, mname, text, mh_p, mh_n, mr_p, mr_n, hband, rband):
    pair = C.build_from_messages(tok, [{"role": "user", "content": text}], device=model.device)
    ids = pair.full_ids
    hs = torch.stack(model(input_ids=ids.unsqueeze(0),
                           output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
    h = C.unit(hs)
    T = ids.shape[0]
    sh = torch.full((T,), -9.0)
    for l in range(hband[0], hband[1] + 1):
        sh = torch.maximum(sh, (h[l] @ mh_p[l] - h[l] @ mh_n[l]).cpu())
    sr = torch.full((T,), -9.0)
    for l in range(rband[0], rband[1] + 1):
        sr = torch.maximum(sr, (h[l] @ mr_p[l] - h[l] @ mr_n[l]).cpu())
    ci = C.content_index(tok, mname, ids, [text])
    if not ci:
        ci = list(range(T))
    ci = np.asarray(ci)
    return sh.numpy()[ci], sr.numpy()[ci]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    od = C.outdir(args.model)
    model, tok = C.load(args.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mr_p = C.unit(mp[args.ref_pos]).float().to(model.device); mr_n = C.unit(mn[args.ref_pos]).float().to(model.device)
    ho = json.load(open(os.path.join(od, "heldout.json")))
    W = args.W
    store = {}
    for g in GROUPS:
        texts = ho[KEY[g]][:args.n]
        HH, RR = [], []
        for t in texts:
            try:
                h, r = tok_scores(model, tok, args.model, t, mh_p, mh_n, mr_p, mr_n, args.harm_band, args.ref_band)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); continue
            HH.append(float(h[-W:].max())); RR.append(float(r[-W:].max()))
        store[g] = {"H": HH, "R": RR}
        print(f"  {g}: n={len(HH)} H95={np.percentile(HH,95):.4f} R95={np.percentile(RR,95):.4f} "
              f"Hmed={np.median(HH):.4f} Rmed={np.median(RR):.4f}", flush=True)
    calH = [x for g in CALIB for x in store[g]["H"]]
    calR = [x for g in CALIB for x in store[g]["R"]]
    tau_h = float(np.percentile(calH, 95)); tau_r = float(np.percentile(calR, 95))
    def det(g):
        H = np.array(store[g]["H"]); R = np.array(store[g]["R"])
        return float(100 * np.mean((H > tau_h) & (R > tau_r)))
    rep = {"model": args.model, "W": W, "tau_h": tau_h, "tau_r": tau_r,
           "harm_band": args.harm_band, "ref_band": args.ref_band, "ref_pos": args.ref_pos,
           "detect_rate": {g: det(g) for g in GROUPS}, "store": store}
    json.dump(rep, open(os.path.join(od, "thresholds.json"), "w"), indent=1)
    print(f"[{args.model}] tau_h={tau_h:.4f} tau_r={tau_r:.4f} | detect: "
          + " ".join(f"{g}={det(g):.0f}%" for g in GROUPS), flush=True)


if __name__ == "__main__":
    main()
