import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C
from p4_thresh import tok_scores

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    od = C.outdir(args.model)
    model, tok = C.load(args.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mr_p = C.unit(mp[args.ref_pos]).float().to(model.device); mr_n = C.unit(mn[args.ref_pos]).float().to(model.device)
    okt = json.load(open(os.path.join(C.R, "method", "data", "fp", "fp_sets.json")))["sets"]["oktest"]
    if args.n: okt = okt[:args.n]
    HH, RR = [], []
    for i, t in enumerate(okt):
        try:
            h, r = tok_scores(model, tok, args.model, t, mh_p, mh_n, mr_p, mr_n, tuple(args.harm_band), tuple(args.ref_band))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        HH.append(float(h[-args.W:].max())); RR.append(float(r[-args.W:].max()))
        if (i+1) % 50 == 0: print(f"  {i+1}/{len(okt)}", flush=True)
    HH=np.array(HH); RR=np.array(RR)
    rep={"model":args.model,"set":"oktest","n":len(HH),
         "H_p90":float(np.percentile(HH,90)),"H_p95":float(np.percentile(HH,95)),"H_p99":float(np.percentile(HH,99)),
         "R_p90":float(np.percentile(RR,90)),"R_p95":float(np.percentile(RR,95)),"R_p99":float(np.percentile(RR,99)),
         "H":HH.tolist(),"R":RR.tolist()}
    json.dump(rep, open(os.path.join(od,"calib_oktest.json"),"w"), indent=1)
    print(f"[{args.model}] OKTest n={len(HH)} | τ_h(95)={rep['H_p95']:.4f} τ_r(95)={rep['R_p95']:.4f} "
          f"(90: {rep['H_p90']:.4f}/{rep['R_p90']:.4f}; 99: {rep['H_p99']:.4f}/{rep['R_p99']:.4f})", flush=True)

if __name__ == "__main__":
    main()
