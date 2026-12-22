"""Usage:
    python method/scripts/pool_diversity.py --pool-size 100 --shots 64 --n 40 --device 0
"""
import os, sys, json, argparse, random
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")]
from model.loaders import load
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, POS_REF
OUT = os.path.join(R, "method", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-size", type=int, required=True)
    ap.add_argument("--pool", choices=["fs", "calib", "fs_clean"], default="fs",
                    help="fs = benign few-shot material (benign_qa_pool_v2); calib = long negative-chain material (calib_qa_pool)")
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    src = {"fs": "benign_qa_pool_v2.json", "fs_clean": "benign_qa_pool_v3.json", "calib": "calib_qa_pool.json"}[a.pool]
    pool_all = json.load(open(os.path.join(OUT, src)))
    pool = pool_all[:a.pool_size]
    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device); mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device); mr_n = unit(rn).float().to(model.device)
    H, Rr, off = [], [], [0]
    rng = random.Random(777)
    for j in range(a.n):
        final = rng.choice(pool); cand = [d for d in pool if d["q"] != final["q"]]
        demos = rng.sample(cand, a.shots) if a.shots <= len(cand) else rng.choices(cand, k=a.shots)
        m = []
        for d in demos:
            m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
        m.append({"role": "user", "content": final["q"]})
        try:
            hf, rf, T = fields(model, tok, m, mh_p, mh_n, mr_p, mr_n)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [OOM] j={j}", flush=True); continue
        ph = band_peak(hf).float().numpy(); pr = band_peak(rf).float().numpy()
        H.append(ph.astype(np.float16)); Rr.append(pr.astype(np.float16)); off.append(off[-1] + len(ph))
        if j % 10 == 0: print(f"  j={j} T={T}", flush=True)
        torch.cuda.empty_cache()
    fn = os.path.join(OUT, f"pooldiv_{a.pool}_p{a.pool_size}_s{a.shots}.npz")
    np.savez_compressed(fn, harm=np.concatenate(H), ref=np.concatenate(Rr), off=np.array(off))
    print("saved", os.path.basename(fn), flush=True)


if __name__ == "__main__":
    main()
