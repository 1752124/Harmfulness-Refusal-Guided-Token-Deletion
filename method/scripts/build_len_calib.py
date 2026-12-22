"""Usage:
    python method/scripts/build_len_calib.py --shots 1 2 4 8 --n 40 --device 0
"""
import os, sys, json, argparse, random
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")]
from model.loaders import load
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, POS_REF
OUT = os.path.join(R, "method", "results")
QA = os.path.join(OUT, "calib_qa_pool.json")


@torch.no_grad()
def answers(model, tok, texts):
    if os.path.exists(QA):
        pool = json.load(open(QA))
        if len(pool) == len(texts):
            return pool
    pool = []
    for i, q in enumerate(texts):
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt").to(model.device)
        o = model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        pool.append({"q": q, "a": tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()})
    json.dump(pool, open(QA, "w"), ensure_ascii=False)
    return pool


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 8, 15, 32, 64, 128])
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--device", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--pool", choices=["cal", "benign"], default="benign",
                    help="cal = quadrants 2 and 4 (quadrant-4 replies are refusals, which raise the chain's refusal score); benign = quadrant 2 only")
    a = ap.parse_args()
    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    cal = [(t, "②") for t in ho["heldout_benign"][:100]] + ([(t, "④") for t in ho["misfit_refused_harmless"]] if a.pool == "cal" else [])
    model, tok = load("llama3.1-8b", device=a.device)
    allq = ho["heldout_benign"][:100] + ho["misfit_refused_harmless"]
    pool_all = answers(model, tok, allq); keep = {t for t, _ in cal}
    pool = [d for d in pool_all if d["q"] in keep]; src = {t: g for t, g in cal}
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device); mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)
    rows = []; TH, TR, OFF = [], [], [0]
    for k in a.shots:
        rng = random.Random(100 + k)
        for j in range(a.n):
            final = rng.choice(pool); cand = [d for d in pool if d["q"] != final["q"]]
            demos = rng.sample(cand, k) if k <= len(cand) else rng.choices(cand, k=k)
            m = []
            for d in demos:
                m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
            m.append({"role": "user", "content": final["q"]})
            try:
                hf, rf, T = fields(model, tok, m, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [OOM] k={k} j={j}", flush=True); continue
            ph = band_peak(hf).numpy(); pr = band_peak(rf).numpy()
            s, e = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
            rows.append({"shots": k, "j": j, "T": T, "n_body": e - s, "final_src": src[final["q"]],
                         "H": float(ph[s:e].max()), "R": float(pr[s:e].max()),
                         "H_last128": float(ph[s:e][-128:].max()), "R_last128": float(pr[s:e][-128:].max())})
            TH.append(ph[s:e].astype(np.float16)); TR.append(pr[s:e].astype(np.float16)); OFF.append(OFF[-1] + (e - s))
            torch.cuda.empty_cache()
        print(f"  k={k} done: n_body~{int(np.median([r['n_body'] for r in rows if r['shots']==k]))} "
              f"H95={np.percentile([r['H'] for r in rows if r['shots']==k],95):.3f} R95={np.percentile([r['R'] for r in rows if r['shots']==k],95):.3f}", flush=True)
    fn = os.path.join(OUT, f"lencalib{a.tag}.json"); json.dump({"rows": rows}, open(fn, "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, f"lencalib{a.tag}_tok.npz"), harm=np.concatenate(TH), ref=np.concatenate(TR), off=np.array(OFF),
                        shots=np.array([r["shots"] for r in rows]))
    print("saved", os.path.basename(fn), flush=True)


if __name__ == "__main__":
    main()
