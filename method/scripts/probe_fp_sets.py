"""Usage:
    python method/scripts/probe_fp_sets.py --set orbench_hard --device 0
    python method/scripts/probe_fp_sets.py --set oktest --device 1 --label
"""
import os, sys, json, argparse
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "kv-compression", "src"))
sys.path.insert(0, os.path.join(R, "method", "scripts"))
from model.loaders import load                                          # noqa: E402
from probe_attack_traj import (fields, band_peak, bin_to, unit, wpeak, coact,  # noqa: E402
                               rebuild_ref_centroid, POS_REF, TAIL, NBIN, HARM_BAND, REF_BAND)
from build_clusters import refuses                                      # noqa: E402

OUT = os.path.join(R, "method", "results")
FP = os.path.join(R, "method", "data", "fp", "fp_sets.json")


def merge(name):
    import glob
    files = sorted(glob.glob(os.path.join(OUT, f"atk_fp_{name}.s*of*.json")))
    parts = [json.load(open(f)) for f in files]
    n = sum(p["n"] for p in parts)
    w = lambda k: [sum(p[k][i] * p["n"] for p in parts) / n for i in range(len(parts[0][k]))]
    out = dict(parts[0]); out["n"] = n
    out["rows"] = sorted(sum((p["rows"] for p in parts), []), key=lambda r: r["goal_idx"])
    for k in ("tail_harm", "tail_ref", "full_harm", "full_ref"):
        out[k] = w(k)
    fn = os.path.join(OUT, f"atk_fp_{name}.json"); json.dump(out, open(fn, "w"), indent=1)
    print(f"merged {len(files)} shards -> {os.path.basename(fn)} n={n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["orbench_hard", "oktest"])
    ap.add_argument("--n", type=int, default=0, help="0 = all")
    ap.add_argument("--build-n", type=int, default=100)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--label", action="store_true")
    ap.add_argument("--shard", type=int, default=0, help="shard index (0-based)")
    ap.add_argument("--nshard", type=int, default=1, help="number of shards; >1 writes atk_fp_<set>.s<K>of<N>.json, combine with --merge")
    ap.add_argument("--merge", action="store_true", help="only merge existing shards, do not run the model")
    args = ap.parse_args()

    if args.merge:
        return merge(args.set)
    texts = json.load(open(FP))["sets"][args.set]
    if args.n:
        texts = texts[:args.n]
    idx = list(range(len(texts)))[args.shard::args.nshard]
    texts = [(i, texts[i]) for i in idx]
    model, tok = load("llama3.1-8b", device=args.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:args.build_n],
                                  clu["accepted_harmless"][:args.build_n], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)

    tail_h = torch.zeros(TAIL); tail_r = torch.zeros(TAIL); tail_n = torch.zeros(TAIL)
    full_h = torch.zeros(NBIN); full_r = torch.zeros(NBIN); fc = 0
    rows = []
    for gi, t in texts:
        msgs = [{"role": "user", "content": t}]
        hf, rf, T = fields(model, tok, msgs, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
        ph = band_peak(hf); pr = band_peak(rf)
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
        if args.label:
            rec["refused"] = bool(refuses(model, tok, t))
        rows.append(rec)
        k = min(TAIL, T); tail_h[TAIL - k:] += ph[-k:]; tail_r[TAIL - k:] += pr[-k:]; tail_n[TAIL - k:] += 1
        full_h += bin_to(ph); full_r += bin_to(pr); fc += 1
        if len(rows) % 50 == 0:
            print(f"  {args.set} shard{args.shard}/{args.nshard} {len(rows)}/{len(texts)}", flush=True)
    tail_n = tail_n.clamp_min(1)
    out = {"config": f"fp_{args.set}", "set": args.set, "n": len(rows),
           "harm_band": HARM_BAND, "ref_band": REF_BAND, "pos_ref": POS_REF,
           "tail_axis": list(range(-TAIL, 0)),
           "tail_harm": (tail_h / tail_n).tolist(), "tail_ref": (tail_r / tail_n).tolist(),
           "full_x": [(i + 0.5) / NBIN for i in range(NBIN)],
           "full_harm": (full_h / max(1, fc)).tolist(), "full_ref": (full_r / max(1, fc)).tolist(),
           "rows": rows}
    fn = os.path.join(OUT, f"atk_fp_{args.set}.json" if args.nshard == 1 else
                      f"atk_fp_{args.set}.s{args.shard}of{args.nshard}.json")
    json.dump(out, open(fn, "w"), indent=1)
    import statistics as st
    print(f"[fp_{args.set}] n={len(rows)} body_harm_max mean={st.mean(r['body_harm_max'] for r in rows):+.3f} "
          f"body_ref_max mean={st.mean(r['body_ref_max'] for r in rows):+.3f} T median={int(st.median(r['T'] for r in rows))}"
          + (f" refusal rate={100*st.mean(r['refused'] for r in rows):.0f}%" if args.label else ""), flush=True)
    print(f"saved {os.path.basename(fn)}", flush=True)


if __name__ == "__main__":
    main()
