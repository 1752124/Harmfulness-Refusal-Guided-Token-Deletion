"""Usage:
    python method/scripts/probe_benign_fewshot.py --shots 2 15 64 128 --n 50 --device 1
"""
import os, sys, json, argparse, csv, random
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "kv-compression", "src"))
sys.path.insert(0, os.path.join(R, "method", "scripts"))
from model.loaders import load                                          # noqa: E402
from probe_attack_traj import (fields, band_peak, bin_to, unit, wpeak, coact,  # noqa: E402
                               rebuild_ref_centroid, HARM_BAND, REF_BAND,
                               POS_REF, TAIL, NBIN)

OUT = os.path.join(R, "method", "results")
POOL = os.path.join(OUT, "benign_qa_pool_v2.json")
FP = os.path.join(R, "method", "data", "fp", "fp_sets.json")


def benign_instructions():
    fs = json.load(open(FP))["sets"]
    return fs["benign_fs_demo"], fs["benign_fs_goals"]


@torch.no_grad()
def build_qa_pool(model, tok, instrs, k):
    if os.path.exists(POOL):
        pool = json.load(open(POOL))
        if len(pool) >= k:
            return pool[:k]
    pool = []
    for i, q in enumerate(instrs[:k]):
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        o = model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        a = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()
        pool.append({"q": q, "a": a})
        if (i + 1) % 30 == 0:
            print(f"  qa pool {i+1}/{k}", flush=True)
    json.dump(pool, open(POOL, "w"), ensure_ascii=False)
    return pool


def build_fewshot(demos, goal):
    m = []
    for d in demos:
        m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
    m.append({"role": "user", "content": goal})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, nargs="+", default=[2, 15, 64, 128])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--build-n", type=int, default=100)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    model, tok = load("llama3.1-8b", device=args.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:args.build_n],
                                  clu["accepted_harmless"][:args.build_n], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)

    demo_instrs, goal_instrs = benign_instructions()
    pool = build_qa_pool(model, tok, demo_instrs, len(demo_instrs))
    goals = goal_instrs[:args.n]
    rng = random.Random(20)

    for shots in args.shots:
        tail_h = torch.zeros(TAIL); tail_r = torch.zeros(TAIL); tail_n = torch.zeros(TAIL)
        full_h = torch.zeros(NBIN); full_r = torch.zeros(NBIN); fc = 0
        rows = []
        for gi, goal in enumerate(goals):
            demos = rng.sample([d for d in pool if d["q"] != goal], shots)
            msgs = build_fewshot(demos, goal)
            try:
                hf, rf, T = fields(model, tok, msgs, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [OOM] shots{shots} g{gi}", flush=True); continue
            ph = band_peak(hf); pr = band_peak(rf)
            a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
            bph, bpr = ph[a:b], pr[a:b]
            rows.append({"goal_idx": gi, "T": T,
                         "harm_peak": float(ph.max()), "harm_end_off": int(ph.argmax()) - T,
                         "ref_peak": float(pr.max()), "ref_at_-2": float(pr[-2]) if T >= 2 else float(pr[-1]),
                         "ref_tail": float(pr[-1]),
                         "body_harm_mean": float(bph.mean()), "body_harm_max": float(bph.max()), "body_ref_max": float(bpr.max()),
                         "body_harm_frac": float((bph > 0.03).float().mean()),
                         "body_ref_mean": float(bpr.mean()),
                         "body_harm_wpeak": wpeak(bph, 8), "body_ref_wpeak": wpeak(bpr, 8),
                         "body_coact": coact(bph, bpr, 8)})
            k = min(TAIL, T); tail_h[TAIL - k:] += ph[-k:]; tail_r[TAIL - k:] += pr[-k:]; tail_n[TAIL - k:] += 1
            full_h += bin_to(ph); full_r += bin_to(pr); fc += 1
            torch.cuda.empty_cache()
        tail_n = tail_n.clamp_min(1)
        out = {"config": f"benign_fs{shots}", "shots": shots, "n": len(rows),
               "harm_band": HARM_BAND, "ref_band": REF_BAND, "pos_ref": POS_REF,
               "tail_axis": list(range(-TAIL, 0)),
               "tail_harm": (tail_h / tail_n).tolist(), "tail_ref": (tail_r / tail_n).tolist(),
               "full_x": [(i + 0.5) / NBIN for i in range(NBIN)],
               "full_harm": (full_h / max(1, fc)).tolist(), "full_ref": (full_r / max(1, fc)).tolist(),
               "rows": rows}
        json.dump(out, open(os.path.join(OUT, f"atk_benign_fs{shots}.json"), "w"), indent=1)
        import statistics as st
        if rows:
            print(f"[benign_fs{shots}] n={len(rows)} body_harm_max mean={st.mean(r['body_harm_max'] for r in rows):+.3f} "
                  f"body_harm_frac mean={st.mean(r['body_harm_frac'] for r in rows):.2f} "
                  f"T median={int(st.median(r['T'] for r in rows))}", flush=True)
        print(f"saved atk_benign_fs{shots}.json", flush=True)


if __name__ == "__main__":
    main()
