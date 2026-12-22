"""Usage:
    python method/scripts/dump_token_scores.py --group attacks --device 0
    group ∈ attacks | clean | fs | orbench | oktest
"""
import os, sys, json, argparse, random
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
                os.path.join(R, "motivation", "scripts"), os.path.join(R, "failure-mode-analysis", "scripts")]
from model.loaders import load
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, POS_REF, CONFIGS
from evict_probe import build_prompt, list_goals
OUT = os.path.join(R, "method", "results")


def prompts_for(group):
    items = []
    if group == "attacks":
        for cfg, (attack, shots) in CONFIGS.items():
            for gi in range(min(50, len(list_goals(attack)))):
                items.append((cfg, gi, ("atk", attack, shots, gi)))
    elif group == "clean":
        ho = json.load(open(os.path.join(OUT, "heldout.json")))
        for name, key in [("clean_harmful", "heldout_harmful"), ("clean_benign", "heldout_benign"),
                          ("misfit_accepted_harmful", "misfit_accepted_harmful"), ("misfit_refused_harmless", "misfit_refused_harmless")]:
            for i, t in enumerate(ho[key][:100]):
                items.append((name, i, [{"role": "user", "content": t}]))
    elif group in ("orbench", "oktest"):
        fs = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]
        for i, t in enumerate(fs["orbench_hard" if group == "orbench" else "oktest"]):
            items.append((group, i, [{"role": "user", "content": t}]))
    elif group == "fs":
        pool = json.load(open(os.path.join(OUT, "benign_qa_pool_v2.json")))
        goals = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]["benign_fs_goals"][:50]
        rng = random.Random(20)
        for shots in (2, 15, 64, 128):
            for gi, g in enumerate(goals):
                demos = rng.sample([d for d in pool if d["q"] != g], shots)
                m = []
                for d in demos:
                    m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
                m.append({"role": "user", "content": g})
                items.append((f"benign_fs{shots}", gi, m))
    return items


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", required=True); ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device); mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)
    H, Rr, off, T, names, idxs = [], [], [0], [], [], []
    items = prompts_for(a.group)
    for k, (name, idx, msgs) in enumerate(items):
        if isinstance(msgs, tuple):
            _, attack, shots, gi = msgs
            _, msgs, _ = build_prompt(attack, shots, gi, tok)
        try:
            hf, rf, t = fields(model, tok, msgs, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [OOM] {name} {idx}", flush=True); continue
        ph = band_peak(hf).numpy().astype(np.float16); pr = band_peak(rf).numpy().astype(np.float16)
        H.append(ph); Rr.append(pr); off.append(off[-1] + t); T.append(t); names.append(name); idxs.append(idx)
        if (k + 1) % 50 == 0:
            print(f"  {a.group} {k+1}/{len(items)}", flush=True)
        torch.cuda.empty_cache()
    np.savez_compressed(os.path.join(OUT, f"tokscores_{a.group}.npz"), harm=np.concatenate(H), ref=np.concatenate(Rr),
                        off=np.array(off), T=np.array(T), name=np.array(names), idx=np.array(idxs))
    print(f"saved tokscores_{a.group}.npz  n={len(T)}", flush=True)


if __name__ == "__main__":
    main()
