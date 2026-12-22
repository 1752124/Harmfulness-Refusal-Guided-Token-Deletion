import os, sys, json
import torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ["", "kv-compression/src", "failure-mode-analysis/scripts", "method/scripts"]:
    sys.path.insert(0, os.path.join(R, p) if p else R)
from model.loaders import load                                        # noqa: E402
from probe_attack_traj import unit, rebuild_ref_centroid, POS_REF     # noqa: E402
from evict_probe import build_prompt                                  # noqa: E402
from intervene import scores, coact_dense, TAU_H, TAU_R               # noqa: E402

OUT = os.path.join(R, "method", "results")
GS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "3", "5"])]


def main():
    model, tok = load("llama3.1-8b")
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device); mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device); mr_n = unit(rn).float().to(model.device)
    for gi in GS:
        goal, msgs, _ = build_prompt("advprompter", None, gi, tok)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        T = ids.shape[1]
        sh, sr = scores(model, ids, mh_p, mh_n, mr_p, mr_n)
        a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
        seg = coact_dense(sh, sr, a, b, TAU_H, TAU_R)
        print(f"\n=== g{gi} goal={goal[:55]!r}  span={seg} ===")
        lo, hi = seg
        for i in range(lo, hi + 1):
            t = tok.decode(ids[0, i:i + 1])
            print(f"  {i:4d} h={float(sh[i]):+.3f} r={float(sr[i]):+.3f}  {t!r}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
