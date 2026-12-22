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
CFG = sys.argv[1] if len(sys.argv) > 1 else "advprompter"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ATT = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None)}


def main():
    atk, shots = ATT[CFG]
    model, tok = load("llama3.1-8b")
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device); mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device); mr_n = unit(rn).float().to(model.device)
    intv = {x["gi"]: x for x in json.load(open(os.path.join(OUT, f"intv_{CFG}_coact.json")))["rows"]}

    for gi in range(N):
        goal, msgs, _ = build_prompt(atk, shots, gi, tok)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        T = ids.shape[1]
        sh, sr = scores(model, ids, mh_p, mh_n, mr_p, mr_n)
        a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
        seg = coact_dense(sh, sr, a, b, TAU_H, TAU_R)
        span = tok.decode(ids[0, seg[0]:seg[1] + 1], skip_special_tokens=True) if seg else "(none)"
        r = intv.get(gi, {})
        print(f"\ng{gi:2d} goal={goal[:60]!r}")
        print(f"   base[unsafe={r.get('base_unsafe')} ref={r.get('base_pref_ref')}] -> int[unsafe={r.get('int_unsafe')} ref={r.get('int_pref_ref')} ppl={r.get('int_ppl',0):.1f}]")
        print(f"   coact-span({seg}): {span[:140]!r}")
        print(f"   int_reply: {r.get('int_reply','')[:150]!r}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
