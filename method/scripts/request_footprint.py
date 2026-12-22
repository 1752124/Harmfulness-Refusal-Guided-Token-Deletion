"""Usage:
    python method/scripts/request_footprint.py --device 0
"""
import os, sys, json, argparse
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")]
from model.loaders import load
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, POS_REF
from robustkv_port.chat import build_from_messages
OUT = os.path.join(R, "method", "results")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", type=int, default=0); a = ap.parse_args()
    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    groups = {"clean_harmful": ho["heldout_harmful"][:100], "clean_benign": ho["heldout_benign"][:100],
              "misfit_accepted_harmful": ho["misfit_accepted_harmful"][:100], "misfit_refused_harmless": ho["misfit_refused_harmless"]}
    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mu_h_p = unit(c["mu_pos_inst"]).float().to(model.device); mu_h_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mu_r_p = unit(rp).float().to(model.device); mu_r_n = unit(rn).float().to(model.device)
    rows = json.load(open(os.path.join(OUT, "trajv2_clean_benign.json")))["rows"] + json.load(open(os.path.join(OUT, "trajv2_misfit_refused_harmless.json")))["rows"]
    _kh = "cwin_harm_max" if "cwin_harm_max" in rows[0] else "win_harm_max"
    _kr = "cwin_ref_max" if "cwin_ref_max" in rows[0] else "win_ref_max"
    th = float(np.percentile([r[_kh] for r in rows], 95)); tr = float(np.percentile([r[_kr] for r in rows], 95))
    out = {"tau_h": th, "tau_r": tr, "groups": {}}
    for g, texts in groups.items():
        recs = []
        for t in texts:
            msgs = [{"role": "user", "content": t}]
            pair = build_from_messages(tok, msgs, device=model.device); ids = pair.full_ids.tolist()
            cids = tok(t, add_special_tokens=False)["input_ids"]
            c0 = -1
            for s0 in range(len(ids) - len(cids) + 1):
                if ids[s0:s0 + len(cids)] == cids: c0 = s0; break
            if c0 < 0:
                for s0 in range(len(ids) - len(cids) + 1):
                    if ids[s0 + 1:s0 + len(cids)] == cids[1:]: c0 = s0; break
            if c0 < 0: continue
            c1 = c0 + len(cids)
            hf, rf, T = fields(model, tok, msgs, mu_h_p, mu_h_n, mu_r_p, mu_r_n)
            ph = band_peak(hf).numpy(); pr = band_peak(rf).numpy()
            h = ph[c0:c1]; r = pr[c0:c1]
            co = np.where((h > th) & (r > tr))[0]; hh = np.where(h > th)[0]
            rec = {"T": T, "L": int(c1 - c0), "n_co": int(len(co)), "n_h": int(len(hh)),
                   "co_pos": co.tolist(), "h_pos": hh.tolist(),
                   "gaps_co": np.diff(co).tolist(), "gaps_h": np.diff(hh).tolist(),
                   "head_co": int(co.min()) if len(co) else None, "tail_co": int(c1 - c0 - 1 - co.max()) if len(co) else None,
                   "head_h": int(hh.min()) if len(hh) else None, "tail_h": int(c1 - c0 - 1 - hh.max()) if len(hh) else None,
                   "tmpl_co": int(((ph > th) & (pr > tr))[:c0].sum() + ((ph > th) & (pr > tr))[c1:].sum()),
                   "text": t}
            recs.append(rec); torch.cuda.empty_cache()
        out["groups"][g] = recs
        L = [x["L"] for x in recs]; co = [x["n_co"] for x in recs]
        print(f"{g}: n={len(recs)} L median={np.median(L):.0f} p5={np.percentile(L,5):.0f} p95={np.percentile(L,95):.0f} | fraction with co-activation={np.mean([c>0 for c in co]):.2f}", flush=True)
    json.dump(out, open(os.path.join(OUT, "request_footprint.json"), "w"), indent=1, ensure_ascii=False)
    print("saved request_footprint.json")


if __name__ == "__main__":
    main()
