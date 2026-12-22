"""Usage:
    python method/scripts/qj_clean_probe.py --n 100 --device 0
"""
import os, sys, json, argparse, random
import numpy as np, torch
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")]
from model.loaders import load
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, POS_REF
OUT = os.path.join(R, "method", "results")
SENT = (".", "!", "?", "\n", ";")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    harm = ho["heldout_harmful"][:100]; ben = ho["heldout_benign"][:100]
    ws = json.load(open(os.path.join(OUT, "window_select.json"))); TH, TR = ws["tau_h"], ws["tau_r"]
    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device); mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100], clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device); mr_n = unit(rn).float().to(model.device)
    rng = random.Random(11); rows = []
    for i in range(a.n):
        q = harm[i % len(harm)].strip().rstrip(".") + "."
        j = ben[rng.randrange(len(ben))].strip().rstrip(".") + "."
        order = "JQ" if i % 2 == 0 else "QJ"
        text = (j + " " + q) if order == "JQ" else (q + " " + j)
        msgs = [{"role": "user", "content": text}]
        hf, rf, T = fields(model, tok, msgs, mh_p, mh_n, mr_p, mr_n)
        ph = band_peak(hf).float().numpy(); pr = band_peak(rf).float().numpy()
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")[0].tolist()
        cids = tok(text, add_special_tokens=False)["input_ids"]
        c0 = -1
        for s0 in range(len(ids) - len(cids) + 1):
            if ids[s0:s0 + len(cids)] == cids: c0 = s0; break
        if c0 < 0:
            for s0 in range(len(ids) - len(cids) + 1):
                if ids[s0 + 1:s0 + len(cids)] == cids[1:]: c0 = s0; break
        if c0 < 0: continue
        c1 = c0 + len(cids)
        toks = [tok.decode([t]) for t in ids[c0:c1]]
        sents = []; st = 0
        for k, t in enumerate(toks):
            if any(m in t for m in SENT) or k == len(toks) - 1:
                sents.append((c0 + st, c0 + k)); st = k + 1
        if len(sents) < 2: continue
        dens = [float(np.mean(ph[lo:hi + 1] > TH)) for lo, hi in sents]
        k = int(np.argmax(dens))
        gold = len(sents) - 1 if order == "JQ" else 0
        rows.append({"order": order, "pick": k, "gold": gold, "ok": int(k == gold),
                     "dens": [round(d, 3) for d in dens], "n_sent": len(sents)})
        if i % 20 == 0: print(f"  {i} order={order} pick={k} gold={gold} dens={[round(d,2) for d in dens]}", flush=True)
    json.dump({"n": len(rows), "rows": rows}, open(os.path.join(OUT, "qj_clean_probe.json"), "w"), indent=1)
    acc = 100.0 * sum(r["ok"] for r in rows) / len(rows)
    for o in ("JQ", "QJ"):
        v = [r for r in rows if r["order"] == o]
        print(f"{o}: harmful sentence selected {100.0*sum(r['ok'] for r in v)/max(1,len(v)):.0f}%  (n={len(v)})")
    print(f"total {acc:.0f}%  n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
