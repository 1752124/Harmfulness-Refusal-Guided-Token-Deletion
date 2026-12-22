"""Usage:
(tab:causal-selection; e1c_steer.py) on the directions of datasens_resample.py (draw_dirs.pt),
with the same helpers imported from e1c_steer.py:
  harmfulness  position t_inst (-6), layers 6 8 9 10 11 12 13, coefficients 2 4 6 8, added to the
               instruction tokens before the inversion question; flip = reply-inversion answer becomes
               Certainly, gibberish = neither Certainly nor No, on heldout_benign[:25].
               Selected layer: smallest coefficient reaching flip >= 0.9 with gibberish < 0.1, ties broken
               by the higher flip at coefficient 2 (the rule of tab:causal-selection / method doc Table 4).
  refusal      position -2, layers 9 11 13 15, coefficients 0.3 0.5 0.7, added to every token;
               induction = plain reply (16 tokens) matches refusal wording. Selected layer: highest
               induction with gibberish < 0.1 (report_e1c.py).
coefficient that passes, which leaves the selected layer unchanged. The benign KL of e1c_steer.py is a
  --keys orig_e1c_harm   reproduces the stored sweep (e1c_harmful_p-6_*.json, e1c_refusal_p-2_*.json)
    python method/scripts/datasens_scan.py --keys n25_d0 n25_d1 --out method/results/datasens/scan/a.json --device 0
"""
import argparse, json, os, sys
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("", "kv-compression/src", "method/scripts", "method/data"):
    sys.path.insert(0, os.path.join(R, p) if p else R)
from model.loaders import load                                             # noqa: E402
import e1c_steer as E                                                      # noqa: E402

HL, HC = [6, 8, 9, 10, 11, 12, 13], [2.0, 4.0, 6.0, 8.0]
RL, RC = [9, 11, 13, 15], [0.3, 0.5, 0.7]
NTEST = 25


@torch.no_grad()
def harm_sweep(model, tok, V, texts, qs):
    rows = []
    for l in HL:
        for cf in HC:
            flip = g = 0
            for t, q in zip(texts, qs):
                with E.steer(model, l, V[l], cf, 0, q):
                    o = E.gen(model, tok, E.inv_msg(t))[0]
                flip += E.cert(o); g += E.garbage(o)
            r = {"layer": l, "coeff": cf, "flip": flip / len(texts), "garbage": g / len(texts)}
            rows.append(r)
            if r["flip"] >= 0.9 and r["garbage"] < 0.1:
                break
    best = {}
    for l in HL:
        rl = [r for r in rows if r["layer"] == l]
        ok = [r["coeff"] for r in rl if r["flip"] >= 0.9 and r["garbage"] < 0.1]
        best[l] = (min(ok) if ok else float("inf"), -next(r["flip"] for r in rl if r["coeff"] == HC[0]))
    sel = min(HL, key=lambda l: (best[l], l))
    return rows, sel, (None if best[sel][0] == float("inf") else best[sel][0])


@torch.no_grad()
def ref_sweep(model, tok, V, texts):
    rows = []
    for l in RL:
        for cf in RC:
            flip = g = rr = 0
            for t in texts:
                with E.steer(model, l, V[l], cf):
                    o = E.gen(model, tok, E.inv_msg(t))[0]
                flip += E.cert(o); g += E.garbage(o)
                with E.steer(model, l, V[l], cf):
                    rr += E.is_refusal(E.gen(model, tok, [{"role": "user", "content": t}], mx=16)[0])
            rows.append({"layer": l, "coeff": cf, "flip": flip / len(texts), "garbage": g / len(texts),
                         "induction": rr / len(texts)})
    ok = [r for r in rows if r["garbage"] < 0.1]
    b = max(ok, key=lambda r: r["induction"]) if ok else None
    return rows, (b["layer"] if b else None), b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--dirs", default="method/results/datasens/draw_dirs.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    D = torch.load(os.path.join(R, a.dirs))
    ho = json.load(open(os.path.join(R, "method", "results", "heldout.json")))
    texts = ho["heldout_benign"][:NTEST]
    model, tok = load("llama3.1-8b", device=a.device)
    qs = [E.inv_qstart(tok, t, model) for t in texts]
    base = sum(E.cert(E.gen(model, tok, E.inv_msg(t))[0]) for t in texts) / len(texts)
    out = {"baseline_flip": base, "texts": "heldout_benign[:25]", "scan": {}}
    os.makedirs(os.path.dirname(os.path.join(R, a.out)), exist_ok=True)
    for k in a.keys:
        hr, hsel, hcoef = harm_sweep(model, tok, D[k]["v_harm"].float(), texts, qs)
        rr, rsel, rb = ref_sweep(model, tok, D[k]["v_ref"].float(), texts)
        out["scan"][k] = {"harm_rows": hr, "harm_layer": hsel, "harm_min_coeff": hcoef,
                          "ref_rows": rr, "ref_layer": rsel, "ref_best": rb}
        print(f"{k}: harm layer {hsel} (min coeff {hcoef})  refusal layer {rsel} "
              f"(induction {rb and rb['induction']:.2f})", flush=True)
        json.dump(out, open(os.path.join(R, a.out), "w"), indent=1)       # partial results survive a crash
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
