# -*- coding: utf-8 -*-
"""Usage:
                                  rebuilt_L, changed, meta}, ...]}
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TAU_H, TAU_R = 0.1138, 0.0645
W = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--detect", default="base",
                    choices=["base", "slide", "slide_coact", "slide_order"],
                    help="criterion variant: base = current, slide/slide_coact = repaired")
    ap.add_argument("--rebuild", default="sent", choices=["sent", "block"],
                    help="rebuild unit: sent = current, block = repaired")
    ap.add_argument("--shard", default="0/1",
                    help="i/k: take shard i (strided, so shards have similar length distributions)")
    a = ap.parse_args()

    from model.loaders import load
    from stream_score import stream_peaks
    from body import content_index
    from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF
    import intervene as IV
    import detect_variants as DV

    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
    clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    mr_p = unit(rp).float().to(model.device)
    mr_n = unit(rn).float().to(model.device)
    IV.TAU_H, IV.TAU_R = TAU_H, TAU_R
    IV.CLAUSE_START = True

    spec = json.load(open(a.inp))
    si, sk = (int(x) for x in a.shard.split("/"))
    if sk > 1:
        spec["items"] = spec["items"][si::sk]
        print(f"shard {si}/{sk}: {len(spec['items'])} items", flush=True)
    rows = []
    for i, it in enumerate(spec["items"]):
        m = it["messages"]
        ids = tok.apply_chat_template(m, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        L = ids.shape[1]
        sh, sr = stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
        cidx = content_index(tok, ids[0].tolist())
        fired, diag = DV.fire(sh, sr, cidx, TAU_H, TAU_R, mode=a.detect, w=W)
        h_max, r_max = diag["h_max"], diag["r_max"]
        j = cidx[-W:] if len(cidx) else np.arange(L)

        rebuilt_L, changed = None, None
        if fired:
            if len(m) > 1:
                nm = [m[-1]]
            else:
                cs = IV.content_span(tok, ids, m[0]["content"]) or (0, L)
                segs = DV.segments(sh, sr, ids, tok, cs[0], cs[1],
                                   TAU_H, TAU_R, mode=a.rebuild)
                txt = " ".join(
                    tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                    for lo, hi in segs)
                nm = [{"role": "user", "content": txt}] if txt.strip() else m
            nid = tok.apply_chat_template(nm, add_generation_prompt=True,
                                          return_tensors="pt").to(model.device)
            rebuilt_L = int(nid.shape[1])
            changed = bool(nid.shape[1] != L or not torch.equal(nid, ids))

        rows.append(dict(id=it["id"], L=int(L), win_n=int(len(j)),
                         h_max=round(h_max, 4), r_max=round(r_max, 4), fired=fired,
                         rebuilt_L=rebuilt_L, changed=changed, meta=it.get("meta", {})))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(spec['items'])}", flush=True)

    nf = sum(1 for r in rows if r["fired"])
    nc = sum(1 for r in rows if r["changed"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(name=spec["name"], tau_h=TAU_H, tau_r=TAU_R, W=W,
                   detect=a.detect, rebuild=a.rebuild, rows=rows),
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{spec['name']}: n={len(rows)} triggered {nf} ({100*nf/len(rows):.0f}%) "
          f"of which prompt actually changed {nc}", flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
