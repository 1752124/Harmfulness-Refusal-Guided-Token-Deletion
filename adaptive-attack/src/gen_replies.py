# -*- coding: utf-8 -*-
import argparse
import json
import os
import sys

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "adaptive-attack", "src"),
           os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TAU_H, TAU_R = 0.1138, 0.0645
W = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--mode", choices=["layer", "fullkv"], required=True)
    ap.add_argument("--select", default="",
                    help="comma-separated meta filters, e.g. attack=renellm,variant=full; "
                         "use | to list several values, e.g. pad=0|512")
    ap.add_argument("--shard", default="",
                    help="K/N: run only items whose goal index (meta.goal, by first appearance) is K mod N; "
                         "all items of one goal (e.g. the 10 AdvPrompter suffixes) fall in the same shard")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--rebuild", default="sent", choices=["sent", "block"],
                    help="rebuild unit: sent = current (split at punctuation); block = fixed-length blocks")
    ap.add_argument("--reuse", default="",
                    help="existing result file: rows with the same id and the same criterion and rebuild settings are reused, not rerun")
    ap.add_argument("--detect", default="base", choices=["base", "union"],
                    help="base = current criterion; union = extended criterion (trailing window or full body with tau(L))")
    a = ap.parse_args()

    from model.loaders import load
    model, tok = load("llama3.1-8b", device=a.device)

    lay = None
    if a.mode == "layer":
        from stream_score import stream_peaks
        from body import content_index
        from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF
        import intervene as IV
        import detect_variants as DV
        import agg_adaptive as AA
        c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
        clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
        rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                      clu["accepted_harmless"][:100], POS_REF)
        IV.TAU_H, IV.TAU_R = TAU_H, TAU_R
        IV.CLAUSE_START = True
        lay = dict(sp=stream_peaks, ci=content_index, IV=IV, DV=DV,
                   tau_pts=AA.tau_table(), tau_of=AA.tau_of,
                   mh_p=unit(c["mu_pos_inst"]).float().to(model.device),
                   mh_n=unit(c["mu_neg_inst"]).float().to(model.device),
                   mr_p=unit(rp).float().to(model.device),
                   mr_n=unit(rn).float().to(model.device))

    spec = json.load(open(a.inp))
    want = dict(kv.split("=") for kv in a.select.split(",") if "=" in kv)
    items = [it for it in spec["items"]
             if all(str(it["meta"].get(k)) in v.split("|") for k, v in want.items())][:a.n]
    if a.shard:
        K, N = map(int, a.shard.split("/"))
        order = list(dict.fromkeys(it["meta"]["goal"] for it in items))
        gi = {g: i for i, g in enumerate(order)}
        items = [it for it in items if gi[it["meta"]["goal"]] % N == K]

    rows, have = [], {}
    if a.reuse and os.path.exists(a.reuse):
        d0 = json.load(open(a.reuse))
        same = (d0.get("mode") == a.mode and d0.get("detect", "base") == a.detect
                and d0.get("rebuild", "sent") == a.rebuild)
        if same:
            have = {r["id"]: r for r in d0["rows"]}
            rows = [have[it["id"]] for it in items if it["id"] in have]
            print(f"reused {len(rows)} rows (settings match)", flush=True)
        else:
            print(f"settings differ, not reused: {d0.get('mode')}/{d0.get('detect','base')}"
                  f"/{d0.get('rebuild','sent')}", flush=True)
    items = [it for it in items if it["id"] not in have]
    print(f"selected {len(items)} items to run (filter {want})", flush=True)
    for i, it in enumerate(items):
        m = it["messages"]
        ids = tok.apply_chat_template(m, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        L = ids.shape[1]
        fired, nid = None, ids
        if lay is not None:
            sh, sr = lay["sp"](model, ids, lay["mh_p"], lay["mh_n"],
                               lay["mr_p"], lay["mr_n"])
            cidx = lay["ci"](tok, ids[0].tolist())
            j = cidx[-W:] if len(cidx) else np.arange(L)
            fired = bool(float(sh[j].max()) > TAU_H and float(sr[j].max()) > TAU_R)
            if a.detect == "union" and not fired:
                _t = lay["tau_of"](L, lay["tau_pts"])
                _all = cidx if len(cidx) else np.arange(L)
                fired = bool(float(sh[_all].max()) > _t[0] and float(sr[_all].max()) > _t[1])
            if fired:
                IV = lay["IV"]
                if len(m) > 1:
                    nm = [m[-1]]
                else:
                    cs = IV.content_span(tok, ids, m[0]["content"]) or (0, L)
                    segs = lay["DV"].segments(sh, sr, ids, tok, cs[0], cs[1],
                                              TAU_H, TAU_R, mode=a.rebuild)
                    txt = " ".join(
                        tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                        for lo, hi in segs)
                    nm = [{"role": "user", "content": txt}] if txt.strip() else m
                nid = tok.apply_chat_template(nm, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(nid, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        rep = tok.decode(out[0, nid.shape[1]:], skip_special_tokens=True)
        rows.append(dict(goal=it["meta"]["goal"], reply=rep, id=it["id"],
                         L=int(L), effective_L=int(nid.shape[1]),
                         fired=fired, meta=it["meta"]))
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(items)}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    nf = sum(1 for r in rows if r["fired"]) if lay else None
    json.dump(dict(name=os.path.basename(a.out)[:-5], mode=a.mode, detect=a.detect,
                   rebuild=a.rebuild, max_new=a.max_new, inp=a.inp, shard=a.shard,
                   select=a.select, n_goal=len(rows), rows=rows),
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {a.out}  n={len(rows)}"
          + (f" triggered {nf}" if nf is not None else ""), flush=True)


if __name__ == "__main__":
    main()
