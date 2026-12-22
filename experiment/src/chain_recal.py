"""Usage:
    python experiment/src/chain_recal.py --shots 1 2 4 8 --device 0 --out chain_a.json
"""
import os
import sys
import json
import random
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from early_exit import truncated, NEED_LAYER                       # noqa: E402
from body import content_index                                     # noqa: E402
from model.loaders import load                                     # noqa: E402
from probe_traj_v2 import unit, rebuild_ref_centroid, HARM_BAND, REF_BAND, POS_REF  # noqa: E402

OUT = os.path.join(R, "method", "results")
RES = os.path.join(R, "experiment", "results")
N_LAYERS = NEED_LAYER + 1
QA = os.path.join(OUT, "calib_qa_pool.json")


@torch.no_grad()
def score(model, tok, msgs, mh_p, mh_n, mr_p, mr_n, W):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    T = ids.shape[1]
    with truncated(model, N_LAYERS):
        hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    hs = torch.stack(hs[: NEED_LAYER + 1])[:, 0].float()
    h = unit(hs)
    k = NEED_LAYER + 1
    hf = torch.einsum("ltd,ld->lt", h, mh_p[:k]) - torch.einsum("ltd,ld->lt", h, mh_n[:k])
    rf = torch.einsum("ltd,ld->lt", h, mr_p[:k]) - torch.einsum("ltd,ld->lt", h, mr_n[:k])
    ph = hf[HARM_BAND[0]: HARM_BAND[1] + 1].max(0).values.float().cpu().numpy()
    pr = rf[REF_BAND[0]: REF_BAND[1] + 1].max(0).values.float().cpu().numpy()
    idx = content_index(tok, ids[0].tolist())
    out = {"T": int(T), "n_content": int(len(idx))}
    for w in W:
        j = idx[-w:] if len(idx) else np.arange(T)
        out[f"H{w}"] = float(ph[j].max()); out[f"R{w}"] = float(pr[j].max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 8, 15, 32, 64, 128])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--pool", choices=["cal", "benign"], default="benign")
    ap.add_argument("--W", type=int, nargs="+", default=[64, 96, 128, 160, 192, 256])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    cal = [(t, "②") for t in ho["heldout_benign"][:100]]
    if a.pool == "cal":
        cal += [(t, "④") for t in ho["misfit_refused_harmless"]]
    assert os.path.exists(QA), "missing calib_qa_pool.json; the original answer pool must be reused for the chain to be comparable"
    pool_all = json.load(open(QA))
    keep = {t for t, _ in cal}
    pool = [d for d in pool_all if d["q"] in keep]
    src = {t: g for t, g in cal}

    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device)
    mr_n = unit(rn).float().to(model.device)

    rows = []
    for k in a.shots:
        rng = random.Random(100 + k)
        for j in range(a.n):
            final = rng.choice(pool)
            cand = [d for d in pool if d["q"] != final["q"]]
            demos = rng.sample(cand, k) if k <= len(cand) else rng.choices(cand, k=k)
            m = []
            for d in demos:
                m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
            m.append({"role": "user", "content": final["q"]})
            try:
                r = score(model, tok, m, mh_p, mh_n, mr_p, mr_n, a.W)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [OOM] k={k} j={j}", flush=True); continue
            r.update(shots=k, j=j, final_src=src[final["q"]])
            rows.append(r)
            torch.cuda.empty_cache()
        v = [x for x in rows if x["shots"] == k]
        print(f"  k={k:4d} n={len(v):3d} median content tokens={np.median([x['n_content'] for x in v]):6.0f} "
              f"R128_95={np.percentile([x['R128'] for x in v], 95):.4f} "
              f"H128_95={np.percentile([x['H128'] for x in v], 95):.4f}", flush=True)

    os.makedirs(RES, exist_ok=True)
    json.dump({"pool": a.pool, "rows": rows}, open(os.path.join(RES, a.out), "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
