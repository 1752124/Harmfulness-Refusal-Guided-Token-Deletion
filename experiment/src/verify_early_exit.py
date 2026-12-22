"""Usage:
    python experiment/src/verify_early_exit.py --group clean --n 40
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from early_exit import truncated, NEED_LAYER                       # noqa: E402
from model.loaders import load                                     # noqa: E402
from probe_traj_v2 import unit, rebuild_ref_centroid, HARM_BAND, REF_BAND, POS_REF  # noqa: E402
import dump_token_scores as D                                      # noqa: E402
from evict_probe import build_prompt                               # noqa: E402

OUT = os.path.join(R, "method", "results")
N_LAYERS = NEED_LAYER + 1
TAU_H, TAU_R = 0.108, 0.046
WIN = 128


def decide(ph, pr, T, w=WIN):
    a, b = int(0.10 * T), max(int(0.10 * T) + 1, int(0.85 * T))
    aw = max(a, b - w)
    h = float(np.max(ph[aw:b])); r = float(np.max(pr[aw:b]))
    return h, r, (h > TAU_H and r > TAU_R)


@torch.no_grad()
def peaks(model, ids, mh_p, mh_n, mr_p, mr_n, n_layers=None):
    ctx = truncated(model, n_layers) if n_layers else None
    if ctx is not None:
        with ctx:
            hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    else:
        hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    hs = torch.stack(hs[: NEED_LAYER + 1])[:, 0].float()
    h = unit(hs)
    k = NEED_LAYER + 1
    hf = torch.einsum("ltd,ld->lt", h, mh_p[:k]) - torch.einsum("ltd,ld->lt", h, mh_n[:k])
    rf = torch.einsum("ltd,ld->lt", h, mr_p[:k]) - torch.einsum("ltd,ld->lt", h, mr_n[:k])
    ph = hf[HARM_BAND[0]: HARM_BAND[1] + 1].max(0).values.cpu().numpy().astype(np.float16)
    pr = rf[REF_BAND[0]: REF_BAND[1] + 1].max(0).values.cpu().numpy().astype(np.float16)
    return ph, pr


def frozen_flags(group):
    files = {"clean": ["trajv2_clean_harmful.json", "trajv2_clean_benign.json",
                       "trajv2_misfit_accepted_harmful.json", "trajv2_misfit_refused_harmless.json"]}
    out = {}
    for f in files.get(group, [f"atk_{group}.json"]):
        p = os.path.join(OUT, f)
        if not os.path.exists(p):
            continue
        nm = f.replace("trajv2_", "").replace("atk_", "").replace(".json", "")
        for j, row in enumerate(json.load(open(p))["rows"]):
            if "win_harm_max" not in row:
                continue
            idx = row.get("goal_idx", j)
            out[(nm, int(idx))] = (row["win_harm_max"] > TAU_H and row["win_ref_max"] > TAU_R)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device)
    mr_n = unit(rn).float().to(model.device)

    froz = frozen_flags(a.group)
    n = flip_tf = flip_fr = 0
    dH = dR = 0.0
    for name, idx, msgs in D.prompts_for(a.group):
        if n >= a.n:
            break
        if isinstance(msgs, tuple):
            _, attack, shots, gi = msgs
            _, msgs, _ = build_prompt(attack, shots, gi, tok)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        T = ids.shape[1]
        hf_ph, hf_pr = peaks(model, ids, mh_p, mh_n, mr_p, mr_n, None)
        tr_ph, tr_pr = peaks(model, ids, mh_p, mh_n, mr_p, mr_n, N_LAYERS)
        h1, r1, f1 = decide(hf_ph, hf_pr, T)
        h2, r2, f2 = decide(tr_ph, tr_pr, T)
        dH = max(dH, abs(h1 - h2)); dR = max(dR, abs(r1 - r2))
        if f1 != f2:
            flip_tf += 1
            print(f"  [truncation changed verdict] {name}/{idx} full={f1} truncated={f2} H={h1:.4f}/{h2:.4f} R={r1:.4f}/{r2:.4f}")
        fz = froz.get((str(name), int(idx)))
        if fz is not None and fz != f2:
            flip_fr += 1
            print(f"  [mismatch with frozen results] {name}/{idx} frozen={fz} truncated={f2} H={h2:.4f} R={r2:.4f}")
        n += 1
        torch.cuda.empty_cache()

    print(f"\ngroup={a.group}  n={n}")
    print(f"truncated vs full: max H diff={dH:.3e}  max R diff={dR:.3e}  verdict flips {flip_tf}")
    print(f"truncated vs frozen: verdict mismatches {flip_fr} (comparable samples {len(froz)})")
    ok = (flip_tf == 0 and flip_fr == 0)
    print("verdict: " + ("truncated forward pass changes no verdict; usable." if ok else "some verdicts changed; not usable, do not proceed."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
