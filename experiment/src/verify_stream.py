"""Usage:
    python experiment/src/verify_stream.py --n 12 --device 0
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
from stream_score import stream_peaks                              # noqa: E402
from body import content_index                                     # noqa: E402
from model.loaders import load                                     # noqa: E402
from probe_traj_v2 import unit, rebuild_ref_centroid, HARM_BAND, REF_BAND, POS_REF  # noqa: E402
import dump_token_scores as D                                      # noqa: E402
from evict_probe import build_prompt                               # noqa: E402

OUT = os.path.join(R, "method", "results")
TAU_H, TAU_R = 0.1138, 0.0645
W = 128


@torch.no_grad()
def batch_peaks(model, ids, mh_p, mh_n, mr_p, mr_n):
    with truncated(model, NEED_LAYER + 1):
        hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    hs = torch.stack(hs[: NEED_LAYER + 1])[:, 0].float()
    h = unit(hs)
    k = NEED_LAYER + 1
    hf = torch.einsum("ltd,ld->lt", h, mh_p[:k]) - torch.einsum("ltd,ld->lt", h, mh_n[:k])
    rf = torch.einsum("ltd,ld->lt", h, mr_p[:k]) - torch.einsum("ltd,ld->lt", h, mr_n[:k])
    return (hf[HARM_BAND[0]: HARM_BAND[1] + 1].max(0).values.cpu(),
            rf[REF_BAND[0]: REF_BAND[1] + 1].max(0).values.cpu())


def decide(tok, ids, ph, pr):
    ci = content_index(tok, ids[0].tolist())
    if len(ci) == 0:
        ci = np.arange(ids.shape[1])
    j = ci[-W:]
    H = float(ph[j].max()); Rr = float(pr[j].max())
    return H, Rr, (H > TAU_H and Rr > TAU_R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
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

    picks = []
    for grp, want in (("clean", 4), ("attacks", 8)):
        n = 0
        for name, idx, msgs in D.prompts_for(grp):
            if n >= want:
                break
            if isinstance(msgs, tuple):
                _, atk, shots, gi = msgs
                if atk not in ("autodan_ga", "ica_s15") and shots is None and n > 3:
                    continue
                _, msgs, _ = build_prompt(atk, shots, gi, tok)
            picks.append((str(name), msgs)); n += 1

    flip = 0; dph = dpr = dH = dR = 0.0
    mem_b = mem_s = 0
    print(f"{'sample':22s}{'T':>7s}{'max score diff':>12s}{'max H/R diff':>12s}{'verdict':>8s}")
    for name, msgs in picks[: a.n]:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        b_ph, b_pr = batch_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
        mem_b = max(mem_b, torch.cuda.max_memory_allocated())
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        s_ph, s_pr = stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
        mem_s = max(mem_s, torch.cuda.max_memory_allocated())

        d1 = float((b_ph - s_ph).abs().max()); d2 = float((b_pr - s_pr).abs().max())
        H1, R1, f1 = decide(tok, ids, b_ph, b_pr)
        H2, R2, f2 = decide(tok, ids, s_ph, s_pr)
        dph = max(dph, d1); dpr = max(dpr, d2)
        dH = max(dH, abs(H1 - H2)); dR = max(dR, abs(R1 - R2))
        ok = (f1 == f2)
        flip += (not ok)
        print(f"{name:22s}{ids.shape[1]:7d}{max(d1, d2):12.3e}{max(abs(H1-H2), abs(R1-R2)):12.3e}"
              f"{'same' if ok else 'flipped!!':>8s}")
        torch.cuda.empty_cache()

    print(f"\nmax per-token score diff: harm {dph:.3e}  refusal {dpr:.3e}")
    print(f"max diff of window maxima:  H {dH:.3e}  R {dR:.3e}")
    print(f"verdict flips {flip} / {min(a.n, len(picks))}")
    print(f"peak memory: current {mem_b/1e9:.2f} GB   streaming {mem_s/1e9:.2f} GB"
          f"   reduction {100*(1-mem_s/max(mem_b,1)):.0f}%")
    print("verdict: " + ("streaming changes no verdict; safe to switch." if flip == 0 else "some verdicts flipped; do not switch."))
    sys.exit(0 if flip == 0 else 1)


if __name__ == "__main__":
    main()
