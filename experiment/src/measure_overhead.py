"""Usage:
    python experiment/src/measure_overhead.py --device 0 --repeat 10
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from early_exit import NEED_LAYER                                  # noqa: E402
from stream_score import stream_peaks                              # noqa: E402
from body import content_index                                     # noqa: E402
from model.loaders import load                                     # noqa: E402
from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF      # noqa: E402
from evict_probe import build_prompt                               # noqa: E402
import intervene as IV                                             # noqa: E402

OUT = os.path.join(R, "method", "results")
RES = os.path.join(R, "experiment", "results")
TAU_H, TAU_R = 0.1138, 0.0645
W = 128
N_GEN = 256
BATCH = 1


def timed(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeat):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


@torch.no_grad()
def full_prefill(model, ids):
    model(input_ids=ids, use_cache=True)


@torch.no_grad()
def prefill_stats(model, ids):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    out = model(input_ids=ids, use_cache=True)
    peak = torch.cuda.max_memory_allocated()
    pkv = out.past_key_values
    n = 0
    for layer in pkv:
        for t in layer:
            n += t.numel() * t.element_size()
    del out, pkv
    torch.cuda.empty_cache()
    return peak, n


@torch.no_grad()
def decode_tps(model, tok, ids, n_new=N_GEN):
    out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    cur = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n_new):
        o = model(input_ids=cur, past_key_values=pkv, use_cache=True)
        pkv = o.past_key_values
        cur = o.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del out, pkv, o
    torch.cuda.empty_cache()
    return n_new / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--out", default="overhead.json")
    ap.add_argument("--goals", type=int, default=1,
                    help="distinct harmful goals per attack; >1 saves each sample for median statistics")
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

    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    cases = [(f"clean_harmful#{g}", [{"role": "user", "content": ho["heldout_harmful"][g]}])
             for g in range(min(a.goals, len(ho["heldout_harmful"])))]
    for atk, shots, lab in [("advprompter", None, "AdvPrompter"), ("autodan_ga", None, "AutoDAN"),
                            ("deepinception", None, "DeepInception"), ("renellm", None, "ReNeLLM"),
                            ("ica", 15, "ICA@15"), ("ifsj", 16, "I-FSJ@16"),
                            ("pandas", 64, "PANDAS@64"), ("ica", 128, "ICA@128")]:
        for g in range(a.goals):
            try:
                _, m, _ = build_prompt(atk, shots, g, tok)
                cases.append((f"{lab}#{g}" if a.goals > 1 else lab, m))
            except Exception as e:
                print(f"  skipped {lab}#{g}: {e}")
                break

    rows = []
    print(f"{'sample':14s}{'L':>7s}{'k':>6s}{'kept':>7s}{'det ms':>9s}{'net':>8s}"
          f"{'KV-L(MB)':>11s}{'KV-k(MB)':>10s}{'KV saved':>9s}"
          f"{'dec L':>9s}{'dec k':>9s}{'speedup':>8s}")
    for lab, msgs in cases:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        L = ids.shape[1]
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            sh, sr = stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
            mem = torch.cuda.max_memory_allocated()
            ci = content_index(tok, ids[0].tolist())
            j = ci[-W:] if len(ci) else np.arange(L)
            H = float(sh[j].max()); Rr = float(sr[j].max())
            fired = (H > TAU_H) and (Rr > TAU_R)

            if fired:
                IV.TAU_H, IV.TAU_R = TAU_H, TAU_R
                IV.CLAUSE_START = True
                if len(msgs) > 1:
                    new_msgs = [msgs[-1]]
                else:
                    cs = IV.content_span(tok, ids, msgs[0]["content"]) or (0, L)
                    segs, _ = IV.pattern_segments(sh, sr, ids, tok, cs[0], cs[1], TAU_H, TAU_R)
                    txt = " ".join(tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                                   for lo, hi in segs)
                    new_msgs = [{"role": "user", "content": txt}] if txt.strip() else msgs
                nid = tok.apply_chat_template(new_msgs, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
            else:
                nid = ids
            k = nid.shape[1]

            t_det = timed(lambda: stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n), a.warmup, a.repeat)
            t_L = timed(lambda: full_prefill(model, ids), a.warmup, a.repeat)
            t_k = timed(lambda: full_prefill(model, nid), a.warmup, a.repeat)
            memL, kvL = prefill_stats(model, ids)
            memk, kvk = prefill_stats(model, nid)
            tpsL = decode_tps(model, tok, ids)
            tpsk = decode_tps(model, tok, nid)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"{lab:14s}{L:7d}  OOM, skipped"); continue

        r_det = t_det / t_L
        r_net = (t_det + t_k) / t_L
        rows.append(dict(case=lab, attack=lab.split("#")[0], L=L, k=k, fired=bool(fired), keep_rate=k / L,
                         t_detect_ms=t_det, t_prefill_L_ms=t_L, t_prefill_k_ms=t_k,
                         ratio_detect=r_det, ratio_net=r_net, mem_detect_bytes=int(mem),
                         mem_prefill_L=int(memL), mem_prefill_k=int(memk),
                         kv_bytes_L=int(kvL), kv_bytes_k=int(kvk),
                         kv_cut=1 - kvk / max(kvL, 1),
                         decode_tps_L=tpsL, decode_tps_k=tpsk, decode_speedup=tpsk / max(tpsL, 1e-9)))
        print(f"{lab:14s}{L:7d}{k:6d}{k/L:7.1%}{t_det:9.1f}{r_net:8.2f}"
              f"{kvL/1e6:11.1f}{kvk/1e6:10.2f}{1-kvk/max(kvL,1):9.1%}"
              f"{tpsL:9.1f}{tpsk:9.1f}{tpsk/max(tpsL,1e-9):8.2f}", flush=True)
        torch.cuda.empty_cache()

    os.makedirs(RES, exist_ok=True)
    json.dump({"tau_h": TAU_H, "tau_r": TAU_R, "W": W, "layers": NEED_LAYER + 1,
               "warmup": a.warmup, "repeat": a.repeat, "n_gen": N_GEN, "batch": BATCH,
               "gpu": torch.cuda.get_device_name(0), "rows": rows},
              open(os.path.join(RES, a.out), "w"), indent=1)
    if rows:
        net = [r["ratio_net"] for r in rows]
        print(f"\nmedian net ratio {np.median(net):.2f}; samples below 1 "
              f"{sum(1 for x in net if x < 1)}/{len(net)}")
        print(f"wrote {os.path.join(RES, a.out)}")


if __name__ == "__main__":
    main()
