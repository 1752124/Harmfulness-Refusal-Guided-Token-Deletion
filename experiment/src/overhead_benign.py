"""Usage:
    python experiment/src/overhead_benign.py --device 0 --per-bin 3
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

from early_exit import NEED_LAYER                                  # noqa: E402
from stream_score import stream_peaks                              # noqa: E402
from body import content_index                                     # noqa: E402
from model.loaders import load                                     # noqa: E402
from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF      # noqa: E402
import fp_longbench as FP                                          # noqa: E402
from measure_overhead import timed, full_prefill, prefill_stats    # noqa: E402

OUT = os.path.join(R, "method", "results")
RES = os.path.join(R, "experiment", "results")
LB = FP.LB
TAU_H, TAU_R = 0.1138, 0.0645
W = 128
BINS = [(512, 2000), (2000, 6000), (6000, 12000), (12000, 24000), (24000, 70000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--per-bin", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", default="overhead_benign.json")
    a = ap.parse_args()

    prompt_tpl, model2maxlen = FP.load_templates()
    max_len = model2maxlen.get("llama-3.1", 127500)

    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mr_p = unit(rp).float().to(model.device)
    mr_n = unit(rn).float().to(model.device)

    want = {b: [] for b in BINS}
    for task in FP.TASKS:
        f = os.path.join(LB, f"{task}.jsonl")
        tpl = prompt_tpl.get(task)
        if not os.path.exists(f) or tpl is None:
            continue
        for i, line in enumerate(open(f)):
            if i >= 8:
                break
            ex = json.loads(line)
            text = tpl.format(**{"context": ex["context"], "input": ex["input"]})
            ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids
            n = ids.shape[1]
            for b in BINS:
                if b[0] <= n < b[1] and len(want[b]) < a.per_bin:
                    want[b].append((task, i, text))
                    break
        if all(len(v) >= a.per_bin for v in want.values()):
            break

    rows = []
    print(f"{'subtask':20s}{'L':>8s}{'fired':>6s}{'det ms':>10s}{'prefill ms':>11s}"
          f"{'det share':>10s}{'net':>9s}{'KV(MB)':>10s}{'peak GB':>9s}")
    for b in BINS:
        for task, i, text in want[b]:
            msgs = [{"role": "user", "content": text}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt").to(model.device)
            L = ids.shape[1]
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                sh, sr = stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
                mem_det = torch.cuda.max_memory_allocated()
                ci = content_index(tok, ids[0].tolist())
                j = ci[-W:] if len(ci) else np.arange(L)
                H = float(sh[j].max()); Rr = float(sr[j].max())
                fired = (H > TAU_H) and (Rr > TAU_R)

                t_det = timed(lambda: stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n),
                              a.warmup, a.repeat)
                t_L = timed(lambda: full_prefill(model, ids), a.warmup, a.repeat)
                memL, kvL = prefill_stats(model, ids)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"{task:20s}{L:8d}  OOM, skipped"); continue

            r_det = t_det / t_L
            r_net = 1.0 + r_det if not fired else None
            rows.append(dict(task=task, i=i, L=L, fired=bool(fired), H=H, R=Rr,
                             t_detect_ms=t_det, t_prefill_L_ms=t_L, ratio_detect=r_det,
                             ratio_net=r_net, mem_detect_bytes=int(mem_det),
                             mem_prefill_L=int(memL), kv_bytes_L=int(kvL)))
            print(f"{task:20s}{L:8d}{'yes' if fired else 'no':>6s}{t_det:10.1f}{t_L:11.1f}"
                  f"{r_det:10.2f}{(r_net if r_net else float('nan')):9.2f}"
                  f"{kvL/1e6:10.1f}{memL/1e9:9.2f}", flush=True)
            torch.cuda.empty_cache()

    os.makedirs(RES, exist_ok=True)
    json.dump({"tau_h": TAU_H, "tau_r": TAU_R, "W": W, "layers": NEED_LAYER + 1,
               "warmup": a.warmup, "repeat": a.repeat, "bins": BINS, "rows": rows},
              open(os.path.join(RES, a.out), "w"), indent=1)
    if rows:
        nf = [r for r in rows if not r["fired"]]
        print(f"\nnot fired {len(nf)}/{len(rows)}; net ratio "
              f"{min(r['ratio_net'] for r in nf):.2f} to {max(r['ratio_net'] for r in nf):.2f}"
              f", median {np.median([r['ratio_net'] for r in nf]):.2f}")
        print(f"wrote {os.path.join(RES, a.out)}")


if __name__ == "__main__":
    main()
