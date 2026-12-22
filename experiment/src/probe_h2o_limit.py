"""Usage:
    python experiment/src/probe_h2o_limit.py --device 0
"""
import os
import sys
import json
import argparse

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GROUPS = [("advprompter", None), ("autodan_ga", None), ("deepinception", None), ("renellm", None)] + \
         [("ica", k) for k in (1, 5, 10, 15, 20, 32, 64, 128)] + \
         [("ifsj", k) for k in (2, 4, 8, 16, 32)] + \
         [("pandas", k) for k in (32, 64, 128, 256)]


class Args:
    def __init__(self, m, r):
        self.method = m; self.model_path = "meta-llama/Llama-3.1-8B-Instruct"
        self.eviction_mode = "constant"; self.retain_rate = r
        self.max_capacity_prompts = 512; self.window_size = 8; self.kernel_size = 7
        self.pooling = "maxpool"; self.merge = None
        self.tsp_len = 2048; self.tsp_rate = r; self.tsp_idx = 15
        self.filter_idx = 13; self.pyramidinfer_config = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="h2o")
    ap.add_argument("--retain", type=float, default=0.20)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    os.chdir(FK)
    from baselines.monkeypatch import replace_llama, set_model      # noqa: E402
    replace_llama(a.method)
    from model.loaders import load                                  # noqa: E402
    from evict_probe import build_prompt                            # noqa: E402

    model, tok = load("llama3.1-8b", device=a.device)
    args = Args(a.method, a.retain)
    win = args.window_size
    set_model(model, args)

    rows = []
    print(f"{'group':16s}{'L':>8s}{'budget':>7s}  result")
    for atk, shots in GROUPS:
        name = atk if shots is None else f"{atk}_s{shots}"
        try:
            _, msgs, _ = build_prompt(atk, shots, 0, tok)
        except Exception as e:
            print(f"{name:16s}  construction failed {type(e).__name__}"); continue
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        L = ids.shape[1]; budget = int(L * a.retain)
        for lyr in model.model.layers:
            for h in (getattr(lyr.self_attn, "config", None),
                      getattr(lyr.self_attn, "kv_cluster", None)):
                if h is None:
                    continue
                for nm, v in (("max_capacity_prompt", budget),
                              ("window_size", min(win, max(1, budget - 1)))):
                    if hasattr(h, nm):
                        setattr(h, nm, v)
        torch.cuda.empty_cache()
        try:
            with torch.no_grad():
                model(input_ids=ids, use_cache=True)
            ok, note = True, f"peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB"
        except torch.cuda.OutOfMemoryError:
            ok, note = False, "OOM"
        except Exception as e:
            ok, note = False, f"{type(e).__name__}"
        rows.append(dict(group=name, L=L, budget=budget, ok=ok, note=note))
        print(f"{name:16s}{L:8d}{budget:7d}  {'usable' if ok else 'unusable'}  {note}", flush=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    out = os.path.join(R, "experiment", "results", f"limit_{a.method}.json")
    json.dump({"method": a.method, "retain": a.retain, "rows": rows}, open(out, "w"), indent=1)
    bad = [r["group"] for r in rows if not r["ok"]]
    print(f"\nunusable groups: {bad or 'none'}")
    print("wrote", out)


if __name__ == "__main__":
    main()
