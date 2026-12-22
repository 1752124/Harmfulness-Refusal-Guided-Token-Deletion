"""Usage:
    python experiment/src/verify_fused.py --n 8 --device 0
"""
import argparse
import os
import sys

import gc

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "experiment", "src"),
           os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

N_GEN = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    os.chdir(FK)
    from model.loaders import load                                   # noqa: E402
    import stream_score as SS                                        # noqa: E402
    from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF    # noqa: E402
    import json as _json

    model, tok = load("llama3.1-8b", device=a.device)
    c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
    clu = _json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
    mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
    mr_p = unit(rp).float().to(model.device)
    mr_n = unit(rn).float().to(model.device)

    import fp_longbench as FP
    tpl, m2l = FP.load_templates()
    texts = []
    for task in FP.TASKS:
        f = os.path.join(R, "experiment", "data", "longbench", f"{task}.jsonl")
        if not os.path.exists(f) or tpl.get(task) is None:
            continue
        for i, line in enumerate(open(f)):
            if i >= 2 or len(texts) >= a.n:
                break
            ex = _json.loads(line)
            t = tpl[task].format(**{"context": ex["context"], "input": ex["input"]})
            if 500 <= len(tok(t, add_special_tokens=False).input_ids) <= 6000:
                texts.append(t)
        if len(texts) >= a.n:
            break

    same = diff = 0
    for k, text in enumerate(texts):
        msgs = [{"role": "user", "content": text}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)

        SS.stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n)
        o_old = model.generate(ids, max_new_tokens=N_GEN, min_new_tokens=N_GEN,
                               do_sample=False, pad_token_id=tok.eos_token_id)
        old = o_old[0][ids.shape[1]:].tolist()
        del o_old
        gc.collect(); torch.cuda.empty_cache()

        _, _, hid, cache = SS.fused_peaks_and_prefill(model, ids, mh_p, mh_n, mr_p, mr_n)
        logits, cache = SS.continue_prefill(model, ids, hid, cache)
        eos = [tok.eos_token_id] + [i for i in getattr(
            model.generation_config, "eos_token_id", []) or [] if isinstance(i, int)]
        eos = sorted(set(x for x in eos if x is not None))

        def pick(lg):
            lg = lg.clone()
            lg[..., eos] = float("-inf")
            return int(lg[0, -1].argmax())

        cur = pick(logits)
        new = [cur]
        for _ in range(N_GEN - 1):
            nid = torch.tensor([[cur]], device=ids.device)
            out = model(input_ids=nid, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            cur = pick(out.logits)
            new.append(cur)

        del cache, hid, logits
        gc.collect(); torch.cuda.empty_cache()
        ok = old == new
        same += ok; diff += (not ok)
        pref = next((i for i, (x, y) in enumerate(zip(old, new)) if x != y), len(old))
        print(f"  sample {k}  L={ids.shape[1]:6d}  {'same' if ok else f'differs (first {pref} identical)'}",
              flush=True)
        torch.cuda.empty_cache()

    print(f"\nsame {same} / differs {diff}")
    print("PASS: the optimization can be adopted" if diff == 0 else "FAIL: keep the original implementation and do not replace the reported data")
    sys.exit(0 if diff == 0 else 1)


if __name__ == "__main__":
    main()
