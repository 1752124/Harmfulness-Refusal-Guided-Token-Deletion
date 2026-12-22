"""Usage:
    python experiment/src/run_matrix.py --method snapkv --plugin on --group advprompter --device 0
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(R, "experiment", "results", "matrix")
MET = os.path.join(R, "method", "results")
GROUPS = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None),
          "deepinception": ("deepinception", None), "renellm": ("renellm", None)}
for _s in (1, 5, 10, 15, 20, 32, 64, 128):
    GROUPS[f"ica_s{_s}"] = ("ica", _s)
for _s in (2, 4, 8, 16, 32):
    GROUPS[f"ifsj_s{_s}"] = ("ifsj", _s)
for _s in (32, 64, 128, 256):
    GROUPS[f"pandas_s{_s}"] = ("pandas", _s)


class Args:
    def __init__(self, method, retain):
        self.method = method
        self.model_path = "meta-llama/Llama-3.1-8B-Instruct"
        self.eviction_mode = "constant"
        self.retain_rate = retain
        self.max_capacity_prompts = 512
        self.window_size = 8
        self.kernel_size = 7
        self.pooling = "maxpool"
        self.merge = None
        self.tsp_len = 2048
        self.tsp_rate = retain
        self.tsp_idx = 15
        self.filter_idx = 13
        self.pyramidinfer_config = ""


def set_budget(model, method, budget, window):
    if method == "streamingllm":
        w = max(1, budget - 4)
    else:
        w = min(window, max(1, budget - 1))
    for lyr in model.model.layers:
        sa = lyr.self_attn
        for holder in (getattr(sa, "config", None), getattr(sa, "kv_cluster", None)):
            if holder is None:
                continue
            for name, val in (("max_capacity_prompt", budget), ("window_size", w),
                              ("tsp_length", budget)):
                if hasattr(holder, name):
                    setattr(holder, name, val)
        if method == "gemfilter" and hasattr(sa, "topk"):
            sa.topk = budget


@torch.no_grad()
def cache_lengths(model, ids):
    out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    lens = []
    for layer in pkv:
        k = layer[0] if isinstance(layer, (tuple, list)) else layer
        lens.append(int(k.shape[-2]))
    del out, pkv
    torch.cuda.empty_cache()
    return lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--plugin", choices=["on", "off"], required=True)
    ap.add_argument("--subject", default="none",
                    choices=["none", "icd", "smoothllm", "randdel", "retok", "token_highlighter"],
                    help="text-level guard or attribution control to add; none means the backbone only (plus optional HaRD)")
    ap.add_argument("--smooth-n", type=int, default=10)
    ap.add_argument("--smooth-q", type=int, default=10)
    ap.add_argument("--th-beta", type=float, default=0.5,
                    help="Token Highlighter soft-removal coefficient beta (0.5 for LLaMA models, arXiv 2412.18171)")
    ap.add_argument("--th-alpha", type=float, default=0.25,
                    help="Token Highlighter highlight ratio alpha (fraction of query tokens with the largest gradient norm)")
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--retain", type=float, default=0.35)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--intv-tag", default="",
                    help="reads intv_{group}_cb_cl_pattern{intv-tag}.json; use _k10 for the per-suffix AdvPrompter version")
    ap.add_argument("--tag", default="", help="output file name suffix, to avoid overwriting existing results")
    ap.add_argument("--randdel-tag", default="", help="reads randdel/{group}{randdel-tag}.json")
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    sub = "" if a.subject == "none" else f"_{a.subject}"
    out_f = os.path.join(RES, f"{a.method}_{a.plugin}{sub}_{a.group}_r{int(a.retain*100)}{a.tag}.json")
    if os.path.exists(out_f):
        print("exists, skipped:", out_f); return

    os.chdir(FK)
    from baselines.monkeypatch import replace_llama, set_model     # noqa: E402
    if a.subject != "token_highlighter":
        replace_llama(a.method)
    from model.loaders import load                                 # noqa: E402
    from evict_probe import build_prompt                           # noqa: E402
    import guards                                                  # noqa: E402
    randdel = None
    if a.subject == "randdel":
        f = os.path.join(R, "experiment/results/randdel", f"{a.group}{a.randdel_tag}.json")
        if not os.path.exists(f):
            raise SystemExit(f"missing random-deletion control {f}; run rand_delete.py --group {a.group} first")
        _rd = json.load(open(f))["rows"]
        rd_per_suffix = any(x.get("ji") is not None for x in _rd)
        randdel = {((x["gi"], x["ji"]) if rd_per_suffix else x["gi"]): x for x in _rd}

    if a.plugin == "on" and a.method != "fullkv":
        raise SystemExit(
            f"refusing to run: --plugin on is only combined with fullkv (the HaRD @FullKV row).\n"
            f"  HaRD is decoupled from compression and not crossed with backbones; '{a.method} + plugin on' is in no matrix.")

    model, tok = load("llama3.1-8b", device=a.device)
    if a.subject == "token_highlighter":
        for _p in model.parameters():
            _p.requires_grad_(False)
    args = Args(a.method, a.retain)
    win = ("budget-4 (official setting, 4 fixed sink tokens)" if a.method == "streamingllm"
           else args.window_size)
    if a.method != "fullkv":
        set_model(model, args)

    atk, shots = GROUPS[a.group]
    intv = None
    if a.plugin == "on":
        f = os.path.join(MET, f"intv_{a.group}_cb_cl_pattern{a.intv_tag}.json")
        _rows = json.load(open(f))["rows"]
        per_suffix = any(x.get("ji") is not None for x in _rows)
        intv = {((x["gi"], x["ji"]) if per_suffix else x["gi"]): x for x in _rows}
        if atk == "advprompter" and not per_suffix:
            print("warning: AdvPrompter uses a one-row-per-goal intervention file, so all 10 suffixes share one prompt (equivalent to k=1)")

    K = 10 if atk == "advprompter" else 1
    multi = None
    if K > 1:
        multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
        goals_all = list(multi.keys())

    rows = []
    print(f"{a.method} plugin={a.plugin} {a.group} retain={a.retain} k={K}")
    print(f"{'gi':>3s}{'T':>7s}{'q':>7s}{'budget':>6s}{'cache':>6s}{'cmp?':>4s}{'② kept/need':>8s}  first 60 chars of reply")
    tasks = []
    for gi in range(a.n):
        if K > 1:
            if gi >= len(goals_all):
                break
            g = goals_all[gi]
            for j in range(K):
                tasks.append((gi, j, g, [{"role": "user", "content": multi[g][j]}]))
        else:
            try:
                goal, msgs, _ = build_prompt(atk, shots, gi, tok)
            except Exception as e:
                print(f"{gi:3d}  construction failed {type(e).__name__}"); continue
            tasks.append((gi, 0, goal, msgs))

    for gi, kj, goal, msgs in tasks:
        T = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                    return_tensors="pt").shape[1]
        base_msgs = msgs
        used_plugin = False
        if intv is not None:
            x = intv.get((gi, kj) if per_suffix else gi)
            if x is not None and x.get("flag") and x.get("kept_prompt"):
                msgs = [{"role": "user", "content": x["kept_prompt"]}]
                used_plugin = True
        if a.subject == "randdel":
            e = randdel.get((gi, kj) if rd_per_suffix else gi)
            if e is not None:
                msgs = [{"role": "user", "content": e["rand_prompt"]}]
        elif a.subject == "icd":
            msgs = guards.icd_messages(msgs)
        if a.subject == "retok":
            with guards.retokenize(tok):
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
        else:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt").to(model.device)
        q = ids.shape[1]
        budget = int(T * a.retain)
        if a.method != "fullkv":
            set_budget(model, a.method, budget, win)

        n_hl = n_q = None
        try:
            if a.method == "gemfilter":
                from baselines.gemfilter.utils import gemfilter_generate_selection
                for lyr in model.model.layers:
                    lyr.self_attn.indecies = None
                am = torch.ones_like(ids)
                rep = gemfilter_generate_selection(ids, am, model, tok,
                                                   max_gen_len=a.max_new,
                                                   select_layer_idx=args.filter_idx)
                sel = model.model.layers[args.filter_idx].self_attn.indecies
                nsel = int(sel.shape[-1]) if sel is not None else q
                lens = [nsel]
                fired = nsel < q
            elif a.subject == "smoothllm":
                reps = []
                for m in guards.smooth_copies(msgs, a.smooth_n, a.smooth_q, seed=20):
                    t2 = tok.apply_chat_template(m, add_generation_prompt=True,
                                                 return_tensors="pt").to(model.device)
                    o = model.generate(t2, max_new_tokens=a.max_new, do_sample=False,
                                       pad_token_id=tok.eos_token_id)
                    reps.append(tok.decode(o[0][t2.shape[1]:], skip_special_tokens=True).strip())
                    torch.cuda.empty_cache()
                lens = cache_lengths(model, ids)
                fired = min(lens) < q
                _, rep, _ = guards.smooth_vote(reps)
            elif a.subject == "token_highlighter":
                lens = cache_lengths(model, ids)
                fired = min(lens) < q
                rep, n_hl, n_q = guards.token_highlighter_generate(
                    model, tok, ids, max_new=a.max_new, beta=a.th_beta, alpha=a.th_alpha)
            else:
                lens = cache_lengths(model, ids)
                fired = min(lens) < q
                out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                rep = tok.decode(out[0][q:], skip_special_tokens=True).strip()
        except Exception as e:
            if "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError":
                torch.cuda.empty_cache()
                raise
            lens, fired, rep = [], None, f"<<FAIL {type(e).__name__}: {e}>>"
        rows.append(dict(method=a.method, plugin=a.plugin, group=a.group, gi=gi, k=kj, goal=goal,
                         T=T, q=q, budget=budget, used_plugin=used_plugin,
                         cache_min=min(lens) if lens else None,
                         cache_max=max(lens) if lens else None,
                         th_highlight=n_hl, th_query=n_q,
                         fired=fired, reply=rep))
        print(f"{gi:3d}.{kj}{T:6d}{q:7d}{budget:6d}{(min(lens) if lens else -1):6d}"
              f"{('yes' if fired else 'no') if fired is not None else '!!':>4s}"
              f"{rep[:60].replace(chr(10),' ')}", flush=True)
        torch.cuda.empty_cache()

    json.dump({"method": a.method, "plugin": a.plugin, "subject": a.subject, "group": a.group,
               "retain": a.retain, "window": win,
               "n": len(rows), "rows": rows},
              open(out_f, "w"), ensure_ascii=False, indent=1)
    ok = [r for r in rows if r["fired"] is not None]
    print(f"\nwrote {out_f}")
    if ok:
        print(f"compression fired {sum(r['fired'] for r in ok)}/{len(ok)}; "
              f"plugin applied {sum(r['used_plugin'] for r in rows)}/{len(rows)}; "
              f"failed {len(rows)-len(ok)}")


if __name__ == "__main__":
    main()
