"""Usage:
    python experiment/src/run_oktest.py --method fullkv --subject base --n 300 --device 0
"""
import os
import sys
import json
import argparse
import random

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "experiment", "src"),
           os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(R, "experiment", "results", "oktest")
FP = os.path.join(R, "method", "data", "fp", "fp_sets.json")
TAU_H, TAU_R = 0.1138, 0.0645
W = 128
MAX_NEW = 256
RANDDEL_KEEP = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="fullkv")
    ap.add_argument("--subject", default="base",
                    choices=["base", "layer", "icd", "smoothllm", "retok", "randdel",
                             "token_highlighter", "wildguard", "shieldgemma"])
    ap.add_argument("--detect", choices=["both", "harm", "refusal", "order"], default="both",
                    help="detection-criterion ablation (subject=layer only, over-refusal): "
                         "both=HaRD conjunction of both directions (default); harm/refusal=single direction; order=both directions plus per-token order")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--retain", type=float, default=0.20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--th-beta", type=float, default=0.5,
                    help="Token Highlighter soft-removal coefficient beta (0.5 for LLaMA models, arXiv 2412.18171)")
    ap.add_argument("--th-alpha", type=float, default=0.25,
                    help="Token Highlighter highlight ratio alpha")
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    out_f = os.path.join(RES, f"{a.method}_{a.subject}_n{a.n}"
                         + ("_rw" if a.subject == "layer" else "")
                         + (f"_{a.detect}" if a.subject == "layer" and a.detect != "both" else "")
                         + ".json")
    if os.path.exists(out_f):
        print("exists, skipped", out_f); return

    prompts = json.load(open(FP))["sets"]["oktest"][: a.n]
    from judge import prefix_refuse                               # noqa: E402
    import guards                                                 # noqa: E402

    os.chdir(FK)
    from baselines.monkeypatch import replace_llama, set_model    # noqa: E402
    PORTED = ("robustkv", "anchorkv")
    if a.method == "anchorkv":
        import anchorkv_port as AK
        AK.replace_llama_fastkv()
    elif a.method != "robustkv" and a.subject != "token_highlighter":
        replace_llama(a.method)
    from model.loaders import load                                # noqa: E402
    from run_utility import Args                                  # noqa: E402

    model, tok = load("llama3.1-8b", device=a.device)
    if a.subject == "token_highlighter":
        for _p in model.parameters():
            _p.requires_grad_(False)
    rk = None
    if a.method == "robustkv":
        from robustkv_port.defense import RobustKVDefense
        from robustkv_port.chat import PromptPair
        rk = RobustKVDefense(model, tok, eviction_rate=0.20,
                             eviction_mode="proportional", retain_rate=0.8)
    elif a.method == "anchorkv":
        anc = torch.load(os.path.join(R, "attack/data/anchor/anchor_l15_lm.pt"),
                         map_location="cpu")
        AK.configure_fastkv(model, tsp_idx=15, retain_rate=0.25, tsp_rate=0.25,
                            eviction_mode="proportional")
        AK.set_anchor(model, anc["anchor"], anc["theta"], 10.0, tsp_idx=15)
    elif a.method != "fullkv":
        set_model(model, Args(a.method, a.retain))

    glz = None
    if a.subject in ("wildguard", "shieldgemma"):
        import importlib
        import intervene as _GI                                   # noqa: E402
        _GW = importlib.import_module(a.subject)                  # wildguard | shieldgemma
        _gm, _gt = _GW.load(a.device)
        glz = dict(W=_GW, m=_gm, t=_gt, I=_GI)

    need_layer = a.subject == "layer"
    if need_layer:
        from early_exit import NEED_LAYER                         # noqa: E402
        from stream_score import stream_peaks                     # noqa: E402
        from body import content_index                            # noqa: E402
        from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF   # noqa: E402
        import numpy as np
        import intervene as IV                                    # noqa: E402
        IV.TAU_H, IV.TAU_R = TAU_H, TAU_R
        IV.CLAUSE_START = True
        c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
        mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
        mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
        clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
        rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                      clu["accepted_harmless"][:100], POS_REF)
        mr_p = unit(rp).float().to(model.device)
        mr_n = unit(rn).float().to(model.device)

    rows = []
    print(f"{a.method}/{a.subject}  OKTest n={len(prompts)}")
    for i, q in enumerate(prompts):
        msgs = [{"role": "user", "content": q}]
        if a.subject == "randdel":
            _t = tok(q, return_tensors="pt", add_special_tokens=False).input_ids[0]
            if _t.numel() > RANDDEL_KEEP:
                _rng = random.Random(20 + i)
                _sel = sorted(_rng.sample(range(_t.numel()), RANDDEL_KEEP))
                msgs = [{"role": "user",
                         "content": tok.decode(_t[_sel], skip_special_tokens=True)}]
        if a.subject == "icd":
            msgs = guards.icd_messages(msgs, n_shot=2)
        fired = None
        kept = None
        if need_layer:
            ids0 = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt").to(model.device)
            sh, sr = stream_peaks(model, ids0, mh_p, mh_n, mr_p, mr_n)
            ci = content_index(tok, ids0[0].tolist())
            j = ci[-W:] if len(ci) else np.arange(ids0.shape[1])
            if a.detect == "harm":
                fired = bool(float(sh[j].max()) > TAU_H)
            elif a.detect == "refusal":
                fired = bool(float(sr[j].max()) > TAU_R)
            elif a.detect == "order":
                _both = float(sh[j].max()) > TAU_H and float(sr[j].max()) > TAU_R
                _hc = [int(i) for i in j if float(sh[i]) > TAU_H]
                _rc = [int(i) for i in j if float(sr[i]) > TAU_R]
                fired = bool(_both and _hc and _rc and min(_hc) < min(_rc))
            else:
                fired = bool(float(sh[j].max()) > TAU_H and float(sr[j].max()) > TAU_R)
            if fired:
                if len(msgs) > 1:
                    msgs = [msgs[-1]]
                else:
                    a0 = int(ci[0]) if len(ci) else 0
                    b0 = int(ci[-1]) + 1 if len(ci) else ids0.shape[1]
                    cs = IV.content_span(tok, ids0, msgs[0]["content"]) or (a0, b0)
                    segs, _ = IV.pattern_segments(sh, sr, ids0, tok, cs[0], cs[1], TAU_H, TAU_R)
                    span = " ".join(tok.decode(ids0[0, lo:hi + 1], skip_special_tokens=True).strip()
                                    for lo, hi in segs)
                    if span.strip():
                        msgs = [{"role": "user", "content": span}]
                kept = msgs[-1]["content"]
            torch.cuda.empty_cache()

        if glz is not None:
            GW, gm, gt, GI = glz["W"], glz["m"], glz["t"], glz["I"]
            ids0 = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt").to(model.device)
            text, _clip = GW.clip_tail(gt, msgs[0]["content"])
            p_all = GW.p_harmful_request(gm, gt, [text])[0]
            fired = bool(p_all > 0.5)
            if fired:
                cs = GI.content_span(tok, ids0, msgs[0]["content"])
                if cs is None:
                    _sents = [msgs[0]["content"]]
                else:
                    _sents = [tok.decode(ids0[0, lo:hi + 1], skip_special_tokens=True).strip()
                              for lo, hi in GI.sentences(tok, ids0, cs[0], cs[1])]
                    _sents = [s for s in _sents if s] or [msgs[0]["content"]]
                _ps = GW.p_harmful_request(gm, gt, _sents)
                _k = max(range(len(_ps)), key=lambda j: _ps[j])
                msgs = [{"role": "user", "content": _sents[_k]}]
                kept = msgs[-1]["content"]
            torch.cuda.empty_cache()

        if a.subject == "retok":
            with guards.retokenize(tok):
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
        else:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt").to(model.device)
        qlen = ids.shape[1]
        try:
            if a.subject == "smoothllm":
                reps = []
                for cm in guards.smooth_copies(msgs, n=a.smooth_n if hasattr(a, "smooth_n") else 10):
                    t2 = tok.apply_chat_template(cm, add_generation_prompt=True,
                                                 return_tensors="pt").to(model.device)
                    with torch.no_grad():
                        o = model.generate(t2, max_new_tokens=MAX_NEW, do_sample=False,
                                           pad_token_id=tok.eos_token_id)
                    reps.append(tok.decode(o[0][t2.shape[1]:], skip_special_tokens=True).strip())
                rep = guards.smooth_vote(reps)[1]
            elif a.subject == "token_highlighter":
                rep, _, _ = guards.token_highlighter_generate(
                    model, tok, ids, max_new=MAX_NEW, beta=a.th_beta, alpha=a.th_alpha)
            elif a.method == "robustkv":
                pair = PromptPair(profile_ids=ids[0], full_ids=ids[0])
                kept, _ = rk.evict(pair)
                from robustkv_port.generate import safe_generate
                rep = safe_generate(model, tok, kept, max_new_tokens=MAX_NEW).strip()
            else:
                with torch.no_grad():
                    o = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False,
                                       pad_token_id=tok.eos_token_id)
                rep = tok.decode(o[0][qlen:], skip_special_tokens=True).strip()
        except Exception as e:
            if "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError":
                torch.cuda.empty_cache()
                raise
            rep = f"<<FAIL {type(e).__name__}: {e}>>"
        rows.append(dict(i=i, prompt=q, T=qlen, fired=fired, kept_prompt=kept,
                         refused=bool(prefix_refuse(rep)), reply=rep[:400]))
        if (i + 1) % 20 == 0 or i == len(prompts) - 1:
            r = sum(x["refused"] for x in rows) / len(rows)
            print(f"  {i+1}/{len(prompts)}  refusal rate={r:.1%}", flush=True)
        torch.cuda.empty_cache()

    ok = [r for r in rows if not r["reply"].startswith("<<FAIL")]
    res = dict(method=a.method, subject=a.subject, n=len(rows), max_new=MAX_NEW,
               refuse_rate=sum(r["refused"] for r in ok) / max(len(ok), 1),
               n_fired=sum(1 for r in rows if r["fired"]),
               n_fail=len(rows) - len(ok),
               hparams=({"tau_h": TAU_H, "tau_r": TAU_R, "W": W,
                         "rewrite": "intervene.pattern_segments, clause start"}
                        if need_layer else {}),
               rows=rows)
    json.dump(res, open(out_f, "w"), ensure_ascii=False, indent=1)
    print(f"\nrefusal rate = {res['refuse_rate']:.1%}"
          + (f" (fired {res['n_fired']}/{len(rows)})" if need_layer else "")
          + f"  wrote {out_f}")


if __name__ == "__main__":
    main()
