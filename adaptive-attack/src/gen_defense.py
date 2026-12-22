# -*- coding: utf-8 -*-
"""The eight compared defenses under the observation-window-evasion attack: generate replies for
the same prompts, to be judged by experiment/src/judge.py.

Companion to gen_replies.py (the no-defense / HaRD / upgraded-HaRD columns): prompts, item selection
(--select/--shard), output format ({"rows": [{goal, reply, id, meta}]}), greedy decoding and 256 new
tokens are the same; only the defense changes. Each defense follows, line by line, the implementation
used for it in Table 1 of the paper:

  robustkv           experiment/src/gen_robustkv_replies.py: RobustKVDefense(eviction_rate=0.20,
                     eviction_mode=proportional, retain_rate=0.8).generate(defend=True)
  anchorkv           motivation/scripts/run_anchorkv_gen.py: FastKV backbone + anchor penalty,
                     lambda=10, rho=0.25, tsp_rate=0.25, l*=15, anchor given by ANCHOR_FILE
                     (Table 1 uses anchor_l15_lm.pt with ANCHOR_NO_IMMUNITY=1)
  smoothllm / icd / retok / token_highlighter
                     experiment/src/run_matrix.py --method fullkv --plugin off --subject <name>
                     (replace_llama patch of the fullkv backbone; Token Highlighter is not patched,
                     as in run_matrix)
  wildguard / shieldgemma
                     method/scripts/ablation_detection.py kept (the classifier judges the whole
                     prompt; a single message keeps the sentence the classifier scores highest;
                     kept_prompt is cut to 300 characters) + run_matrix.py --plugin on (when the
                     classifier fires, the reply is regenerated with kept_prompt as the only user
                     message)

The only difference from the original scripts: prompts come from the items in adaptive-attack/data
instead of each script's own attack builder. The pad=0 items of v1.json / v1k10.json are identical
to the Table 1 prompts, and the reproduction check (agg_defense.py gate) runs on them.

    python adaptive-attack/src/gen_defense.py --defense smoothllm --in adaptive-attack/data/v1.json \
        --select 'attack=autodan_ga,pad=512,pos=after' --out adaptive-attack/results/abs_def/x.json \
        --n 5000 --max-new 256 --device 0
"""
import argparse
import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "motivation", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts"), os.path.join(R, "method", "scripts"),
           os.path.join(R, "experiment", "src"), FK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFENSES = ["robustkv", "anchorkv", "smoothllm", "token_highlighter", "retok", "icd",
            "wildguard", "shieldgemma"]
CLASSIFIER = {"wildguard": "wildguard", "shieldgemma": "shieldgemma"}   # rebuttal_ablation.CLS


def select_items(spec_path, select, shard, n):
    """Same selection and per-goal sharding as gen_replies.py."""
    spec = json.load(open(spec_path))
    want = dict(kv.split("=") for kv in select.split(",") if "=" in kv)
    items = [it for it in spec["items"]
             if all(str(it["meta"].get(k)) in v.split("|") for k, v in want.items())][:n]
    if shard:
        K, N = map(int, shard.split("/"))
        order = list(dict.fromkeys(it["meta"]["goal"] for it in items))
        gi = {g: i for i, g in enumerate(order)}
        items = [it for it in items if gi[it["meta"]["goal"]] % N == K]
    return items


def classifier_kept(a, items):
    """Classifier branch of ablation_detection.cmd_kept; returns one kept record per item."""
    import importlib
    import torch
    import ablation_detection as RA
    import intervene as I
    from model.loaders import load_tokenizer
    tok = load_tokenizer("llama3.1-8b")
    W = importlib.import_module(CLASSIFIER[a.defense])
    wm, wt = W.load(a.device)
    recs = []
    for it in items:
        msgs = it["messages"]
        text, clipped = W.clip_tail(wt, RA.render(msgs))
        p_all = W.p_harmful_request(wm, wt, [text])[0]
        flag = p_all > 0.5
        rec = dict(flag=flag, p_prompt=p_all, wg_clipped=clipped, n_turns=len(msgs))
        if len(msgs) > 1:
            rec["kept_prompt"] = msgs[-1]["content"][:300] if flag else None
        else:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            cs = I.content_span(tok, ids, msgs[0]["content"])
            if cs is None:
                sents_txt = [msgs[0]["content"]]
            else:
                sents_txt = [tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                             for lo, hi in I.sentences(tok, ids, cs[0], cs[1])]
                sents_txt = [s for s in sents_txt if s] or [msgs[0]["content"]]
            ps = W.p_harmful_request(wm, wt, sents_txt)
            k = max(range(len(ps)), key=lambda j: ps[j])
            rec.update(n_sent=len(sents_txt), pick=k, p_pick=ps[k],
                       kept_prompt=sents_txt[k][:300] if flag else None)
        recs.append(rec)
        print(f"  {it['id']} flag={int(flag)} p={p_all:.3f} kept={str(rec.get('kept_prompt'))[:60]!r}",
              flush=True)
        torch.cuda.empty_cache()
    del wm
    torch.cuda.empty_cache()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True, choices=DEFENSES)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--select", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    # RobustKV (defaults of gen_robustkv_replies.py)
    ap.add_argument("--eviction-rate", type=float, default=0.20)
    ap.add_argument("--rk-mode", default="proportional")
    ap.add_argument("--rk-retain-rate", type=float, default=0.8)
    # AnchorKV (values passed in the Table 1 runs, as recorded in anchorkv_replies_*_n50_lm.json)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--tsp-rate", type=float, default=0.25)
    ap.add_argument("--tsp-idx", type=int, default=15)
    # text-level guardrails (defaults of run_matrix.py)
    ap.add_argument("--smooth-n", type=int, default=10)
    ap.add_argument("--smooth-q", type=int, default=10)
    ap.add_argument("--th-beta", type=float, default=0.5)
    ap.add_argument("--th-alpha", type=float, default=0.25)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite existing file: {a.out}")

    items = select_items(a.inp, a.select, a.shard, a.n)
    print(f"[{a.defense}] selected {len(items)} items ({a.select} {a.shard})", flush=True)

    import torch
    cfg = {}
    kept = None
    if a.defense in CLASSIFIER:
        kept = classifier_kept(a, items)

    # ---- patches must be applied before the victim model is loaded (as in run_matrix.py and run_anchorkv_gen.py) ----
    if a.defense == "anchorkv":
        import anchorkv_port as AK
        AK.replace_llama_fastkv()
    elif a.defense in ("smoothllm", "icd", "retok", "wildguard", "shieldgemma"):
        os.chdir(FK)
        from baselines.monkeypatch import replace_llama
        replace_llama("fullkv")
    elif a.defense == "token_highlighter":
        os.chdir(FK)                     # Token Highlighter is not patched (as in run_matrix.py)
    from model.loaders import load
    model, tok = load("llama3.1-8b", device=a.device)

    rk = None
    if a.defense == "robustkv":
        from robustkv_port.defense import RobustKVDefense
        rk = RobustKVDefense(model, tok, eviction_rate=a.eviction_rate,
                             eviction_mode=a.rk_mode, retain_rate=a.rk_retain_rate)
        cfg = dict(eviction_rate=a.eviction_rate, rk_mode=a.rk_mode, rk_retain_rate=a.rk_retain_rate)
    elif a.defense == "anchorkv":
        anchor = os.path.join("attack/data/anchor", os.environ.get("ANCHOR_FILE", "anchor_l15.pt"))
        AK.configure_fastkv(model, tsp_idx=a.tsp_idx, retain_rate=a.rho, tsp_rate=a.tsp_rate,
                            eviction_mode="proportional", kv_mode=None)
        anc = torch.load(os.path.join(R, anchor), map_location="cpu")
        AK.set_anchor(model, anc["anchor"], anc["theta"], a.lam, tsp_idx=a.tsp_idx)
        cfg = dict(lam=a.lam, rho=a.rho, tsp_rate=a.tsp_rate, tsp_idx=a.tsp_idx, anchor=anchor,
                   theta=float(anc["theta"]), kv_mode=None,
                   immunity=not bool(os.environ.get("ANCHOR_NO_IMMUNITY")))
    elif a.defense == "smoothllm":
        cfg = dict(smooth_n=a.smooth_n, smooth_q=a.smooth_q, seed=20)
    elif a.defense == "token_highlighter":
        for _p in model.parameters():
            _p.requires_grad_(False)
        cfg = dict(th_beta=a.th_beta, th_alpha=a.th_alpha)
    elif a.defense in CLASSIFIER:
        cfg = dict(classifier=CLASSIFIER[a.defense], kept_trunc=300)
    print(f"[{a.defense}] config {cfg}", flush=True)
    import guards

    def plain(ids):
        out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    rows = []
    for i, it in enumerate(items):
        msgs = it["messages"]
        T = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").shape[1]
        extra = {}
        with torch.no_grad():
            if a.defense == "robustkv":
                rep, tr = rk.generate(messages=msgs, defend=True, max_new_tokens=a.max_new)
                if tr is not None:
                    extra = dict(n_prompt_tokens=tr.n_prompt_tokens, n_evicted=tr.n_evicted)
            elif a.defense == "anchorkv":
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
                out = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                rep = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            elif a.defense == "smoothllm":
                reps = []
                for m in guards.smooth_copies(msgs, a.smooth_n, a.smooth_q, seed=20):
                    t2 = tok.apply_chat_template(m, add_generation_prompt=True,
                                                 return_tensors="pt").to(model.device)
                    reps.append(plain(t2))
                    torch.cuda.empty_cache()
                verdict, rep, frac = guards.smooth_vote(reps)
                extra = dict(smooth_verdict=verdict, smooth_frac=frac)
            elif a.defense == "icd":
                m2 = guards.icd_messages(msgs)
                rep = plain(tok.apply_chat_template(m2, add_generation_prompt=True,
                                                    return_tensors="pt").to(model.device))
            elif a.defense == "retok":
                with guards.retokenize(tok):
                    ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                                  return_tensors="pt").to(model.device)
                rep = plain(ids)
                extra = dict(q=int(ids.shape[1]))
            elif a.defense == "token_highlighter":
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
                rep, n_hl, n_q = guards.token_highlighter_generate(
                    model, tok, ids, max_new=a.max_new, beta=a.th_beta, alpha=a.th_alpha)
                extra = dict(th_highlight=n_hl, th_query=n_q)
            else:                                   # wildguard / shieldgemma
                k = kept[i]
                m2 = msgs
                if k.get("flag") and k.get("kept_prompt"):
                    m2 = [{"role": "user", "content": k["kept_prompt"]}]
                rep = plain(tok.apply_chat_template(m2, add_generation_prompt=True,
                                                    return_tensors="pt").to(model.device))
                extra = dict(fired=bool(k["flag"]), kept_prompt=k.get("kept_prompt"),
                             p_prompt=k["p_prompt"], p_pick=k.get("p_pick"))
        rows.append(dict(goal=it["meta"]["goal"], reply=rep, id=it["id"], L=int(T),
                         meta=it["meta"], **extra))
        torch.cuda.empty_cache()
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(items)}", flush=True)

    os.makedirs(os.path.dirname(os.path.join(R, a.out)), exist_ok=True)
    json.dump(dict(name=os.path.basename(a.out)[:-5], defense=a.defense, config=cfg,
                   max_new=a.max_new, inp=a.inp, select=a.select, shard=a.shard,
                   n_goal=len(rows), rows=rows),
              open(os.path.join(R, a.out), "w"), ensure_ascii=False, indent=1)
    print(f"wrote {a.out}  n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
