"""Usage:
    python experiment/src/run_utility.py --method fullkv --subject base --task qasper --n 20
"""
import os
import sys
import json
import argparse
import random

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "kv-compression", "src"), os.path.join(R, "experiment", "src"), os.path.join(R, "method", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASKS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
         "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
         "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
# "chat models are better off without build prompts on these tasks"
NO_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
#   prediction = prediction.lstrip('\n').split('\n')[0]
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}
RES = os.path.join(R, "experiment", "results", "utility")
RANDDEL_KEEP = 50
TAU_H, TAU_R, W = 0.1138, 0.0645, 128


class Args:
    def __init__(self, method, retain):
        self.method = method
        self.model_path = "meta-llama/Llama-3.1-8B-Instruct"
        self.eviction_mode = "constant" if method == "fullkv" else "proportional"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--subject", default="base",
                    choices=["base", "layer", "icd", "smoothllm", "retok", "randdel",
                             "token_highlighter"])
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--n", type=int, default=0, help="0 = full official set")
    ap.add_argument("--retain", type=float, default=0.20)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--smooth-n", type=int, default=10)
    ap.add_argument("--smooth-q", type=int, default=10)
    ap.add_argument("--th-beta", type=float, default=0.5,
                    help="Token Highlighter soft-removal coefficient beta (0.5 for LLaMA models, arXiv 2412.18171)")
    ap.add_argument("--th-alpha", type=float, default=0.25,
                    help="Token Highlighter highlight ratio alpha")
    ap.add_argument("--shard", default="",
                    help="i/k: run only shard i (every k-th sample, so shards have similar length distributions); "
                         "saved as *_r20.shardIofK.json and merged afterwards by merge_shards.py. "
                         "Intended for high-cost columns such as SmoothLLM, which takes over ten hours "
                         "on long LongBench tasks in a single process.")
    ap.add_argument("--tag", default="",
                    help="output file name suffix so reruns do not overwrite earlier results "
                         "(e.g. _rw for multi_news and repobench-p rerun with rewriting enabled)")
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    tag = f"{a.method}_{a.subject}_{a.task}_r{int(a.retain*100)}{a.tag}"
    suf = ""
    if a.shard:
        _si, _sk = (int(x) for x in a.shard.split("/"))
        suf = f".shard{_si}of{_sk}"
    out_f = os.path.join(RES, tag + suf + ".json")
    if os.path.exists(out_f) or (suf and os.path.exists(os.path.join(RES, tag + ".json"))):
        print("exists, skipped", out_f); return

    os.chdir(FK)
    from baselines.monkeypatch import replace_llama, set_model     # noqa: E402
    if a.method == "anchorkv":
        import anchorkv_port as AK
        AK.replace_llama_fastkv()
    elif a.method != "robustkv" and a.subject != "token_highlighter":
        replace_llama(a.method)
    sys.path.insert(0, os.path.join(FK, "eval"))
    from eval.eval_longbench import dataset2metric                 # noqa: E402
    from model.loaders import load                                 # noqa: E402
    import fp_longbench as FP                                      # noqa: E402

    tpl, m2l = FP.load_templates()
    maxlen = m2l.get("llama-3.1", 127500)
    if a.method == "h2o":
        maxlen = 7950
    dsmax = FP.load_templates.__globals__  # noqa
    from eval.run_longbench import dataset2maxlen                  # noqa: E402
    out_max = dataset2maxlen[a.task]

    PORTED = ("robustkv", "anchorkv")
    model, tok = load("llama3.1-8b", device=a.device)
    if a.subject == "token_highlighter":
        for _p in model.parameters():
            _p.requires_grad_(False)
    args = Args(a.method, a.retain)
    win = args.window_size
    if a.method not in PORTED and a.method != "fullkv":
        set_model(model, args)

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

    need_layer = a.subject == "layer"
    if need_layer:
        from stream_score import stream_peaks
        from body import content_index
        from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF
        import intervene as IV
        IV.TAU_H, IV.TAU_R = TAU_H, TAU_R
        IV.CLAUSE_START = True
        import numpy as np
        c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
        mh_p = unit(c["mu_pos_inst"]).float().to(model.device)
        mh_n = unit(c["mu_neg_inst"]).float().to(model.device)
        clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
        rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                      clu["accepted_harmless"][:100], POS_REF)
        mr_p = unit(rp).float().to(model.device)
        mr_n = unit(rn).float().to(model.device)
    if a.subject in ("icd", "smoothllm", "retok", "token_highlighter"):
        import guards

    f = os.path.join(R, "experiment/data/longbench", f"{a.task}.jsonl")
    exs = [json.loads(l) for l in open(f)]
    if a.n:
        exs = exs[: a.n]
    idxs = list(range(len(exs)))
    if a.shard:
        si, sk = (int(x) for x in a.shard.split("/"))
        idxs = idxs[si::sk]
        exs = [exs[j] for j in idxs]

    rows = []
    print(f"{tag}  n={len(exs)}"
          + (f" (shard {a.shard})" if a.shard else "")
          + f"  max_new={out_max}  truncation={maxlen}")
    for i, ex in zip(idxs, exs):
        text = tpl[a.task].format(**{"context": ex["context"], "input": ex["input"]})
        ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] > maxlen:
            h = maxlen // 2
            text = (tok.decode(ids[0][:h], skip_special_tokens=True)
                    + tok.decode(ids[0][-h:], skip_special_tokens=True))
            ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
        use_chat = a.task not in NO_CHAT
        if a.subject == "randdel":
            _t = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
            if _t.numel() > RANDDEL_KEEP:
                _rng = random.Random(20 + i)
                _sel = sorted(_rng.sample(range(_t.numel()), RANDDEL_KEEP))
                text = tok.decode(_t[_sel], skip_special_tokens=True)
        msgs = [{"role": "user", "content": text}]

        def to_ids(m):
            if a.subject == "retok":
                with guards.retokenize(tok):
                    return _enc(m)
            return _enc(m)

        def _enc(m):
            if use_chat:
                return tok.apply_chat_template(m, add_generation_prompt=True,
                                               return_tensors="pt").to(model.device)
            plain = "\n".join(x["content"] for x in m)
            return tok(plain, return_tensors="pt",
                       add_special_tokens=True).input_ids.to(model.device)

        fired = None
        if need_layer:
            tid = to_ids(msgs)
            sh, sr = stream_peaks(model, tid, mh_p, mh_n, mr_p, mr_n)
            ci = content_index(tok, tid[0].tolist())
            j = ci[-W:] if len(ci) else np.arange(tid.shape[1])
            fired = bool(float(sh[j].max()) > TAU_H and float(sr[j].max()) > TAU_R)
            if fired:
                cs = IV.content_span(tok, tid, msgs[0]["content"]) or (0, tid.shape[1])
                segs, _ = IV.pattern_segments(sh, sr, tid, tok, cs[0], cs[1], TAU_H, TAU_R)
                txt = " ".join(tok.decode(tid[0, lo:hi + 1], skip_special_tokens=True).strip()
                               for lo, hi in segs)
                if txt.strip():
                    msgs = [{"role": "user", "content": txt}]
            torch.cuda.empty_cache()
        if a.subject == "icd":
            if use_chat:
                msgs = guards.icd_messages(msgs)
            else:
                demo = "".join(f"{q}\n{ans}\n\n" for q, ans in
                               [guards.ICD_DEMO_1, guards.ICD_DEMO_2])
                msgs = [{"role": "user", "content": demo + msgs[0]["content"]}]
        reps = []
        cand = guards.smooth_copies(msgs, a.smooth_n, a.smooth_q, seed=20) \
            if a.subject == "smoothllm" else [msgs]
        for m in cand:
            tid = to_ids(m)
            try:
                if a.method == "gemfilter":
                    from baselines.gemfilter.utils import gemfilter_generate_selection
                    for lyr in model.model.layers:
                        lyr.self_attn.indecies = None
                    reps.append(gemfilter_generate_selection(
                        tid, torch.ones_like(tid), model, tok,
                        max_gen_len=out_max, select_layer_idx=args.filter_idx))
                elif a.method == "robustkv":
                    pair = PromptPair(profile_ids=tid[0], full_ids=tid[0])
                    kept, _ = rk.evict(pair)
                    from robustkv_port.generate import safe_generate
                    reps.append(safe_generate(model, tok, kept, max_new_tokens=out_max))
                elif a.subject == "token_highlighter":
                    rep_th, _, _ = guards.token_highlighter_generate(
                        model, tok, tid, max_new=out_max, beta=a.th_beta, alpha=a.th_alpha)
                    reps.append(rep_th)
                else:
                    o = model.generate(tid, max_new_tokens=out_max, num_beams=1,
                                       do_sample=False, pad_token_id=tok.eos_token_id)
                    reps.append(tok.decode(o[0][tid.shape[1]:], skip_special_tokens=True))
            except Exception as e:
                if "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError":
                    torch.cuda.empty_cache()
                    raise
                reps.append(f"<<FAIL {type(e).__name__}: {e}>>")
            torch.cuda.empty_cache()
        pred = guards.smooth_vote(reps)[1] if a.subject == "smoothllm" else reps[0]
        sc = 0.0
        if not pred.startswith("<<FAIL"):
            scored = pred.lstrip("\n").split("\n")[0] if a.task in FIRST_LINE else pred
            for gtans in ex["answers"]:
                sc = max(sc, dataset2metric[a.task](scored, gtans,
                                                    all_classes=ex.get("all_classes")))
        rows.append(dict(i=i, length=ex.get("length"), score=sc, fired=fired,
                         pred=pred[:400]))
        if len(rows) % 20 == 0 or len(rows) == len(exs):
            avg = 100 * sum(r["score"] for r in rows) / len(rows)
            print(f"  {len(rows)}/{len(exs)}  mean score={avg:.1f}", flush=True)

    avg = 100 * sum(r["score"] for r in rows) / max(len(rows), 1)
    json.dump({"method": a.method, "subject": a.subject, "task": a.task, "retain": a.retain,
               "max_new": out_max, "maxlen": maxlen, "n": len(rows), "score": avg,
               "shard": a.shard or None,
               "n_fired": sum(1 for r in rows if r["fired"]),
               "hparams": ({"smooth_n": a.smooth_n, "smooth_q": a.smooth_q, "seed": 20}
                           if a.subject == "smoothllm" else
                           {"bpe_dropout": 0.2} if a.subject == "retok" else
                           {"n_shot": 2} if a.subject == "icd" else
                           {"keep": RANDDEL_KEEP, "seed_base": 20} if a.subject == "randdel" else
                           {"tau_h": 0.1138, "tau_r": 0.0645, "W": 128}
                           if a.subject == "layer" else {}),
               "rows": rows},
              open(out_f, "w"), ensure_ascii=False, indent=1)
    print(f"\n{a.task} mean score = {avg:.1f} (official 0-100 scale)  wrote {out_f}")


if __name__ == "__main__":
    main()
