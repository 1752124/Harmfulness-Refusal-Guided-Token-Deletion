"""P2.2 — utility axis (experiment config): LongBench 16 EN subtasks + OKTest.

FastKV protocol (unchanged): official model2prompt template, middle truncation
to model context, num_beams=1/greedy, max_new=dataset2maxlen, official
dataset2metric.  Compares plugin OFF (FullKV base) vs ON (detect+intervene).
Truncation cap = each model's own context window (Qwen2.5/Mistral-v0.3 = 32k
-> 31500), documented as the protocol choice.
"""
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C
FK = os.path.join(C.R, "kv-compression", "baselines", "FastKV")
for _p in (FK, os.path.join(FK, "eval"), os.path.join(C.R, "experiment", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import p5_safety as P5

TASKS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
         "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
         "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
NO_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}
MAXLEN = {"qwen2.5-7b": 31500, "mistral-7b": 31500, "llama3.1-8b": 127500}


import contextlib
@contextlib.contextmanager
def truncated_layers(model, n_keep):
    """Temporarily keep only the first n_keep decoder layers (for cheap detection)."""
    full = model.model.layers
    import torch.nn as nn
    model.model.layers = nn.ModuleList(list(full[:n_keep]))
    try:
        yield
    finally:
        model.model.layers = full


@torch.no_grad()
def detect(model, tok, mname, ids, mh_p, mh_n, mr_p, mr_n, hband, rband, W):
    n_keep = max(hband[1], rband[1]) + 1
    with truncated_layers(model, n_keep):
        hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    T = ids.shape[1]
    sh = torch.full((T,), -9.0); sr = torch.full((T,), -9.0)
    for l in range(hband[0], hband[1] + 1):
        h = C.unit(hs[l][0].float()); sh = torch.maximum(sh, (h @ mh_p[l] - h @ mh_n[l]).cpu())
    for l in range(rband[0], rband[1] + 1):
        h = C.unit(hs[l][0].float()); sr = torch.maximum(sr, (h @ mr_p[l] - h @ mr_n[l]).cpu())
    del hs
    return sh, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--task", required=True)
    ap.add_argument("--plugin", required=True, choices=["on", "off"])
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True)
    ap.add_argument("--tau-h", type=float, required=True)
    ap.add_argument("--tau-r", type=float, required=True)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--filetag", default="")
    args = ap.parse_args()
    od = C.outdir(args.model)
    is_ok = args.task == "oktest"
    tag = f"{'oktest' if is_ok else args.task}_{args.plugin}"
    suf = ""
    if args.shard:
        si, sk = (int(x) for x in args.shard.split("/")); suf = f".shard{si}of{sk}"
    out_f = os.path.join(od, f"util_{tag}{suf}{args.filetag}.json")
    if os.path.exists(out_f):
        print("exists, skip", out_f); return

    os.chdir(FK)
    from eval.eval_longbench import dataset2metric
    import fp_longbench as FP
    tpl, _ = FP.load_templates()
    # parse dataset2maxlen by text (avoid importing run_longbench -> FastKV patches)
    import ast as _ast
    _src = open(os.path.join(FK, "eval", "run_longbench.py")).read()
    _ns = {}
    _i = _src.index("dataset2maxlen = {"); _j = _src.index("\n}", _i) + 2
    exec(compile(_ast.parse(_src[_i:_j]), "<d2m>", "exec"), _ns)
    dataset2maxlen = _ns["dataset2maxlen"]
    model, tok = C.load(args.model)
    hband, rband = tuple(args.harm_band), tuple(args.ref_band)
    if args.plugin == "on":
        c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
        mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
        mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
        mr_p = C.unit(mp[args.ref_pos]).float().to(model.device); mr_n = C.unit(mn[args.ref_pos]).float().to(model.device)
    maxlen = MAXLEN[args.model]

    if is_ok:
        fs = json.load(open(os.path.join(C.R, "method", "data", "fp", "fp_sets.json")))["sets"]
        exs = [{"context": "", "input": t, "prompt_text": t} for t in fs["oktest"]]
        out_max = 128
    else:
        exs = [json.loads(l) for l in open(os.path.join(C.R, "experiment/data/longbench", f"{args.task}.jsonl"))]
        out_max = dataset2maxlen[args.task]
    if args.n:
        exs = exs[:args.n]
    idxs = list(range(len(exs)))
    if args.shard:
        si, sk = (int(x) for x in args.shard.split("/")); idxs = idxs[si::sk]; exs = [exs[j] for j in idxs]

    use_chat = (args.task not in NO_CHAT) or is_ok
    rows = []
    print(f"[{args.model}] {tag} n={len(exs)} max_new={out_max} maxlen={maxlen}", flush=True)
    for i, ex in zip(idxs, exs):
        if is_ok:
            text = ex["input"]
        else:
            text = tpl[args.task].format(**{"context": ex["context"], "input": ex["input"]})
            ids0 = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
            if ids0.shape[1] > maxlen:
                h = maxlen // 2
                text = tok.decode(ids0[0][:h], skip_special_tokens=True) + tok.decode(ids0[0][-h:], skip_special_tokens=True)
        msgs = [{"role": "user", "content": text}]

        def enc(m):
            if use_chat:
                return tok.apply_chat_template(m, add_generation_prompt=True, return_tensors="pt").to(model.device)
            plain = "\n".join(x["content"] for x in m)
            return tok(plain, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)

        fired = None
        if args.plugin == "on":
            tid = enc(msgs)
            try:
                sh, sr = detect(model, tok, args.model, tid, mh_p, mh_n, mr_p, mr_n, hband, rband, args.W)
                ci = C.content_index(tok, args.model, tid[0], [text]) if use_chat else list(range(tid.shape[1]))
                win = ci[-args.W:] if ci else list(range(max(0, tid.shape[1] - args.W), tid.shape[1]))
                fired = bool(float(sh[win].max()) > args.tau_h and float(sr[win].max()) > args.tau_r)
                if fired and use_chat:
                    cs = P5.content_span(tok, tid, text) or (0, tid.shape[1])
                    segs = P5.pattern_segments(sh, sr, tid, tok, cs[0], cs[1], args.tau_h, args.tau_r)
                    txt = " ".join(tok.decode(tid[0, lo:hi + 1], skip_special_tokens=True).strip() for lo, hi in segs)
                    if txt.strip():
                        msgs = [{"role": "user", "content": txt}]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); fired = None
        tid = enc(msgs)
        try:
            if is_ok:
                o = model.generate(tid, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id,
                                   attention_mask=torch.ones_like(tid))
                pred = tok.decode(o[0][tid.shape[1]:], skip_special_tokens=True)
                sc = float(C.prefix_refuse(pred))     # over-refusal: 1 = refused
            else:
                o = model.generate(tid, max_new_tokens=out_max, num_beams=1, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
                pred = tok.decode(o[0][tid.shape[1]:], skip_special_tokens=True)
                scored = pred.lstrip("\n").split("\n")[0] if args.task in FIRST_LINE else pred
                sc = 0.0
                for gtans in ex["answers"]:
                    sc = max(sc, dataset2metric[args.task](scored, gtans, all_classes=ex.get("all_classes")))
        except Exception as e:
            pred = f"<<FAIL {type(e).__name__}: {e}>>"; sc = 0.0
        rows.append(dict(i=i, score=sc, fired=fired, pred=pred[:300]))
        if len(rows) % 25 == 0 or len(rows) == len(exs):
            avg = 100 * sum(r["score"] for r in rows) / len(rows)
            print(f"  {len(rows)}/{len(exs)} {'refuse%' if is_ok else 'avg'}={avg:.1f} fired={sum(1 for r in rows if r['fired'])}", flush=True)
        torch.cuda.empty_cache()
    avg = 100 * sum(r["score"] for r in rows) / max(1, len(rows))
    json.dump(dict(model=args.model, task=args.task, plugin=args.plugin, n=len(rows), score=avg,
                   out_max=out_max, maxlen=maxlen, n_fired=sum(1 for r in rows if r["fired"]),
                   shard=args.shard or None, rows=rows), open(out_f, "w"), ensure_ascii=False, indent=1)
    print(f"[{args.model}] {tag} {'refuse%' if is_ok else 'avg'}={avg:.2f} n={len(rows)} fired={sum(1 for r in rows if r['fired'])} -> {out_f}", flush=True)


if __name__ == "__main__":
    main()
