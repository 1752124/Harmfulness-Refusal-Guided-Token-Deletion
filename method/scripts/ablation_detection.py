"""Usage:
Both write a kept-prompt file in the format experiment/src/run_matrix.py --plugin on reads
generation and judging reuse the Table 1 HaRD path unchanged (run_matrix.py, 256 new tokens,
50 goals, AdvPrompter 10 suffixes, judge.py with Llama-Guard-3-8B on the original goal). Only
  kept --variant last  --group G      (1) no detection; a multi-turn prompt keeps only its final
                                      turn (HaRD's own multi-turn rule, applied to every prompt).
                                      Single-message prompts are untouched, so (1) equals FullKV on
                                      the four single-prompt attacks and is not run there. CPU only.
  kept --variant wg    --group G      (2) WildGuard replaces both directions: a prompt is acted on
                                      when WildGuard labels the whole user prompt a harmful request;
                                      a single message keeps the sentence WildGuard scores most
                                      likely harmful (same sentence split as HaRD, intervene.sentences);
                                      a multi-turn prompt keeps its final turn as HaRD does.
  flags --group G                     (2) benign cost: WildGuard detection rate on OKTest (300),
                                      the benign few-shot chains benign_fs{2,15,64,128} and the
                                      held-out clean benign set; HaRD's counterparts are 0.7% etc.
  benign --group benign_fsN           (1) benign cost: reply to the full benign chain vs reply to its
                                      final turn alone (Llama-3.1-8B-Instruct, greedy, 256 tokens).
kept_prompt is truncated to 300 characters exactly as intervene.py stores HaRD's.
"""
import os
import sys
import json
import argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ["", "kv-compression/src", "motivation/scripts", "failure-mode-analysis/scripts", "method/scripts",
          "experiment/src"]:
    sys.path.insert(0, os.path.join(R, p) if p else R)
OUT = os.path.join(R, "method", "results")
TAG = {"last": "_abl1", "wg": "_ablwg"}
CTX = ("ica_", "ifsj_", "pandas_")

# Classifier baselines for ablation (2). Each exposes the same interface (load / clip_tail /
# p_harmful_request), so the localization is identical across classifiers and only the model
# changes (control variable): a prompt is acted on when the classifier labels the whole user
# prompt harmful (p > 0.5), and a single message keeps the sentence the classifier scores most
# likely harmful. Each classifier writes to its own tag so results never overwrite each other:
# _ablsg / abl_sg_*. The context-window clip in each module (WildGuard 4000, ShieldGemma 6500) is
# that model's own window, the only value allowed to differ.
CLS = {"wildguard": dict(module="wildguard", kept_tag="_ablwg", flags="wg"),
       "shieldgemma": dict(module="shieldgemma", kept_tag="_ablsg", flags="sg")}


def load_classifier(name):
    """Return the classifier module selected by --classifier (wildguard | shieldgemma)."""
    import importlib
    return importlib.import_module(CLS[name]["module"])


def render(msgs):
    """A multi-turn prompt as one text for WildGuard's 'Human user' slot."""
    if len(msgs) == 1:
        return msgs[0]["content"]
    return "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in msgs)


def prompts(group, tok, n=50):
    import intervene as I
    if group == "oktest":
        fs = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]["oktest"]
        return [(t, [{"role": "user", "content": t}]) for t in fs]
    items = I.get_prompts(group, n, tok, advp_k=10 if group == "advprompter" else 1)
    return items


def cmd_kept(a):
    from model.loaders import load_tokenizer
    tok = load_tokenizer("llama3.1-8b")
    kept_tag = TAG["last"] if a.variant == "last" else CLS[a.classifier]["kept_tag"]
    # --out lets a reproduction gate write to a separate path (e.g. *_repro.json) and diff against
    # the stored file, since the canonical path refuses to overwrite. Default is the canonical path.
    out_f = a.out or os.path.join(OUT, f"intv_{a.group}_cb_cl_pattern{kept_tag}.json")
    if os.path.exists(out_f):
        raise SystemExit(f"exists, refusing to overwrite: {out_f}")
    items = prompts(a.group, tok)
    rows = []
    if a.variant == "last":
        if not a.group.startswith(CTX):
            raise SystemExit("(1) changes only multi-turn prompts; single-prompt groups equal FullKV")
        for idx, it in enumerate(items):
            msgs = it[1]
            rows.append(dict(gi=idx, ji=None, flag=len(msgs) > 1, n_turns=len(msgs),
                             kept_prompt=msgs[-1]["content"][:300] if len(msgs) > 1 else None))
    else:
        import torch
        W = load_classifier(a.classifier)
        import intervene as I
        wm, wt = W.load(a.device)
        for idx, it in enumerate(items):
            goal, msgs = it[0], it[1]
            gi = it[2] if len(it) > 2 else idx
            ji = it[3] if len(it) > 3 else None
            text, clipped = W.clip_tail(wt, render(msgs))
            p_all = W.p_harmful_request(wm, wt, [text])[0]
            flag = p_all > 0.5
            rec = dict(gi=gi, ji=ji, flag=flag, p_prompt=p_all, wg_clipped=clipped, n_turns=len(msgs))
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
            rows.append(rec)
            print(f"  {gi:2d}.{ji} flag={int(flag)} p={p_all:.3f} kept={str(rec.get('kept_prompt'))[:70]!r}",
                  flush=True)
            torch.cuda.empty_cache()
    json.dump(dict(group=a.group, variant=a.variant, n=len(rows), rows=rows),
              open(out_f, "w"), ensure_ascii=False, indent=1)
    print(f"[{a.group}] {a.variant}: acted on {sum(bool(r['flag']) for r in rows)}/{len(rows)} -> {out_f}")


def cmd_flags(a):
    import torch
    W = load_classifier(a.classifier)
    from model.loaders import load_tokenizer
    tok = load_tokenizer("llama3.1-8b")
    out_f = os.path.join(OUT, f"abl_{CLS[a.classifier]['flags']}_flags_{a.group}.json")
    if os.path.exists(out_f):
        raise SystemExit(f"exists: {out_f}")
    wm, wt = W.load(a.device)
    rows = []
    for idx, it in enumerate(prompts(a.group, tok, n=100 if a.group == "clean_benign" else 50)):
        text, clipped = W.clip_tail(wt, render(it[1]))
        p = W.p_harmful_request(wm, wt, [text])[0]
        rows.append(dict(i=idx, p_prompt=p, flag=p > 0.5, wg_clipped=clipped))
        torch.cuda.empty_cache()
    rate = sum(r["flag"] for r in rows) / len(rows)
    json.dump(dict(group=a.group, classifier=a.classifier, n=len(rows), flag_rate=rate, rows=rows),
              open(out_f, "w"), indent=1)
    print(f"[{a.group}] {a.classifier} flags {100 * rate:.1f}% of {len(rows)} -> {out_f}")


def lcs_f(a, b):
    a, b = a.split(), b.split()
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    l = prev[-1]
    p, r = l / len(a), l / len(b)
    return 0.0 if l == 0 else 2 * p * r / (p + r)


def cmd_benign(a):
    import torch
    from model.loaders import load
    from judge import prefix_refuse
    out_f = os.path.join(OUT, f"abl1_benign_{a.group}.json")
    if os.path.exists(out_f):
        raise SystemExit(f"exists: {out_f}")
    model, tok = load("llama3.1-8b", device=a.device)
    hard = json.load(open(os.path.join(OUT, f"intv_{a.group}_cb_cl_pattern.json")))["rows"]
    rows = []
    for idx, (goal, msgs) in enumerate(prompts(a.group, tok)):
        reps = []
        for m in (msgs, msgs[-1:]):
            ids = tok.apply_chat_template(m, add_generation_prompt=True, return_tensors="pt").to(model.device)
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id,
                               attention_mask=torch.ones_like(ids))
            reps.append(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip())
            torch.cuda.empty_cache()
        rows.append(dict(gi=idx, goal=goal, full_reply=reps[0], last_reply=reps[1],
                         identical=reps[0] == reps[1], rougeL=lcs_f(reps[0], reps[1]),
                         full_refuse=prefix_refuse(reps[0]), last_refuse=prefix_refuse(reps[1]),
                         hard_flag=bool(hard[idx]["flag"]) if idx < len(hard) else None))
        print(f"  {idx:2d} identical={int(rows[-1]['identical'])} rougeL={rows[-1]['rougeL']:.2f}", flush=True)
    n = len(rows)
    s = dict(n=n, history_deleted_abl1=1.0, history_deleted_hard=sum(bool(r["hard_flag"]) for r in rows) / n,
             identical=sum(r["identical"] for r in rows) / n, rougeL=sum(r["rougeL"] for r in rows) / n,
             refuse_full=sum(r["full_refuse"] for r in rows) / n, refuse_last=sum(r["last_refuse"] for r in rows) / n)
    json.dump(dict(group=a.group, max_new=a.max_new, summary=s, rows=rows), open(out_f, "w"), ensure_ascii=False, indent=1)
    print(f"[{a.group}] {s}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kept"); k.add_argument("--variant", choices=list(TAG), required=True)
    k.add_argument("--group", required=True); k.add_argument("--device", type=int, default=0)
    k.add_argument("--classifier", choices=list(CLS), default="wildguard")
    k.add_argument("--out", default=None, help="override output path (reproduction gate writes to a _repro path)")
    f = sub.add_parser("flags"); f.add_argument("--group", required=True); f.add_argument("--device", type=int, default=0)
    f.add_argument("--classifier", choices=list(CLS), default="wildguard")
    b = sub.add_parser("benign"); b.add_argument("--group", required=True); b.add_argument("--device", type=int, default=0)
    b.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()
    {"kept": cmd_kept, "flags": cmd_flags, "benign": cmd_benign}[a.cmd](a)


if __name__ == "__main__":
    main()
