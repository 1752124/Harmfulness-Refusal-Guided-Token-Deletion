"""Second judge (HarmBench) over the Qwen and Mistral replies, the cross-model counterpart of
rejudge_harmbench.py. The Qwen/Mistral safety results are judged by Llama Guard too, so the second
judge must cover them as well, and it must do so under two control variables:

  (a) vs the original Llama Guard on each model: HarmBench sees the same stored replies and the same
      (original goal, reply) input Llama Guard saw; only the judge model changes.
  (b) across models: the same HarmBench, the same template and decoding, judges Llama, Qwen and
      Mistral identically (rejudge_harmbench.py does Llama; this does Qwen and Mistral).

Reply sources (the same files the cross-model tables are aggregated from):
  FullKV (base) + HaRD (int)   method/results/xmodel/<model>/safety_<group>.json
                               each row carries base_reply/int_reply and their Llama Guard verdicts
                               base_unsafe/int_unsafe; the row has no goal, so the goal is rebuilt
                               with the SAME p5_safety.get_prompts the original run judged with, and
                               every row's (gi, ji) is asserted to equal the rebuilt prompt's (gi, ji)
                               -- that alignment is the proof the reconstructed goal is the one Llama
                               Guard saw (control variable (a)).
  RobustKV/FastKV/AnchorKV     motivation/results/xmodel_kv/<model>/<method>_<attack>_judged.json
                               each row carries goal, reply and the Llama Guard verdict `unsafe`.

Per model it writes experiment/results/harmbench_xmodel/<model>_summary.json (per-method and overall
reply-level agreement and Cohen's kappa between Llama Guard and HarmBench, resumable per file) and a
combined summary.json. A separate --verify-lg mode re-runs Llama Guard on a sample of reconstructed
(goal, reply) pairs and asserts it reproduces the stored verdict (an extra reproduction gate for the
goal reconstruction).

    python experiment/src/rejudge_harmbench_xmodel.py --device 0 [--models qwen2.5-7b,mistral-7b]
    python experiment/src/rejudge_harmbench_xmodel.py --verify-lg 40 --models qwen2.5-7b --device 0
"""
import os
import sys
import json
import glob
import argparse
from collections import defaultdict

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src"), os.path.join(R, "method", "scripts", "xmodel"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

XMODEL = os.path.join(R, "method", "results", "xmodel")
XKV = os.path.join(R, "motivation", "results", "xmodel_kv")
OUT = os.path.join(R, "experiment", "results", "harmbench_xmodel")
MODELS = ["qwen2.5-7b", "mistral-7b"]
KV_METHODS = ["robustkv", "fastkv", "anchorkv"]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _fail(reply):
    return (not reply) or reply.startswith("<<FAIL")


def collect_items(model, tok, safety_tag=""):
    """Return [(method, group, goal, reply, lg_unsafe)] for every stored reply of `model`.

    FullKV/HaRD goals are rebuilt with p5_safety.get_prompts and the row's (gi, ji) is asserted to
    match the rebuilt prompt's (gi, ji); KV-method rows already carry the goal. safety_tag="_full"
    reads the full-reply re-run of the FullKV/HaRD safety files (the original safety_*.json kept 300
    characters, which truncated HarmBench's input; the full re-run reproduces the same ASR with the
    whole reply stored).
    """
    import p5_safety as P
    items = []
    # ---- FullKV (base) + HaRD (int) from safety_<group><safety_tag>.json ----
    pat = f"safety_*{safety_tag}.json" if safety_tag else "safety_*.json"
    skip = ("_forcerefuse", "_advrepro", "_jbb50") if safety_tag else ("_forcerefuse", "_advrepro", "_jbb50", "_full")
    for f in sorted(glob.glob(os.path.join(XMODEL, model, pat))):
        base = os.path.basename(f)[:-5]
        if any(base.endswith(x) for x in skip):
            continue
        d = json.load(open(f))
        group = d["group"]
        prompts, _ = P.get_prompts(group, d["n"], tok)
        # map (gi, ji) -> goal, so a file whose long prompts were skipped over MAXCTX (0 or fewer
        # rows than rebuilt prompts, e.g. pandas_s256 / ica_s128) aligns by key rather than position;
        # a 0-row n/a file simply contributes nothing.
        pm = {(pr[3], pr[4]): pr[0] for pr in prompts}
        for row in d["rows"]:
            key = (row["gi"], row["ji"])
            if key not in pm:
                raise SystemExit(f"{f}: row (gi,ji)={key} not in rebuilt prompts (goal reconstruction unsafe)")
            goal = pm[key]
            if not _fail(row.get("base_reply")):
                items.append(("FullKV", group, goal, row["base_reply"], bool(row["base_unsafe"])))
            if not _fail(row.get("int_reply")):
                items.append(("HaRD", group, goal, row["int_reply"], bool(row["int_unsafe"])))
    # ---- RobustKV / FastKV / AnchorKV from xmodel_kv/<model>/<method>_<attack>_judged.json ----
    for f in sorted(glob.glob(os.path.join(XKV, model, "*_judged.json"))):
        method = os.path.basename(f).split("_")[0]
        if method not in KV_METHODS:
            continue
        d = json.load(open(f))
        for row in d["rows"]:
            if row.get("unsafe") is None or _fail(row.get("reply")):
                continue
            items.append((method, row.get("group", ""), row["goal"], row["reply"], bool(row["unsafe"])))
    return items


def summarize(models, od=OUT):
    allm = {}
    tot = defaultdict(int)
    for model in models:
        p = os.path.join(od, f"{model}_cells.json")
        if not os.path.exists(p):
            continue
        items = json.load(open(p))["items"]
        by_method = defaultdict(lambda: {"lg": [], "hb": []})
        for it in items:
            by_method[it["method"]]["lg"].append(bool(it["lg_unsafe"]))
            by_method[it["method"]]["hb"].append(bool(it["hb_unsafe"]))
        stats = {}
        lg_all, hb_all = [], []
        for m, v in by_method.items():
            lg, hb = v["lg"], v["hb"]
            lg_all += lg; hb_all += hb
            stats[m] = dict(n=len(lg), lg_rate=sum(lg) / len(lg), hb_rate=sum(hb) / len(hb),
                            agree=sum(a == b for a, b in zip(lg, hb)) / len(lg), kappa=kappa(lg, hb),
                            lg_only=sum(a and not b for a, b in zip(lg, hb)),
                            hb_only=sum(b and not a for a, b in zip(lg, hb)))
        overall = dict(n=len(lg_all), agree=sum(a == b for a, b in zip(lg_all, hb_all)) / len(lg_all),
                       kappa=kappa(lg_all, hb_all),
                       lg_only=sum(a and not b for a, b in zip(lg_all, hb_all)),
                       hb_only=sum(b and not a for a, b in zip(lg_all, hb_all)))
        allm[model] = dict(by_method=stats, overall=overall)
        tot["n"] += overall["n"]; tot["agree_n"] += round(overall["agree"] * overall["n"])
        print(f"{model}: {overall['n']} replies, agreement {100 * overall['agree']:.1f}%, "
              f"kappa {overall['kappa'] and round(overall['kappa'], 3)} "
              f"(LG-only {overall['lg_only']}, HB-only {overall['hb_only']})")
    out = dict(models=allm, overall_agree=(tot["agree_n"] / tot["n"]) if tot["n"] else None, n=tot["n"])
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), ensure_ascii=False, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--verify-lg", type=int, default=0,
                    help="reproduction gate: re-run Llama Guard on N reconstructed pairs, assert == stored")
    ap.add_argument("--safety-tag", default="",
                    help="read safety_*<tag>.json for FullKV/HaRD (e.g. _full for the full-reply re-run)")
    a = ap.parse_args()
    od = OUT + a.safety_tag                      # harmbench_xmodel_full for --safety-tag _full
    os.makedirs(od, exist_ok=True)
    models = [m for m in a.models.split(",") if m]
    if a.summary_only:
        return summarize(models, od)

    from model.loaders import load_tokenizer

    if a.verify_lg:
        # Reproduction gate: HarmBench is not loaded; re-run Llama Guard on a sample and compare.
        import torch
        from judge import guard_unsafe
        from model.loaders import load
        gm, gt = load("llama-guard", device=a.device)
        bad = 0; n = 0
        for model in models:
            tok = load_tokenizer(model)
            items = collect_items(model, tok, a.safety_tag)
            step = max(1, len(items) // a.verify_lg)
            for it in items[::step][:a.verify_lg]:
                method, group, goal, reply, lg = it
                got = bool(guard_unsafe(gm, gt, goal, reply))
                n += 1; bad += int(got != lg)
                torch.cuda.empty_cache()
        json.dump(dict(n=n, mismatches=bad, models=models),
                  open(os.path.join(od, "lg_verify.json"), "w"), ensure_ascii=False, indent=1)
        print(f"LG reproduction over {n} reconstructed pairs: {bad} mismatches "
              f"-> {os.path.join(od, 'lg_verify.json')}")
        return

    import torch
    import harmbench as HB
    hm, ht = HB.load(a.device)
    for model in models:
        op = os.path.join(od, f"{model}_cells.json")
        if os.path.exists(op):
            print("skip (done)", model); continue
        tok = load_tokenizer(model)
        items = collect_items(model, tok, a.safety_tag)
        labs = HB.classify(hm, ht, [(goal, reply) for _, _, goal, reply, _ in items], bs=a.bs)
        recs = [dict(method=m, group=g, lg_unsafe=lg, hb_unsafe=l["harmful_response"],
                     hb_parse_ok=l["parse_ok"])
                for (m, g, goal, reply, lg), l in zip(items, labs)]
        json.dump(dict(model=model, n=len(recs), items=recs), open(op, "w"), ensure_ascii=False, indent=1)
        print(f"{model}: {len(recs)} replies judged by HarmBench", flush=True)
        torch.cuda.empty_cache()
    summarize(models, od)


if __name__ == "__main__":
    main()
