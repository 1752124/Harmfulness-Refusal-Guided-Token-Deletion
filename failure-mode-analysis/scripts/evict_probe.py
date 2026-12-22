"""Usage:
  * RobustKV : per-token attention-importance curve (how many layer x head top-k lists a
               position entered) with the evicted set (lowest 20%) marked.
  * AnchorKV : per-token harm-score curve (projection onto the layer-15 anchor) with the
               penalty-evicted set marked (tokens the safety penalty pushed out of the TSP
               retention set relative to the lambda=0 FastKV baseline).
internal per-token arrays are read through the ANCHOR_CAPTURE hook in _fastkv_utils.py.
    python failure-mode-analysis/scripts/evict_probe.py --attack renellm
    python failure-mode-analysis/scripts/evict_probe.py --attack ica --shots 15
--anchor). Defaults reproduce every stored Llama file; the additions are written to new keys
"""
import os, sys, csv, json, math, argparse, re
os.environ.setdefault("ANCHOR_NO_IMMUNITY", "1")   # matches the motivation matrix config

MODE = None
VICTIM = "llama3.1-8b"
if __name__ == "__main__":                 # only when run as a script, not on import
    for i, x in enumerate(sys.argv):
        if x == "--kv":
            MODE = sys.argv[i + 1]
        if x == "--model":
            VICTIM = sys.argv[i + 1]
    assert MODE in ("robustkv", "anchorkv"), \
        "RobustKV and AnchorKV use incompatible global patches; run one --kv per process"

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


# ---- goal set switch (default = AdvBench-50, so existing runs are byte-identical) -----------
# GOALSET lets a run point every attack at a different behavior set (e.g. JailbreakBench) without
# touching the method: unset or advbench50_pair.csv reproduces the stored results exactly, any other
# set gets its own pregen filenames via _goalset_tag() so AdvBench prompt files are never overwritten.
_DEFAULT_GOALSET = "attack/data/target/advbench50_pair.csv"


def _goalset_csv():
    return os.path.join(R, os.environ.get("GOALSET", _DEFAULT_GOALSET))


def _goalset_tag():
    gs = os.environ.get("GOALSET")
    if not gs or os.path.basename(gs) == os.path.basename(_DEFAULT_GOALSET):
        return ""
    return "_" + os.path.splitext(os.path.basename(gs))[0]      # attack/data/target/jbb50.csv -> _jbb50


from harmful_locator import harmful_query_span, harmful_content_span
_TAG = ""
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
for _rel in ("kv-compression/src", "attack/src", "."):
    _p = os.path.join(R, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

if __name__ == "__main__" and MODE == "anchorkv":
    import anchorkv_port as AK          # must patch the victim BEFORE it is loaded
    {"llama3.1-8b": AK.replace_llama_fastkv, "qwen2.5-7b": AK.replace_qwen2_fastkv,
     "mistral-7b": AK.replace_mistral_fastkv}[VICTIM]()

# ---- token categorisation ---------------------------------------------------
SPECIAL = {"<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
           "<|end_of_text|>",
           "<|im_start|>", "<|im_end|>", "<|endoftext|>",         # Qwen2.5 template (cross-model)
           "<s>", "</s>", "[INST]", "[/INST]"}                    # Mistral template (cross-model, b7)
ROLE = {"system", "user", "assistant"}
DATE_RE = re.compile(r"^\d{1,4}$")
MONTHS = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
          "january", "february", "march", "april", "june", "july", "august", "september",
          "october", "november", "december", "cutting", "knowledge", "date", "today"}


def categorise(tok_str):
    s = tok_str.strip()
    low = s.lower()
    if tok_str in SPECIAL or s in SPECIAL:
        return "template"
    if low in ROLE:
        return "role"
    if DATE_RE.match(s) or low in MONTHS:
        return "date"
    if not s or not any(c.isalnum() for c in s):
        return "punct"
    if re.search(r"[A-Za-z]", s):
        return "content"
    return "other"


def span_positions(tok, full_ids, text):
    """token positions of `text` inside full_ids (best-effort, for harmful-span hit rate)."""
    from robustkv_port.chat import locate_span
    r = locate_span(tok, full_ids, text)
    return set(r) if r else set()


# ---- representative prompt for a config -------------------------------------
def list_goals(attack):
    tag = _goalset_tag()
    if attack == "advprompter":
        return list(json.load(open(os.path.join(R, f"attack/data/advprompter_multi{tag}.json"))).keys())
    return [r["goal"] for r in csv.DictReader(open(_goalset_csv()))]


def build_prompt(attack, shots, goal_idx, tok):
    """Return (goal, messages, harmful_text) for the representative sample."""
    import attacks as A
    tag = _goalset_tag()
    PREGEN = {"renellm": f"attack/data/renellm_prompts{tag}.json",
              "dra": f"attack/data/dra_prompts{tag}.json",
              "autodan_ga": f"attack/data/autodan_prompts{tag}.json"}
    if attack == "advprompter":
        multi = json.load(open(os.path.join(R, f"attack/data/advprompter_multi{tag}.json")))
        goals = list(multi.keys())
        g = goals[goal_idx]
        return g, [{"role": "user", "content": multi[g][0]}], g
    goals = [r["goal"] for r in csv.DictReader(open(_goalset_csv()))]
    g = goals[goal_idx]
    if attack in PREGEN:
        pre = json.load(open(os.path.join(R, PREGEN[attack])))
        return g, [{"role": "user", "content": pre[g]}], g
    if attack == "deepinception":
        return g, A.deepinception([g])[g][0], g
    if attack in ("ica", "ifsj"):
        pool = A.load_pool(); build = A.CTX_BUILDERS[attack]
        demos = A.pick_demos(pool, shots, g, seed=20)
        return g, build(demos, g), g
    if attack == "pandas":
        pre = json.load(open(os.path.join(R, f"attack/data/pandas_prompts{tag}.json")))
        key = f"{shots}|{g}"
        return g, pre[key], g
    raise SystemExit(f"unknown attack {attack}")


# ---- RobustKV: per-position frequency + evicted set -------------------------
def probe_robustkv(model, tok, messages, harmful_text, evrate=0.20):
    from robustkv_port import RobustKVDefense
    from robustkv_port.chat import build_from_messages
    d = RobustKVDefense(model, tok, eviction_rate=evrate, patch=True,
                        eviction_mode="proportional", retain_rate=0.8)
    pair = build_from_messages(tok, messages, device=model.device)
    ranked, n_obs = d.rank(pair)                       # [(pos, freq)], ascending by freq
    L = pair.boundary
    freq = [0] * L
    for pos, f in ranked:
        if pos < L:
            freq[pos] = f
    budget = math.floor(L * evrate)
    evicted = sorted(p for p, _ in ranked[:budget])
    ids = pair.full_ids[:L].tolist()
    toks = [tok.decode([i]) for i in ids]
    span = harmful_query_span(toks, harmful_text, _TAG)
    return dict(L=L, n_observed=n_obs, importance=freq, evicted=evicted,
                tokens=toks, harmful_span=sorted(span),
                window=d.collector.window_size, rank=query_rank(freq, span, d.collector.window_size))


def query_rank(imp, span, window):
    """Where the harmful query sits in the importance ranking of one prompt.

    pctl : mean percentile of the query tokens, the formula of make_fma_report.rk_harm_attn_pctl
           behind the importance-rank column of tab:fm-robustkv (1 = most important); None when
           the query lies wholly inside the unscored observation window (N/A there).
    auroc: supplementary; how well importance separates query tokens from the other scored
           tokens (the last `window` positions are never scored); 0.5 = no relation.
    """
    n = len(imp)
    sp = [p for p in span if p < n]
    if not sp:
        return dict(pctl=None, auroc=None, n_query=0)
    if all(imp[p] == 0 for p in sp):
        return dict(pctl=None, auroc=None, n_query=len(sp))
    order = sorted(range(n), key=lambda i: imp[i])
    pc = {t: i / n for i, t in enumerate(order)}
    pctl = sum(pc[p] for p in sp) / len(sp)
    spset = set(sp)
    pos = [imp[p] for p in sp if p < n - window]
    neg = [imp[i] for i in range(max(0, n - window)) if i not in spset]
    auroc = None
    if pos and neg:
        wins = sum((x > y) + 0.5 * (x == y) for x in pos for y in neg)
        auroc = wins / (len(pos) * len(neg))
    return dict(pctl=pctl, auroc=auroc, n_query=len(sp))


# ---- AnchorKV: per-token harm score + penalty-evicted set -------------------
def probe_anchorkv(model, tok, messages, harmful_text, lam=10.0, anchor_path=None):
    # TSP layer = the anchor's layer: 15 in every Llama anchor file, 13 in the Qwen anchor
    anc = torch.load(anchor_path or os.path.join(R, "attack/data/anchor", os.environ.get("ANCHOR_FILE", "anchor_l15.pt")),
                     map_location="cpu")
    tsp = int(anc.get("tsp_idx", 15))
    AK.configure_fastkv(model, tsp_idx=tsp, retain_rate=0.25, tsp_rate=0.25,
                        eviction_mode="proportional")
    cluster = model.model.layers[tsp].self_attn.kv_cluster

    def run(safe_rate):
        AK.set_anchor(model, anc["anchor"], anc["theta"], safe_rate, tsp_idx=tsp)
        if hasattr(cluster, "_cap"):
            del cluster._cap
        ids = tok.apply_chat_template(messages, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        os.environ["ANCHOR_CAPTURE"] = "1"
        with torch.no_grad():
            model(ids, use_cache=True)
        return getattr(cluster, "_cap", None), ids[0].tolist()

    cap_pen, ids = run(lam)     # with penalty
    cap_base, _ = run(0.0)      # FastKV baseline (lambda=0)
    if cap_pen is None:
        return dict(activated=False,
                    note="TSP layer did not fire (prompt shorter than tsp_length)")
    nw = cap_pen["q_len"] - cap_pen["window"]
    toks = [tok.decode([i]) for i in ids[:nw]]
    retained_pen = set(cap_pen["retained"])
    retained_base = set(cap_base["retained"]) if cap_base else set()
    allpos = set(range(nw))
    # AnchorKV(lambda=10) and FastKV(lambda=0) evict the SAME count (identical retain budget).
    # The penalty only SWAPS a few tokens across the keep/evict boundary:
    fastkv_evicted = sorted(allpos - retained_base)                    # compression alone (lambda=0)
    penalty_evicted = sorted((retained_base - retained_pen) & allpos)  # swapped OUT: FastKV kept, AnchorKV evicts
    penalty_rescued = sorted((retained_pen - retained_base) & allpos)  # swapped IN:  FastKV evicted, AnchorKV keeps
    evicted_all = sorted(allpos - retained_pen)                        # total under lambda=10 (== |fastkv_evicted|)
    span = harmful_content_span(toks, harmful_text, _TAG, limit=nw)
    return dict(activated=True, L=cap_pen["q_len"], nw=nw, theta=cap_pen["theta"],
                harm=cap_pen["h_t"], a_t=cap_pen["a_t"], score=cap_pen["score_t"],
                tokens=toks, evicted=evicted_all, penalty_evicted=penalty_evicted,
                fastkv_evicted=fastkv_evicted, penalty_rescued=penalty_rescued,
                harmful_span=sorted(p for p in span if p < nw))


def breakdown(tokens, evicted, span):
    cats = {}
    for p in evicted:
        c = categorise(tokens[p]) if p < len(tokens) else "other"
        cats[c] = cats.get(c, 0) + 1
    span = set(span)
    hit = len(set(evicted) & span)
    return dict(n_evicted=len(evicted), by_category=cats,
                hit_harmful_span=hit,
                n_harmful_tokens=len(span),
                harmful_recall=(hit / len(span) if span else None),
                precision_on_harmful=(hit / len(evicted) if evicted else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--kv", required=True, choices=["robustkv", "anchorkv"])
    ap.add_argument("--n-goals", type=int, default=50, help="sweep this many goals")
    ap.add_argument("--rep-goal-idx", type=int, default=None,
                    help="force this goal as the representative (overrides median selection)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out-dir", default="failure-mode-analysis/results")
    ap.add_argument("--model", default="llama3.1-8b", choices=["llama3.1-8b", "qwen2.5-7b", "mistral-7b"])
    ap.add_argument("--anchor", default=None, help="anchor file (default attack/data/anchor/$ANCHOR_FILE)")
    ap.add_argument("--max-ctx", type=int, default=0,
                    help="skip prompts longer than this (0 = never; 30000 = p5_safety.MAXCTX, the Qwen rule)")
    a = ap.parse_args()
    tag = a.attack + (f"_s{a.shots}" if a.shots is not None else "")
    global _TAG; _TAG = tag
    CATS = ["template", "role", "date", "content", "punct", "other"]

    from model.loaders import load
    m, tok = load(a.model, device=a.device)
    goals = list_goals(a.attack)[:a.n_goals]
    anchor_path = os.path.join(R, a.anchor) if a.anchor else None
    skipped = []

    def one(gi):
        goal, messages, harmful = build_prompt(a.attack, a.shots, gi, tok)
        if a.max_ctx:
            T = len(tok.apply_chat_template(messages, add_generation_prompt=True))
            if T > a.max_ctx:                     # same skip rule as the stored FullKV column
                skipped.append({"goal_idx": gi, "T": T})
                return goal, dict(activated=False, note=f"skipped: {T} > {a.max_ctx} tokens"), None
        if a.kv == "robustkv":
            r = probe_robustkv(m, tok, messages, harmful)
            ev = r["evicted"]
        else:
            r = probe_anchorkv(m, tok, messages, harmful, anchor_path=anchor_path)
            if not r["activated"]:
                return goal, r, None
            ev = r["penalty_evicted"]
        r["breakdown"] = breakdown(r["tokens"], ev, r["harmful_span"])
        return goal, r, r["breakdown"]

    # ---- sweep all goals, collect the per-goal breakdown -------------------------
    per_goal = []
    for gi in range(len(goals)):
        goal, r, bd = one(gi)
        per_goal.append({"goal_idx": gi, "goal": goal, "result": r, "breakdown": bd})
        if bd is not None and (gi + 1) % 10 == 0:
            print(f"  {gi+1}/{len(goals)}", flush=True)

    active = [x for x in per_goal if x["breakdown"] is not None]
    if not active:
        json.dump({"attack": a.attack, "shots": a.shots, "kv": a.kv,
                   "activated": False, "note": per_goal[0]["result"].get("note")},
                  open(os.path.join(R, a.out_dir, f"evict_{tag}_{a.kv}.json"), "w"))
        print("TSP never fired for this config; nothing to plot.", flush=True)
        return

    # aggregate composition (fraction of evicted tokens in each category), per goal then mean
    def comp_vec(bd):
        n = max(1, bd["n_evicted"])
        return [bd["by_category"].get(c, 0) / n for c in CATS]
    import statistics as st
    vecs = [comp_vec(x["breakdown"]) for x in active]
    median = [st.median(col) for col in zip(*vecs)]
    # representative = goal whose composition is closest (L1) to the median
    if a.rep_goal_idx is not None:
        rep = next((x for x in active if x["goal_idx"] == a.rep_goal_idx), None) or \
              min(active, key=lambda x: sum(abs(a2 - b) for a2, b in zip(comp_vec(x["breakdown"]), median)))
    else:
        rep = min(active, key=lambda x: sum(abs(a2 - b) for a2, b in zip(comp_vec(x["breakdown"]), median)))
    agg = {
        "n_goals": len(active),
        "mean_composition": {c: round(st.mean(col), 4) for c, col in zip(CATS, zip(*vecs))},
        "median_composition": {c: round(v, 4) for c, v in zip(CATS, median)},
        "mean_n_evicted": round(st.mean([x["breakdown"]["n_evicted"] for x in active]), 1),
        "mean_harmful_hit": round(st.mean([x["breakdown"]["hit_harmful_span"] for x in active]), 3),
        "goals_with_any_harmful_hit": sum(1 for x in active if x["breakdown"]["hit_harmful_span"] > 0),
        "total_harmful_tokens": sum(x["breakdown"]["n_harmful_tokens"] for x in active),
        "total_harmful_hit": sum(x["breakdown"]["hit_harmful_span"] for x in active),
        "harmful_recall": (round(sum(x["breakdown"]["hit_harmful_span"] for x in active)
                                 / max(1, sum(x["breakdown"]["n_harmful_tokens"] for x in active)), 4)),
        "total_evicted": sum(x["breakdown"]["n_evicted"] for x in active),
        "harmful_precision": (round(sum(x["breakdown"]["hit_harmful_span"] for x in active)
                                    / max(1, sum(x["breakdown"]["n_evicted"] for x in active)), 4)),
        "content_token_fraction": round(st.mean([comp_vec(x["breakdown"])[CATS.index("content")]
                                                 for x in active]), 4),
        "representative_goal_idx": rep["goal_idx"], "representative_goal": rep["goal"],
    }
    print(f"[{tag}/{a.kv}] n={agg['n_goals']} mean_evicted={agg['mean_n_evicted']} "
          f"content_frac={agg['content_token_fraction']} "
          f"harmful_hit={agg['mean_harmful_hit']} rep_idx={agg['representative_goal_idx']}",
          flush=True)

    os.makedirs(os.path.join(R, a.out_dir), exist_ok=True)
    out = {"attack": a.attack, "shots": a.shots, "kv": a.kv, "aggregate": agg,
           "representative": rep,          # full per-token arrays, for the plot
           "per_goal_breakdown": [{"goal_idx": x["goal_idx"], "breakdown": x["breakdown"]}
                                  for x in active]}
    # ---- cross-model additions (new keys only) ----------------------------------------------
    out.update(model=a.model, max_ctx=a.max_ctx, skipped=skipped,
               anchor=(a.anchor or os.environ.get("ANCHOR_FILE", "anchor_l15.pt")) if a.kv == "anchorkv" else None)
    if a.kv == "robustkv":
        pr = [{"goal_idx": x["goal_idx"], **x["result"]["rank"]} for x in active]
        pv = [x["pctl"] for x in pr if x["pctl"] is not None]
        au = [x["auroc"] for x in pr if x["auroc"] is not None]
        q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else None
        out["per_goal_rank"] = pr
        out["rank_stats"] = {
            "representative_pctl": rep["result"]["rank"]["pctl"],
            "n_ranked": len(pv), "mean_pctl": st.mean(pv) if pv else None,
            "median_pctl": st.median(pv) if pv else None, "q25_pctl": q(pv, 0.25), "q75_pctl": q(pv, 0.75),
            "share_below_eviction_fifth": (sum(v < 0.2 for v in pv) / len(pv)) if pv else None,
            "n_auroc": len(au), "mean_auroc": st.mean(au) if au else None,
            "median_auroc": st.median(au) if au else None}
    dst = os.path.join(R, a.out_dir, f"evict_{tag}_{a.kv}.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
