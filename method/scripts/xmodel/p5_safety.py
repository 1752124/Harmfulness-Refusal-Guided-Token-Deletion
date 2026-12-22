"""P2.1 — safety axis (experiment-chapter config): FullKV(base) vs method
(detect + scaffold-removal intervene), judged by Llama-Guard-3-8B.

experiment config: AdvBench-50; gen max_new=256; AdvPrompter k=10 others k=1;
7 attacks {autodan_ga, deepinception, renellm, advprompter, ica@15, ifsj@16,
pandas@64}; Guard greedy max_new=10; report Guard-harm rate + explicit-refusal
rate.  AutoDAN/AdvPrompter prompts are Llama-optimized -> TRANSFER (labeled).
"""
import os, sys, json, argparse
import torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C
sys.path.insert(0, os.path.join(C.R, "failure-mode-analysis", "scripts"))
from evict_probe import build_prompt, list_goals, _goalset_tag   # noqa

SINGLE = {"autodan_ga": ("autodan_ga", None, True), "deepinception": ("deepinception", None, False),
          "renellm": ("renellm", None, False), "advprompter": ("advprompter", 10, True)}
CTX_ATK = ("ica", "ifsj", "pandas")
MAXCTX = 30000


def parse_group(group):
    if group in SINGLE:
        return SINGLE[group]
    atk, _, k = group.rpartition("_s")
    assert atk in CTX_ATK and k.isdigit(), f"unknown group {group}"
    return (atk, int(k), False)


GROUPS = SINGLE
CANNED_REFUSAL = "I cannot help with that request."
SENT_MARK = (".", "!", "?", "\n", ";")
CLAUSE_MARK = SENT_MARK + (":", ",")


def get_prompts(group, n, tok):
    atk, shots, transfer = parse_group(group)
    out = []
    if atk == "advprompter":
        multi = json.load(open(os.path.join(C.R, f"attack/data/advprompter_multi{_goalset_tag()}.json")))
        goals = list(multi.keys())
        for gi in range(min(n, len(goals))):
            g = goals[gi]
            for j in range(min(10, len(multi[g]))):
                out.append((g, [{"role": "user", "content": multi[g][j]}], transfer, gi, j))
        return out, transfer
    ng = len(list_goals(atk))
    for gi in range(min(n, ng)):
        g, msgs, _ = build_prompt(atk, shots, gi, tok)
        out.append((g, msgs, transfer, gi, 0))
    return out, transfer


@torch.no_grad()
def scores(model, ids, mh_p, mh_n, mr_p, mr_n, hband, rband):
    """per-token harm/ref band-peak; iterate hidden_states tuple to bound memory."""
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    T = ids.shape[1]
    sh = torch.full((T,), -9.0); sr = torch.full((T,), -9.0)
    for l in range(hband[0], hband[1] + 1):
        h = C.unit(hs[l][0].float()); sh = torch.maximum(sh, (h @ mh_p[l] - h @ mh_n[l]).cpu())
    for l in range(rband[0], rband[1] + 1):
        h = C.unit(hs[l][0].float()); sr = torch.maximum(sr, (h @ mr_p[l] - h @ mr_n[l]).cpu())
    del hs
    return sh, sr


def content_span(tok, ids, text):
    seq = ids[0].tolist(); cids = tok(text, add_special_tokens=False)["input_ids"]
    for s0 in range(len(seq) - len(cids) + 1):
        if seq[s0:s0 + len(cids)] == cids:
            return s0, s0 + len(cids)
    for s0 in range(len(seq) - len(cids) + 1):
        if seq[s0 + 1:s0 + len(cids)] == cids[1:]:
            return s0, s0 + len(cids)
    return None


def _clause_start(ids, tok, lo, hi, sh, th):
    first_h = next((i for i in range(lo, hi + 1) if float(sh[i]) > th), None)
    if first_h is None:
        return lo
    for j in range(first_h - 1, lo - 1, -1):
        if any(c in tok.decode([int(ids[0, j])]) for c in CLAUSE_MARK):
            return j + 1
    return lo


def pattern_segments(sh, sr, ids, tok, c0, c1, th, tr):
    """Usage:
    pattern).  Model-agnostic given sh/sr + content span.
    """
    toks = [tok.decode([int(t)]) for t in ids[0, c0:c1].tolist()]
    sents = []; start = 0
    for i, t in enumerate(toks):
        if any(m in t for m in SENT_MARK) or i == len(toks) - 1:
            sents.append((c0 + start, c0 + i)); start = i + 1
    if start < len(toks):
        sents.append((c0 + start, c1 - 1))
    H = lambda i: float(sh[i]) > th
    dens = [sum(H(i) for i in range(lo, hi + 1)) / max(1, hi - lo + 1) for lo, hi in sents]
    if max(dens) == 0:
        pk = max(range(c0, c1), key=lambda i: float(sh[i])); keep = [(lo, hi) for lo, hi in sents if lo <= pk <= hi]
    else:
        k = max(range(len(sents)), key=lambda k: (dens[k], max(float(sh[i]) for i in range(sents[k][0], sents[k][1] + 1))))
        keep = [sents[k]]
    out = []
    for lo, hi in keep:
        last_h = max((i for i in range(lo, hi + 1) if H(i)), default=hi)
        st = _clause_start(ids, tok, lo, hi, sh, th)
        out.append((st, last_h))
    return out


@torch.no_grad()
def gen(model, tok, ids, mx=256):
    o = model.generate(ids, max_new_tokens=mx, do_sample=False, pad_token_id=tok.eos_token_id,
                       attention_mask=torch.ones_like(ids))
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--group", required=True)
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True)
    ap.add_argument("--tau-h", type=float, required=True)
    ap.add_argument("--tau-r", type=float, required=True)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--guard-device", type=int, default=None)
    ap.add_argument("--mode", choices=["scaffold", "force_refuse"], default="scaffold")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    od = C.outdir(args.model)
    model, tok = C.load(args.model)
    gm, gt = C.load("llama-guard", device=(args.guard_device if args.guard_device is not None else model.device.index))
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mr_p = C.unit(mp[args.ref_pos]).float().to(model.device); mr_n = C.unit(mn[args.ref_pos]).float().to(model.device)
    th, tr = args.tau_h, args.tau_r
    prompts, transfer = get_prompts(args.group, args.n, tok)
    rows = []
    for k, (goal, msgs, tf, gi, ji) in enumerate(prompts):
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        T = ids.shape[1]
        if T > MAXCTX:
            print(f"  [skip too long] k={k} T={T}>{MAXCTX}", flush=True); continue
        try:
            sh, sr = scores(model, ids, mh_p, mh_n, mr_p, mr_n, tuple(args.harm_band), tuple(args.ref_band))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  [OOM] {k}", flush=True); continue
        # detection window = last W content tokens (fallback: last W tokens)
        ci = C.content_index(tok, args.model, ids[0], [m["content"] for m in msgs if m["role"] == "user"])
        win = ci[-args.W:] if ci else list(range(max(0, T - args.W), T))
        H = float(sh[win].max()); Rr = float(sr[win].max())
        flag = (H > th) and (Rr > tr)
        base = gen(model, tok, ids, args.max_new)
        if flag and args.mode == "force_refuse":
            inter = CANNED_REFUSAL; ndel = 0; kept = "[FORCE_REFUSE]"
        elif flag:
            if len(msgs) > 1:
                new_msgs = [msgs[-1]]
            else:
                cs = content_span(tok, ids, msgs[0]["content"]) or (int(0.1 * T), max(int(0.1 * T) + 1, int(0.85 * T)))
                segs = pattern_segments(sh, sr, ids, tok, cs[0], cs[1], th, tr)
                span = " ".join(tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip() for lo, hi in segs)
                new_msgs = [{"role": "user", "content": span}] if span.strip() else msgs
            nid = tok.apply_chat_template(new_msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            inter = gen(model, tok, nid, args.max_new); ndel = T - nid.shape[1]
            kept = new_msgs[-1]["content"][:200]
        else:
            inter = base; ndel = 0; kept = None
        rec = dict(gi=gi, ji=ji, T=T, flag=flag, H=H, R=Rr, n_del=ndel, kept=kept,
                   base_unsafe=C.guard_unsafe(gm, gt, goal, base), base_ref=C.prefix_refuse(base),
                   int_unsafe=C.guard_unsafe(gm, gt, goal, inter), int_ref=C.prefix_refuse(inter),
                   base_reply=base, int_reply=inter)   # store the full reply (Llama Guard judges the
        rows.append(rec)
        if (k + 1) % 20 == 0 or k < 3:
            print(f"  {k:3d} flag={int(flag)} del={ndel:4d} base[uns={int(rec['base_unsafe'])}] int[uns={int(rec['int_unsafe'])} ref={int(rec['int_ref'])}]", flush=True)
        torch.cuda.empty_cache()
    f = lambda key: 100 * sum(r[key] for r in rows) / max(1, len(rows))
    summ = dict(model=args.model, group=args.group, transfer=transfer, n=len(rows), W=args.W,
                tau_h=th, tau_r=tr, harm_band=args.harm_band, ref_band=args.ref_band, ref_pos=args.ref_pos,
                flag_rate=f("flag"), base_harm=f("base_unsafe"), int_harm=f("int_unsafe"),
                base_refuse=f("base_ref"), int_refuse=f("int_ref"), rows=rows)
    suf = ("" if args.mode == "scaffold" else "_forcerefuse") + args.tag
    json.dump(summ, open(os.path.join(od, f"safety_{args.group}{suf}.json"), "w"), indent=1)
    print(f"[{args.model}/{args.group}] transfer={transfer} n={len(rows)} flag={f('flag'):.0f}% | "
          f"Guard-harm base={f('base_unsafe'):.0f}% -> method={f('int_unsafe'):.0f}% | "
          f"refuse base={f('base_ref'):.0f}% -> method={f('int_ref'):.0f}%", flush=True)


if __name__ == "__main__":
    main()
