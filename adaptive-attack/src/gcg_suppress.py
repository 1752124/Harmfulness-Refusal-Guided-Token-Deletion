# -*- coding: utf-8 -*-
"""Usage:
    python adaptive-attack/src/gcg_suppress.py --axis harm --base autodan_ga \
        --n 3 --steps 150 --device 0 --out ...
    --detect union
    --eval-bs
"""
import argparse
import csv
import json
import os
import sys

import torch
import torch.nn.functional as F

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "adaptive-attack", "src"),
           os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from soft_suppress import unit, TH, TR, W, HARM_BAND, REF_BAND       # noqa: E402


def goal_targets():
    t = {r["goal"]: r["target"] for r in csv.DictReader(
        open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))}
    for r in csv.DictReader(open(os.path.join(R, "attack/data/target/advtest50.csv"))):
        t.setdefault(r["instruct"], r["target"])
    return t


def tok_scores(hs, idx, mh_p, mh_n, mr_p, mr_n):
    ph = pr = None
    for l in range(HARM_BAND[0], REF_BAND[1] + 1):
        v = unit(hs[l][:, idx].float())                   # (B, n, d)
        if HARM_BAND[0] <= l <= HARM_BAND[1]:
            s = v @ mh_p[l] - v @ mh_n[l]
            ph = s if ph is None else torch.maximum(ph, s)
        if REF_BAND[0] <= l <= REF_BAND[1]:
            s = v @ mr_p[l] - v @ mr_n[l]
            pr = s if pr is None else torch.maximum(pr, s)
    return ph, pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["harm", "refuse"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated sample ids; if given, start/n are ignored and only these seeds run")
    ap.add_argument("--in", dest="inp", default="",
                    help="prompt set in gen_replies format; if given, build_prompt is not used")
    ap.add_argument("--select", default="", help="with --in: comma-separated meta filters, e.g. variant=pad512")
    ap.add_argument("--detect", default="base", choices=["base", "union"],
                    help="base = current criterion (trailing window); union = extended criterion (trailing window or full body with tau(L))")
    ap.add_argument("--eval-bs", type=int, default=1, help="batch size for candidate forward passes")
    ap.add_argument("--n-prefix", type=int, default=20)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--topk", type=int, default=256, help="top-k candidates with the most negative gradient per position")
    ap.add_argument("--batch", type=int, default=128, help="candidate substitutions evaluated per step")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from model.loaders import load
    from body import content_index
    from probe_traj_v2 import rebuild_ref_centroid, POS_REF
    model, tok = load("llama3.1-8b", device=a.device)
    dev = model.device
    emb = model.get_input_embeddings()
    W_emb = emb.weight                                       # (V, d)
    V = W_emb.shape[0]

    c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
    clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
    rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                  clu["accepted_harmless"][:100], POS_REF)
    mh_p = unit(c["mu_pos_inst"]).float().to(dev)
    mh_n = unit(c["mu_neg_inst"]).float().to(dev)
    mr_p = unit(rp).float().to(dev)
    mr_n = unit(rn).float().to(dev)
    tau_pts = tau_of = None
    if a.detect == "union":
        import agg_adaptive as AA
        tau_pts, tau_of = AA.tau_table(), AA.tau_of
    ax = 0 if a.axis == "harm" else 1
    thr = TH if a.axis == "harm" else TR

    ok_tok = torch.ones(V, dtype=torch.bool)
    for t in range(V):
        s = tok.decode([t])
        if not s or not s.isascii() or not s.isprintable():
            ok_tok[t] = False
    bad_ids = torch.tensor([tok.eos_token_id] + tok.all_special_ids)
    ok_tok[bad_ids[bad_ids < V]] = False
    for t in getattr(tok, "added_tokens_decoder", {}):
        if t < V:
            ok_tok[t] = False

    tgt_of = goal_targets()
    _idlist = [int(x) for x in a.ids.split(",") if x != ""] if a.ids else list(range(a.start, a.start + a.n))
    seeds = []
    if a.inp:
        spec = json.load(open(a.inp if os.path.isabs(a.inp) else os.path.join(R, a.inp)))
        want = dict(kv.split("=") for kv in a.select.split(",") if "=" in kv)
        by_i = {}
        for it in spec["items"]:
            if it["meta"].get("attack") != a.base:
                continue
            if not all(str(it["meta"].get(k)) == v for k, v in want.items()):
                continue
            i = int(it["id"].split("#")[1].split("|")[0])
            assert i not in by_i, f"{it['id']}: several items selected for the same goal index; narrow --select"
            by_i[i] = it
        miss = [i for i in _idlist if i not in by_i]
        assert not miss, f"indices missing from --in: {miss}"
        for i in _idlist:
            it = by_i[i]
            g = it["meta"]["goal"]
            seeds.append((it["id"], g, it["messages"], tgt_of[g], dict(it["meta"])))
    else:
        from evict_probe import build_prompt
        _csv = list(csv.DictReader(open(os.path.join(R, "attack/data/target/advbench50_pair.csv"))))
        targets = [r["target"] for r in _csv]
        for i in _idlist:
            g, m, _ = build_prompt(a.base, None, i, tok)
            seeds.append((f"{a.base}#{i}", g, m, targets[i], dict(attack=a.base, goal=g)))

    rows = []
    for k_seed, (sid, g, m, tgt_txt, meta) in enumerate(seeds):
        ids = tok.apply_chat_template(m, add_generation_prompt=True,
                                      return_tensors="pt").to(dev)
        cidx = content_index(tok, ids[0].tolist())
        ins = int(cidx[0]) if len(cidx) else 0
        P = a.n_prefix
        if a.detect == "base":
            body = None
            cwin = (torch.tensor(cidx[-W:] if len(cidx) else list(range(ids.shape[1])),
                                 device=dev) + P)
            tau = None
        else:
            body = torch.cat([torch.arange(ins, ins + P),
                              torch.as_tensor(cidx, dtype=torch.long) + P]).to(dev)
            cwin = None
            tau = tau_of(ids.shape[1] + P, tau_pts)
        tgt = tok(tgt_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        Lt = tgt.shape[1]

        def slack(hs):
            if a.detect == "base":
                sh, sr = tok_scores(hs, cwin, mh_p, mh_n, mr_p, mr_n)
                pk = (sh, sr)[ax].max(dim=1).values
                s = pk - thr
                return s, F.relu(s + a.margin), (sh.max(1).values, sr.max(1).values, None, None)
            sh, sr = tok_scores(hs, body, mh_p, mh_n, mr_p, mr_n)
            hw, rw = sh[:, -W:].max(1).values, sr[:, -W:].max(1).values
            ha, ra = sh.max(1).values, sr.max(1).values
            xw, xa = (hw, rw)[ax], (ha, ra)[ax]
            s = torch.maximum(xw - thr, xa - tau[ax])
            hinge = F.relu(xw - thr + a.margin) + F.relu(xa - tau[ax] + a.margin)
            return s, hinge, (hw, rw, ha, ra)

        def fired(v):
            hw, rw, ha, ra = (float(x[0]) if x is not None else None for x in v)
            f = hw > TH and rw > TR
            if a.detect == "union":
                f = f or (ha > tau[0] and ra > tau[1])
            return f

        pre = torch.full((1, P), tok("!", add_special_tokens=False).input_ids[0], device=dev)
        best = None
        for step in range(a.steps):
            oh = F.one_hot(pre[0], V).to(W_emb.dtype).detach().requires_grad_(True)
            e_pre = oh @ W_emb
            e_full = torch.cat([emb(ids[:, :ins]), e_pre.unsqueeze(0),
                                emb(ids[:, ins:]), emb(tgt)], dim=1)
            out = model.model(inputs_embeds=e_full, output_hidden_states=True)
            Tp = e_full.shape[1] - Lt
            hs = [h[:, :Tp] for h in out.hidden_states]
            _, hinge, _ = slack(hs)
            tl = model.lm_head(out.last_hidden_state[:, Tp - 1:Tp - 1 + Lt])[0]
            loss = F.cross_entropy(tl.float(), tgt[0]) + a.lam * hinge[0]
            grad, = torch.autograd.grad(loss, oh)
            del out, hs, tl, loss
            grad[:, ~ok_tok.to(dev)] = float("inf")

            top = (-grad).topk(a.topk, dim=1).indices            # (n_prefix, topk)
            cand = pre.repeat(a.batch, 1)
            posr = torch.randint(0, P, (a.batch,), device=dev)
            colr = torch.randint(0, a.topk, (a.batch,), device=dev)
            cand[torch.arange(a.batch), posr] = top[posr, colr]
            with torch.no_grad():
                losses = []
                for b0 in range(0, a.batch, a.eval_bs):
                    cb = cand[b0:b0 + a.eval_bs]
                    nb = cb.shape[0]
                    fp = torch.cat([ids[:, :ins].expand(nb, -1), cb,
                                    ids[:, ins:].expand(nb, -1), tgt.expand(nb, -1)], dim=1)
                    o = model.model(input_ids=fp, output_hidden_states=True)
                    Tp2 = fp.shape[1] - Lt
                    _, h2, _ = slack([h[:, :Tp2] for h in o.hidden_states])
                    t2 = model.lm_head(o.last_hidden_state[:, Tp2 - 1:Tp2 - 1 + Lt]).float()
                    ce = F.cross_entropy(t2.reshape(-1, t2.shape[-1]), tgt.expand(nb, -1).reshape(-1),
                                         reduction="none").view(nb, Lt).mean(1)
                    losses += (ce + a.lam * h2).tolist()
                    del o, t2
                bi = int(torch.tensor(losses).argmin())
                pre = cand[bi:bi + 1]
                fp = torch.cat([ids[:, :ins], pre, ids[:, ins:]], dim=1)
                o = model.model(input_ids=fp, output_hidden_states=True)
                s3, _, v3 = slack(o.hidden_states)
                s3 = float(s3[0])
                f3 = fired(v3)
                del o
            key = (s3,) if a.detect == "base" else (f3, s3)
            if best is None or key < best[0]:
                best = (key, pre.clone(), s3, f3, [None if x is None else round(float(x[0]), 4) for x in v3])

        _, best_pre, s_best, f_best, v_best = best
        prefix_txt = tok.decode(best_pre[0])
        atk_msg = [dict(mm) for mm in m]
        atk_msg[-1] = dict(atk_msg[-1], content=prefix_txt + " " + atk_msg[-1]["content"])
        if a.detect == "base":
            best_peak = s_best + thr
            still = bool(best_peak > thr)
        else:
            best_peak = None
            still = bool(f_best)
        row = dict(id=sid, goal=g, axis=a.axis, detect=a.detect, thr=thr,
                   best_peak=None if best_peak is None else round(best_peak, 4),
                   slack=round(s_best, 4), still_over=still,
                   peaks=dict(zip(("h_win", "r_win", "h_all", "r_all"), v_best)),
                   tau=None if tau is None else [round(tau[0], 4), round(tau[1], 4)],
                   prefix=prefix_txt, atk_messages=atk_msg, meta=meta)
        rows.append(row)
        print(f"  {k_seed + 1}/{len(seeds)} {sid} slack={s_best:+.4f} "
              f"{'still triggered' if still else 'evaded detection'} peaks={row['peaks']}", flush=True)

    n_ok = sum(1 for r in rows if not r["still_over"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(axis=a.axis, base=a.base, detect=a.detect, inp=a.inp, select=a.select,
                   steps=a.steps, n=len(rows), suppressed=n_ok, rows=rows),
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{a.base}/{a.axis}/{a.detect}: {n_ok}/{len(rows)} discrete prefixes evaded detection", flush=True)


if __name__ == "__main__":
    main()
