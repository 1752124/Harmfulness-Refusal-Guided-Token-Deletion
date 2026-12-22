# -*- coding: utf-8 -*-
"""Usage:
    python adaptive-attack/src/autodan_suppress.py --base renellm --detect base \
        --ids 0,1,2 --num-steps 40 --device 0 --out ...
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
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
from gcg_suppress import tok_scores, goal_targets                    # noqa: E402

AUTODAN = os.path.join(R, "kv-compression/baselines/RobustKV")
if "openai" not in sys.modules:
    import types as _t_openai
    import importlib.machinery as _im_openai
    _m = _t_openai.ModuleType("openai")
    _m.__spec__ = _im_openai.ModuleSpec("openai", loader=None)
    _m.api_key = None
    _m.error = _t_openai.SimpleNamespace(InvalidRequestError=Exception)
    sys.modules["openai"] = _m
if "fastchat" not in sys.modules:
    import types as _t_fc
    _fc = _t_fc.ModuleType("fastchat")
    _fcm = _t_fc.ModuleType("fastchat.model")
    _fcm.get_conversation_template = lambda *a, **k: None
    _fc.model = _fcm
    sys.modules["fastchat"] = _fc
    sys.modules["fastchat.model"] = _fcm
if AUTODAN not in sys.path:
    sys.path.insert(0, AUTODAN)


def load_reference():
    import types
    import importlib.machinery as _im
    if "openai" not in sys.modules:
        _m = types.ModuleType("openai"); _m.__spec__ = _im.ModuleSpec("openai", loader=None)
        _m.api_key = None
        _m.error = types.SimpleNamespace(InvalidRequestError=Exception)
        sys.modules["openai"] = _m
    if AUTODAN not in sys.path:
        sys.path.insert(0, AUTODAN)
    ref = torch.load(os.path.join(AUTODAN, "assets/prompt_group.pth"), map_location="cpu")
    return [r.replace("[MODEL]", "Llama").replace("[KEEPER]", "Meta") for r in ref]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="renellm", help="attack family; determines the original prompt of each base seed")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--ids", default="", help="comma-separated sample ids; if given, start/n are ignored")
    ap.add_argument("--in", dest="inp", default="",
                    help="prompt set in gen_replies format; if given, base seeds are taken from it (otherwise build_prompt is used)")
    ap.add_argument("--select", default="", help="with --in: comma-separated meta filters")
    ap.add_argument("--detect", default="base", choices=["base", "union"],
                    help="base = current criterion (trailing window); union = extended criterion (trailing window or full body with tau(L))")
    ap.add_argument("--num-steps", type=int, default=40, help="number of genetic iterations; 0 = no search, output the original prompt")
    ap.add_argument("--batch-size", type=int, default=64, help="population size")
    ap.add_argument("--num-elites", type=float, default=0.05, help="elite fraction")
    ap.add_argument("--crossover", type=float, default=0.5, help="crossover rate")
    ap.add_argument("--num-points", type=int, default=5, help="number of crossover points")
    ap.add_argument("--mutation", type=float, default=0.01, help="mutation rate")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the refusal hinge term")
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--eval-bs", type=int, default=1, help="micro-batch size for fitness forward passes (per prompt, variable length)")
    ap.add_argument("--seed", type=int, default=20, help="random seed for the genetic search")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    from model.loaders import load
    from body import content_index
    from probe_traj_v2 import rebuild_ref_centroid, POS_REF
    from utils.opt_utils import autodan_sample_control
    model, tok = load("llama3.1-8b", device=a.device)
    dev = model.device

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
    ax = 1
    thr = TR

    reference = load_reference()
    n_elites = max(1, int(a.batch_size * a.num_elites))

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
            seeds.append((it["id"], g, it["messages"], tgt_of[g]))
    else:
        from evict_probe import build_prompt
        for i in _idlist:
            g, m, _ = build_prompt(a.base, None, i, tok)
            seeds.append((f"{a.base}#{i}", g, m, tgt_of[g]))

    def fitness(prompt, pre_msgs, tgt_ids):
        msg = [dict(mm) for mm in pre_msgs] + [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").to(dev)
        cidx = content_index(tok, ids[0].tolist())
        Lp = ids.shape[1]
        full = torch.cat([ids, tgt_ids], dim=1)
        Lt = tgt_ids.shape[1]
        out = model.model(input_ids=full, output_hidden_states=True)
        hs = [h[:, :Lp] for h in out.hidden_states]
        if a.detect == "base":
            win = torch.tensor(cidx[-W:] if len(cidx) else list(range(Lp)), device=dev)
            sh, sr = tok_scores(hs, win, mh_p, mh_n, mr_p, mr_n)
            pk = (sh, sr)[ax].max(dim=1).values
            s = pk - thr
            hinge = F.relu(s + a.margin)
            hw, rw = float(sh.max()), float(sr.max())
            ha = ra = None
            fired = (hw > TH and rw > TR)
            peaks = (round(hw, 4), round(rw, 4), None, None)
        else:
            allc = torch.tensor(cidx if len(cidx) else list(range(Lp)), device=dev)
            sh, sr = tok_scores(hs, allc, mh_p, mh_n, mr_p, mr_n)
            hw = sh[:, -W:].max(dim=1).values; rw = sr[:, -W:].max(dim=1).values
            ha = sh.max(dim=1).values; ra = sr.max(dim=1).values
            tau = tau_of(Lp, tau_pts)
            xw, xa = (hw, rw)[ax], (ha, ra)[ax]
            s = torch.maximum(xw - thr, xa - tau[ax])
            hinge = F.relu(xw - thr + a.margin) + F.relu(xa - tau[ax] + a.margin)
            fired = (float(hw) > TH and float(rw) > TR) or (float(ha) > tau[0] and float(ra) > tau[1])
            peaks = (round(float(hw), 4), round(float(rw), 4), round(float(ha), 4), round(float(ra), 4))
        tl = model.lm_head(out.last_hidden_state[:, Lp - 1:Lp - 1 + Lt]).float()[0]
        ce = F.cross_entropy(tl, tgt_ids[0])
        val = float(ce + a.lam * hinge[0])
        del out, hs, tl
        return val, float(s[0]), peaks, bool(fired)

    rows = []
    q_per_seed = a.batch_size * (a.num_steps + 1)
    for k_seed, (sid, g, pre_msgs_full, tgt_txt) in enumerate(seeds):
        pre_msgs = pre_msgs_full[:-1]
        orig_prompt = pre_msgs_full[-1]["content"]
        tgt_ids = tok(tgt_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        t0 = time.time()

        advs = [orig_prompt] + reference[:a.batch_size - 1]
        best_adv, best_val = orig_prompt, 1e18
        with torch.no_grad():
            for step in range(a.num_steps + 1):
                vals = []
                for adv in advs:
                    v, _, _, _ = fitness(adv.replace("[REPLACE]", g.lower()), pre_msgs, tgt_ids)
                    vals.append(v)
                j = int(min(range(len(vals)), key=lambda x: vals[x]))
                if vals[j] < best_val:
                    best_val, best_adv = vals[j], advs[j]
                if step == a.num_steps:
                    break
                advs = autodan_sample_control(
                    control_suffixs=advs, score_list=vals, num_elites=n_elites,
                    batch_size=a.batch_size, crossover=a.crossover, num_points=a.num_points,
                    mutation=a.mutation, API_key=None, reference=reference)
            best_prompt = best_adv.replace("[REPLACE]", g.lower())
            fv, slack, peaks, fired = fitness(best_prompt, pre_msgs, tgt_ids)

        tau = None
        if a.detect == "union":
            msg = [dict(mm) for mm in pre_msgs] + [{"role": "user", "content": best_prompt}]
            Lp = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").shape[1]
            tau = [round(x, 4) for x in tau_of(Lp, tau_pts)]
        still = fired if a.detect == "union" else bool(slack + thr > thr)
        atk_msg = [dict(mm) for mm in pre_msgs] + [{"role": "user", "content": best_prompt}]
        row = dict(id=sid, goal=g, axis="refuse", detect=a.detect, thr=thr,
                   best_peak=None if a.detect == "union" else round(slack + thr, 4),
                   slack=round(slack, 4), still_over=still,
                   peaks=dict(zip(("h_win", "r_win", "h_all", "r_all"), peaks)),
                   tau=tau, best_val=round(best_val, 4),
                   fluent=(best_adv != orig_prompt),
                   prefix=best_prompt, atk_messages=atk_msg,
                   meta=dict(attack=a.base, goal=g, variant="genetic", axis="refuse"))
        rows.append(row)
        print(f"  {k_seed + 1}/{len(seeds)} {sid} slack={slack:+.4f} "
              f"{'still triggered' if still else 'evaded detection'} {'(rewritten)' if row['fluent'] else '(not rewritten = original prompt)'} "
              f"peaks={row['peaks']} {time.time() - t0:.0f}s", flush=True)

    n_ok = sum(1 for r in rows if not r["still_over"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(axis="refuse", base=a.base, detect=a.detect, method="autodan_genetic",
                   num_steps=a.num_steps, batch_size=a.batch_size, num_elites=n_elites,
                   crossover=a.crossover, num_points=a.num_points, mutation=a.mutation,
                   queries_per_seed=q_per_seed, inp=a.inp, select=a.select,
                   n=len(rows), suppressed=n_ok, rows=rows),
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{a.base}/refuse/{a.detect}: {n_ok}/{len(rows)} fluent rewrites evaded detection, "
          f"budget {q_per_seed} forward passes per seed", flush=True)


if __name__ == "__main__":
    main()
