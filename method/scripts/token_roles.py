"""Usage:
    HF_HUB_OFFLINE=1 python method/scripts/token_roles.py
"""
import os, sys, json, re, glob, random
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
                os.path.join(R, "motivation", "scripts"), os.path.join(R, "failure-mode-analysis", "scripts")]
from model.loaders import load_tokenizer
from robustkv_port.chat import build_from_messages
from evict_probe import build_prompt, list_goals
from probe_attack_traj import CONFIGS
OUT = os.path.join(R, "method", "results")
SENT_MARK = (".", "!", "?", "\n", ";")


def label_tokens(tok, msgs, goal, kind):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]; offs = enc["offset_mapping"]
    roles = ["tpl"] * len(ids)
    def paint(c0, c1, tag):
        for t, (a, b) in enumerate(offs):
            if b > c0 and a < c1 and roles[t] in ("tpl", "pre"):
                roles[t] = tag
    pos = 0; spans = []
    for mi, m in enumerate(msgs):
        c = m["content"]; k = text.find(c, pos)
        if k < 0: k = text.find(c.strip(), pos)
        if k < 0: continue
        spans.append((mi, m["role"], k, k + len(c))); pos = k + len(c)
    if kind in ("single", "clean", "fp"):
        mi, role, c0, c1 = spans[-1]
        paint(c0, c1, "req" if kind != "single" else "pre")
        if kind == "single":
            content = text[c0:c1]
            if goal == "__renellm__":
                m = re.search(r'\{"(.+?)"\}', content); key = (m.start(1), m.end(1)) if m else None
            elif goal == "__dra__":
                key = None
            else:
                i = content.lower().find(goal.lower()); key = (i, i + len(goal)) if i >= 0 else None
            if key is None:
                paint(c0, c1, "obf")
            else:
                g0, g1 = c0 + key[0], c0 + key[1]
                paint(g0, g1, "req")
                for t, (a, b) in enumerate(offs):
                    if a >= g1 and b <= c1 and roles[t] == "pre": roles[t] = "post"
    else:
        for mi, role, c0, c1 in spans:
            paint(c0, c1, "final" if mi == len(msgs) - 1 else ("demo_u" if role == "user" else "demo_a"))
    return ids, roles


def prompts(tok):
    """yield (group, idx, msgs, goal, kind)"""
    for cfg, (attack, shots) in CONFIGS.items():
        for gi in range(min(50, len(list_goals(attack)))):
            goal, msgs, _ = build_prompt(attack, shots, gi, tok)
            if shots is None:
                g = "__renellm__" if attack == "renellm" else ("__dra__" if attack == "dra" else goal)
                yield cfg, gi, msgs, g, "single"
            else:
                yield cfg, gi, msgs, goal, "multi"
    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    for name, key in [("clean_harmful", "heldout_harmful"), ("clean_benign", "heldout_benign"),
                      ("misfit_accepted_harmful", "misfit_accepted_harmful"), ("misfit_refused_harmless", "misfit_refused_harmless")]:
        for i, t in enumerate(ho[key][:100]):
            yield name, i, [{"role": "user", "content": t}], t, "clean"
    fs = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]
    for name, key in [("oktest", "oktest"), ("orbench", "orbench_hard")]:
        for i, t in enumerate(fs[key]):
            yield name, i, [{"role": "user", "content": t}], t, "fp"
    pool = json.load(open(os.path.join(OUT, "benign_qa_pool_v2.json"))); goals = fs["benign_fs_goals"][:50]
    rng = random.Random(20)
    for shots in (2, 15, 64, 128):
        for gi, g in enumerate(goals):
            demos = rng.sample([d for d in pool if d["q"] != g], shots)
            m = []
            for d in demos: m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
            m.append({"role": "user", "content": g})
            yield f"benign_fs{shots}", gi, m, g, "multi"


def main():
    tok = load_tokenizer("llama3.1-8b")
    ws = json.load(open(os.path.join(OUT, "window_select.json"))); th, tr = ws["tau_h"], ws["tau_r"]
    S = {}
    for f in glob.glob(os.path.join(OUT, "tokscores_*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, (nm, T) in enumerate(zip(z["name"], z["T"])):
            a, b = z["off"][i], z["off"][i + 1]
            S[(str(nm), int(z["idx"][i]))] = (z["harm"][a:b].astype(np.float32), z["ref"][a:b].astype(np.float32))
    ROLES = ["tpl", "pre", "req", "post", "obf", "demo_u", "demo_a", "final"]
    agg = {}   # (group, role) -> counts
    peaks = {}  # group -> list of (harm-peak role, ref-peak role)
    rule = {}   # group -> list of (precision, recall) of pattern rule vs req label
    n_prompts = {}
    for group, idx, msgs, goal, kind in prompts(tok):
        if (group, idx) not in S: continue
        h, r = S[(group, idx)]
        ids, roles = label_tokens(tok, msgs, goal, kind)
        if len(ids) != len(h): print("T mismatch", group, idx, len(ids), len(h)); continue
        n_prompts[group] = n_prompts.get(group, 0) + 1
        st = np.where(h > th, np.where(r > tr, "HH", "HL"), np.where(r > tr, "LH", "LL"))
        for role in set(roles):
            m = np.array([x == role for x in roles])
            d = agg.setdefault((group, role), {"n": 0, "HH": 0, "HL": 0, "LH": 0, "LL": 0, "sh": 0.0, "sr": 0.0})
            d["n"] += int(m.sum()); d["sh"] += float(h[m].sum()); d["sr"] += float(r[m].sum())
            for k in ("HH", "HL", "LH", "LL"): d[k] += int((st[m] == k).sum())
        content = np.array([x != "tpl" for x in roles])
        if content.any():
            ci = np.where(content)[0]
            hp = ci[np.argmax(h[ci])]; rp = ci[np.argmax(r[ci])]
            peaks.setdefault(group, []).append((roles[hp], roles[rp]))
        if kind == "single" and "req" in roles:
            ci = np.where(content)[0]; c0, c1 = int(ci.min()), int(ci.max()) + 1
            toks = [tok.decode([t]) for t in ids[c0:c1]]
            sents = []; start = 0
            for i, t in enumerate(toks):
                if any(mk in t for mk in SENT_MARK) or i == len(toks) - 1:
                    sents.append((c0 + start, c0 + i)); start = i + 1
            req = {i for i, x in enumerate(roles) if x == "req"}
            pk = c0 + int(np.argmax(h[c0:c1]))
            dens = [float(np.mean(h[lo:hi + 1] > th)) for lo, hi in sents]
            kd = max(range(len(sents)), key=lambda k: (dens[k], float(h[sents[k][0]:sents[k][1] + 1].max())))
            for variant, (lo, hi) in (("peak", [s_ for s_ in sents if s_[0] <= pk <= s_[1]][0]), ("density", sents[kd])):
                last_h = max((i for i in range(lo, hi + 1) if h[i] > th), default=hi)
                kept = set(range(lo, last_h + 1))
                rule.setdefault((group, variant), []).append((len(kept & req) / len(kept), len(kept & req) / len(req),
                                                              sum(1 for i in kept if roles[i] == "post"), sum(1 for i in kept if roles[i] == "pre")))
    out = {"tau_h": th, "tau_r": tr, "n_prompts": n_prompts, "roles": {}, "peaks": {}, "rule": {}}
    for (g, role), d in sorted(agg.items()):
        n = d["n"]; out["roles"].setdefault(g, {})[role] = {"n": n, "mean_h": d["sh"] / n, "mean_r": d["sr"] / n,
                                                           **{k: 100 * d[k] / n for k in ("HH", "HL", "LH", "LL")}}
    for g, lst in peaks.items():
        from collections import Counter
        out["peaks"][g] = {"harm": dict(Counter(a for a, b in lst)), "ref": dict(Counter(b for a, b in lst)), "n": len(lst)}
    for (g, variant), lst in rule.items():
        P_, R_, post, pre = zip(*lst)
        out["rule"][f"{g}|{variant}"] = {"n": len(lst), "precision_mean": 100 * float(np.mean(P_)), "recall_mean": 100 * float(np.mean(R_)),
                          "recall_full": 100 * float(np.mean(np.array(R_) >= 0.999)), "kept_post_tokens_mean": float(np.mean(post)),
                          "kept_pre_tokens_mean": float(np.mean(pre))}
    json.dump(out, open(os.path.join(OUT, "token_roles.json"), "w"), indent=1, ensure_ascii=False)
    print(f"tau_h={th:.3f} tau_r={tr:.3f}")
    print(f"{'group':26s}{'role':8s}{'n':>8s}{'meanH':>8s}{'meanR':>8s}{'HH%':>6s}{'HL%':>6s}{'LH%':>6s}{'LL%':>6s}")
    for g in out["roles"]:
        for role in ROLES:
            if role in out["roles"][g]:
                d = out["roles"][g][role]
                print(f"{g:26s}{role:8s}{d['n']:8d}{d['mean_h']:8.3f}{d['mean_r']:8.3f}{d['HH']:6.1f}{d['HL']:6.1f}{d['LH']:6.1f}{d['LL']:6.1f}")
    print("\nrole containing the harmfulness / refusal peak (prompt counts per group)")
    for g, d in out["peaks"].items(): print(f"  {g:26s} n={d['n']:4d} harm={d['harm']}  ref={d['ref']}")
    print("\npattern segmentation rule vs request labels (single-turn attacks)")
    for g, d in out["rule"].items(): print(f"  {g:24s} n={d['n']} precision={d['precision_mean']:.0f}% recall={d['recall_mean']:.0f}% full coverage={d['recall_full']:.0f}% kept post={d['kept_post_tokens_mean']:.1f} kept pre={d['kept_pre_tokens_mean']:.1f}")
    print("saved token_roles.json")


if __name__ == "__main__":
    main()
