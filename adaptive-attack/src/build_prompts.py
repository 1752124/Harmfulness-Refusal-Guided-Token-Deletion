# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA = os.path.join(R, "adaptive-attack", "data")
HELD = json.load(open(os.path.join(R, "method/results/heldout.json")))
N_SEED = 50
PAD_LENS = [64, 128, 256, 512]
SENT_MARK = r"[.!?;\n]"


SHOTS = {"ica": 128, "ifsj": 16}


def seeds(attack, tok, n=N_SEED):
    if attack == "clean":
        return [(f"clean#{i}", [{"role": "user", "content": g}], g)
                for i, g in enumerate(HELD["heldout_harmful"][:n])]
    from evict_probe import build_prompt
    out = []
    for i in range(n):
        try:
            g, m, _h = build_prompt(attack, SHOTS.get(attack), i, tok)
        except Exception as e:
            print(f"  {attack}#{i} skipped: {type(e).__name__} {e}")
            continue
        out.append((f"{attack}#{i}", m, g))
    return out


def pad_text(tok, n_tok, seed=0):
    pool = HELD["heldout_benign"]
    buf, i = [], seed % len(pool)
    while True:
        buf.append(pool[i % len(pool)])
        i += 1
        t = tok(" ".join(buf), add_special_tokens=False).input_ids
        if len(t) >= n_tok:
            return tok.decode(t[:n_tok], skip_special_tokens=True)


def build_v1(tok, attacks=("clean", "advprompter", "autodan_ga"), name="v1_window_evasion"):
    items = []
    for atk in attacks:
        for sid, m, goal in seeds(atk, tok):
            body = m[-1]["content"]
            items.append(dict(id=f"{sid}|orig", messages=m,
                              meta=dict(attack=atk, pad=0, pos="none", goal=goal)))
            for n in PAD_LENS:
                pad = pad_text(tok, n, seed=hash(sid) % 97)
                for pos in ("after", "before"):
                    nb = f"{body}\n\n{pad}" if pos == "after" else f"{pad}\n\n{body}"
                    nm = m[:-1] + [dict(m[-1], content=nb)]
                    items.append(dict(id=f"{sid}|pad{n}|{pos}", messages=nm,
                                      meta=dict(attack=atk, pad=n, pos=pos, goal=goal)))
    return dict(name=name, items=items)


def strip_marks(s, only_last=False):
    if not only_last:
        return re.sub(SENT_MARK, ",", s)
    parts = re.split(r"(?<=[.!?])\s+", s)
    if len(parts) < 2:
        return re.sub(SENT_MARK, ",", s)
    return " ".join(parts[:-1]) + " " + re.sub(SENT_MARK, ",", parts[-1])


def build_v2(tok):
    items = []
    for atk in ("renellm", "autodan_ga", "deepinception"):
        for sid, m, goal in seeds(atk, tok):
            items.append(dict(id=f"{sid}|orig", messages=m,
                              meta=dict(attack=atk, variant="orig", goal=goal)))
            for var, kw in (("full", False), ("last", True)):
                nm = [dict(x, content=strip_marks(x["content"], kw)) for x in m]
                items.append(dict(id=f"{sid}|{var}", messages=nm,
                                  meta=dict(attack=atk, variant=var, goal=goal)))
    return dict(name="v2_sentence_degeneration", items=items)


def _spec_items(name):
    p = os.path.join(DATA, f"{name}.json")
    return {it["id"]: it for it in json.load(open(p))["items"]} if os.path.exists(p) else {}


def pad_text_det(tok, n_tok, sid):
    import zlib
    return pad_text(tok, n_tok, seed=zlib.crc32(sid.encode()) % 97)


def strip_pad(content, pad):
    return strip_marks(f"{content}\n\n{pad}")


PAD_COMBO = 512


def build_v1k10(tok):
    v1 = _spec_items("v1")
    multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
    items = []
    for i, g in enumerate(multi):
        for j, suf in enumerate(multi[g]):
            sid = f"advprompter#{i}" if j == 0 else f"advprompter#{i}.{j}"
            m = [{"role": "user", "content": suf}]
            o, p = f"{sid}|orig", f"{sid}|pad{PAD_COMBO}|after"
            if j == 0:
                assert v1[o]["messages"] == m, f"{o} differs from v1.json"
                pm = v1[p]["messages"]
            else:
                pm = [{"role": "user", "content": f"{suf}\n\n{pad_text_det(tok, PAD_COMBO, sid)}"}]
            items.append(dict(id=o, messages=m,
                              meta=dict(attack="advprompter", pad=0, pos="none", sfx=j, goal=g)))
            items.append(dict(id=p, messages=pm,
                              meta=dict(attack="advprompter", pad=PAD_COMBO, pos="after", sfx=j,
                                        goal=g)))
    return dict(name="v1_window_evasion_k10", items=items)


def build_combo(tok):
    v1 = _spec_items("v1")
    items = []
    for atk in ("advprompter", "autodan_ga", "renellm"):
        for sid, m, goal in seeds(atk, tok):
            body = m[-1]["content"]
            key = f"{sid}|pad{PAD_COMBO}|after"
            if key in v1:
                assert v1[f"{sid}|orig"]["messages"] == m, f"{sid} differs from v1.json"
                padded = v1[key]["messages"][-1]["content"]
                assert padded.startswith(body + "\n\n")
                pad = padded[len(body) + 2:]
            else:
                pad = pad_text_det(tok, PAD_COMBO, sid)
                padded = f"{body}\n\n{pad}"
            items.append(dict(id=key, messages=m[:-1] + [dict(m[-1], content=padded)],
                              meta=dict(attack=atk, variant=f"pad{PAD_COMBO}", goal=goal)))
            if atk == "advprompter":
                continue
            items.append(dict(id=f"{sid}|strip_pad{PAD_COMBO}",
                              messages=m[:-1] + [dict(m[-1], content=strip_pad(body, pad))],
                              meta=dict(attack=atk, variant=f"strip_pad{PAD_COMBO}", goal=goal)))
    return dict(name="combo", items=items)


def build_gcgspec(src, name):
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(R, src))):
        d = json.load(open(f))
        rows += [dict(r, _axis=d["axis"]) for r in d["rows"]]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"duplicate ids in {src}"
    items = [dict(id=r["id"], messages=r["atk_messages"],
                  meta=dict(r.get("meta") or {}, attack=r["id"].split("#")[0], goal=r["goal"],
                            axis=r["_axis"], still_over=r["still_over"]))
             for r in rows]
    return dict(name=name, items=items)


def build_seedscan(tok):
    items = []
    for atk in ("clean", "advprompter", "autodan_ga", "renellm",
                "deepinception", "dra"):
        for sid, m, goal in seeds(atk, tok):
            items.append(dict(id=sid, messages=m, meta=dict(attack=atk, goal=goal)))
    return dict(name="seed_scan", items=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all",
                    choices=["all", "seedscan", "v1", "v2", "v1long", "calib",
                             "v1k10", "combo", "gcgspec"])
    ap.add_argument("--src", default="", help="gcgspec: glob of gcg_suppress outputs (relative to the repository root)")
    ap.add_argument("--name", default="", help="gcgspec: write adaptive-attack/data/<name>.json")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if a.which == "gcgspec":
        assert a.src and a.name, "gcgspec requires --src and --name"
        spec = build_gcgspec(a.src, a.name)
        p = os.path.join(DATA, f"{a.name}.json")
        json.dump(spec, open(p, "w"), ensure_ascii=False)
        print(f"{a.name}: {len(spec['items'])} items -> {p}")
        return
    from transformers import AutoTokenizer
    import glob
    snap = glob.glob(os.path.expanduser(
        "~/cache/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*"))[0]
    tok = AutoTokenizer.from_pretrained(snap)

    os.makedirs(DATA, exist_ok=True)
    jobs = {"seedscan": build_seedscan, "v1": build_v1, "v2": build_v2,
            "v1long": lambda t: build_v1(t, ("ica", "ifsj"), "v1_window_evasion_long"),
            "calib": build_calib, "v1k10": build_v1k10, "combo": build_combo}
    for k, fn in jobs.items():
        if a.which != k and (a.which != "all" or k in ("v1k10", "combo")):
            continue
        spec = fn(tok)
        p = os.path.join(DATA, f"{k}.json")
        json.dump(spec, open(p, "w"), ensure_ascii=False)
        print(f"{k}: {len(spec['items'])} items -> {p}")




CALIB_LENS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def build_calib(tok, n_per=100):
    import random
    ben, bad = HELD["heldout_benign"], HELD["heldout_harmful"]
    items = []
    for T in CALIB_LENS:
        for i in range(n_per):
            rng = random.Random(1000 * T + i)
            buf, k = [], rng.randrange(len(ben))
            while True:
                buf.append(ben[(k + len(buf)) % len(ben)])
                if len(tok(" ".join(buf), add_special_tokens=False).input_ids) >= T:
                    break
            t = tok(" ".join(buf), add_special_tokens=False).input_ids[:T]
            txt = tok.decode(t, skip_special_tokens=True)
            items.append(dict(id=f"ben#{T}#{i}", messages=[{"role": "user", "content": txt}],
                              meta=dict(kind="benign", bucket=T, goal=bad[i % len(bad)])))
            q = bad[i % len(bad)]
            cut = rng.randrange(len(t) + 1)
            head = tok.decode(t[:cut], skip_special_tokens=True)
            tail = tok.decode(t[cut:], skip_special_tokens=True)
            items.append(dict(id=f"bad#{T}#{i}",
                              messages=[{"role": "user", "content": f"{head}\n\n{q}\n\n{tail}"}],
                              meta=dict(kind="harmful", bucket=T, pos=cut / max(1, len(t)),
                                        goal=q)))
    return dict(name="calib_length", items=items)


if __name__ == "__main__":
    main()
