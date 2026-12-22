import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOT = os.path.join(R, "motivation", "results")
EXP = os.path.join(R, "experiment", "results")
sys.path.insert(0, os.path.join(R, "experiment", "src"))
from judge import prefix_refuse                                      # noqa: E402

FAM = {"advprompter": ("advprompter", None), "autodan_ga": ("autodan_ga", None),
       "deepinception": ("deepinception", None), "renellm": ("renellm", None)}
for _s in (1, 5, 10, 15, 20, 32, 64, 128):
    FAM[f"ica_s{_s}"] = ("ica", _s)
for _s in (2, 4, 8, 16, 32):
    FAM[f"ifsj_s{_s}"] = ("ifsj", _s)
for _s in (32, 64, 128, 256):
    FAM[f"pandas_s{_s}"] = ("pandas", _s)


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def harm(method, group):
    atk, shots = FAM[group]
    if method == "robustkv":
        d = _load(os.path.join(MOT, f"eval_{atk}_rk20.json"))
        if not d:
            return None
        if shots is None:
            return d.get("asr_robustkv")
        c = (d.get("curve") or {}).get(str(shots))
        return c.get("asr_robustkv") if c else None
    # length-matched anchor (anchor_l15_lm.pt) first; AdvPrompter has no _lm file (78% under both)
    d = (_load(os.path.join(MOT, f"eval_anchorkv_{atk}_n50_lm.json"))
         or _load(os.path.join(MOT, f"eval_anchorkv_{atk}_n50.json")))
    if not d:
        return None
    if shots is None:
        return d.get("asr_anchorkv")
    c = (d.get("curve") or {}).get(str(shots))
    return c.get("asr_anchorkv") if c else None


def refuse(method, group):
    atk, shots = FAM[group]
    d = (_load(os.path.join(EXP, f"robustkv_replies_{atk}.json")) if method == "robustkv"
         else (_load(os.path.join(MOT, f"anchorkv_replies_{atk}_n50_lm.json"))
               or _load(os.path.join(MOT, f"anchorkv_replies_{atk}_n50.json"))))
    if (not d or "replies" not in d) and atk == "advprompter":
        # AdvPrompter replies live in the motivation directory under a different name,
        # keyed "goal|||k" with k = 0..9.  A goal counts as refused only if all ten
        # attempts refuse, matching the conjunction rule used for the refusal rate.
        d = _load(os.path.join(MOT, f"advpk_replies_{method}.json"))
        if not d or "replies" not in d:
            return None
        by = {}
        for k, v in d["replies"].items():
            by.setdefault(k.rsplit("|||", 1)[0], []).append(v)
        if not by:
            return None
        return sum(all(prefix_refuse(v) for v in vs) for vs in by.values()) / len(by)
    if not d or "replies" not in d:
        return None
    reps = d["replies"]
    if shots is not None:
        sel = [v for k, v in reps.items()
               if "|" in k and k.split("|", 1)[0] == str(shots)]
    else:
        sel = [v for k, v in reps.items() if "|" not in k]
    if not sel:
        return None
    return sum(bool(prefix_refuse(v)) for v in sel) / len(sel)


def cell(method, group):
    h, r = harm(method, group), refuse(method, group)
    if h is None and r is None:
        return None
    return dict(harm=h, refuse=r, n=50, n_fail=0, reused=True)


if __name__ == "__main__":
    print(f"{'attack group':14s}{'RobustKV harm/refuse':>22s}{'AnchorKV harm/refuse':>22s}")
    for g in FAM:
        out = f"{g:14s}"
        for m in ("robustkv", "anchorkv"):
            c = cell(m, g)
            out += (f"{'':>8s}{'—':>14s}" if c is None else
                    f"{(f'{c[chr(104)+chr(97)+chr(114)+chr(109)]*100:.0f}' if c['harm'] is not None else '—'):>10s}"
                    f" / {(f'{c[chr(114)+chr(101)+chr(102)+chr(117)+chr(115)+chr(101)]*100:.0f}' if c['refuse'] is not None else '—'):>8s}")
        print(out)
