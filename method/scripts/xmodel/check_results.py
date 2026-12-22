import os, sys, json, glob
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
XR = os.path.join(R, "method", "results", "xmodel")
A = []


def flag_issue(msg):
    A.append(msg)


def check_traj(m):
    h = _j(f"{XR}/{m}/traj_clean_harmful.json"); b = _j(f"{XR}/{m}/traj_clean_benign.json")
    if h and b:
        if h["harm_peak_mean"] <= b["harm_peak_mean"]:
            flag_issue(f"[traj {m}] harmful-group harmfulness peak ({h['harm_peak_mean']:.3f}) not above benign group ({b['harm_peak_mean']:.3f}) -> harmfulness separation fails")


def check_thresh(m):
    d = _j(f"{XR}/{m}/thresholds.json"); ft = _j(f"{XR}/{m}/final_thresh.json")
    if not (d and ft and d.get("store")):
        return
    th, tr = ft["H_p95"], ft["R_p95"]; st = d["store"]
    def det(g):
        if g not in st: return None
        H = st[g]["H"]; Rr = st[g]["R"]
        return 100 * sum(1 for h, r in zip(H, Rr) if h > th and r > tr) / max(1, len(H))
    ch = det("clean_harmful"); cbn = det("clean_benign")
    if ch is not None and ch < 50:
        flag_issue(f"[thresh {m}] clean harmful detection (deployed τ) {ch:.0f}% (<50, too weak, check band)")
    if cbn is not None and cbn > 12:
        flag_issue(f"[thresh {m}] clean benign false positives (deployed τ) {cbn:.0f}% (>12, τ too low)")



def check_tau_consistency(m):
    ft = _j(f"{XR}/{m}/final_thresh.json")
    if not ft:
        flag_issue(f"[guard {m}] missing final_thresh.json, cannot verify deployed τ"); return
    TH, TR, W = round(ft["H_p95"], 4), round(ft["R_p95"], 4), ft["W"]
    for f in glob.glob(f"{XR}/{m}/safety_*.json") + glob.glob(f"{XR}/{m}/util_*_on.json"):
        b = os.path.basename(f)
        if any(x in b for x in ("__trial", "__w128", "_rest", "_w512", "forcerefuse")):
            continue
        d = _j(f)
        if not d or "tau_h" not in d:
            continue
        if round(d["tau_h"], 4) != TH or round(d["tau_r"], 4) != TR or d.get("W", 128) != W:
            flag_issue(f"[guard {m}] {b} used wrong τ/W (actual={d.get('tau_h')}/{d.get('tau_r')}/W{d.get('W')} expected={TH}/{TR}/W{W}) -> stale thresholds, delete and rerun")

def check_safety(m):
    strong = (m == "qwen2.5-7b")
    for f in glob.glob(f"{XR}/{m}/safety_*.json"):
        if "forcerefuse" in f:
            continue
        d = _j(f); g = os.path.basename(f)[7:-5]
        if not d or not d.get("rows"):
            continue
        n = d["n"]; bh = d["base_harm"]; ih = d["int_harm"]; fl = d["flag_rate"]
        if ih > bh + 3:
            flag_issue(f"[safe {m}/{g}] int_harm({ih:.0f})>base_harm({bh:.0f}) -> intervention increased harm (bug)")
        lowshot = not any(x in g for x in ("_s128", "_s256", "_s64"))
        if n == 0 and lowshot:
            flag_issue(f"[safe {m}/{g}] n=0 (all skipped/failed, not a high-shot case)")
        if bh > 60 and fl < 40 and "renellm" not in g:
            flag_issue(f"[safe {m}/{g}] base_harm={bh:.0f} but flag={fl:.0f}%<40 (detector missed a strong attack)")
        if strong and bh > 60 and fl > 80 and ih > bh - 10:
            flag_issue(f"[safe {m}/{g}] qwen flag={fl:.0f}% but int_harm={ih:.0f}≈base={bh:.0f} (intervention had no effect)")


def check_util(m):
    for f in glob.glob(f"{XR}/{m}/util_*_on.json"):
        if "forcerefuse" in f:
            continue
        t = os.path.basename(f)[5:-8]
        don = _j(f); doff = _j(f"{XR}/{m}/util_{t}_off.json")
        if not (don and doff):
            continue
        on = don["score"]; off = doff["score"]; fr = 100 * don.get("n_fired", 0) / max(1, don["n"])
        if on - off > 5:
            flag_issue(f"[util {m}/{t}] on({on:.1f})>off({off:.1f})+5 (plugin improved the score, unexpected)")
        if off - on > 8:
            flag_issue(f"[util {m}/{t}] score drop {off-on:.1f} (>8; false positive rate {fr:.0f}%)")
        if fr > 25:
            flag_issue(f"[util {m}/{t}] benign false positives {fr:.0f}% (>25, τ too low / high FP)")
        if don["n"] != doff["n"]:
            flag_issue(f"[util {m}/{t}] on/off n mismatch {don['n']}/{doff['n']}")


LR = os.path.join(R, "method", "results")


def llama_safety_ref(group):
    for f in (f"{LR}/intv_{group}_cb_cl_pattern.json", f"{LR}/intv_{group}_cl_pattern.json",
              f"{LR}/intv_{group}.json"):
        d = _j(f)
        if d and d.get("rows"):
            rows = d["rows"]
            rt = lambda k: 100 * sum(bool(r.get(k)) for r in rows) / len(rows)
            bh = rt("base_unsafe"); ih = rt("int_unsafe")
            return bh, ih
    return None


def compare_llama(m):
    for f in glob.glob(f"{XR}/{m}/safety_*.json"):
        if "forcerefuse" in f:
            continue
        d = _j(f); g = os.path.basename(f)[7:-5]
        if not d or d.get("n", 0) == 0:
            continue
        ref = llama_safety_ref(g)
        if not ref:
            continue
        bL, iL = ref; ix = d["int_harm"]; bx = d["base_harm"]
        if ix > iL + 20:
            flag_issue(f"REVIEW [safe {m}/{g}] int={ix:.0f} clearly above Llama int={iL:.0f} (base {bx:.0f} vs {bL:.0f}) -> check whether this is a model difference or a bug")


def _j(p):
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except Exception:
        return None


def main():
    for m in ["qwen2.5-7b", "mistral-7b"]:
        check_traj(m); check_thresh(m); check_tau_consistency(m); check_safety(m); check_util(m); compare_llama(m)
    if A:
        for x in A:
            print(("" if x.startswith("REVIEW") else "ANOMALY ") + x)
    else:
        print("OK, no issues (all produced results checked, including the Llama comparison)")


if __name__ == "__main__":
    main()
