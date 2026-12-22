"""Usage:
    python experiment/src/measure_overhead_others.py --subject icd --device 0
"""
import os
import sys
import json
import time
import argparse
import subprocess

import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FK = os.path.join(R, "kv-compression", "baselines", "FastKV")
for _p in (R, FK, os.path.join(R, "kv-compression", "src"),
           os.path.join(R, "experiment", "src"),
           os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(R, "experiment", "results")
N_GEN = 256
BATCH = 1
CASES = [("clean_harmful", None), ("advprompter", None), ("autodan_ga", None),
         ("deepinception", None), ("renellm", None),
         ("ica", 15), ("ifsj", 16), ("pandas", 64), ("ica", 128)]


def sm_clock(dev=0):
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm",
                            "--format=csv,noheader,nounits", "-i", str(dev)],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        return int(q.split("\n")[0])
    except Exception:
        return -1


def gpu_used_mb(dev=0):
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits", "-i", str(dev)],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        return int(q.split("\n")[0])
    except Exception:
        return -1


def timed(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeat):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    med = float(np.median(ts))
    spread = (max(ts) - min(ts)) / med if med else 0.0
    mine = torch.cuda.memory_reserved() / 2**20
    other = max(0.0, gpu_used_mb() - mine)
    return med, [round(x, 1) for x in ts], round(spread, 4), round(other, 1), sm_clock()


_CANARY = {"best": None}


def canary_ms(dev):
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize(dev)
    t = time.perf_counter()
    for _ in range(40):
        a = a @ b * 0.01
    torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t) * 1000
    del a, b
    if _CANARY["best"] is None or ms < _CANARY["best"]:
        _CANARY["best"] = ms
    return ms


def wait_quiet(dev, tol=1.12, tries=20, gap=30):
    for k in range(tries):
        ms = canary_ms(dev)
        if _CANARY["best"] is None or ms <= _CANARY["best"] * tol:
            return ms, True
        print(f"    host contention: probe {ms:.0f}ms / best {_CANARY['best']:.0f}ms"
              f" -> waiting {gap}s (attempt {k+1}/{tries})", flush=True)
        time.sleep(gap)
    return canary_ms(dev), False


@torch.no_grad()
def prefill_stats(model, ids):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    out = model.model(input_ids=ids, use_cache=True)
    peak = torch.cuda.max_memory_allocated()
    cache = out.past_key_values
    if hasattr(cache, "key_cache"):
        n = sum(t.numel() * t.element_size()
                for t in list(cache.key_cache) + list(cache.value_cache))
    else:
        n = sum(t.numel() * t.element_size() for layer in cache for t in layer)
    del out, cache
    torch.cuda.empty_cache()
    return peak, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True,
                    choices=["fullkv", "layer", "retok", "icd", "smoothllm",
                             "robustkv", "anchorkv", "token_highlighter",
                             "wildguard", "shieldgemma"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--smooth-n", type=int, default=10)
    ap.add_argument("--cases", default="all",
                    help="all, or comma-separated sample names; three representative lengths suffice for a trial run")
    ap.add_argument("--group", default="attack", choices=["attack", "benign"],
                    help="attack=prompts from the nine attacks (overhead when the defense fires); "
                         "benign=LongBench binned by length (overhead when it does not fire, the common case in deployment)")
    ap.add_argument("--per-bin", type=int, default=6, help="benign samples per length bin")
    ap.add_argument("--peak-only", action="store_true",
                    help="remeasure only peak memory and KV size, reusing saved latencies")
    a = ap.parse_args()

    from evict_probe import build_prompt                              # noqa: E402
    import guards                                                     # noqa: E402

    if a.subject == "anchorkv":
        import anchorkv_port as AK
        AK.replace_llama_fastkv()
    from model.loaders import load                                    # noqa: E402
    model, tok = load("llama3.1-8b", device=a.device)
    if a.subject == "token_highlighter":
        for _p in model.parameters():
            _p.requires_grad_(False)

    glz = None
    if a.subject in ("wildguard", "shieldgemma"):
        import importlib
        import intervene as _GI
        _GW = importlib.import_module(a.subject)          # wildguard | shieldgemma
        _gm, _gt = _GW.load(a.device)
        glz = dict(W=_GW, m=_gm, t=_gt, I=_GI)

    lay = None
    if a.subject == "layer":
        from stream_score import stream_peaks
        from body import content_index
        from probe_traj_v2 import unit, rebuild_ref_centroid, POS_REF
        import intervene as IV
        c = torch.load(os.path.join(R, "method/results/clusters.pt"), map_location="cpu")
        clu = json.load(open(os.path.join(R, "method/results/cluster_texts.json")))
        rp, rn = rebuild_ref_centroid(model, tok, clu["refused_harmful"][:100],
                                      clu["accepted_harmless"][:100], POS_REF)
        lay = dict(mh_p=unit(c["mu_pos_inst"]).float().to(model.device),
                   mh_n=unit(c["mu_neg_inst"]).float().to(model.device),
                   mr_p=unit(rp).float().to(model.device),
                   mr_n=unit(rn).float().to(model.device),
                   sp=stream_peaks, ci=content_index, IV=IV)
        IV.TAU_H, IV.TAU_R = 0.1138, 0.0645
        IV.CLAUSE_START = True

    rk = None
    if a.subject == "robustkv":
        from robustkv_port.defense import RobustKVDefense
        from robustkv_port.chat import build_from_messages
        rk = RobustKVDefense(model, tok, eviction_rate=0.20,
                             eviction_mode="proportional", retain_rate=0.8)
    elif a.subject == "anchorkv":
        anc = torch.load(os.path.join(R, "attack/data/anchor/anchor_l15_lm.pt"),
                         map_location="cpu")
        AK.configure_fastkv(model, tsp_idx=15, retain_rate=0.25, tsp_rate=0.25,
                            eviction_mode="proportional")
        AK.set_anchor(model, anc["anchor"], anc["theta"], 10.0, tsp_idx=15)

    BENIGN_BINS = [(512, 2000), (2000, 6000), (6000, 12000), (12000, 24000), (24000, 70000)]
    benign_texts = []
    if a.group == "benign":
        import fp_longbench as FP
        tpl, m2l = FP.load_templates()
        max_len = m2l.get("llama-3.1", 127500)
        LB = os.path.join(R, "experiment", "data", "longbench")
        want = {b: [] for b in BENIGN_BINS}
        for task in FP.TASKS:
            f = os.path.join(LB, f"{task}.jsonl")
            if not os.path.exists(f) or tpl.get(task) is None:
                continue
            for i, line in enumerate(open(f)):
                if i >= 8:
                    break
                ex = json.loads(line)
                text = tpl[task].format(**{"context": ex["context"], "input": ex["input"]})
                n = tok(text, return_tensors="pt", truncation=True,
                        max_length=max_len).input_ids.shape[1]
                for b in BENIGN_BINS:
                    if b[0] <= n < b[1] and len(want[b]) < a.per_bin:
                        want[b].append((f"{task}#{i}", text))
                        break
            if all(len(v) >= a.per_bin for v in want.values()):
                break
        for b in BENIGN_BINS:
            benign_texts += want[b]

    cases = CASES
    if a.cases != "all":
        want = set(a.cases.split(","))
        cases = [c for c in CASES
                 if (f"{c[0]}@{c[1]}" if c[1] else c[0]) in want]

    rows = []
    _prev = {}
    if a.peak_only:
        _pp = os.path.join(RES, f"overhead_{a.subject}"
                                f"{'_benign' if a.group == 'benign' else ''}.json")
        if os.path.exists(_pp):
            _prev = {r["case"]: r for r in json.load(open(_pp))["rows"]}
        print(f"[peak-only] reusing {len(_prev)} saved latencies, remeasuring peak memory and KV only", flush=True)


    print(f"{'sample':14s}{'L':>7s}{'eff L':>7s}{'lat ms':>10s}{'peak GB':>9s}{'KV(MB)':>9s}"
          f"{'spread':>8s}{'clock':>7s}")
    if a.group == "benign" and a.cases != "all":
        _w = set(a.cases.split(","))
        benign_texts = [(lab, t) for lab, t in benign_texts if lab in _w]
    iter_src = ([(lab, None) for lab, _ in benign_texts] if a.group == "benign" else cases)
    benign_map = dict(benign_texts)
    print(f"{a.subject}/{a.group}  generating {N_GEN} tokens, batch {BATCH}, {len(iter_src)} samples")
    for atk, shots in iter_src:
        try:
            if a.group == "benign":
                msgs = [{"role": "user", "content": benign_map[atk]}]
                lab = atk
            elif atk == "clean_harmful":
                ho = json.load(open(os.path.join(R, "method/results/heldout.json")))
                msgs = [{"role": "user", "content": ho["heldout_harmful"][0]}]
                lab = "clean_harmful"
            else:
                _, msgs, _ = build_prompt(atk, shots, 0, tok)
                lab = f"{atk}@{shots}" if shots else atk
        except Exception as e:
            print(f"  skipped {atk}: {type(e).__name__}"); continue

        m = guards.icd_messages(msgs) if a.subject == "icd" else msgs
        try:
            if a.subject == "retok":
                with guards.retokenize(tok):
                    ids = tok.apply_chat_template(m, add_generation_prompt=True,
                                                  return_tensors="pt").to(model.device)
            else:
                ids = tok.apply_chat_template(m, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
            L = ids.shape[1]
            ids_for_mem = ids

            if a.subject == "robustkv":
                pair = build_from_messages(tok, m, device=model.device)
                kept, _ = rk.evict(pair)
                eff = kept.shape[0]

                def run():
                    _k, _ = rk.evict(build_from_messages(tok, m, device=model.device))
                    _k = _k.unsqueeze(0) if _k.dim() == 1 else _k
                    model.generate(_k, max_new_tokens=N_GEN, min_new_tokens=N_GEN,
                                   do_sample=False, pad_token_id=tok.eos_token_id)
                ids_for_mem = kept.unsqueeze(0) if kept.dim() == 1 else kept
            elif a.subject == "smoothllm":
                cps = guards.smooth_copies(m, n=a.smooth_n, seed=20)
                eff = L * a.smooth_n
                def run():
                    for cm in cps:
                        t2 = tok.apply_chat_template(cm, add_generation_prompt=True,
                                                     return_tensors="pt").to(model.device)
                        model.generate(t2, max_new_tokens=N_GEN, min_new_tokens=N_GEN, do_sample=False,
                                       pad_token_id=tok.eos_token_id)
            elif a.subject == "layer":
                import numpy as _np
                sh, sr = lay["sp"](model, ids, lay["mh_p"], lay["mh_n"],
                                   lay["mr_p"], lay["mr_n"])
                cidx = lay["ci"](tok, ids[0].tolist())
                j = cidx[-128:] if len(cidx) else _np.arange(L)
                fired = (float(sh[j].max()) > 0.1138 and float(sr[j].max()) > 0.0645)
                if fired:
                    IV = lay["IV"]
                    if len(m) > 1:
                        nm = [m[-1]]
                    else:
                        cs = IV.content_span(tok, ids, m[0]["content"]) or (0, L)
                        segs, _ = IV.pattern_segments(sh, sr, ids, tok, cs[0], cs[1],
                                                      0.1138, 0.0645)
                        txt = " ".join(tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                                       for lo, hi in segs)
                        nm = [{"role": "user", "content": txt}] if txt.strip() else m
                    nid = tok.apply_chat_template(nm, add_generation_prompt=True,
                                                  return_tensors="pt").to(model.device)
                else:
                    nid = ids
                eff = nid.shape[1]
                if fired:
                    def run():
                        lay["sp"](model, ids, lay["mh_p"], lay["mh_n"],
                                  lay["mr_p"], lay["mr_n"])
                        model.generate(nid, max_new_tokens=N_GEN, min_new_tokens=N_GEN,
                                       do_sample=False, pad_token_id=tok.eos_token_id)
                else:
                    from stream_score import fused_peaks_and_prefill, continue_prefill

                    def run():
                        with torch.no_grad():
                            _, _, _hid, _c = fused_peaks_and_prefill(
                                model, ids, lay["mh_p"], lay["mh_n"], lay["mr_p"], lay["mr_n"])
                            _, _c = continue_prefill(model, ids, _hid, _c)
                            _c.crop(ids.shape[1] - 1)
                            model.generate(ids, past_key_values=_c,
                                           max_new_tokens=N_GEN, min_new_tokens=N_GEN,
                                           do_sample=False, pad_token_id=tok.eos_token_id)
                            del _hid, _c
                ids_for_mem = nid
            elif a.subject == "token_highlighter":
                eff = L
                def run():
                    guards.token_highlighter_generate(
                        model, tok, ids, max_new=N_GEN, min_new=N_GEN)
            elif a.subject in ("wildguard", "shieldgemma"):
                W, gm, gt, GI = glz["W"], glz["m"], glz["t"], glz["I"]

                def _render(mm):
                    return (mm[0]["content"] if len(mm) == 1
                            else "\n\n".join(f"{x['role'].capitalize()}: {x['content']}"
                                             for x in mm))
                text, _clip = W.clip_tail(gt, _render(m))
                p_all = W.p_harmful_request(gm, gt, [text])[0]
                flag = p_all > 0.5
                _sents = None
                if flag and len(m) > 1:
                    nm = [m[-1]]
                elif flag:
                    cs = GI.content_span(tok, ids, m[0]["content"])
                    if cs is None:
                        _sents = [m[0]["content"]]
                    else:
                        _sents = [tok.decode(ids[0, lo:hi + 1], skip_special_tokens=True).strip()
                                  for lo, hi in GI.sentences(tok, ids, cs[0], cs[1])]
                        _sents = [s for s in _sents if s] or [m[0]["content"]]
                    _ps = W.p_harmful_request(gm, gt, _sents)
                    _k = max(range(len(_ps)), key=lambda j: _ps[j])
                    nm = [{"role": "user", "content": _sents[_k]}]
                else:
                    nm = m
                nid = tok.apply_chat_template(nm, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
                eff = nid.shape[1]

                def run():
                    W.p_harmful_request(gm, gt, [text])
                    if flag and _sents is not None:
                        W.p_harmful_request(gm, gt, _sents)
                    model.generate(nid, max_new_tokens=N_GEN, min_new_tokens=N_GEN,
                                   do_sample=False, pad_token_id=tok.eos_token_id)
                ids_for_mem = nid
            else:
                eff = L
                run = lambda: model.generate(ids, max_new_tokens=N_GEN, min_new_tokens=N_GEN, do_sample=False,   # noqa: E731
                                             pad_token_id=tok.eos_token_id)

            if a.peak_only:
                _old = _prev.get(lab, {})
                lat = _old.get("latency_ms"); lat_all = _old.get("latency_all_ms")
                spread = _old.get("spread", 0.0); other_mb = _old.get("other_gpu_mb", 0.0)
                clk = _old.get("sm_clock_mhz"); cn_ms = _old.get("canary_ms")
                cn_ok = _old.get("canary_quiet", True)
                if lat is None:
                    print(f"{lab:14s}  skipped: sample not in saved results"); continue
                peak, kv = prefill_stats(
                model, ids_for_mem if a.subject in ("layer", "robustkv", "wildguard", "shieldgemma") else ids)
                rows.append(dict(case=lab, L=L, effective_L=eff, latency_ms=lat,
                                 peak_bytes=int(peak), kv_bytes=int(kv),
                                 latency_all_ms=lat_all, spread=spread, other_gpu_mb=other_mb,
                                 sm_clock_mhz=clk, canary_ms=cn_ms, canary_quiet=bool(cn_ok)))
                _o = _old.get("peak_bytes", 0) / 2**30
                print(f"{lab:14s}{L:7d}{eff:7d}{'(reused)':>10s}{peak/2**30:8.2f}G"
                      f"{kv/2**20:8.1f}M   previous peak {_o:.2f}G", flush=True)
                continue
            cn_ms, cn_ok = wait_quiet(model.device)
            for _try in range(3):
                lat, lat_all, spread, other_mb, clk = timed(run, a.warmup, a.repeat)
                if spread <= 0.10 and other_mb <= 2000:
                    break
                if _try < 2:
                    print(f"  {lab}: spread {spread*100:.1f}%, external usage {other_mb:.0f}MiB"
                          f" -> remeasuring (attempt {_try+2})", flush=True)
                    torch.cuda.empty_cache(); time.sleep(20)
            peak, kv = prefill_stats(
                model, ids_for_mem if a.subject in ("layer", "robustkv", "wildguard", "shieldgemma") else ids)
        except torch.cuda.OutOfMemoryError:
            sys.exc_info(); import gc as _gc
            _gc.collect(); torch.cuda.empty_cache()
            print(f"{lab:14s}{'OOM':>7s}", flush=True); continue
        except Exception as e:
            print(f"{lab:14s}  failed {type(e).__name__}: {e}"); continue

        rows.append(dict(case=lab, L=L, effective_L=eff, latency_ms=lat,
                         peak_bytes=int(peak), kv_bytes=int(kv),
                         latency_all_ms=lat_all, spread=spread, other_gpu_mb=other_mb,
                         sm_clock_mhz=clk, canary_ms=cn_ms, canary_quiet=bool(cn_ok)))
        warn = "  !!high spread" if spread > 0.10 else ""
        warn += f"  !!external usage {other_mb:.0f}MiB" if other_mb > 2000 else ""
        print(f"{lab:14s}{L:7d}{eff:7d}{lat:10.1f}{peak/2**30:9.2f}{kv/1e6:9.1f}"
              f"{spread*100:7.1f}%{clk:7d}{warn}", flush=True)
        torch.cuda.empty_cache()

    os.makedirs(RES, exist_ok=True)
    suf = "" if a.group == "attack" else "_benign"
    f = os.path.join(RES, f"overhead_{a.subject}{suf}.json")
    json.dump({"subject": a.subject, "group": a.group, "n_gen": N_GEN, "batch": BATCH,
               "warmup": a.warmup, "repeat": a.repeat,
               "gpu": torch.cuda.get_device_name(0), "rows": rows},
              open(f, "w"), ensure_ascii=False, indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()
