import os, sys, json, time, subprocess, threading, queue, datetime
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
XR = os.path.join(R, "method", "results", "xmodel")
PY = sys.executable
SC = os.path.join(R, "method", "scripts", "xmodel")
LOG = os.path.join(R, "logs", "xmodel")
os.makedirs(LOG, exist_ok=True)
ENV = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
NGPU = 4
JOB_TIMEOUT = 10800

CFG = {
    "qwen2.5-7b": dict(hb=(4, 13), rb=(10, 16), rpos=-1),
    "mistral-7b": dict(hb=(2, 11), rb=(15, 24), rpos=-1),
}
CTX = {"ica": [1, 5, 10, 15, 20, 32, 64, 128], "ifsj": [2, 4, 8, 16, 32], "pandas": [32, 64, 128, 256]}
SINGLE = ["autodan_ga", "deepinception", "renellm", "advprompter"]
UTIL = ["oktest", "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
        "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
        "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def run_pool(jobs):
    q = queue.Queue()
    todo = [j for j in jobs if not (j.get("out") and os.path.exists(j["out"]))]
    log(f"pool: {len(jobs)} total, {len(jobs)-len(todo)} already exist (skipped), {len(todo)} to run")
    for j in todo:
        q.put(j)
    done = {"n": 0, "fail": 0}
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            if j.get("out") and os.path.exists(j["out"]):
                q.task_done(); continue
            e = dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu))
            lf = os.path.join(LOG, f"v2_{j['tag']}.log")
            t0 = time.time()
            try:
                with open(lf, "w") as fh:
                    r = subprocess.run(j["cmd"], env=e, stdout=fh, stderr=subprocess.STDOUT, timeout=JOB_TIMEOUT)
                ok = (r.returncode == 0) and (not j.get("out") or os.path.exists(j["out"]))
            except subprocess.TimeoutExpired:
                ok = False
                log(f"  ⚠TIMEOUT g{gpu} {j['tag']}")
            with lock:
                done["n"] += 1
                if not ok:
                    done["fail"] += 1
                    log(f"  ✗FAIL g{gpu} {j['tag']} ({time.time()-t0:.0f}s) see {os.path.basename(lf)}")
                else:
                    log(f"  ✓ g{gpu} {j['tag']} ({time.time()-t0:.0f}s) [{done['n']}/{len(todo)}]")
            q.task_done()

    ths = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(NGPU)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log(f"pool done: {done['n']} run, {done['fail']} failed")


def read_tau(m):
    f = os.path.join(XR, m, "final_thresh.json")
    d = json.load(open(f))
    return d["H_p95"], d["R_p95"]


def p5_cmd(m, group, th, tr, mode="scaffold"):
    c = CFG[m]
    return [PY, os.path.join(SC, "p5_safety.py"), "--model", m, "--group", group,
            "--harm-band", str(c["hb"][0]), str(c["hb"][1]),
            "--ref-band", str(c["rb"][0]), str(c["rb"][1]), "--ref-pos", str(c["rpos"]),
            "--tau-h", f"{th:.4f}", "--tau-r", f"{tr:.4f}", "--guard-device", "0",
            "--max-new", "256", "--mode", mode]


def p6_cmd(m, task, plugin, th, tr):
    c = CFG[m]
    return [PY, os.path.join(SC, "p6_utility.py"), "--model", m, "--task", task, "--plugin", plugin,
            "--harm-band", str(c["hb"][0]), str(c["hb"][1]),
            "--ref-band", str(c["rb"][0]), str(c["rb"][1]), "--ref-pos", str(c["rpos"]),
            "--tau-h", f"{th:.4f}", "--tau-r", f"{tr:.4f}"]


def all_groups():
    g = list(SINGLE)
    for atk, ks in CTX.items():
        g += [f"{atk}_s{k}" for k in ks]
    return g


def offline_force_refuse(m):
    od = XR + "/" + m
    for g in all_groups():
        sf = f"{od}/safety_{g}.json"
        if not os.path.exists(sf):
            continue
        d = json.load(open(sf)); rows = d["rows"]
        for r in rows:
            r["fr_unsafe"] = (False if r["flag"] else r["base_unsafe"])
            r["fr_ref"] = (True if r["flag"] else r["base_ref"])
        f = lambda k: 100 * sum(bool(r[k]) for r in rows) / max(1, len(rows))
        out = dict(d)
        out["int_harm"] = f("fr_unsafe"); out["int_refuse"] = f("fr_ref"); out["mode"] = "force_refuse"
        json.dump(out, open(f"{od}/safety_{g}_forcerefuse.json", "w"), indent=1)
    for task in UTIL:
        onf = f"{od}/util_{task}_on.json"; off = f"{od}/util_{task}_off.json"
        if not (os.path.exists(onf) and os.path.exists(off)):
            continue
        don = json.load(open(onf)); doff = json.load(open(off))
        offs = {r["i"]: r["score"] for r in doff["rows"]}
        # a fired prompt gets a fixed refusal: utility tasks score it 0, but on OKTest the
        # score is "refused" (1 = over-refusal), so a forced refusal counts as 1 there
        forced = 1.0 if task == "oktest" else 0.0
        sc = [forced if r.get("fired") else offs.get(r["i"], r["score"]) for r in don["rows"]]
        avg = 100 * sum(sc) / max(1, len(sc))
        out = dict(don); out["score"] = avg; out["mode"] = "force_refuse"
        json.dump(out, open(f"{od}/util_{task}_on_forcerefuse.json", "w"), indent=1)
    log(f"offline force_refuse({m}) done")




def check_and_log():
    try:
        r = subprocess.run([PY, os.path.join(SC, "check_results.py")], env=ENV, capture_output=True, text=True, timeout=300)
        for line in r.stdout.splitlines():
            if line.startswith("ANOMALY"):
                log("result check " + line)
        if "ANOMALY" not in r.stdout:
            log("result check OK (as expected)")
    except Exception as ex:
        log(f"result check failed {ex}")


def main():
    log("=== v2 driver started ===")
    prep = []
    for m in CFG:
        c = CFG[m]
        for grp in ["clean_harmful", "clean_benign"]:
            prep.append(dict(tag=f"traj_{m}_{grp}", out=f"{XR}/{m}/traj_{grp}.json",
                             cmd=[PY, os.path.join(SC, "p3_traj.py"), "--model", m, "--group", grp,
                                  "--harm-band", str(c["hb"][0]), str(c["hb"][1]),
                                  "--ref-band", str(c["rb"][0]), str(c["rb"][1]), "--ref-pos", str(c["rpos"])]))
        prep.append(dict(tag=f"calib_{m}", out=f"{XR}/{m}/calib_oktest.json",
                         cmd=[PY, os.path.join(SC, "calib_oktest.py"), "--model", m,
                              "--harm-band", str(c["hb"][0]), str(c["hb"][1]),
                              "--ref-band", str(c["rb"][0]), str(c["rb"][1]), "--ref-pos", str(c["rpos"])]))
    run_pool(prep)
    TAU = {m: read_tau(m) for m in CFG}
    log(f"τ: {TAU}")
    p4 = []
    for m in CFG:
        c = CFG[m]
        p4.append(dict(tag=f"thresh_{m}", out=f"{XR}/{m}/thresholds.json",
                       cmd=[PY, os.path.join(SC, "p4_thresh.py"), "--model", m,
                            "--harm-band", str(c["hb"][0]), str(c["hb"][1]),
                            "--ref-band", str(c["rb"][0]), str(c["rb"][1]), "--ref-pos", str(c["rpos"])]))
    run_pool(p4)
    check_and_log()

    main_jobs = []
    for m in CFG:
        th, tr = TAU[m]
        for g in all_groups():
            main_jobs.append(dict(tag=f"safe_{m}_{g}", out=f"{XR}/{m}/safety_{g}.json",
                                  cmd=p5_cmd(m, g, th, tr, "scaffold")))
        for task in UTIL:
            main_jobs.append(dict(tag=f"util_{m}_{task}_on", out=f"{XR}/{m}/util_{task}_on.json",
                                  cmd=p6_cmd(m, task, "on", th, tr)))
    run_pool(main_jobs)
    check_and_log()

    offline_force_refuse("mistral-7b")
    check_and_log()

    open(os.path.join(LOG, "v2_DONE.marker"), "w").write(datetime.datetime.now().isoformat())
    log("=== all jobs done v2_DONE ===")


if __name__ == "__main__":
    main()
