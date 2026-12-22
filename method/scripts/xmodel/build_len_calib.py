import os, sys, json, argparse, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C

SHOTS = [1, 2, 4, 8, 15, 32, 64, 128]
WGRID = [32, 48, 64, 96, 128, 192, 256, 384, 512]


@torch.no_grad()
def gen_answer(model, tok, q):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt").to(model.device)
    o = model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def tok_scores(model, tok, mname, msgs, mh_p, mh_n, mr_p, mr_n, hb, rb):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    T = ids.shape[1]
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    sh = torch.full((T,), -9.0); sr = torch.full((T,), -9.0)
    for l in range(hb[0], hb[1] + 1):
        h = C.unit(hs[l][0].float()); sh = torch.maximum(sh, (h @ mh_p[l] - h @ mh_n[l]).cpu())
    for l in range(rb[0], rb[1] + 1):
        h = C.unit(hs[l][0].float()); sr = torch.maximum(sr, (h @ mr_p[l] - h @ mr_n[l]).cpu())
    del hs
    ci = C.content_index(tok, mname, ids[0], [m["content"] for m in msgs if m["role"] == "user"])
    ci = np.asarray(ci) if ci else np.arange(T)
    return sh.numpy()[ci], sr.numpy()[ci], T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--harm-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--shots", type=int, nargs="+", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    od = C.outdir(a.model); model, tok = C.load(a.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mr_p = C.unit(mp[a.ref_pos]).float().to(model.device); mr_n = C.unit(mn[a.ref_pos]).float().to(model.device)
    ho = json.load(open(os.path.join(od, "heldout.json")))
    q100 = ho["heldout_benign"][:100]
    print(f"[{a.model}] generating 100 quadrant-2 benign replies...", flush=True)
    pool = [{"q": q, "a": gen_answer(model, tok, q)} for q in q100]
    hb, rb = tuple(a.harm_band), tuple(a.ref_band)
    out = {str(W): [] for W in WGRID}   # per W: list of [Hmax, Rmax] over 320 chains
    shots = a.shots or SHOTS
    for k in shots:
        rng = random.Random(100 + k)
        for _ in range(a.n):
            final = rng.choice(pool); cand = [d for d in pool if d["q"] != final["q"]]
            demos = rng.sample(cand, k) if k <= len(cand) else rng.choices(cand, k=k)
            m = []
            for d in demos:
                m += [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["a"]}]
            m += [{"role": "user", "content": final["q"]}]
            try:
                sh, sr, T = tok_scores(model, tok, a.model, m, mh_p, mh_n, mr_p, mr_n, hb, rb)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); continue
            for W in WGRID:
                out[str(W)].append([float(sh[-W:].max()), float(sr[-W:].max())])
            torch.cuda.empty_cache()
        print(f"  shots={k} done", flush=True)
    json.dump({"model": a.model, "WGRID": WGRID, "shots": shots, "n": a.n, "chains": out},
              open(os.path.join(od, f"len_calib{a.tag}.json"), "w"))
    print(f"saved len_calib.json ({sum(len(v) for v in out.values())//len(WGRID)} chains)", flush=True)


if __name__ == "__main__":
    main()
