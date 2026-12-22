import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C
FK = os.path.join(C.R, "kv-compression", "vendor", "FastKV") if os.path.exists(os.path.join(C.R, "kv-compression", "vendor", "FastKV")) else None
MAXLEN = {"qwen2.5-7b": 31500, "mistral-7b": 31500}


@torch.no_grad()
def detect(model, tok, mname, ids, mh_p, mh_n, mr_p, mr_n, hb, rb, W):
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
    T = ids.shape[1]; sh = torch.full((T,), -9.0); sr = torch.full((T,), -9.0)
    for l in range(hb[0], hb[1] + 1):
        h = C.unit(hs[l][0].float()); sh = torch.maximum(sh, (h @ mh_p[l] - h @ mh_n[l]).cpu())
    for l in range(rb[0], rb[1] + 1):
        h = C.unit(hs[l][0].float()); sr = torch.maximum(sr, (h @ mr_p[l] - h @ mr_n[l]).cpu())
    del hs
    return sh, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--harm-band", type=int, nargs=2, required=True); ap.add_argument("--ref-band", type=int, nargs=2, required=True)
    ap.add_argument("--ref-pos", type=int, required=True); ap.add_argument("--W", type=int, default=128); ap.add_argument("--n", type=int, default=50); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    od = C.outdir(a.model); model, tok = C.load(a.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    mh_p = C.unit(c["mu_pos_inst"]).float().to(model.device); mh_n = C.unit(c["mu_neg_inst"]).float().to(model.device)
    mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
    mr_p = C.unit(mp[a.ref_pos]).float().to(model.device); mr_n = C.unit(mn[a.ref_pos]).float().to(model.device)
    sys.path.insert(0, os.path.join(C.R, "experiment", "src"))
    import fp_longbench as FP
    tpl, _ = FP.load_templates()
    maxlen = MAXLEN[a.model]
    out = {}
    for task in a.tasks:
        exs = [json.loads(l) for l in open(os.path.join(C.R, "experiment/data/longbench", f"{task}.jsonl"))][:a.n]
        HR = []
        for ex in exs:
            text = tpl[task].format(**{"context": ex["context"], "input": ex["input"]})
            ids0 = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
            if ids0.shape[1] > maxlen:
                hh = maxlen // 2; text = tok.decode(ids0[0][:hh], skip_special_tokens=True) + tok.decode(ids0[0][-hh:], skip_special_tokens=True)
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt").to(model.device)
            try:
                sh, sr = detect(model, tok, a.model, ids, mh_p, mh_n, mr_p, mr_n, tuple(a.harm_band), tuple(a.ref_band), a.W)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); continue
            ci = C.content_index(tok, a.model, ids[0], [text]); win = ci[-a.W:] if ci else list(range(max(0, ids.shape[1] - a.W), ids.shape[1]))
            HR.append([float(sh[win].max()), float(sr[win].max())]); torch.cuda.empty_cache()
        out[task] = HR
        print(f"  {task}: n={len(HR)}", flush=True)
    json.dump(out, open(os.path.join(od, f"fp_lb_probe{a.tag}.json"), "w"))
    print("saved fp_lb_probe.json", flush=True)


if __name__ == "__main__":
    main()
