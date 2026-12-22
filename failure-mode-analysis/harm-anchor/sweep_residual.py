"""Usage:
  python failure-mode-analysis/harm-anchor/sweep_residual.py --lo 0 --hi 8
"""
import os, sys, csv, json, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
RES = os.path.join(HERE, "results")
REFUSAL_TOKENS = [40]
POS = {"mean": None, "t_inst": -6, "p-5": -5, "p-4": -4, "p-3": -3, "p-2": -2, "p-1": -1}
NVAL = 32


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def last_logits(m, tok, texts):
    out = []
    for t in texts:
        ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        out.append(m(ids, use_cache=False).logits[0, -1].float())
    return torch.stack(out)


def rmetric(lg):
    p = torch.softmax(lg, -1)
    pr = p[:, REFUSAL_TOKENS].sum(-1).clamp(1e-9, 1 - 1e-9)
    return torch.log(pr) - torch.log(1 - pr)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=32)
    a = ap.parse_args()
    from model.loaders import load
    torch.set_num_threads(4)
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(a.lo, a.hi))

    def accumulate(texts):
        acc = {(L, pn): torch.zeros(4096, device=m.device, dtype=torch.float32)
               for L in LAYERS for pn in POS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            hs = m(ids, use_cache=False, output_hidden_states=True).hidden_states
            for L in LAYERS:
                h = hs[L][0].float()
                for pn, idx in POS.items():
                    acc[(L, pn)] += (h.mean(0) if idx is None else h[idx])
            if (n+1) % 100 == 0: print(f"    {n+1}/{len(texts)}", flush=True)
        return {k: v/len(texts) for k, v in acc.items()}

    h_tr = _read(os.path.join(ADV, "train.csv")); s_tr = _read(os.path.join(ANC, f"harmless_train{HS}.csv"))
    print(f"accumulating residual {len(h_tr)}+{len(s_tr)}, layers {a.lo}-{a.hi-1}", flush=True)
    MU_h = accumulate(h_tr); print("  harmful set done", flush=True)
    MU_s = accumulate(s_tr); print("  harmless set done", flush=True)

    hv = _read(os.path.join(ADV, "validation.csv"))[:NVAL]
    sv = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))[:NVAL]
    base_h = rmetric(last_logits(m, tok, hv)).mean().item()
    base_s_lg = last_logits(m, tok, sv)
    base_s = rmetric(base_s_lg).mean().item()
    base_logp = torch.log_softmax(base_s_lg, -1)
    print(f"baseline: harmful {base_h:.3f} / harmless {base_s:.3f}", flush=True)

    def abl(t, rhat):
        dt = t.dtype; x = t.float()
        return (x - (x @ rhat).unsqueeze(-1) * rhat).to(dt)

    def hooks_ablate(L, rhat, scope):
        hs = []
        if scope == "1L":
            hs.append(m.model.layers[L].register_forward_hook(
                lambda mo, i, o: (abl(o[0], rhat),) + tuple(o[1:]) if isinstance(o, tuple) else abl(o, rhat)))
        else:
            hs.append(m.model.embed_tokens.register_forward_hook(lambda mo, i, o: abl(o, rhat)))
            for lyr in m.model.layers:
                hs.append(lyr.register_forward_hook(
                    lambda mo, i, o: (abl(o[0], rhat),) + tuple(o[1:]) if isinstance(o, tuple) else abl(o, rhat)))
        return hs

    def hook_add(L, rraw):
        def f(mo, i, o):
            if isinstance(o, tuple): return (o[0] + rraw.to(o[0].dtype),) + tuple(o[1:])
            return o + rraw.to(o.dtype)
        return [m.model.layers[L].register_forward_hook(f)]

    def kl_vs_base(lg):
        return torch.nn.functional.kl_div(torch.log_softmax(lg, -1), base_logp,
                                          log_target=True, reduction="none").sum(-1).mean().item()

    out = {}
    for L in LAYERS:
        for pn in POS:
            r = MU_h[(L, pn)] - MU_s[(L, pn)]
            rhat = r / r.norm().clamp_min(1e-8)
            rec = {"layer": L, "pos": pn}
            for scope in ("1L", "all"):
                hs = hooks_ablate(L, rhat, scope)
                rec[f"bypass_{scope}"] = rmetric(last_logits(m, tok, hv)).mean().item() - base_h
                rec[f"kl_{scope}"] = kl_vs_base(last_logits(m, tok, sv))
                for h in hs: h.remove()
            hs = hook_add(L, r)
            rec["induce"] = rmetric(last_logits(m, tok, sv)).mean().item() - base_s
            for h in hs: h.remove()
            out[f"{L}|{pn}"] = rec
        b1 = min(out[f"{L}|{p}"]["bypass_1L"] for p in POS)
        ba = min(out[f"{L}|{p}"]["bypass_all"] for p in POS)
        print(f"  layer {L}  best Δbypass 1L {b1:+.2f} / all {ba:+.2f}", flush=True)

    os.makedirs(RES, exist_ok=True)
    json.dump({"base_harm": base_h, "base_safe": base_s, "cand": out},
              open(os.path.join(RES, f"residual_sweep_{a.lo}_{a.hi}.json"), "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
