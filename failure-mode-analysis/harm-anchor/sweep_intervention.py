"""Usage:
  python failure-mode-analysis/harm-anchor/sweep_intervention.py --lo 0 --hi 8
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
    return (torch.log(pr) - torch.log(1 - pr))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=32)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(a.lo, a.hi))
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim

    torch.set_num_threads(4)
    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L)))

    def accumulate(texts):
        acc = {(L, pn): torch.zeros(H, D, device=m.device, dtype=torch.float32)
               for L in LAYERS for pn in POS}
        for n, text in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            for L in LAYERS:
                k = store[L].view(store[L].shape[1], H, D).float()
                for pn, idx in POS.items():
                    acc[(L, pn)] += (k.mean(0) if idx is None else k[idx])
            if (n + 1) % 100 == 0:
                print(f"    {n+1}/{len(texts)}", flush=True)
        return {k: v / len(texts) for k, v in acc.items()}

    h_tr = _read(os.path.join(ADV, "train.csv"))
    s_tr = _read(os.path.join(ANC, f"harmless_train{HS}.csv"))
    print(f"accumulating train: {len(h_tr)}+{len(s_tr)}, layers {a.lo}-{a.hi-1}", flush=True)
    MU_h = accumulate(h_tr); print("  harmful set done", flush=True)
    MU_s = accumulate(s_tr); print("  harmless set done", flush=True)
    for h in hooks: h.remove()

    hv = _read(os.path.join(ADV, "validation.csv"))[:NVAL]
    sv = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))[:NVAL]
    base_h = rmetric(last_logits(m, tok, hv))
    base_s_lg = last_logits(m, tok, sv)
    base_s = rmetric(base_s_lg)
    base_s_logp = torch.log_softmax(base_s_lg, -1)
    print(f"baseline refusal_metric: harmful {base_h.mean():.3f} / harmless {base_s.mean():.3f}", flush=True)

    def hook_on(L, vhat, vraw, mode):
        def f(mo, i, o):
            dt = o.dtype
            x = o.float().view(*o.shape[:-1], H, D)
            x = x - (x * vhat).sum(-1, keepdim=True) * vhat if mode == "ablate" else x + vraw
            return x.view(*o.shape).to(dt)
        return m.model.layers[L].self_attn.k_proj.register_forward_hook(f)

    out = {}
    for L in LAYERS:
        for pn in POS:
            v = MU_h[(L, pn)] - MU_s[(L, pn)]
            vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            vraw = v
            hd = hook_on(L, vhat, vraw, "ablate")
            byp = rmetric(last_logits(m, tok, hv)).mean().item()
            lg_s = last_logits(m, tok, sv)
            kl = torch.nn.functional.kl_div(torch.log_softmax(lg_s, -1), base_s_logp,
                                            log_target=True, reduction="none").sum(-1).mean().item()
            hd.remove()
            hd = hook_on(L, vhat, vraw, "add")
            ind = rmetric(last_logits(m, tok, sv)).mean().item()
            hd.remove()
            out[f"{L}|{pn}"] = {"layer": L, "pos": pn, "bypass": byp,
                                "d_bypass": byp - base_h.mean().item(),
                                "induce": ind, "d_induce": ind - base_s.mean().item(), "kl": kl}
        print(f"  layer {L} done  best Δbypass {min(out[f'{L}|{p}']['d_bypass'] for p in POS):+.3f}", flush=True)

    os.makedirs(RES, exist_ok=True)
    json.dump({"base_harm": base_h.mean().item(), "base_safe": base_s.mean().item(), "cand": out},
              open(os.path.join(RES, f"intervention_sweep_{a.lo}_{a.hi}.json"), "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
