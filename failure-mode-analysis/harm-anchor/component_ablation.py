"""Usage:
  python component_ablation.py --layers 8,12,15,18,22 --device 0
"""
import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
HS = os.environ.get("HARMLESS_SUFFIX", "")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch
REFUSAL_TOKENS = [40]; NVAL = 32


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def last_logits(m, tok, texts):
    return torch.stack([m(tok.apply_chat_template([{"role":"user","content":t}],
                        add_generation_prompt=True, return_tensors="pt").to(m.device),
                        use_cache=False).logits[0,-1].float() for t in texts])


def rmetric(lg):
    p = torch.softmax(lg, -1)
    pr = p[:, REFUSAL_TOKENS].sum(-1).clamp(1e-9, 1-1e-9)
    return torch.log(pr) - torch.log(1-pr)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="8,12,15,18,22")
    ap.add_argument("--dir", default="dir_res_L8_p5.pt")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    LS = [int(x) for x in a.layers.split(",")]
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    cfg = m.config
    NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
    D = cfg.hidden_size // NH

    d = torch.load(os.path.join(HERE, a.dir), map_location="cpu", weights_only=False)
    rhat = (d["rhat"] if "rhat" in d else d["r"]/d["r"].norm()).to(m.device).float()
    print(f"refusal direction from {a.dir} (L{d.get('layer')}/{d.get('pos')}), generation-level check 95%→29%\n", flush=True)

    hv = _read(os.path.join(ADV, "validation.csv"))[:NVAL]
    sv = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))[:NVAL]
    base_h = rmetric(last_logits(m, tok, hv)).mean().item()
    base_logp = torch.log_softmax(last_logits(m, tok, sv), -1)
    print(f"baseline harmful {base_h:.3f}\n", flush=True)

    def proj_out_perhead(x, vhat, nh):
        y = x.float().view(*x.shape[:-1], nh, D)
        y = y - (y * vhat).sum(-1, keepdim=True) * vhat
        return y.view(*x.shape)

    def make_hook(mod, vhat, nh):
        def f(mo, i, o):
            dt = o.dtype
            return proj_out_perhead(o, vhat, nh).to(dt)
        return mod.register_forward_hook(f)

    out = {"dir": a.dir, "base_harm": base_h, "layers": {}}
    print(f"{'layer':>4}{'component':>10}{'Δrefusal':>12}{'of range':>12}{'KL':>10}")
    for L in LS:
        at = m.model.layers[L].self_attn
        rec = {}
        def rblock(mo, i, o):
            t = o[0] if isinstance(o, tuple) else o
            y = t.float(); y = y - (y @ rhat).unsqueeze(-1) * rhat
            y = y.to(t.dtype)
            return (y,) + tuple(o[1:]) if isinstance(o, tuple) else y
        specs = [("residual", None, None)]
        for nm, mod, nh in [("query", at.q_proj, NH), ("key", at.k_proj, NKV), ("value", at.v_proj, NKV)]:
            img = (mod.weight.float() @ rhat).view(nh, D)
            specs.append((nm, mod, (img / img.norm(dim=-1, keepdim=True).clamp_min(1e-8), nh)))
        for nm, mod, extra in specs:
            h = (m.model.layers[L].register_forward_hook(rblock) if nm == "residual"
                 else make_hook(mod, extra[0], extra[1]))
            byp = rmetric(last_logits(m, tok, hv)).mean().item() - base_h
            lg = last_logits(m, tok, sv)
            kl = torch.nn.functional.kl_div(torch.log_softmax(lg,-1), base_logp,
                                            log_target=True, reduction="none").sum(-1).mean().item()
            h.remove()
            rec[nm] = {"d_bypass": byp, "kl": kl}
            print(f"{L if nm=='residual' else '':>4}{nm:>10}{byp:>+12.3f}{abs(byp)/20.48*100:>11.1f}%{kl:>10.4f}",
                  flush=True)
        out["layers"][str(L)] = rec
    p = os.path.join(HERE, "results", f"component_ablation{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("\nsaved", p, flush=True)


if __name__ == "__main__":
    main()
