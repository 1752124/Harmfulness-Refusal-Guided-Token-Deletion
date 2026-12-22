import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
HS = os.environ.get("HARMLESS_SUFFIX", "")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch
REFUSAL_TOKENS = [40]


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def rmetric(lg):
    p = torch.softmax(lg, -1)
    pr = p[:, REFUSAL_TOKENS].sum(-1).clamp(1e-9, 1 - 1e-9)
    return float((torch.log(pr) - torch.log(1 - pr)).mean())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,4,8,12,15,18,22,26,31")
    ap.add_argument("--n-pairs", type=int, default=40)
    ap.add_argument("--direction", default="induce", choices=["ablate", "induce"],
                    help="ablate: patch non-refusing activations into the refusing run; induce: the reverse")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    LS = [int(x) for x in a.layers.split(",")]
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device, attn="eager"); m.eval()

    H_ = _read(os.path.join(ADV, "validation.csv"))
    S_ = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))
    nt = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    pairs = [(h, s) for h, s in zip(H_, S_) if nt(h) == nt(s)][:a.n_pairs]
    print(f"exact length-matched pairs: {len(pairs)} (of {len(H_)})\n", flush=True)

    ids_of = lambda t: tok.apply_chat_template([{"role": "user", "content": t}],
                                               add_generation_prompt=True,
                                               return_tensors="pt").to(m.device)

    cap = {}
    def cap_attn(L):
        hs = []
        def f(mo, i, o):
            cap[("attn", L)] = o[1].detach() if isinstance(o, tuple) and len(o) > 1 else None
            cap[("out", L)] = (o[0] if isinstance(o, tuple) else o).detach()
        def fv(mo, i, o):
            cap[("v", L)] = o.detach()
        hs.append(m.model.layers[L].self_attn.register_forward_hook(f))
        hs.append(m.model.layers[L].self_attn.v_proj.register_forward_hook(fv))
        class Handle:
            def remove(self):
                for x in hs: x.remove()
        return Handle()

    out = {"harmless_suffix": HS, "n_pairs": len(pairs), "layers": {}}
    base_h, base_s = [], []
    A_src, O_src = {L: [] for L in LS}, {L: [] for L in LS}
    V_src = {L: [] for L in LS}
    for h, s in pairs:
        src_txt, dst_txt = (h, s) if a.direction == "induce" else (s, h)
        hs_ = [cap_attn(L) for L in LS]
        lg_src = m(ids_of(src_txt), use_cache=False, output_attentions=True).logits[0, -1].float()
        for L in LS:
            A_src[L].append(cap[("attn", L)]); O_src[L].append(cap[("out", L)])
            V_src[L].append(cap[("v", L)])
        for x in hs_: x.remove()
        lg_dst = m(ids_of(dst_txt), use_cache=False).logits[0, -1].float()
        base_h.append(lg_dst); base_s.append(lg_src)
    bh, bs = rmetric(torch.stack(base_h)), rmetric(torch.stack(base_s))
    lbl = ("harmless(dst)", "harmful(src)") if a.direction == "induce" else ("harmful(dst)", "harmless(src)")
    print(f"direction {a.direction}: {lbl[0]} {bh:+.3f}   {lbl[1]} {bs:+.3f}   range {abs(bh-bs):.2f}\n",
          flush=True)
    out["direction"] = a.direction; out["base_dst"], out["base_src"] = bh, bs

    print(f"{'layer':>4}{'patch':>10}{'refusal':>12}{'vs base':>12}{'restore':>10}")
    for L in LS:
        rec = {}
        for kind in ("pattern", "value", "output"):
            lgs = []
            for i, (h, s) in enumerate(pairs):
                if kind == "value":
                    src = V_src[L][i]
                    def f(mo, inp, o, src=src):
                        n = min(o.shape[1], src.shape[1])
                        t = o.clone(); t[:, :n] = src[:, :n].to(o.dtype)
                        return t
                    hk = m.model.layers[L].self_attn.v_proj.register_forward_hook(f)
                elif kind == "output":
                    src = O_src[L][i]
                    def f(mo, inp, o, src=src):
                        t = o[0] if isinstance(o, tuple) else o
                        n = min(t.shape[1], src.shape[1])
                        t = t.clone(); t[:, :n] = src[:, :n]
                        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
                    hk = m.model.layers[L].self_attn.register_forward_hook(f)
                else:
                    src = A_src[L][i]
                    at = m.model.layers[L].self_attn
                    box = {}
                    def pre(mo, args, kwargs, box=box):
                        box["h"] = args[0] if args else kwargs.get("hidden_states")
                        return None
                    hpre = at.register_forward_pre_hook(pre, with_kwargs=True)
                    def f(mo, inp, o, src=src, at=at, box=box):
                        if not (isinstance(o, tuple) and len(o) > 1 and o[1] is not None):
                            return o
                        hid = box.get("h")
                        if hid is None: return o
                        B, T, _ = hid.shape
                        NH = at.config.num_attention_heads; NKV = at.config.num_key_value_heads
                        D = at.config.hidden_size // NH
                        v = at.v_proj(hid).view(B, T, NKV, D).transpose(1, 2)
                        v = v.repeat_interleave(NH // NKV, dim=1)
                        n = min(T, src.shape[-1])
                        A = o[1].clone(); A[..., :n, :n] = src[..., :n, :n]
                        ctx = torch.matmul(A.to(v.dtype), v).transpose(1, 2).reshape(B, T, -1)
                        return (at.o_proj(ctx),) + tuple(o[1:])
                    hk = at.register_forward_hook(f)
                dst_txt = s if a.direction == "induce" else h
                lgs.append(m(ids_of(dst_txt), use_cache=False, output_attentions=(kind == "pattern")
                             ).logits[0, -1].float())
                hk.remove()
                if kind == "pattern": hpre.remove()
            v = rmetric(torch.stack(lgs))
            rec[kind] = {"refusal": v, "delta": v - bh, "restore": (bh - v) / (bh - bs + 1e-9)}
            print(f"{L if kind=='pattern' else '':>4}{kind:>10}{v:>+12.3f}{v-bh:>+12.3f}"
                  f"{(bh-v)/(bh-bs+1e-9)*100:>9.1f}%", flush=True)
        out["layers"][str(L)] = rec
    p = os.path.join(HERE, "results", f"attn_patch_{a.direction}{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("\nsaved", p, flush=True)


if __name__ == "__main__":
    main()
