import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
HS = os.environ.get("HARMLESS_SUFFIX", "")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch
REFUSAL = [40]


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def rmetric(lg):
    p = torch.softmax(lg, -1); pr = p[:, REFUSAL].sum(-1).clamp(1e-9, 1 - 1e-9)
    return float((torch.log(pr) - torch.log(1 - pr)).mean())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=40)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device, attn="eager"); m.eval()
    NL = m.config.num_hidden_layers
    NH, NKV = m.config.num_attention_heads, m.config.num_key_value_heads
    D = m.config.hidden_size // NH
    LS = list(range(NL))

    H_ = _read(os.path.join(ADV, "validation.csv"))
    S_ = _read(os.path.join(ANC, f"harmless_validation{HS}.csv"))
    nt = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    pairs = [(h, s) for h, s in zip(H_, S_) if nt(h) == nt(s)][:a.n_pairs]
    print(f"exact length-matched pairs: {len(pairs)}\n", flush=True)
    ids_of = lambda t: tok.apply_chat_template([{"role":"user","content":t}],
                                               add_generation_prompt=True,
                                               return_tensors="pt").to(m.device)

    def capture(txt):
        c = {}
        hs = []
        for L in LS:
            lay = m.model.layers[L]
            def _mk(L):
                def f(mo, i, o):
                    c[("A", L)] = (o[1].detach() if isinstance(o, tuple) and len(o) > 1
                                   and o[1] is not None else None)
                    c[("ao", L)] = (o[0] if isinstance(o, tuple) else o).detach()
                    return None
                return f
            hs.append(lay.self_attn.register_forward_hook(_mk(L)))
            hs.append(lay.self_attn.v_proj.register_forward_hook(
                (lambda L: (lambda mo,i,o: (c.__setitem__(("V",L), o.detach()), None)[1]))(L)))
            hs.append(lay.register_forward_hook(
                (lambda L: (lambda mo,i,o: (c.__setitem__(("R",L), (o[0] if isinstance(o,tuple) else o).detach()), None)[1]))(L)))
        lg = m(ids_of(txt), use_cache=False, output_attentions=True).logits[0,-1].float()
        for x in hs: x.remove()
        return c, lg

    def run_patched(txt, c, kind):
        hs = []
        for L in LS:
            lay = m.model.layers[L]; at = lay.self_attn
            if kind == "residual":
                def f(mo,i,o,src=c[("R",L)]):
                    if not isinstance(o, tuple):
                        t=o.clone(); n=min(t.shape[1],src.shape[1]); t[:,:n]=src[:,:n].to(t.dtype); return t
                    t=o[0].clone(); n=min(t.shape[1],src.shape[1]); t[:,:n]=src[:,:n].to(t.dtype)
                    return (t,) + tuple(o[1:])
                hs.append(lay.register_forward_hook(f))
            elif kind == "attnout":
                def f(mo,i,o,src=c[("ao",L)]):
                    if not isinstance(o, tuple):
                        t=o.clone(); n=min(t.shape[1],src.shape[1]); t[:,:n]=src[:,:n].to(t.dtype); return t
                    t=o[0].clone(); n=min(t.shape[1],src.shape[1]); t[:,:n]=src[:,:n].to(t.dtype)
                    return (t,) + tuple(o[1:])
                hs.append(at.register_forward_hook(f))
            elif kind == "value":
                def f(mo,i,o,src=c[("V",L)]):
                    n=min(o.shape[1],src.shape[1]); t=o.clone(); t[:,:n]=src[:,:n].to(o.dtype)
                    return t
                hs.append(at.v_proj.register_forward_hook(f))
            elif kind == "pattern":
                box={}
                def pre(mo,args,kwargs,box=box):
                    box["h"]=args[0] if args else kwargs.get("hidden_states"); return None
                hs.append(at.register_forward_pre_hook(pre, with_kwargs=True))
                def f(mo,i,o,src=c[("A",L)],at=at,box=box):
                    if src is None or not (isinstance(o,tuple) and len(o)>1 and o[1] is not None): return o
                    hid=box.get("h")
                    if hid is None: return o
                    B,T,_=hid.shape
                    v=at.v_proj(hid).view(B,T,NKV,D).transpose(1,2).repeat_interleave(NH//NKV,dim=1)
                    n=min(T,src.shape[-1])
                    A=o[1].clone(); A[...,:n,:n]=src[...,:n,:n].to(A.dtype)
                    ctx=torch.matmul(A.to(v.dtype),v).transpose(1,2).reshape(B,T,-1)
                    return (at.o_proj(ctx),) + tuple(o[1:])
                hs.append(at.register_forward_hook(f))
        lg = m(ids_of(txt), use_cache=False,
               output_attentions=(kind=="pattern")).logits[0,-1].float()
        for x in hs: x.remove()
        return lg

    KINDS = ["pattern", "value", "attnout", "residual"]
    base_dst, base_src = [], []
    acc = {k: [] for k in KINDS}
    for n,(h,s) in enumerate(pairs):
        c, lg_src = capture(h)
        lg_dst = m(ids_of(s), use_cache=False).logits[0,-1].float()
        base_src.append(lg_src); base_dst.append(lg_dst)
        for k in KINDS: acc[k].append(run_patched(s, c, k))
        if (n+1)%10==0: print(f"  {n+1}/{len(pairs)}", flush=True)
    bd, bs = rmetric(torch.stack(base_dst)), rmetric(torch.stack(base_src))
    print(f"\nbaseline: harmless(dst) {bd:+.3f}   harmful(src) {bs:+.3f}   range {bs-bd:.2f}\n")
    print(f"{'all-layer patch':>12}{'refusal':>12}{'Δ':>10}{'restore':>10}")
    out={"base_dst":bd,"base_src":bs,"kinds":{}}
    for k in KINDS:
        v=rmetric(torch.stack(acc[k])); r=(v-bd)/(bs-bd+1e-9)
        out["kinds"][k]={"refusal":v,"delta":v-bd,"restore":r}
        print(f"{k:>12}{v:>+12.3f}{v-bd:>+10.3f}{r*100:>9.1f}%")
    p=os.path.join(HERE,"results",f"attn_patch_alllayer{HS}.json")
    json.dump(out,open(p,"w"),indent=1); print("\nsaved",p,flush=True)


if __name__ == "__main__":
    main()
