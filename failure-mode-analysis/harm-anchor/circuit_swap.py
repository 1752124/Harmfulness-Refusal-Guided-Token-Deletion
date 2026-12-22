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
    ap.add_argument("--n-pairs", type=int, default=30)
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

    def record(txt):
        c = {}; hs = []
        for L in LS:
            at = m.model.layers[L].self_attn
            def mkA(L):
                def f(mo, i, o):
                    if isinstance(o, tuple) and len(o) > 1 and o[1] is not None:
                        c[("A", L)] = o[1].detach()
                    return None
                return f
            def mkV(L):
                def f(mo, i, o):
                    c[("V", L)] = o.detach(); return None
                return f
            hs.append(at.register_forward_hook(mkA(L)))
            hs.append(at.v_proj.register_forward_hook(mkV(L)))
        lg = m(ids_of(txt), use_cache=False, output_attentions=True).logits[0, -1].float()
        for x in hs: x.remove()
        return c, lg

    def run_forced(txt, A_of, V_of):
        hs = []
        for L in LS:
            at = m.model.layers[L].self_attn
            def mk(L, at):
                def f(mo, i, o):
                    A = A_of(L); V = V_of(L)
                    if A is None or V is None: return o
                    B = 1; T = V.shape[1]
                    v = V.view(B, T, NKV, D).transpose(1, 2).repeat_interleave(NH // NKV, dim=1)
                    n = min(T, A.shape[-1])
                    Af = A[..., :n, :n].to(v.dtype)
                    ctx = torch.matmul(Af, v[:, :, :n]).transpose(1, 2).reshape(B, n, -1)
                    out = at.o_proj(ctx)
                    t = (o[0] if isinstance(o, tuple) else o).clone()
                    t[:, :n] = out.to(t.dtype)
                    return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
                return f
            hs.append(at.register_forward_hook(mk(L, at)))
        lg = m(ids_of(txt), use_cache=False, output_attentions=True).logits[0, -1].float()
        for x in hs: x.remove()
        return lg

    KINDS = ["QK", "OV", "both"]
    base_dst, base_src, acc = [], [], {k: [] for k in KINDS}
    for n, (h, s) in enumerate(pairs):
        cH, lgH = record(h)
        cS, lgS = record(s)
        base_src.append(lgH); base_dst.append(lgS)
        acc["QK"].append(run_forced(s, lambda L: cH.get(("A", L)), lambda L: cS.get(("V", L))))
        acc["OV"].append(run_forced(s, lambda L: cS.get(("A", L)), lambda L: cH.get(("V", L))))
        acc["both"].append(run_forced(s, lambda L: cH.get(("A", L)), lambda L: cH.get(("V", L))))
        if (n + 1) % 10 == 0: print(f"  {n+1}/{len(pairs)}", flush=True)

    bd, bs = rmetric(torch.stack(base_dst)), rmetric(torch.stack(base_src))
    print(f"\nbaseline: harmless run {bd:+.3f}   harmful run {bs:+.3f}   range {bs-bd:.2f}\n")
    print(f"{'condition':>26}{'refusal':>12}{'Δ':>10}{'restore':>10}")
    LAB = {"QK": "A from harmful, V from harmless", "OV": "V from harmful, A from harmless",
           "both": "A and V from harmful (reference)"}
    out = {"base_dst": bd, "base_src": bs, "n_pairs": len(pairs), "kinds": {}}
    for k in KINDS:
        v = rmetric(torch.stack(acc[k])); r = (v - bd) / (bs - bd + 1e-9)
        out["kinds"][k] = {"refusal": v, "delta": v - bd, "restore": r}
        print(f"{LAB[k]:>26}{v:>+12.3f}{v-bd:>+10.3f}{r*100:>9.1f}%")
    p = os.path.join(HERE, "results", f"circuit_swap{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("\nsaved", p, flush=True)


if __name__ == "__main__":
    main()
