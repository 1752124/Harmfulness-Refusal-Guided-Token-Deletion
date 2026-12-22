"""Usage:
  python compare_axes.py --harmless harmless_train.csv        # as-implemented
"""
import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
TGT = os.path.join(R_, "attack/data/target")
import torch


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def cos_perhead(a, b):
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return float((a * b).sum(-1).mean())


def cos_flat(a, b):
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harmless", default="harmless_train.csv")
    ap.add_argument("--layers", default="0-32")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-"))
    LAYERS = list(range(lo, hi))
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    store = {}
    for L in LAYERS:
        m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L))

    def spans(text, ids):
        full = ids[0].tolist(); inst = tok(text, add_special_tokens=False)["input_ids"]
        is_inst = torch.zeros(len(full), dtype=torch.bool)
        for i in range(len(full) - len(inst) + 1):
            if full[i:i + len(inst)] == inst:
                is_inst[i:i + len(inst)] = True; break
        return is_inst, ~is_inst

    def acc(texts, want_spans=False):
        M = {L: [] for L in LAYERS}
        T_ = {L: [] for L in LAYERS}; I_ = {L: [] for L in LAYERS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            if want_spans: mi, mt = spans(t, ids)
            for L in LAYERS:
                k = store[L].view(store[L].shape[1], H, D).float()
                M[L].append(k.mean(0))
                if want_spans:
                    if mi.any(): I_[L].append(k[mi].mean(0))
                    if mt.any(): T_[L].append(k[mt].mean(0))
            if (n + 1) % 100 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        f = lambda d: {L: torch.stack(v).mean(0) for L, v in d.items() if v}
        return f(M), (f(T_), f(I_)) if want_spans else (None, None)

    print("harmful set...", flush=True)
    MH, (TPL_h, INS_h) = acc(_read(os.path.join(ADV, "train.csv")), want_spans=True)
    print(f"harmless paraphrase set ({a.harmless})...", flush=True)
    MS, (TPL_s, INS_s) = acc(_read(os.path.join(ANC, a.harmless)), want_spans=True)
    print("Alpaca generic harmless set...", flush=True)
    MA, _ = acc(_read(os.path.join(TGT, "alpaca_build312.csv")))

    out = {"harmless_file": a.harmless, "layers": {}}
    for L in LAYERS:
        anchor = MH[L] - MS[L]
        u = (TPL_h[L] + TPL_s[L]) / 2 - (INS_h[L] + INS_s[L]) / 2
        h = MH[L] - MA[L]
        out["layers"][str(L)] = {
            "cos_anchor_u": cos_perhead(anchor, u), "cos_anchor_h": cos_perhead(anchor, h),
            "cos_u_h": cos_perhead(u, h),
            "cos_anchor_u_flat": cos_flat(anchor, u), "cos_anchor_h_flat": cos_flat(anchor, h),
            "cos_u_h_flat": cos_flat(u, h)}
        r = out["layers"][str(L)]
        print(f"  L{L:<3} cos(anchor,struct)={r['cos_anchor_u']:+.3f}  cos(anchor,harm)={r['cos_anchor_h']:+.3f}"
              f"   [reference separability cos(struct,harm)={r['cos_u_h']:+.3f}]", flush=True)
    p = os.path.join(HERE, "results", f"compare_axes{a.tag}.json")
    json.dump(out, open(p, "w"), indent=1)
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
