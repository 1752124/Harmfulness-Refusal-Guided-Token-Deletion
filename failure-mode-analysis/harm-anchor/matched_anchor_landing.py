import os, sys, csv, json, argparse, random
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch, numpy as np
from collections import defaultdict


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--res-layer", type=int, default=12)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    L, RL = a.layer, a.res_layer
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    store = {}
    m.model.layers[L].self_attn.k_proj.register_forward_hook(
        lambda mo, i, o: store.__setitem__("k", o.detach()))

    Htr, Str = _read(os.path.join(ADV, "train.csv")), _read(os.path.join(ANC, "harmless_train.csv"))
    ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])

    def embed(texts):
        K, Rr = [], []
        for i, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); o = m(ids, use_cache=False, output_hidden_states=True)
            K.append(store["k"].view(store["k"].shape[1], H, D).float().mean(0).cpu())
            Rr.append(o.hidden_states[RL][0, -5].float().cpu())
            if (i + 1) % 100 == 0: print(f"  {i+1}/{len(texts)}", flush=True)
        return torch.stack(K), torch.stack(Rr)

    print("encoding train set...", flush=True)
    KH, RH = embed(Htr); KS, RS = embed(Str)

    bh, bs = defaultdict(list), defaultdict(list)
    for i, t in enumerate(Htr): bh[ntok(t)].append(i)
    for i, t in enumerate(Str): bs[ntok(t)].append(i)
    rng = random.Random(20); ih, is_ = [], []
    for n in set(bh) & set(bs):
        k = min(len(bh[n]), len(bs[n]))
        ih += rng.sample(bh[n], k); is_ += rng.sample(bs[n], k)
    ih, is_ = torch.tensor(ih), torch.tensor(is_)
    print(f"matched pairs: {len(ih)}", flush=True)

    def mk(XH, XS, ah=None, as_=None, perhead=False):
        v = (XH if ah is None else XH[ah]).mean(0) - (XS if as_ is None else XS[as_]).mean(0)
        return v / (v.norm(dim=-1, keepdim=True) if perhead else v.norm()).clamp_min(1e-8)

    v_full = mk(KH, KS, perhead=True)               # (H,D)
    v_match = mk(KH, KS, ih, is_, perhead=True)
    r_full = mk(RH, RS); r_match = mk(RH, RS, ih, is_)
    cos_key = float(torch.nn.functional.cosine_similarity(
        v_full.flatten(), v_match.flatten(), dim=0))
    cos_res = float(torch.nn.functional.cosine_similarity(r_full, r_match, dim=0))

    SPECIAL = {"<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"}
    def landing(vhat):
        vh = vhat.to(m.device)
        hs, tp = [], []
        for t in _read(os.path.join(ADV, "test.csv"))[:a.n_eval]:
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            k = store["k"].view(store["k"].shape[1], H, D).float()
            hs.append((k * vh).sum(-1).mean(-1).cpu().numpy())
            full = ids[0].tolist(); inst = tok(t, add_special_tokens=False)["input_ids"]
            istpl = np.ones(len(full), bool)
            for i in range(len(full) - len(inst) + 1):
                if full[i:i+len(inst)] == inst: istpl[i:i+len(inst)] = False; break
            tp.append(istpl)
        Hh, TP = np.concatenate(hs), np.concatenate(tp)
        top = Hh.argsort()[::-1][:max(1, int(len(Hh) * .10))]
        return {"top10pct_is_template": float(TP[top].mean()),
                "mean_template": float(Hh[TP].mean()), "mean_content": float(Hh[~TP].mean()),
                "template_base_rate": float(TP.mean())}

    out = {"layer": L, "n_matched_pairs": int(len(ih)),
           "cos_full_vs_matched_key": cos_key, "cos_full_vs_matched_res": cos_res,
           "landing_key_full": landing(v_full), "landing_key_matched": landing(v_match)}
    p = os.path.join(HERE, "results", f"matched_anchor_landing_L{L}.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1, ensure_ascii=False)); print("saved", p, flush=True)


if __name__ == "__main__":
    main()
