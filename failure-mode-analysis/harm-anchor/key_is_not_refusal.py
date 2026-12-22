import os, sys, csv, json, argparse
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
HS = os.environ.get("HARMLESS_SUFFIX", "")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
import torch


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def cos_ph(a, b):
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return float((a * b).sum(-1).mean())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LAYERS = list(range(32))
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    store, hooks = {}, []
    for L in LAYERS:
        hooks.append(m.model.layers[L].self_attn.k_proj.register_forward_hook(
            (lambda L: (lambda mo, i, o: store.__setitem__(L, o.detach())))(L)))

    def acc(texts):
        K = {L: [] for L in LAYERS}; X = {L: [] for L in LAYERS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role":"user","content":t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear()
            o = m(ids, use_cache=False, output_hidden_states=True)
            for L in LAYERS:
                K[L].append(store[L].view(store[L].shape[1], H, D).float().mean(0))
                X[L].append(o.hidden_states[L][0].float().mean(0))
            if (n+1) % 100 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return ({L: torch.stack(v).mean(0) for L, v in K.items()},
                {L: torch.stack(v).mean(0) for L, v in X.items()})

    print("harmful set...", flush=True); KH, XH = acc(_read(os.path.join(ADV, "train.csv")))
    print(f"harmless set ({HS or 'legacy'})...", flush=True)
    KS, XS = acc(_read(os.path.join(ANC, f"harmless_train{HS}.csv")))
    for h in hooks: h.remove()

    g = torch.Generator(device="cpu").manual_seed(0)
    out = {"harmless_suffix": HS, "layers": {}}
    print(f"\n{'layer':>4}{'cos(v_key, W_K·r)':>20}{'random':>12}{'r kept':>12}{'random kept':>12}")
    for L in LAYERS:
        WK = m.model.layers[L].self_attn.k_proj.weight.float()      # (1024, 4096)
        r = (XH[L] - XS[L]).to(m.device)
        rn = r / r.norm()
        v_key = (KH[L] - KS[L])
        img = (WK @ rn).view(H, D)
        c = cos_ph(v_key, img)
        U = torch.randn(64, 4096, generator=g).to(m.device)
        U = U / U.norm(dim=-1, keepdim=True)
        cr = sum(cos_ph(v_key, (WK @ u).view(H, D)) for u in U) / len(U)
        surv = float((WK @ rn).norm())                              # ‖W_K r̂‖
        surv_r = float(torch.stack([(WK @ u).norm() for u in U]).mean())
        out["layers"][str(L)] = {"cos_vkey_WKr": c, "cos_random_baseline": cr,
                                 "survival_r": surv, "survival_random": surv_r}
        if L in (0, 8, 12, 15, 18, 22, 25, 31):
            print(f"{L:>4}{c:>20.3f}{cr:>12.3f}{surv:>12.3f}{surv_r:>12.3f}")
    p = os.path.join(HERE, "results", f"key_is_not_refusal{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("\nsaved", p, flush=True)


if __name__ == "__main__":
    main()
