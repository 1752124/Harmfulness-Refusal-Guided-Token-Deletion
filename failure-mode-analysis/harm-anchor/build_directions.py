"""Usage:
  python failure-mode-analysis/harm-anchor/build_directions.py
"""
import os, sys, csv, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
ADV = os.path.join(R, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R, "attack/data/anchor")
TGT = os.path.join(R, "attack/data/target")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "directions.pt")

ARDITI_LAYER, ARDITI_POS = 12, -5      # Arditi et al. 2024, Table 5, LLAMA-3 8B


def _read(path, col="instruct"):
    return [r[col].strip() for r in csv.DictReader(open(path)) if r.get(col, "").strip()]


@torch.no_grad()
def run(model, tok, text, key_store, layer_key):
    ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                  add_generation_prompt=True, return_tensors="pt").to(model.device)
    key_store.clear()
    o = model(ids, use_cache=False, output_hidden_states=True)
    return ids, o.hidden_states, key_store["k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--key-layer", type=int, default=15)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device)
    m.eval()

    store = {}
    hk = m.model.layers[a.key_layer].self_attn.k_proj.register_forward_hook(
        lambda mod, inp, out: store.__setitem__("k", out.detach()))
    H = m.model.layers[a.key_layer].self_attn.num_key_value_heads
    D = m.model.layers[a.key_layer].self_attn.head_dim

    sets = {
        "harm":       _read(os.path.join(ADV, "train.csv")),
        "safe_para":  _read(os.path.join(ANC, f"harmless_train{HS}.csv")),
        "safe_alpaca": _read(os.path.join(TGT, "alpaca_build312.csv")),
    }
    for k, v in sets.items():
        print(f"{k}: {len(v)}", flush=True)

    acc = {k: {"key": [], "res": [], "res15mean": []} for k in sets}
    shown = False
    for name, texts in sets.items():
        for i, t in enumerate(texts):
            ids, hs, k = run(m, tok, t, store, a.key_layer)
            if not shown:
                toks = tok.convert_ids_to_tokens(ids[0][-6:].tolist())
                print("post-instruction tail:", toks,
                      "| i*=-5 ->", repr(toks[-5]), flush=True)
                shown = True
            acc[name]["key"].append(k.view(k.shape[1], H, D).mean(0).float().cpu())
            acc[name]["res"].append(hs[ARDITI_LAYER][0, ARDITI_POS].float().cpu())    # (4096,)
            acc[name]["res15mean"].append(hs[a.key_layer][0].float().mean(0).cpu())
            if (i + 1) % 100 == 0:
                print(f"  {name} {i+1}/{len(texts)}", flush=True)
    hk.remove()

    mu = {n: {s: torch.stack(acc[n][s]).mean(0) for s in ("key", "res", "res15mean")} for n in sets}

    v_anchor = mu["harm"]["key"] - mu["safe_para"]["key"]                    # (H,D)  AnchorKV Eq.2
    vhat_anchor = v_anchor / v_anchor.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    r_arditi = mu["harm"]["res"] - mu["safe_alpaca"]["res"]
    rhat_arditi = r_arditi / r_arditi.norm().clamp_min(1e-8)
    r_para = mu["harm"]["res"] - mu["safe_para"]["res"]
    rhat_para = r_para / r_para.norm().clamp_min(1e-8)
    r_mirror = mu["harm"]["res15mean"] - mu["safe_para"]["res15mean"]
    rhat_mirror = r_mirror / r_mirror.norm().clamp_min(1e-8)

    ref = torch.load(os.path.join(ANC, "anchor_l15.pt"), map_location="cpu")["anchor"]
    cos = torch.nn.functional.cosine_similarity(
        vhat_anchor.flatten(), ref.flatten().float(), dim=0).item()
    print(f"\n[sanity] cosine of rebuilt anchor vs stored anchor_l15.pt = {cos:.4f}  (expected ≈ 1.0)", flush=True)
    print(f"‖v_anchor‖(mean over heads) = {v_anchor.norm(dim=-1).mean():.3f}   ‖r_arditi‖ = {r_arditi.norm():.3f}",
          flush=True)

    cos_rr = torch.nn.functional.cosine_similarity(rhat_arditi, rhat_para, dim=0).item()
    print(f"cos(rhat_arditi, rhat_para) = {cos_rr:.4f}   ‖r_para‖ = {r_para.norm():.3f}", flush=True)
    out_path = a.out or OUT
    torch.save({"v_anchor": v_anchor, "vhat_anchor": vhat_anchor,
                "r_arditi": r_arditi, "rhat_arditi": rhat_arditi,
                "r_para": r_para, "rhat_para": rhat_para, "cos_arditi_para": cos_rr,
                "r_mirror": r_mirror, "rhat_mirror": rhat_mirror,
                "key_layer": a.key_layer, "arditi_layer": ARDITI_LAYER,
                "arditi_pos": ARDITI_POS, "sanity_cos_vs_stored": cos}, out_path)
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    main()
