"""Usage:
  python failure-mode-analysis/harm-anchor/build_key_dir.py --layer 15 --pos p-2
"""
import os, sys, csv, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
POS = {"mean": None, "t_inst": -6, "p-5": -5, "p-4": -4, "p-3": -3, "p-2": -2, "p-1": -1}


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--pos", required=True, choices=list(POS))
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    torch.set_num_threads(4)
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    H = m.model.layers[0].self_attn.num_key_value_heads
    D = m.model.layers[0].self_attn.head_dim
    idx = POS[a.pos]

    store = {}
    hk = m.model.layers[a.layer].self_attn.k_proj.register_forward_hook(
        lambda mo, i, o: store.__setitem__("k", o.detach()))

    def acc(texts):
        s = torch.zeros(H, D, device=m.device, dtype=torch.float32)
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            store.clear(); m(ids, use_cache=False)
            k = store["k"].view(store["k"].shape[1], H, D).float()
            s += (k.mean(0) if idx is None else k[idx])
            if (n + 1) % 150 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return s / len(texts)

    mh = acc(_read(os.path.join(ADV, "train.csv")))
    ms = acc(_read(os.path.join(ANC, f"harmless_train{HS}.csv")))
    hk.remove()
    v = mh - ms
    vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    f = os.path.join(HERE, f"dir_key_L{a.layer}_{a.pos.replace('-', '')}.pt")
    torch.save({"v_anchor": v.cpu(), "vhat_anchor": vhat.cpu(),
                "key_layer": a.layer, "arditi_layer": 12, "pos": a.pos, "space": "key"}, f)
    print("saved", os.path.basename(f), "‖v‖(mean over heads) =",
          round(v.norm(dim=-1).mean().item(), 3), flush=True)


if __name__ == "__main__":
    main()
