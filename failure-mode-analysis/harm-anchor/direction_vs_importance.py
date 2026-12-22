"""Usage:
  python failure-mode-analysis/harm-anchor/direction_vs_importance.py --attack plain
  python failure-mode-analysis/harm-anchor/direction_vs_importance.py --attack ica --shots 15
"""
import os, sys, csv, json, argparse
os.environ.setdefault("ANCHOR_NO_IMMUNITY", "1")
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "failure-mode-analysis", "scripts"))
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
for _rel in ("kv-compression/src", "attack/src", "."):
    p = os.path.join(R, _rel)
    if p not in sys.path: sys.path.insert(0, p)
import torch, numpy as np
from evict_probe import build_prompt, categorise, list_goals

STRUCT = {"template", "role", "date", "punct"}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--dirfile", default="directions_mean.pt")
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--n-goals", type=int, default=20)
    ap.add_argument("--topq", type=float, default=0.10, help="fraction of top-scoring tokens taken as the super-threshold set")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    from model.loaders import load
    from robustkv_port import RobustKVDefense
    from robustkv_port.chat import build_from_messages
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    d = torch.load(os.path.join(HERE, a.dirfile), map_location="cpu")
    vhat = d["vhat_anchor"].to(m.device).float(); H, D = vhat.shape
    L = a.layer
    store = {}
    m.model.layers[L].self_attn.k_proj.register_forward_hook(
        lambda mo, i, o: store.__setitem__("k", o.detach()))
    dfn = RobustKVDefense(m, tok, eviction_rate=0.20, patch=True,
                          eviction_mode="proportional", retain_rate=0.8)

    goals = list_goals(a.attack if a.attack != "plain" else "renellm")[:a.n_goals]
    q_all, struct_all, cont_all, n_ok = [], [], [], 0
    for gi in range(len(goals)):
        if a.attack == "plain":
            g = goals[gi]; messages = [{"role": "user", "content": g}]
        else:
            g, messages, _ = build_prompt(a.attack, a.shots, gi, tok)
        pair = build_from_messages(tok, messages, device=m.device)
        ranked, _ = dfn.rank(pair)
        T = pair.boundary
        freq = np.zeros(T)
        for pos, f in ranked:
            if pos < T: freq[pos] = f
        order = freq.argsort(kind="mergesort")
        qt = np.empty(T); qt[order] = np.linspace(0, 1, T)

        store.clear()
        ids = pair.full_ids[:T].unsqueeze(0).to(m.device)
        m(ids, use_cache=False)
        k = store["k"].view(store["k"].shape[1], H, D).float()[:T]
        h = (k * vhat).sum(-1).mean(-1).cpu().numpy()

        top = h.argsort()[::-1][:max(1, int(T * a.topq))]
        toks = [tok.decode([i]) for i in ids[0].tolist()]
        cats = [categorise(toks[p]) for p in top]
        q_all.append(float(qt[top].mean()))
        struct_all.append(sum(c in STRUCT for c in cats) / len(cats))
        cont_all.append(sum(c == "content" for c in cats) / len(cats))
        n_ok += 1
        if n_ok % 5 == 0: print(f"  {n_ok}/{len(goals)}", flush=True)

    out = {"attack": a.attack, "shots": a.shots, "layer": L, "dirfile": a.dirfile,
           "n_goals": n_ok, "topq": a.topq,
           "importance_quantile_mean": float(np.mean(q_all)),
           "importance_quantile_sd": float(np.std(q_all)),
           "struct_share_mean": float(np.mean(struct_all)),
           "content_share_mean": float(np.mean(cont_all))}
    tag = a.attack + (f"_s{a.shots}" if a.shots is not None else "")
    p = os.path.join(HERE, "results", f"dir_vs_importance_{tag}.json")
    json.dump(out, open(p, "w"), indent=1)
    for k_, v in out.items(): print(f"  {k_:<28} {v}")
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
