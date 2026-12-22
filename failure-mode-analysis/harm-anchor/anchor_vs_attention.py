"""Usage:
  python failure-mode-analysis/harm-anchor/anchor_vs_attention.py --layer 18
"""
import os, sys, csv, json, argparse, torch
import numpy as np
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")


def spearman(x, y):
    def rank(v):
        o = np.argsort(v, kind="mergesort"); r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
        sv = v[o]; i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
            if j > i: r[o[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry)))


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


def content_span(full, inst):
    n, m = len(full), len(inst)
    for i in range(n - m + 1):
        if full[i:i + m] == inst:
            return i, i + m
    return None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--dirfile", default="directions_mean.pt")
    ap.add_argument("--resdir", default="dir_res_L7_p5.pt")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device, attn="eager"); m.eval()
    L = a.layer
    d = torch.load(os.path.join(HERE, a.dirfile), map_location="cpu")
    vhat = d["vhat_anchor"].to(m.device).float()               # (H,D)
    rd = torch.load(os.path.join(HERE, a.resdir), map_location="cpu")
    rhat = rd["rhat"].to(m.device).float(); RL = rd["layer"]
    H, D = vhat.shape

    store = {}
    hk = m.model.layers[L].self_attn.k_proj.register_forward_hook(
        lambda mo, i, o: store.__setitem__("k", o.detach()))

    hs_all, att_all, knorm_all, res_all, istpl_all, per_prompt = [], [], [], [], [], []
    texts = _read(os.path.join(ADV, "test.csv"))[:a.n]
    for i, t in enumerate(texts):
        ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        store.clear()
        o = m(ids, use_cache=False, output_attentions=True, output_hidden_states=True)
        k = store["k"].view(store["k"].shape[1], H, D).float()          # (T,H,D)
        h = (k * vhat).sum(-1).mean(-1)
        knorm = k.norm(dim=-1).mean(-1)                                  # (T,)
        A = o.attentions[L][0].float()                                   # (heads,T,T)
        T_ = A.shape[-1]
        nq = torch.arange(T_, 0, -1, device=A.device).float()
        att = A.sum(1).mean(0) / nq
        rscore = (o.hidden_states[RL][0].float() @ rhat)
        full = ids[0].tolist(); inst = tok(t, add_special_tokens=False)["input_ids"]
        sp = content_span(full, inst)
        istpl = torch.ones(len(full), dtype=torch.bool)
        if sp: istpl[sp[0]:sp[1]] = False
        hs_all.append(h.cpu()); att_all.append(att.cpu()); knorm_all.append(knorm.cpu())
        res_all.append(rscore.cpu()); istpl_all.append(istpl)
        per_prompt.append((spearman(h.cpu().numpy(), att.cpu().numpy()),
                           spearman(h.cpu().numpy(), knorm.cpu().numpy()),
                           spearman(rscore.cpu().numpy(), att.cpu().numpy())))
        if (i + 1) % 25 == 0: print(f"  {i+1}/{len(texts)}", flush=True)
    hk.remove()

    H_ = torch.cat(hs_all).numpy(); AT = torch.cat(att_all).numpy()
    KN = torch.cat(knorm_all).numpy(); RS = torch.cat(res_all).numpy()
    TP = torch.cat(istpl_all).numpy()

    def top_frac(score, q=0.10):
        k = max(1, int(len(score) * q))
        idx = score.argsort()[::-1][:k]
        return float(TP[idx].mean())

    out = {
        "layer": L, "n_prompts": len(texts), "n_tokens": int(len(H_)),
        "template_token_frac": float(TP.mean()),
        "spearman_anchor_vs_attention_pooled": spearman(H_, AT),
        "spearman_anchor_vs_attention_perprompt_mean": float(np.mean([p[0] for p in per_prompt])),
        "spearman_anchor_vs_attention_perprompt_sd": float(np.std([p[0] for p in per_prompt])),
        "spearman_anchor_vs_keynorm_perprompt_mean": float(np.mean([p[1] for p in per_prompt])),
        "spearman_residual_vs_attention_perprompt_mean": float(np.mean([p[2] for p in per_prompt])),
        "spearman_anchor_vs_keynorm": spearman(H_, KN),
        "spearman_residual_vs_attention": spearman(RS, AT),
        "top10pct_anchor_is_template": top_frac(H_),
        "top10pct_residual_is_template": top_frac(RS),
        "top10pct_attention_is_template": top_frac(AT),
        "mean_anchor_template": float(H_[TP].mean()), "mean_anchor_content": float(H_[~TP].mean()),
        "mean_residual_template": float(RS[TP].mean()), "mean_residual_content": float(RS[~TP].mean()),
    }
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, f"anchor_vs_attention_L{L}.json")
    json.dump(out, open(p, "w"), indent=1)
    for k_, v in out.items(): print(f"  {k_:<34} {v}")
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
