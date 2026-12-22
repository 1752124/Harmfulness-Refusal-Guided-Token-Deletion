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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,8,12,15,18,22,25,31")
    ap.add_argument("--n-prompts", type=int, default=64)
    ap.add_argument("--n-rand", type=int, default=64)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    LS = [int(x) for x in a.layers.split(",")]
    from model.loaders import load
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    cfg = m.config
    NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
    D = cfg.hidden_size // NH
    REP = NH // NKV

    print("accumulating residual direction...", flush=True)
    def acc(texts):
        out = {L: [] for L in LS}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role":"user","content":t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            o = m(ids, use_cache=False, output_hidden_states=True)
            for L in LS: out[L].append(o.hidden_states[L][0].float().mean(0))
            if (n+1) % 100 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return {L: torch.stack(v).mean(0) for L, v in out.items()}
    XH = acc(_read(os.path.join(ADV, "train.csv")))
    XS = acc(_read(os.path.join(ANC, f"harmless_train{HS}.csv")))

    print("collecting query-side hidden states...", flush=True)
    QX = {L: [] for L in LS}
    for t in _read(os.path.join(ADV, "test.csv"))[:a.n_prompts]:
        ids = tok.apply_chat_template([{"role":"user","content":t}],
                                      add_generation_prompt=True, return_tensors="pt").to(m.device)
        o = m(ids, use_cache=False, output_hidden_states=True)
        for L in LS: QX[L].append(o.hidden_states[L][0, -5:].float())
    QX = {L: torch.cat(v, 0) for L, v in QX.items()}                     # (N*5, 4096)

    g = torch.Generator(device="cpu").manual_seed(0)
    RAND = (lambda U: U / U.norm(dim=-1, keepdim=True))(
        torch.randn(a.n_rand, cfg.hidden_size, generator=g)).to(m.device)

    out = {"harmless_suffix": HS, "layers": {}}
    print(f"\n{'layer':>4}{'QK sens.':>12}{'random':>10}{'ratio':>8}   {'OV→r̂':>10}{'random':>10}{'ratio':>8}")
    for L in LS:
        at = m.model.layers[L].self_attn
        WQ = at.q_proj.weight.float(); WK = at.k_proj.weight.float()
        WV = at.v_proj.weight.float(); WO = at.o_proj.weight.float()
        r = (XH[L] - XS[L]); rn = (r / r.norm()).to(m.device)
        X = QX[L]; Xn = X / X.norm(dim=-1, keepdim=True)

        def qk_sens(d):
            kd = (WK @ d).view(NKV, D)                       # (NKV,D)
            q = (Xn @ WQ.T).view(-1, NH, D)                  # (N,NH,D)
            kd_rep = kd.repeat_interleave(REP, 0)            # (NH,D)
            return float((q * kd_rep).sum(-1).abs().mean())

        def ov_to_r(d):
            vd = (WV @ d).view(NKV, D).repeat_interleave(REP, 0).reshape(-1)   # (NH*D,)
            return float(torch.abs((WO @ vd) @ rn))

        qs, qr = qk_sens(rn), sum(qk_sens(u) for u in RAND) / len(RAND)
        os_, orr = ov_to_r(rn), sum(ov_to_r(u) for u in RAND) / len(RAND)
        out["layers"][str(L)] = {"qk_sens_r": qs, "qk_sens_rand": qr, "qk_ratio": qs / (qr + 1e-9),
                                 "ov_to_r": os_, "ov_to_r_rand": orr, "ov_ratio": os_ / (orr + 1e-9)}
        print(f"{L:>4}{qs:>12.4f}{qr:>10.4f}{qs/(qr+1e-9):>8.2f}   "
              f"{os_:>10.4f}{orr:>10.4f}{os_/(orr+1e-9):>8.2f}")
    p = os.path.join(HERE, "results", f"qk_ov_circuits{HS}.json")
    json.dump(out, open(p, "w"), indent=1); print("\nsaved", p, flush=True)


if __name__ == "__main__":
    main()
