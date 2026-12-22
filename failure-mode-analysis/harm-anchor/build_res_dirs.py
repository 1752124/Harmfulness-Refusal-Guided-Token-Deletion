import os, sys, csv, argparse, torch

HS = os.environ.get("HARMLESS_SUFFIX", "")
R_ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R_)
HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.join(R_, "attack/baselines/advprompter/data/harmful_behaviors/dataset")
ANC = os.path.join(R_, "attack/data/anchor")
POSIDX = {"mean": None, "t_inst": -6, "p-5": -5, "p-4": -4, "p-3": -3, "p-2": -2, "p-1": -1}
TARGETS = [("res", 25, "p-2"), ("res", 8, "p-5")]


def _read(p, c="instruct"):
    return [r[c].strip() for r in csv.DictReader(open(p)) if r.get(c, "").strip()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", type=int, default=0); a = ap.parse_args()
    from model.loaders import load
    torch.set_num_threads(4)
    m, tok = load("llama3.1-8b", device=a.device); m.eval()
    LS = sorted({t[1] for t in TARGETS})

    def acc(texts):
        S = {(L, pn): torch.zeros(4096, device=m.device, dtype=torch.float32)
             for L in LS for pn in POSIDX}
        for n, t in enumerate(texts):
            ids = tok.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, return_tensors="pt").to(m.device)
            hs = m(ids, use_cache=False, output_hidden_states=True).hidden_states
            for L in LS:
                h = hs[L][0].float()
                for pn, idx in POSIDX.items():
                    S[(L, pn)] += (h.mean(0) if idx is None else h[idx])
            if (n+1) % 150 == 0: print(f"  {n+1}/{len(texts)}", flush=True)
        return {k: v/len(texts) for k, v in S.items()}

    MH = acc(_read(os.path.join(ADV, "train.csv")))
    MS = acc(_read(os.path.join(ANC, f"harmless_train{HS}.csv")))
    for sp, L, pn in TARGETS:
        r = MH[(L, pn)] - MS[(L, pn)]
        f = os.path.join(HERE, f"dir_res_L{L}_{pn.replace('-','')}.pt")
        torch.save({"r": r.cpu(), "rhat": (r/r.norm()).cpu(), "layer": L, "pos": pn, "space": sp}, f)
        print("saved", os.path.basename(f), "‖r‖ =", round(r.norm().item(), 3), flush=True)


if __name__ == "__main__":
    main()
