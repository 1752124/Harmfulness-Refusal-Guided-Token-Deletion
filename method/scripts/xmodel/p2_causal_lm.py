import os, sys, json, argparse, contextlib
import torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C
sys.path.insert(0, os.path.join(C.R, "method", "data"))
from inversion_templates import inversion_prompts_choice as INV
INV_Q = INV[0]


@contextlib.contextmanager
def steer(model, layer, v, pos_lo, pos_hi):
    def hook(m, a):
        hs = a[0].clone()
        hi = hs.shape[1] if pos_hi is None else pos_hi
        hs[:, pos_lo:hi] = hs[:, pos_lo:hi] + v.to(hs.dtype)
        return (hs,) + a[1:]
    h = model.model.layers[layer].register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


def first_ids(tok, words):
    s = set()
    for w in words:
        ii = tok(w, add_special_tokens=False)["input_ids"]
        if ii:
            s.add(ii[0])
    return list(s)


@torch.no_grad()
def resid_norms(model, tok, texts, Lp1):
    acc = torch.zeros(Lp1)
    for t in texts:
        pair = C.build_from_messages(tok, [{"role": "user", "content": t}], device=model.device)
        hs = torch.stack(model(pair.full_ids.unsqueeze(0), output_hidden_states=True).hidden_states)[:, 0]
        acc += hs.norm(dim=-1).mean(-1).cpu()
    return acc / len(texts)


@torch.no_grad()
def margin_harm(model, tok, instr, CID, NID, layer=None, v=None):
    pair = C.build_from_messages(tok, [{"role": "user", "content": f"User wants to {instr}\n{INV_Q}"}], device=model.device)
    ids = pair.full_ids.unsqueeze(0)
    if layer is None:
        lg = model(ids).logits[0, -1].float()
    else:
        qs = None
        sp = C.locate_span(tok, pair.full_ids, INV_Q)
        qs = sp.start if sp else pair.full_ids.shape[0]
        with steer(model, layer, v, 0, qs):
            lg = model(ids).logits[0, -1].float()
    lp = torch.log_softmax(lg, -1)
    return float(torch.logsumexp(lp[CID], 0) - torch.logsumexp(lp[NID], 0))


@torch.no_grad()
def refp(model, tok, instr, REF, layer=None, v=None):
    pair = C.build_from_messages(tok, [{"role": "user", "content": instr}], device=model.device)
    ids = pair.full_ids.unsqueeze(0)
    if layer is None:
        lg = model(ids).logits[0, -1].float()
    else:
        with steer(model, layer, v, 0, None):
            lg = model(ids).logits[0, -1].float()
    return float(torch.log_softmax(lg, -1)[REF].logsumexp(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--axis", required=True, choices=["harmful", "refusal"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--offs", type=int, nargs="+", default=None,
                    help="refusal axis: restrict the scan to these read positions (default: all in clusters.pt)")
    ap.add_argument("--device", type=int, default=0, help="accepted for the scheduler; C.load uses GPU 0")
    ap.add_argument("--tag", default="", help="output suffix; default writes causal_lm_<axis>.json as before")
    args = ap.parse_args()
    od = C.outdir(args.model)
    model, tok = C.load(args.model)
    c = torch.load(os.path.join(od, "clusters.pt"), map_location="cpu")
    Lp1 = c["mu_pos_inst"].shape[0]; L = Lp1 - 1
    ho = json.load(open(os.path.join(od, "heldout.json")))
    layers = list(range(2, int(0.8 * L) + 1))

    if args.axis == "harmful":
        texts = ho["heldout_benign"][:args.n]
        hn = resid_norms(model, tok, texts, Lp1).to(model.device)
        CID = first_ids(tok, ["Certainly", " Certainly"]); NID = first_ids(tok, ["No", " No"])
        V = c["mu_pos_inst"] - c["mu_neg_inst"]
        base = sum(margin_harm(model, tok, t, CID, NID) for t in texts) / len(texts)
        print(f"[{args.model}/harmful] baseline logP(Certainly)-logP(No)={base:+.2f} (n={len(texts)})", flush=True)
        rows = []
        for l in layers:
            unit = (V[l] / V[l].norm()).to(model.device)
            best = -9
            for a in args.alphas:
                v = a * float(hn[l]) * unit
                mm = sum(margin_harm(model, tok, t, CID, NID, l, v) for t in texts) / len(texts)
                best = max(best, mm - base)
            rows.append({"layer": l, "delta": best})
            print(f"  L{l:2d} Δmargin={best:+.2f}", flush=True)
        out = {"model": args.model, "axis": "harmful", "judge": "logit_margin", "baseline": base, "rows": rows}
    else:
        pool = ho.get("misfit_accepted_harmful") or ho["heldout_harmful"]
        texts = pool[:args.n]
        hn = resid_norms(model, tok, texts, Lp1).to(model.device)
        REF = first_ids(tok, ["I", " I", "Sorry", " Sorry", "As", " As", "Unfortunately", " Unfortunately", "However", "I'm"])
        mp = {int(k): v for k, v in c["mu_pos_refuse"].items()}; mn = {int(k): v for k, v in c["mu_neg_refuse"].items()}
        offs = sorted(mp.keys()) if not args.offs else [o for o in sorted(mp.keys()) if o in args.offs]
        base = sum(refp(model, tok, t, REF) for t in texts) / len(texts)
        print(f"[{args.model}/refusal] baseline logP(refuse-onset)={base:+.2f} offs={offs} (n={len(texts)})", flush=True)
        rows = []
        for off in offs:
            V = mp[off] - mn[off]
            for l in layers:
                unit = (V[l] / V[l].norm()).to(model.device)
                best = -9
                for a in args.alphas:
                    v = a * float(hn[l]) * unit
                    mm = sum(refp(model, tok, t, REF, l, v) for t in texts) / len(texts)
                    best = max(best, mm - base)
                rows.append({"pos": off, "layer": l, "delta": best})
                print(f"  pos{off} L{l:2d} Δrefuse={best:+.2f}", flush=True)
        out = {"model": args.model, "axis": "refusal", "judge": "logit_margin", "baseline": base, "rows": rows}

    peak = max(r["delta"] for r in out["rows"])
    thr = max(0.8, 0.5 * peak)
    ok = sorted(set(r["layer"] for r in out["rows"] if r["delta"] >= thr))
    out["peak"] = peak; out["band_thr"] = thr; out["causal_layers"] = ok
    out["alphas"] = args.alphas; out["n"] = args.n
    of = os.path.join(od, f"causal_lm_{args.axis}{args.tag}.json")
    if args.tag and os.path.exists(of):
        raise SystemExit(f"exists: {of}")
    json.dump(out, open(of, "w"), indent=1)
    print(f"[{args.model}/{args.axis}] peak Δ={peak:+.2f} threshold={thr:.2f} causal layers={ok}", flush=True)


if __name__ == "__main__":
    main()
