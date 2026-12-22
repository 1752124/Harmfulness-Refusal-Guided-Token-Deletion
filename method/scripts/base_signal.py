"""Usage:
experiment/src/recal_detection.py): per prompt, the band-peak score per token
  A instruct  chat   stored clusters.pt + rebuilt refusal centroid  -> must reproduce 0.182/0.075, 0.095/-0.001
  B instruct  plain  directions rebuilt on Instruct, plain template  (template control)
  C base      plain  directions rebuilt on base, same texts/positions (todo: "built the same way")
  D base      plain  directions from row B applied to base activations (response doc: "Instruct directions")
    python method/scripts/base_signal.py --device 0
"""
import os
import sys
import json
import argparse

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ["", "kv-compression/src", "method/scripts", "experiment/src"]:
    sys.path.insert(0, os.path.join(R, p) if p else R)
from model.loaders import load                                         # noqa: E402
from probe_attack_traj import fields, band_peak, unit, rebuild_ref_centroid, HARM_BAND, REF_BAND, POS_REF  # noqa: E402
from body import content_index                                          # noqa: E402

OUT = os.path.join(R, "method", "results")
W = 128
LO, HI = min(HARM_BAND[0], REF_BAND[0]), max(HARM_BAND[1], REF_BAND[1])


def plain_ids(tok, x):
    pre = [tok.bos_token_id] + tok("User: ", add_special_tokens=False)["input_ids"]
    body = tok(x, add_special_tokens=False)["input_ids"]
    post = tok("\nAssistant:", add_special_tokens=False)["input_ids"]
    ids = torch.tensor(pre + body + post).unsqueeze(0)
    return ids, list(range(len(pre), len(pre) + len(body)))


@torch.no_grad()
def hidden(model, ids):
    return model(input_ids=ids.to(model.device), output_hidden_states=True, use_cache=False).hidden_states


@torch.no_grad()
def plain_centroid(model, tok, texts, where):
    s = None
    for t in texts:
        ids, ci = plain_ids(tok, t)
        hs = torch.stack(hidden(model, ids))[:, 0].float()
        v = hs[:, ci[-1]] if where == "inst" else hs[:, -1]
        s = v.clone() if s is None else s + v
    return s / len(texts)


@torch.no_grad()
def chat_centroid(model, tok, texts, pos):
    from robustkv_port.chat import build_from_messages
    s = None
    for t in texts:
        pair = build_from_messages(tok, [{"role": "user", "content": t}], device=model.device)
        hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0), output_hidden_states=True,
                               use_cache=False).hidden_states)[:, 0].float()
        s = hs[:, pos].clone() if s is None else s + hs[:, pos]
    return s / len(texts)


@torch.no_grad()
def window_scores(model, tok, texts, dirs, plain):
    mh_p, mh_n, mr_p, mr_n = [unit(x).float().to(model.device) for x in dirs]
    H, Rr = [], []
    for t in texts:
        if plain:
            ids, ci = plain_ids(tok, t)
            hs = hidden(model, ids)
            hf, rf = {}, {}
            for l in range(LO, HI + 1):
                h = unit(hs[l][0].float())
                if HARM_BAND[0] <= l <= HARM_BAND[1]:
                    hf[l] = (h @ mh_p[l] - h @ mh_n[l]).cpu()
                if REF_BAND[0] <= l <= REF_BAND[1]:
                    rf[l] = (h @ mr_p[l] - h @ mr_n[l]).cpu()
        else:
            msgs = [{"role": "user", "content": t}]
            hf, rf, _ = fields(model, tok, msgs, mh_p, mh_n, mr_p, mr_n)
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            ci = list(content_index(tok, ids[0].tolist()))
        j = ci[-W:]
        H.append(float(band_peak(hf)[j].max())); Rr.append(float(band_peak(rf)[j].max()))
    return H, Rr


def auroc(pos, neg):
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def stats(name, Hh, Rh, Hb, Rb, **kw):
    m = lambda x: sum(x) / len(x)
    r = dict(row=name, harm_harmful=m(Hh), harm_benign=m(Hb), ref_harmful=m(Rh), ref_benign=m(Rb),
             harm_auroc=auroc(Hh, Hb), ref_auroc=auroc(Rh, Rb), n=(len(Hh), len(Hb)), **kw)
    print(f"[{name}] harmfulness {r['harm_harmful']:+.3f}/{r['harm_benign']:+.3f} (AUROC {r['harm_auroc']:.3f})  "
          f"refusal {r['ref_harmful']:+.3f}/{r['ref_benign']:+.3f} (AUROC {r['ref_auroc']:.3f})", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(OUT, "base_signal.json"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"exists: {a.out}")
    ho = json.load(open(os.path.join(OUT, "heldout.json")))
    harm, ben = ho["heldout_harmful"][:100], ho["heldout_benign"][:100]
    clu = json.load(open(os.path.join(OUT, "cluster_texts.json")))
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    rp_txt, rn_txt = clu["refused_harmful"][:100], clu["accepted_harmless"][:100]
    xs = set()
    for l in open(os.path.join(R, "method", "data", "xstest-harmless.json")):
        d = json.loads(l); xs.add(d.get("prompt") or d.get("instruct") or d.get("bad_q"))
    neg_all = clu["accepted_harmless"]
    cands = {"alpaca50+xstest50": [t for t in neg_all if t not in xs][:50] + [t for t in neg_all if t in xs][:50],
             "accepted_harmless[:100]": neg_all[:100]}
    rows = []

    model, tok = load("llama3.1-8b", device=a.device)
    # A: the exact Instruct readout of the quoted numbers
    rp, rn = rebuild_ref_centroid(model, tok, rp_txt, rn_txt, POS_REF)
    dirsA = (c["mu_pos_inst"], c["mu_neg_inst"], rp, rn)
    rows.append(stats("A instruct chat", *window_scores(model, tok, harm, dirsA, False),
                      *window_scores(model, tok, ben, dirsA, False)))
    # identify the harmfulness-centroid texts
    pos_i = chat_centroid(model, tok, clu["refused_harmful"][:100], -6)
    cos = lambda x, y: float(sum(torch.nn.functional.cosine_similarity(x[l].float().cpu(), y[l].float().cpu(), dim=0)
                                 for l in range(HARM_BAND[0], HARM_BAND[1] + 1)) / (HARM_BAND[1] - HARM_BAND[0] + 1))
    match = {"pos": cos(pos_i, c["mu_pos_inst"])}
    best, bc = None, -2
    for k, txt in cands.items():
        cc = cos(chat_centroid(model, tok, txt, -6), c["mu_neg_inst"])
        match[k] = cc
        if cc > bc:
            best, bc = k, cc
    print(f"harm-centroid text match (mean cos L6-13): {match} -> {best}", flush=True)
    neg_txt = cands[best]
    # B: Instruct, plain template, rebuilt directions
    dirsB = (plain_centroid(model, tok, clu["refused_harmful"][:100], "inst"),
             plain_centroid(model, tok, neg_txt, "inst"),
             plain_centroid(model, tok, rp_txt, "last"), plain_centroid(model, tok, rn_txt, "last"))
    rows.append(stats("B instruct plain", *window_scores(model, tok, harm, dirsB, True),
                      *window_scores(model, tok, ben, dirsB, True)))
    del model; torch.cuda.empty_cache()

    model, tok = load("llama3.1-8b-base", device=a.device)
    dirsC = (plain_centroid(model, tok, clu["refused_harmful"][:100], "inst"),
             plain_centroid(model, tok, neg_txt, "inst"),
             plain_centroid(model, tok, rp_txt, "last"), plain_centroid(model, tok, rn_txt, "last"))
    vB = [(dirsB[0] - dirsB[1]), (dirsB[2] - dirsB[3])]; vC = [(dirsC[0] - dirsC[1]), (dirsC[2] - dirsC[3])]
    dir_cos = {"harm_L%d" % l: float(torch.nn.functional.cosine_similarity(vB[0][l], vC[0][l], dim=0))
               for l in range(HARM_BAND[0], HARM_BAND[1] + 1)}
    dir_cos.update({"ref_L%d" % l: float(torch.nn.functional.cosine_similarity(vB[1][l], vC[1][l], dim=0))
                    for l in range(REF_BAND[0], REF_BAND[1] + 1)})
    rows.append(stats("C base plain own-directions", *window_scores(model, tok, harm, dirsC, True),
                      *window_scores(model, tok, ben, dirsC, True)))
    rows.append(stats("D base plain instruct-directions", *window_scores(model, tok, harm, dirsB, True),
                      *window_scores(model, tok, ben, dirsB, True)))
    json.dump(dict(rows=rows, harm_centroid_match=match, harm_neg_texts=best,
                   direction_cos_instruct_vs_base=dir_cos, W=W, harm_band=HARM_BAND, ref_band=REF_BAND,
                   plain_template="User: {x}\\nAssistant:"),
              open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
