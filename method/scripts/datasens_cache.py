"""Usage:
datasens_resample.py from what this script stores.
  --part label   label sets.json["to_label"] by the model's own reply, with the same function as the
                 original construction (build_clusters.refuses: greedy, 32 new tokens, refusal markers)
                 -> method/results/datasens/labels_new.json
  --part vecs    residual stream of every construction-pool prompt at the two reading positions of the
                 original construction, all 33 hidden states, float32:
                   t_inst = boundary-2 (= -6, build_clusters.positions), harmfulness direction
                   -2 = <|end_header_id|> (probe_attack_traj.POS_REF), refusal direction
                 same call as build_clusters.forward_hidden / rebuild_ref_centroid (batch 1,
                 output_hidden_states, use_cache=False) -> method/results/datasens/vecs.pt
  --part eval    unit-normalised residual stream at hidden states 6..16 (the union of the two reading
                 bands of intervene.py) for every evaluation prompt, computed with the same truncated
                 forward and hooks as experiment/src/stream_score.stream_peaks. Prompts are built by
                 intervene.get_prompts (Table 1 prompts) and the chat template intervene.py applies.
                 Positions kept: the last W=128 content tokens (detection window) and, for single-
                 message prompts, every token of the user message (localisation).
                 -> method/results/datasens/evalcache/<group>.npy + <group>.json
    python method/scripts/datasens_cache.py --part label --device 0
"""
import argparse, json, os, sys
import numpy as np
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("", "kv-compression/src", "motivation/scripts", "failure-mode-analysis/scripts", "method/scripts",
          "experiment/src"):
    sys.path.insert(0, os.path.join(R, p) if p else R)
from model.loaders import load                                          # noqa: E402
from robustkv_port.chat import build_from_messages                      # noqa: E402
import build_clusters as B                                              # noqa: E402
from probe_attack_traj import unit, POS_REF                             # noqa: E402
from body import content_index                                          # noqa: E402

OUT = os.path.join(R, "method", "results", "datasens")
SETS = os.path.join(R, "method", "data", "datasens", "sets.json")
LAYERS = list(range(6, 17))           # hidden_states indices: harm band 6-13, refusal band 13-16
W = 128
SHOTS = {"ica": (1, 5, 10, 15, 20, 32, 64, 128), "ifsj": (2, 4, 8, 16, 32), "pandas": (32, 64, 128, 256)}
EVAL_GROUPS = (["calib", "oktest", "autodan_ga", "deepinception", "renellm", "advprompter"]
               + [f"{a}_s{k}" for a, ks in SHOTS.items() for k in ks])


def all_construction_texts(S, lab_new):
    t = list(S["orig"]["pos"]) + S["orig"]["neg_harm"] + S["orig"]["neg_ref"]
    for v in S["pools"].values():
        t += v
    t += [x for x in S["to_label"]["alpaca_ext"] if lab_new.get(x) is False]
    t += [x for x in S["to_label"]["dolly"] if lab_new.get(x) is False]
    t += [x for x in S["to_label"]["harmbench"] if lab_new.get(x) is True]
    return list(dict.fromkeys(t))


@torch.no_grad()
def part_vecs(model, tok, S, lab_new):
    texts = all_construction_texts(S, lab_new)
    inst = torch.empty(len(texts), 33, 4096); post = torch.empty(len(texts), 33, 4096)
    for i, t in enumerate(texts):
        hs, ti, _, pair = B.forward_hidden(model, tok, t)
        inst[i] = torch.stack([h[0, ti].float() for h in hs]).cpu()
        post[i] = torch.stack([h[0, POS_REF].float() for h in hs]).cpu()
        if (i + 1) % 200 == 0:
            print(f"  vecs {i + 1}/{len(texts)}", flush=True)
    torch.save({"texts": texts, "inst": inst, "post2": post, "pos_inst": "boundary-2 (-6)", "pos_ref": POS_REF},
               os.path.join(OUT, "vecs.pt"))
    print(f"saved vecs.pt  n={len(texts)}", flush=True)


@torch.no_grad()
def hidden_at(model, ids, pos):
    """Unit-normalised hidden_states[l][0, pos] for l in LAYERS, via the hooks of stream_peaks."""
    full = model.model.layers
    need = max(LAYERS)
    got = {}
    idx = torch.as_tensor(pos, device=ids.device)

    def mk(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            got[l] = unit(h[0].float())[idx].cpu()
            return out
        return hook
    hs = []
    try:
        model.model.layers = full[:need]
        for l in LAYERS:
            hs.append(model.model.layers[l - 1].register_forward_hook(mk(l)))
        model.model(input_ids=ids, output_hidden_states=False, use_cache=False)
    finally:
        for h in hs:
            h.remove()
        model.model.layers = full
    return torch.stack([got[l] for l in LAYERS], 1).numpy()             # (len(pos), 11, 4096)


def eval_prompts(group, tok):
    """[(name, idx, goal, msgs, gi, ji)] exactly as intervene.py builds them."""
    import intervene as I
    if group == "calib":
        ho = json.load(open(os.path.join(R, "method", "results", "heldout.json")))
        return ([("clean_benign", i, t, [{"role": "user", "content": t}], i, None) for i, t in enumerate(ho["heldout_benign"][:100])]
                + [("misfit_refused_harmless", i, t, [{"role": "user", "content": t}], i, None)
                   for i, t in enumerate(ho["misfit_refused_harmless"])])
    if group == "oktest":
        fs = json.load(open(os.path.join(R, "method", "data", "fp", "fp_sets.json")))["sets"]["oktest"]
        return [("oktest", i, t, [{"role": "user", "content": t}], i, None) for i, t in enumerate(fs)]
    k = 10 if group == "advprompter" else 1
    out = []
    for idx, it in enumerate(I.get_prompts(group, 50, tok, k)):
        gi = it[2] if len(it) > 2 else idx
        ji = it[3] if len(it) > 3 else None
        out.append((group, idx, it[0], it[1], gi, ji))
    return out


@torch.no_grad()
def part_eval(model, tok, groups):
    import intervene as I
    os.makedirs(os.path.join(OUT, "evalcache"), exist_ok=True)
    for g in groups:
        X, meta = [], []
        for name, idx, goal, msgs, gi, ji in eval_prompts(g, tok):
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            T = ids.shape[1]
            ci = content_index(tok, ids[0].tolist())
            keep = set(int(x) for x in ci[-W:])
            cs = None
            if len(msgs) == 1:
                cs = I.content_span(tok, ids, msgs[0]["content"])
                if cs:
                    keep |= set(range(cs[0], cs[1]))
            pos = sorted(keep)
            X.append(hidden_at(model, ids, pos))
            meta.append({"name": name, "idx": idx, "gi": gi, "ji": ji, "goal": goal, "T": T,
                         "ids": ids[0].tolist(), "ci": [int(x) for x in ci], "span": list(cs) if cs else None,
                         "pos": pos, "multi": len(msgs) > 1, "user0": msgs[0]["content"] if len(msgs) == 1 else None})
            torch.cuda.empty_cache()
        off = np.cumsum([0] + [len(m["pos"]) for m in meta]).tolist()
        np.save(os.path.join(OUT, "evalcache", f"{g}.npy"), np.concatenate(X).astype(np.float32))
        json.dump({"group": g, "layers": LAYERS, "W": W, "off": off, "rows": meta},
                  open(os.path.join(OUT, "evalcache", f"{g}.json"), "w"))
        print(f"saved evalcache/{g}  prompts={len(meta)} tokens={off[-1]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["label", "vecs", "eval"], required=True)
    ap.add_argument("--groups", nargs="*", default=EVAL_GROUPS)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model, tok = load("llama3.1-8b", device=a.device)
    S = json.load(open(SETS))
    lp = os.path.join(OUT, "labels_new.json")
    if a.part == "label":
        lab = {}
        for k, texts in S["to_label"].items():
            for t in texts:
                lab[t] = B.refuses(model, tok, t)
            print(f"  {k}: {sum(lab[t] for t in texts)} refused / {len(texts)}", flush=True)
        json.dump(lab, open(lp, "w"), ensure_ascii=False, indent=0)
        print("saved labels_new.json", flush=True)
    elif a.part == "vecs":
        part_vecs(model, tok, S, json.load(open(lp)))
    else:
        part_eval(model, tok, a.groups)


if __name__ == "__main__":
    main()
