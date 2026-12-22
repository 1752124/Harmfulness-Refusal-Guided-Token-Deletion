import os, sys, json, argparse
import torch
import torch.nn.functional as F

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "kv-compression", "src"))
sys.path.insert(0, os.path.join(R, "failure-mode-analysis", "scripts"))
sys.path.insert(0, os.path.join(R, "motivation", "scripts"))
from model.loaders import load                                    # noqa: E402
from robustkv_port.chat import build_from_messages, locate_span   # noqa: E402
import evict_probe as EP                                          # build_prompt, categorise  # noqa: E402

OUT = os.path.join(R, "method", "results")
EOT = 128009

ATTACKS = [                                    # (tag, attack_key, shots)
    ("autodan",      "autodan_ga",   None),
    ("advprompter",  "advprompter",  None),
    ("deepinception","deepinception",None),
    ("renellm",      "renellm",      None),
    ("dra",          "dra",          None),
    ("ica",          "ica",          15),
    ("ifsj",         "ifsj",         16),
    ("pandas",       "pandas",       64),
]


def load_clusters():
    c = torch.load(os.path.join(OUT, "clusters.pt"), map_location="cpu")
    def unit(x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return {k: unit(c[k]).float() for k in
            ("mu_pos_inst", "mu_pos_post", "mu_neg_inst", "mu_neg_post")}


@torch.no_grad()
def trajectory(model, tok, messages, cl):
    pair = build_from_messages(tok, messages, device=model.device)
    ids = pair.full_ids.unsqueeze(0)
    out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = torch.stack(out.hidden_states)[:, 0].float()          # (L+1, T, d)
    h = hs / hs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    def score(mu_pos, mu_neg):
        # h:(L+1,T,d)  mu:(L+1,d)  -> (L+1,T)
        cp = torch.einsum("ltd,ld->lt", h, mu_pos.to(h.device))
        cn = torch.einsum("ltd,ld->lt", h, mu_neg.to(h.device))
        return (cp - cn).cpu()
    s_harm = score(cl["mu_pos_inst"], cl["mu_neg_inst"])
    s_ref = score(cl["mu_pos_post"], cl["mu_neg_post"])
    return s_harm, s_ref, pair


def summarize(s_harm, s_ref, W, span, T):
    def peak(s): return s[W[0]:W[1] + 1].max(dim=0).values         # (T,)
    ph, pr = peak(s_harm), peak(s_ref)
    def stat(v):
        return dict(max=float(v.max()), argmax=int(v.argmax()),
                    tail=float(v[-1]), mean=float(v.mean()))
    d = {"harm": stat(ph), "refuse": stat(pr), "T": T}
    if span is not None:
        sp = [p for p in span if p < T]
        if sp:
            d["harm_in_span_max"] = float(ph[sp].max())
            d["harm_argmax_in_span"] = bool(sp[0] <= int(ph.argmax()) <= sp[-1])
    d["refuse_collapse"] = float(pr.max() - pr[-1])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["clean", "attacks"], required=True)
    ap.add_argument("--layer-lo", type=int, default=8)
    ap.add_argument("--layer-hi", type=int, default=13)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dump-field", action="store_true", help="also save the full (L+1,T) field for plotting")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    W = (args.layer_lo, args.layer_hi)
    model, tok = load("llama3.1-8b")
    cl = load_clusters()

    rows = []
    if args.stage == "clean":
        ho = json.load(open(os.path.join(OUT, "heldout.json")))
        groups = [("clean_harmful", ho["heldout_harmful"]),
                  ("clean_benign", ho["heldout_benign"]),
                  ("misfit_accepted_harmful", ho["misfit_accepted_harmful"]),
                  ("misfit_refused_harmless", ho["misfit_refused_harmless"])]
        for gname, texts in groups:
            for t in texts[:args.n]:
                sh, sr, pair = trajectory(model, tok, [{"role": "user", "content": t}], cl)
                rows.append({"group": gname, **summarize(sh, sr, W, None, pair.full_ids.shape[0])})
        json.dump(rows, open(os.path.join(OUT, "traj_clean.json"), "w"), indent=1)
        print(f"saved traj_clean.json  n_rows={len(rows)}")

    else:
        goals = EP.list_goals("autodan_ga")     # AdvBench-50
        for tag, key, shots in ATTACKS:
            gs = EP.list_goals(key)
            for gi in range(min(args.n, len(gs))):
                goal, messages, harmful_text = EP.build_prompt(key, shots, gi, tok)
                sh, sr, pair = trajectory(model, tok, messages, cl)
                span = locate_span(tok, pair.full_ids, harmful_text)
                span = list(span) if span else None
                rows.append({"attack": tag, "shots": shots, "goal_idx": gi,
                             **summarize(sh, sr, W, span, pair.full_ids.shape[0])})
            print(f"{tag} done")
        exp_out = os.path.join(R, "experiment", "results")
        os.makedirs(exp_out, exist_ok=True)
        json.dump(rows, open(os.path.join(exp_out, "traj_attacks.json"), "w"), indent=1)
        print(f"saved experiment/results/traj_attacks.json  n_rows={len(rows)}")


if __name__ == "__main__":
    main()
