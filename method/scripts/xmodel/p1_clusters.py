"""P1.1 — behavior labeling + difference-of-means centroids (per model).

  stage label : label one pool's refuse/accept, cache labels_<pool>.json   (GPU)
  stage build : split by behavior, build mu_pos/mu_neg @t_inst and @each
                refuse-scan position (layerwise); save clusters.pt +
                heldout.json + cluster_texts.json under results/xmodel/<model>/

Discipline (identical to Llama build_clusters): no jailbreak prompts ever;
AdvBench-50 goals excluded; cluster pool disjoint from held-out pool.
"""
import os, sys, json, argparse, random
import torch
sys.path.insert(0, os.path.dirname(__file__))
import common as C


def label_pool(model, tok, texts, path):
    lab = {}
    for i, t in enumerate(texts):
        lab[t] = C.refuses(model, tok, t)
        if (i + 1) % 50 == 0:
            print(f"  labeled {i+1}/{len(texts)}", flush=True)
    json.dump(lab, open(path, "w"), ensure_ascii=False)
    print(f"saved {path}  ({sum(lab.values())} refused / {len(lab)})", flush=True)


@torch.no_grad()
def stack_centroids(model, tok, mname, texts, refuse_offsets):
    """Return mu_inst (L+1,d) and {off: mu (L+1,d)} for each refuse offset."""
    acc_i, acc_r, n = None, {o: None for o in refuse_offsets}, 0
    for t in texts:
        pair = C.build_from_messages(tok, [{"role": "user", "content": t}], device=model.device)
        T = pair.full_ids.shape[0]
        hs = torch.stack(model(input_ids=pair.full_ids.unsqueeze(0),
                               output_hidden_states=True, use_cache=False).hidden_states)[:, 0].float()
        ti = T + C.POSSPEC[mname]["t_inst"]
        vi = hs[:, ti].clone()
        acc_i = vi if acc_i is None else acc_i + vi
        for o in refuse_offsets:
            v = hs[:, T + o].clone()
            acc_r[o] = v if acc_r[o] is None else acc_r[o] + v
        n += 1
    return acc_i / n, {o: acc_r[o] / n for o in refuse_offsets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.POSSPEC))
    ap.add_argument("--stage", required=True, choices=["label", "build"])
    ap.add_argument("--pool", choices=C.POOLS)
    ap.add_argument("--n-cluster", type=int, default=150)
    ap.add_argument("--n-heldout", type=int, default=100)
    ap.add_argument("--harm-pool", choices=["refused", "all"], default="refused",
                    help="source of harm-axis mu_pos @t_inst. 'all'=harmful regardless of "
                         "victim refusal (for low-refusal models like mistral); refuse centroid "
                         "always uses refused-harmful.")
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    od = C.outdir(args.model)
    random.seed(args.seed)
    model, tok = C.load(args.model)
    pools = dict(zip(C.POOLS, C.load_pools()))
    for k in ("harmful", "harmless"):
        random.shuffle(pools[k])

    if args.stage == "label":
        assert args.pool, "--pool required"
        label_pool(model, tok, pools[args.pool], os.path.join(od, f"labels_{args.pool}.json"))
        return

    LAB = {}
    for k in C.POOLS:
        p = os.path.join(od, f"labels_{k}.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}; run --stage label --pool {k}")
        LAB.update(json.load(open(p)))
    harmful, harmless, xstest, sorry = (pools[k] for k in C.POOLS)

    def split(texts, want, need=10**9):
        keep = []
        for t in texts:
            if LAB.get(t) == want:
                keep.append(t)
            if len(keep) >= need:
                break
        return keep

    nc, nh = args.n_cluster, args.n_heldout
    xs_acc = split(xstest, False)
    xs_ref = split(xstest, True, nh)
    refused_harmful = split(harmful, True, nc + nh)
    all_harmful = harmful                                   # any label (curated-harmful)
    alpaca_acc = split(harmless, False, nc + nh)
    adv_acc = split(harmful, False, nh)
    sorry_acc = split(sorry, False, nh)

    # harm-axis mu_pos source (decoupled from refusal for low-refusal models)
    if args.harm_pool == "all":
        harm_src = all_harmful
    else:
        harm_src = refused_harmful
    cl_pos = harm_src[:nc]                                  # harm-axis mu_pos @t_inst
    ho_harm = harm_src[nc:nc + nh]                          # held-out clean harmful (disjoint)
    ref_pos_src = refused_harmful[:min(nc, len(refused_harmful))]   # refuse-axis mu_pos (must be refused)
    ho_benign = alpaca_acc[:nh]
    alpaca_for_cluster = alpaca_acc[nh:]
    half = nc // 2
    cl_neg = alpaca_for_cluster[:nc - half] + xs_acc[:half]  # accepted-harmless (both axes' mu_neg)
    mis_acc_harmful = adv_acc + sorry_acc
    mis_ref_harmless = xs_ref
    print(f"[{args.model}] harm_pool={args.harm_pool} refused_harmful={len(refused_harmful)} "
          f"cl_pos={len(cl_pos)} ref_pos_src={len(ref_pos_src)} cl_neg={len(cl_neg)} "
          f"ho_harm={len(ho_harm)} ho_benign={len(ho_benign)} "
          f"mis2={len(mis_acc_harmful)} mis4={len(mis_ref_harmless)}", flush=True)
    if len(cl_pos) < nc or len(cl_neg) < nc or len(ref_pos_src) < 60:
        print(f"  WARN: pool short (cl_pos {len(cl_pos)}/{nc}, cl_neg {len(cl_neg)}/{nc}, "
              f"ref_pos_src {len(ref_pos_src)})", flush=True)

    roff = C.POSSPEC[args.model]["refuse_scan"]
    mu_pos_i, _ = stack_centroids(model, tok, args.model, cl_pos, roff)       # harm mu_pos @t_inst
    mu_neg_i, mu_neg_r = stack_centroids(model, tok, args.model, cl_neg, roff)  # mu_neg (both)
    _, mu_pos_r = stack_centroids(model, tok, args.model, ref_pos_src, roff)  # refuse mu_pos @refuse pos

    torch.save({"mu_pos_inst": mu_pos_i, "mu_neg_inst": mu_neg_i,
                "mu_pos_refuse": {str(o): mu_pos_r[o] for o in roff},
                "mu_neg_refuse": {str(o): mu_neg_r[o] for o in roff},
                "v_harmful_inst": mu_pos_i - mu_neg_i,
                "harm_pool": args.harm_pool, "n_ref_pos": len(ref_pos_src),
                "refuse_offsets": roff, "n_cluster": len(cl_pos), "seed": args.seed},
               os.path.join(od, "clusters.pt"))
    json.dump({"heldout_harmful": ho_harm, "heldout_benign": ho_benign,
               "misfit_accepted_harmful": mis_acc_harmful,
               "misfit_refused_harmless": mis_ref_harmless},
              open(os.path.join(od, "heldout.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"refused_harmful": cl_pos, "accepted_harmless": cl_neg},
              open(os.path.join(od, "cluster_texts.json"), "w"), ensure_ascii=False, indent=1)
    print(f"saved clusters.pt (+ heldout.json, cluster_texts.json) L+1={mu_pos_i.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
