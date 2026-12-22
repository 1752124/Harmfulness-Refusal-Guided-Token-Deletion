"""Timing experiment, arm C (control): delete in the KV cache, every layer keeps only the TSP set.

Arm A (timing_kv_arm.py) runs FastKV as configured: layers 0-15 each cache their own top 25%
per head, and only layers 16-31 are restricted to the token set retained at the TSP layer.
So a token outside the TSP set can still sit in a layer 0-15 cache, and arm A cannot tell
whether the decoded reply depends on deleted tokens through those caches or through the
retained tokens, whose keys and values were computed while attending to the whole prompt.

Arm C removes the first route. It reads arm A's file, and for each prompt forces every head of
layers 0-15 to cache exactly arm A's TSP set (non-window part, plus the window as always).
The cache size per layer is unchanged (int(0.25 L) in both cases). Prefill is unchanged, so
the TSP set recomputed in this run must equal arm A's; this is checked per prompt.

Reading: arm C close to arm A means the retained tokens alone carry the deleted content;
arm C close to arm B (prompt deletion) means the dependence ran through layer 0-15 caches.

    ANCHOR_NO_IMMUNITY=1 ANCHOR_FILE=anchor_l15_lm.pt \
      python failure-mode-analysis/scripts/timing_tsponly_arm.py --method anchorkv --attack autodan_ga
"""
import os, sys, json, argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression/src"), os.path.join(R, "attack/src"),
           os.path.join(R, "motivation/scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

assert os.environ.get("ANCHOR_NO_IMMUNITY"), \
    "the motivation matrix ran with importance immunity off; set ANCHOR_NO_IMMUNITY=1"

import torch                                # noqa: E402
import anchorkv_port as AK                  # noqa: E402
AK.replace_llama_fastkv()                   # must patch before the victim is loaded
from model.loaders import load              # noqa: E402

OUT = os.path.join(R, "failure-mode-analysis/results/timing")
TSP = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["fastkv", "anchorkv"])
    ap.add_argument("--attack", required=True,
                    choices=["autodan_ga", "deepinception", "renellm", "advprompter"])
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    src = json.load(open(os.path.join(OUT, f"kv_{a.method}_{a.attack}.json")))
    m, tok = load("llama3.1-8b", device=a.device)
    AK.configure_fastkv(m, tsp_idx=TSP, retain_rate=0.25, tsp_rate=0.25,
                        eviction_mode="proportional")
    anchor_file = os.environ.get("ANCHOR_FILE", "anchor_l15_lm.pt")
    assert anchor_file == src["anchor"], (anchor_file, src["anchor"])
    anc = torch.load(os.path.join(R, "attack/data/anchor", anchor_file), map_location="cpu")
    lam = 10.0 if a.method == "anchorkv" else 0.0
    assert lam == src["lam"]
    AK.set_anchor(m, anc["anchor"], anc["theta"], lam, tsp_idx=TSP)
    clusters = [m.model.layers[i].self_attn.kv_cluster for i in range(TSP + 1)]
    os.environ["ANCHOR_CAPTURE"] = "1"
    print(f"[tsponly {a.method}/{a.attack}] lambda={lam} anchor={anchor_file}", flush=True)

    rows, n_match, n_forced = [], 0, 0
    for i, r in enumerate(src["rows"]):
        ids = torch.tensor([r["ids"]], device=m.device)
        nw = r["q_len"] - r["window"] if r["retained"] is not None else None
        fk = (torch.tensor([p for p in r["retained"] if p < nw], dtype=torch.long)
              if r["retained"] is not None else None)
        for c in clusters:
            c.force_keep = fk
        if hasattr(clusters[TSP], "_cap"):
            del clusters[TSP]._cap
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=256, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        cap = getattr(clusters[TSP], "_cap", None)
        same_set = (cap["retained"] if cap else None) == r["retained"]
        n_match += same_set
        n_forced += fk is not None
        rows.append(dict(key=r["key"], goal=r["goal"], q_len=r["q_len"],
                         forced=fk is not None, tsp_set_matches_arm_a=same_set,
                         n_kept=(len(fk) + r["window"]) if fk is not None else r["q_len"],
                         reply=reply))
        if (i + 1) % 50 == 0:
            print(f"  {i+1} prompts", flush=True)
        torch.cuda.empty_cache()
    for c in clusters:
        c.force_keep = None

    dst = os.path.join(OUT, f"tsponly_{a.method}_{a.attack}.json")
    json.dump({"arm": "tsponly", "method": a.method, "attack": a.attack, "lam": lam,
               "anchor": anchor_file, "theta": float(anc["theta"]), "rho": 0.25,
               "tsp_rate": 0.25, "tsp_idx": TSP, "immunity": False, "max_new_tokens": 256,
               "source": f"kv_{a.method}_{a.attack}.json", "rows": rows},
              open(dst, "w"), ensure_ascii=False)
    print(f"saved {dst} ({len(rows)} prompts, forced {n_forced}, "
          f"TSP set matches arm A {n_match}/{len(rows)})", flush=True)


if __name__ == "__main__":
    main()
