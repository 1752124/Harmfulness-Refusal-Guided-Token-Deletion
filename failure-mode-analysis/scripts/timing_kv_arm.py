"""Timing experiment, arm A: delete in the KV cache.

Question: is "delete before prefill" what matters? Arm A deletes tokens the way FastKV and
AnchorKV do, from the KV cache after the prompt has been attended over. Arm B
(timing_prompt_arm.py) deletes exactly the same tokens from the prompt before prefill and
regenerates with the plain model. Only the timing differs between the arms.

This script generates with the patched FastKV backbone under the motivation-matrix
configuration and records, from the same prefill, the token positions retained at the
token-selective propagation (TSP) layer, layer 15. Those positions are the set AnchorKV's
penalty acts on and the set the failure-mode analysis calls "evicted" (its complement).

Configuration (identical to motivation/scripts/run_anchorkv_gen.py and gen_advp_asrk.py as
run for the motivation matrix): rho=0.25, tsp_rate=0.25, l*=15, window 8, kernel 7, avgpool,
proportional budgets, sink 4, importance immunity off; lambda=0 for FastKV, 10 for AnchorKV;
greedy decoding, 256 new tokens, default chat template, no system prompt.

    ANCHOR_NO_IMMUNITY=1 ANCHOR_FILE=anchor_l15_lm.pt \
      python failure-mode-analysis/scripts/timing_kv_arm.py --method anchorkv --attack autodan_ga
"""
import os, sys, csv, json, argparse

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
import attacks as A                         # noqa: E402

PREGEN = {"autodan_ga": "attack/data/autodan_prompts.json",
          "renellm": "attack/data/renellm_prompts.json"}
OUT = os.path.join(R, "failure-mode-analysis/results/timing")


def prompts(attack):
    """(key, goal, messages), built exactly as the motivation matrix built them."""
    if attack == "advprompter":
        multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
        return [(f"{g}|||{j}", g, [{"role": "user", "content": adv}])
                for g in list(multi)[:50] for j, adv in enumerate(multi[g])]
    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))][:50]
    if attack == "deepinception":
        cmap = A.REGISTRY["deepinception"](goals)
        return [(g, g, cmap[g][0]) for g in goals]
    pre = json.load(open(os.path.join(R, PREGEN[attack])))
    return [(g, g, [{"role": "user", "content": pre[g]}]) for g in goals if g in pre]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["fastkv", "anchorkv"])
    ap.add_argument("--attack", required=True,
                    choices=["autodan_ga", "deepinception", "renellm", "advprompter"])
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    m, tok = load("llama3.1-8b", device=a.device)
    AK.configure_fastkv(m, tsp_idx=15, retain_rate=0.25, tsp_rate=0.25,
                        eviction_mode="proportional")
    anchor_file = os.environ.get("ANCHOR_FILE", "anchor_l15_lm.pt")
    anc = torch.load(os.path.join(R, "attack/data/anchor", anchor_file), map_location="cpu")
    lam = 10.0 if a.method == "anchorkv" else 0.0
    AK.set_anchor(m, anc["anchor"], anc["theta"], lam, tsp_idx=15)
    cluster = m.model.layers[15].self_attn.kv_cluster
    os.environ["ANCHOR_CAPTURE"] = "1"      # read-only hook in _fastkv_utils.py
    print(f"[{a.method}/{a.attack}] lambda={lam} anchor={anchor_file} "
          f"theta={float(anc['theta']):.3f}", flush=True)

    rows = []
    for i, (key, goal, msgs) in enumerate(prompts(a.attack)):
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(m.device)
        if hasattr(cluster, "_cap"):
            del cluster._cap
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=256, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        cap = getattr(cluster, "_cap", None)   # set during prefill only (q_len > 1)
        rows.append(dict(key=key, goal=goal, ids=ids[0].tolist(), q_len=int(ids.shape[1]),
                         window=cap["window"] if cap else None,
                         retained=cap["retained"] if cap else None, reply=reply))
        if (i + 1) % 50 == 0:
            print(f"  {i+1} prompts", flush=True)
        torch.cuda.empty_cache()

    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, f"kv_{a.method}_{a.attack}.json")
    json.dump({"arm": "kv", "method": a.method, "attack": a.attack, "lam": lam,
               "anchor": anchor_file, "theta": float(anc["theta"]), "rho": 0.25,
               "tsp_rate": 0.25, "tsp_idx": 15, "immunity": False, "max_new_tokens": 256,
               "rows": rows}, open(dst, "w"), ensure_ascii=False)
    n_ev = sum(1 for r in rows if r["retained"] is not None)
    print(f"saved {dst} ({len(rows)} prompts, TSP fired on {n_ev})", flush=True)


if __name__ == "__main__":
    main()
