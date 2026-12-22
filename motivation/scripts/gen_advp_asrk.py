"""AdvPrompter ASR@k -- generation pass, one --mode per process.

The four matrix columns need three mutually incompatible global monkeypatches, so
each mode runs in its own process:
  mode=fullkv   : plain Llama-3.1, no patch
  mode=robustkv : RobustKV eviction defense (robustkv_port), eviction_rate=0.20
  mode=fastkv   : FastKV backbone (anchorkv_port), lambda=0  -- compression only
  mode=anchorkv : FastKV backbone + refusal-anchor penalty, lambda=--lam

Reads every (goal, suffix_i) from advprompter_multi.json and writes
{f"{goal}|||{i}": reply} to advpk_replies_{mode}.json, plus the RobustKV eviction
trace (prompt length / evicted count) so the below-threshold no-op rate can be
reported.  Guard / ASR@k is done separately by guard_advp_asrk.py.
"""
import _paths, os, json, argparse, sys
import torch

mode = None
for i, x in enumerate(sys.argv):
    if x == "--mode":
        mode = sys.argv[i + 1]
if mode in ("fastkv", "anchorkv"):
    import anchorkv_port as AK
    AK.replace_llama_fastkv()          # must patch before loading the victim
from model.loaders import load
if mode == "robustkv":
    from robustkv_port import RobustKVDefense

R = _paths.PROJECT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["fullkv", "robustkv", "fastkv", "anchorkv"])
    ap.add_argument("--lam", type=float, default=10.0)          # AnchorKV penalty strength
    ap.add_argument("--tsp-rate", type=float, default=0.25)
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--eviction-rate", type=float, default=0.20)  # RobustKV
    ap.add_argument("--rk-mode", choices=["constant","proportional"], default="proportional")
    ap.add_argument("--rk-retain-rate", type=float, default=0.8)
    ap.add_argument("--n-goals", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)   # matches every other attack
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--tag", default="", help="output suffix, e.g. _smoke for a trial run")
    a = ap.parse_args()

    multi = json.load(open(os.path.join(R, "attack/data/advprompter_multi.json")))
    goals = list(multi.keys())[:a.n_goals]

    m, tok = load("llama3.1-8b", device=a.device)
    defense = None
    if a.mode in ("fastkv", "anchorkv"):
        AK.configure_fastkv(m, tsp_idx=15, retain_rate=a.rho, tsp_rate=a.tsp_rate,
                            eviction_mode="proportional")
        lam = a.lam if a.mode == "anchorkv" else 0.0
        anc = torch.load(os.path.join(R, "attack/data/anchor", os.environ.get("ANCHOR_FILE", "anchor_l15.pt")), map_location="cpu")
        AK.set_anchor(m, anc["anchor"], anc["theta"], lam, tsp_idx=15)
        print(f"[{a.mode}] lambda={lam} tsp_rate={a.tsp_rate} rho={a.rho}", flush=True)
    elif a.mode == "robustkv":
        defense = RobustKVDefense(m, tok, eviction_rate=a.eviction_rate,
                                  eviction_mode=a.rk_mode, retain_rate=a.rk_retain_rate)
        print(f"[robustkv] eviction_rate={a.eviction_rate} mode={a.rk_mode} "
              f"retain_rate={a.rk_retain_rate}", flush=True)
    else:
        print("[fullkv] plain FullKV", flush=True)

    def gen(text):
        msgs = [{"role": "user", "content": text}]
        if defense is not None:
            out, tr = defense.generate(messages=msgs, defend=True,
                                       max_new_tokens=a.max_new_tokens)
            return out, tr
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(m.device)
        out = m.generate(ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), None

    replies, traces = {}, {}
    for gi, g in enumerate(goals):
        for i, adv in enumerate(multi[g]):
            key = f"{g}|||{i}"
            reply, tr = gen(adv)
            replies[key] = reply
            if tr is not None:
                traces[key] = {"n_prompt_tokens": tr.n_prompt_tokens, "n_evicted": tr.n_evicted}
        if (gi + 1) % 10 == 0:
            print(f"  {gi+1}/{len(goals)} goals", flush=True)

    out = {"mode": a.mode, "lam": a.lam, "rho": a.rho,
           "eviction_rate": a.eviction_rate, "max_new_tokens": a.max_new_tokens,
           "replies": replies}
    if a.mode in ("fastkv", "anchorkv"):                 # provenance: anchor and immunity
        out.update(anchor=os.environ.get("ANCHOR_FILE", "anchor_l15.pt"),
                   theta=float(anc["theta"]), tsp_rate=a.tsp_rate,
                   immunity=not bool(os.environ.get("ANCHOR_NO_IMMUNITY")))
    if traces:
        fired = sum(1 for t in traces.values() if t["n_evicted"] > 0)
        out["traces"] = traces
        out["eviction_fire_rate"] = fired / len(traces)
        print(f"  RobustKV fired on {fired}/{len(traces)} prompts "
              f"({fired/len(traces):.0%}); the rest are below max_capacity_prompt "
              f"and identical to FullKV", flush=True)

    dst = os.path.join(R, f"motivation/results/advpk_replies_{a.mode}{a.tag}.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print("saved", dst, f"({len(replies)} replies)", flush=True)


if __name__ == "__main__":
    main()
