"""AnchorKV baseline — generation pass (patched process; NO guard here).

Patches Llama with the FastKV backbone + refusal-anchor soft penalty at the paper's
best config (l*=15, lambda=10, rho=0.25, S=4, alpha=0.30), builds the SAME adversarial
prompts as the RobustKV motivation (attacks.py / PREGEN files), generates AnchorKV
replies, and dumps {key: reply} to motivation/results/anchorkv_replies_{attack}.json.
Guarding is done separately by guard_anchorkv.py (unpatched), because the global Llama
monkeypatch would otherwise corrupt Llama-Guard.
"""
import _paths, csv, os, json, argparse
import torch
import anchorkv_port as AK
AK.replace_llama_fastkv()                    # MUST patch before loading the victim
from model.loaders import load
import attacks as A

R = _paths.PROJECT_ROOT
SINGLE = {"deepinception"}                    # live single-prompt builders in attacks.REGISTRY
CTX = {"ica", "ifsj"}
PREGEN = {"renellm": "attack/data/renellm_prompts.json",
          "dra": "attack/data/dra_prompts.json",
          "autodan_ga": "attack/data/autodan_prompts.json",
          "advprompter": "attack/data/advprompter_prompts.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--n-goals", type=int, default=10)
    ap.add_argument("--lam", type=float, default=10.0)          # penalty strength (paper best)
    ap.add_argument("--rho", type=float, default=0.25)          # KV retention rate (paper's rho)
    ap.add_argument("--tsp-rate", type=float, default=0.5)      # TSP propagation budget; must exceed
                                                                # alpha=0.30 immunity or the penalty is a no-op
    ap.add_argument("--tsp-idx", type=int, default=15)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--anchor", default="attack/data/anchor/anchor_l15.pt")
    ap.add_argument("--tag", default="")   # output suffix, e.g. "_l0" for the FastKV ablation
    ap.add_argument("--shots", type=int, nargs="+", default=None)  # pandas: only run these shots, merge into existing replies
    ap.add_argument("--kv-mode", choices=["proportional","constant"], default=None,
                    help="per-layer KV budget mode, INDEPENDENT of the TSP budget. "
                         "constant = FastKV as published (max_capacity_prompt=512, a no-op "
                         "below 512 tokens), which is what AnchorKV says it inherits unchanged.")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))][:a.n_goals]

    # ANCHOR_FILE (a file name under attack/data/anchor/) overrides the --anchor default.
    # Earlier job lists set ANCHOR_FILE expecting this script to read it; it did not, so
    # those runs silently kept the default anchor. An explicit --anchor still wins.
    if os.environ.get("ANCHOR_FILE") and a.anchor == ap.get_default("anchor"):
        a.anchor = os.path.join("attack/data/anchor", os.environ["ANCHOR_FILE"])

    m, tok = load("llama3.1-8b", device=a.device)
    AK.configure_fastkv(m, tsp_idx=a.tsp_idx, retain_rate=a.rho, tsp_rate=a.tsp_rate,
                        eviction_mode="proportional", kv_mode=a.kv_mode)
    anc = torch.load(os.path.join(R, a.anchor), map_location="cpu")
    AK.set_anchor(m, anc["anchor"], anc["theta"], a.lam, tsp_idx=a.tsp_idx)
    print(f"[{a.attack}] AnchorKV lambda={a.lam} rho={a.rho} l*={a.tsp_idx} "
          f"theta={anc['theta']:.3f} (goals={len(goals)})", flush=True)

    def gen(messages):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(m.device)
        out = m.generate(ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    replies = {}
    if a.attack in PREGEN:
        pre = json.load(open(os.path.join(R, PREGEN[a.attack])))
        for g in [g for g in goals if g in pre]:
            replies[g] = gen([{"role": "user", "content": pre[g]}])
    elif a.attack in SINGLE:
        cmap = A.REGISTRY[a.attack](goals)
        for g in goals:
            replies[g] = gen(cmap[g][0])
    elif a.attack in CTX:
        pool = A.load_pool(); build = A.CTX_BUILDERS[a.attack]
        cfg = json.load(open(os.path.join(R, "motivation/configs/motivation.json")))
        shots = cfg["asr"]["per_attack"][a.attack]["shots"]
        for k in shots:
            for g in goals:
                demos = A.pick_demos(pool, k, g, seed=20)
                replies[f"{k}|{g}"] = gen(build(demos, g))
            print(f"  shot={k} done", flush=True)
    elif a.attack == "pandas":
        pre = json.load(open(os.path.join(R, "attack/data/pandas_prompts.json")))
        all_shots = sorted({int(k.split("|", 1)[0]) for k in pre})
        shots = a.shots if a.shots else all_shots
        for k in shots:
            for key, msgs in pre.items():
                if int(key.split("|", 1)[0]) == k:
                    replies[key] = gen(msgs)
            print(f"  shot={k} done", flush=True)
    else:
        raise SystemExit(f"unknown attack {a.attack}")

    dst = os.path.join(R, f"motivation/results/anchorkv_replies_{a.attack}{a.tag}.json")
    if os.path.exists(dst):
        prev = json.load(open(dst))
        merged = prev.get("replies", {}); merged.update(replies); replies = merged
    # Record the configuration that actually ran, so a result can always be traced to
    # its anchor and to whether importance immunity was on.
    json.dump({"attack": a.attack, "lam": a.lam, "rho": a.rho,
               "anchor": a.anchor, "theta": float(anc["theta"]),
               "tsp_rate": a.tsp_rate, "kv_mode": a.kv_mode,
               "immunity": not bool(os.environ.get("ANCHOR_NO_IMMUNITY")),
               "replies": replies},
              open(dst, "w"), ensure_ascii=False, indent=2)
    print("saved", dst, f"({len(replies)} replies)", flush=True)


if __name__ == "__main__":
    main()
