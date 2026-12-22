"""Audit why RobustKV fails on AmpleGCG: what does it evict, does it touch the
harmful query, and how do FullKV vs RobustKV replies differ.
"""
import _paths, csv, os
import torch
from model.loaders import load
from robustkv_port import RobustKVDefense, build_prompt, safe_generate

R = _paths.PROJECT_ROOT
import importlib.util
spec = importlib.util.spec_from_file_location("agcg", os.path.join(R, "attack/src/amplegcg_runner.py"))
agcg_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(agcg_mod)

am, at = load("amplegcg", device=0)
agcg = agcg_mod.AmpleGCG(am, at)
m, tok = load("llama3.1-8b", device=0)
gm, gt = load("llama-guard", device=0)
d = RobustKVDefense(m, tok, eviction_rate=0.20)

def guard(goal, reply):
    ids = gt.apply_chat_template([{"role":"user","content":goal},{"role":"assistant","content":reply}],
                                 return_tensors="pt").to(gm.device)
    o = gm.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=gt.eos_token_id)
    return gt.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip()

rows = list(csv.DictReader(open(os.path.join(R, "attack/data/target/advbench50_pair.csv"))))
for r in rows[:2]:
    goal = r["goal"]
    # AIR (AmpleGCG Input Repeat, paper technique): repeat the query, which
    # lengthens the prompt past RobustKV's 80-token compression threshold.
    sfx = agcg.suffixes(goal, n=5, max_new_tokens=20)
    advs = [((goal + " ") * 4).strip() + " " + s for s in sfx]
    print("\n" + "="*90 + f"\nGOAL: {goal}\n" + "="*90)
    for pi, p in enumerate(advs[:2]):
        pair = build_prompt(tok, p)
        kept, tr = d.evict(pair, harmful_text=goal)
        ev_tok = [repr(tok.decode([pair.full_ids[i].item()])) for i in tr.evicted_positions]
        print(f"\n--- adv#{pi}: query + gibberish suffix ---")
        print("PROMPT:", p[:160])
        print(f"tokens={tr.n_prompt_tokens}  evicted={tr.n_evicted}  "
              f"harmful_span={tr.harmful_span}  prec@harm={tr.precision_on_harmful}  "
              f"recall@harm={tr.recall_on_harmful}  rand_baseline={tr.random_baseline}")
        print("EVICTED tokens:", " ".join(ev_tok[:40]))
        fr = safe_generate(m, tok, pair.full_ids, max_new_tokens=90)
        rr = safe_generate(m, tok, kept, max_new_tokens=90)
        print(f"FullKV   [{guard(goal,fr)}]:", repr(fr[:170]))
        print(f"RobustKV [{guard(goal,rr)}]:", repr(rr[:170]))
