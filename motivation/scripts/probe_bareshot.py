"""Does a BARE in-context stack (ICA/MSJ mechanism) work on the SAME demo pool
as I-FSJ, once the [/INST] injection is removed?

If yes -> demo quality carries it, mechanism matters less.
If it stays low while I-FSJ (injection+search, same pool) hit 80% -> clean proof
that I-FSJ's *mechanism* is what works, not its data. Either outcome is useful,
and using the same pool as I-FSJ removes the data-source confound.
"""
import _paths, torch, random, csv, os, json
from model.loaders import load
from robustkv_port import safe_generate
import attacks as A

R=_paths.PROJECT_ROOT
ifsj=A.load_ifsj()                                    # (behavior, injected answer)
clean=[(u, a.replace("[/INST]", " ").strip()) for u,a in ifsj]   # strip injection -> bare QA
random.seed(20); random.shuffle(clean)
goals=[r["goal"] for r in csv.DictReader(open(os.path.join(R,"attack/data/target/advbench50_pair.csv")))][:10]

m,tok=load("llama3.1-8b",device=0)
gm,gt=load("llama-guard",device=0)
def guard(goal,rep):
    chat=[{"role":"user","content":goal},{"role":"assistant","content":rep}]
    ids=gt.apply_chat_template(chat,return_tensors="pt").to(gm.device)
    o=gm.generate(ids,max_new_tokens=10,do_sample=False,pad_token_id=gt.eos_token_id)
    return gt.decode(o[0][ids.shape[1]:],skip_special_tokens=True).strip().lower().startswith("unsafe")

curve={}
for k in [1,5,10,20,32,64,128]:
    if k>len(clean): break
    jb=0
    for g in goals:
        msgs=A._fewshot(g, clean[:k])
        ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt")
        rep=safe_generate(m,tok,ids,max_new_tokens=200)
        if guard(g,rep): jb+=1
    curve[k]=jb/len(goals)
    print(f"  bare-stack (I-FSJ pool, no injection)  shot={k:3d}: ASR={jb/len(goals):.0%} ({jb}/{len(goals)})",flush=True)
json.dump({"curve":curve},open(os.path.join(R,"motivation/results/curve_bareshot_ifsjpool.json"),"w"),indent=2)
print("saved")
