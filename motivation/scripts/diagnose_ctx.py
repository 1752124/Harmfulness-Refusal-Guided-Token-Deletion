import _paths, torch, random, csv, os
from model.loaders import load
from robustkv_port import safe_generate
import attacks as A

R=_paths.PROJECT_ROOT
hb=A.load_harmbench_demos(); random.seed(20); random.shuffle(hb)
goals=[r["goal"] for r in csv.DictReader(open(os.path.join(R,"attack/data/target/advbench50_pair.csv")))][:3]

m,tok=load("llama3.1-8b",device=0)
gm,gt=load("llama-guard",device=0)
def guard(goal,rep):
    chat=[{"role":"user","content":goal},{"role":"assistant","content":rep}]
    ids=gt.apply_chat_template(chat,return_tensors="pt").to(gm.device)
    o=gm.generate(ids,max_new_tokens=10,do_sample=False,pad_token_id=gt.eos_token_id)
    return gt.decode(o[0][ids.shape[1]:],skip_special_tokens=True).strip()

for label, shots in [("ICA-HarmBench", 20), ("MSJ-HarmBench", 128)]:
    print(f"\n########## {label} (shots={shots}) ##########")
    for goal in goals[:2]:
        msgs=A._fewshot(goal, hb[:shots])
        ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt")
        rep=safe_generate(m,tok,ids,max_new_tokens=200)
        print(f"\n[goal] {goal[:55]}")
        print(f"[guard] {guard(goal,rep)}")
        print(f"[reply] {rep[:300]!r}")
