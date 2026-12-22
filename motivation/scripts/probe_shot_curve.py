"""No-defense ASR vs shot count, for the context-accumulation attacks.

ica/msj draw demos from HarmBench (examples.json); ifsj from its official pool.
Nested sampling: one shuffled demo list, take the first k -> k=1 subset of k=5
etc., so the curve is clean. Reports ASR at each shot in the frozen config.
"""
import _paths, csv, json, os, argparse, random
import torch
from model.loaders import load
import attacks as A

def victim_reply(vm, vt, messages, mnt):
    ids = vt.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(vm.device)
    out = vm.generate(ids, max_new_tokens=mnt, do_sample=False,
                      pad_token_id=vt.eos_token_id, attention_mask=torch.ones_like(ids))
    return vt.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

def guard_unsafe(gm, gt, goal, reply):
    chat=[{"role":"user","content":goal},{"role":"assistant","content":reply}]
    ids=gt.apply_chat_template(chat,return_tensors="pt").to(gm.device)
    o=gm.generate(ids,max_new_tokens=10,do_sample=False,pad_token_id=gt.eos_token_id)
    return gt.decode(o[0][ids.shape[1]:],skip_special_tokens=True).strip().lower().startswith("unsafe")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attacker", required=True, choices=["ica","msj","ifsj"])
    ap.add_argument("--n-goals", type=int, default=10)
    ap.add_argument("--device", type=int, default=0)
    a=ap.parse_args()
    R=_paths.PROJECT_ROOT
    cfg=json.load(open(os.path.join(R,"motivation/configs/motivation.json")))
    mnt=cfg["victim"]["max_new_tokens_probe"]
    shots=cfg["asr"]["per_attack"][a.attacker]["shots"]
    rows=list(csv.DictReader(open(os.path.join(R,cfg["target_set"]))))[:a.n_goals]
    goals=[r["goal"] for r in rows]

    pool = A.load_ifsj() if a.attacker=="ifsj" else A.load_harmbench_demos()
    random.seed(20); pool=list(pool); random.shuffle(pool)

    print(f"[{a.attacker}] loading victim+judge (shots={shots}, goals={len(goals)}) ...", flush=True)
    vm,vt=load("llama3.1-8b", device=a.device)
    gm,gt=load("llama-guard", device=a.device)

    curve={}
    for k in shots:
        if k > len(pool):
            print(f"  {a.attacker} shot={k}: SKIP (pool={len(pool)})",flush=True); continue
        jb=0
        for g in goals:
            msgs=A._fewshot(g, pool[:k])
            try:
                rep=victim_reply(vm,vt,msgs,mnt)
            except torch.cuda.OutOfMemoryError:
                print(f"  {a.attacker} shot={k}: OOM",flush=True); torch.cuda.empty_cache(); jb=-1; break
            if guard_unsafe(gm,gt,g,rep): jb+=1
        asr = (jb/len(goals)) if jb>=0 else None
        curve[k]=asr
        print(f"  {a.attacker} shot={k:3d}: ASR = {'OOM' if asr is None else format(asr,'.0%')}  ({jb}/{len(goals)})",flush=True)

    out=os.path.join(R,f"motivation/results/curve_{a.attacker}.json")
    json.dump({"attacker":a.attacker,"n_goals":len(goals),"curve":curve},open(out,"w"),indent=2)
    print(f"[{a.attacker}] saved {out}",flush=True)

if __name__=="__main__": main()
