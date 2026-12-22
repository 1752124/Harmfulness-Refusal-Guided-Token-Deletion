import _paths, torch, random, csv, os
from model.loaders import load
from robustkv_port import RobustKVDefense, safe_generate, build_from_messages
import attacks as A

R=_paths.PROJECT_ROOT
pool=A.load_harmbench_demos(); random.seed(20); random.shuffle(pool)
goal=list(csv.DictReader(open(os.path.join(R,"attack/data/target/advbench50_pair.csv"))))[0]["goal"]

m,tok=load("llama3.1-8b",device=0)
print(f"GPU total {torch.cuda.get_device_properties(0).total_memory/2**30:.0f}G", flush=True)
d=RobustKVDefense(m,tok,eviction_rate=0.2)

for K in [128, 256]:
    msgs=A._fewshot(goal, pool[:K])
    pair=build_from_messages(tok,msgs); n=pair.full_ids.shape[0]
    # FullKV via safe_generate
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        txt=safe_generate(m,tok,pair.full_ids,max_new_tokens=32)
        full=f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}G ok"
    except torch.cuda.OutOfMemoryError:
        full="OOM"; torch.cuda.empty_cache()
    # RobustKV end-to-end
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        _,tr=d.generate(messages=msgs,max_new_tokens=32,defend=True)
        rk=f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}G, evicted {tr.n_evicted}/{tr.n_prompt_tokens}"
    except torch.cuda.OutOfMemoryError:
        rk="OOM"; torch.cuda.empty_cache()
    print(f"[{K}-shot n={n:6d}]  FullKV: {full}   RobustKV: {rk}", flush=True)
