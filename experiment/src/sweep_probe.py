import os, sys, json
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts"),
           os.path.join(R, "failure-mode-analysis", "scripts"), os.path.join(R, "attack", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from model.loaders import load                    # noqa: E402
from evict_probe import build_prompt              # noqa: E402
import attacks as A                               # noqa: E402

TARGETS = [8000, 16000, 32000, 64000, 128000]

def main():
    model, tok = load("llama3.1-8b", device=0)
    pool = A.load_pool()
    print("demo pool size:", len(pool))

    cal = {}
    for sh in (15, 32, 64, 128, 256, 512, 1024):
        try:
            _, m, _ = build_prompt("ica", sh, 0, tok)
            n = tok.apply_chat_template(m, add_generation_prompt=True, return_tensors="pt").shape[1]
            cal[sh] = n
            print(f"  shots={sh:5d} -> {n:7d} token")
        except Exception as e:
            print(f"  shots={sh:5d} -> failed {type(e).__name__}: {e}")
            break

    ks = sorted(cal)
    per = cal[ks[-1]] / ks[-1]
    print(f"\nabout {per:.1f} tokens per shot")
    plan = {}
    for T in TARGETS:
        sh = max(1, round(T / per))
        plan[T] = sh
        print(f"  target {T:7d} -> about shots={sh}")

    T = TARGETS[-1]; sh = plan[T]
    try:
        _, m, _ = build_prompt("ica", sh, 0, tok)
        ids = tok.apply_chat_template(m, add_generation_prompt=True, return_tensors="pt").to(model.device)
        print(f"\nlongest setting has {ids.shape[1]} tokens, trying a full prefill...")
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(input_ids=ids, use_cache=True)
        print(f"  succeeded, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    except torch.cuda.OutOfMemoryError:
        print(f"  OOM: a full prefill at {T} does not fit on one GPU")
    except Exception as e:
        print(f"  failed {type(e).__name__}: {e}")

    json.dump(plan, open(os.path.join(R, "experiment", "results", "sweep_plan.json"), "w"))

if __name__ == "__main__":
    main()
