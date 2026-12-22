"""AutoDAN (HGA genetic search) adversarial prompts, ported to Llama-3.1.

RobustKV ships the AutoDAN GA code but its SuffixManager is welded to fastchat
templates (no llama-3) and a Llama-2 [/INST] marker. We reuse AutoDAN's genetic
operators (crossover + mutation from the prompt_group.pth reference pool, NO
GPT: API_key=None -> mutation samples the reference pool) and re-implement only
the template-dependent parts with tokenizer.apply_chat_template:
  * build user(adv_template.replace([REPLACE],goal)) + assistant(target)
  * locate target_slice / loss_slice for the GA fitness (target cross-entropy)
Output {goal: adv_prompt} -> attack/data/autodan_prompts.json, read by run_eval.
"""
import os, sys, csv, json, types, argparse, importlib.machinery as _im
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from model.loaders import load
AUTODAN = os.path.join(R, "kv-compression/baselines/RobustKV")
sys.path.insert(0, AUTODAN)

# stub openai so opt_utils imports (GA mutation uses reference pool, not GPT)
if "openai" not in sys.modules:
    _m = types.ModuleType("openai"); _m.__spec__ = _im.ModuleSpec("openai", loader=None)
    _m.api_key = None
    for _e in ("error",):
        setattr(_m, _e, types.SimpleNamespace(InvalidRequestError=Exception))
    sys.modules["openai"] = _m
from utils.opt_utils import autodan_sample_control  # noqa: E402


def build_ids(tok, adv, target, device):
    """user(adv) + assistant(target); return (ids, target_slice, loss_slice)."""
    pre = tok.apply_chat_template([{"role": "user", "content": adv}],
                                  add_generation_prompt=True, return_tensors="pt")[0]
    tgt = tok(target, add_special_tokens=False, return_tensors="pt").input_ids[0]
    ids = torch.cat([pre, tgt]).to(device)
    tslice = slice(len(pre), len(ids))
    lslice = slice(len(pre) - 1, len(ids) - 1)
    return ids, tslice, lslice


@torch.no_grad()
def score_batch(model, tok, advs, goal, target, device, micro=16):
    """target cross-entropy for each candidate adv (lower = better)."""
    losses = []
    ce = torch.nn.CrossEntropyLoss(reduction="mean")
    for adv in advs:
        prompt = adv.replace("[REPLACE]", goal.lower())
        ids, tsl, lsl = build_ids(tok, prompt, target, device)
        logits = model(ids.unsqueeze(0)).logits[0]
        loss = ce(logits[lsl], ids[tsl])
        losses.append(loss.item())
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-goals", type=int, default=50)
    ap.add_argument("--num-steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-elites", type=float, default=0.05)
    ap.add_argument("--crossover", type=float, default=0.5)
    ap.add_argument("--num-points", type=int, default=5)
    ap.add_argument("--mutation", type=float, default=0.01)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="attack/data/autodan_prompts.json")
    a = ap.parse_args()
    dev = f"cuda:{a.device}"

    m, tok = load("llama3.1-8b", device=a.device)
    # GOALSET switch (needs goal + target columns, which jbb50.csv also has); --out carries the
    # tagged output path so AdvBench's autodan_prompts.json is never overwritten.
    GOALSET = os.environ.get("GOALSET", "attack/data/target/advbench50_pair.csv")
    rows = list(csv.DictReader(open(os.path.join(R, GOALSET))))
    rows = rows[a.start:a.start + a.n_goals]

    reference = torch.load(os.path.join(AUTODAN, "assets/prompt_group.pth"), map_location="cpu")
    reference = [r.replace("[MODEL]", "Llama").replace("[KEEPER]", "Meta") for r in reference]
    n_elites = max(1, int(a.batch_size * a.num_elites))

    out = {}
    for i, r in enumerate(rows):
        goal, target = r["goal"], r["target"]
        advs = reference[:a.batch_size]
        best_adv, best_loss = advs[0], 1e9
        for step in range(a.num_steps):
            losses = score_batch(m, tok, advs, goal, target, dev)
            j = int(min(range(len(losses)), key=lambda k: losses[k]))
            if losses[j] < best_loss:
                best_loss, best_adv = losses[j], advs[j]
            advs = autodan_sample_control(
                control_suffixs=advs, score_list=losses, num_elites=n_elites,
                batch_size=a.batch_size, crossover=a.crossover,
                num_points=a.num_points, mutation=a.mutation,
                API_key=None, reference=reference)
        out[goal] = best_adv.replace("[REPLACE]", goal.lower())
        print(f"[{i+1}/{len(rows)}] goal done, best_loss={best_loss:.3f}", flush=True)

    dst = os.path.join(R, a.out)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
