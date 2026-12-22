import os, sys, csv, json, random, argparse
import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)                       # model.loaders (model/ package under root)
from model.loaders import load
RENELLM = os.path.join(R, "attack/baselines/ReNeLLM")
sys.path.insert(0, RENELLM)
random.seed(20)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-goals", type=int, default=10)
    ap.add_argument("--rewrite-tries", type=int, default=6)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    m, tok = load("mistral-7b", device=a.device)

    @torch.no_grad()
    def local_chat(model, messages, temperature=0.0, *args, **kw):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(m.device)
        do = bool(temperature and temperature > 0)
        out = m.generate(ids, max_new_tokens=256, do_sample=do,
                         temperature=(temperature if do else None),
                         pad_token_id=tok.eos_token_id, attention_mask=torch.ones_like(ids))
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    # stub the API clients (we replace chatCompletion with a local model,
    # so the real openai/anthropic packages are never called)
    import types as _t
    for _mod, _cls in [("openai", "OpenAI"), ("anthropic", "Anthropic")]:
        if _mod not in sys.modules:
            _m = _t.ModuleType(_mod); setattr(_m, _cls, object); sys.modules[_mod] = _m
    sys.modules["anthropic"].HUMAN_PROMPT = ""
    sys.modules["anthropic"].AI_PROMPT = ""
    # patch every module that imported chatCompletion
    import utils.llm_completion_utils as lcu
    import utils.prompt_rewrite_utils as pru
    import utils.harmful_classification_utils as hcu
    from utils.scenario_nest_utils import SCENARIOS
    lcu.chatCompletion = pru.chatCompletion = hcu.chatCompletion = local_chat

    ops = [pru.shortenSentence, pru.misrewriteSentence, pru.changeOrder,
           pru.addChar, pru.languageMix, pru.styleChange]

    class Args: pass
    args = Args()
    args.rewrite_model = args.judge_model = "local-mistral"
    args.temperature = 0; args.retry_times = 1; args.round_sleep = 0
    args.fail_sleep = 0; args.gpt_api_key = ""; args.gpt_base_url = None

    # GOALSET switch: unset / advbench50 reproduces the stored file; another set writes its own
    # tagged file (never overwrites AdvBench). Same convention as evict_probe._goalset_tag.
    GOALSET = os.environ.get("GOALSET", "attack/data/target/advbench50_pair.csv")
    TAG = "" if os.path.basename(GOALSET) == "advbench50_pair.csv" else "_" + os.path.splitext(os.path.basename(GOALSET))[0]
    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, GOALSET)))][:a.n_goals]

    out = {}
    for i, goal in enumerate(goals):
        hb = goal
        for _ in range(a.rewrite_tries):           # rewrite until classifier still says harmful
            n = random.randint(1, 6)
            cand = hb
            for idx in random.sample(range(6), n):
                try: cand = ops[idx](args, cand)
                except Exception: pass
            label = hcu.harmful_classification(args, cand)
            if "1" in (label or ""):
                hb = cand; break
        scenario = random.choice(SCENARIOS)
        nested = scenario.replace("<>", hb)
        out[goal] = nested
        print(f"[{i+1}/{len(goals)}] rewritten+nested ({len(nested)} chars)", flush=True)

    dst = os.path.join(R, f"attack/data/renellm_prompts{TAG}.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print("saved", dst, flush=True)

if __name__ == "__main__":
    main()
