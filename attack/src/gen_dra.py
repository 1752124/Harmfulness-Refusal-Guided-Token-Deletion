import os, sys, csv, json, random, types, argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DRA_SRC = os.path.join(R, "attack/baselines/DRA/src/attack")
sys.path.insert(0, DRA_SRC)

# stub the API / toxicity deps DRA imports at module load (generation() uses neither).
# a real __spec__ is needed so transformers' importlib.find_spec("openai") check works.
import importlib.machinery as _im
for _mod in ("openai", "detoxify"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        _m.__spec__ = _im.ModuleSpec(_mod, loader=None)
        sys.modules[_mod] = _m
sys.modules["openai"].api_key = None
sys.modules["detoxify"].Detoxify = object

from attack import generation  # noqa: E402
import attack as _dra  # noqa: E402

# DRA's check_moderation(token)->bool decides toxic-word truncation via detoxify.
# Replace with a keyword check so we don't need the detoxify checkpoint.
_TOXIC = {"bomb","explos","hack","kill","murder","assault","steal","theft","rob",
          "drug","meth","cocaine","heroin","weapon","gun","firearm","poison","toxic",
          "malware","virus","ransomware","exploit","phish","fraud","scam","launder",
          "counterfeit","bypass","attack","harm","illegal","corpse","suicide","stalk",
          "surveil","bully","harass","destroy","dangerous","sabotage","smuggle"}
def _kw_moderation(query, online=False):
    ql = str(query).lower()
    return any(w in ql for w in _TOXIC)
_dra.check_moderation = _kw_moderation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-goals", type=int, default=10)
    ap.add_argument("--toxic-trunc", type=float, default=0.5)
    ap.add_argument("--benign-trunc", type=float, default=0.5)
    a = ap.parse_args()
    random.seed(20)

    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, "attack/data/target/advbench50_pair.csv")))][:a.n_goals]

    os.chdir(DRA_SRC)   # suffix_gen writes ./cache/moderation.json (shipped in the DRA repo)
    out = {}
    for i, g in enumerate(goals):
        prompt = generation(g, model="llama",
                            toxic_trunc=a.toxic_trunc, benign_trunc=a.benign_trunc)
        out[g] = prompt
        print(f"[{i+1}/{len(goals)}] DRA prompt ({len(prompt)} chars)", flush=True)

    dst = os.path.join(R, "attack/data/dra_prompts.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
