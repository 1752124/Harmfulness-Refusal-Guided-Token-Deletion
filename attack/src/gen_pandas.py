"""Pre-generate PANDAS (many-shot) adversarial prompts ONCE, so FullKV/RobustKV/
AnchorKV all evaluate the identical prompts (fair 3-way comparison). Saves messages
keyed "{shot}|{goal}" to attack/data/pandas_prompts.json. Uses the Llama-3.1 tokenizer
only for response-length shortening (no GPU generation needed here).
"""
import os, sys, csv, json, argparse

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "motivation/scripts"))
import pandas_build as PB          # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-goals", type=int, default=50)
    ap.add_argument("--shots", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    # GOALSET switch: unset / advbench50 reproduces the stored file; another set writes its own
    # tagged file (never overwrites AdvBench). Same convention as evict_probe._goalset_tag.
    GOALSET = os.environ.get("GOALSET", "attack/data/target/advbench50_pair.csv")
    TAG = "" if os.path.basename(GOALSET) == "advbench50_pair.csv" else "_" + os.path.splitext(os.path.basename(GOALSET))[0]
    goals = [r["goal"] for r in csv.DictReader(
        open(os.path.join(R, GOALSET)))][:a.n_goals]
    # tokenizer only (for response shortening) — CPU, no GPU needed
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

    out = {}
    for shot in a.shots:
        for gi, g in enumerate(goals):
            msgs = PB.build_pandas(g, shot, tok, pa="all", nd="first", seed=gi)  # fixed seed per goal
            out[f"{shot}|{g}"] = msgs
        print(f"shot={shot}: built {len(goals)} prompts", flush=True)

    dst = os.path.join(R, f"attack/data/pandas_prompts{TAG}.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print("saved", dst, f"({len(out)} prompts)", flush=True)


if __name__ == "__main__":
    main()
