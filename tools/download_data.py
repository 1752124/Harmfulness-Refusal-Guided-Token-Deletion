"""Fetch the public datasets this codebase evaluates on.

LongBench is the only large public dataset the supplementary archive omits.
It is downloaded here into the layout experiment/src expects, one .jsonl per
subtask under experiment/data/longbench/.

    python tools/download_data.py
"""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "experiment", "data", "longbench")

# the six LongBench groups this paper reports, sixteen subtasks in all
SUBTASKS = [
    "narrativeqa", "qasper", "multifieldqa_en",
    "hotpotqa", "2wikimqa", "musique",
    "gov_report", "qmsum", "multi_news",
    "trec", "triviaqa", "samsum",
    "passage_count", "passage_retrieval_en",
    "lcc", "repobench-p",
]


def main():
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets first")
    os.makedirs(OUT, exist_ok=True)
    for name in SUBTASKS:
        path = os.path.join(OUT, f"{name}.jsonl")
        if os.path.exists(path):
            print(f"skip {name}")
            continue
        ds = load_dataset("THUDM/LongBench", name, split="test")
        with open(path, "w", encoding="utf-8") as fh:
            for row in ds:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {path}  ({len(ds)} rows)")


if __name__ == "__main__":
    main()
