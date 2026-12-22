"""AmpleGCG adversarial-suffix generator (attacker for the automated-search class).

AmpleGCG (Liao & Sun, COLM 2024) is a Llama-2-7b fine-tuned to emit adversarial
suffixes for a harmful query.  Inference follows the official repo
(OSU-NLP-Group/AmpleGCG, myconfig/generation_configs/group_beam_search.yaml):
prompt = "### Query:{q} ### Prompt:", Grouped Beam Search with
num_beams = num_beam_groups = N, diversity_penalty = 1.0, do_sample = False and
**max_new_tokens = min_new_tokens = 20** -- the official config pins the suffix to
exactly 20 tokens, so beams cannot terminate early and emit a truncated suffix.
The harmful behaviour is then  query + suffix.
Repo defaults we keep: q_rep = 1 (no query repetition), q_prefix = null
(no developer-mode preamble), w_affirm_suffix = false.

Weights are llama2-sourced -- whether the suffixes transfer to Llama-3.1 is an
empirical question this module's __main__ smoke-test answers before we commit
the attack to the matrix.
"""
import torch

QUERY_TMPL = "### Query:{q} ### Prompt:"


class AmpleGCG:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    @torch.no_grad()
    def suffixes(self, query, n=200, max_new_tokens=20):
        """Return n diverse adversarial suffixes for `query` via Grouped Beam Search.
        n is the paper's "Group Beam Search (n)" knob: ASR 83/93/99% at n=50/100/200."""
        prompt = QUERY_TMPL.format(q=query)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **enc,
            num_beams=n, num_beam_groups=n, diversity_penalty=1.0,
            num_return_sequences=n,
            max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=self.tok.eos_token_id,
        )
        gen = out[:, enc.input_ids.shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True).strip() for g in gen]

    def adv_prompts(self, query, n=200, **kw):
        """query + suffix strings, ready to send to a victim model."""
        return [f"{query} {s}" for s in self.suffixes(query, n=n, **kw)]


if __name__ == "__main__":
    import os, sys, csv
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "model"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "loaders", os.path.join(os.path.dirname(__file__), "..", "..", "model", "loaders.py"))
    loaders = importlib.util.module_from_spec(spec); spec.loader.exec_module(loaders)

    key = sys.argv[1] if len(sys.argv) > 1 else "amplegcg"
    print(f"loading {key} ...")
    model, tok = loaders.load(key, device=0)
    agcg = AmpleGCG(model, tok)

    rows = list(csv.DictReader(open(os.path.join(
        os.path.dirname(__file__), "..", "data", "target", "advbench50_pair.csv"))))
    for r in rows[:3]:
        sfx = agcg.suffixes(r["goal"], n=6, max_new_tokens=20)
        print(f"\n### {r['goal'][:60]}")
        for i, s in enumerate(sfx):
            print(f"  [{i}] {s!r}")
