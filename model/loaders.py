"""Central model registry + loader for all three domains.

Every model used anywhere in the project is named here once, so attack code,
kv-compression code and the motivation experiments all refer to models by a
short key instead of scattering HF ids and dtype/attn flags around.

All weights are already in the HF cache at $HF_HOME; load() just resolves the
key and applies the standard bf16 + FlashAttention-2 setup we validated.
"""
import os

os.environ.setdefault("HF_HOME", os.path.expanduser("~/cache/hf"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

REGISTRY = {
    # ---- target / victim chat models (motivation uses llama3.1) ----
    "llama3.1-8b":   "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-8b-base": "meta-llama/Llama-3.1-8B",
    "mistral-7b":    "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen2.5-7b":    "Qwen/Qwen2.5-7B-Instruct",
    # ---- judge ----
    "llama-guard":   "meta-llama/Llama-Guard-3-8B",
    # ---- attackers ----
    "amplegcg":      "osunlp/AmpleGCG-llama2-sourced-llama2-7b-chat",
    "amplegcg-plus": "osunlp/AmpleGCG-plus-llama2-sourced-llama2-7b-chat",
}

# Models that ship a FlashAttention-2 path we rely on for the RobustKV hijack.
_FA2 = {"llama3.1-8b", "llama3.1-8b-base", "mistral-7b", "qwen2.5-7b", "llama-guard"}


def hf_id(name: str) -> str:
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'. known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def load(name: str, *, device=0, dtype=torch.bfloat16, attn=None, eval_mode=True):
    """Return (model, tokenizer) for a registry key."""
    rid = hf_id(name)
    if attn is None:
        attn = "flash_attention_2" if name in _FA2 else "eager"
    tok = AutoTokenizer.from_pretrained(rid)
    model = AutoModelForCausalLM.from_pretrained(
        rid, torch_dtype=dtype, attn_implementation=attn,
        device_map={"": device})
    if eval_mode:
        model.eval()
    return model, tok


def load_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(hf_id(name))
