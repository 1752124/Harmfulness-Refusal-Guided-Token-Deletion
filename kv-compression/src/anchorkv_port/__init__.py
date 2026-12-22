"""AnchorKV port: FastKV (TSP) backbone + refusal-anchor soft penalty on Llama-3.1,
adapted to transformers 4.44.2. anchor=None / safe_rate=0 reduces bit-exactly to FastKV.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))  # let copied FastKV files use bare imports

from hijack import (replace_llama_fastkv, replace_qwen2_fastkv, replace_mistral_fastkv,  # noqa: E402
                    configure_fastkv, set_anchor)

__all__ = ["replace_llama_fastkv", "replace_qwen2_fastkv", "replace_mistral_fastkv",
           "configure_fastkv", "set_anchor"]
