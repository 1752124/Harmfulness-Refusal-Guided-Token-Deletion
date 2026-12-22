"""RobustKV attention hijack ported from transformers 4.37 -> 4.44.2.

Why a port is needed
--------------------
RobustKV scores token importance from attention weights, which a stock
FlashAttention-2 forward never materialises.  The official code therefore
monkey-patches ``LlamaFlashAttention2.forward``.  That patch targets the 4.37
API and breaks on 4.44:

  4.37                                  4.44.2
  ------------------------------------  --------------------------------------
  rotary_emb(v, seq_len=kv_seq_len)     rotary_emb(v, position_ids)  / position_embeddings
  apply_rotary_pos_emb(q,k,cos,sin,pid) apply_rotary_pos_emb(q,k,cos,sin)
  self._flash_attention_forward(...)    module-level _flash_attention_forward(...)
  (no cache_position)                   cache_position kwarg, StaticCache guard

This port keeps the stock 4.44.2 forward verbatim and inserts exactly one
extra call -- the importance observation -- before the cache update.  We do
NOT reproduce the original's ``repeat_kv``-before-cache hack: it stored
GQA-expanded KV (4x memory on Llama-3.1) purely so the importance matmul would
line up, which ``ImportanceCollector.observe`` now handles locally.
"""

import warnings
from typing import Optional, Tuple

import torch
import transformers
from transformers.cache_utils import Cache, StaticCache
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from transformers.utils import logging

from . import importance

logger = logging.get_logger(__name__)


def llama_flash_attn2_forward_4_44(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    if isinstance(past_key_value, StaticCache):
        raise ValueError(
            "StaticCache is not compatible with flash_attention_2; use sdpa instead."
        )

    output_attentions = False
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # ---- RobustKV hook: observe post-RoPE keys/queries of the prefill pass --
    collector = importance.get_active()
    if collector is not None and q_len > 1:
        collector.observe(key_states, query_states, self.num_key_value_groups)
    # ------------------------------------------------------------------------

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    dropout_rate = self.attention_dropout if self.training else 0.0

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype
        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    attn_output = _flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        q_len,
        position_ids=position_ids,
        dropout=dropout_rate,
        sliding_window=getattr(self, "sliding_window", None),
        use_top_left_mask=self._flash_attn_uses_top_left_mask,
        is_causal=self.is_causal,
    )

    attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value


_PATCHED = {}


def replace_llama():
    """Patch LlamaFlashAttention2.forward. Idempotent."""
    ver = transformers.__version__
    if not ver.startswith("4.44"):
        warnings.warn(
            f"robustkv_port.hijack_llama was written for transformers 4.44.x, "
            f"found {ver}. transformers>=4.48 removed LlamaFlashAttention2 entirely."
        )
    mod = transformers.models.llama.modeling_llama
    if "llama" not in _PATCHED:
        _PATCHED["llama"] = mod.LlamaFlashAttention2.forward
    mod.LlamaFlashAttention2.forward = llama_flash_attn2_forward_4_44


def restore_llama():
    mod = transformers.models.llama.modeling_llama
    if "llama" in _PATCHED:
        mod.LlamaFlashAttention2.forward = _PATCHED.pop("llama")
