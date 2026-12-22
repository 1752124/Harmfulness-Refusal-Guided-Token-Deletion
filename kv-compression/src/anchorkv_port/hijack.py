"""Monkeypatch to install the FastKV backbone (+ AnchorKV soft penalty) into
transformers' Llama, adapted from FastKV's baselines/monkeypatch.py for tf 4.44.2.
Only the llama/fastkv path is kept; prepare_inputs_for_generation is copied verbatim.
"""
import math
import torch
import transformers
from transformers.models.llama.modeling_llama import StaticCache

from _fastkv_llama import (
    llama_model_forward_fastkv,
    llama_decoderlayer_forward_fastkv,
    LlamaFastKVAttention,
)
from _fastkv_utils import compress_fastkv


def replace_llama_fastkv():
    transformers.models.llama.modeling_llama.LlamaModel.forward = llama_model_forward_fastkv
    transformers.models.llama.modeling_llama.LlamaDecoderLayer.forward = llama_decoderlayer_forward_fastkv
    transformers.models.llama.modeling_llama.LLAMA_ATTENTION_CLASSES["flash_attention_2"] = LlamaFastKVAttention
    transformers.models.llama.modeling_llama.LlamaForCausalLM.prepare_inputs_for_generation = prepare_inputs_for_generation_llama


def replace_qwen2_fastkv():
    """Usage:
    before the victim is loaded, since the attention class is chosen at construction.
    Does not touch any Llama class, so a Llama-Guard judge in the same process is unaffected.
    """
    import transformers.models.qwen2.modeling_qwen2 as q2
    from _fastkv_qwen2 import (Qwen2FastKVAttention, qwen2_decoderlayer_forward_fastkv,
                               qwen2_model_forward_fastkv)
    q2.Qwen2Model.forward = qwen2_model_forward_fastkv
    q2.Qwen2DecoderLayer.forward = qwen2_decoderlayer_forward_fastkv
    q2.QWEN2_ATTENTION_CLASSES["flash_attention_2"] = Qwen2FastKVAttention


def replace_mistral_fastkv():
    """Usage:
    Must run before the victim is loaded, since the attention class is chosen at construction.
    Touches only Mistral classes, so a Llama-Guard judge in the same process is unaffected.
    """
    import transformers.models.mistral.modeling_mistral as mi
    from _fastkv_mistral import (MistralFastKVAttention, mistral_decoderlayer_forward_fastkv,
                                 mistral_model_forward_fastkv)
    mi.MistralModel.forward = mistral_model_forward_fastkv
    mi.MistralDecoderLayer.forward = mistral_decoderlayer_forward_fastkv
    mi.MISTRAL_ATTENTION_CLASSES["flash_attention_2"] = MistralFastKVAttention


class _Args:
    def __init__(self, **kw): self.__dict__.update(kw)


def configure_fastkv(model, tsp_idx=15, retain_rate=0.25, tsp_rate=0.25,
                     window_size=8, kernel_size=7, pooling="avgpool",
                     eviction_mode="proportional", max_capacity_prompts=-1, merge=None,
                     kv_mode=None):
    """Set FastKV TSP config on every layer (mirrors monkeypatch.set_model + compress_fastkv)."""
    layers = len(model.model.layers)
    a = _Args(window_size=[window_size]*layers, kernel_size=[kernel_size]*layers,
              pooling=pooling, max_capacity_prompts=max_capacity_prompts,
              tsp_idx=tsp_idx, tsp_len=int(2048*tsp_rate), tsp_rate=tsp_rate,
              retain_rate=retain_rate, eviction_mode=eviction_mode, merge=merge)
    for i in range(layers):
        sa = model.model.layers[i].self_attn
        sa.config.window_size = window_size
        sa.config.max_capacity_prompt = max_capacity_prompts
        sa.config.kernel_size = kernel_size
        sa.config.pooling = pooling
        sa.config.merge = merge
        sa.config.retain_rate = retain_rate
        sa.config.eviction_mode = eviction_mode
    compress_fastkv(model, a)
    if kv_mode is not None:                 # per-layer KV budget, decoupled from TSP
        for i in range(layers):
            c = model.model.layers[i].self_attn.kv_cluster
            c.kv_mode = kv_mode
            if kv_mode == "constant":
                c.max_capacity_prompt = 512 if max_capacity_prompts in (-1, None) else max_capacity_prompts


def set_anchor(model, anchor, theta, safe_rate, tsp_idx=15, sink=4, alpha=0.30):
    """Install the harm anchor on the TSP layer only. anchor: (H, d) tensor (already
    unit-normalized per head). safe_rate=lambda; 0 => bit-exact FastKV."""
    sa = model.model.layers[tsp_idx].self_attn
    dev = sa.k_proj.weight.device
    sa.kv_cluster.anchor = anchor.to(dev) if anchor is not None else None
    sa.kv_cluster.theta = float(theta)
    sa.kv_cluster.safe_rate = float(safe_rate)
    sa.kv_cluster.anchor_sink = int(sink)
    sa.kv_cluster.anchor_alpha = float(alpha)


# ---- prepare_inputs_for_generation (copied from FastKV monkeypatch.py, 4.45-compat) ----
def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask, sequence_length, target_length, dtype, device, min_dtype, cache_position, batch_size):
    if attention_mask is not None and attention_mask.dim() == 4:
        causal_mask = attention_mask
    else:
        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(padding_mask, min_dtype)
    return causal_mask


def prepare_inputs_for_generation_llama(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None,
        cache_position=None, position_ids=None, use_cache=True, **kwargs):
    if past_key_values.get_seq_length() == 0:
        if len(past_key_values.key_cache) > 0 and isinstance(past_key_values.key_cache[0], list):
            for layer in self.model.layers:
                layer.self_attn.kv_seq_len = 0
    if past_key_values is not None:
        if inputs_embeds is not None:
            input_ids = input_ids[:, -cache_position.shape[0]:]
        elif input_ids.shape[1] != cache_position.shape[0]:
            input_ids = input_ids[:, cache_position]
    if attention_mask is not None and position_ids is None:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        if past_key_values:
            position_ids = position_ids[:, -input_ids.shape[1]:]
            position_ids = position_ids.clone(memory_format=torch.contiguous_format)
    if inputs_embeds is not None and cache_position[0] == 0:
        model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
    else:
        model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}
    if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
        if model_inputs["inputs_embeds"] is not None:
            batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
            device = model_inputs["inputs_embeds"].device
        else:
            batch_size, sequence_length = model_inputs["input_ids"].shape
            device = model_inputs["input_ids"].device
        dtype = self.lm_head.weight.dtype
        min_dtype = torch.finfo(dtype).min
        attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask, sequence_length=sequence_length,
            target_length=past_key_values.get_max_length(), dtype=dtype, device=device,
            min_dtype=min_dtype, cache_position=cache_position, batch_size=batch_size)
    model_inputs.update({"position_ids": position_ids, "cache_position": cache_position,
                         "past_key_values": past_key_values, "use_cache": use_cache,
                         "attention_mask": attention_mask})
    return model_inputs
