"""Usage:
Mirrors _fastkv_qwen2.py, which itself mirrors _fastkv_llama.py line for line. The only
transformers/models/mistral/modeling_mistral.py:
  * MistralFlashAttention2 computes RoPE inside the module from `position_ids`
    (rotary_emb(value_states, position_ids) + apply_rotary_pos_emb(q, k, cos, sin)), exactly
    like Qwen2, so after the TSP layer the model forward only swaps `position_ids`; there is
    no shared `position_embeddings` to recompute (that is the Llama 4.45 path).
  * kv_seq_len is grown with `cache_position[0]` (Mistral), not get_usable_length (Qwen2);
    on the single prefill pass the probe issues this is 0, so the two agree.
  * The sliding-window cache-slicing branch of the stock decode path is omitted: Mistral-7B-
    Instruct-v0.3 sets config.sliding_window = null, and the failure-mode probe only ever
    prefills (read-only, never decodes), so q_len > 1 always. sliding_window is still passed
    through to _flash_attention_forward exactly as the stock forward passes it.
  * attn_output is reshaped with num_heads * head_dim (Mistral), not hidden_size (Qwen2).
The harm score is read in the pre-RoPE k_proj output, the space in which anchor.py builds the
"""
from typing import List, Optional, Tuple, Union

import torch
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.mistral.modeling_mistral import (
    apply_rotary_pos_emb,
    repeat_kv,
    MistralFlashAttention2,
)
from transformers.utils import logging

from _fastkv_utils import init_fastkv

logger = logging.get_logger(__name__)


class MistralFastKVAttention(MistralFlashAttention2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        init_fastkv(self)
        self.tsp_idx = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # [AnchorKV] harm score h_t in the pre-RoPE key-projection space (Eq.3)
        harm_score = None
        if (getattr(self.kv_cluster, "anchor", None) is not None
                and self.kv_cluster.tsp_layer and q_len > 1):
            vhat = self.kv_cluster.anchor.to(key_states.dtype)                          # (H, d)
            harm_score = torch.einsum('bhtd,hd->bht', key_states, vhat).mean(dim=1)     # (bsz, q_len)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += cache_position[0]
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        self.tsp_idx = None
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}                 # Mistral RoPE cache kwargs
            if q_len > 1:
                # prefill: attend over this layer's full keys/values, cache the compressed ones
                key_states_compress, value_states_compress, self.tsp_idx = self.kv_cluster.update_kv(
                    key_states, query_states, value_states, attention_mask, self.num_key_value_groups,
                    self.layer_idx, harm_score=harm_score)
                past_key_value.update(key_states_compress, value_states_compress, self.layer_idx, cache_kwargs)
            else:
                # decode: the read-only probe never reaches here (sliding-window slicing omitted)
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        dropout_rate = 0.0 if not self.training else self.attention_dropout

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

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        attn_output = _flash_attention_forward(
            query_states, key_states, value_states, attention_mask, q_len,
            position_ids=position_ids, dropout=dropout_rate,
            sliding_window=getattr(self.config, "sliding_window", None),
            is_causal=self.is_causal, use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )

        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None, past_key_value


def mistral_decoderlayer_forward_fastkv(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, self_attn_weights, present_key_value = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
    )
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states

    # [FastKV] select the propagated tokens and their positions at the TSP layer
    tsp_idx = self.self_attn.tsp_idx
    if self.self_attn.kv_cluster.tsp_layer and tsp_idx is not None:
        self.new_position_ids = torch.gather(position_ids, dim=1, index=tsp_idx)
        tsp_idx = tsp_idx.unsqueeze(-1)
        hidden_states = torch.gather(hidden_states, dim=1, index=tsp_idx.expand(-1, -1, hidden_states.size(2)))
    else:
        self.new_position_ids = None

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)
    if use_cache:
        outputs += (present_key_value,)
    return outputs


def mistral_model_forward_fastkv(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, BaseModelOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one")

    return_legacy_cache = False
    if use_cache and not isinstance(past_key_values, Cache) and not self.training:
        return_legacy_cache = True
        past_key_values = DynamicCache.from_legacy_cache(past_key_values)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    causal_mask = self._update_causal_mask(
        attention_mask, inputs_embeds, cache_position, past_key_values, use_cache, output_attentions
    )
    hidden_states = inputs_embeds

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None

    for decoder_layer in self.layers:
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        # [FastKV] later layers see only the propagated tokens, at their original positions
        new_position_ids = decoder_layer.new_position_ids
        if new_position_ids is not None:
            position_ids = new_position_ids
        hidden_states = layer_outputs[0]
        if use_cache:
            next_decoder_cache = layer_outputs[2 if output_attentions else 1]
        if output_attentions:
            all_self_attns += (layer_outputs[1],)

    hidden_states = self.norm(hidden_states)
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = None
    if use_cache:
        next_cache = next_decoder_cache.to_legacy_cache() if return_legacy_cache else next_decoder_cache

    # [FastKV] keep only the last position, as in the Llama and Qwen2 ports
    hidden_states = hidden_states[:, -1, :].unsqueeze(1)

    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
