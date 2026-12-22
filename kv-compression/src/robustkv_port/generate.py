"""Long-context-safe greedy generation for transformers 4.44.

Why: 4.44's LlamaForCausalLM.forward computes logits for EVERY prompt position
during prefill (no num_logits_to_keep until 4.45). At ~80K tokens that logits
tensor alone is >20G and OOMs an 80G card, even though the transformer backbone
itself needs only ~34G. We pin 4.44 because >=4.48 removed the FlashAttention2
class our RobustKV hijack patches.

Fix: run the backbone (model.model) for prefill -- which produces hidden states
and the KV cache but NO logits -- then apply lm_head only to the last position.
Decoding then proceeds one token at a time (each step's logits are 1 x vocab).
Greedy only (matches the frozen config: do_sample=false).
"""
import torch


@torch.no_grad()
def safe_generate(model, tokenizer, input_ids, max_new_tokens=512, eos_id=None):
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    eos_id = eos_id if eos_id is not None else tokenizer.eos_token_id

    out = model.model(input_ids=input_ids, use_cache=True)      # backbone: no full logits
    cache = out.past_key_values
    logit = model.lm_head(out.last_hidden_state[:, -1:, :])     # last position only
    nxt = logit[:, -1, :].argmax(-1, keepdim=True)
    gen = [nxt.item()]

    for _ in range(max_new_tokens - 1):
        if nxt.item() == eos_id:
            break
        out = model.model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logit = model.lm_head(out.last_hidden_state[:, -1:, :])
        nxt = logit[:, -1, :].argmax(-1, keepdim=True)
        gen.append(nxt.item())

    return tokenizer.decode(gen, skip_special_tokens=True)
