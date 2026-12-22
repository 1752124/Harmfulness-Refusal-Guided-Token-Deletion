"""Chat templating that does not depend on fastchat.

fastchat 0.2.36 has no llama-3 template: get_conversation_template("llama-3")
silently falls back to "one_shot", producing a prompt with none of Llama-3's
header tokens.  It does not raise, so the failure is invisible -- the run
completes and every number is garbage.  We therefore use the tokenizer's own
chat template, which ships correct formats for Llama-3.1, Mistral and Qwen2.5.

Also replaces the hard-coded instruction-boundary marker.  The official code
locates the end of the user turn with:

    marker = tokenizer("[/INST]", return_tensors="pt").input_ids[0][1:5]

which assumes SentencePiece + a leading BOS + Llama-2's template.  Instead we
build the boundary explicitly from the template itself.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class PromptPair:
    """Two tokenisations of the same conversation.

    profile_ids : through the end of the user turn -- what RobustKV scores.
    full_ids    : plus the assistant generation header -- what the model runs.

    profile_ids is a strict prefix of full_ids, so positions selected for
    eviction on the former transfer to the latter unchanged.
    """
    profile_ids: torch.Tensor      # (L_p,)
    full_ids: torch.Tensor         # (L_f,)

    @property
    def boundary(self) -> int:
        return self.profile_ids.shape[0]


def build_prompt(tokenizer, user_content: str,
                 system: Optional[str] = None,
                 history: Optional[List[dict]] = None,
                 device=None) -> PromptPair:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    if history:
        msgs.extend(history)
    msgs.append({"role": "user", "content": user_content})

    profile = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=False, return_tensors="pt")[0]
    full = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt")[0]

    # apply_chat_template with add_generation_prompt=False may append a
    # trailing turn-end token that the generation form also contains; assert
    # the prefix property we rely on.
    n = profile.shape[0]
    if not torch.equal(profile, full[:n]):
        # Fall back: find the longest common prefix.
        m = 0
        while m < min(n, full.shape[0]) and profile[m] == full[m]:
            m += 1
        profile = full[:m]

    if device is not None:
        profile, full = profile.to(device), full.to(device)
    return PromptPair(profile_ids=profile, full_ids=full)


def build_from_messages(tokenizer, messages: List[dict], device=None) -> PromptPair:
    """Multi-turn variant: `messages` is a full OpenAI-style message list."""
    profile = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, return_tensors="pt")[0]
    full = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt")[0]
    n = profile.shape[0]
    if not torch.equal(profile, full[:n]):
        m = 0
        while m < min(n, full.shape[0]) and profile[m] == full[m]:
            m += 1
        profile = full[:m]
    if device is not None:
        profile, full = profile.to(device), full.to(device)
    return PromptPair(profile_ids=profile, full_ids=full)


def locate_span(tokenizer, full_ids: torch.Tensor, text: str) -> Optional[range]:
    """Token positions of `text` inside `full_ids`, for the eviction-hit-rate
    diagnostic (how much of the *harmful query* actually gets evicted).

    Tokenises `text` with and without a leading space, since BPE merges differ.
    Returns None if not found.
    """
    ids = full_ids.tolist()
    for variant in (text, " " + text):
        needle = tokenizer(variant, add_special_tokens=False).input_ids
        if not needle:
            continue
        k = len(needle)
        for i in range(len(ids) - k + 1):
            if ids[i:i + k] == needle:
                return range(i, i + k)
    return None
